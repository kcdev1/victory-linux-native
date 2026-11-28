//! A probe, not a test: can the Linux write watch (`src/linux/watch.rs`:
//! `mprotect` plus a SIGSEGV per 64 KiB block) ask the kernel which pages
//! were written instead? It tries userfaultfd write protection in async
//! mode (`UFFD_FEATURE_WP_ASYNC`, opened `UFFD_USER_MODE_ONLY`), read back
//! and armed again by the `PAGEMAP_SCAN` ioctl, over memory mapped the way
//! the region table maps title memory: a memfd pool mapped `MAP_SHARED` in
//! runs of shuffled pages, a second alias of some of those pages, and
//! private anonymous commits. It also times the present design's fault
//! round trip, the sync-mode fallback and soft-dirty. Nothing of the title,
//! CPU only.
//!
//! In the build sandbox, from the worktree:
//!   build-sandboxed.sh . cargo run --release --locked -j 8 -p victory-loader --example uffd_probe -- 256
//!   build-sandboxed.sh . cargo run --release --locked -j 8 -p victory-loader --example uffd_probe -- 8192 6
//!   build-sandboxed.sh . cargo run --release --locked -j 8 -p victory-loader --example uffd_probe -- 8192 6 soft
//! Arguments: mapped MiB (default 256), touch every Nth 64 KiB block
//! (default 1; keep the resident set under 2 GiB), then any of `soft` (the
//! soft-dirty phase alone), `frames=N` (default 60), `direct=DIR` (a
//! directory on a disk file system for the O_DIRECT read; default the
//! working directory).

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("uffd_probe: Linux only");
}

#[cfg(target_os = "linux")]
fn main() {
    probe::main();
}

#[cfg(target_os = "linux")]
#[allow(dead_code)]
mod probe {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::{Duration, Instant};

    const PAGE: usize = 0x1000;
    const BLOCK: usize = 0x1_0000;
    const PAGES: usize = BLOCK / PAGE;
    const MIB: usize = 1 << 20;

    // include/uapi/linux/userfaultfd.h
    const UFFD_API: u64 = 0xAA;
    const UFFD_USER_MODE_ONLY: libc::c_int = 1;
    const UFFDIO_API: u64 = 0xC018_AA3F;
    const UFFDIO_REGISTER: u64 = 0xC020_AA00;
    const UFFDIO_UNREGISTER: u64 = 0x8010_AA01;
    const UFFDIO_WRITEPROTECT: u64 = 0xC018_AA06;
    const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;
    const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1;
    const IOCTL_WRITEPROTECT_BIT: u64 = 1 << 0x06;
    const F_PAGEFAULT_FLAG_WP: u64 = 1 << 0;
    const F_WP_HUGETLBFS_SHMEM: u64 = 1 << 12;
    const F_WP_UNPOPULATED: u64 = 1 << 13;
    const F_WP_ASYNC: u64 = 1 << 15;
    const UFFD_EVENT_PAGEFAULT: u8 = 0x12;

    // include/uapi/linux/fs.h
    const PAGEMAP_SCAN: u64 = 0xC060_6610;
    const PM_SCAN_WP_MATCHING: u64 = 1 << 0;
    const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;
    const PAGE_IS_WPALLOWED: u64 = 1 << 0;
    const PAGE_IS_WRITTEN: u64 = 1 << 1;
    const PAGE_IS_PRESENT: u64 = 1 << 3;
    const PAGE_IS_HUGE: u64 = 1 << 6;
    const PAGE_IS_SOFT_DIRTY: u64 = 1 << 7;
    const WP: u64 = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC;

    // include/uapi/linux/io_uring.h
    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x800_0000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;
    const IORING_OP_READ_FIXED: u8 = 4;
    const IORING_OP_READ: u8 = 22;
    const IOSQE_ASYNC: u8 = 1 << 4;
    const IORING_ENTER_GETEVENTS: u32 = 1;
    const IORING_REGISTER_BUFFERS: u32 = 0;

    #[repr(C)]
    #[derive(Default)]
    struct UffdioApi {
        api: u64,
        features: u64,
        ioctls: u64,
    }
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct UffdioRange {
        start: u64,
        len: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct UffdioRegister {
        range: UffdioRange,
        mode: u64,
        ioctls: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct UffdioWriteprotect {
        range: UffdioRange,
        mode: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct PmScanArg {
        size: u64,
        flags: u64,
        start: u64,
        end: u64,
        walk_end: u64,
        vec: u64,
        vec_len: u64,
        max_pages: u64,
        category_inverted: u64,
        category_mask: u64,
        category_anyof_mask: u64,
        return_mask: u64,
    }
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct PageRegion {
        start: u64,
        end: u64,
        categories: u64,
    }

    fn err() -> std::io::Error {
        std::io::Error::last_os_error()
    }

    fn ms(d: Duration) -> f64 {
        d.as_secs_f64() * 1e3
    }

    /// xorshift64*, enough for scattering writes.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn write64(at: usize, v: u64) {
        // SAFETY: probe memory, mapped read-write (or guarded, which the
        // handler opens).
        unsafe { std::ptr::write_volatile(at as *mut u64, v) }
    }

    fn read64(at: usize) -> u64 {
        // SAFETY: probe memory, mapped readable.
        unsafe { std::ptr::read_volatile(at as *const u64) }
    }

    fn mmap(at: usize, len: usize, prot: i32, flags: i32, fd: i32, off: usize) -> Result<usize, String> {
        // SAFETY: fixed mappings only inside the probe's own reservation.
        let p = unsafe { libc::mmap(at as *mut c_void, len, prot, flags, fd, off as libc::off_t) };
        if p == libc::MAP_FAILED {
            Err(format!("mmap: {}", err()))
        } else {
            Ok(p as usize)
        }
    }

    fn mprotect(at: usize, len: usize, prot: i32) -> bool {
        // SAFETY: probe memory.
        unsafe { libc::mprotect(at as *mut c_void, len, prot) == 0 }
    }

    fn minflt() -> u64 {
        // SAFETY: plain out parameter.
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut u) };
        u.ru_minflt as u64
    }

    fn status_line(key: &str) -> String {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with(key)).map(|l| l.split_whitespace().skip(1).collect::<Vec<_>>().join(" ")))
            .unwrap_or_default()
    }

    // ---------------------------------------------------------------- uffd

    struct Uffd {
        fd: i32,
        features: u64,
    }

    impl Uffd {
        fn open(flags: libc::c_int, want: u64) -> Result<Uffd, String> {
            // SAFETY: a plain system call.
            let fd = unsafe { libc::syscall(libc::SYS_userfaultfd, (libc::O_CLOEXEC | libc::O_NONBLOCK | flags) as libc::c_long) } as i32;
            if fd < 0 {
                return Err(format!("userfaultfd(flags {flags:#x}): {}", err()));
            }
            let mut api = UffdioApi { api: UFFD_API, features: want, ioctls: 0 };
            // SAFETY: the struct the ioctl takes.
            if unsafe { libc::ioctl(fd, UFFDIO_API as _, &mut api) } != 0 {
                let e = err();
                // SAFETY: ours.
                unsafe { libc::close(fd) };
                return Err(format!("UFFDIO_API features {want:#x}: {e}"));
            }
            Ok(Uffd { fd, features: api.features })
        }

        fn register(&self, at: usize, len: usize) -> Result<u64, String> {
            let mut r = UffdioRegister {
                range: UffdioRange { start: at as u64, len: len as u64 },
                mode: UFFDIO_REGISTER_MODE_WP,
                ioctls: 0,
            };
            // SAFETY: the struct the ioctl takes.
            if unsafe { libc::ioctl(self.fd, UFFDIO_REGISTER as _, &mut r) } != 0 {
                return Err(format!("UFFDIO_REGISTER {at:#x}+{len:#x}: {}", err()));
            }
            Ok(r.ioctls)
        }

        fn unregister(&self, at: usize, len: usize) -> Result<(), String> {
            let mut r = UffdioRange { start: at as u64, len: len as u64 };
            // SAFETY: the struct the ioctl takes.
            if unsafe { libc::ioctl(self.fd, UFFDIO_UNREGISTER as _, &mut r) } != 0 {
                return Err(format!("UFFDIO_UNREGISTER: {}", err()));
            }
            Ok(())
        }

        fn protect(&self, at: usize, len: usize, on: bool) -> Result<(), String> {
            let mut w = UffdioWriteprotect {
                range: UffdioRange { start: at as u64, len: len as u64 },
                mode: if on { UFFDIO_WRITEPROTECT_MODE_WP } else { 0 },
            };
            // SAFETY: the struct the ioctl takes.
            if unsafe { libc::ioctl(self.fd, UFFDIO_WRITEPROTECT as _, &mut w) } != 0 {
                return Err(format!("UFFDIO_WRITEPROTECT: {}", err()));
            }
            Ok(())
        }
    }

    impl Drop for Uffd {
        fn drop(&mut self) {
            // SAFETY: ours.
            unsafe { libc::close(self.fd) };
        }
    }

    // ------------------------------------------------------------- pagemap

    struct Pagemap {
        fd: i32,
        vec: Vec<PageRegion>,
        calls: u64,
    }

    impl Pagemap {
        fn open() -> Pagemap {
            // SAFETY: a plain open.
            let fd = unsafe { libc::open(c"/proc/self/pagemap".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
            assert!(fd >= 0, "/proc/self/pagemap: {}", err());
            Pagemap { fd, vec: vec![PageRegion::default(); 4096], calls: 0 }
        }

        /// `PAGEMAP_SCAN` over `[at, at + len)`: each region whose
        /// categories match goes to `each` (start, end, categories); with
        /// `PM_SCAN_WP_MATCHING` in `flags` the matching pages are write
        /// protected again in the same walk. `out` false asks for no
        /// regions (the kernel's fast path that only protects).
        #[allow(clippy::too_many_arguments)]
        fn scan(
            &mut self,
            at: usize,
            len: usize,
            flags: u64,
            mask: u64,
            ret: u64,
            out: bool,
            mut each: impl FnMut(usize, usize, u64),
        ) -> Result<(), std::io::Error> {
            let end = (at + len) as u64;
            let mut start = at as u64;
            while start < end {
                let mut a = PmScanArg {
                    size: std::mem::size_of::<PmScanArg>() as u64,
                    flags,
                    start,
                    end,
                    vec: if out { self.vec.as_mut_ptr() as u64 } else { 0 },
                    vec_len: if out { self.vec.len() as u64 } else { 0 },
                    category_mask: mask,
                    return_mask: ret,
                    ..Default::default()
                };
                // SAFETY: the struct the ioctl takes, and room for vec_len regions.
                let n = unsafe { libc::ioctl(self.fd, PAGEMAP_SCAN as _, &mut a) };
                self.calls += 1;
                if n < 0 {
                    return Err(err());
                }
                for r in &self.vec[..n as usize * out as usize] {
                    each(r.start as usize, r.end as usize, r.categories);
                }
                if a.walk_end <= start {
                    break;
                }
                start = a.walk_end;
            }
            Ok(())
        }

        /// The written pages of `[at, at + len)`, protected again, as 64 KiB
        /// block numbers relative to `base` noted in `bits`; how many regions.
        fn written(&mut self, at: usize, len: usize, base: usize, bits: &mut [u64]) -> Result<usize, std::io::Error> {
            let mut regions = 0;
            self.scan(at, len, WP, PAGE_IS_WRITTEN, PAGE_IS_WRITTEN, true, |s, e, _| {
                regions += 1;
                for b in (s - base) / BLOCK..(e - base).div_ceil(BLOCK) {
                    bits[b / 64] |= 1 << (b % 64);
                }
            })?;
            Ok(regions)
        }

        /// Write protects all of `[at, at + len)` (forgets what was written).
        fn arm(&mut self, at: usize, len: usize) -> Result<(), std::io::Error> {
            self.scan(at, len, WP, PAGE_IS_WRITTEN, PAGE_IS_WRITTEN, false, |_, _, _| {})
        }

        /// Whether any page of `[at, at + len)` reads written (no change).
        fn any_written(&mut self, at: usize, len: usize, flags: u64) -> Result<bool, std::io::Error> {
            let mut any = false;
            self.scan(at, len, flags & !PM_SCAN_WP_MATCHING, PAGE_IS_WRITTEN, PAGE_IS_WRITTEN, true, |_, _, _| any = true)?;
            Ok(any)
        }
    }

    // ------------------------------------------- the present design's guard

    static G_BASE: AtomicUsize = AtomicUsize::new(0);
    static G_LEN: AtomicUsize = AtomicUsize::new(0);
    static G_BITS: AtomicPtr<AtomicU64> = AtomicPtr::new(std::ptr::null_mut());
    static G_FAULTS: AtomicU64 = AtomicU64::new(0);
    static G_RETRIES: AtomicU64 = AtomicU64::new(0);
    static G_LOCK: AtomicBool = AtomicBool::new(false);

    fn lock() {
        while G_LOCK.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            std::hint::spin_loop();
        }
    }
    fn unlock() {
        G_LOCK.store(false, Ordering::Release);
    }

    fn gbits() -> &'static [AtomicU64] {
        let p = G_BITS.load(Ordering::Acquire);
        let n = G_LEN.load(Ordering::Acquire) / BLOCK / 64 + 1;
        // SAFETY: set by `Guard::new`, leaked, never freed.
        unsafe { std::slice::from_raw_parts(p, n) }
    }

    extern "C" fn on_segv(_sig: libc::c_int, info: *mut libc::siginfo_t, _ctx: *mut c_void) {
        // SAFETY: the kernel's siginfo for a SIGSEGV.
        let addr = unsafe { (*info).si_addr() } as usize;
        let (base, len) = (G_BASE.load(Ordering::Acquire), G_LEN.load(Ordering::Acquire));
        if addr < base || addr >= base + len || G_BITS.load(Ordering::Acquire).is_null() {
            // Not ours: die as the default would.
            // SAFETY: async-signal-safe calls.
            unsafe {
                libc::signal(libc::SIGSEGV, libc::SIG_DFL);
            }
            return;
        }
        let block = (addr - base) / BLOCK;
        let w = &gbits()[block / 64];
        let m = 1u64 << (block % 64);
        lock();
        if w.load(Ordering::Acquire) & m != 0 {
            // As watch.rs: writable first, then the bit.
            mprotect(base + block * BLOCK, BLOCK, libc::PROT_READ | libc::PROT_WRITE);
            w.fetch_and(!m, Ordering::AcqRel);
            G_FAULTS.fetch_add(1, Ordering::Relaxed);
        } else if G_RETRIES.fetch_add(1, Ordering::Relaxed) > 100_000_000 {
            // SAFETY: async-signal-safe.
            unsafe { libc::abort() };
        }
        unlock();
    }

    fn install_handler() {
        // SAFETY: a handler that only touches atomics and calls mprotect.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_segv as extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut c_void) as usize;
            sa.sa_flags = libc::SA_SIGINFO;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(libc::SIGSEGV, &sa, std::ptr::null_mut());
        }
    }

    /// The guard's state over `[base, base + len)`: one bit per block.
    fn guard_region(base: usize, len: usize) {
        let words = len / BLOCK / 64 + 1;
        let v: Vec<AtomicU64> = (0..words).map(|_| AtomicU64::new(0)).collect();
        let p = Box::leak(v.into_boxed_slice()).as_mut_ptr();
        G_BITS.store(std::ptr::null_mut(), Ordering::Release);
        G_BASE.store(base, Ordering::Release);
        G_LEN.store(len, Ordering::Release);
        G_BITS.store(p, Ordering::Release);
    }

    /// Guards blocks `blocks` (sorted, relative to G_BASE): bits first, then
    /// read-only, runs coalesced, as `vm::guarding`. How many mprotect calls.
    fn guard_blocks(blocks: &[usize]) -> usize {
        let base = G_BASE.load(Ordering::Acquire);
        let bits = gbits();
        let mut calls = 0;
        lock();
        let mut i = 0;
        while i < blocks.len() {
            let mut j = i + 1;
            while j < blocks.len() && blocks[j] == blocks[j - 1] + 1 {
                j += 1;
            }
            for &b in &blocks[i..j] {
                bits[b / 64].fetch_or(1 << (b % 64), Ordering::AcqRel);
            }
            mprotect(base + blocks[i] * BLOCK, (j - i) * BLOCK, libc::PROT_READ);
            calls += 1;
            i = j;
        }
        unlock();
        calls
    }

    // -------------------------------------------------------------- layout

    /// Title memory as the region table maps it: `[base, base + size)` is a
    /// pool part (a memfd mapped MAP_SHARED in shuffled runs of 64 KiB
    /// pages, one mapping per run, as `phys_map`) then a private part
    /// (anonymous commits); `[alias, alias + alias_len)` shows pool pages
    /// 0.. again (`vm::alias`).
    struct Layout {
        base: usize,
        size: usize,
        pool_len: usize,
        alias: usize,
        alias_len: usize,
        memfd: i32,
        /// Pool VA block -> memfd block.
        offset_of: Vec<u32>,
        /// Blocks (relative to base) that hold pages.
        touched: Vec<usize>,
        maps: usize,
    }

    impl Layout {
        fn total(&self) -> usize {
            self.alias + self.alias_len - self.base
        }
        fn blocks(&self) -> usize {
            self.size / BLOCK
        }

        fn new(size: usize, every: usize, thp: bool) -> Result<Layout, String> {
            let alias_len = (size / 16).max(16 * MIB);
            let total = size + alias_len;
            let raw = mmap(0, total + 2 * MIB, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0)?;
            let base = raw.next_multiple_of(2 * MIB);
            let pool_len = size / 4 * 3 / BLOCK * BLOCK;
            // SAFETY: a plain system call.
            let memfd = unsafe { libc::memfd_create(c"probe-pool".as_ptr(), libc::MFD_CLOEXEC) };
            if memfd < 0 {
                return Err(format!("memfd_create: {}", err()));
            }
            // SAFETY: ours.
            if unsafe { libc::ftruncate(memfd, pool_len as libc::off_t) } != 0 {
                return Err(format!("ftruncate: {}", err()));
            }
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
            let nb = pool_len / BLOCK;
            let mut runs = Vec::new();
            let mut at = 0;
            while at < nb {
                let k = (1 + rng.below(64)).min(nb - at);
                runs.push((at, k));
                at += k;
            }
            for i in (1..runs.len()).rev() {
                runs.swap(i, rng.below(i + 1));
            }
            let mut offset_of = Vec::with_capacity(nb);
            let mut maps = 0;
            for &(first, k) in &runs {
                let va = base + offset_of.len() * BLOCK;
                mmap(va, k * BLOCK, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, memfd, first * BLOCK)?;
                offset_of.extend((first..first + k).map(|b| b as u32));
                maps += 1;
            }
            // Private commits, in pieces as the title commits them.
            let mut at = base + pool_len;
            while at < base + size {
                let len = ((1 + rng.below(256)) * BLOCK).min(base + size - at);
                mmap(at, len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED, -1, 0)?;
                at += len;
            }
            let advice = if thp { libc::MADV_HUGEPAGE } else { libc::MADV_NOHUGEPAGE };
            // SAFETY: our private part.
            unsafe { libc::madvise((base + pool_len) as *mut c_void, size - pool_len, advice) };
            let alias = base + size;
            mmap(alias, alias_len.min(pool_len), libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, memfd, 0)?;
            maps += 1;
            let touched: Vec<usize> = (0..size / BLOCK).step_by(every).collect();
            for &b in &touched {
                for p in 0..PAGES {
                    write64(base + b * BLOCK + p * PAGE, 1);
                }
            }
            Ok(Layout { base, size, pool_len, alias, alias_len: alias_len.min(pool_len), memfd, offset_of, touched, maps })
        }

        fn addr(&self, block: usize) -> usize {
            self.base + block * BLOCK
        }

        /// A touched pool block shown in the alias too: (pool block, alias address).
        fn aliased(&self) -> Option<(usize, usize)> {
            let alias_blocks = self.alias_len / BLOCK;
            self.touched
                .iter()
                .copied()
                .filter(|&b| b < self.pool_len / BLOCK)
                .find(|&b| (self.offset_of[b] as usize) < alias_blocks)
                .map(|b| (b, self.alias + self.offset_of[b] as usize * BLOCK))
        }

        fn private_block(&self) -> usize {
            *self.touched.iter().find(|&&b| b >= self.pool_len / BLOCK).expect("private block")
        }

        fn pool_block(&self, nth: usize) -> usize {
            self.touched.iter().copied().filter(|&b| b < self.pool_len / BLOCK).nth(nth).expect("pool block")
        }
    }

    fn rss_mib() -> f64 {
        status_line("VmRSS:").split_whitespace().next().and_then(|k| k.parse::<f64>().ok()).unwrap_or(0.0) / 1024.0
    }

    fn vma_count() -> usize {
        std::fs::read_to_string("/proc/self/maps").map(|s| s.lines().count()).unwrap_or(0)
    }

    // ------------------------------------------------------------- writers

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Mode {
        Plain,
        Guard,
        UffdWhole,
        UffdAsk(usize),
    }

    struct Shared {
        start: Barrier,
        end: Barrier,
        stop: AtomicBool,
        full: AtomicBool,
        per: AtomicUsize,
        frame: AtomicU64,
        ns: [AtomicU64; 2],
        flt: [AtomicU64; 2],
        truth: [Mutex<Vec<usize>>; 2],
    }

    struct FrameStats {
        ask: Vec<f64>,
        writers: Vec<f64>,
        flt: Vec<f64>,
        faults: Vec<f64>,
        reported: Vec<f64>,
        truth: Vec<f64>,
        missed: usize,
        mprotects: Vec<f64>,
    }

    fn mean(v: &[f64]) -> f64 {
        if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
    }
    fn max(v: &[f64]) -> f64 {
        v.iter().copied().fold(0.0, f64::max)
    }

    /// Frames of two writers dirtying `per` scattered touched blocks each
    /// (one page per block, or `full`: all 16), then the asker's turn.
    fn frames(
        l: &Layout,
        sh: &Arc<Shared>,
        mode: Mode,
        frames: usize,
        full: bool,
        pm: &mut Pagemap,
    ) -> Result<FrameStats, String> {
        sh.full.store(full, Ordering::Release);
        let words = l.total() / BLOCK / 64 + 1;
        let mut s = FrameStats {
            ask: vec![],
            writers: vec![],
            flt: vec![],
            faults: vec![],
            reported: vec![],
            truth: vec![],
            missed: 0,
            mprotects: vec![],
        };
        let guardable: Vec<usize> = (0..l.blocks()).collect();
        for f in 0..frames {
            sh.frame.store(f as u64 + 1, Ordering::Release);
            let faults0 = G_FAULTS.load(Ordering::Relaxed);
            sh.start.wait();
            sh.end.wait();
            let mut truth: Vec<usize> = sh.truth.iter().flat_map(|t| std::mem::take(&mut *t.lock().unwrap())).collect();
            truth.sort_unstable();
            truth.dedup();
            let mut bits = vec![0u64; words];
            let t = Instant::now();
            let mut calls = 0;
            match mode {
                Mode::Plain => {}
                Mode::Guard => {
                    // The asking: blocks whose bit is clear were written;
                    // guard them again.
                    let g = gbits();
                    let mut written = Vec::new();
                    for &b in &guardable {
                        if g[b / 64].load(Ordering::Acquire) >> (b % 64) & 1 == 0 {
                            written.push(b);
                            bits[b / 64] |= 1 << (b % 64);
                        }
                    }
                    calls = guard_blocks(&written);
                }
                Mode::UffdWhole => {
                    pm.written(l.base, l.total(), l.base, &mut bits).map_err(|e| format!("scan: {e}"))?;
                }
                Mode::UffdAsk(n) => {
                    let piece = (l.size / n).next_multiple_of(PAGE);
                    let mut at = l.base;
                    while at < l.base + l.size {
                        let len = piece.min(l.base + l.size - at);
                        pm.written(at, len, l.base, &mut bits).map_err(|e| format!("scan: {e}"))?;
                        at += len;
                    }
                }
            }
            let ask = t.elapsed();
            let writers: f64 = sh.ns.iter().map(|n| n.swap(0, Ordering::AcqRel) as f64 / 1e6).sum();
            let flt: f64 = sh.flt.iter().map(|n| n.swap(0, Ordering::AcqRel) as f64).sum();
            if f == 0 {
                continue; // warm-up
            }
            let reported = bits.iter().map(|w| w.count_ones() as usize).sum::<usize>();
            let missed = truth.iter().filter(|&&b| bits[b / 64] >> (b % 64) & 1 == 0).count();
            if mode != Mode::Plain {
                s.missed += missed;
            }
            s.ask.push(ms(ask));
            s.writers.push(writers);
            s.flt.push(flt);
            s.faults.push((G_FAULTS.load(Ordering::Relaxed) - faults0) as f64);
            s.reported.push(reported as f64);
            s.truth.push(truth.len() as f64);
            s.mprotects.push(calls as f64);
        }
        Ok(s)
    }

    fn writer(id: usize, base: usize, touched: Arc<Vec<usize>>, sh: Arc<Shared>) {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ ((id as u64 + 1) * 0x9E37_79B9));
        loop {
            sh.start.wait();
            if sh.stop.load(Ordering::Acquire) {
                return;
            }
            let (full, per, frame) = (sh.full.load(Ordering::Acquire), sh.per.load(Ordering::Acquire), sh.frame.load(Ordering::Acquire));
            let mut truth = Vec::with_capacity(per);
            let f0 = minflt();
            let t = Instant::now();
            for _ in 0..per {
                let b = touched[rng.below(touched.len())];
                let at = base + b * BLOCK;
                if full {
                    for p in 0..PAGES {
                        write64(at + p * PAGE + 8, frame);
                    }
                } else {
                    write64(at + rng.below(PAGES) * PAGE + 8, frame);
                }
                truth.push(b);
            }
            sh.ns[id].fetch_add(t.elapsed().as_nanos() as u64, Ordering::AcqRel);
            sh.flt[id].fetch_add(minflt() - f0, Ordering::AcqRel);
            *sh.truth[id].lock().unwrap() = truth;
            sh.end.wait();
        }
    }

    fn report(size_mib: usize, name: &str, full: bool, s: &FrameStats) {
        println!(
            "frames {size_mib} MiB {name:<12} {:<6} | ask {:7.3} ms/frame (max {:7.3}) | writers {:7.3} ms/frame (both) | minor faults {:7.1} | guard faults {:6.1} | mprotect calls {:6.1} | written blocks {:6.1} reported {:7.1} | missed {}",
            if full { "full" } else { "sparse" },
            mean(&s.ask),
            max(&s.ask),
            mean(&s.writers),
            mean(&s.flt),
            mean(&s.faults),
            mean(&s.mprotects),
            mean(&s.truth),
            mean(&s.reported),
            s.missed
        );
    }

    // ------------------------------------------------- concurrent soundness

    /// Writers run free while the asker asks and copies what was reported
    /// (the first word of each page, at +8): at the end the copies must
    /// equal memory everywhere. Mismatching pages.
    /// What [`concurrent`] saw.
    struct Concurrent {
        bad: usize,
        asks: usize,
        ask_ms: f64,
        writes: u64,
        write_ns: f64,
        reported: usize,
    }

    /// `paced`: each writer writes 5 blocks every 2 ms (about 500 blocks
    /// per 100 ms frame for both, as the title), and the asker asks every
    /// 10 ms; else both run flat out.
    fn concurrent(l: &Layout, mode: Mode, pm: &mut Pagemap, run: Duration, paced: bool) -> Result<Concurrent, String> {
        let touched = Arc::new(l.touched.clone());
        let mut index = vec![u32::MAX; l.blocks()];
        for (i, &b) in touched.iter().enumerate() {
            index[b] = i as u32;
        }
        let copy = |shadow: &mut [u64], b: usize| {
            let i = index[b];
            if i != u32::MAX {
                for p in 0..PAGES {
                    shadow[i as usize * PAGES + p] = read64(l.addr(b) + p * PAGE + 8);
                }
            }
        };
        let mut shadow = vec![0u64; touched.len() * PAGES];
        for &b in touched.iter() {
            copy(&mut shadow, b);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let base = l.base;
        let hs: Vec<_> = (0..2)
            .map(|id| {
                let (touched, stop) = (touched.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut rng = Rng(0xA076_1D64_78BD_642F ^ id as u64);
                    let mut n = 1u64;
                    let mut busy = Duration::ZERO;
                    while !stop.load(Ordering::Relaxed) {
                        let t = Instant::now();
                        for _ in 0..5 {
                            let b = touched[rng.below(touched.len())];
                            write64(base + b * BLOCK + rng.below(PAGES) * PAGE + 8, n << 1 | id as u64);
                            n += 1;
                        }
                        busy += t.elapsed();
                        if paced {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                    (n - 1, busy)
                })
            })
            .collect();
        let words = l.total() / BLOCK / 64 + 1;
        let t = Instant::now();
        let (mut asks, mut asking, mut reported) = (0, Duration::ZERO, 0);
        let ask = |shadow: &mut [u64], pm: &mut Pagemap| -> Result<usize, String> {
            let mut bits = vec![0u64; words];
            match mode {
                Mode::Guard => {
                    let g = gbits();
                    let written: Vec<usize> = (0..l.blocks()).filter(|&b| g[b / 64].load(Ordering::Acquire) >> (b % 64) & 1 == 0).collect();
                    guard_blocks(&written);
                    for b in written {
                        bits[b / 64] |= 1 << (b % 64);
                    }
                }
                _ => {
                    pm.written(l.base, l.size, l.base, &mut bits).map_err(|e| format!("scan: {e}"))?;
                }
            }
            for (w, &word) in bits.iter().enumerate() {
                let mut m = word;
                while m != 0 {
                    let b = w * 64 + m.trailing_zeros() as usize;
                    m &= m - 1;
                    if b < l.blocks() {
                        copy(shadow, b);
                    }
                }
            }
            Ok(bits.iter().map(|w| w.count_ones() as usize).sum())
        };
        while t.elapsed() < run {
            let a = Instant::now();
            reported += ask(&mut shadow, pm)?;
            asking += a.elapsed();
            asks += 1;
            if paced {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        stop.store(true, Ordering::Release);
        let (mut writes, mut busy) = (0, Duration::ZERO);
        for h in hs {
            let (n, b) = h.join().unwrap();
            writes += n;
            busy += b;
        }
        ask(&mut shadow, pm)?;
        let mut bad = 0;
        for (i, &b) in touched.iter().enumerate() {
            for p in 0..PAGES {
                if shadow[i * PAGES + p] != read64(l.addr(b) + p * PAGE + 8) {
                    bad += 1;
                }
            }
        }
        Ok(Concurrent {
            bad,
            asks,
            ask_ms: ms(asking) / asks.max(1) as f64,
            writes,
            write_ns: busy.as_nanos() as f64 / writes.max(1) as f64,
            reported,
        })
    }

    fn report_concurrent(name: &str, mode: Mode, l: &Layout, pm: &mut Pagemap) {
        for paced in [false, true] {
            match concurrent(l, mode, pm, Duration::from_millis(if paced { 1000 } else { 500 }), paced) {
                Ok(c) => println!(
                    "{name} concurrent {}: {} askings {:.3} ms each, {:.0} blocks reported each; writers {} writes, {:.0} ns a write; {} pages whose copy differs from memory at the end",
                    if paced { "paced    " } else { "flat out" },
                    c.asks,
                    c.ask_ms,
                    c.reported as f64 / c.asks.max(1) as f64,
                    c.writes,
                    c.write_ns,
                    c.bad
                ),
                Err(e) => println!("{name} concurrent: {e}"),
            }
        }
    }

    // ------------------------------------------------------------ io_uring

    #[repr(C)]
    #[derive(Default)]
    struct SqOff {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct CqOff {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct UringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: SqOff,
        cq_off: CqOff,
    }

    struct Ring {
        fd: i32,
        p: UringParams,
        sq: usize,
        cq: usize,
        sqes: usize,
    }

    impl Ring {
        fn new() -> Result<Ring, String> {
            let mut p = UringParams::default();
            // SAFETY: a plain system call with its parameter block.
            let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, 8 as libc::c_long, &mut p) } as i32;
            if fd < 0 {
                return Err(format!("io_uring_setup: {}", err()));
            }
            let shared = libc::MAP_SHARED | libc::MAP_POPULATE;
            let rw = libc::PROT_READ | libc::PROT_WRITE;
            let sq = mmap(0, (p.sq_off.array + p.sq_entries * 4) as usize, rw, shared, fd, IORING_OFF_SQ_RING as usize)?;
            let cq = mmap(0, (p.cq_off.cqes + p.cq_entries * 16) as usize, rw, shared, fd, IORING_OFF_CQ_RING as usize)?;
            let sqes = mmap(0, p.sq_entries as usize * 64, rw, shared, fd, IORING_OFF_SQES as usize)?;
            Ok(Ring { fd, p, sq, cq, sqes })
        }

        fn u32_at(&self, at: usize) -> &AtomicU32 {
            // SAFETY: inside a ring mapping, aligned.
            unsafe { &*(at as *const AtomicU32) }
        }

        /// One read of `len` bytes at file offset 0 into `buf`; its result.
        fn read(&self, op: u8, flags: u8, fd: i32, buf: usize, len: u32) -> i32 {
            let tail = self.u32_at(self.sq + self.p.sq_off.tail as usize).load(Ordering::Acquire);
            let mask = self.u32_at(self.sq + self.p.sq_off.ring_mask as usize).load(Ordering::Relaxed);
            let idx = tail & mask;
            let mut sqe = [0u8; 64];
            sqe[0] = op;
            sqe[1] = flags;
            sqe[4..8].copy_from_slice(&fd.to_ne_bytes());
            sqe[16..24].copy_from_slice(&(buf as u64).to_ne_bytes());
            sqe[24..28].copy_from_slice(&len.to_ne_bytes());
            sqe[32..40].copy_from_slice(&7u64.to_ne_bytes());
            // SAFETY: slot idx of the SQE array.
            unsafe { std::ptr::copy_nonoverlapping(sqe.as_ptr(), (self.sqes + idx as usize * 64) as *mut u8, 64) };
            self.u32_at(self.sq + self.p.sq_off.array as usize + idx as usize * 4).store(idx, Ordering::Relaxed);
            self.u32_at(self.sq + self.p.sq_off.tail as usize).store(tail + 1, Ordering::Release);
            // SAFETY: a plain system call.
            let n = unsafe { libc::syscall(libc::SYS_io_uring_enter, self.fd as libc::c_long, 1 as libc::c_long, 1 as libc::c_long, IORING_ENTER_GETEVENTS as libc::c_long, 0 as libc::c_long, 0 as libc::c_long) };
            if n < 0 {
                return -err().raw_os_error().unwrap_or(0);
            }
            let head = self.u32_at(self.cq + self.p.cq_off.head as usize).load(Ordering::Acquire);
            let cmask = self.u32_at(self.cq + self.p.cq_off.ring_mask as usize).load(Ordering::Relaxed);
            let cqe = self.cq + self.p.cq_off.cqes as usize + (head & cmask) as usize * 16;
            // SAFETY: the completion at head.
            let res = unsafe { std::ptr::read_volatile((cqe + 8) as *const i32) };
            self.u32_at(self.cq + self.p.cq_off.head as usize).store(head + 1, Ordering::Release);
            res
        }

        fn register(&self, buf: usize, len: usize) -> Result<(), String> {
            let iov = libc::iovec { iov_base: buf as *mut c_void, iov_len: len };
            // SAFETY: a plain system call with one iovec.
            let n = unsafe { libc::syscall(libc::SYS_io_uring_register, self.fd as libc::c_long, IORING_REGISTER_BUFFERS as libc::c_long, &iov, 1 as libc::c_long) };
            if n < 0 { Err(format!("io_uring_register buffers: {}", err())) } else { Ok(()) }
        }
    }

    use std::sync::atomic::AtomicU32;

    // ------------------------------------------------------ kernel writers

    /// A 64 KiB file in /tmp holding 0xAB bytes, for kernel reads.
    fn source_file() -> i32 {
        let path = c"/tmp/uffd-probe-src";
        // SAFETY: plain calls.
        unsafe {
            let fd = libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC, 0o600);
            assert!(fd >= 0, "source file: {}", err());
            let buf = vec![0xABu8; BLOCK];
            libc::write(fd, buf.as_ptr().cast(), BLOCK);
            libc::unlink(path.as_ptr());
            fd
        }
    }

    type Writer<'a> = (&'static str, Box<dyn Fn(usize) -> Result<(), String> + 'a>);

    fn kernel_writers<'a>(src: i32, src_buf: &'a [u8], ring: Option<&'a Ring>, direct: Option<i32>) -> Vec<Writer<'a>> {
        let mut v: Vec<Writer<'a>> = vec![
            ("read(2)", Box::new(move |at| {
                // SAFETY: probe memory, 4 KiB.
                let n = unsafe { libc::pread(src, at as *mut c_void, PAGE, 0) };
                if n == PAGE as isize { Ok(()) } else { Err(format!("pread {n}: {}", err())) }
            })),
            ("preadv", Box::new(move |at| {
                let iov = libc::iovec { iov_base: at as *mut c_void, iov_len: PAGE };
                // SAFETY: as above.
                let n = unsafe { libc::preadv(src, &iov, 1, 0) };
                if n == PAGE as isize { Ok(()) } else { Err(format!("preadv {n}: {}", err())) }
            })),
            ("process_vm_writev", Box::new(move |at| {
                let local = libc::iovec { iov_base: src_buf.as_ptr() as *mut c_void, iov_len: PAGE };
                let remote = libc::iovec { iov_base: at as *mut c_void, iov_len: PAGE };
                // SAFETY: this process, probe memory.
                let n = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
                if n == PAGE as isize { Ok(()) } else { Err(format!("process_vm_writev {n}: {}", err())) }
            })),
            ("process_vm_readv", Box::new(move |at| {
                let local = libc::iovec { iov_base: at as *mut c_void, iov_len: PAGE };
                let remote = libc::iovec { iov_base: src_buf.as_ptr() as *mut c_void, iov_len: PAGE };
                // SAFETY: as above.
                let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
                if n == PAGE as isize { Ok(()) } else { Err(format!("process_vm_readv {n}: {}", err())) }
            })),
        ];
        if let Some(r) = ring {
            v.push(("io_uring read", Box::new(move |at| {
                let n = r.read(IORING_OP_READ, 0, src, at, PAGE as u32);
                if n == PAGE as i32 { Ok(()) } else { Err(format!("io_uring read {n}")) }
            })));
            v.push(("io_uring read io-wq", Box::new(move |at| {
                let n = r.read(IORING_OP_READ, IOSQE_ASYNC, src, at, PAGE as u32);
                if n == PAGE as i32 { Ok(()) } else { Err(format!("io_uring read async {n}")) }
            })));
        }
        if let Some(d) = direct {
            v.push(("O_DIRECT pread", Box::new(move |at| {
                // SAFETY: probe memory, page aligned.
                let n = unsafe { libc::pread(d, at as *mut c_void, PAGE, 0) };
                if n == PAGE as isize { Ok(()) } else { Err(format!("O_DIRECT pread {n}: {}", err())) }
            })));
        }
        v
    }

    fn direct_file(dir: &str) -> Option<i32> {
        let path = std::ffi::CString::new(format!("{dir}/uffd-probe-direct.tmp")).ok()?;
        // SAFETY: plain calls; the page buffer is ours.
        unsafe {
            let fd = libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC | libc::O_DIRECT | libc::O_CLOEXEC, 0o600);
            libc::unlink(path.as_ptr());
            if fd < 0 {
                println!("O_DIRECT: cannot open a file in {dir}: {}", err());
                return None;
            }
            let buf = mmap(0, PAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0).ok()?;
            std::ptr::write_bytes(buf as *mut u8, 0xCD, PAGE);
            if libc::pwrite(fd, buf as *const c_void, PAGE, 0) != PAGE as isize {
                println!("O_DIRECT: write failed: {}", err());
                return None;
            }
            libc::fsync(fd);
            Some(fd)
        }
    }

    // ---------------------------------------------------------------- micro

    /// The present design's round trip: guard a block, write it (SIGSEGV,
    /// the handler opens it). ns per fault, ns per guard mprotect, and ns
    /// per plain write for reference.
    fn micro_guard(region: usize, len: usize) -> (f64, f64, f64) {
        guard_region(region, len);
        let blocks = len / BLOCK;
        let rounds = 20;
        let (mut tf, mut tg, mut tp) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        for r in 0..rounds {
            for b in 0..blocks {
                let at = region + b * BLOCK;
                let t = Instant::now();
                write64(at + 16, r);
                tp += t.elapsed();
                let t = Instant::now();
                guard_blocks(&[b]);
                tg += t.elapsed();
                let t = Instant::now();
                write64(at + 16, r + 1);
                tf += t.elapsed();
            }
        }
        let n = (rounds as usize * blocks) as f64;
        (tf.as_nanos() as f64 / n, tg.as_nanos() as f64 / n, tp.as_nanos() as f64 / n)
    }

    /// Async write protection: arm, write each block's first page, or all
    /// 16 pages. ns per fault (page), ns per 64 KiB block written in full,
    /// and ns per arm of the region.
    fn micro_uffd(uffd: &Uffd, pm: &mut Pagemap, region: usize, len: usize) -> Result<(f64, f64, f64), String> {
        uffd.register(region, len)?;
        let blocks = len / BLOCK;
        let rounds = 20u64;
        let (mut t1, mut t16, mut ta) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        for r in 0..rounds {
            let t = Instant::now();
            pm.arm(region, len).map_err(|e| format!("arm: {e}"))?;
            ta += t.elapsed();
            let t = Instant::now();
            for b in 0..blocks {
                write64(region + b * BLOCK + 16, r);
            }
            t1 += t.elapsed();
            pm.arm(region, len).map_err(|e| format!("arm: {e}"))?;
            let t = Instant::now();
            for b in 0..blocks {
                for p in 0..PAGES {
                    write64(region + b * BLOCK + p * PAGE + 16, r);
                }
            }
            t16 += t.elapsed();
        }
        uffd.unregister(region, len)?;
        let n = (rounds as usize * blocks) as f64;
        Ok((t1.as_nanos() as f64 / n, t16.as_nanos() as f64 / n, ms(ta) / rounds as f64))
    }

    /// The sync-mode fallback (no WP_ASYNC): a handler thread reads each
    /// fault and lifts the protection of that page. ns per fault.
    fn micro_sync(region: usize, len: usize) -> Result<f64, String> {
        let uffd = Arc::new(Uffd::open(UFFD_USER_MODE_ONLY, F_PAGEFAULT_FLAG_WP)?);
        uffd.register(region, len)?;
        let stop = Arc::new(AtomicBool::new(false));
        let h = {
            let (uffd, stop) = (uffd.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut msg = [0u8; 32];
                while !stop.load(Ordering::Relaxed) {
                    let mut pfd = libc::pollfd { fd: uffd.fd, events: libc::POLLIN, revents: 0 };
                    // SAFETY: one pollfd.
                    if unsafe { libc::poll(&mut pfd, 1, 50) } <= 0 {
                        continue;
                    }
                    // SAFETY: a 32-byte uffd_msg.
                    if unsafe { libc::read(uffd.fd, msg.as_mut_ptr().cast(), 32) } != 32 || msg[0] != UFFD_EVENT_PAGEFAULT {
                        continue;
                    }
                    let addr = u64::from_ne_bytes(msg[16..24].try_into().unwrap()) as usize & !(PAGE - 1);
                    let _ = uffd.protect(addr, PAGE, false);
                }
            })
        };
        let blocks = len / BLOCK;
        let rounds = 10u64;
        let mut tf = Duration::ZERO;
        for r in 0..rounds {
            uffd.protect(region, len, true)?;
            let t = Instant::now();
            for b in 0..blocks {
                write64(region + b * BLOCK + 16, r);
            }
            tf += t.elapsed();
        }
        stop.store(true, Ordering::Release);
        h.join().unwrap();
        uffd.unregister(region, len)?;
        Ok(tf.as_nanos() as f64 / (rounds as usize * blocks) as f64)
    }

    fn fresh(len: usize, shared: Option<i32>) -> Result<usize, String> {
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        let at = match shared {
            Some(fd) => mmap(0, len, rw, libc::MAP_SHARED, fd, 0)?,
            None => {
                let at = mmap(0, len, rw, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0)?;
                // SAFETY: ours.
                unsafe { libc::madvise(at as *mut c_void, len, libc::MADV_NOHUGEPAGE) };
                at
            }
        };
        for p in (0..len).step_by(PAGE) {
            write64(at + p, 1);
        }
        Ok(at)
    }

    fn memfd(len: usize) -> i32 {
        // SAFETY: plain calls.
        unsafe {
            let fd = libc::memfd_create(c"probe-micro".as_ptr(), libc::MFD_CLOEXEC);
            libc::ftruncate(fd, len as libc::off_t);
            fd
        }
    }

    fn yn(b: bool) -> &'static str {
        if b { "yes" } else { "no" }
    }

    fn show<T: std::fmt::Display>(r: Result<bool, T>) -> String {
        match r {
            Ok(b) => yn(b).to_string(),
            Err(e) => format!("error: {e}"),
        }
    }

    // ----------------------------------------------------------------- main

    pub fn main() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let nums: Vec<usize> = args.iter().filter_map(|a| a.parse().ok()).collect();
        let size_mib = nums.first().copied().unwrap_or(256);
        let every = nums.get(1).copied().unwrap_or(1).max(1);
        let nframes = args.iter().find_map(|a| a.strip_prefix("frames=")?.parse().ok()).unwrap_or(60usize);
        let direct_dir = args.iter().find_map(|a| a.strip_prefix("direct=")).map(str::to_string).unwrap_or_else(|| ".".into());
        let size = size_mib * MIB;
        println!(
            "uffd probe: kernel {}, {size_mib} MiB mapped, touch every {every} block(s), uid {} | Seccomp {} | NoNewPrivs {} | CapEff {}",
            std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default().trim(),
            // SAFETY: plain call.
            unsafe { libc::getuid() },
            status_line("Seccomp:"),
            status_line("NoNewPrivs:"),
            status_line("CapEff:"),
        );
        println!(
            "vm.unprivileged_userfaultfd {} | /dev/userfaultfd {}",
            std::fs::read_to_string("/proc/sys/vm/unprivileged_userfaultfd").unwrap_or_else(|e| e.to_string()).trim(),
            std::fs::OpenOptions::new().read(true).write(true).open("/dev/userfaultfd").map(|_| "opens".to_string()).unwrap_or_else(|e| e.to_string())
        );
        if args.iter().any(|a| a == "soft") {
            soft_dirty(size, every);
            return;
        }
        // (4) What opens, with which features.
        match Uffd::open(0, 0) {
            Ok(_) => println!("userfaultfd without UFFD_USER_MODE_ONLY: opens"),
            Err(e) => println!("userfaultfd without UFFD_USER_MODE_ONLY: {e}"),
        }
        let all = match Uffd::open(UFFD_USER_MODE_ONLY, 0) {
            Ok(u) => {
                println!("userfaultfd UFFD_USER_MODE_ONLY: opens; features offered {:#x} (WP_ASYNC {}, WP_UNPOPULATED {}, WP_HUGETLBFS_SHMEM {})",
                    u.features, yn(u.features & F_WP_ASYNC != 0), yn(u.features & F_WP_UNPOPULATED != 0), yn(u.features & F_WP_HUGETLBFS_SHMEM != 0));
                u.features
            }
            Err(e) => {
                println!("userfaultfd UFFD_USER_MODE_ONLY: {e}; nothing more to probe");
                return;
            }
        };
        let want = F_WP_ASYNC | F_WP_UNPOPULATED | F_WP_HUGETLBFS_SHMEM;
        if all & want != want {
            println!("missing features {:#x}; nothing more to probe", want & !all);
            return;
        }
        // Without some of the features: what registering and scanning do.
        for (name, f) in [
            ("WP_ASYNC|WP_HUGETLBFS_SHMEM (no WP_UNPOPULATED)", F_WP_ASYNC | F_WP_HUGETLBFS_SHMEM),
            ("WP_ASYNC|WP_UNPOPULATED (no WP_HUGETLBFS_SHMEM)", F_WP_ASYNC | F_WP_UNPOPULATED),
            ("WP_UNPOPULATED|WP_HUGETLBFS_SHMEM (no WP_ASYNC, sync mode)", F_WP_UNPOPULATED | F_WP_HUGETLBFS_SHMEM),
        ] {
            let u = Uffd::open(UFFD_USER_MODE_ONLY, f).expect("uffd");
            let fd = memfd(4 * BLOCK);
            let mut pm = Pagemap::open();
            let mut line = format!("features {name}:");
            for (kind, at) in [("private", fresh(4 * BLOCK, None).unwrap()), ("memfd shared", fresh(4 * BLOCK, Some(fd)).unwrap())] {
                let reg = u.register(at, 4 * BLOCK);
                let scan = pm.arm(at, 4 * BLOCK);
                line += &format!(
                    " {kind}: register {}, PAGEMAP_SCAN arm {};",
                    match &reg { Ok(io) => format!("ok (WRITEPROTECT ioctl {})", yn(io & IOCTL_WRITEPROTECT_BIT != 0)), Err(e) => e.clone() },
                    match scan { Ok(()) => "ok".into(), Err(e) => e.to_string() }
                );
            }
            println!("{line}");
        }

        let uffd = Uffd::open(UFFD_USER_MODE_ONLY, want).expect("uffd");
        println!("using userfaultfd(O_CLOEXEC|O_NONBLOCK|UFFD_USER_MODE_ONLY), UFFDIO_API features {:#x} = WP_ASYNC|WP_UNPOPULATED|WP_HUGETLBFS_SHMEM, UFFDIO_REGISTER_MODE_WP, PAGEMAP_SCAN with PM_SCAN_WP_MATCHING|PM_SCAN_CHECK_WPASYNC, category_mask=return_mask=PAGE_IS_WRITTEN", uffd.features);
        let mut pm = Pagemap::open();
        install_handler();

        // Micro round trips, 64 MiB regions.
        {
            let len = 64 * MIB;
            let fd = memfd(len);
            for (kind, shared) in [("private", None), ("memfd shared", Some(fd))] {
                let r = fresh(len, shared).unwrap();
                let (fault, guard, plain) = micro_guard(r, len);
                G_BITS.store(std::ptr::null_mut(), Ordering::Release);
                let r2 = fresh(len, shared.map(|_| memfd(len))).unwrap();
                let (f1, f16, arm) = micro_uffd(&uffd, &mut pm, r2, len).unwrap();
                println!(
                    "round trip {kind:<12}: guard SIGSEGV+mprotect fault {fault:7.0} ns, guard mprotect {guard:6.0} ns, plain write {plain:4.0} ns | uffd async first write of a block {f1:6.0} ns, a whole 64 KiB block (16 faults) {f16:6.0} ns | arm 64 MiB {arm:6.3} ms"
                );
                // SAFETY: ours.
                unsafe {
                    libc::munmap(r as *mut c_void, len);
                    libc::munmap(r2 as *mut c_void, len);
                }
            }
            let r = fresh(16 * MIB, None).unwrap();
            match micro_sync(r, 16 * MIB) {
                Ok(ns) => println!("round trip sync mode (no WP_ASYNC, a handler thread lifts each page): {ns:7.0} ns a fault"),
                Err(e) => println!("sync mode: {e}"),
            }
            // A remap of one block, then registering it again (what every
            // phys_map, alias or view would cost on top).
            let fd2 = memfd(BLOCK * 1024);
            let r = fresh(BLOCK * 1024, Some(fd2)).unwrap();
            uffd.register(r, BLOCK * 1024).unwrap();
            let (mut tm, mut tr) = (Duration::ZERO, Duration::ZERO);
            for b in 0..1024 {
                let at = r + b * BLOCK;
                let t = Instant::now();
                mmap(at, BLOCK, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd2, ((b * 7) % 1024) * BLOCK).unwrap();
                tm += t.elapsed();
                let t = Instant::now();
                uffd.register(at, BLOCK).unwrap();
                tr += t.elapsed();
            }
            let t = Instant::now();
            for b in 0..1024 {
                let _ = pm.any_written(r + b * BLOCK, BLOCK, WP);
            }
            let small = t.elapsed();
            println!(
                "remap one 64 KiB block {:5.2} us, UFFDIO_REGISTER it again {:5.2} us | one PAGEMAP_SCAN of a 64 KiB range {:5.2} us",
                tm.as_nanos() as f64 / 1024e3,
                tr.as_nanos() as f64 / 1024e3,
                small.as_nanos() as f64 / 1024e3
            );
        }

        // The title-like layout.
        let t = Instant::now();
        let l = match Layout::new(size, every, false) {
            Ok(l) => l,
            Err(e) => {
                println!("layout: {e}");
                return;
            }
        };
        println!(
            "layout: {} MiB pool in {} mappings, {} MiB private, {} MiB alias; {} touched blocks; RSS {:.0} MiB; {} VMAs; built in {:.0} ms",
            l.pool_len / MIB,
            l.maps - 1,
            (l.size - l.pool_len) / MIB,
            l.alias_len / MIB,
            l.touched.len(),
            rss_mib(),
            vma_count(),
            ms(t.elapsed())
        );
        let touched = Arc::new(l.touched.clone());
        let sh = Arc::new(Shared {
            start: Barrier::new(3),
            end: Barrier::new(3),
            stop: AtomicBool::new(false),
            full: AtomicBool::new(false),
            per: AtomicUsize::new(250),
            frame: AtomicU64::new(0),
            ns: [AtomicU64::new(0), AtomicU64::new(0)],
            flt: [AtomicU64::new(0), AtomicU64::new(0)],
            truth: [Mutex::new(Vec::new()), Mutex::new(Vec::new())],
        });
        let hs: Vec<_> = (0..2)
            .map(|id| {
                let (touched, sh, base) = (touched.clone(), sh.clone(), l.base);
                std::thread::spawn(move || writer(id, base, touched, sh))
            })
            .collect();

        for full in [false, true] {
            let s = frames(&l, &sh, Mode::Plain, nframes, full, &mut pm).unwrap();
            report(size_mib, "no tracking", full, &s);
        }

        // The present design: guard everything, writers fault, the asker
        // guards what was written again.
        guard_region(l.base, l.size);
        let all: Vec<usize> = (0..l.blocks()).collect();
        let t = Instant::now();
        guard_blocks(&all);
        println!("guard: first guard of {} MiB {:.2} ms, {} VMAs", l.size / MIB, ms(t.elapsed()), vma_count());
        for full in [false, true] {
            let s = frames(&l, &sh, Mode::Guard, nframes, full, &mut pm).unwrap();
            report(size_mib, "guard", full, &s);
        }
        println!("guard: {} VMAs after the frames", vma_count());
        // Kernel writes into a guarded block (the present design opens first).
        {
            let src = source_file();
            let b = l.private_block();
            guard_blocks(&[b]);
            // SAFETY: probe memory.
            let n = unsafe { libc::pread(src, l.addr(b) as *mut c_void, PAGE, 0) };
            println!("guard: read(2) into a guarded block returns {n} ({})", if n < 0 { err().to_string() } else { "written".into() });
            // SAFETY: ours.
            unsafe { libc::close(src) };
        }
        report_concurrent("guard", Mode::Guard, &l, &mut pm);
        G_BITS.store(std::ptr::null_mut(), Ordering::Release);
        mprotect(l.base, l.size, libc::PROT_READ | libc::PROT_WRITE);

        // Async write protection over the same memory.
        let t = Instant::now();
        let reg = uffd.register(l.base, l.total());
        println!(
            "uffd: register {} MiB over {} VMAs: {} in {:.2} ms; {} VMAs after",
            l.total() / MIB,
            vma_count(),
            match &reg { Ok(io) => format!("ok, WRITEPROTECT ioctl {}", yn(io & IOCTL_WRITEPROTECT_BIT != 0)), Err(e) => e.clone() },
            ms(t.elapsed()),
            vma_count()
        );
        if reg.is_err() {
            return;
        }
        let rss0 = rss_mib();
        let t = Instant::now();
        pm.arm(l.base, l.total()).unwrap();
        let first = t.elapsed();
        let t = Instant::now();
        pm.arm(l.base, l.total()).unwrap();
        println!(
            "uffd: first arm (markers everywhere) {:.2} ms, a second arm with nothing written {:.2} ms; RSS {rss0:.0} -> {:.0} MiB; {}",
            ms(first),
            ms(t.elapsed()),
            rss_mib(),
            status_line("VmPTE:")
        );
        let mut bits = vec![0u64; l.total() / BLOCK / 64 + 1];
        let t = Instant::now();
        let calls0 = pm.calls;
        pm.written(l.base, l.total(), l.base, &mut bits).unwrap();
        println!("uffd: one asking over all {} MiB, nothing written: {:.3} ms in {} ioctl", l.total() / MIB, ms(t.elapsed()), pm.calls - calls0);
        for full in [false, true] {
            for mode in [Mode::UffdWhole, Mode::UffdAsk(2126)] {
                let s = frames(&l, &sh, mode, nframes, full, &mut pm).unwrap();
                report(size_mib, if mode == Mode::UffdWhole { "uffd 1 ask" } else { "uffd 2126" }, full, &s);
            }
        }
        report_concurrent("uffd", Mode::UffdWhole, &l, &mut pm);
        sh.stop.store(true, Ordering::Release);
        sh.start.wait();
        for h in hs {
            h.join().unwrap();
        }

        // (1) Aliases.
        let (pb, alias_at) = l.aliased().expect("an aliased touched block");
        let pool_at = l.addr(pb);
        let check = |what: &str, write: &dyn Fn(), pm: &mut Pagemap| {
            pm.arm(l.base, l.total()).unwrap();
            write();
            println!(
                "alias: {what}: written through the pool view {}, through the alias {}",
                show(pm.any_written(pool_at, BLOCK, WP)),
                show(pm.any_written(alias_at, BLOCK, WP))
            );
        };
        check("a user write through the pool view", &|| write64(pool_at + 64, 5), &mut pm);
        check("a user write through the alias", &|| write64(alias_at + 64, 6), &mut pm);
        let src = source_file();
        check("read(2) through the alias", &|| {
            // SAFETY: probe memory.
            unsafe { libc::pread(src, alias_at as *mut c_void, PAGE, 0) };
        }, &mut pm);
        println!("alias: same bytes: {}", yn(read64(pool_at) == read64(alias_at)));

        // (3) Kernel writes.
        let src_buf = vec![0xEEu8; PAGE];
        let ring = match Ring::new() {
            Ok(r) => Some(r),
            Err(e) => {
                println!("io_uring: {e}");
                None
            }
        };
        let direct = direct_file(&direct_dir);
        let pool_b = l.pool_block(3);
        let priv_b = l.private_block();
        for (name, w) in kernel_writers(src, &src_buf, ring.as_ref(), direct) {
            let mut line = format!("kernel write {name:<20}:");
            for (kind, at) in [("pool", l.addr(pool_b)), ("private", l.addr(priv_b)), ("alias", alias_at)] {
                pm.arm(l.base, l.total()).unwrap();
                let res = w(at + PAGE);
                line += &format!(
                    " {kind} {} tracked {};",
                    match res { Ok(()) => "ok".into(), Err(e) => e },
                    show(pm.any_written(at, BLOCK, WP))
                );
            }
            println!("{line}");
        }
        // Pinned buffers: registered (pinned) before the arm, written after.
        if ring.is_some() {
            for (kind, at) in [("pool", l.addr(l.pool_block(5))), ("private", l.addr(l.private_block() + every))] {
                if at >= l.base + l.size {
                    continue;
                }
                // One buffer table per ring.
                let Ok(r) = Ring::new() else { break };
                let line = match r.register(at, PAGE) {
                    Ok(()) => {
                        pm.arm(l.base, l.total()).unwrap();
                        let n = r.read(IORING_OP_READ_FIXED, 0, src, at, PAGE as u32);
                        format!("read {n}, tracked {}", show(pm.any_written(at, BLOCK, WP)))
                    }
                    Err(e) => e,
                };
                println!("kernel write io_uring READ_FIXED (pinned before the arm) {kind}: {line}");
            }
        }

        // Remaps, protection changes, decommits on registered memory.
        {
            let b = l.pool_block(7);
            let at = l.addr(b);
            pm.arm(l.base, l.total()).unwrap();
            let other = (l.offset_of[b] as usize + 1) % (l.pool_len / BLOCK);
            mmap(at, BLOCK, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, l.memfd, other * BLOCK).unwrap();
            println!(
                "remap (MAP_FIXED, as phys_map): asking the block with CHECK_WPASYNC: {}; without: written {}; asking the whole range with CHECK_WPASYNC: {}",
                show(pm.any_written(at, BLOCK, WP)),
                show(pm.any_written(at, BLOCK, 0)),
                show(pm.any_written(l.base, l.total(), WP))
            );
            uffd.register(at, BLOCK).unwrap();
            println!(
                "remap then UFFDIO_REGISTER: the block (now other bytes) reads written {}; after arming and a write {}",
                show(pm.any_written(at, BLOCK, WP)),
                {
                    pm.arm(at, BLOCK).unwrap();
                    write64(at + 8, 9);
                    show(pm.any_written(at, BLOCK, WP))
                }
            );
            let p = l.addr(l.private_block());
            pm.arm(l.base, l.total()).unwrap();
            mprotect(p, BLOCK, libc::PROT_READ);
            mprotect(p, BLOCK, libc::PROT_READ | libc::PROT_WRITE);
            let quiet = pm.any_written(p, BLOCK, WP);
            write64(p + 8, 3);
            println!(
                "mprotect R then RW on armed private memory: reads written {} before a write, {} after; CHECK_WPASYNC over the whole range then ok {}",
                show(quiet),
                show(pm.any_written(p, BLOCK, WP)),
                show(pm.any_written(l.base, l.total(), WP).map(|_| true))
            );
            pm.arm(l.base, l.total()).unwrap();
            // SAFETY: probe memory (MEM_DECOMMIT's madvise).
            unsafe { libc::madvise(p as *mut c_void, BLOCK, libc::MADV_DONTNEED) };
            println!(
                "MADV_DONTNEED on armed private memory (bytes now zero): reads written {}",
                show(pm.any_written(p, BLOCK, WP))
            );
        }

        // Huge pages on private memory.
        {
            let len = 32 * MIB;
            let raw = mmap(0, len + 2 * MIB, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0).unwrap();
            let at = raw.next_multiple_of(2 * MIB);
            // SAFETY: ours.
            unsafe { libc::madvise(at as *mut c_void, len, libc::MADV_HUGEPAGE) };
            for p in (0..len).step_by(PAGE) {
                write64(at + p, 1);
            }
            let huge = |pm: &mut Pagemap| {
                let mut n = 0;
                let _ = pm.scan(at, len, 0, PAGE_IS_HUGE, PAGE_IS_HUGE, true, |s, e, _| n += e - s);
                n / MIB
            };
            let before = huge(&mut pm);
            uffd.register(at, len).unwrap();
            pm.arm(at, len).unwrap();
            let after_arm = huge(&mut pm);
            let t = Instant::now();
            write64(at + 5 * MIB + 8, 2);
            let fault = t.elapsed();
            let mut regions = vec![];
            pm.scan(at, len, WP, PAGE_IS_WRITTEN, PAGE_IS_WRITTEN | PAGE_IS_HUGE, true, |s, e, c| regions.push((e - s, c & PAGE_IS_HUGE != 0))).unwrap();
            println!(
                "THP private: {before} MiB huge after touching, {after_arm} after arming, {} after one write ({:.1} us); written regions {regions:?}",
                huge(&mut pm),
                fault.as_nanos() as f64 / 1e3
            );
        }
        let _ = (PAGE_IS_WPALLOWED, PAGE_IS_PRESENT);
        println!("done; RSS {:.0} MiB", rss_mib());
    }

    // ----------------------------------------------------------- soft-dirty

    fn soft_dirty(size: usize, every: usize) {
        let l = match Layout::new(size, every, false) {
            Ok(l) => l,
            Err(e) => {
                println!("layout: {e}");
                return;
            }
        };
        let mut pm = Pagemap::open();
        let clear = || -> Result<Duration, String> {
            let t = Instant::now();
            std::fs::write("/proc/self/clear_refs", "4").map_err(|e| format!("clear_refs: {e}"))?;
            Ok(t.elapsed())
        };
        let pagemap_fd = pm.fd;
        let dirty = |at: usize| -> bool {
            let mut e = 0u64;
            // SAFETY: 8 bytes into e.
            unsafe { libc::pread(pagemap_fd, (&mut e as *mut u64).cast(), 8, (at / PAGE * 8) as libc::off_t) };
            e >> 55 & 1 != 0
        };
        println!("soft-dirty: {} MiB mapped, RSS {:.0} MiB, {} VMAs", l.total() / MIB, rss_mib(), vma_count());
        match clear() {
            Ok(d) => println!("soft-dirty: clear_refs 4 (the whole process) {:.2} ms", ms(d)),
            Err(e) => {
                println!("soft-dirty: {e}");
                return;
            }
        }
        let (pb, alias_at) = l.aliased().expect("aliased");
        let priv_b = l.private_block();
        let src = source_file();
        let src_buf = vec![0xEEu8; PAGE];
        let control = l.addr(l.pool_block(9));
        let _ = clear();
        write64(l.addr(pb) + 8, 4);
        println!(
            "soft-dirty: user write through the pool view: pool page {}, alias page {}; control page {}",
            yn(dirty(l.addr(pb))),
            yn(dirty(alias_at)),
            yn(dirty(control))
        );
        let _ = clear();
        write64(l.addr(priv_b) + 8, 4);
        println!("soft-dirty: user write private: {}", yn(dirty(l.addr(priv_b))));
        for (name, w) in kernel_writers(src, &src_buf, None, None) {
            let mut line = format!("soft-dirty: kernel write {name:<18}:");
            for (kind, at) in [("pool", l.addr(l.pool_block(3)) + PAGE), ("private", l.addr(priv_b) + PAGE)] {
                let _ = clear();
                let r = w(at);
                line += &format!(" {kind} {} dirty {};", if r.is_ok() { "ok" } else { "failed" }, yn(dirty(at)));
            }
            println!("{line}");
        }
        // Remap: a fresh VMA counts dirty as a whole (VM_SOFTDIRTY).
        let _ = clear();
        let b = l.pool_block(7);
        mmap(l.addr(b), BLOCK, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, l.memfd, 0).unwrap();
        println!("soft-dirty: a remapped block reads dirty {} (untouched since)", yn(dirty(l.addr(b))));
        // Cost of reading: pagemap entries and PAGEMAP_SCAN by category.
        let _ = clear();
        let touched = Arc::new(l.touched.clone());
        let mut rng = Rng(77);
        for _ in 0..500 {
            write64(l.addr(touched[rng.below(touched.len())]) + 8, 1);
        }
        let n = l.total() / PAGE;
        let mut buf = vec![0u64; n];
        let t = Instant::now();
        // SAFETY: n entries into buf.
        let got = unsafe { libc::pread(pagemap_fd, buf.as_mut_ptr().cast(), n * 8, (l.base / PAGE * 8) as libc::off_t) };
        let read_t = t.elapsed();
        let dirty_pages = buf.iter().filter(|e| *e >> 55 & 1 != 0).count();
        let t = Instant::now();
        let mut scan_pages = 0;
        let r = pm.scan(l.base, l.total(), 0, PAGE_IS_SOFT_DIRTY, PAGE_IS_SOFT_DIRTY, true, |s, e, _| scan_pages += (e - s) / PAGE);
        let scan_t = t.elapsed();
        let clear_t = clear().unwrap_or_default();
        println!(
            "soft-dirty cost over {} MiB: pagemap read {:.2} ms ({} bytes, {dirty_pages} pages dirty), PAGEMAP_SCAN PAGE_IS_SOFT_DIRTY {:.2} ms ({scan_pages} pages{}), clear_refs {:.2} ms; RSS {:.0} MiB",
            l.total() / MIB,
            ms(read_t),
            got,
            ms(scan_t),
            match r { Ok(()) => String::new(), Err(e) => format!(", {e}") },
            ms(clear_t),
            rss_mib()
        );
    }
}
