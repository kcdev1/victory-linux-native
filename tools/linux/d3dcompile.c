/* Compiles an HLSL compute shader (entry "main", cs_5_1) with
   d3dcompiler_47.dll and writes the DXBC: compile.exe <in.hlsl> <out.dxbc> */
#include <windows.h>
#include <stdio.h>
#include <d3dcompiler.h>

typedef HRESULT (WINAPI *compile_fn)(const void *, SIZE_T, const char *, const void *, void *,
                                     const char *, const char *, UINT, UINT, ID3DBlob **, ID3DBlob **);

int main(int argc, char **argv)
{
    if (argc != 3) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    static char src[65536];
    size_t n = fread(src, 1, sizeof(src), f);
    fclose(f);
    HMODULE m = LoadLibraryA("d3dcompiler_47.dll");
    compile_fn compile = (compile_fn)GetProcAddress(m, "D3DCompile");
    ID3DBlob *code = NULL, *err = NULL;
    HRESULT hr = compile(src, n, "clamp", NULL, NULL, "main", "cs_5_1", 0, 0, &code, &err);
    if (err) fprintf(stderr, "%.*s\n", (int)err->lpVtbl->GetBufferSize(err), (char *)err->lpVtbl->GetBufferPointer(err));
    if (FAILED(hr)) { fprintf(stderr, "D3DCompile failed: 0x%08lx\n", hr); return 1; }
    f = fopen(argv[2], "wb");
    fwrite(code->lpVtbl->GetBufferPointer(code), 1, code->lpVtbl->GetBufferSize(code), f);
    fclose(f);
    printf("wrote %u bytes\n", (unsigned)code->lpVtbl->GetBufferSize(code));
    return 0;
}
