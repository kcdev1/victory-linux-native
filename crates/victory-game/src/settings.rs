//! The game's settings file, `settings/settings.xml` in its persistent local
//! storage (`rage__fwSystemSettingsCollection`).
//!
//! The game writes its output size there (`video/resolutionFullscreen`,
//! 3840x2160 on Series X), but on the console the file does not decide it:
//! a run with 1920x1080 in the file still made a 3840x2160 window. The
//! device takes the current settings' size matched against the game's own
//! mode table ([`crate::modes`], which is what caps the output). The file
//! is kept at the same size so that the settings agree with the output if
//! the game applies them later.
// shortcut: [`set_output_size`] only changes an existing file.

/// Where the file lives in the title's storage (its `Z:` drive).
pub const PATH: &str = "settings/settings.xml";

/// `<width>x<height>`, as one of the sizes the game's own mode table has
/// (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160); other sizes are
/// refused, since the game matches the setting against that table.
pub fn parse_output_size(text: &str) -> Option<(u32, u32)> {
    const MODES: [(u32, u32); 5] = [
        (1280, 720),
        (1664, 936),
        (1920, 1080),
        (2560, 1440),
        (3840, 2160),
    ];
    let (w, h) = text.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    MODES.contains(&size).then_some(size)
}

/// The output size the file holds, if it has one.
pub fn output_size(xml: &str) -> Option<(u32, u32)> {
    let block = block(xml)?;
    let text = &xml[block.clone()];
    Some((value(text, "width")?.1, value(text, "height")?.1))
}

/// The file with its output size set to `size`; `None` if the file has no
/// `resolutionFullscreen` with a width and a height.
pub fn set_output_size(xml: &str, size: (u32, u32)) -> Option<String> {
    let block = block(xml)?;
    let text = &xml[block.clone()];
    let (width, _) = value(text, "width")?;
    let (height, _) = value(text, "height")?;
    let mut edits = [(width, size.0), (height, size.1)];
    edits.sort_by_key(|e| e.0.start);
    let mut out = String::with_capacity(xml.len());
    let mut at = 0;
    for (range, number) in edits {
        let range = block.start + range.start..block.start + range.end;
        out.push_str(&xml[at..range.start]);
        out.push_str(&number.to_string());
        at = range.end;
    }
    out.push_str(&xml[at..]);
    Some(out)
}

/// The text between `<resolutionFullscreen>` and its end tag.
fn block(xml: &str) -> Option<std::ops::Range<usize>> {
    const OPEN: &str = "<resolutionFullscreen>";
    let start = xml.find(OPEN)? + OPEN.len();
    let end = start + xml[start..].find("</resolutionFullscreen>")?;
    Some(start..end)
}

/// The digits of `<name value="N" />` in `text`, and their value.
fn value(text: &str, name: &str) -> Option<(std::ops::Range<usize>, u32)> {
    let tag = format!("<{name} value=\"");
    let start = text.find(&tag)? + tag.len();
    let len = text[start..].find('"')?;
    let number = text[start..start + len].trim().parse().ok()?;
    Some((start..start + len, number))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As the game writes it (CRLF line ends), cut to the parts that matter.
    const FILE: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n\r\n\
        <rage__fwSystemSettingsCollection>\r\n  <video>\r\n\
        \x20   <uiResolution>\r\n      <width value=\"0\" />\r\n      <height value=\"0\" />\r\n    </uiResolution>\r\n\
        \x20   <resolutionFullscreen>\r\n      <width value=\"3840\" />\r\n      <height value=\"2160\" />\r\n    </resolutionFullscreen>\r\n\
        \x20   <vSync value=\"2\" />\r\n  </video>\r\n</rage__fwSystemSettingsCollection>";

    #[test]
    fn the_output_size_is_rewritten_and_nothing_else() {
        assert_eq!(output_size(FILE), Some((3840, 2160)));
        let new = set_output_size(FILE, (1920, 1080)).unwrap();
        assert_eq!(output_size(&new), Some((1920, 1080)));
        assert_eq!(new.len(), FILE.len());
        assert_eq!(new.replace("1920", "3840").replace("1080", "2160"), FILE);
        // The UI resolution (0, automatic) is left alone.
        assert!(new.contains("<uiResolution>\r\n      <width value=\"0\" />"));
        assert_eq!(set_output_size(&new, (3840, 2160)).unwrap(), FILE);
    }

    #[test]
    fn a_file_without_the_setting_is_not_touched() {
        assert_eq!(set_output_size("<video></video>", (1920, 1080)), None);
        assert_eq!(output_size(""), None);
        let open = "<resolutionFullscreen><width value=\"3840\" />";
        assert_eq!(set_output_size(open, (1920, 1080)), None);
    }

    #[test]
    fn only_the_games_own_modes_are_taken() {
        assert_eq!(parse_output_size("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_output_size(" 2560X1440 "), Some((2560, 1440)));
        assert_eq!(parse_output_size("1600x900"), None);
        assert_eq!(parse_output_size("1920"), None);
    }
}
