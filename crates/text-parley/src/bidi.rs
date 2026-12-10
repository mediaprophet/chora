use browser_abi::style::TextDirection;
use core::ops::Range;
use unicode_bidi::{BidiInfo, LTR_LEVEL, Level, RTL_LEVEL};

/// Visual run produced by UAX #9 bidirectional reordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BidiVisualRun {
    /// Byte range within the paragraph.
    pub byte_range: Range<usize>,
    /// Resolved UAX #9 embedding level (even = LTR, odd = RTL).
    pub level: u8,
    /// `true` if this run flows right-to-left.
    pub is_rtl: bool,
    /// Logical slice of the paragraph (`&paragraph[byte_range]`).
    pub logical_text: String,
}

/// Resolved bidirectional paragraph with visual run order and reordered display string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BidiParagraph {
    pub base_direction: TextDirection,
    pub base_level: u8,
    pub visual_runs: Vec<BidiVisualRun>,
    pub visual_text: String,
}

/// Resolves UAX #9 bidirectional runs with an explicit base paragraph direction.
pub fn resolve_bidi_runs(text: &str, base_direction: TextDirection) -> BidiParagraph {
    let level = match base_direction {
        TextDirection::Ltr => Some(LTR_LEVEL),
        TextDirection::Rtl => Some(RTL_LEVEL),
    };
    resolve_with_level(text, level)
}

/// Resolves UAX #9 bidirectional runs using automatic first-strong paragraph direction detection.
pub fn resolve_bidi_runs_auto(text: &str) -> BidiParagraph {
    resolve_with_level(text, None)
}

fn resolve_with_level(text: &str, default_level: Option<Level>) -> BidiParagraph {
    if text.is_empty() {
        let base_dir = match default_level {
            Some(l) if l.is_rtl() => TextDirection::Rtl,
            _ => TextDirection::Ltr,
        };
        return BidiParagraph {
            base_direction: base_dir,
            base_level: default_level.map_or(0, |l| l.number()),
            visual_runs: Vec::new(),
            visual_text: String::new(),
        };
    }

    let bidi_info = BidiInfo::new(text, default_level);
    let mut visual_runs = Vec::new();
    let mut visual_text = String::with_capacity(text.len());
    let mut base_level = default_level.map_or(0, |l| l.number());
    let mut base_direction = match default_level {
        Some(l) if l.is_rtl() => TextDirection::Rtl,
        _ => TextDirection::Ltr,
    };

    for (idx, para) in bidi_info.paragraphs.iter().enumerate() {
        if idx == 0 {
            base_level = para.level.number();
            base_direction = if para.level.is_rtl() {
                TextDirection::Rtl
            } else {
                TextDirection::Ltr
            };
        } else {
            visual_text.push('\n');
        }

        let range = para.range.clone();
        let (levels, runs) = bidi_info.visual_runs(para, range.clone());
        for run in runs {
            let level = levels[run.start].number();
            let is_rtl = levels[run.start].is_rtl();
            let slice = text.get(run.clone()).unwrap_or("");
            visual_runs.push(BidiVisualRun {
                byte_range: run,
                level,
                is_rtl,
                logical_text: slice.to_string(),
            });
        }
        visual_text.push_str(&bidi_info.reorder_line(para, range));
    }

    BidiParagraph {
        base_direction,
        base_level,
        visual_runs,
        visual_text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_arabic_and_latin_bidi_reorders_visual_runs() {
        let text = "Hello مرحبا World";
        let ltr = resolve_bidi_runs(text, TextDirection::Ltr);
        assert_eq!(ltr.base_direction, TextDirection::Ltr);
        assert_eq!(ltr.base_level, 0);
        assert!(ltr.visual_runs.len() >= 3);
        assert!(!ltr.visual_runs[0].is_rtl);
        assert!(ltr.visual_runs.iter().any(|r| r.is_rtl));

        // Explicit RTL paragraph reverses run order: "World" -> "مرحبا" -> "Hello"
        let rtl = resolve_bidi_runs(text, TextDirection::Rtl);
        assert_eq!(rtl.base_direction, TextDirection::Rtl);
        assert_eq!(rtl.base_level, 1);
        assert_eq!(
            rtl.visual_runs.first().map(|r| r.logical_text.trim()),
            Some("World")
        );
        assert_eq!(
            rtl.visual_runs.last().map(|r| r.logical_text.trim()),
            Some("Hello")
        );
    }

    #[test]
    fn auto_detects_rtl_paragraph_and_reorders_digits() {
        let text = "مرحبا 123";
        let auto = resolve_bidi_runs_auto(text);
        assert_eq!(auto.base_direction, TextDirection::Rtl);
        assert_eq!(auto.base_level, 1);
        assert!(auto.visual_runs.iter().any(|r| r.is_rtl));
        assert!(
            auto.visual_runs
                .iter()
                .any(|r| !r.is_rtl && r.logical_text.contains("123"))
        );
    }
}
