use crate::types::{
    FontStyleMode, LayoutSize, TextAlignMode, TextDirection, TextLayoutStyle, WhiteSpaceMode,
};
use parley::{
    Alignment, AlignmentOptions, FontContext, FontFamily, FontStyle, FontWeight, Layout,
    LayoutContext, LineHeight, StyleProperty, TextWrapMode, WhiteSpaceCollapse,
};
use std::borrow::Cow;

/// Single laid-out line of text returned by [`TextMeasurer::measure_text`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredLine {
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    /// Baseline offset relative to the top of this line (`y`).
    pub baseline: f32,
}

/// Complete measured text result returned by [`TextMeasurer::measure_text`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeasuredText {
    pub size: LayoutSize,
    pub first_baseline: Option<f32>,
    pub lines: Vec<MeasuredLine>,
}

/// Abstract text shaping & measurement interface for IFC and intrinsic sizing.
pub trait TextMeasurer {
    fn measure_text(
        &mut self,
        text: &str,
        style: &TextLayoutStyle,
        max_width: Option<f32>,
    ) -> MeasuredText;

    fn measure_advance(&mut self, text: &str, style: &TextLayoutStyle) -> f32 {
        self.measure_text(text, style, None).size.width
    }
}

/// Collapses/normalizes whitespace according to CSS Text Level 3 `white-space`.
pub fn normalize_whitespace(text: &str, mode: WhiteSpaceMode) -> String {
    match mode {
        WhiteSpaceMode::Pre | WhiteSpaceMode::PreWrap | WhiteSpaceMode::BreakSpaces => {
            text.to_string()
        }
        WhiteSpaceMode::PreLine => {
            let mut out = String::with_capacity(text.len());
            let mut in_space = false;
            for ch in text.chars() {
                if ch == '\n' {
                    while out.ends_with(' ') {
                        out.pop();
                    }
                    out.push('\n');
                    in_space = false;
                } else if ch == ' ' || ch == '\t' || ch == '\r' {
                    if !in_space && !out.ends_with('\n') {
                        out.push(' ');
                        in_space = true;
                    }
                } else {
                    out.push(ch);
                    in_space = false;
                }
            }
            out
        }
        WhiteSpaceMode::Normal | WhiteSpaceMode::Nowrap => {
            let mut out = String::with_capacity(text.len());
            let mut in_space = false;
            for ch in text.chars() {
                if ch.is_ascii_whitespace() {
                    if !in_space {
                        out.push(' ');
                        in_space = true;
                    }
                } else {
                    out.push(ch);
                    in_space = false;
                }
            }
            out
        }
    }
}

/// Production text measurer backed by `parley 0.13.0` (`FontContext` + `LayoutContext`).
pub struct ParleyTextMeasurer {
    font_cx: FontContext,
    layout_cx: LayoutContext<()>,
}

impl Default for ParleyTextMeasurer {
    fn default() -> Self {
        Self::new()
    }
}

impl ParleyTextMeasurer {
    pub fn new() -> Self {
        Self {
            font_cx: FontContext::new(),
            layout_cx: LayoutContext::new(),
        }
    }
}

impl TextMeasurer for ParleyTextMeasurer {
    fn measure_text(
        &mut self,
        text: &str,
        style: &TextLayoutStyle,
        max_width: Option<f32>,
    ) -> MeasuredText {
        let normalized = normalize_whitespace(text, style.white_space);
        if normalized.is_empty() {
            return MeasuredText::default();
        }

        let mut builder = self
            .layout_cx
            .ranged_builder(&mut self.font_cx, &normalized, 1.0, true);

        let font_size = style.font_size_px.max(1.0);
        let line_height = style.line_height_px.max(font_size);
        builder.push_default(StyleProperty::FontSize(font_size));
        builder.push_default(StyleProperty::FontWeight(FontWeight::new(
            style.font_weight as f32,
        )));
        let parley_style = match style.font_style {
            FontStyleMode::Normal => FontStyle::Normal,
            FontStyleMode::Italic => FontStyle::Italic,
            FontStyleMode::Oblique(deg) => FontStyle::Oblique(deg),
        };
        builder.push_default(StyleProperty::FontStyle(parley_style));
        builder.push_default(StyleProperty::LineHeight(LineHeight::Absolute(line_height)));

        if !style.font_family.is_empty() {
            let joined = style.font_family.join(", ");
            builder.push_default(StyleProperty::FontFamily(FontFamily::Source(Cow::Owned(
                joined,
            ))));
        }

        let wrap_mode = match style.white_space {
            WhiteSpaceMode::Nowrap | WhiteSpaceMode::Pre => TextWrapMode::NoWrap,
            WhiteSpaceMode::Normal
            | WhiteSpaceMode::PreWrap
            | WhiteSpaceMode::PreLine
            | WhiteSpaceMode::BreakSpaces => TextWrapMode::Wrap,
        };
        builder.push_default(StyleProperty::TextWrapMode(wrap_mode));

        let ws_collapse = if normalized.chars().all(|c| c.is_whitespace()) {
            WhiteSpaceCollapse::Preserve
        } else {
            match style.white_space {
                WhiteSpaceMode::Normal | WhiteSpaceMode::Nowrap => WhiteSpaceCollapse::Collapse,
                WhiteSpaceMode::PreLine => WhiteSpaceCollapse::PreserveBreaks,
                WhiteSpaceMode::Pre | WhiteSpaceMode::PreWrap => WhiteSpaceCollapse::Preserve,
                WhiteSpaceMode::BreakSpaces => WhiteSpaceCollapse::BreakSpaces,
            }
        };
        builder.push_default(StyleProperty::WhiteSpaceCollapse(ws_collapse));

        let mut layout: Layout<()> = builder.build(&normalized);
        let alignment = match (style.text_align, style.direction) {
            (TextAlignMode::Center, _) => Alignment::Center,
            (TextAlignMode::Left, _) => Alignment::Left,
            (TextAlignMode::Right, _) => Alignment::Right,
            (TextAlignMode::Justify, _) => Alignment::Justify,
            (TextAlignMode::End, _) => Alignment::End,
            (TextAlignMode::Start | TextAlignMode::MatchParent, TextDirection::Ltr) => {
                Alignment::Start
            }
            (TextAlignMode::Start | TextAlignMode::MatchParent, TextDirection::Rtl) => {
                Alignment::End
            }
        };
        layout.set_alignment(alignment, AlignmentOptions::default());

        let effective_max = match wrap_mode {
            TextWrapMode::NoWrap => None,
            TextWrapMode::Wrap => max_width.map(|w| w.max(0.0)),
        };
        layout.break_all_lines(effective_max);

        let mut lines = Vec::new();
        for line in layout.lines() {
            let range = line.text_range();
            let line_text = normalized.get(range).unwrap_or("").to_string();
            let m = line.metrics();
            lines.push(MeasuredLine {
                text: line_text,
                x: m.offset + m.inline_min_coord,
                y: m.block_min_coord,
                width: m.advance,
                height: m.line_height,
                baseline: m.baseline - m.block_min_coord,
            });
        }

        let first_baseline = layout.first_baseline();
        MeasuredText {
            size: LayoutSize {
                width: layout.width(),
                height: layout.height(),
            },
            first_baseline,
            lines,
        }
    }
}

/// Deterministic monospace text measurer for CI snapshot reproducibility across platforms.
#[derive(Clone, Debug, Default)]
pub struct DeterministicTestMeasurer {
    /// Width-to-font-size ratio per character (default `0.6`).
    pub char_width_ratio: f32,
}

impl DeterministicTestMeasurer {
    pub const fn new() -> Self {
        Self {
            char_width_ratio: 0.6,
        }
    }

    #[inline]
    fn ratio(&self) -> f32 {
        if self.char_width_ratio > 0.0 {
            self.char_width_ratio
        } else {
            0.6
        }
    }
}

impl TextMeasurer for DeterministicTestMeasurer {
    fn measure_text(
        &mut self,
        text: &str,
        style: &TextLayoutStyle,
        max_width: Option<f32>,
    ) -> MeasuredText {
        let normalized = normalize_whitespace(text, style.white_space);
        if normalized.is_empty() {
            return MeasuredText::default();
        }

        let font_size = style.font_size_px.max(1.0);
        let char_w = font_size * self.ratio();
        let line_h = style.line_height_px.max(font_size);
        let baseline = font_size * 0.8;
        let can_wrap = !matches!(
            style.white_space,
            WhiteSpaceMode::Nowrap | WhiteSpaceMode::Pre
        );
        let max_w = if can_wrap { max_width } else { None };

        let mut lines = Vec::new();
        let mut cur_y = 0.0_f32;
        let mut max_line_w = 0.0_f32;

        for paragraph in normalized.split('\n') {
            if paragraph.is_empty() {
                lines.push(MeasuredLine {
                    text: String::new(),
                    x: 0.0,
                    y: cur_y,
                    width: 0.0,
                    height: line_h,
                    baseline,
                });
                cur_y += line_h;
                continue;
            }

            if let Some(limit) = max_w {
                let mut current = String::new();
                let mut cur_w = 0.0_f32;
                let tokens = split_words_preserving_spaces(paragraph);

                for tok in tokens {
                    let tok_w = tok.chars().count() as f32 * char_w;
                    let trimmed_is_ws = tok.chars().all(|c| c == ' ');
                    if current.is_empty() && trimmed_is_ws {
                        continue;
                    }
                    if !current.is_empty() && !trimmed_is_ws && cur_w + tok_w > limit + 0.01 {
                        let trimmed = current.trim_end_matches(' ').to_string();
                        let w = trimmed.chars().count() as f32 * char_w;
                        max_line_w = max_line_w.max(w);
                        lines.push(MeasuredLine {
                            text: trimmed,
                            x: 0.0,
                            y: cur_y,
                            width: w,
                            height: line_h,
                            baseline,
                        });
                        cur_y += line_h;
                        current.clear();
                        cur_w = 0.0;
                    }
                    current.push_str(tok);
                    cur_w += tok_w;
                }

                if !current.is_empty() {
                    let trimmed = current.trim_end_matches(' ').to_string();
                    let w = trimmed.chars().count() as f32 * char_w;
                    max_line_w = max_line_w.max(w);
                    lines.push(MeasuredLine {
                        text: trimmed,
                        x: 0.0,
                        y: cur_y,
                        width: w,
                        height: line_h,
                        baseline,
                    });
                    cur_y += line_h;
                }
            } else {
                let w = paragraph.chars().count() as f32 * char_w;
                max_line_w = max_line_w.max(w);
                lines.push(MeasuredLine {
                    text: paragraph.to_string(),
                    x: 0.0,
                    y: cur_y,
                    width: w,
                    height: line_h,
                    baseline,
                });
                cur_y += line_h;
            }
        }

        // Apply horizontal alignment when max_width is given
        if let Some(limit) = max_width {
            for line in &mut lines {
                let remaining = (limit - line.width).max(0.0);
                line.x = match (style.text_align, style.direction) {
                    (TextAlignMode::Center, _) => remaining * 0.5,
                    (TextAlignMode::Right, _)
                    | (TextAlignMode::End, TextDirection::Ltr)
                    | (TextAlignMode::Start | TextAlignMode::MatchParent, TextDirection::Rtl) => {
                        remaining
                    }
                    _ => 0.0,
                };
            }
        }

        let first_baseline = lines.first().map(|l| l.y + l.baseline);
        MeasuredText {
            size: LayoutSize {
                width: max_line_w,
                height: cur_y,
            },
            first_baseline,
            lines,
        }
    }
}

fn split_words_preserving_spaces(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut prev_space: Option<bool> = None;

    for (idx, ch) in s.char_indices() {
        let is_sp = ch == ' ';
        if let Some(ps) = prev_space
            && ps != is_sp
        {
            out.push(&s[start..idx]);
            start = idx;
        }
        prev_space = Some(is_sp);
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_measurer_wraps_and_aligns() {
        let mut measurer = DeterministicTestMeasurer::new();
        let style = TextLayoutStyle {
            font_size_px: 10.0,
            line_height_px: 14.0,
            text_align: TextAlignMode::Center,
            ..Default::default()
        };
        // Each char = 6px. "hello world" = 66px; at max_width=40px wraps to 2 lines ("hello", "world")
        let measured = measurer.measure_text("hello   world", &style, Some(40.0));
        assert_eq!(measured.lines.len(), 2);
        assert_eq!(measured.lines[0].text, "hello");
        assert_eq!(measured.lines[0].width, 30.0);
        assert_eq!(measured.lines[0].x, 5.0);
        assert_eq!(measured.lines[1].text, "world");
        assert_eq!(measured.lines[1].y, 14.0);
        assert_eq!(measured.size.height, 28.0);
        assert_eq!(measured.first_baseline, Some(8.0));
    }

    #[test]
    fn parley_measurer_shapes_basic_text() {
        let mut measurer = ParleyTextMeasurer::new();
        let style = TextLayoutStyle::default();
        let measured = measurer.measure_text("Clean-room layout text", &style, Some(120.0));
        assert!(!measured.lines.is_empty());
        assert!(measured.size.width > 0.0);
        assert!(measured.size.height > 0.0);
    }
}
