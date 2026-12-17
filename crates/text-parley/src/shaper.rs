use std::borrow::Cow;
use std::sync::Arc;

use browser_abi::style::TextDirection;
use harfrust::{
    Buffer, Direction as HarfDirection, Font as HarfFont, ShapeOptions, ShaperFont,
    shape as harf_shape,
};
use layout_fc::text::{MeasuredLine, MeasuredText, TextMeasurer, normalize_whitespace};
use layout_fc::types::{FontStyleMode, LayoutSize, TextAlignMode, TextLayoutStyle, WhiteSpaceMode};
use parley::{
    Alignment, AlignmentOptions, FontContext, FontFamily, FontStyle, FontWeight, Layout,
    LayoutContext, LineHeight, PositionedLayoutItem, StyleProperty, TextWrapMode,
    WhiteSpaceCollapse,
};

use crate::bidi::{BidiParagraph, resolve_bidi_runs};
use crate::fallback::{FallbackResolution, FontFallbackResolver};

/// Single positioned glyph produced by shaping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapedGlyph {
    pub glyph_id: u32,
    pub x: f32,
    pub y: f32,
    pub advance: f32,
}

/// Positioned glyph run with backing font blob and normalized variation coordinates.
#[derive(Clone, Debug)]
pub struct ShapedGlyphRun {
    pub font_id: u64,
    pub font_index: u32,
    pub font_bytes: Arc<[u8]>,
    pub font_size_px: f32,
    pub normalized_coords: Vec<i16>,
    pub is_rtl: bool,
    pub offset: f32,
    pub baseline: f32,
    pub advance: f32,
    pub glyphs: Vec<ShapedGlyph>,
}

/// Single shaped line containing both layout metrics and positioned [`ShapedGlyphRun`]s.
#[derive(Clone, Debug)]
pub struct ShapedLine {
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub baseline: f32,
    pub runs: Vec<ShapedGlyphRun>,
}

/// Full shaped text output combining [`MeasuredText`] parity with glyph runs for GPU/PDF export.
#[derive(Clone, Debug, Default)]
pub struct ShapedText {
    pub size: LayoutSize,
    pub first_baseline: Option<f32>,
    pub lines: Vec<ShapedLine>,
}

impl ShapedText {
    /// Converts this shaped output into `layout_fc::text::MeasuredText`.
    pub fn to_measured_text(&self) -> MeasuredText {
        MeasuredText {
            size: self.size,
            first_baseline: self.first_baseline,
            lines: self
                .lines
                .iter()
                .map(|l| MeasuredLine {
                    text: l.text.clone(),
                    x: l.x,
                    y: l.y,
                    width: l.width,
                    height: l.height,
                    baseline: l.baseline,
                })
                .collect(),
        }
    }
}

/// Unified text shaping engine wrapping `parley 0.13.0`, `fontique 0.13.0`, `harfrust 0.15.0`,
/// and `unicode-bidi 0.3.18`.
pub struct ParleyShapeEngine {
    pub font_cx: FontContext,
    pub layout_cx: LayoutContext<()>,
}

impl Default for ParleyShapeEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ParleyShapeEngine {
    pub fn new() -> Self {
        Self {
            font_cx: FontContext::new(),
            layout_cx: LayoutContext::new(),
        }
    }

    /// Resolves UAX #9 bidi runs for `text` under `direction`.
    pub fn resolve_bidi(&self, text: &str, direction: TextDirection) -> BidiParagraph {
        resolve_bidi_runs(text, direction)
    }

    /// Resolves a CSS font-family fallback chain using `fontique`.
    pub fn resolve_fallback(
        &mut self,
        families: &[String],
        weight: u16,
        style: FontStyleMode,
        probe_char: Option<char>,
    ) -> FallbackResolution {
        FontFallbackResolver::resolve(
            &mut self.font_cx.collection,
            &mut self.font_cx.source_cache,
            families,
            weight,
            style,
            probe_char,
        )
    }

    /// Shapes `text` directly with `harfrust` using raw OpenType font bytes.
    pub fn shape_with_harfrust(
        font_bytes: &[u8],
        font_index: u32,
        font_size_px: f32,
        text: &str,
        is_rtl: bool,
    ) -> Option<Vec<ShapedGlyph>> {
        let font = HarfFont::new(font_bytes.to_vec(), font_index)?;
        let shaper_font = ShaperFont::new(&font);
        let mut buffer = Buffer::new();
        buffer.push_str(text);
        buffer.guess_segment_properties();
        buffer.set_direction(if is_rtl {
            HarfDirection::RightToLeft
        } else {
            HarfDirection::LeftToRight
        });

        harf_shape(&shaper_font, &mut buffer, ShapeOptions::default()).ok()?;
        let upem = f32::from(font.units_per_em()).max(1.0);
        let scale = font_size_px / upem;

        let mut cursor_x = 0.0_f32;
        let mut out = Vec::with_capacity(buffer.len());
        for (info, pos) in buffer
            .glyph_infos()
            .iter()
            .zip(buffer.glyph_positions().iter())
        {
            let x = cursor_x + (pos.x_offset as f32) * scale;
            let y = (pos.y_offset as f32) * scale;
            let adv = (pos.x_advance as f32) * scale;
            out.push(ShapedGlyph {
                glyph_id: info.glyph_id,
                x,
                y,
                advance: adv,
            });
            cursor_x += adv;
        }
        Some(out)
    }

    /// Shapes and breaks `text` into positioned lines and OpenType glyph runs.
    pub fn shape_text(
        &mut self,
        text: &str,
        style: &TextLayoutStyle,
        max_width: Option<f32>,
    ) -> ShapedText {
        let normalized = normalize_whitespace(text, style.white_space);
        if normalized.is_empty() {
            return ShapedText::default();
        }

        let mut builder = self
            .layout_cx
            .ranged_builder(&mut self.font_cx, &normalized, 1.0, true);

        let font_size = style.font_size_px.max(1.0);
        let line_height = style.line_height_px.max(font_size);
        builder.push_default(StyleProperty::FontSize(font_size));
        builder.push_default(StyleProperty::FontWeight(FontWeight::new(f32::from(
            style.font_weight,
        ))));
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
            let mut runs = Vec::new();

            for item in line.items() {
                if let PositionedLayoutItem::GlyphRun(glyph_run) = item {
                    let run = glyph_run.run();
                    let font = run.font();
                    let font_bytes: Arc<[u8]> = Arc::from(font.data.as_ref());
                    let glyphs = glyph_run
                        .positioned_glyphs()
                        .map(|g| ShapedGlyph {
                            glyph_id: g.id,
                            x: g.x,
                            y: g.y,
                            advance: g.advance,
                        })
                        .collect();
                    runs.push(ShapedGlyphRun {
                        font_id: font.data.id(),
                        font_index: font.index,
                        font_bytes,
                        font_size_px: run.font_size(),
                        normalized_coords: run
                            .normalized_coords()
                            .iter()
                            .map(|c| c.to_bits())
                            .collect(),
                        is_rtl: run.is_rtl(),
                        offset: glyph_run.offset(),
                        baseline: glyph_run.baseline(),
                        advance: glyph_run.advance(),
                        glyphs,
                    });
                }
            }

            lines.push(ShapedLine {
                text: line_text,
                x: m.offset + m.inline_min_coord,
                y: m.block_min_coord,
                width: m.advance,
                height: m.line_height,
                baseline: m.baseline - m.block_min_coord,
                runs,
            });
        }

        ShapedText {
            size: LayoutSize {
                width: layout.width(),
                height: layout.height(),
            },
            first_baseline: layout.first_baseline(),
            lines,
        }
    }
}

impl TextMeasurer for ParleyShapeEngine {
    fn measure_text(
        &mut self,
        text: &str,
        style: &TextLayoutStyle,
        max_width: Option<f32>,
    ) -> MeasuredText {
        self.shape_text(text, style, max_width).to_measured_text()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use layout_fc::text::ParleyTextMeasurer;

    #[test]
    fn shape_engine_matches_parley_text_measurer_parity() {
        let mut engine = ParleyShapeEngine::new();
        let mut baseline_measurer = ParleyTextMeasurer::new();
        let style = TextLayoutStyle {
            font_size_px: 16.0,
            line_height_px: 20.0,
            ..Default::default()
        };

        let text = "Clean-room OpenType glyph shaping and line wrapping";
        let m1 = engine.measure_text(text, &style, Some(160.0));
        let m2 = baseline_measurer.measure_text(text, &style, Some(160.0));

        assert_eq!(m1.lines.len(), m2.lines.len());
        assert!((m1.size.width - m2.size.width).abs() < 0.01);
        assert!((m1.size.height - m2.size.height).abs() < 0.01);
        assert_eq!(m1.first_baseline, m2.first_baseline);
    }

    #[test]
    fn shape_text_extracts_glyphs_and_harfrust_runs_when_system_font_available() {
        let mut engine = ParleyShapeEngine::new();
        let style = TextLayoutStyle::default();
        let shaped = engine.shape_text("Hello World", &style, Some(300.0));
        assert!(!shaped.lines.is_empty());

        let first_run = shaped.lines.iter().flat_map(|l| l.runs.iter()).next();
        if let Some(run) = first_run {
            assert!(!run.glyphs.is_empty());
            assert!(run.advance > 0.0);
            let hr_glyphs = ParleyShapeEngine::shape_with_harfrust(
                &run.font_bytes,
                run.font_index,
                run.font_size_px,
                "Hello",
                false,
            )
            .expect("harfrust should shape resolved font");
            assert_eq!(hr_glyphs.len(), 5);
            assert!(hr_glyphs.iter().all(|g| g.advance >= 0.0));
        }
    }

    #[test]
    fn preserves_space_advance_for_word_separation() {
        let mut engine = ParleyShapeEngine::new();
        let style = TextLayoutStyle {
            font_size_px: 16.0,
            line_height_px: 20.0,
            white_space: WhiteSpaceMode::Normal,
            ..Default::default()
        };
        let space_w = engine.measure_advance(" ", &style);
        assert!(
            space_w > 1.0,
            "standalone ASCII space must keep positive advance under WhiteSpaceMode::Normal, got {space_w}"
        );
        let word_w = engine.measure_advance("This", &style);
        let two_words_w = engine.measure_advance("This domain", &style);
        let domain_w = engine.measure_advance("domain", &style);
        assert!(
            two_words_w > word_w + domain_w + 0.5,
            "expected word spacing in 'This domain': total={two_words_w}, sum={}",
            word_w + domain_w
        );
    }
}
