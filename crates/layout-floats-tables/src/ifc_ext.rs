//! Extended Inline Formatting Context (`10A-3`):
//! - CSS 2.2 §9.2.1.1 block-in-inline anonymous block splitting
//! - Floats declared inside inline spans narrowing current/subsequent lines
//! - Full CSS 2.2 §10.8.1 `vertical-align` (`baseline`, `middle`, `top`, `bottom`, `sub`, `super`, `text-top`, `text-bottom`, `px`)
//! - UAX #9 BiDi run reordering & isolates via `unicode-bidi 0.3.18`
//! - UAX #14 `icu_segmenter 2.3.0` + Kinsoku Shori (`NO_START`/`NO_END`) + Liang TeX hyphenation.

use crate::exclusion::MultiLevelExclusionSpace;
use crate::style_ext::ExtendedStyleMap;
use crate::types::{
    ExtendedNodeProps, ExtendedRunPlacement, LineBreakRule, UnicodeBidiMode, VerticalAlignMode,
    WordBreakMode,
};
use browser_abi::dom::NodeId;
use browser_abi::layout::{ExclusionSpace, LayoutBox, LayoutPoint, LayoutSize};
use browser_abi::style::{
    ClearMode, FloatMode, PositionMode, RgbaColor, TextDirection, WritingMode,
};
use icu_segmenter::LineSegmenter;
use icu_segmenter::options::{LineBreakOptions, LineBreakStrictness, LineBreakWordOption};
use layout_fc::text::{TextMeasurer, normalize_whitespace};
use layout_fc::types::{
    DisplayMode, LayoutTreeModel, TextAlignMode, TextLayoutStyle, WhiteSpaceMode,
};
use std::collections::HashMap;
use unicode_bidi::{Level, ParagraphBidiInfo};

/// East Asian characters a line may NOT start with (Kinsoku Shori).
pub const NO_START: &str =
    "、。，．・：；？！゛゜ヽヾゝゞ々〻〉》」』】〕〗〙〛〞〟）］｝｠｡｣､･ﾞﾟ％￠";

/// East Asian characters a line may NOT end with (Kinsoku Shori).
pub const NO_END: &str = "〈《「『【〔〖〘〚〝（［｛｟｢＄￡￥";

/// Returns `true` if `c` is an East Asian CJK / Kana / Fullwidth character.
#[inline]
pub fn is_east_asian(c: char) -> bool {
    matches!(
        c as u32,
        0x2E80..=0x2FFF
            | 0x3001..=0x303F
            | 0x3040..=0x3098
            | 0x309B..=0x30FF
            | 0x3100..=0x312F
            | 0x3190..=0x31FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFE30..=0xFE4F
            | 0xFF01..=0xFFEF
            | 0x20000..=0x3FFFF
    )
}

/// Pure-Rust Liang TeX hyphenation pattern matcher (adapted from `layout-paged-typesetter`).
#[derive(Clone, Debug, Default)]
pub struct LiangPatterns {
    pub map: HashMap<String, Vec<u8>>,
    pub max_len: usize,
}

impl LiangPatterns {
    pub fn parse(text: &str) -> Self {
        let mut map = HashMap::new();
        let mut max_len = 0usize;
        for word in text.split_whitespace() {
            if word.starts_with('%') || word.starts_with('#') {
                continue;
            }
            let mut letters = String::new();
            let mut vals = Vec::new();
            let mut last_was_digit = false;
            for c in word.chars() {
                if let Some(d) = c.to_digit(10) {
                    vals.push(d as u8);
                    last_was_digit = true;
                } else {
                    if !last_was_digit {
                        vals.push(0);
                    }
                    letters.push(c);
                    last_was_digit = false;
                }
            }
            if !last_was_digit {
                vals.push(0);
            }
            max_len = max_len.max(letters.chars().count());
            map.insert(letters, vals);
        }
        Self { map, max_len }
    }

    pub fn english_standard() -> Self {
        let pats = "
        .ach4 .ad4der .ade1 .adn4 .ad4van .ae1r .af1t .al3t .am5at .an5c .ang4 .ani5m .ant4
        .an3te .anti4 .ar5s .ar4t .as1c .as1p .asp4 .at1 .au4d .av4i .ba4g .ba5n .be1e .be1i
        .be1o .be1u .bi3b .bi3n .bla4 .bo4r .bu4t .by1 .ca3l .ca1n .ca4r .cat4 .ch4 .ch1r .co1
        .cor5n .de1 .di3 .di1s .dr4 .ea4 .ed1 .en1 .eq4 .er4 .es1 .eu4 .fa3 .fe4 .fo4r .fu3
        .ge1 .go1 .gre3 .he2n hena4 hen5at 1na n2at 1tio 2io o2n hy3ph 4t1ion 2pe 4ple
        ";
        Self::parse(pats)
    }

    /// Returns character indices where a soft hyphen break is valid (skipping <2 char edges).
    pub fn points(&self, word: &str) -> Vec<usize> {
        let chars: Vec<char> = word.to_lowercase().chars().collect();
        let n = chars.len();
        if n < 4 {
            return Vec::new();
        }
        let mut padded = Vec::with_capacity(n + 2);
        padded.push('.');
        padded.extend_from_slice(&chars);
        padded.push('.');

        let mut vals = vec![0u8; padded.len() + 1];
        for start in 0..padded.len() {
            for len in 1..=self.max_len.min(padded.len() - start) {
                let sub: String = padded[start..start + len].iter().collect();
                if let Some(v) = self.map.get(&sub) {
                    for (j, &x) in v.iter().enumerate() {
                        if start + j < vals.len() && x > vals[start + j] {
                            vals[start + j] = x;
                        }
                    }
                }
            }
        }
        let mut out = Vec::new();
        for i in 2..n.saturating_sub(1) {
            let val_idx = i + 1;
            if val_idx < vals.len() && vals[val_idx] % 2 == 1 {
                out.push(i);
            }
        }
        out
    }
}

/// Computes UAX #14 + Kinsoku Shori line-break byte offsets in `text`.
pub fn line_break_opportunities(
    text: &str,
    line_break: LineBreakRule,
    word_break: WordBreakMode,
) -> Vec<usize> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut opts = LineBreakOptions::default();
    opts.strictness = Some(match line_break {
        LineBreakRule::Auto | LineBreakRule::Normal => LineBreakStrictness::Normal,
        LineBreakRule::Loose => LineBreakStrictness::Loose,
        LineBreakRule::Strict => LineBreakStrictness::Strict,
        LineBreakRule::Anywhere => LineBreakStrictness::Anywhere,
    });
    opts.word_option = Some(match word_break {
        WordBreakMode::Normal | WordBreakMode::BreakWord => LineBreakWordOption::Normal,
        WordBreakMode::BreakAll => LineBreakWordOption::BreakAll,
        WordBreakMode::KeepAll => LineBreakWordOption::KeepAll,
    });

    let segmenter = LineSegmenter::new_auto(opts);
    let enforce_kinsoku = !matches!(line_break, LineBreakRule::Anywhere);
    let mut opps = Vec::new();

    for pos in segmenter.segment_str(text) {
        if pos == 0 || pos >= text.len() {
            continue;
        }
        if enforce_kinsoku {
            let prev_char = text[..pos].chars().next_back();
            let curr_char = text[pos..].chars().next();
            if let (Some(prev), Some(curr)) = (prev_char, curr_char)
                && (NO_START.contains(curr) || NO_END.contains(prev))
            {
                continue;
            }
        }
        opps.push(pos);
    }
    opps.sort_unstable();
    opps.dedup();
    opps
}

/// Segment of flow children after CSS 2.2 §9.2.1.1 block-in-inline splitting.
#[derive(Clone, Debug)]
pub enum FlowSegment {
    Inline(Vec<InlineSourceItem>),
    Block {
        node: NodeId,
        inline_ancestors: Vec<NodeId>,
    },
}

/// Single flattened inline item collected across inline ancestor elements.
#[derive(Clone, Debug)]
pub enum InlineSourceItem {
    Text {
        node: NodeId,
        text: String,
        style: TextLayoutStyle,
        color: RgbaColor,
        vertical_align: VerticalAlignMode,
        hyphens: bool,
        line_break: LineBreakRule,
        word_break: WordBreakMode,
    },
    Br(NodeId),
    Float(NodeId),
    AbsPos(NodeId),
    AtomicBox {
        node: NodeId,
        vertical_align: VerticalAlignMode,
    },
    BidiControl(char),
}

/// Splits `flow_children` into alternating inline-item runs and block-level boxes,
/// breaking enclosing inline boxes around any in-flow block-level descendants (CSS 2.2 §9.2.1.1).
pub fn split_block_in_inline_segments<M: LayoutTreeModel>(
    model: &M,
    ext: &ExtendedStyleMap,
    color_lookup: &dyn Fn(NodeId) -> RgbaColor,
    flow_children: &[NodeId],
    parent_text: &TextLayoutStyle,
) -> Vec<FlowSegment> {
    let mut segments = Vec::new();
    let mut current_inline: Vec<InlineSourceItem> = Vec::new();

    for &child in flow_children {
        let mut ancestors = Vec::new();
        collect_node_into_segments(
            model,
            ext,
            color_lookup,
            child,
            parent_text,
            VerticalAlignMode::Baseline,
            &mut ancestors,
            &mut current_inline,
            &mut segments,
        );
    }

    if !current_inline.is_empty() {
        segments.push(FlowSegment::Inline(current_inline));
    }
    segments
}

#[allow(clippy::too_many_arguments)]
fn collect_node_into_segments<M: LayoutTreeModel>(
    model: &M,
    ext: &ExtendedStyleMap,
    color_lookup: &dyn Fn(NodeId) -> RgbaColor,
    node: NodeId,
    inherited_text: &TextLayoutStyle,
    inherited_va: VerticalAlignMode,
    inline_ancestors: &mut Vec<NodeId>,
    current_inline: &mut Vec<InlineSourceItem>,
    segments: &mut Vec<FlowSegment>,
) {
    if let Some(raw_text) = model.text_content(node) {
        let parent_props = ext.props_ref(node);
        current_inline.push(InlineSourceItem::Text {
            node,
            text: raw_text.to_string(),
            style: inherited_text.clone(),
            color: color_lookup(node),
            vertical_align: inherited_va,
            hyphens: parent_props.hyphens,
            line_break: parent_props.line_break,
            word_break: parent_props.word_break,
        });
        return;
    }

    let style = model.layout_style(node);
    if style.display == DisplayMode::None {
        return;
    }
    if matches!(style.position, PositionMode::Absolute | PositionMode::Fixed) {
        if style.position == PositionMode::Absolute {
            current_inline.push(InlineSourceItem::AbsPos(node));
        }
        return;
    }

    if style.float != FloatMode::None {
        current_inline.push(InlineSourceItem::Float(node));
        return;
    }

    if ext.is_br(node) {
        current_inline.push(InlineSourceItem::Br(node));
        return;
    }

    let props = ext.props_ref(node);
    if props.is_math_root
        || ext.is_inline_table(node)
        || matches!(
            style.display,
            DisplayMode::InlineBlock | DisplayMode::InlineFlex | DisplayMode::InlineGrid
        )
        || model.intrinsic_replaced_size(node).is_some()
    {
        current_inline.push(InlineSourceItem::AtomicBox {
            node,
            vertical_align: props.vertical_align,
        });
        return;
    }

    if matches!(style.display, DisplayMode::Inline | DisplayMode::Contents) {
        let dir = props.dir_attr.unwrap_or(style.direction);
        let (open_ctrls, close_ctrls) = bidi_controls_for(props.unicode_bidi, dir);
        for &oc in open_ctrls {
            current_inline.push(InlineSourceItem::BidiControl(oc));
        }

        let has_element_child = model
            .children(node)
            .iter()
            .any(|&cid| model.text_content(cid).is_none());
        let child_text_va = match props.vertical_align {
            VerticalAlignMode::Top | VerticalAlignMode::Bottom if has_element_child => {
                VerticalAlignMode::Baseline
            }
            VerticalAlignMode::Baseline => inherited_va,
            other => other,
        };
        let child_el_va = match props.vertical_align {
            VerticalAlignMode::Top | VerticalAlignMode::Bottom => VerticalAlignMode::Baseline,
            VerticalAlignMode::Baseline => inherited_va,
            other => other,
        };

        inline_ancestors.push(node);
        for &cid in model.children(node) {
            if let Some(raw_text) = model.text_content(cid) {
                current_inline.push(InlineSourceItem::Text {
                    node: cid,
                    text: raw_text.to_string(),
                    style: style.text.clone(),
                    color: color_lookup(node),
                    vertical_align: child_text_va,
                    hyphens: props.hyphens,
                    line_break: props.line_break,
                    word_break: props.word_break,
                });
            } else {
                collect_node_into_segments(
                    model,
                    ext,
                    color_lookup,
                    cid,
                    &style.text,
                    child_el_va,
                    inline_ancestors,
                    current_inline,
                    segments,
                );
            }
        }
        inline_ancestors.pop();

        for &cc in close_ctrls {
            current_inline.push(InlineSourceItem::BidiControl(cc));
        }
        return;
    }

    // In-flow block-level box (even if inside an inline ancestor!): split anonymous IFC.
    if !current_inline.is_empty() {
        segments.push(FlowSegment::Inline(core::mem::take(current_inline)));
    }
    segments.push(FlowSegment::Block {
        node,
        inline_ancestors: inline_ancestors.clone(),
    });
}

fn bidi_controls_for(
    mode: UnicodeBidiMode,
    dir: TextDirection,
) -> (&'static [char], &'static [char]) {
    match (mode, dir) {
        (UnicodeBidiMode::Normal, _) => (&[], &[]),
        (UnicodeBidiMode::Embed, TextDirection::Ltr) => (&['\u{202A}'], &['\u{202C}']),
        (UnicodeBidiMode::Embed, TextDirection::Rtl) => (&['\u{202B}'], &['\u{202C}']),
        (UnicodeBidiMode::Isolate, TextDirection::Ltr) => (&['\u{2066}'], &['\u{2069}']),
        (UnicodeBidiMode::Isolate, TextDirection::Rtl) => (&['\u{2067}'], &['\u{2069}']),
        (UnicodeBidiMode::BidiOverride, TextDirection::Ltr) => (&['\u{202D}'], &['\u{202C}']),
        (UnicodeBidiMode::BidiOverride, TextDirection::Rtl) => (&['\u{202E}'], &['\u{202C}']),
        (UnicodeBidiMode::IsolateOverride, TextDirection::Ltr) => {
            (&['\u{2066}', '\u{202D}'], &['\u{202C}', '\u{2069}'])
        }
        (UnicodeBidiMode::IsolateOverride, TextDirection::Rtl) => {
            (&['\u{2067}', '\u{202E}'], &['\u{202C}', '\u{2069}'])
        }
        (UnicodeBidiMode::Plaintext, _) => (&['\u{2068}'], &['\u{2069}']),
    }
}

/// Callback trait allowing `layout_ifc_ext` to lay out atomic inline boxes & inline-declared floats.
pub trait IfcExtCallbacks {
    fn layout_inline_atomic(&mut self, node: NodeId, available_width: f32) -> LayoutBox;
    fn layout_inline_float(&mut self, node: NodeId, available_width: f32) -> LayoutBox;
    fn float_side_and_clear(&self, node: NodeId) -> (FloatMode, ClearMode);
}

/// Result of laying out an extended inline sequence.
#[derive(Clone, Debug, Default)]
pub struct ExtendedIfcResult {
    pub size: LayoutSize,
    pub first_baseline: Option<f32>,
    pub child_boxes: Vec<LayoutBox>,
    pub float_boxes: Vec<LayoutBox>,
    pub runs: Vec<ExtendedRunPlacement>,
    pub static_positions: HashMap<NodeId, LayoutPoint>,
}

#[derive(Clone)]
enum Atom {
    Text {
        node: NodeId,
        text: String,
        is_ws: bool,
        width: f32,
        line_height: f32,
        ascent: f32,
        font_size_px: f32,
        color: RgbaColor,
        vertical_align: VerticalAlignMode,
        can_wrap: bool,
        hyphens: bool,
        style: TextLayoutStyle,
    },
    Br,
    Float(NodeId),
    AbsPos(NodeId),
    Box {
        layout_box: LayoutBox,
        vertical_align: VerticalAlignMode,
    },
    BidiCtrl,
}

#[derive(Clone)]
enum LineSlot {
    Text {
        node: NodeId,
        text: String,
        width: f32,
        line_height: f32,
        ascent: f32,
        font_size_px: f32,
        color: RgbaColor,
        vertical_align: VerticalAlignMode,
    },
    Box {
        layout_box: LayoutBox,
        vertical_align: VerticalAlignMode,
    },
    AbsPos(NodeId),
    BidiCtrl,
}

/// Lays out an extended inline sequence with BiDi UAX #9, Kinsoku Shori, Liang hyphenation,
/// full `vertical-align`, and floats declared inside inline spans.
#[allow(clippy::too_many_arguments)]
pub fn layout_ifc_ext<T: TextMeasurer, C: IfcExtCallbacks>(
    items: &[InlineSourceItem],
    container_text: &TextLayoutStyle,
    container_ext: &ExtendedNodeProps,
    containing_width: f32,
    start_y: f32,
    writing_mode: WritingMode,
    exclusions: &mut MultiLevelExclusionSpace,
    measurer: &mut T,
    callbacks: &mut C,
) -> ExtendedIfcResult {
    layout_ifc_ext_at(
        items,
        container_text,
        container_ext,
        containing_width,
        start_y,
        LayoutPoint::default(),
        writing_mode,
        exclusions,
        measurer,
        callbacks,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn layout_ifc_ext_at<T: TextMeasurer, C: IfcExtCallbacks>(
    items: &[InlineSourceItem],
    container_text: &TextLayoutStyle,
    container_ext: &ExtendedNodeProps,
    containing_width: f32,
    start_y: f32,
    bfc_offset: LayoutPoint,
    writing_mode: WritingMode,
    exclusions: &mut MultiLevelExclusionSpace,
    measurer: &mut T,
    callbacks: &mut C,
) -> ExtendedIfcResult {
    let patterns = LiangPatterns::english_standard();
    let mut atoms = Vec::new();
    let mut prev_was_collapsible_ws = false;

    for item in items {
        match item {
            InlineSourceItem::Text {
                node,
                text,
                style,
                color,
                vertical_align,
                hyphens,
                line_break,
                word_break,
            } => {
                let normalized = normalize_whitespace(text, style.white_space);
                if normalized.is_empty() {
                    continue;
                }
                let is_ws_collapsible = matches!(
                    style.white_space,
                    WhiteSpaceMode::Normal | WhiteSpaceMode::Nowrap | WhiteSpaceMode::PreLine
                );
                let font_size_px = style.font_size_px.max(0.0);
                let line_height = style.line_height_px.max(0.0);
                let ascent = font_size_px * 0.8;
                let can_wrap = !matches!(
                    style.white_space,
                    WhiteSpaceMode::Nowrap | WhiteSpaceMode::Pre
                );

                for (seg_idx, seg) in normalized.split('\n').enumerate() {
                    if seg_idx > 0 {
                        atoms.push(Atom::Br);
                        prev_was_collapsible_ws = false;
                    }
                    let opps = line_break_opportunities(seg, *line_break, *word_break);
                    let mut prev = 0usize;
                    let mut cuts = opps;
                    cuts.push(seg.len());
                    for end in cuts {
                        if end <= prev {
                            continue;
                        }
                        let chunk = &seg[prev..end];
                        prev = end;
                        // Split trailing whitespace out of chunk so line-end trimming works cleanly
                        let trimmed = chunk.trim_end_matches([' ', '\t']);
                        let trailing_ws = &chunk[trimmed.len()..];
                        if !trimmed.is_empty() {
                            let w = measurer.measure_advance(trimmed, style);
                            atoms.push(Atom::Text {
                                node: *node,
                                text: trimmed.to_string(),
                                is_ws: false,
                                width: w,
                                line_height,
                                ascent,
                                font_size_px,
                                color: *color,
                                vertical_align: *vertical_align,
                                can_wrap,
                                hyphens: *hyphens,
                                style: style.clone(),
                            });
                            prev_was_collapsible_ws = false;
                        }
                        if !trailing_ws.is_empty() {
                            if is_ws_collapsible && prev_was_collapsible_ws {
                                continue;
                            }
                            let mut ws_style = style.clone();
                            ws_style.white_space = WhiteSpaceMode::Pre;
                            let mut w = measurer.measure_advance(trailing_ws, &ws_style);
                            if w <= 0.01 && font_size_px > 0.0 {
                                w = font_size_px * 0.28 * (trailing_ws.chars().count() as f32);
                            }
                            atoms.push(Atom::Text {
                                node: *node,
                                text: trailing_ws.to_string(),
                                is_ws: true,
                                width: w,
                                line_height,
                                ascent,
                                font_size_px,
                                color: *color,
                                vertical_align: *vertical_align,
                                can_wrap,
                                hyphens: false,
                                style: style.clone(),
                            });
                            prev_was_collapsible_ws = is_ws_collapsible;
                        }
                    }
                }
            }
            InlineSourceItem::Br(_) => {
                atoms.push(Atom::Br);
                prev_was_collapsible_ws = false;
            }
            InlineSourceItem::Float(fid) => atoms.push(Atom::Float(*fid)),
            InlineSourceItem::AbsPos(aid) => atoms.push(Atom::AbsPos(*aid)),
            InlineSourceItem::AtomicBox {
                node,
                vertical_align,
            } => {
                let b = callbacks.layout_inline_atomic(*node, containing_width);
                atoms.push(Atom::Box {
                    layout_box: b,
                    vertical_align: *vertical_align,
                });
                prev_was_collapsible_ws = false;
            }
            InlineSourceItem::BidiControl(_) => atoms.push(Atom::BidiCtrl),
        }
    }

    if atoms.is_empty() {
        return ExtendedIfcResult::default();
    }

    let default_line_h = container_text.line_height_px.max(0.0);
    let base_dir = container_ext.dir_attr.unwrap_or(container_text.direction);
    let base_level = if container_ext.unicode_bidi == UnicodeBidiMode::Plaintext {
        None
    } else {
        match base_dir {
            TextDirection::Ltr => Some(Level::ltr()),
            TextDirection::Rtl => Some(Level::rtl()),
        }
    };
    let is_vertical = writing_mode != WritingMode::HorizontalTb;

    let mut cursor_y = start_y + bfc_offset.y;
    let mut line_slots: Vec<LineSlot> = Vec::new();
    let mut cur_line_w = 0.0_f32;
    let mut max_extent_w = 0.0_f32;
    let mut first_baseline: Option<f32> = None;
    let mut child_boxes = Vec::new();
    let mut float_boxes = Vec::new();
    let mut runs = Vec::new();
    let mut static_positions = HashMap::new();
    let bfc_containing_w = bfc_offset.x + containing_width;

    let (mut band_x, mut band_w) =
        exclusions.available_band(cursor_y, default_line_h, bfc_containing_w);
    if band_x < bfc_offset.x {
        let trim = bfc_offset.x - band_x;
        band_x = bfc_offset.x;
        band_w = (band_w - trim).max(0.0);
    }

    let mut idx = 0usize;
    while idx < atoms.len() {
        let atom = atoms[idx].clone();
        idx += 1;

        match atom {
            Atom::Br => {
                let h = flush_line_bidi(
                    &mut line_slots,
                    cursor_y,
                    start_y + bfc_offset.y,
                    band_x - bfc_offset.x,
                    band_w,
                    default_line_h,
                    container_text,
                    base_level,
                    is_vertical,
                    &mut first_baseline,
                    &mut child_boxes,
                    &mut runs,
                    &mut static_positions,
                    &mut max_extent_w,
                );
                exclusions.record_line_top(cursor_y);
                cursor_y += h;
                cur_line_w = 0.0;
                (band_x, band_w) =
                    exclusions.available_band(cursor_y, default_line_h, bfc_containing_w);
                if band_x < bfc_offset.x {
                    let trim = bfc_offset.x - band_x;
                    band_x = bfc_offset.x;
                    band_w = (band_w - trim).max(0.0);
                }
            }
            Atom::BidiCtrl => {
                line_slots.push(LineSlot::BidiCtrl);
            }
            Atom::AbsPos(aid) => {
                line_slots.push(LineSlot::AbsPos(aid));
            }
            Atom::Float(fid) => {
                let mut fbox = callbacks.layout_inline_float(fid, containing_width);
                let outer_w =
                    (fbox.border_box.size.width + fbox.margin.left + fbox.margin.right).max(0.0);
                let current_line_h = current_line_height_est(&line_slots, default_line_h);
                let float_min_y = if !line_slots.is_empty() && cur_line_w + outer_w > band_w + 0.01
                {
                    cursor_y + current_line_h
                } else {
                    cursor_y
                };
                let (f_side, f_clear) = callbacks.float_side_and_clear(fid);
                let placement = exclusions.place_float_in_sub_band(
                    f_side,
                    base_dir,
                    writing_mode,
                    fbox.border_box.size,
                    fbox.margin,
                    float_min_y,
                    bfc_offset.x,
                    containing_width,
                    f_clear,
                );
                fbox.border_box.origin = LayoutPoint {
                    x: placement.rect.origin.x - bfc_offset.x,
                    y: placement.rect.origin.y - bfc_offset.y,
                };
                float_boxes.push(fbox);
                (band_x, band_w) =
                    exclusions.available_band(cursor_y, default_line_h, bfc_containing_w);
                if band_x < bfc_offset.x {
                    let trim = bfc_offset.x - band_x;
                    band_x = bfc_offset.x;
                    band_w = (band_w - trim).max(0.0);
                }
            }
            Atom::Text {
                node,
                text,
                is_ws,
                width,
                line_height,
                ascent,
                font_size_px,
                color,
                vertical_align,
                can_wrap,
                hyphens,
                style,
            } => {
                let line_effectively_empty = line_slots
                    .iter()
                    .all(|s| matches!(s, LineSlot::AbsPos(_) | LineSlot::BidiCtrl));
                if line_effectively_empty && is_ws && can_wrap {
                    continue;
                }

                if can_wrap
                    && !is_ws
                    && !line_slots.is_empty()
                    && cur_line_w + width > band_w + 0.01
                {
                    // Try Liang hyphenation before wrapping the whole word to the next line
                    let rem_w = (band_w - cur_line_w).max(0.0);
                    if hyphens && rem_w > font_size_px {
                        let pts = patterns.points(&text);
                        let chars: Vec<char> = text.chars().collect();
                        let mut best_split = None;
                        for &pt in pts.iter().rev() {
                            let prefix: String = chars[..pt].iter().collect();
                            let with_dash = format!("{prefix}-");
                            let pw = measurer.measure_advance(&with_dash, &style);
                            if pw <= rem_w + 0.01 {
                                let suffix: String = chars[pt..].iter().collect();
                                best_split = Some((with_dash, pw, suffix));
                                break;
                            }
                        }
                        if let Some((head, head_w, tail)) = best_split {
                            line_slots.push(LineSlot::Text {
                                node,
                                text: head,
                                width: head_w,
                                line_height,
                                ascent,
                                font_size_px,
                                color,
                                vertical_align,
                            });
                            let tail_w = measurer.measure_advance(&tail, &style);
                            atoms.insert(
                                idx,
                                Atom::Text {
                                    node,
                                    text: tail,
                                    is_ws: false,
                                    width: tail_w,
                                    line_height,
                                    ascent,
                                    font_size_px,
                                    color,
                                    vertical_align,
                                    can_wrap,
                                    hyphens,
                                    style,
                                },
                            );
                            let h = flush_line_bidi(
                                &mut line_slots,
                                cursor_y,
                                start_y + bfc_offset.y,
                                band_x - bfc_offset.x,
                                band_w,
                                default_line_h,
                                container_text,
                                base_level,
                                is_vertical,
                                &mut first_baseline,
                                &mut child_boxes,
                                &mut runs,
                                &mut static_positions,
                                &mut max_extent_w,
                            );
                            exclusions.record_line_top(cursor_y);
                            cursor_y += h;
                            cur_line_w = 0.0;
                            (band_x, band_w) =
                                exclusions.available_band(cursor_y, line_height, bfc_containing_w);
                            if band_x < bfc_offset.x {
                                let trim = bfc_offset.x - band_x;
                                band_x = bfc_offset.x;
                                band_w = (band_w - trim).max(0.0);
                            }
                            continue;
                        }
                    }

                    let h = flush_line_bidi(
                        &mut line_slots,
                        cursor_y,
                        start_y + bfc_offset.y,
                        band_x - bfc_offset.x,
                        band_w,
                        default_line_h,
                        container_text,
                        base_level,
                        is_vertical,
                        &mut first_baseline,
                        &mut child_boxes,
                        &mut runs,
                        &mut static_positions,
                        &mut max_extent_w,
                    );
                    exclusions.record_line_top(cursor_y);
                    cursor_y += h;
                    cur_line_w = 0.0;
                    (band_x, band_w) =
                        exclusions.available_band(cursor_y, line_height, bfc_containing_w);
                    if band_x < bfc_offset.x {
                        let trim = bfc_offset.x - band_x;
                        band_x = bfc_offset.x;
                        band_w = (band_w - trim).max(0.0);
                    }
                }

                // Step down past floats if empty line is narrower than the word
                if can_wrap
                    && line_slots.is_empty()
                    && width > band_w + 0.01
                    && band_w + 0.01 < containing_width
                {
                    let mut steps = 0usize;
                    while width > band_w + 0.01 && band_w + 0.01 < containing_width && steps < 128 {
                        if let Some(next_y) = exclusions.next_shelf_after(cursor_y, line_height) {
                            cursor_y = next_y;
                        } else {
                            cursor_y += default_line_h.max(1.0);
                        }
                        (band_x, band_w) =
                            exclusions.available_band(cursor_y, line_height, bfc_containing_w);
                        if band_x < bfc_offset.x {
                            let trim = bfc_offset.x - band_x;
                            band_x = bfc_offset.x;
                            band_w = (band_w - trim).max(0.0);
                        }
                        steps += 1;
                    }
                }

                cur_line_w += width;
                line_slots.push(LineSlot::Text {
                    node,
                    text,
                    width,
                    line_height,
                    ascent,
                    font_size_px,
                    color,
                    vertical_align,
                });
            }
            Atom::Box {
                layout_box,
                vertical_align,
            } => {
                let outer_w = layout_box.border_box.size.width
                    + layout_box.margin.left
                    + layout_box.margin.right;
                let outer_h = layout_box.border_box.size.height
                    + layout_box.margin.top
                    + layout_box.margin.bottom;

                if !line_slots.is_empty() && cur_line_w + outer_w > band_w + 0.01 {
                    let h = flush_line_bidi(
                        &mut line_slots,
                        cursor_y,
                        start_y + bfc_offset.y,
                        band_x - bfc_offset.x,
                        band_w,
                        default_line_h,
                        container_text,
                        base_level,
                        is_vertical,
                        &mut first_baseline,
                        &mut child_boxes,
                        &mut runs,
                        &mut static_positions,
                        &mut max_extent_w,
                    );
                    exclusions.record_line_top(cursor_y);
                    cursor_y += h;
                    cur_line_w = 0.0;
                    (band_x, band_w) = exclusions.available_band(
                        cursor_y,
                        outer_h.max(default_line_h),
                        bfc_containing_w,
                    );
                    if band_x < bfc_offset.x {
                        let trim = bfc_offset.x - band_x;
                        band_x = bfc_offset.x;
                        band_w = (band_w - trim).max(0.0);
                    }
                }

                if line_slots.is_empty()
                    && outer_w > band_w + 0.01
                    && band_w + 0.01 < containing_width
                {
                    let mut steps = 0usize;
                    while outer_w > band_w + 0.01 && band_w + 0.01 < containing_width && steps < 128
                    {
                        if let Some(next_y) =
                            exclusions.next_shelf_after(cursor_y, outer_h.max(default_line_h))
                        {
                            cursor_y = next_y;
                        } else {
                            cursor_y += default_line_h.max(1.0);
                        }
                        (band_x, band_w) = exclusions.available_band(
                            cursor_y,
                            outer_h.max(default_line_h),
                            bfc_containing_w,
                        );
                        if band_x < bfc_offset.x {
                            let trim = bfc_offset.x - band_x;
                            band_x = bfc_offset.x;
                            band_w = (band_w - trim).max(0.0);
                        }
                        steps += 1;
                    }
                }

                cur_line_w += outer_w;
                line_slots.push(LineSlot::Box {
                    layout_box,
                    vertical_align,
                });
            }
        }
    }

    if !line_slots.is_empty() {
        let h = flush_line_bidi(
            &mut line_slots,
            cursor_y,
            start_y + bfc_offset.y,
            band_x - bfc_offset.x,
            band_w,
            default_line_h,
            container_text,
            base_level,
            is_vertical,
            &mut first_baseline,
            &mut child_boxes,
            &mut runs,
            &mut static_positions,
            &mut max_extent_w,
        );
        exclusions.record_line_top(cursor_y);
        cursor_y += h;
    }

    for r in &mut runs {
        r.origin.y -= bfc_offset.y;
        r.baseline_y -= bfc_offset.y;
    }
    for b in &mut child_boxes {
        b.border_box.origin.y -= bfc_offset.y;
    }
    for pt in static_positions.values_mut() {
        pt.y -= bfc_offset.y;
    }

    ExtendedIfcResult {
        size: LayoutSize {
            width: max_extent_w,
            height: (cursor_y - (start_y + bfc_offset.y)).max(0.0),
        },
        first_baseline,
        child_boxes,
        float_boxes,
        runs,
        static_positions,
    }
}

fn current_line_height_est(slots: &[LineSlot], default_line_h: f32) -> f32 {
    let mut h = default_line_h;
    for s in slots {
        match s {
            LineSlot::Text { line_height, .. } => h = h.max(*line_height),
            LineSlot::Box { layout_box, .. } => {
                h = h.max(
                    layout_box.border_box.size.height
                        + layout_box.margin.top
                        + layout_box.margin.bottom,
                );
            }
            LineSlot::AbsPos(_) | LineSlot::BidiCtrl => {}
        }
    }
    h
}

// Line flush with UAX #9 BiDi visual run reordering and full CSS 2.2 §10.8.1 vertical-align.
#[allow(clippy::too_many_arguments)]
fn flush_line_bidi(
    slots: &mut Vec<LineSlot>,
    y: f32,
    start_y: f32,
    bx: f32,
    bw: f32,
    default_line_h: f32,
    container_text: &TextLayoutStyle,
    base_level: Option<Level>,
    is_vertical: bool,
    first_base: &mut Option<f32>,
    out_boxes: &mut Vec<LayoutBox>,
    out_runs: &mut Vec<ExtendedRunPlacement>,
    out_static_positions: &mut HashMap<NodeId, LayoutPoint>,
    max_w: &mut f32,
) -> f32 {
    while let Some(LineSlot::Text { text, .. }) = slots.last() {
        if text.chars().all(|c| c == ' ' || c == '\t') {
            slots.pop();
        } else {
            break;
        }
    }
    if slots.is_empty() {
        return default_line_h;
    }

    // Build flattened line string + per-slot byte ranges for UAX #9 BiDi analysis
    let mut line_str = String::new();
    let mut slot_byte_ranges: Vec<(usize, usize)> = Vec::with_capacity(slots.len());
    for slot in slots.iter() {
        let start = line_str.len();
        match slot {
            LineSlot::Text { text, .. } => line_str.push_str(text),
            LineSlot::Box { .. } => line_str.push('\u{FFFC}'),
            LineSlot::AbsPos(_) | LineSlot::BidiCtrl => {}
        }
        slot_byte_ranges.push((start, line_str.len()));
    }

    // Compute UAX #9 embedding levels & visual runs
    let mut visual_items: Vec<(LineSlot, u8)> = Vec::new();
    let mut trailing_abs: Vec<NodeId> = Vec::new();
    if !line_str.is_empty() {
        let bidi = ParagraphBidiInfo::new(&line_str, base_level);
        let (levels, vruns) = bidi.visual_runs(0..line_str.len());
        let drained: Vec<LineSlot> = core::mem::take(slots);

        for (slot_idx, slot) in drained.iter().enumerate() {
            if let LineSlot::AbsPos(aid) = slot {
                let (s_start, s_end) = slot_byte_ranges[slot_idx];
                if s_start == s_end {
                    trailing_abs.push(*aid);
                }
            }
        }

        for run in vruns {
            let level = levels.get(run.start).copied().unwrap_or(Level::ltr());
            let is_rtl = level.is_rtl();
            // Collect slots overlapping this visual run
            let mut run_slots: Vec<LineSlot> = Vec::new();
            for (slot_idx, (s_start, s_end)) in slot_byte_ranges.iter().enumerate() {
                let ov_start = (*s_start).max(run.start);
                let ov_end = (*s_end).min(run.end);
                if ov_start < ov_end {
                    let mut cloned = drained[slot_idx].clone();
                    if let LineSlot::Text {
                        ref mut text,
                        ref mut width,
                        ..
                    } = cloned
                    {
                        let local_s = ov_start - *s_start;
                        let local_e = ov_end - *s_start;
                        if local_s > 0 || local_e < text.len() {
                            let full_len = text.chars().count().max(1) as f32;
                            let sub = &text[local_s..local_e];
                            let sub_len = sub.chars().count() as f32;
                            *width *= sub_len / full_len;
                            *text = sub.to_string();
                        }
                        if is_rtl {
                            *text = text.chars().rev().collect();
                        }
                    }
                    if !matches!(cloned, LineSlot::BidiCtrl) {
                        run_slots.push(cloned);
                    }
                }
            }
            if is_rtl {
                run_slots.reverse();
            }
            for rs in run_slots {
                visual_items.push((rs, level.number()));
            }
        }
    } else {
        for s in slots.drain(..) {
            match s {
                LineSlot::AbsPos(aid) => trailing_abs.push(aid),
                LineSlot::BidiCtrl => {}
                other => visual_items.push((other, 0)),
            }
        }
    }

    if visual_items.is_empty() {
        for aid in trailing_abs {
            out_static_positions.insert(aid, LayoutPoint { x: bx, y });
        }
        return 0.0;
    }

    // CSS 2.2 §10.8.1 vertical-align metric pass (supports negative half-leading when line-height < font-size)
    let parent_font = container_text.font_size_px.max(0.0);
    let parent_half_leading = (default_line_h - parent_font) * 0.5;
    let parent_ascent = parent_font * 0.8 + parent_half_leading;
    let parent_descent = parent_font * 0.2 + parent_half_leading;
    let x_height = parent_font * 0.5;

    let mut total_w = 0.0_f32;
    let mut max_ascent = parent_ascent;
    let mut max_descent = parent_descent;
    let mut max_top_bottom_h = default_line_h;

    for (slot, _) in &visual_items {
        match slot {
            LineSlot::Text {
                width,
                line_height,
                ascent,
                font_size_px,
                vertical_align,
                ..
            } => {
                total_w += *width;
                let half_leading = (*line_height - *font_size_px) * 0.5;
                let item_asc = *ascent + half_leading;
                let item_desc = *line_height - item_asc;
                let shift_up = match vertical_align {
                    VerticalAlignMode::Baseline => 0.0,
                    VerticalAlignMode::Sub => -parent_font * 0.2,
                    VerticalAlignMode::Super => parent_font * 0.35,
                    VerticalAlignMode::LengthPx(px) => *px,
                    VerticalAlignMode::Middle => (item_asc - item_desc) * 0.5 - x_height * 0.5,
                    VerticalAlignMode::TextTop => item_asc - parent_ascent,
                    VerticalAlignMode::TextBottom => parent_descent - item_desc,
                    VerticalAlignMode::Top | VerticalAlignMode::Bottom => {
                        max_top_bottom_h = max_top_bottom_h.max(*line_height);
                        0.0
                    }
                };
                if !matches!(
                    vertical_align,
                    VerticalAlignMode::Top | VerticalAlignMode::Bottom
                ) {
                    max_ascent = max_ascent.max(item_asc + shift_up);
                    max_descent = max_descent.max(item_desc - shift_up);
                }
            }
            LineSlot::Box {
                layout_box,
                vertical_align,
            } => {
                let outer_w = layout_box.border_box.size.width
                    + layout_box.margin.left
                    + layout_box.margin.right;
                let outer_h = layout_box.border_box.size.height
                    + layout_box.margin.top
                    + layout_box.margin.bottom;
                total_w += outer_w;
                let box_asc = layout_box
                    .baseline
                    .map(|b| b + layout_box.margin.top)
                    .unwrap_or(outer_h);
                let box_desc = (outer_h - box_asc).max(0.0);

                match vertical_align {
                    VerticalAlignMode::Top | VerticalAlignMode::Bottom => {
                        max_top_bottom_h = max_top_bottom_h.max(outer_h);
                    }
                    VerticalAlignMode::Middle => {
                        let half = outer_h * 0.5;
                        max_ascent = max_ascent.max(half + x_height * 0.5);
                        max_descent = max_descent.max((half - x_height * 0.5).max(0.0));
                    }
                    VerticalAlignMode::Sub => {
                        let s = -parent_font * 0.2;
                        max_ascent = max_ascent.max(box_asc + s);
                        max_descent = max_descent.max(box_desc - s);
                    }
                    VerticalAlignMode::Super => {
                        let s = parent_font * 0.35;
                        max_ascent = max_ascent.max(box_asc + s);
                        max_descent = max_descent.max(box_desc - s);
                    }
                    VerticalAlignMode::LengthPx(px) => {
                        max_ascent = max_ascent.max(box_asc + *px);
                        max_descent = max_descent.max(box_desc - *px);
                    }
                    VerticalAlignMode::TextTop => {
                        max_ascent = max_ascent.max(parent_ascent);
                        max_descent = max_descent.max((outer_h - parent_ascent).max(0.0));
                    }
                    VerticalAlignMode::TextBottom => {
                        max_descent = max_descent.max(parent_descent);
                        max_ascent = max_ascent.max((outer_h - parent_descent).max(0.0));
                    }
                    VerticalAlignMode::Baseline => {
                        max_ascent = max_ascent.max(box_asc);
                        max_descent = max_descent.max(box_desc);
                    }
                }
            }
            LineSlot::AbsPos(_) | LineSlot::BidiCtrl => {}
        }
    }

    let line_h = default_line_h
        .max(max_ascent + max_descent)
        .max(max_top_bottom_h);
    let line_baseline = max_ascent.min(line_h);
    if first_base.is_none() {
        *first_base = Some((y - start_y) + line_baseline);
    }

    *max_w = max_w.max(total_w);
    let extra = (bw - total_w).max(0.0);
    let align_offset = match (container_text.text_align, container_text.direction) {
        (TextAlignMode::Center, _) => extra * 0.5,
        (TextAlignMode::Right, _)
        | (TextAlignMode::End, TextDirection::Ltr)
        | (TextAlignMode::Start | TextAlignMode::MatchParent, TextDirection::Rtl) => extra,
        _ => 0.0,
    };

    let mut x = bx + align_offset;
    for (slot, bidi_level) in visual_items {
        match slot {
            LineSlot::Text {
                node,
                text,
                width,
                line_height,
                ascent,
                font_size_px,
                color,
                vertical_align,
            } => {
                let half_leading = (line_height - font_size_px) * 0.5;
                let item_asc = ascent + half_leading;
                let item_desc = line_height - item_asc;
                let baseline_y = match vertical_align {
                    VerticalAlignMode::Baseline => y + line_baseline,
                    VerticalAlignMode::Sub => y + line_baseline + parent_font * 0.2,
                    VerticalAlignMode::Super => y + line_baseline - parent_font * 0.35,
                    VerticalAlignMode::LengthPx(px) => y + line_baseline - px,
                    VerticalAlignMode::Middle => {
                        y + line_baseline - x_height * 0.5 + (item_asc - item_desc) * 0.5
                    }
                    VerticalAlignMode::TextTop => y + line_baseline - parent_ascent + item_asc,
                    VerticalAlignMode::TextBottom => y + line_baseline + parent_descent - item_desc,
                    VerticalAlignMode::Top => y + item_asc,
                    VerticalAlignMode::Bottom => y + line_h - item_desc,
                };
                if !text.is_empty() {
                    out_runs.push(ExtendedRunPlacement {
                        node,
                        origin: LayoutPoint { x, y: baseline_y },
                        size: LayoutSize {
                            width,
                            height: line_height,
                        },
                        baseline_y,
                        text,
                        font_size_px,
                        color,
                        bidi_level,
                        vertical: is_vertical,
                    });
                }
                x += width;
            }
            LineSlot::Box {
                mut layout_box,
                vertical_align,
            } => {
                let outer_h = layout_box.border_box.size.height
                    + layout_box.margin.top
                    + layout_box.margin.bottom;
                let box_ascent = layout_box
                    .baseline
                    .map(|b| b + layout_box.margin.top)
                    .unwrap_or(outer_h);
                let box_y = match vertical_align {
                    VerticalAlignMode::Top => y + layout_box.margin.top,
                    VerticalAlignMode::Bottom => y + line_h - outer_h + layout_box.margin.top,
                    VerticalAlignMode::Middle => {
                        y + line_baseline - x_height * 0.5 - outer_h * 0.5 + layout_box.margin.top
                    }
                    VerticalAlignMode::Sub => {
                        y + line_baseline + parent_font * 0.2 - box_ascent + layout_box.margin.top
                    }
                    VerticalAlignMode::Super => {
                        y + line_baseline - parent_font * 0.35 - box_ascent + layout_box.margin.top
                    }
                    VerticalAlignMode::LengthPx(px) => {
                        y + line_baseline - px - box_ascent + layout_box.margin.top
                    }
                    VerticalAlignMode::TextTop => {
                        y + line_baseline - parent_ascent + layout_box.margin.top
                    }
                    VerticalAlignMode::TextBottom => {
                        y + line_baseline + parent_descent - outer_h + layout_box.margin.top
                    }
                    VerticalAlignMode::Baseline => {
                        y + line_baseline - box_ascent + layout_box.margin.top
                    }
                };
                layout_box.border_box.origin = LayoutPoint {
                    x: x + layout_box.margin.left,
                    y: box_y,
                };
                x += layout_box.border_box.size.width
                    + layout_box.margin.left
                    + layout_box.margin.right;
                out_boxes.push(layout_box);
            }
            LineSlot::AbsPos(aid) => {
                out_static_positions.insert(aid, LayoutPoint { x, y });
            }
            LineSlot::BidiCtrl => {}
        }
    }
    for aid in trailing_abs {
        out_static_positions.insert(aid, LayoutPoint { x, y });
    }

    line_h
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::{BoxEdges, FormattingContextKind, LayoutRect};
    use layout_fc::text::DeterministicTestMeasurer;
    use layout_fc::types::LayoutStyleInput;

    struct MockModel {
        children: HashMap<NodeId, Vec<NodeId>>,
        styles: HashMap<NodeId, LayoutStyleInput>,
        texts: HashMap<NodeId, String>,
        default: LayoutStyleInput,
    }

    impl MockModel {
        fn new() -> Self {
            Self {
                children: HashMap::new(),
                styles: HashMap::new(),
                texts: HashMap::new(),
                default: LayoutStyleInput::default(),
            }
        }
    }

    impl LayoutTreeModel for MockModel {
        fn children(&self, node: NodeId) -> &[NodeId] {
            self.children.get(&node).map(Vec::as_slice).unwrap_or(&[])
        }
        fn layout_style(&self, node: NodeId) -> &LayoutStyleInput {
            self.styles.get(&node).unwrap_or(&self.default)
        }
        fn text_content(&self, node: NodeId) -> Option<&str> {
            self.texts.get(&node).map(String::as_str)
        }
        fn intrinsic_replaced_size(&self, _node: NodeId) -> Option<LayoutSize> {
            None
        }
    }

    struct MockCallbacks {
        sizes: HashMap<NodeId, (f32, f32)>,
        floats: HashMap<NodeId, (FloatMode, ClearMode, f32, f32)>,
    }

    impl IfcExtCallbacks for MockCallbacks {
        fn layout_inline_atomic(&mut self, node: NodeId, _avail: f32) -> LayoutBox {
            let (w, h) = self.sizes.get(&node).copied().unwrap_or((30.0, 20.0));
            LayoutBox {
                node,
                fc_kind: FormattingContextKind::Block,
                border_box: LayoutRect::new(0.0, 0.0, w, h),
                padding: BoxEdges::default(),
                border: BoxEdges::default(),
                margin: BoxEdges::default(),
                content_size: LayoutSize {
                    width: w,
                    height: h,
                },
                baseline: Some(h),
                children: Vec::new(),
            }
        }

        fn layout_inline_float(&mut self, node: NodeId, _avail: f32) -> LayoutBox {
            let (_, _, w, h) = self.floats.get(&node).copied().unwrap_or((
                FloatMode::Left,
                ClearMode::None,
                50.0,
                40.0,
            ));
            LayoutBox {
                node,
                fc_kind: FormattingContextKind::Block,
                border_box: LayoutRect::new(0.0, 0.0, w, h),
                padding: BoxEdges::default(),
                border: BoxEdges::default(),
                margin: BoxEdges::default(),
                content_size: LayoutSize {
                    width: w,
                    height: h,
                },
                baseline: None,
                children: Vec::new(),
            }
        }
        fn float_side_and_clear(&self, node: NodeId) -> (FloatMode, ClearMode) {
            self.floats
                .get(&node)
                .map_or((FloatMode::Left, ClearMode::None), |v| (v.0, v.1))
        }
    }

    #[test]
    fn block_in_inline_splits_around_block_descendant() {
        let mut model = MockModel::new();
        let span = NodeId(1);
        let t1 = NodeId(2);
        let blk = NodeId(3);
        let t2 = NodeId(4);
        model.children.insert(span, vec![t1, blk, t2]);
        model.texts.insert(t1, "before".into());
        model.texts.insert(t2, "after".into());
        model.styles.insert(
            span,
            LayoutStyleInput {
                display: DisplayMode::Inline,
                ..Default::default()
            },
        );
        model.styles.insert(
            blk,
            LayoutStyleInput {
                display: DisplayMode::Block,
                ..Default::default()
            },
        );

        let ext = ExtendedStyleMap::new();
        let segs = split_block_in_inline_segments(
            &model,
            &ext,
            &|_| RgbaColor::BLACK,
            &[span],
            &TextLayoutStyle::default(),
        );
        assert_eq!(segs.len(), 3);
        assert!(matches!(segs[0], FlowSegment::Inline(_)));
        assert!(matches!(segs[1], FlowSegment::Block { node, .. } if node == blk));
        assert!(matches!(segs[2], FlowSegment::Inline(_)));
    }

    #[test]
    fn inline_declared_float_narrows_subsequent_line_and_vertical_align_positions_boxes() {
        let mut cb = MockCallbacks {
            sizes: HashMap::from([(NodeId(10), (20.0, 10.0)), (NodeId(11), (20.0, 10.0))]),
            floats: HashMap::from([(NodeId(20), (FloatMode::Left, ClearMode::None, 80.0, 40.0))]),
        };
        let mut measurer = DeterministicTestMeasurer::new();
        let mut excl = MultiLevelExclusionSpace::new();

        let text_style = TextLayoutStyle {
            font_size_px: 10.0,
            line_height_px: 20.0,
            ..Default::default()
        };
        let items = vec![
            InlineSourceItem::Float(NodeId(20)),
            InlineSourceItem::Text {
                node: NodeId(2),
                text: "alpha beta".into(),
                style: text_style.clone(),
                color: RgbaColor::BLACK,
                vertical_align: VerticalAlignMode::Baseline,
                hyphens: false,
                line_break: LineBreakRule::Auto,
                word_break: WordBreakMode::Normal,
            },
            InlineSourceItem::Br(NodeId(3)),
            InlineSourceItem::AtomicBox {
                node: NodeId(10),
                vertical_align: VerticalAlignMode::Top,
            },
            InlineSourceItem::AtomicBox {
                node: NodeId(11),
                vertical_align: VerticalAlignMode::Bottom,
            },
        ];

        let res = layout_ifc_ext(
            &items,
            &text_style,
            &ExtendedNodeProps::default(),
            200.0,
            0.0,
            WritingMode::HorizontalTb,
            &mut excl,
            &mut measurer,
            &mut cb,
        );

        assert_eq!(res.float_boxes.len(), 1);
        assert_eq!(
            res.float_boxes[0].border_box.origin,
            LayoutPoint { x: 0.0, y: 0.0 }
        );
        // Text on line 1 starts to the right of the 80px float
        assert_eq!(res.runs[0].origin.x, 80.0);
        // Line 2 (at y=20, still inside float height 40) also starts at x=80
        assert_eq!(res.child_boxes[0].border_box.origin.x, 80.0);
        assert_eq!(res.child_boxes[0].border_box.origin.y, 20.0);
        assert_eq!(res.child_boxes[1].border_box.origin.y, 30.0); // bottom-aligned in 20px line at y=20..40
    }

    #[test]
    fn uax9_bidi_reordering_and_kinsoku_cjk_line_breaks() {
        let mut cb = MockCallbacks {
            sizes: HashMap::new(),
            floats: HashMap::new(),
        };
        let mut measurer = DeterministicTestMeasurer::new();
        let mut excl = MultiLevelExclusionSpace::new();

        let text_style = TextLayoutStyle {
            font_size_px: 10.0,
            line_height_px: 16.0,
            ..Default::default()
        };

        // Mixed LTR + Hebrew RTL
        let items = vec![InlineSourceItem::Text {
            node: NodeId(1),
            text: "abc \u{05D0}\u{05D1}\u{05D2}".into(),
            style: text_style.clone(),
            color: RgbaColor::BLACK,
            vertical_align: VerticalAlignMode::Baseline,
            hyphens: false,
            line_break: LineBreakRule::Auto,
            word_break: WordBreakMode::Normal,
        }];
        let res = layout_ifc_ext(
            &items,
            &text_style,
            &ExtendedNodeProps::default(),
            300.0,
            0.0,
            WritingMode::HorizontalTb,
            &mut excl,
            &mut measurer,
            &mut cb,
        );
        assert!(res.runs.iter().any(|r| r.bidi_level == 1));
        assert!(
            res.runs
                .iter()
                .any(|r| r.text.contains("\u{05D2}\u{05D1}\u{05D0}"))
        );

        // Kinsoku Shori: Japanese closing punctuation `。` must NOT start a new line
        let cjk = "漢字漢字。";
        let opps = line_break_opportunities(cjk, LineBreakRule::Strict, WordBreakMode::Normal);
        let period_pos = cjk.find('。').unwrap();
        assert!(!opps.contains(&period_pos));
    }

    #[test]
    fn liang_hyphenation_splits_overflowing_word() {
        let mut cb = MockCallbacks {
            sizes: HashMap::new(),
            floats: HashMap::new(),
        };
        let mut measurer = DeterministicTestMeasurer::new();
        let mut excl = MultiLevelExclusionSpace::new();

        let text_style = TextLayoutStyle {
            font_size_px: 10.0, // 6px per char
            line_height_px: 14.0,
            ..Default::default()
        };
        // "hyphenation" -> 11 chars = 66px; "aa " = 18px; band_w = 52px -> remaining = 34px (5 chars!)
        let items = vec![
            InlineSourceItem::Text {
                node: NodeId(1),
                text: "aa ".into(),
                style: text_style.clone(),
                color: RgbaColor::BLACK,
                vertical_align: VerticalAlignMode::Baseline,
                hyphens: true,
                line_break: LineBreakRule::Auto,
                word_break: WordBreakMode::Normal,
            },
            InlineSourceItem::Text {
                node: NodeId(1),
                text: "hyphenation".into(),
                style: text_style.clone(),
                color: RgbaColor::BLACK,
                vertical_align: VerticalAlignMode::Baseline,
                hyphens: true,
                line_break: LineBreakRule::Auto,
                word_break: WordBreakMode::Normal,
            },
        ];
        let res = layout_ifc_ext(
            &items,
            &text_style,
            &ExtendedNodeProps::default(),
            52.0,
            0.0,
            WritingMode::HorizontalTb,
            &mut excl,
            &mut measurer,
            &mut cb,
        );
        assert!(res.runs.len() >= 2);
        assert!(res.runs.iter().any(|r| r.text.ends_with('-')));
    }
}
