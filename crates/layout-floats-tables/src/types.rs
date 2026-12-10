//! Frozen inter-crate types shared between `layout-floats-tables` and `layout-pagination` (`WP-10` §3).

use browser_abi::dom::NodeId;
use browser_abi::layout::{DisplayList, LayoutBox, LayoutPoint, LayoutRect, LayoutSize};
use browser_abi::style::{RgbaColor, TextDirection};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// CSS `table-layout` mode (`auto` vs `fixed`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TableLayoutMode {
    #[default]
    Auto,
    Fixed,
}

/// CSS `border-collapse` mode (`separate` vs `collapse`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BorderCollapseMode {
    #[default]
    Separate,
    Collapse,
}

/// CSS `caption-side` placement (`top` vs `bottom`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CaptionSide {
    #[default]
    Top,
    Bottom,
}

/// CSS `vertical-align` mode for inline boxes and table cells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum VerticalAlignMode {
    #[default]
    Baseline,
    Sub,
    Super,
    TextTop,
    TextBottom,
    Middle,
    Top,
    Bottom,
    LengthPx(f32),
}

/// CSS `unicode-bidi` embedding/isolation mode (UAX #9).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnicodeBidiMode {
    #[default]
    Normal,
    Embed,
    Isolate,
    BidiOverride,
    IsolateOverride,
    Plaintext,
}

/// CSS `line-break` strictness for East Asian & Kinsoku Shori breaking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LineBreakRule {
    #[default]
    Auto,
    Loose,
    Normal,
    Strict,
    Anywhere,
}

/// CSS `word-break` mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WordBreakMode {
    #[default]
    Normal,
    BreakAll,
    KeepAll,
    BreakWord,
}

/// CSS Fragmentation `break-before` / `break-after` / `break-inside` hint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BreakHint {
    #[default]
    Auto,
    Avoid,
    Always,
    Page,
    Left,
    Right,
    Column,
}

/// Resolved `position: sticky` inset constraints in CSS pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StickyConstraints {
    pub top: Option<f32>,
    pub right: Option<f32>,
    pub bottom: Option<f32>,
    pub left: Option<f32>,
}

/// Table cell span and header semantics extracted from DOM attributes & tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TableSpanMeta {
    pub colspan: u16,
    pub rowspan: u16,
    pub is_header: bool,
}

impl Default for TableSpanMeta {
    fn default() -> Self {
        Self {
            colspan: 1,
            rowspan: 1,
            is_header: false,
        }
    }
}

/// Extended per-node CSS/HTML properties extracted by `ExtendedStyleMap::extract`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExtendedNodeProps {
    pub table_layout: TableLayoutMode,
    pub border_collapse: BorderCollapseMode,
    pub border_spacing: (f32, f32),
    pub caption_side: CaptionSide,
    pub vertical_align: VerticalAlignMode,
    pub isolation_isolate: bool,
    pub has_backdrop_filter: bool,
    pub unicode_bidi: UnicodeBidiMode,
    pub hyphens: bool,
    pub line_break: LineBreakRule,
    pub word_break: WordBreakMode,
    pub sticky: StickyConstraints,
    pub table_span: TableSpanMeta,
    pub is_math_root: bool,
    pub dir_attr: Option<TextDirection>,
    pub border_attr_px: Option<f32>,
    pub cellspacing_attr_px: Option<f32>,
    pub cellpadding_attr_px: Option<f32>,
    pub break_before: BreakHint,
    pub break_after: BreakHint,
    pub break_inside: BreakHint,
    pub widows: u16,
    pub orphans: u16,
    pub is_table_caption: bool,
    pub is_table_header_group: bool,
    pub is_table_footer_group: bool,
    pub is_table_row_group: bool,
    pub is_table_column: bool,
    pub is_table_column_group: bool,
}

impl Default for ExtendedNodeProps {
    fn default() -> Self {
        Self {
            table_layout: TableLayoutMode::Auto,
            border_collapse: BorderCollapseMode::Separate,
            border_spacing: (0.0, 0.0),
            caption_side: CaptionSide::Top,
            vertical_align: VerticalAlignMode::Baseline,
            isolation_isolate: false,
            has_backdrop_filter: false,
            unicode_bidi: UnicodeBidiMode::Normal,
            hyphens: false,
            line_break: LineBreakRule::Auto,
            word_break: WordBreakMode::Normal,
            sticky: StickyConstraints::default(),
            table_span: TableSpanMeta::default(),
            is_math_root: false,
            dir_attr: None,
            border_attr_px: None,
            cellspacing_attr_px: None,
            cellpadding_attr_px: None,
            break_before: BreakHint::Auto,
            break_after: BreakHint::Auto,
            break_inside: BreakHint::Auto,
            widows: 2,
            orphans: 2,
            is_table_caption: false,
            is_table_header_group: false,
            is_table_footer_group: false,
            is_table_row_group: false,
            is_table_column: false,
            is_table_column_group: false,
        }
    }
}

/// Extended positioned inline run placement carrying BiDi level, baseline, and vertical mode metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExtendedRunPlacement {
    pub node: NodeId,
    pub origin: LayoutPoint,
    pub size: LayoutSize,
    pub baseline_y: f32,
    pub text: String,
    pub font_size_px: f32,
    pub color: RgbaColor,
    pub bidi_level: u8,
    pub vertical: bool,
}

/// 2D MathML / equation draw primitive emitted by `math::layout_math_subtree`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MathDrawPrimitive {
    Text {
        origin: LayoutPoint,
        text: String,
        font_size_px: f32,
        color: RgbaColor,
    },
    Line {
        start: LayoutPoint,
        end: LayoutPoint,
        thickness: f32,
        color: RgbaColor,
    },
    Rect {
        rect: LayoutRect,
        color: RgbaColor,
    },
}

/// Complete output of `layout_document_extended`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExtendedLayoutOutput {
    pub root_box: LayoutBox,
    pub runs_by_container: BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    pub math_items: Vec<(NodeId, LayoutRect, Vec<MathDrawPrimitive>)>,
    pub display_list: DisplayList,
}
