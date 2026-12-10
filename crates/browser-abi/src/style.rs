//! Frozen CSS property vocabulary, computed style structures, and style resolution contract.

use crate::dom::NodeId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// CSS property identifier covering Slice 1–3 layout, visual, and custom properties.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PropertyId {
    Display,
    Position,
    Top,
    Right,
    Bottom,
    Left,
    Float,
    Clear,
    BoxSizing,
    Width,
    Height,
    MinWidth,
    MinHeight,
    MaxWidth,
    MaxHeight,
    MarginTop,
    MarginRight,
    MarginBottom,
    MarginLeft,
    PaddingTop,
    PaddingRight,
    PaddingBottom,
    PaddingLeft,
    BorderTopWidth,
    BorderRightWidth,
    BorderBottomWidth,
    BorderLeftWidth,
    BorderTopColor,
    BorderRightColor,
    BorderBottomColor,
    BorderLeftColor,
    BorderTopStyle,
    BorderRightStyle,
    BorderBottomStyle,
    BorderLeftStyle,
    BorderRadius,
    FlexDirection,
    FlexWrap,
    FlexGrow,
    FlexShrink,
    FlexBasis,
    JustifyContent,
    AlignItems,
    AlignSelf,
    AlignContent,
    RowGap,
    ColumnGap,
    Order,
    GridTemplateColumns,
    GridTemplateRows,
    GridAutoFlow,
    GridAutoColumns,
    GridAutoRows,
    GridColumnStart,
    GridColumnEnd,
    GridRowStart,
    GridRowEnd,
    FontFamily,
    FontSize,
    FontWeight,
    FontStyle,
    LineHeight,
    TextAlign,
    WhiteSpace,
    WritingMode,
    Direction,
    Color,
    BackgroundColor,
    Opacity,
    OverflowX,
    OverflowY,
    ZIndex,
    Visibility,
    Transform,
    Transition,
    Animation,
    Custom(String),
}

/// CSS `display` outer/inner mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DisplayMode {
    None,
    #[default]
    Block,
    Inline,
    InlineBlock,
    Flex,
    InlineFlex,
    Grid,
    InlineGrid,
    Table,
    TableRow,
    TableCell,
    ListItem,
    Contents,
}

/// CSS `position` scheme.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PositionMode {
    #[default]
    Static,
    Relative,
    Absolute,
    Fixed,
    Sticky,
}

/// CSS `float` placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloatMode {
    #[default]
    None,
    Left,
    Right,
    InlineStart,
    InlineEnd,
}

/// CSS `clear` behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClearMode {
    #[default]
    None,
    Left,
    Right,
    Both,
    InlineStart,
    InlineEnd,
}

/// CSS `box-sizing` model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BoxSizing {
    #[default]
    ContentBox,
    BorderBox,
}

/// CSS `overflow-x` / `overflow-y` clipping mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OverflowMode {
    #[default]
    Visible,
    Hidden,
    Clip,
    Scroll,
    Auto,
}

/// CSS `writing-mode` axis orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WritingMode {
    #[default]
    HorizontalTb,
    VerticalRl,
    VerticalLr,
}

/// CSS `direction` inline base direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextDirection {
    #[default]
    Ltr,
    Rtl,
}

/// 8-bit sRGBA color value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RgbaColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl RgbaColor {
    pub const TRANSPARENT: Self = Self {
        r: 0,
        g: 0,
        b: 0,
        a: 0,
    };
    pub const BLACK: Self = Self {
        r: 0,
        g: 0,
        b: 0,
        a: 255,
    };
    pub const WHITE: Self = Self {
        r: 255,
        g: 255,
        b: 255,
        a: 255,
    };

    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }
}

/// Resolved CSS `<length-percentage> | auto`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum LengthPercentageAuto {
    #[default]
    Auto,
    Px(f32),
    Percent(f32),
}

/// Four-sided box property container (`top`, `right`, `bottom`, `left`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EdgeSizes<T> {
    pub top: T,
    pub right: T,
    pub bottom: T,
    pub left: T,
}

impl<T: Copy> EdgeSizes<T> {
    pub const fn all(value: T) -> Self {
        Self {
            top: value,
            right: value,
            bottom: value,
            left: value,
        }
    }
}

/// Resolved per-element computed style consumed by layout and display-list construction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComputedStyle {
    pub display: DisplayMode,
    pub position: PositionMode,
    pub float: FloatMode,
    pub clear: ClearMode,
    pub box_sizing: BoxSizing,
    pub overflow_x: OverflowMode,
    pub overflow_y: OverflowMode,
    pub writing_mode: WritingMode,
    pub direction: TextDirection,
    pub color: RgbaColor,
    pub background_color: RgbaColor,
    pub border_color: EdgeSizes<RgbaColor>,
    pub opacity: f32,
    pub z_index: Option<i32>,
    pub width: LengthPercentageAuto,
    pub height: LengthPercentageAuto,
    pub min_width: LengthPercentageAuto,
    pub min_height: LengthPercentageAuto,
    pub max_width: LengthPercentageAuto,
    pub max_height: LengthPercentageAuto,
    pub inset: EdgeSizes<LengthPercentageAuto>,
    pub margin: EdgeSizes<LengthPercentageAuto>,
    pub padding: EdgeSizes<f32>,
    pub border_width: EdgeSizes<f32>,
    pub font_size_px: f32,
    pub line_height_px: f32,
    pub custom_properties: BTreeMap<String, String>,
}

impl Default for ComputedStyle {
    fn default() -> Self {
        Self {
            display: DisplayMode::Block,
            position: PositionMode::Static,
            float: FloatMode::None,
            clear: ClearMode::None,
            box_sizing: BoxSizing::ContentBox,
            overflow_x: OverflowMode::Visible,
            overflow_y: OverflowMode::Visible,
            writing_mode: WritingMode::HorizontalTb,
            direction: TextDirection::Ltr,
            color: RgbaColor::BLACK,
            background_color: RgbaColor::TRANSPARENT,
            border_color: EdgeSizes::all(RgbaColor::TRANSPARENT),
            opacity: 1.0,
            z_index: None,
            width: LengthPercentageAuto::Auto,
            height: LengthPercentageAuto::Auto,
            min_width: LengthPercentageAuto::Auto,
            min_height: LengthPercentageAuto::Auto,
            max_width: LengthPercentageAuto::Auto,
            max_height: LengthPercentageAuto::Auto,
            inset: EdgeSizes::all(LengthPercentageAuto::Auto),
            margin: EdgeSizes::all(LengthPercentageAuto::Px(0.0)),
            padding: EdgeSizes::all(0.0),
            border_width: EdgeSizes::all(0.0),
            font_size_px: 16.0,
            line_height_px: 19.2,
            custom_properties: BTreeMap::new(),
        }
    }
}

/// Cascade resolution interface querying computed styles and CSS custom properties.
pub trait StyleResolver {
    fn resolve_element_style(&self, node: NodeId) -> Option<ComputedStyle>;
    fn custom_property(&self, node: NodeId, name: &str) -> Option<&str>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockResolver {
        styles: BTreeMap<NodeId, ComputedStyle>,
    }

    impl StyleResolver for MockResolver {
        fn resolve_element_style(&self, node: NodeId) -> Option<ComputedStyle> {
            self.styles.get(&node).cloned()
        }

        fn custom_property(&self, node: NodeId, name: &str) -> Option<&str> {
            self.styles
                .get(&node)
                .and_then(|s| s.custom_properties.get(name))
                .map(String::as_str)
        }
    }

    #[test]
    fn computed_style_default_and_custom_properties_roundtrip() {
        let mut style = ComputedStyle {
            display: DisplayMode::Flex,
            color: RgbaColor::new(10, 20, 30, 255),
            ..Default::default()
        };
        style
            .custom_properties
            .insert("--brand-accent".to_string(), "#0055ff".to_string());

        let mut styles = BTreeMap::new();
        styles.insert(NodeId(3), style.clone());
        let resolver = MockResolver { styles };

        assert_eq!(resolver.resolve_element_style(NodeId(3)), Some(style));
        assert_eq!(
            resolver.custom_property(NodeId(3), "--brand-accent"),
            Some("#0055ff")
        );
        assert_eq!(resolver.custom_property(NodeId(3), "--missing"), None);
    }
}
