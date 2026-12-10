//! Clean-room W3C CSS Values, Units, Property Metadata, Shorthand Expansion, and Longhand Parsers.

use crate::ValueEvalContext;
use crate::color::CssColor;
use crate::math::{
    CalcExpr, CalcResolved, CalcType, eval_calc, is_math_function_name, parse_math_function,
    sanitize_computed_float,
};
use browser_abi::style::{
    BoxSizing, ClearMode, DisplayMode, FloatMode, LengthPercentageAuto, OverflowMode, PositionMode,
    PropertyId, TextDirection, WritingMode,
};
use css_syntax::{ComponentValue, TokenKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CssWideKeyword {
    Initial,
    Inherit,
    Unset,
    Revert,
    RevertLayer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LengthUnit {
    Px,
    Cm,
    Mm,
    Q,
    In,
    Pt,
    Pc,
    Em,
    Rem,
    Ex,
    Ch,
    Cap,
    Ic,
    Lh,
    Rlh,
    Vw,
    Vh,
    Vmin,
    Vmax,
    Svw,
    Svh,
    Svmin,
    Svmax,
    Lvw,
    Lvh,
    Lvmin,
    Lvmax,
    Dvw,
    Dvh,
    Dvmin,
    Dvmax,
    Vi,
    Vb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AngleUnit {
    Deg,
    Rad,
    Grad,
    Turn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimeUnit {
    S,
    Ms,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DimensionUnit {
    Length(LengthUnit),
    Angle(AngleUnit),
    Time(TimeUnit),
    Fr,
    Dppx,
    Dpi,
    Dpcm,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedLength {
    Zero,
    Unit(f32, LengthUnit),
    Calc(CalcExpr),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedLengthPercentage {
    Length(SpecifiedLength),
    Percentage(f32),
    Calc(CalcExpr),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedLengthPercentageAuto {
    Auto,
    LengthPercentage(SpecifiedLengthPercentage),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedLengthPercentageNone {
    None,
    LengthPercentage(SpecifiedLengthPercentage),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedNumber {
    Value(f32),
    Calc(CalcExpr),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedInteger {
    Value(i32),
    Calc(CalcExpr),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedBorderWidth {
    Thin,
    Medium,
    Thick,
    Length(SpecifiedLength),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BorderStyle {
    #[default]
    None,
    Hidden,
    Dotted,
    Dashed,
    Solid,
    Double,
    Groove,
    Ridge,
    Inset,
    Outset,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpecifiedBorderRadius {
    pub top_left: (SpecifiedLengthPercentage, SpecifiedLengthPercentage),
    pub top_right: (SpecifiedLengthPercentage, SpecifiedLengthPercentage),
    pub bottom_right: (SpecifiedLengthPercentage, SpecifiedLengthPercentage),
    pub bottom_left: (SpecifiedLengthPercentage, SpecifiedLengthPercentage),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlexDirection {
    #[default]
    Row,
    RowReverse,
    Column,
    ColumnReverse,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlexWrap {
    #[default]
    Nowrap,
    Wrap,
    WrapReverse,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedFlexBasis {
    Auto,
    Content,
    LengthPercentage(SpecifiedLengthPercentage),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum JustifyContent {
    #[default]
    Normal,
    FlexStart,
    FlexEnd,
    Center,
    SpaceBetween,
    SpaceAround,
    SpaceEvenly,
    Start,
    End,
    Left,
    Right,
    Stretch,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlignItems {
    #[default]
    Normal,
    Stretch,
    Center,
    Start,
    End,
    FlexStart,
    FlexEnd,
    SelfStart,
    SelfEnd,
    Baseline,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlignContent {
    #[default]
    Normal,
    Stretch,
    Center,
    Start,
    End,
    FlexStart,
    FlexEnd,
    SpaceBetween,
    SpaceAround,
    SpaceEvenly,
    Baseline,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedGap {
    Normal,
    LengthPercentage(SpecifiedLengthPercentage),
}

#[derive(Clone, Debug, PartialEq)]
pub enum GridTrackSize {
    LengthPercentage(SpecifiedLengthPercentage),
    Fr(f32),
    MinContent,
    MaxContent,
    Auto,
    MinMax(Box<GridTrackSize>, Box<GridTrackSize>),
    FitContent(SpecifiedLengthPercentage),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GridRepeatCount {
    Count(u32),
    AutoFill,
    AutoFit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GridTrackEntry {
    Single(GridTrackSize),
    Repeat(GridRepeatCount, Vec<GridTrackSize>),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum GridTrackList {
    #[default]
    None,
    Tracks(Vec<GridTrackEntry>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GridAutoFlow {
    #[default]
    Row,
    Column,
    RowDense,
    ColumnDense,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GridLine {
    #[default]
    Auto,
    Span(i32, Option<String>),
    Line(i32, Option<String>),
    Ident(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FontSizeKeyword {
    XxSmall,
    XSmall,
    Small,
    Medium,
    Large,
    XLarge,
    XxLarge,
    XxxLarge,
    Smaller,
    Larger,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedFontSize {
    LengthPercentage(SpecifiedLengthPercentage),
    Keyword(FontSizeKeyword),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FontWeight {
    #[default]
    Normal,
    Bold,
    Bolder,
    Lighter,
    Number(f32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FontStyleMode {
    #[default]
    Normal,
    Italic,
    Oblique(Option<f32>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedLineHeight {
    Normal,
    Number(SpecifiedNumber),
    LengthPercentage(SpecifiedLengthPercentage),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAlignMode {
    #[default]
    Start,
    End,
    Left,
    Right,
    Center,
    Justify,
    MatchParent,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WhiteSpaceMode {
    #[default]
    Normal,
    Nowrap,
    Pre,
    PreWrap,
    PreLine,
    BreakSpaces,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecifiedZIndex {
    Auto,
    Integer(SpecifiedInteger),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VisibilityMode {
    #[default]
    Visible,
    Hidden,
    Collapse,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TransformOp {
    Translate(SpecifiedLengthPercentage, SpecifiedLengthPercentage),
    TranslateX(SpecifiedLengthPercentage),
    TranslateY(SpecifiedLengthPercentage),
    Translate3d(
        SpecifiedLengthPercentage,
        SpecifiedLengthPercentage,
        SpecifiedLength,
    ),
    Scale(f32, f32),
    ScaleX(f32),
    ScaleY(f32),
    Rotate(f32),
    Rotate3d(f32, f32, f32, f32),
    Skew(f32, f32),
    SkewX(f32),
    SkewY(f32),
    Matrix([f32; 6]),
    Matrix3d([f32; 16]),
    Perspective(Option<SpecifiedLength>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ContainerType {
    #[default]
    Normal,
    Size,
    InlineSize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepPosition {
    JumpStart,
    JumpEnd,
    JumpNone,
    JumpBoth,
    Start,
    End,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TimingFunction {
    #[default]
    Ease,
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    CubicBezier(f32, f32, f32, f32),
    Steps(u32, StepPosition),
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransitionSpec {
    pub property: String,
    pub duration_sec: f32,
    pub timing_function: TimingFunction,
    pub delay_sec: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnimationDirection {
    #[default]
    Normal,
    Reverse,
    Alternate,
    AlternateReverse,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnimationFillMode {
    #[default]
    None,
    Forwards,
    Backwards,
    Both,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnimationPlayState {
    #[default]
    Running,
    Paused,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnimationIterationCount {
    Infinite,
    Number(f32),
}

impl Default for AnimationIterationCount {
    fn default() -> Self {
        Self::Number(1.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimationSpec {
    pub name: String,
    pub duration_sec: f32,
    pub timing_function: TimingFunction,
    pub delay_sec: f32,
    pub iteration_count: AnimationIterationCount,
    pub direction: AnimationDirection,
    pub fill_mode: AnimationFillMode,
    pub play_state: AnimationPlayState,
}

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum SpecifiedPropertyValue {
    CssWide(CssWideKeyword),
    PendingSubstitution,
    Display(DisplayMode),
    Position(PositionMode),
    Float(FloatMode),
    Clear(ClearMode),
    BoxSizing(BoxSizing),
    Overflow(OverflowMode),
    WritingMode(WritingMode),
    Direction(TextDirection),
    LengthPercentage(SpecifiedLengthPercentage),
    LengthPercentageAuto(SpecifiedLengthPercentageAuto),
    LengthPercentageNone(SpecifiedLengthPercentageNone),
    BorderWidth(SpecifiedBorderWidth),
    BorderStyle(BorderStyle),
    BorderRadius(SpecifiedBorderRadius),
    Color(CssColor),
    Number(SpecifiedNumber),
    Integer(SpecifiedInteger),
    ZIndex(SpecifiedZIndex),
    FlexDirection(FlexDirection),
    FlexWrap(FlexWrap),
    FlexBasis(SpecifiedFlexBasis),
    JustifyContent(JustifyContent),
    AlignItems(AlignItems),
    AlignSelf(Option<AlignItems>),
    AlignContent(AlignContent),
    Gap(SpecifiedGap),
    GridTrackList(GridTrackList),
    GridAutoFlow(GridAutoFlow),
    GridLine(GridLine),
    FontFamily(Vec<String>),
    FontSize(SpecifiedFontSize),
    FontWeight(FontWeight),
    FontStyle(FontStyleMode),
    LineHeight(SpecifiedLineHeight),
    TextAlign(TextAlignMode),
    WhiteSpace(WhiteSpaceMode),
    Visibility(VisibilityMode),
    Transform(Vec<TransformOp>),
    Transitions(Vec<TransitionSpec>),
    Animations(Vec<AnimationSpec>),
    ContainerType(ContainerType),
    ContainerNames(Vec<String>),
}

/// Property metadata table entry (inheritance + animatability + `all` shorthand inclusion).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropertyMetadata {
    pub inherited: bool,
    pub animatable: bool,
    pub resets_by_all: bool,
}

pub(crate) fn length_unit_from_str(unit: &str) -> Option<LengthUnit> {
    match unit.to_ascii_lowercase().as_str() {
        "px" => Some(LengthUnit::Px),
        "cm" => Some(LengthUnit::Cm),
        "mm" => Some(LengthUnit::Mm),
        "q" => Some(LengthUnit::Q),
        "in" => Some(LengthUnit::In),
        "pt" => Some(LengthUnit::Pt),
        "pc" => Some(LengthUnit::Pc),
        "em" => Some(LengthUnit::Em),
        "rem" => Some(LengthUnit::Rem),
        "ex" => Some(LengthUnit::Ex),
        "ch" => Some(LengthUnit::Ch),
        "cap" => Some(LengthUnit::Cap),
        "ic" => Some(LengthUnit::Ic),
        "lh" => Some(LengthUnit::Lh),
        "rlh" => Some(LengthUnit::Rlh),
        "vw" => Some(LengthUnit::Vw),
        "vh" => Some(LengthUnit::Vh),
        "vmin" => Some(LengthUnit::Vmin),
        "vmax" => Some(LengthUnit::Vmax),
        "svw" => Some(LengthUnit::Svw),
        "svh" => Some(LengthUnit::Svh),
        "svmin" => Some(LengthUnit::Svmin),
        "svmax" => Some(LengthUnit::Svmax),
        "lvw" => Some(LengthUnit::Lvw),
        "lvh" => Some(LengthUnit::Lvh),
        "lvmin" => Some(LengthUnit::Lvmin),
        "lvmax" => Some(LengthUnit::Lvmax),
        "dvw" => Some(LengthUnit::Dvw),
        "dvh" => Some(LengthUnit::Dvh),
        "dvmin" => Some(LengthUnit::Dvmin),
        "dvmax" => Some(LengthUnit::Dvmax),
        "vi" => Some(LengthUnit::Vi),
        "vb" => Some(LengthUnit::Vb),
        _ => None,
    }
}

pub(crate) fn angle_unit_from_str(unit: &str) -> Option<AngleUnit> {
    match unit.to_ascii_lowercase().as_str() {
        "deg" => Some(AngleUnit::Deg),
        "rad" => Some(AngleUnit::Rad),
        "grad" => Some(AngleUnit::Grad),
        "turn" => Some(AngleUnit::Turn),
        _ => None,
    }
}

pub(crate) fn time_unit_from_str(unit: &str) -> Option<TimeUnit> {
    match unit.to_ascii_lowercase().as_str() {
        "s" => Some(TimeUnit::S),
        "ms" => Some(TimeUnit::Ms),
        _ => None,
    }
}

pub(crate) fn dimension_unit_from_str(unit: &str) -> Option<DimensionUnit> {
    if let Some(lu) = length_unit_from_str(unit) {
        return Some(DimensionUnit::Length(lu));
    }
    if let Some(au) = angle_unit_from_str(unit) {
        return Some(DimensionUnit::Angle(au));
    }
    if let Some(tu) = time_unit_from_str(unit) {
        return Some(DimensionUnit::Time(tu));
    }
    match unit.to_ascii_lowercase().as_str() {
        "fr" => Some(DimensionUnit::Fr),
        "dppx" | "x" => Some(DimensionUnit::Dppx),
        "dpi" => Some(DimensionUnit::Dpi),
        "dpcm" => Some(DimensionUnit::Dpcm),
        _ => None,
    }
}

pub fn property_id_from_name(name: &str) -> Option<PropertyId> {
    if name.starts_with("--") {
        // Per CSS Variables / WPT variable-empty-name-reserved.html, `--` alone is reserved.
        return if name.len() > 2 {
            Some(PropertyId::Custom(name.to_string()))
        } else {
            None
        };
    }
    match name.to_ascii_lowercase().as_str() {
        "display" => Some(PropertyId::Display),
        "position" => Some(PropertyId::Position),
        "top" => Some(PropertyId::Top),
        "right" => Some(PropertyId::Right),
        "bottom" => Some(PropertyId::Bottom),
        "left" => Some(PropertyId::Left),
        "float" => Some(PropertyId::Float),
        "clear" => Some(PropertyId::Clear),
        "box-sizing" => Some(PropertyId::BoxSizing),
        "width" => Some(PropertyId::Width),
        "height" => Some(PropertyId::Height),
        "min-width" => Some(PropertyId::MinWidth),
        "min-height" => Some(PropertyId::MinHeight),
        "max-width" => Some(PropertyId::MaxWidth),
        "max-height" => Some(PropertyId::MaxHeight),
        "margin-top" => Some(PropertyId::MarginTop),
        "margin-right" => Some(PropertyId::MarginRight),
        "margin-bottom" => Some(PropertyId::MarginBottom),
        "margin-left" => Some(PropertyId::MarginLeft),
        "padding-top" => Some(PropertyId::PaddingTop),
        "padding-right" => Some(PropertyId::PaddingRight),
        "padding-bottom" => Some(PropertyId::PaddingBottom),
        "padding-left" => Some(PropertyId::PaddingLeft),
        "border-top-width" => Some(PropertyId::BorderTopWidth),
        "border-right-width" => Some(PropertyId::BorderRightWidth),
        "border-bottom-width" => Some(PropertyId::BorderBottomWidth),
        "border-left-width" => Some(PropertyId::BorderLeftWidth),
        "border-top-color" => Some(PropertyId::BorderTopColor),
        "border-right-color" => Some(PropertyId::BorderRightColor),
        "border-bottom-color" => Some(PropertyId::BorderBottomColor),
        "border-left-color" => Some(PropertyId::BorderLeftColor),
        "border-top-style" => Some(PropertyId::BorderTopStyle),
        "border-right-style" => Some(PropertyId::BorderRightStyle),
        "border-bottom-style" => Some(PropertyId::BorderBottomStyle),
        "border-left-style" => Some(PropertyId::BorderLeftStyle),
        "border-radius" => Some(PropertyId::BorderRadius),
        "flex-direction" => Some(PropertyId::FlexDirection),
        "flex-wrap" => Some(PropertyId::FlexWrap),
        "flex-grow" => Some(PropertyId::FlexGrow),
        "flex-shrink" => Some(PropertyId::FlexShrink),
        "flex-basis" => Some(PropertyId::FlexBasis),
        "justify-content" => Some(PropertyId::JustifyContent),
        "align-items" => Some(PropertyId::AlignItems),
        "align-self" => Some(PropertyId::AlignSelf),
        "align-content" => Some(PropertyId::AlignContent),
        "row-gap" => Some(PropertyId::RowGap),
        "column-gap" => Some(PropertyId::ColumnGap),
        "order" => Some(PropertyId::Order),
        "grid-template-columns" => Some(PropertyId::GridTemplateColumns),
        "grid-template-rows" => Some(PropertyId::GridTemplateRows),
        "grid-auto-flow" => Some(PropertyId::GridAutoFlow),
        "grid-auto-columns" => Some(PropertyId::GridAutoColumns),
        "grid-auto-rows" => Some(PropertyId::GridAutoRows),
        "grid-column-start" => Some(PropertyId::GridColumnStart),
        "grid-column-end" => Some(PropertyId::GridColumnEnd),
        "grid-row-start" => Some(PropertyId::GridRowStart),
        "grid-row-end" => Some(PropertyId::GridRowEnd),
        "font-family" => Some(PropertyId::FontFamily),
        "font-size" => Some(PropertyId::FontSize),
        "font-weight" => Some(PropertyId::FontWeight),
        "font-style" => Some(PropertyId::FontStyle),
        "line-height" => Some(PropertyId::LineHeight),
        "text-align" => Some(PropertyId::TextAlign),
        "white-space" => Some(PropertyId::WhiteSpace),
        "writing-mode" => Some(PropertyId::WritingMode),
        "direction" => Some(PropertyId::Direction),
        "color" => Some(PropertyId::Color),
        "background-color" => Some(PropertyId::BackgroundColor),
        "opacity" => Some(PropertyId::Opacity),
        "overflow-x" => Some(PropertyId::OverflowX),
        "overflow-y" => Some(PropertyId::OverflowY),
        "z-index" => Some(PropertyId::ZIndex),
        "visibility" => Some(PropertyId::Visibility),
        "transform" => Some(PropertyId::Transform),
        "transition" => Some(PropertyId::Transition),
        "animation" => Some(PropertyId::Animation),
        "container-type" => Some(PropertyId::Custom("container-type".to_string())),
        "container-name" => Some(PropertyId::Custom("container-name".to_string())),
        _ => None,
    }
}

pub fn property_metadata(id: &PropertyId) -> PropertyMetadata {
    match id {
        PropertyId::FontFamily
        | PropertyId::FontSize
        | PropertyId::FontWeight
        | PropertyId::FontStyle
        | PropertyId::LineHeight
        | PropertyId::TextAlign
        | PropertyId::WhiteSpace
        | PropertyId::Color
        | PropertyId::Visibility => PropertyMetadata {
            inherited: true,
            animatable: !matches!(
                id,
                PropertyId::FontFamily
                    | PropertyId::FontStyle
                    | PropertyId::TextAlign
                    | PropertyId::WhiteSpace
            ),
            resets_by_all: true,
        },
        PropertyId::WritingMode => PropertyMetadata {
            inherited: true,
            animatable: false,
            resets_by_all: false,
        },
        PropertyId::Direction => PropertyMetadata {
            inherited: true,
            animatable: false,
            resets_by_all: false,
        },
        PropertyId::Custom(name) => {
            if name.starts_with("--") {
                PropertyMetadata {
                    inherited: true,
                    animatable: false,
                    resets_by_all: false,
                }
            } else {
                PropertyMetadata {
                    inherited: false,
                    animatable: false,
                    resets_by_all: true,
                }
            }
        }
        PropertyId::Display
        | PropertyId::Position
        | PropertyId::Float
        | PropertyId::Clear
        | PropertyId::BoxSizing
        | PropertyId::OverflowX
        | PropertyId::OverflowY
        | PropertyId::BorderTopStyle
        | PropertyId::BorderRightStyle
        | PropertyId::BorderBottomStyle
        | PropertyId::BorderLeftStyle
        | PropertyId::FlexDirection
        | PropertyId::FlexWrap
        | PropertyId::JustifyContent
        | PropertyId::AlignItems
        | PropertyId::AlignSelf
        | PropertyId::AlignContent
        | PropertyId::GridAutoFlow
        | PropertyId::GridAutoColumns
        | PropertyId::GridAutoRows
        | PropertyId::GridColumnStart
        | PropertyId::GridColumnEnd
        | PropertyId::GridRowStart
        | PropertyId::GridRowEnd
        | PropertyId::Transition
        | PropertyId::Animation => PropertyMetadata {
            inherited: false,
            animatable: false,
            resets_by_all: true,
        },
        PropertyId::Top
        | PropertyId::Right
        | PropertyId::Bottom
        | PropertyId::Left
        | PropertyId::Width
        | PropertyId::Height
        | PropertyId::MinWidth
        | PropertyId::MinHeight
        | PropertyId::MaxWidth
        | PropertyId::MaxHeight
        | PropertyId::MarginTop
        | PropertyId::MarginRight
        | PropertyId::MarginBottom
        | PropertyId::MarginLeft
        | PropertyId::PaddingTop
        | PropertyId::PaddingRight
        | PropertyId::PaddingBottom
        | PropertyId::PaddingLeft
        | PropertyId::BorderTopWidth
        | PropertyId::BorderRightWidth
        | PropertyId::BorderBottomWidth
        | PropertyId::BorderLeftWidth
        | PropertyId::BorderTopColor
        | PropertyId::BorderRightColor
        | PropertyId::BorderBottomColor
        | PropertyId::BorderLeftColor
        | PropertyId::BorderRadius
        | PropertyId::FlexGrow
        | PropertyId::FlexShrink
        | PropertyId::FlexBasis
        | PropertyId::RowGap
        | PropertyId::ColumnGap
        | PropertyId::Order
        | PropertyId::GridTemplateColumns
        | PropertyId::GridTemplateRows
        | PropertyId::BackgroundColor
        | PropertyId::Opacity
        | PropertyId::ZIndex
        | PropertyId::Transform => PropertyMetadata {
            inherited: false,
            animatable: true,
            resets_by_all: true,
        },
    }
}

pub(crate) fn trim_whitespace<'a, 'b>(
    values: &'b [ComponentValue<'a>],
) -> &'b [ComponentValue<'a>] {
    let mut start = 0;
    let mut end = values.len();
    while start < end
        && matches!(
            &values[start],
            ComponentValue::PreservedToken(tok) if tok.kind.is_whitespace()
        )
    {
        start += 1;
    }
    while end > start
        && matches!(
            &values[end - 1],
            ComponentValue::PreservedToken(tok) if tok.kind.is_whitespace()
        )
    {
        end -= 1;
    }
    &values[start..end]
}

pub fn parse_css_wide_keyword(values: &[ComponentValue<'_>]) -> Option<CssWideKeyword> {
    let trimmed = trim_whitespace(values);
    if trimmed.len() != 1 {
        return None;
    }
    let ComponentValue::PreservedToken(tok) = &trimmed[0] else {
        return None;
    };
    let TokenKind::Ident(ident) = &tok.kind else {
        return None;
    };
    match ident.to_ascii_lowercase().as_str() {
        "initial" => Some(CssWideKeyword::Initial),
        "inherit" => Some(CssWideKeyword::Inherit),
        "unset" => Some(CssWideKeyword::Unset),
        "revert" => Some(CssWideKeyword::Revert),
        "revert-layer" => Some(CssWideKeyword::RevertLayer),
        _ => None,
    }
}

pub(crate) fn resolve_length_unit_f64(value: f64, unit: LengthUnit, ctx: &ValueEvalContext) -> f64 {
    match unit {
        LengthUnit::Px => value,
        LengthUnit::In => value * 96.0,
        LengthUnit::Cm => value * (96.0 / 2.54),
        LengthUnit::Mm => value * (96.0 / 25.4),
        LengthUnit::Q => value * (96.0 / 101.6),
        LengthUnit::Pt => value * (96.0 / 72.0),
        LengthUnit::Pc => value * 16.0,
        LengthUnit::Em => value * f64::from(ctx.element_font_size_px),
        LengthUnit::Rem => value * f64::from(ctx.root_font_size_px),
        LengthUnit::Ex => value * f64::from(ctx.ex_height_px),
        LengthUnit::Ch => value * f64::from(ctx.ch_advance_px),
        LengthUnit::Cap => value * f64::from(ctx.cap_height_px),
        LengthUnit::Ic => value * f64::from(ctx.ic_advance_px),
        LengthUnit::Lh => value * f64::from(ctx.element_line_height_px),
        LengthUnit::Rlh => value * f64::from(ctx.root_line_height_px),
        LengthUnit::Vw | LengthUnit::Svw | LengthUnit::Lvw | LengthUnit::Dvw => {
            value * f64::from(ctx.viewport_width_px) / 100.0
        }
        LengthUnit::Vh | LengthUnit::Svh | LengthUnit::Lvh | LengthUnit::Dvh => {
            value * f64::from(ctx.viewport_height_px) / 100.0
        }
        LengthUnit::Vmin | LengthUnit::Svmin | LengthUnit::Lvmin | LengthUnit::Dvmin => {
            value * f64::from(ctx.viewport_width_px.min(ctx.viewport_height_px)) / 100.0
        }
        LengthUnit::Vmax | LengthUnit::Svmax | LengthUnit::Lvmax | LengthUnit::Dvmax => {
            value * f64::from(ctx.viewport_width_px.max(ctx.viewport_height_px)) / 100.0
        }
        LengthUnit::Vi => {
            let inline_vp = if ctx.writing_mode == WritingMode::HorizontalTb {
                ctx.viewport_width_px
            } else {
                ctx.viewport_height_px
            };
            value * f64::from(inline_vp) / 100.0
        }
        LengthUnit::Vb => {
            let block_vp = if ctx.writing_mode == WritingMode::HorizontalTb {
                ctx.viewport_height_px
            } else {
                ctx.viewport_width_px
            };
            value * f64::from(block_vp) / 100.0
        }
    }
}

/// Resolves a `SpecifiedLength` to CSS pixels (`px`).
pub fn resolve_length(len: &SpecifiedLength, ctx: &ValueEvalContext) -> f32 {
    match len {
        SpecifiedLength::Zero => 0.0,
        SpecifiedLength::Unit(v, u) => {
            sanitize_computed_float(resolve_length_unit_f64(f64::from(*v), *u, ctx), false)
        }
        SpecifiedLength::Calc(expr) => match eval_calc(expr, ctx, None, CalcType::Length) {
            Ok(CalcResolved::Px(px)) => sanitize_computed_float(px, false),
            _ => 0.0,
        },
    }
}

pub fn resolve_length_percentage_auto(
    val: &SpecifiedLengthPercentageAuto,
    ctx: &ValueEvalContext,
) -> LengthPercentageAuto {
    match val {
        SpecifiedLengthPercentageAuto::Auto => LengthPercentageAuto::Auto,
        SpecifiedLengthPercentageAuto::LengthPercentage(lp) => match lp {
            SpecifiedLengthPercentage::Length(l) => {
                LengthPercentageAuto::Px(resolve_length(l, ctx))
            }
            SpecifiedLengthPercentage::Percentage(p) => LengthPercentageAuto::Percent(*p),
            SpecifiedLengthPercentage::Calc(expr) => {
                match eval_calc(expr, ctx, None, CalcType::LengthOrPercent) {
                    Ok(CalcResolved::Px(px)) => {
                        LengthPercentageAuto::Px(sanitize_computed_float(px, false))
                    }
                    Ok(CalcResolved::Percent(p)) => {
                        LengthPercentageAuto::Percent(sanitize_computed_float(p, false))
                    }
                    Ok(CalcResolved::LengthPercent { px, percent }) => {
                        if percent == 0.0 {
                            LengthPercentageAuto::Px(sanitize_computed_float(px, false))
                        } else if px == 0.0 {
                            LengthPercentageAuto::Percent(sanitize_computed_float(percent, false))
                        } else {
                            // Frozen `LengthPercentageAuto` has no mixed variant; retain pixel component until basis is supplied.
                            LengthPercentageAuto::Px(sanitize_computed_float(px, false))
                        }
                    }
                    _ => LengthPercentageAuto::Auto,
                }
            }
        },
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedLonghand {
    pub property: PropertyId,
    pub value: SpecifiedPropertyValue,
    pub important: bool,
    /// True when declaration contains `var()` and must defer parsing until Phase 2 substitution.
    pub is_pending_substitution: bool,
    pub raw_tokens: Option<Vec<ComponentValue<'static>>>,
}

pub(crate) fn component_values_into_owned(
    values: &[ComponentValue<'_>],
) -> Vec<ComponentValue<'static>> {
    fn clone_cv(cv: &ComponentValue<'_>, depth: usize) -> ComponentValue<'static> {
        if depth > 128 {
            return ComponentValue::PreservedToken(css_syntax::SpannedToken::new(
                TokenKind::Whitespace,
                cv.span(),
            ));
        }
        match cv {
            ComponentValue::PreservedToken(tok) => {
                ComponentValue::PreservedToken(tok.clone().into_owned())
            }
            ComponentValue::SimpleBlock(b) => {
                ComponentValue::SimpleBlock(css_syntax::SimpleBlock {
                    kind: b.kind,
                    value: b.value.iter().map(|c| clone_cv(c, depth + 1)).collect(),
                    span: b.span,
                })
            }
            ComponentValue::Function(f) => ComponentValue::Function(css_syntax::Function {
                name: std::borrow::Cow::Owned(f.name.to_string()),
                value: f.value.iter().map(|c| clone_cv(c, depth + 1)).collect(),
                span: f.span,
            }),
        }
    }
    values.iter().map(|c| clone_cv(c, 0)).collect()
}

fn all_resettable_property_ids() -> Vec<PropertyId> {
    use PropertyId::*;
    vec![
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
        Custom("container-type".to_string()),
        Custom("container-name".to_string()),
    ]
}

fn target_longhands_for_name(lower_name: &str) -> Option<Vec<PropertyId>> {
    if let Some(id) = property_id_from_name(lower_name) {
        return Some(vec![id]);
    }
    match lower_name {
        "all" => Some(all_resettable_property_ids()),
        "margin" => Some(vec![
            PropertyId::MarginTop,
            PropertyId::MarginRight,
            PropertyId::MarginBottom,
            PropertyId::MarginLeft,
        ]),
        "padding" => Some(vec![
            PropertyId::PaddingTop,
            PropertyId::PaddingRight,
            PropertyId::PaddingBottom,
            PropertyId::PaddingLeft,
        ]),
        "inset" => Some(vec![
            PropertyId::Top,
            PropertyId::Right,
            PropertyId::Bottom,
            PropertyId::Left,
        ]),
        "margin-inline" | "margin-inline-start" | "margin-inline-end" => {
            if lower_name == "margin-inline-start" {
                Some(vec![PropertyId::MarginLeft])
            } else if lower_name == "margin-inline-end" {
                Some(vec![PropertyId::MarginRight])
            } else {
                Some(vec![PropertyId::MarginLeft, PropertyId::MarginRight])
            }
        }
        "margin-block" | "margin-block-start" | "margin-block-end" => {
            if lower_name == "margin-block-start" {
                Some(vec![PropertyId::MarginTop])
            } else if lower_name == "margin-block-end" {
                Some(vec![PropertyId::MarginBottom])
            } else {
                Some(vec![PropertyId::MarginTop, PropertyId::MarginBottom])
            }
        }
        "padding-inline" | "padding-inline-start" | "padding-inline-end" => {
            if lower_name == "padding-inline-start" {
                Some(vec![PropertyId::PaddingLeft])
            } else if lower_name == "padding-inline-end" {
                Some(vec![PropertyId::PaddingRight])
            } else {
                Some(vec![PropertyId::PaddingLeft, PropertyId::PaddingRight])
            }
        }
        "padding-block" | "padding-block-start" | "padding-block-end" => {
            if lower_name == "padding-block-start" {
                Some(vec![PropertyId::PaddingTop])
            } else if lower_name == "padding-block-end" {
                Some(vec![PropertyId::PaddingBottom])
            } else {
                Some(vec![PropertyId::PaddingTop, PropertyId::PaddingBottom])
            }
        }
        "inset-inline" | "inset-inline-start" | "inset-inline-end" => {
            if lower_name == "inset-inline-start" {
                Some(vec![PropertyId::Left])
            } else if lower_name == "inset-inline-end" {
                Some(vec![PropertyId::Right])
            } else {
                Some(vec![PropertyId::Left, PropertyId::Right])
            }
        }
        "inset-block" | "inset-block-start" | "inset-block-end" => {
            if lower_name == "inset-block-start" {
                Some(vec![PropertyId::Top])
            } else if lower_name == "inset-block-end" {
                Some(vec![PropertyId::Bottom])
            } else {
                Some(vec![PropertyId::Top, PropertyId::Bottom])
            }
        }
        "inline-size" => Some(vec![PropertyId::Width]),
        "block-size" => Some(vec![PropertyId::Height]),
        "min-inline-size" => Some(vec![PropertyId::MinWidth]),
        "min-block-size" => Some(vec![PropertyId::MinHeight]),
        "max-inline-size" => Some(vec![PropertyId::MaxWidth]),
        "max-block-size" => Some(vec![PropertyId::MaxHeight]),
        "border-width" => Some(vec![
            PropertyId::BorderTopWidth,
            PropertyId::BorderRightWidth,
            PropertyId::BorderBottomWidth,
            PropertyId::BorderLeftWidth,
        ]),
        "border-color" => Some(vec![
            PropertyId::BorderTopColor,
            PropertyId::BorderRightColor,
            PropertyId::BorderBottomColor,
            PropertyId::BorderLeftColor,
        ]),
        "border-style" => Some(vec![
            PropertyId::BorderTopStyle,
            PropertyId::BorderRightStyle,
            PropertyId::BorderBottomStyle,
            PropertyId::BorderLeftStyle,
        ]),
        "border-top" => Some(vec![
            PropertyId::BorderTopWidth,
            PropertyId::BorderTopStyle,
            PropertyId::BorderTopColor,
        ]),
        "border-right" => Some(vec![
            PropertyId::BorderRightWidth,
            PropertyId::BorderRightStyle,
            PropertyId::BorderRightColor,
        ]),
        "border-bottom" => Some(vec![
            PropertyId::BorderBottomWidth,
            PropertyId::BorderBottomStyle,
            PropertyId::BorderBottomColor,
        ]),
        "border-left" => Some(vec![
            PropertyId::BorderLeftWidth,
            PropertyId::BorderLeftStyle,
            PropertyId::BorderLeftColor,
        ]),
        "border" => Some(vec![
            PropertyId::BorderTopWidth,
            PropertyId::BorderRightWidth,
            PropertyId::BorderBottomWidth,
            PropertyId::BorderLeftWidth,
            PropertyId::BorderTopStyle,
            PropertyId::BorderRightStyle,
            PropertyId::BorderBottomStyle,
            PropertyId::BorderLeftStyle,
            PropertyId::BorderTopColor,
            PropertyId::BorderRightColor,
            PropertyId::BorderBottomColor,
            PropertyId::BorderLeftColor,
        ]),
        "overflow" => Some(vec![PropertyId::OverflowX, PropertyId::OverflowY]),
        "gap" => Some(vec![PropertyId::RowGap, PropertyId::ColumnGap]),
        "flex" => Some(vec![
            PropertyId::FlexGrow,
            PropertyId::FlexShrink,
            PropertyId::FlexBasis,
        ]),
        "flex-flow" => Some(vec![PropertyId::FlexDirection, PropertyId::FlexWrap]),
        "grid-column" => Some(vec![PropertyId::GridColumnStart, PropertyId::GridColumnEnd]),
        "grid-row" => Some(vec![PropertyId::GridRowStart, PropertyId::GridRowEnd]),
        "place-content" => Some(vec![PropertyId::AlignContent, PropertyId::JustifyContent]),
        "background" => Some(vec![PropertyId::BackgroundColor]),
        "font" => Some(vec![
            PropertyId::FontStyle,
            PropertyId::FontWeight,
            PropertyId::FontSize,
            PropertyId::LineHeight,
            PropertyId::FontFamily,
        ]),
        "container" => Some(vec![
            PropertyId::Custom("container-name".to_string()),
            PropertyId::Custom("container-type".to_string()),
        ]),
        _ => None,
    }
}

fn make_longhand(
    property: PropertyId,
    value: SpecifiedPropertyValue,
    important: bool,
) -> ParsedLonghand {
    ParsedLonghand {
        property,
        value,
        important,
        is_pending_substitution: false,
        raw_tokens: None,
    }
}

/// Expands a CSS shorthand (or logical property / standard longhand) into canonical `ParsedLonghand`s.
/// Invalid syntax for the property returns `Err(())` (dropped at parse time per CSS Cascade §3).
#[allow(clippy::result_unit_err)]
pub fn parse_and_expand_declaration(
    name: &str,
    values: &[ComponentValue<'_>],
    important: bool,
) -> Result<Vec<ParsedLonghand>, ()> {
    if name.starts_with("--") {
        if name.len() <= 2 {
            return Err(());
        }
        if !values.is_empty() && !css_syntax::is_valid_declaration_value(values) {
            return Err(());
        }
        if !crate::custom_props::validate_var_calls_in_values(values) {
            return Err(());
        }
        if let Some(kw) = parse_css_wide_keyword(values) {
            return Ok(vec![make_longhand(
                PropertyId::Custom(name.to_string()),
                SpecifiedPropertyValue::CssWide(kw),
                important,
            )]);
        }
        return Ok(vec![ParsedLonghand {
            property: PropertyId::Custom(name.to_string()),
            value: SpecifiedPropertyValue::PendingSubstitution,
            important,
            is_pending_substitution: true,
            raw_tokens: Some(component_values_into_owned(values)),
        }]);
    }

    if !css_syntax::is_valid_declaration_value(values) {
        return Err(());
    }
    if !crate::custom_props::validate_var_calls_in_values(values) {
        return Err(());
    }

    let lower = name.to_ascii_lowercase();

    if crate::custom_props::contains_var_function(values) {
        let targets = target_longhands_for_name(&lower).ok_or(())?;
        let owned = component_values_into_owned(values);
        return Ok(targets
            .into_iter()
            .map(|property| ParsedLonghand {
                property,
                value: SpecifiedPropertyValue::PendingSubstitution,
                important,
                is_pending_substitution: true,
                raw_tokens: Some(owned.clone()),
            })
            .collect());
    }

    if let Some(kw) = parse_css_wide_keyword(values) {
        let targets = target_longhands_for_name(&lower).ok_or(())?;
        return Ok(targets
            .into_iter()
            .map(|p| make_longhand(p, SpecifiedPropertyValue::CssWide(kw), important))
            .collect());
    }

    if let Some(id) = property_id_from_name(&lower) {
        let val = parse_longhand_value(&id, values)?;
        return Ok(vec![make_longhand(id, val, important)]);
    }

    expand_shorthand_or_logical(&lower, values, important)
}

fn non_ws<'a, 'b>(values: &'b [ComponentValue<'a>]) -> Vec<&'b ComponentValue<'a>> {
    values
        .iter()
        .filter(|cv| !matches!(cv, ComponentValue::PreservedToken(t) if t.kind.is_whitespace()))
        .collect()
}

fn expand_four_sides<T: Clone>(
    items: &[&ComponentValue<'_>],
    parse_one: impl Fn(&ComponentValue<'_>) -> Result<T, ()>,
) -> Result<[T; 4], ()> {
    match items.len() {
        1 => {
            let v = parse_one(items[0])?;
            Ok([v.clone(), v.clone(), v.clone(), v])
        }
        2 => {
            let vb = parse_one(items[0])?;
            let vi = parse_one(items[1])?;
            Ok([vb.clone(), vi.clone(), vb, vi])
        }
        3 => {
            let t = parse_one(items[0])?;
            let h = parse_one(items[1])?;
            let b = parse_one(items[2])?;
            Ok([t, h.clone(), b, h])
        }
        4 => Ok([
            parse_one(items[0])?,
            parse_one(items[1])?,
            parse_one(items[2])?,
            parse_one(items[3])?,
        ]),
        _ => Err(()),
    }
}

fn expand_two_axes<T: Clone>(
    items: &[&ComponentValue<'_>],
    parse_one: impl Fn(&ComponentValue<'_>) -> Result<T, ()>,
) -> Result<[T; 2], ()> {
    match items.len() {
        1 => {
            let v = parse_one(items[0])?;
            Ok([v.clone(), v])
        }
        2 => Ok([parse_one(items[0])?, parse_one(items[1])?]),
        _ => Err(()),
    }
}

fn expand_shorthand_or_logical(
    lower: &str,
    values: &[ComponentValue<'_>],
    important: bool,
) -> Result<Vec<ParsedLonghand>, ()> {
    let items = non_ws(values);
    if items.is_empty() {
        return Err(());
    }
    match lower {
        "margin" => {
            let [t, r, b, l] = expand_four_sides(&items, |cv| parse_lp_auto_cv(cv, true))?;
            Ok(vec![
                make_longhand(
                    PropertyId::MarginTop,
                    SpecifiedPropertyValue::LengthPercentageAuto(t),
                    important,
                ),
                make_longhand(
                    PropertyId::MarginRight,
                    SpecifiedPropertyValue::LengthPercentageAuto(r),
                    important,
                ),
                make_longhand(
                    PropertyId::MarginBottom,
                    SpecifiedPropertyValue::LengthPercentageAuto(b),
                    important,
                ),
                make_longhand(
                    PropertyId::MarginLeft,
                    SpecifiedPropertyValue::LengthPercentageAuto(l),
                    important,
                ),
            ])
        }
        "padding" => {
            let [t, r, b, l] = expand_four_sides(&items, |cv| parse_lp_cv(cv, false))?;
            Ok(vec![
                make_longhand(
                    PropertyId::PaddingTop,
                    SpecifiedPropertyValue::LengthPercentage(t),
                    important,
                ),
                make_longhand(
                    PropertyId::PaddingRight,
                    SpecifiedPropertyValue::LengthPercentage(r),
                    important,
                ),
                make_longhand(
                    PropertyId::PaddingBottom,
                    SpecifiedPropertyValue::LengthPercentage(b),
                    important,
                ),
                make_longhand(
                    PropertyId::PaddingLeft,
                    SpecifiedPropertyValue::LengthPercentage(l),
                    important,
                ),
            ])
        }
        "inset" => {
            let [t, r, b, l] = expand_four_sides(&items, |cv| parse_lp_auto_cv(cv, true))?;
            Ok(vec![
                make_longhand(
                    PropertyId::Top,
                    SpecifiedPropertyValue::LengthPercentageAuto(t),
                    important,
                ),
                make_longhand(
                    PropertyId::Right,
                    SpecifiedPropertyValue::LengthPercentageAuto(r),
                    important,
                ),
                make_longhand(
                    PropertyId::Bottom,
                    SpecifiedPropertyValue::LengthPercentageAuto(b),
                    important,
                ),
                make_longhand(
                    PropertyId::Left,
                    SpecifiedPropertyValue::LengthPercentageAuto(l),
                    important,
                ),
            ])
        }
        "margin-inline" => {
            let [s, e] = expand_two_axes(&items, |cv| parse_lp_auto_cv(cv, true))?;
            Ok(vec![
                make_longhand(
                    PropertyId::MarginLeft,
                    SpecifiedPropertyValue::LengthPercentageAuto(s),
                    important,
                ),
                make_longhand(
                    PropertyId::MarginRight,
                    SpecifiedPropertyValue::LengthPercentageAuto(e),
                    important,
                ),
            ])
        }
        "margin-block" => {
            let [s, e] = expand_two_axes(&items, |cv| parse_lp_auto_cv(cv, true))?;
            Ok(vec![
                make_longhand(
                    PropertyId::MarginTop,
                    SpecifiedPropertyValue::LengthPercentageAuto(s),
                    important,
                ),
                make_longhand(
                    PropertyId::MarginBottom,
                    SpecifiedPropertyValue::LengthPercentageAuto(e),
                    important,
                ),
            ])
        }
        "margin-inline-start" => Ok(vec![make_longhand(
            PropertyId::MarginLeft,
            parse_longhand_value(&PropertyId::MarginLeft, values)?,
            important,
        )]),
        "margin-inline-end" => Ok(vec![make_longhand(
            PropertyId::MarginRight,
            parse_longhand_value(&PropertyId::MarginRight, values)?,
            important,
        )]),
        "margin-block-start" => Ok(vec![make_longhand(
            PropertyId::MarginTop,
            parse_longhand_value(&PropertyId::MarginTop, values)?,
            important,
        )]),
        "margin-block-end" => Ok(vec![make_longhand(
            PropertyId::MarginBottom,
            parse_longhand_value(&PropertyId::MarginBottom, values)?,
            important,
        )]),
        "padding-inline" => {
            let [s, e] = expand_two_axes(&items, |cv| parse_lp_cv(cv, false))?;
            Ok(vec![
                make_longhand(
                    PropertyId::PaddingLeft,
                    SpecifiedPropertyValue::LengthPercentage(s),
                    important,
                ),
                make_longhand(
                    PropertyId::PaddingRight,
                    SpecifiedPropertyValue::LengthPercentage(e),
                    important,
                ),
            ])
        }
        "padding-block" => {
            let [s, e] = expand_two_axes(&items, |cv| parse_lp_cv(cv, false))?;
            Ok(vec![
                make_longhand(
                    PropertyId::PaddingTop,
                    SpecifiedPropertyValue::LengthPercentage(s),
                    important,
                ),
                make_longhand(
                    PropertyId::PaddingBottom,
                    SpecifiedPropertyValue::LengthPercentage(e),
                    important,
                ),
            ])
        }
        "padding-inline-start" => Ok(vec![make_longhand(
            PropertyId::PaddingLeft,
            parse_longhand_value(&PropertyId::PaddingLeft, values)?,
            important,
        )]),
        "padding-inline-end" => Ok(vec![make_longhand(
            PropertyId::PaddingRight,
            parse_longhand_value(&PropertyId::PaddingRight, values)?,
            important,
        )]),
        "padding-block-start" => Ok(vec![make_longhand(
            PropertyId::PaddingTop,
            parse_longhand_value(&PropertyId::PaddingTop, values)?,
            important,
        )]),
        "padding-block-end" => Ok(vec![make_longhand(
            PropertyId::PaddingBottom,
            parse_longhand_value(&PropertyId::PaddingBottom, values)?,
            important,
        )]),
        "inset-inline" => {
            let [s, e] = expand_two_axes(&items, |cv| parse_lp_auto_cv(cv, true))?;
            Ok(vec![
                make_longhand(
                    PropertyId::Left,
                    SpecifiedPropertyValue::LengthPercentageAuto(s),
                    important,
                ),
                make_longhand(
                    PropertyId::Right,
                    SpecifiedPropertyValue::LengthPercentageAuto(e),
                    important,
                ),
            ])
        }
        "inset-block" => {
            let [s, e] = expand_two_axes(&items, |cv| parse_lp_auto_cv(cv, true))?;
            Ok(vec![
                make_longhand(
                    PropertyId::Top,
                    SpecifiedPropertyValue::LengthPercentageAuto(s),
                    important,
                ),
                make_longhand(
                    PropertyId::Bottom,
                    SpecifiedPropertyValue::LengthPercentageAuto(e),
                    important,
                ),
            ])
        }
        "inset-inline-start" => Ok(vec![make_longhand(
            PropertyId::Left,
            parse_longhand_value(&PropertyId::Left, values)?,
            important,
        )]),
        "inset-inline-end" => Ok(vec![make_longhand(
            PropertyId::Right,
            parse_longhand_value(&PropertyId::Right, values)?,
            important,
        )]),
        "inset-block-start" => Ok(vec![make_longhand(
            PropertyId::Top,
            parse_longhand_value(&PropertyId::Top, values)?,
            important,
        )]),
        "inset-block-end" => Ok(vec![make_longhand(
            PropertyId::Bottom,
            parse_longhand_value(&PropertyId::Bottom, values)?,
            important,
        )]),
        "inline-size" => Ok(vec![make_longhand(
            PropertyId::Width,
            parse_longhand_value(&PropertyId::Width, values)?,
            important,
        )]),
        "block-size" => Ok(vec![make_longhand(
            PropertyId::Height,
            parse_longhand_value(&PropertyId::Height, values)?,
            important,
        )]),
        "min-inline-size" => Ok(vec![make_longhand(
            PropertyId::MinWidth,
            parse_longhand_value(&PropertyId::MinWidth, values)?,
            important,
        )]),
        "min-block-size" => Ok(vec![make_longhand(
            PropertyId::MinHeight,
            parse_longhand_value(&PropertyId::MinHeight, values)?,
            important,
        )]),
        "max-inline-size" => Ok(vec![make_longhand(
            PropertyId::MaxWidth,
            parse_longhand_value(&PropertyId::MaxWidth, values)?,
            important,
        )]),
        "max-block-size" => Ok(vec![make_longhand(
            PropertyId::MaxHeight,
            parse_longhand_value(&PropertyId::MaxHeight, values)?,
            important,
        )]),
        "border-width" => {
            let [t, r, b, l] = expand_four_sides(&items, parse_border_width_cv)?;
            Ok(vec![
                make_longhand(
                    PropertyId::BorderTopWidth,
                    SpecifiedPropertyValue::BorderWidth(t),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderRightWidth,
                    SpecifiedPropertyValue::BorderWidth(r),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderBottomWidth,
                    SpecifiedPropertyValue::BorderWidth(b),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderLeftWidth,
                    SpecifiedPropertyValue::BorderWidth(l),
                    important,
                ),
            ])
        }
        "border-style" => {
            let [t, r, b, l] = expand_four_sides(&items, parse_border_style_cv)?;
            Ok(vec![
                make_longhand(
                    PropertyId::BorderTopStyle,
                    SpecifiedPropertyValue::BorderStyle(t),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderRightStyle,
                    SpecifiedPropertyValue::BorderStyle(r),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderBottomStyle,
                    SpecifiedPropertyValue::BorderStyle(b),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderLeftStyle,
                    SpecifiedPropertyValue::BorderStyle(l),
                    important,
                ),
            ])
        }
        "border-color" => {
            let [t, r, b, l] = expand_four_sides(&items, |cv| {
                crate::color::parse_color(std::slice::from_ref(cv))
            })?;
            Ok(vec![
                make_longhand(
                    PropertyId::BorderTopColor,
                    SpecifiedPropertyValue::Color(t),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderRightColor,
                    SpecifiedPropertyValue::Color(r),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderBottomColor,
                    SpecifiedPropertyValue::Color(b),
                    important,
                ),
                make_longhand(
                    PropertyId::BorderLeftColor,
                    SpecifiedPropertyValue::Color(l),
                    important,
                ),
            ])
        }
        "border-top" | "border-right" | "border-bottom" | "border-left" | "border" => {
            let (w, s, c) = parse_border_side_shorthand(&items)?;
            if lower == "border" {
                Ok(vec![
                    make_longhand(
                        PropertyId::BorderTopWidth,
                        SpecifiedPropertyValue::BorderWidth(w.clone()),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderRightWidth,
                        SpecifiedPropertyValue::BorderWidth(w.clone()),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderBottomWidth,
                        SpecifiedPropertyValue::BorderWidth(w.clone()),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderLeftWidth,
                        SpecifiedPropertyValue::BorderWidth(w),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderTopStyle,
                        SpecifiedPropertyValue::BorderStyle(s),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderRightStyle,
                        SpecifiedPropertyValue::BorderStyle(s),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderBottomStyle,
                        SpecifiedPropertyValue::BorderStyle(s),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderLeftStyle,
                        SpecifiedPropertyValue::BorderStyle(s),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderTopColor,
                        SpecifiedPropertyValue::Color(c.clone()),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderRightColor,
                        SpecifiedPropertyValue::Color(c.clone()),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderBottomColor,
                        SpecifiedPropertyValue::Color(c.clone()),
                        important,
                    ),
                    make_longhand(
                        PropertyId::BorderLeftColor,
                        SpecifiedPropertyValue::Color(c),
                        important,
                    ),
                ])
            } else {
                let (pw, ps, pc) = match lower {
                    "border-top" => (
                        PropertyId::BorderTopWidth,
                        PropertyId::BorderTopStyle,
                        PropertyId::BorderTopColor,
                    ),
                    "border-right" => (
                        PropertyId::BorderRightWidth,
                        PropertyId::BorderRightStyle,
                        PropertyId::BorderRightColor,
                    ),
                    "border-bottom" => (
                        PropertyId::BorderBottomWidth,
                        PropertyId::BorderBottomStyle,
                        PropertyId::BorderBottomColor,
                    ),
                    _ => (
                        PropertyId::BorderLeftWidth,
                        PropertyId::BorderLeftStyle,
                        PropertyId::BorderLeftColor,
                    ),
                };
                Ok(vec![
                    make_longhand(pw, SpecifiedPropertyValue::BorderWidth(w), important),
                    make_longhand(ps, SpecifiedPropertyValue::BorderStyle(s), important),
                    make_longhand(pc, SpecifiedPropertyValue::Color(c), important),
                ])
            }
        }
        "overflow" => {
            let [x, y] = expand_two_axes(&items, parse_overflow_cv)?;
            Ok(vec![
                make_longhand(
                    PropertyId::OverflowX,
                    SpecifiedPropertyValue::Overflow(x),
                    important,
                ),
                make_longhand(
                    PropertyId::OverflowY,
                    SpecifiedPropertyValue::Overflow(y),
                    important,
                ),
            ])
        }
        "gap" => {
            let [r, c] = expand_two_axes(&items, parse_gap_cv)?;
            Ok(vec![
                make_longhand(
                    PropertyId::RowGap,
                    SpecifiedPropertyValue::Gap(r),
                    important,
                ),
                make_longhand(
                    PropertyId::ColumnGap,
                    SpecifiedPropertyValue::Gap(c),
                    important,
                ),
            ])
        }
        "flex" => {
            let (grow, shrink, basis) = parse_flex_shorthand(&items)?;
            Ok(vec![
                make_longhand(
                    PropertyId::FlexGrow,
                    SpecifiedPropertyValue::Number(grow),
                    important,
                ),
                make_longhand(
                    PropertyId::FlexShrink,
                    SpecifiedPropertyValue::Number(shrink),
                    important,
                ),
                make_longhand(
                    PropertyId::FlexBasis,
                    SpecifiedPropertyValue::FlexBasis(basis),
                    important,
                ),
            ])
        }
        "flex-flow" => {
            let (dir, wrap) = parse_flex_flow_shorthand(&items)?;
            Ok(vec![
                make_longhand(
                    PropertyId::FlexDirection,
                    SpecifiedPropertyValue::FlexDirection(dir),
                    important,
                ),
                make_longhand(
                    PropertyId::FlexWrap,
                    SpecifiedPropertyValue::FlexWrap(wrap),
                    important,
                ),
            ])
        }
        "grid-column" => {
            let (start, end) = parse_grid_line_pair(values)?;
            Ok(vec![
                make_longhand(
                    PropertyId::GridColumnStart,
                    SpecifiedPropertyValue::GridLine(start),
                    important,
                ),
                make_longhand(
                    PropertyId::GridColumnEnd,
                    SpecifiedPropertyValue::GridLine(end),
                    important,
                ),
            ])
        }
        "grid-row" => {
            let (start, end) = parse_grid_line_pair(values)?;
            Ok(vec![
                make_longhand(
                    PropertyId::GridRowStart,
                    SpecifiedPropertyValue::GridLine(start),
                    important,
                ),
                make_longhand(
                    PropertyId::GridRowEnd,
                    SpecifiedPropertyValue::GridLine(end),
                    important,
                ),
            ])
        }
        "place-content" => {
            if items.len() > 2 {
                return Err(());
            }
            let ac = parse_align_content_cv(items[0])?;
            let jc = if items.len() == 2 {
                parse_justify_content_cv(items[1])?
            } else {
                match ac {
                    AlignContent::Normal => JustifyContent::Normal,
                    AlignContent::Stretch => JustifyContent::Stretch,
                    AlignContent::Center => JustifyContent::Center,
                    AlignContent::Start => JustifyContent::Start,
                    AlignContent::End => JustifyContent::End,
                    AlignContent::FlexStart => JustifyContent::FlexStart,
                    AlignContent::FlexEnd => JustifyContent::FlexEnd,
                    AlignContent::SpaceBetween => JustifyContent::SpaceBetween,
                    AlignContent::SpaceAround => JustifyContent::SpaceAround,
                    AlignContent::SpaceEvenly => JustifyContent::SpaceEvenly,
                    AlignContent::Baseline => JustifyContent::Start,
                }
            };
            Ok(vec![
                make_longhand(
                    PropertyId::AlignContent,
                    SpecifiedPropertyValue::AlignContent(ac),
                    important,
                ),
                make_longhand(
                    PropertyId::JustifyContent,
                    SpecifiedPropertyValue::JustifyContent(jc),
                    important,
                ),
            ])
        }
        "background" => {
            let bg = parse_background_shorthand_color(values)?;
            Ok(vec![make_longhand(
                PropertyId::BackgroundColor,
                SpecifiedPropertyValue::Color(bg),
                important,
            )])
        }
        "font" => parse_font_shorthand(values, important),
        "container" => {
            let slash = items.iter().position(|cv| {
                matches!(cv, ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Delim('/')))
            });
            let (name_items, ctype) = match slash {
                None => (items.as_slice(), ContainerType::Normal),
                Some(idx) => {
                    if idx == 0 || idx + 2 != items.len() {
                        return Err(());
                    }
                    let ct = parse_container_type_cv(items[idx + 1])?;
                    (&items[..idx], ct)
                }
            };
            let names = parse_container_names_items(name_items)?;
            Ok(vec![
                make_longhand(
                    PropertyId::Custom("container-name".to_string()),
                    SpecifiedPropertyValue::ContainerNames(names),
                    important,
                ),
                make_longhand(
                    PropertyId::Custom("container-type".to_string()),
                    SpecifiedPropertyValue::ContainerType(ctype),
                    important,
                ),
            ])
        }
        _ => Err(()),
    }
}

/// Parses a single already-substituted longhand property (`Phase 2`). Returns `Err(())` -> IACVT.
#[allow(clippy::result_unit_err)]
pub fn parse_longhand_value(
    property: &PropertyId,
    values: &[ComponentValue<'_>],
) -> Result<SpecifiedPropertyValue, ()> {
    if !css_syntax::is_valid_declaration_value(values) {
        return Err(());
    }
    if let Some(kw) = parse_css_wide_keyword(values) {
        return Ok(SpecifiedPropertyValue::CssWide(kw));
    }
    let items = non_ws(values);
    if items.is_empty() {
        return Err(());
    }

    match property {
        PropertyId::Display => {
            let ident = expect_single_ident(&items)?;
            let d = match ident.as_str() {
                "none" => DisplayMode::None,
                "block" => DisplayMode::Block,
                "inline" => DisplayMode::Inline,
                "inline-block" => DisplayMode::InlineBlock,
                "flex" => DisplayMode::Flex,
                "inline-flex" => DisplayMode::InlineFlex,
                "grid" => DisplayMode::Grid,
                "inline-grid" => DisplayMode::InlineGrid,
                "table" => DisplayMode::Table,
                "table-row" => DisplayMode::TableRow,
                "table-cell" => DisplayMode::TableCell,
                "list-item" => DisplayMode::ListItem,
                "contents" => DisplayMode::Contents,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::Display(d))
        }
        PropertyId::Position => {
            let ident = expect_single_ident(&items)?;
            let p = match ident.as_str() {
                "static" => PositionMode::Static,
                "relative" => PositionMode::Relative,
                "absolute" => PositionMode::Absolute,
                "fixed" => PositionMode::Fixed,
                "sticky" => PositionMode::Sticky,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::Position(p))
        }
        PropertyId::Float => {
            let ident = expect_single_ident(&items)?;
            let f = match ident.as_str() {
                "none" => FloatMode::None,
                "left" => FloatMode::Left,
                "right" => FloatMode::Right,
                "inline-start" => FloatMode::InlineStart,
                "inline-end" => FloatMode::InlineEnd,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::Float(f))
        }
        PropertyId::Clear => {
            let ident = expect_single_ident(&items)?;
            let c = match ident.as_str() {
                "none" => ClearMode::None,
                "left" => ClearMode::Left,
                "right" => ClearMode::Right,
                "both" => ClearMode::Both,
                "inline-start" => ClearMode::InlineStart,
                "inline-end" => ClearMode::InlineEnd,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::Clear(c))
        }
        PropertyId::BoxSizing => {
            let ident = expect_single_ident(&items)?;
            let b = match ident.as_str() {
                "content-box" => BoxSizing::ContentBox,
                "border-box" => BoxSizing::BorderBox,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::BoxSizing(b))
        }
        PropertyId::OverflowX | PropertyId::OverflowY => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::Overflow(parse_overflow_cv(
                items[0],
            )?))
        }
        PropertyId::WritingMode => {
            let ident = expect_single_ident(&items)?;
            let w = match ident.as_str() {
                "horizontal-tb" => WritingMode::HorizontalTb,
                "vertical-rl" => WritingMode::VerticalRl,
                "vertical-lr" => WritingMode::VerticalLr,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::WritingMode(w))
        }
        PropertyId::Direction => {
            let ident = expect_single_ident(&items)?;
            let d = match ident.as_str() {
                "ltr" => TextDirection::Ltr,
                "rtl" => TextDirection::Rtl,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::Direction(d))
        }
        PropertyId::Top
        | PropertyId::Right
        | PropertyId::Bottom
        | PropertyId::Left
        | PropertyId::MarginTop
        | PropertyId::MarginRight
        | PropertyId::MarginBottom
        | PropertyId::MarginLeft => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::LengthPercentageAuto(
                parse_lp_auto_cv(items[0], true)?,
            ))
        }
        PropertyId::Width | PropertyId::Height | PropertyId::MinWidth | PropertyId::MinHeight => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::LengthPercentageAuto(
                parse_lp_auto_cv(items[0], false)?,
            ))
        }
        PropertyId::MaxWidth | PropertyId::MaxHeight => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::LengthPercentageNone(
                parse_lp_none_cv(items[0], false)?,
            ))
        }
        PropertyId::PaddingTop
        | PropertyId::PaddingRight
        | PropertyId::PaddingBottom
        | PropertyId::PaddingLeft => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::LengthPercentage(parse_lp_cv(
                items[0], false,
            )?))
        }
        PropertyId::BorderTopWidth
        | PropertyId::BorderRightWidth
        | PropertyId::BorderBottomWidth
        | PropertyId::BorderLeftWidth => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::BorderWidth(parse_border_width_cv(
                items[0],
            )?))
        }
        PropertyId::BorderTopColor
        | PropertyId::BorderRightColor
        | PropertyId::BorderBottomColor
        | PropertyId::BorderLeftColor
        | PropertyId::Color
        | PropertyId::BackgroundColor => {
            let c = crate::color::parse_color(values)?;
            Ok(SpecifiedPropertyValue::Color(c))
        }
        PropertyId::BorderTopStyle
        | PropertyId::BorderRightStyle
        | PropertyId::BorderBottomStyle
        | PropertyId::BorderLeftStyle => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::BorderStyle(parse_border_style_cv(
                items[0],
            )?))
        }
        PropertyId::BorderRadius => Ok(SpecifiedPropertyValue::BorderRadius(parse_border_radius(
            &items,
        )?)),
        PropertyId::Opacity => {
            if items.len() != 1 {
                return Err(());
            }
            let num = match items[0] {
                ComponentValue::PreservedToken(t) => match t.kind {
                    TokenKind::Number(n) => SpecifiedNumber::Value(n.value as f32),
                    TokenKind::Percentage(n) => SpecifiedNumber::Value((n.value / 100.0) as f32),
                    _ => return Err(()),
                },
                ComponentValue::Function(f) => {
                    if let Ok(expr) = parse_math_function(&f.name, &f.value, CalcType::Number) {
                        SpecifiedNumber::Calc(expr)
                    } else if let Ok(expr) =
                        parse_math_function(&f.name, &f.value, CalcType::Percent)
                    {
                        SpecifiedNumber::Calc(expr)
                    } else {
                        return Err(());
                    }
                }
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::Number(num))
        }
        PropertyId::FlexDirection => {
            let ident = expect_single_ident(&items)?;
            let d = match ident.as_str() {
                "row" => FlexDirection::Row,
                "row-reverse" => FlexDirection::RowReverse,
                "column" => FlexDirection::Column,
                "column-reverse" => FlexDirection::ColumnReverse,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::FlexDirection(d))
        }
        PropertyId::FlexWrap => {
            let ident = expect_single_ident(&items)?;
            let w = match ident.as_str() {
                "nowrap" => FlexWrap::Nowrap,
                "wrap" => FlexWrap::Wrap,
                "wrap-reverse" => FlexWrap::WrapReverse,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::FlexWrap(w))
        }
        PropertyId::FlexGrow | PropertyId::FlexShrink => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::Number(parse_number_cv(
                items[0], false,
            )?))
        }
        PropertyId::FlexBasis => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::FlexBasis(parse_flex_basis_cv(
                items[0],
            )?))
        }
        PropertyId::JustifyContent => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::JustifyContent(
                parse_justify_content_cv(items[0])?,
            ))
        }
        PropertyId::AlignItems => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::AlignItems(parse_align_items_cv(
                items[0],
            )?))
        }
        PropertyId::AlignSelf => {
            if items.len() != 1 {
                return Err(());
            }
            if is_ident_eq(items[0], "auto") {
                Ok(SpecifiedPropertyValue::AlignSelf(None))
            } else {
                Ok(SpecifiedPropertyValue::AlignSelf(Some(
                    parse_align_items_cv(items[0])?,
                )))
            }
        }
        PropertyId::AlignContent => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::AlignContent(
                parse_align_content_cv(items[0])?,
            ))
        }
        PropertyId::RowGap | PropertyId::ColumnGap => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::Gap(parse_gap_cv(items[0])?))
        }
        PropertyId::Order => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::Integer(parse_integer_cv(items[0])?))
        }
        PropertyId::ZIndex => {
            if items.len() != 1 {
                return Err(());
            }
            if is_ident_eq(items[0], "auto") {
                Ok(SpecifiedPropertyValue::ZIndex(SpecifiedZIndex::Auto))
            } else {
                Ok(SpecifiedPropertyValue::ZIndex(SpecifiedZIndex::Integer(
                    parse_integer_cv(items[0])?,
                )))
            }
        }
        PropertyId::GridTemplateColumns
        | PropertyId::GridTemplateRows
        | PropertyId::GridAutoColumns
        | PropertyId::GridAutoRows => Ok(SpecifiedPropertyValue::GridTrackList(
            parse_grid_track_list(&items)?,
        )),
        PropertyId::GridAutoFlow => Ok(SpecifiedPropertyValue::GridAutoFlow(parse_grid_auto_flow(
            &items,
        )?)),
        PropertyId::GridColumnStart
        | PropertyId::GridColumnEnd
        | PropertyId::GridRowStart
        | PropertyId::GridRowEnd => Ok(SpecifiedPropertyValue::GridLine(parse_grid_line(&items)?)),
        PropertyId::FontFamily => Ok(SpecifiedPropertyValue::FontFamily(parse_font_family(
            values,
        )?)),
        PropertyId::FontSize => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::FontSize(parse_font_size_cv(
                items[0],
            )?))
        }
        PropertyId::FontWeight => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::FontWeight(parse_font_weight_cv(
                items[0],
            )?))
        }
        PropertyId::FontStyle => Ok(SpecifiedPropertyValue::FontStyle(parse_font_style(&items)?)),
        PropertyId::LineHeight => {
            if items.len() != 1 {
                return Err(());
            }
            Ok(SpecifiedPropertyValue::LineHeight(parse_line_height_cv(
                items[0],
            )?))
        }
        PropertyId::TextAlign => {
            let ident = expect_single_ident(&items)?;
            let ta = match ident.as_str() {
                "start" => TextAlignMode::Start,
                "end" => TextAlignMode::End,
                "left" => TextAlignMode::Left,
                "right" => TextAlignMode::Right,
                "center" => TextAlignMode::Center,
                "justify" => TextAlignMode::Justify,
                "match-parent" => TextAlignMode::MatchParent,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::TextAlign(ta))
        }
        PropertyId::WhiteSpace => {
            let ident = expect_single_ident(&items)?;
            let ws = match ident.as_str() {
                "normal" => WhiteSpaceMode::Normal,
                "nowrap" => WhiteSpaceMode::Nowrap,
                "pre" => WhiteSpaceMode::Pre,
                "pre-wrap" => WhiteSpaceMode::PreWrap,
                "pre-line" => WhiteSpaceMode::PreLine,
                "break-spaces" => WhiteSpaceMode::BreakSpaces,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::WhiteSpace(ws))
        }
        PropertyId::Visibility => {
            let ident = expect_single_ident(&items)?;
            let v = match ident.as_str() {
                "visible" => VisibilityMode::Visible,
                "hidden" => VisibilityMode::Hidden,
                "collapse" => VisibilityMode::Collapse,
                _ => return Err(()),
            };
            Ok(SpecifiedPropertyValue::Visibility(v))
        }
        PropertyId::Transform => Ok(SpecifiedPropertyValue::Transform(parse_transform_list(
            &items,
        )?)),
        PropertyId::Transition => Ok(SpecifiedPropertyValue::Transitions(parse_transition_list(
            values,
        )?)),
        PropertyId::Animation => Ok(SpecifiedPropertyValue::Animations(parse_animation_list(
            values,
        )?)),
        PropertyId::Custom(name) => {
            if name == "container-type" {
                if items.len() != 1 {
                    return Err(());
                }
                Ok(SpecifiedPropertyValue::ContainerType(
                    parse_container_type_cv(items[0])?,
                ))
            } else if name == "container-name" {
                Ok(SpecifiedPropertyValue::ContainerNames(
                    parse_container_names_items(&items)?,
                ))
            } else {
                Err(())
            }
        }
    }
}

fn expect_single_ident(items: &[&ComponentValue<'_>]) -> Result<String, ()> {
    if items.len() != 1 {
        return Err(());
    }
    let ComponentValue::PreservedToken(t) = items[0] else {
        return Err(());
    };
    let TokenKind::Ident(s) = &t.kind else {
        return Err(());
    };
    Ok(s.to_ascii_lowercase())
}

fn is_ident_eq(cv: &ComponentValue<'_>, expected: &str) -> bool {
    matches!(
        cv,
        ComponentValue::PreservedToken(t)
            if matches!(&t.kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case(expected))
    )
}

fn parse_length_cv(cv: &ComponentValue<'_>, allow_negative: bool) -> Result<SpecifiedLength, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Number(n) if n.value == 0.0 => Ok(SpecifiedLength::Zero),
            TokenKind::Dimension { num, unit } => {
                if !allow_negative && num.value < 0.0 {
                    return Err(());
                }
                let lu = length_unit_from_str(unit).ok_or(())?;
                Ok(SpecifiedLength::Unit(num.value as f32, lu))
            }
            _ => Err(()),
        },
        ComponentValue::Function(f) => {
            if !is_math_function_name(&f.name) {
                return Err(());
            }
            let expr = parse_math_function(&f.name, &f.value, CalcType::Length)?;
            Ok(SpecifiedLength::Calc(expr))
        }
        _ => Err(()),
    }
}

fn parse_lp_cv(
    cv: &ComponentValue<'_>,
    allow_negative: bool,
) -> Result<SpecifiedLengthPercentage, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Number(n) if n.value == 0.0 => {
                Ok(SpecifiedLengthPercentage::Length(SpecifiedLength::Zero))
            }
            TokenKind::Percentage(n) => {
                if !allow_negative && n.value < 0.0 {
                    return Err(());
                }
                Ok(SpecifiedLengthPercentage::Percentage(n.value as f32))
            }
            TokenKind::Dimension { num, unit } => {
                if !allow_negative && num.value < 0.0 {
                    return Err(());
                }
                let lu = length_unit_from_str(unit).ok_or(())?;
                Ok(SpecifiedLengthPercentage::Length(SpecifiedLength::Unit(
                    num.value as f32,
                    lu,
                )))
            }
            _ => Err(()),
        },
        ComponentValue::Function(f) => {
            if !is_math_function_name(&f.name) {
                return Err(());
            }
            let expr = parse_math_function(&f.name, &f.value, CalcType::LengthOrPercent)?;
            Ok(SpecifiedLengthPercentage::Calc(expr))
        }
        _ => Err(()),
    }
}

fn parse_lp_auto_cv(
    cv: &ComponentValue<'_>,
    allow_negative: bool,
) -> Result<SpecifiedLengthPercentageAuto, ()> {
    if is_ident_eq(cv, "auto") {
        Ok(SpecifiedLengthPercentageAuto::Auto)
    } else {
        Ok(SpecifiedLengthPercentageAuto::LengthPercentage(
            parse_lp_cv(cv, allow_negative)?,
        ))
    }
}

fn parse_lp_none_cv(
    cv: &ComponentValue<'_>,
    allow_negative: bool,
) -> Result<SpecifiedLengthPercentageNone, ()> {
    if is_ident_eq(cv, "none") {
        Ok(SpecifiedLengthPercentageNone::None)
    } else {
        Ok(SpecifiedLengthPercentageNone::LengthPercentage(
            parse_lp_cv(cv, allow_negative)?,
        ))
    }
}

fn parse_number_cv(cv: &ComponentValue<'_>, allow_negative: bool) -> Result<SpecifiedNumber, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match t.kind {
            TokenKind::Number(n) => {
                if !allow_negative && n.value < 0.0 {
                    return Err(());
                }
                Ok(SpecifiedNumber::Value(n.value as f32))
            }
            _ => Err(()),
        },
        ComponentValue::Function(f) => {
            if !is_math_function_name(&f.name) {
                return Err(());
            }
            let expr = parse_math_function(&f.name, &f.value, CalcType::Number)?;
            Ok(SpecifiedNumber::Calc(expr))
        }
        _ => Err(()),
    }
}

fn parse_integer_cv(cv: &ComponentValue<'_>) -> Result<SpecifiedInteger, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match t.kind {
            TokenKind::Number(n) if n.is_integer => {
                let iv = n.int_value.ok_or(())?;
                let clamped = iv.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                Ok(SpecifiedInteger::Value(clamped))
            }
            _ => Err(()),
        },
        ComponentValue::Function(f) => {
            if !is_math_function_name(&f.name) {
                return Err(());
            }
            let expr = parse_math_function(&f.name, &f.value, CalcType::Number)?;
            Ok(SpecifiedInteger::Calc(expr))
        }
        _ => Err(()),
    }
}

fn parse_border_width_cv(cv: &ComponentValue<'_>) -> Result<SpecifiedBorderWidth, ()> {
    if is_ident_eq(cv, "thin") {
        Ok(SpecifiedBorderWidth::Thin)
    } else if is_ident_eq(cv, "medium") {
        Ok(SpecifiedBorderWidth::Medium)
    } else if is_ident_eq(cv, "thick") {
        Ok(SpecifiedBorderWidth::Thick)
    } else {
        Ok(SpecifiedBorderWidth::Length(parse_length_cv(cv, false)?))
    }
}

fn parse_border_style_cv(cv: &ComponentValue<'_>) -> Result<BorderStyle, ()> {
    let ComponentValue::PreservedToken(t) = cv else {
        return Err(());
    };
    let TokenKind::Ident(s) = &t.kind else {
        return Err(());
    };
    match s.to_ascii_lowercase().as_str() {
        "none" => Ok(BorderStyle::None),
        "hidden" => Ok(BorderStyle::Hidden),
        "dotted" => Ok(BorderStyle::Dotted),
        "dashed" => Ok(BorderStyle::Dashed),
        "solid" => Ok(BorderStyle::Solid),
        "double" => Ok(BorderStyle::Double),
        "groove" => Ok(BorderStyle::Groove),
        "ridge" => Ok(BorderStyle::Ridge),
        "inset" => Ok(BorderStyle::Inset),
        "outset" => Ok(BorderStyle::Outset),
        _ => Err(()),
    }
}

fn parse_border_side_shorthand(
    items: &[&ComponentValue<'_>],
) -> Result<(SpecifiedBorderWidth, BorderStyle, CssColor), ()> {
    if items.is_empty() || items.len() > 3 {
        return Err(());
    }
    let mut width = None;
    let mut style = None;
    let mut color = None;
    for &cv in items {
        if width.is_none()
            && let Ok(w) = parse_border_width_cv(cv)
        {
            width = Some(w);
            continue;
        }
        if style.is_none()
            && let Ok(s) = parse_border_style_cv(cv)
        {
            style = Some(s);
            continue;
        }
        if color.is_none()
            && let Ok(c) = crate::color::parse_color(std::slice::from_ref(cv))
        {
            color = Some(c);
            continue;
        }
        return Err(());
    }
    Ok((
        width.unwrap_or(SpecifiedBorderWidth::Medium),
        style.unwrap_or(BorderStyle::None),
        color.unwrap_or(CssColor::CurrentColor),
    ))
}

fn parse_border_radius(items: &[&ComponentValue<'_>]) -> Result<SpecifiedBorderRadius, ()> {
    let slash = items.iter().position(|cv| {
        matches!(cv, ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Delim('/')))
    });
    let (h_items, v_items) = match slash {
        None => (items, None),
        Some(idx) => {
            if idx == 0 || idx + 1 >= items.len() {
                return Err(());
            }
            (&items[..idx], Some(&items[idx + 1..]))
        }
    };
    let h = expand_four_sides(h_items, |cv| parse_lp_cv(cv, false))?;
    let v = match v_items {
        None => h.clone(),
        Some(vi) => expand_four_sides(vi, |cv| parse_lp_cv(cv, false))?,
    };
    Ok(SpecifiedBorderRadius {
        top_left: (h[0].clone(), v[0].clone()),
        top_right: (h[1].clone(), v[1].clone()),
        bottom_right: (h[2].clone(), v[2].clone()),
        bottom_left: (h[3].clone(), v[3].clone()),
    })
}

fn parse_overflow_cv(cv: &ComponentValue<'_>) -> Result<OverflowMode, ()> {
    let ComponentValue::PreservedToken(t) = cv else {
        return Err(());
    };
    let TokenKind::Ident(s) = &t.kind else {
        return Err(());
    };
    match s.to_ascii_lowercase().as_str() {
        "visible" => Ok(OverflowMode::Visible),
        "hidden" => Ok(OverflowMode::Hidden),
        "clip" => Ok(OverflowMode::Clip),
        "scroll" => Ok(OverflowMode::Scroll),
        "auto" => Ok(OverflowMode::Auto),
        _ => Err(()),
    }
}

fn parse_gap_cv(cv: &ComponentValue<'_>) -> Result<SpecifiedGap, ()> {
    if is_ident_eq(cv, "normal") {
        Ok(SpecifiedGap::Normal)
    } else {
        Ok(SpecifiedGap::LengthPercentage(parse_lp_cv(cv, false)?))
    }
}

fn parse_flex_basis_cv(cv: &ComponentValue<'_>) -> Result<SpecifiedFlexBasis, ()> {
    if is_ident_eq(cv, "auto") {
        Ok(SpecifiedFlexBasis::Auto)
    } else if is_ident_eq(cv, "content") {
        Ok(SpecifiedFlexBasis::Content)
    } else {
        Ok(SpecifiedFlexBasis::LengthPercentage(parse_lp_cv(
            cv, false,
        )?))
    }
}

fn parse_flex_shorthand(
    items: &[&ComponentValue<'_>],
) -> Result<(SpecifiedNumber, SpecifiedNumber, SpecifiedFlexBasis), ()> {
    if items.len() == 1 {
        if is_ident_eq(items[0], "none") {
            return Ok((
                SpecifiedNumber::Value(0.0),
                SpecifiedNumber::Value(0.0),
                SpecifiedFlexBasis::Auto,
            ));
        }
        if is_ident_eq(items[0], "auto") {
            return Ok((
                SpecifiedNumber::Value(1.0),
                SpecifiedNumber::Value(1.0),
                SpecifiedFlexBasis::Auto,
            ));
        }
    }
    let mut grow = None;
    let mut shrink = None;
    let mut basis = None;
    let mut idx = 0usize;
    while idx < items.len() {
        if grow.is_none()
            && let Ok(g) = parse_number_cv(items[idx], false)
        {
            grow = Some(g);
            idx += 1;
            if idx < items.len()
                && let Ok(s) = parse_number_cv(items[idx], false)
            {
                shrink = Some(s);
                idx += 1;
            }
            continue;
        }
        if basis.is_none()
            && let Ok(b) = parse_flex_basis_cv(items[idx])
        {
            basis = Some(b);
            idx += 1;
            continue;
        }
        return Err(());
    }
    if grow.is_none() && basis.is_none() {
        return Err(());
    }
    let zero_basis = SpecifiedFlexBasis::LengthPercentage(SpecifiedLengthPercentage::Length(
        SpecifiedLength::Zero,
    ));
    Ok((
        grow.unwrap_or(SpecifiedNumber::Value(1.0)),
        shrink.unwrap_or(SpecifiedNumber::Value(1.0)),
        basis.unwrap_or(zero_basis),
    ))
}

fn parse_flex_flow_shorthand(
    items: &[&ComponentValue<'_>],
) -> Result<(FlexDirection, FlexWrap), ()> {
    if items.is_empty() || items.len() > 2 {
        return Err(());
    }
    let mut dir = None;
    let mut wrap = None;
    for &cv in items {
        let ComponentValue::PreservedToken(t) = cv else {
            return Err(());
        };
        let TokenKind::Ident(s) = &t.kind else {
            return Err(());
        };
        match s.to_ascii_lowercase().as_str() {
            "row" if dir.is_none() => dir = Some(FlexDirection::Row),
            "row-reverse" if dir.is_none() => dir = Some(FlexDirection::RowReverse),
            "column" if dir.is_none() => dir = Some(FlexDirection::Column),
            "column-reverse" if dir.is_none() => dir = Some(FlexDirection::ColumnReverse),
            "nowrap" if wrap.is_none() => wrap = Some(FlexWrap::Nowrap),
            "wrap" if wrap.is_none() => wrap = Some(FlexWrap::Wrap),
            "wrap-reverse" if wrap.is_none() => wrap = Some(FlexWrap::WrapReverse),
            _ => return Err(()),
        }
    }
    Ok((dir.unwrap_or_default(), wrap.unwrap_or_default()))
}

fn parse_justify_content_cv(cv: &ComponentValue<'_>) -> Result<JustifyContent, ()> {
    let ComponentValue::PreservedToken(t) = cv else {
        return Err(());
    };
    let TokenKind::Ident(s) = &t.kind else {
        return Err(());
    };
    match s.to_ascii_lowercase().as_str() {
        "normal" => Ok(JustifyContent::Normal),
        "flex-start" => Ok(JustifyContent::FlexStart),
        "flex-end" => Ok(JustifyContent::FlexEnd),
        "center" => Ok(JustifyContent::Center),
        "space-between" => Ok(JustifyContent::SpaceBetween),
        "space-around" => Ok(JustifyContent::SpaceAround),
        "space-evenly" => Ok(JustifyContent::SpaceEvenly),
        "start" => Ok(JustifyContent::Start),
        "end" => Ok(JustifyContent::End),
        "left" => Ok(JustifyContent::Left),
        "right" => Ok(JustifyContent::Right),
        "stretch" => Ok(JustifyContent::Stretch),
        _ => Err(()),
    }
}

fn parse_align_items_cv(cv: &ComponentValue<'_>) -> Result<AlignItems, ()> {
    let ComponentValue::PreservedToken(t) = cv else {
        return Err(());
    };
    let TokenKind::Ident(s) = &t.kind else {
        return Err(());
    };
    match s.to_ascii_lowercase().as_str() {
        "normal" => Ok(AlignItems::Normal),
        "stretch" => Ok(AlignItems::Stretch),
        "center" => Ok(AlignItems::Center),
        "start" => Ok(AlignItems::Start),
        "end" => Ok(AlignItems::End),
        "flex-start" => Ok(AlignItems::FlexStart),
        "flex-end" => Ok(AlignItems::FlexEnd),
        "self-start" => Ok(AlignItems::SelfStart),
        "self-end" => Ok(AlignItems::SelfEnd),
        "baseline" => Ok(AlignItems::Baseline),
        _ => Err(()),
    }
}

fn parse_align_content_cv(cv: &ComponentValue<'_>) -> Result<AlignContent, ()> {
    let ComponentValue::PreservedToken(t) = cv else {
        return Err(());
    };
    let TokenKind::Ident(s) = &t.kind else {
        return Err(());
    };
    match s.to_ascii_lowercase().as_str() {
        "normal" => Ok(AlignContent::Normal),
        "stretch" => Ok(AlignContent::Stretch),
        "center" => Ok(AlignContent::Center),
        "start" => Ok(AlignContent::Start),
        "end" => Ok(AlignContent::End),
        "flex-start" => Ok(AlignContent::FlexStart),
        "flex-end" => Ok(AlignContent::FlexEnd),
        "space-between" => Ok(AlignContent::SpaceBetween),
        "space-around" => Ok(AlignContent::SpaceAround),
        "space-evenly" => Ok(AlignContent::SpaceEvenly),
        "baseline" => Ok(AlignContent::Baseline),
        _ => Err(()),
    }
}

fn parse_grid_track_size(cv: &ComponentValue<'_>) -> Result<GridTrackSize, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Ident(s) => match s.to_ascii_lowercase().as_str() {
                "auto" => Ok(GridTrackSize::Auto),
                "min-content" => Ok(GridTrackSize::MinContent),
                "max-content" => Ok(GridTrackSize::MaxContent),
                _ => Err(()),
            },
            TokenKind::Dimension { num, unit } if unit.eq_ignore_ascii_case("fr") => {
                if num.value < 0.0 {
                    return Err(());
                }
                Ok(GridTrackSize::Fr(num.value as f32))
            }
            _ => Ok(GridTrackSize::LengthPercentage(parse_lp_cv(cv, false)?)),
        },
        ComponentValue::Function(f) => {
            let name = f.name.to_ascii_lowercase();
            if name == "minmax" {
                let parts: Vec<&[ComponentValue<'_>]> = split_top_level_commas(&f.value);
                if parts.len() != 2 {
                    return Err(());
                }
                let a_items = non_ws(parts[0]);
                let b_items = non_ws(parts[1]);
                if a_items.len() != 1 || b_items.len() != 1 {
                    return Err(());
                }
                let min_s = parse_grid_track_size(a_items[0])?;
                let max_s = parse_grid_track_size(b_items[0])?;
                Ok(GridTrackSize::MinMax(Box::new(min_s), Box::new(max_s)))
            } else if name == "fit-content" {
                let items = non_ws(&f.value);
                if items.len() != 1 {
                    return Err(());
                }
                Ok(GridTrackSize::FitContent(parse_lp_cv(items[0], false)?))
            } else {
                Ok(GridTrackSize::LengthPercentage(parse_lp_cv(cv, false)?))
            }
        }
        _ => Err(()),
    }
}

fn parse_grid_track_list(items: &[&ComponentValue<'_>]) -> Result<GridTrackList, ()> {
    if items.len() == 1 && is_ident_eq(items[0], "none") {
        return Ok(GridTrackList::None);
    }
    let mut entries = Vec::new();
    for &cv in items {
        // Ignore optional `[line-name]` square blocks
        if let ComponentValue::SimpleBlock(b) = cv
            && b.kind == css_syntax::BlockKind::Square
        {
            continue;
        }
        if let ComponentValue::Function(f) = cv
            && f.name.eq_ignore_ascii_case("repeat")
        {
            let parts = split_top_level_commas(&f.value);
            if parts.len() != 2 {
                return Err(());
            }
            let count_items = non_ws(parts[0]);
            if count_items.len() != 1 {
                return Err(());
            }
            let count = match count_items[0] {
                ComponentValue::PreservedToken(t) => match &t.kind {
                    TokenKind::Ident(s) if s.eq_ignore_ascii_case("auto-fill") => {
                        GridRepeatCount::AutoFill
                    }
                    TokenKind::Ident(s) if s.eq_ignore_ascii_case("auto-fit") => {
                        GridRepeatCount::AutoFit
                    }
                    TokenKind::Number(n) if n.is_integer && n.int_value.unwrap_or(0) > 0 => {
                        GridRepeatCount::Count(n.int_value.unwrap() as u32)
                    }
                    _ => return Err(()),
                },
                _ => return Err(()),
            };
            let track_items = non_ws(parts[1]);
            if track_items.is_empty() {
                return Err(());
            }
            let mut sub = Vec::new();
            for ti in track_items {
                if let ComponentValue::SimpleBlock(b) = ti
                    && b.kind == css_syntax::BlockKind::Square
                {
                    continue;
                }
                sub.push(parse_grid_track_size(ti)?);
            }
            if sub.is_empty() {
                return Err(());
            }
            entries.push(GridTrackEntry::Repeat(count, sub));
        } else {
            entries.push(GridTrackEntry::Single(parse_grid_track_size(cv)?));
        }
    }
    if entries.is_empty() {
        return Err(());
    }
    Ok(GridTrackList::Tracks(entries))
}

fn parse_grid_auto_flow(items: &[&ComponentValue<'_>]) -> Result<GridAutoFlow, ()> {
    if items.is_empty() || items.len() > 2 {
        return Err(());
    }
    let mut axis = None;
    let mut dense = false;
    for &cv in items {
        let ComponentValue::PreservedToken(t) = cv else {
            return Err(());
        };
        let TokenKind::Ident(s) = &t.kind else {
            return Err(());
        };
        match s.to_ascii_lowercase().as_str() {
            "row" if axis.is_none() => axis = Some(false),
            "column" if axis.is_none() => axis = Some(true),
            "dense" if !dense => dense = true,
            _ => return Err(()),
        }
    }
    Ok(match (axis.unwrap_or(false), dense) {
        (false, false) => GridAutoFlow::Row,
        (true, false) => GridAutoFlow::Column,
        (false, true) => GridAutoFlow::RowDense,
        (true, true) => GridAutoFlow::ColumnDense,
    })
}

fn parse_grid_line(items: &[&ComponentValue<'_>]) -> Result<GridLine, ()> {
    if items.len() == 1 && is_ident_eq(items[0], "auto") {
        return Ok(GridLine::Auto);
    }
    let has_span = items.iter().any(|cv| is_ident_eq(cv, "span"));
    let mut num = None;
    let mut ident = None;
    for &cv in items {
        if is_ident_eq(cv, "span") {
            continue;
        }
        match cv {
            ComponentValue::PreservedToken(t) => match &t.kind {
                TokenKind::Number(n) if n.is_integer && n.int_value != Some(0) => {
                    if num.is_some() {
                        return Err(());
                    }
                    let iv = n.int_value.unwrap();
                    if has_span && iv < 0 {
                        return Err(());
                    }
                    num = Some(iv as i32);
                }
                TokenKind::Ident(s) => {
                    if ident.is_some() || s.eq_ignore_ascii_case("auto") {
                        return Err(());
                    }
                    ident = Some(s.to_string());
                }
                _ => return Err(()),
            },
            _ => return Err(()),
        }
    }
    if has_span {
        match (num, ident) {
            (None, None) => Err(()),
            (n, id) => Ok(GridLine::Span(n.unwrap_or(1), id)),
        }
    } else {
        match (num, ident) {
            (Some(n), id) => Ok(GridLine::Line(n, id)),
            (None, Some(id)) => Ok(GridLine::Ident(id)),
            (None, None) => Err(()),
        }
    }
}

fn parse_grid_line_pair(values: &[ComponentValue<'_>]) -> Result<(GridLine, GridLine), ()> {
    let items = non_ws(values);
    let slash = items.iter().position(|cv| {
        matches!(cv, ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Delim('/')))
    });
    match slash {
        None => {
            let start = parse_grid_line(&items)?;
            let end = match &start {
                GridLine::Ident(s) => GridLine::Ident(s.clone()),
                _ => GridLine::Auto,
            };
            Ok((start, end))
        }
        Some(idx) => {
            if idx == 0 || idx + 1 >= items.len() {
                return Err(());
            }
            Ok((
                parse_grid_line(&items[..idx])?,
                parse_grid_line(&items[idx + 1..])?,
            ))
        }
    }
}

fn parse_font_family(values: &[ComponentValue<'_>]) -> Result<Vec<String>, ()> {
    let parts = split_top_level_commas(values);
    if parts.is_empty() {
        return Err(());
    }
    let mut families = Vec::with_capacity(parts.len());
    for part in parts {
        let items = non_ws(part);
        if items.is_empty() {
            return Err(());
        }
        if items.len() == 1
            && let ComponentValue::PreservedToken(t) = items[0]
            && let TokenKind::String(s) = &t.kind
        {
            families.push(s.to_string());
            continue;
        }
        let mut words = Vec::with_capacity(items.len());
        for cv in items {
            let ComponentValue::PreservedToken(t) = cv else {
                return Err(());
            };
            let TokenKind::Ident(s) = &t.kind else {
                return Err(());
            };
            words.push(s.to_string());
        }
        families.push(words.join(" "));
    }
    Ok(families)
}

fn parse_font_size_cv(cv: &ComponentValue<'_>) -> Result<SpecifiedFontSize, ()> {
    if let ComponentValue::PreservedToken(t) = cv
        && let TokenKind::Ident(s) = &t.kind
    {
        let kw = match s.to_ascii_lowercase().as_str() {
            "xx-small" => FontSizeKeyword::XxSmall,
            "x-small" => FontSizeKeyword::XSmall,
            "small" => FontSizeKeyword::Small,
            "medium" => FontSizeKeyword::Medium,
            "large" => FontSizeKeyword::Large,
            "x-large" => FontSizeKeyword::XLarge,
            "xx-large" => FontSizeKeyword::XxLarge,
            "xxx-large" => FontSizeKeyword::XxxLarge,
            "smaller" => FontSizeKeyword::Smaller,
            "larger" => FontSizeKeyword::Larger,
            _ => return Err(()),
        };
        return Ok(SpecifiedFontSize::Keyword(kw));
    }
    Ok(SpecifiedFontSize::LengthPercentage(parse_lp_cv(cv, false)?))
}

fn parse_font_weight_cv(cv: &ComponentValue<'_>) -> Result<FontWeight, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Ident(s) => match s.to_ascii_lowercase().as_str() {
                "normal" => Ok(FontWeight::Normal),
                "bold" => Ok(FontWeight::Bold),
                "bolder" => Ok(FontWeight::Bolder),
                "lighter" => Ok(FontWeight::Lighter),
                _ => Err(()),
            },
            TokenKind::Number(n) if (1.0..=1000.0).contains(&n.value) => {
                Ok(FontWeight::Number(n.value as f32))
            }
            _ => Err(()),
        },
        _ => Err(()),
    }
}

fn parse_angle_deg_cv(cv: &ComponentValue<'_>) -> Result<f32, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Dimension { num, unit } => {
                let au = angle_unit_from_str(unit).ok_or(())?;
                Ok(match au {
                    AngleUnit::Deg => num.value as f32,
                    AngleUnit::Rad => (num.value as f32).to_degrees(),
                    AngleUnit::Grad => (num.value as f32) * 0.9,
                    AngleUnit::Turn => (num.value as f32) * 360.0,
                })
            }
            TokenKind::Number(n) if n.value == 0.0 => Ok(0.0),
            _ => Err(()),
        },
        ComponentValue::Function(f) => {
            let expr = parse_math_function(&f.name, &f.value, CalcType::Angle)?;
            match eval_calc(&expr, &ValueEvalContext::default(), None, CalcType::Angle)? {
                CalcResolved::Deg(d) => Ok(sanitize_computed_float(d, false)),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

fn parse_font_style(items: &[&ComponentValue<'_>]) -> Result<FontStyleMode, ()> {
    if items.len() == 1 {
        if is_ident_eq(items[0], "normal") {
            return Ok(FontStyleMode::Normal);
        }
        if is_ident_eq(items[0], "italic") {
            return Ok(FontStyleMode::Italic);
        }
        if is_ident_eq(items[0], "oblique") {
            return Ok(FontStyleMode::Oblique(None));
        }
        return Err(());
    }
    if items.len() == 2 && is_ident_eq(items[0], "oblique") {
        let deg = parse_angle_deg_cv(items[1])?;
        if (-90.0..=90.0).contains(&deg) {
            return Ok(FontStyleMode::Oblique(Some(deg)));
        }
    }
    Err(())
}

fn parse_line_height_cv(cv: &ComponentValue<'_>) -> Result<SpecifiedLineHeight, ()> {
    if is_ident_eq(cv, "normal") {
        return Ok(SpecifiedLineHeight::Normal);
    }
    if let Ok(n) = parse_number_cv(cv, false) {
        return Ok(SpecifiedLineHeight::Number(n));
    }
    Ok(SpecifiedLineHeight::LengthPercentage(parse_lp_cv(
        cv, false,
    )?))
}

fn parse_font_shorthand(
    values: &[ComponentValue<'_>],
    important: bool,
) -> Result<Vec<ParsedLonghand>, ()> {
    // Parse `[font-style || font-weight]? font-size [/ line-height]? font-family`
    let items = non_ws(values);
    if items.len() < 2 {
        return Err(());
    }
    let mut style = FontStyleMode::Normal;
    let mut weight = FontWeight::Normal;
    let mut i = 0usize;
    while i < items.len() {
        if let Ok(fs) = parse_font_style(&items[i..=i]) {
            style = fs;
            i += 1;
            continue;
        }
        if let Ok(fw) = parse_font_weight_cv(items[i]) {
            weight = fw;
            i += 1;
            continue;
        }
        break;
    }
    if i >= items.len() {
        return Err(());
    }
    let size = parse_font_size_cv(items[i])?;
    i += 1;
    let mut line_height = SpecifiedLineHeight::Normal;
    if i < items.len()
        && matches!(
            items[i],
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Delim('/'))
        )
    {
        i += 1;
        if i >= items.len() {
            return Err(());
        }
        line_height = parse_line_height_cv(items[i])?;
        i += 1;
    }
    if i >= items.len() {
        return Err(());
    }
    // Remaining items form font-family
    let mut family_slice = Vec::new();
    for cv in &items[i..] {
        family_slice.push((*cv).clone());
    }
    let family = parse_font_family(&family_slice)?;
    Ok(vec![
        make_longhand(
            PropertyId::FontStyle,
            SpecifiedPropertyValue::FontStyle(style),
            important,
        ),
        make_longhand(
            PropertyId::FontWeight,
            SpecifiedPropertyValue::FontWeight(weight),
            important,
        ),
        make_longhand(
            PropertyId::FontSize,
            SpecifiedPropertyValue::FontSize(size),
            important,
        ),
        make_longhand(
            PropertyId::LineHeight,
            SpecifiedPropertyValue::LineHeight(line_height),
            important,
        ),
        make_longhand(
            PropertyId::FontFamily,
            SpecifiedPropertyValue::FontFamily(family),
            important,
        ),
    ])
}

fn parse_background_shorthand_color(values: &[ComponentValue<'_>]) -> Result<CssColor, ()> {
    let items = non_ws(values);
    if items.is_empty() {
        return Err(());
    }
    if items.len() == 1 {
        if is_ident_eq(items[0], "none") {
            return Ok(CssColor::Transparent);
        }
        if let Ok(c) = crate::color::parse_color(std::slice::from_ref(items[0])) {
            return Ok(c);
        }
    }
    // Search for a single color item in a multi-token background layer
    let mut found = None;
    for &cv in &items {
        if let Ok(c) = crate::color::parse_color(std::slice::from_ref(cv)) {
            if found.is_some() {
                return Err(());
            }
            found = Some(c);
        }
    }
    found.ok_or(())
}

fn split_top_level_commas<'a, 'b>(
    values: &'b [ComponentValue<'a>],
) -> Vec<&'b [ComponentValue<'a>]> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    for (i, cv) in values.iter().enumerate() {
        if let ComponentValue::PreservedToken(t) = cv
            && matches!(t.kind, TokenKind::Comma)
        {
            parts.push(&values[start..i]);
            start = i + 1;
        }
    }
    parts.push(&values[start..]);
    parts
}

fn parse_transform_list(items: &[&ComponentValue<'_>]) -> Result<Vec<TransformOp>, ()> {
    if items.len() == 1 && is_ident_eq(items[0], "none") {
        return Ok(Vec::new());
    }
    let mut ops = Vec::with_capacity(items.len());
    for &cv in items {
        let ComponentValue::Function(f) = cv else {
            return Err(());
        };
        let parts = split_top_level_commas(&f.value);
        let arg1 = |idx: usize| -> Result<&ComponentValue<'_>, ()> {
            let p = parts.get(idx).ok_or(())?;
            let it = non_ws(p);
            if it.len() != 1 {
                return Err(());
            }
            Ok(it[0])
        };
        let parse_num = |cv: &ComponentValue<'_>| -> Result<f32, ()> {
            match cv {
                ComponentValue::PreservedToken(t) => match t.kind {
                    TokenKind::Number(n) => Ok(n.value as f32),
                    _ => Err(()),
                },
                _ => Err(()),
            }
        };
        let parse_num_or_pct = |cv: &ComponentValue<'_>| -> Result<f32, ()> {
            match cv {
                ComponentValue::PreservedToken(t) => match t.kind {
                    TokenKind::Number(n) => Ok(n.value as f32),
                    TokenKind::Percentage(n) => Ok((n.value / 100.0) as f32),
                    _ => Err(()),
                },
                _ => Err(()),
            }
        };
        let zero_lp = SpecifiedLengthPercentage::Length(SpecifiedLength::Zero);
        let op = match f.name.to_ascii_lowercase().as_str() {
            "translate" => match parts.len() {
                1 => TransformOp::Translate(parse_lp_cv(arg1(0)?, true)?, zero_lp),
                2 => TransformOp::Translate(
                    parse_lp_cv(arg1(0)?, true)?,
                    parse_lp_cv(arg1(1)?, true)?,
                ),
                _ => return Err(()),
            },
            "translatex" => {
                if parts.len() != 1 {
                    return Err(());
                }
                TransformOp::TranslateX(parse_lp_cv(arg1(0)?, true)?)
            }
            "translatey" => {
                if parts.len() != 1 {
                    return Err(());
                }
                TransformOp::TranslateY(parse_lp_cv(arg1(0)?, true)?)
            }
            "translate3d" => {
                if parts.len() != 3 {
                    return Err(());
                }
                TransformOp::Translate3d(
                    parse_lp_cv(arg1(0)?, true)?,
                    parse_lp_cv(arg1(1)?, true)?,
                    parse_length_cv(arg1(2)?, true)?,
                )
            }
            "scale" => match parts.len() {
                1 => {
                    let s = parse_num_or_pct(arg1(0)?)?;
                    TransformOp::Scale(s, s)
                }
                2 => TransformOp::Scale(parse_num_or_pct(arg1(0)?)?, parse_num_or_pct(arg1(1)?)?),
                _ => return Err(()),
            },
            "scalex" => {
                if parts.len() != 1 {
                    return Err(());
                }
                TransformOp::ScaleX(parse_num_or_pct(arg1(0)?)?)
            }
            "scaley" => {
                if parts.len() != 1 {
                    return Err(());
                }
                TransformOp::ScaleY(parse_num_or_pct(arg1(0)?)?)
            }
            "rotate" => {
                if parts.len() != 1 {
                    return Err(());
                }
                TransformOp::Rotate(parse_angle_deg_cv(arg1(0)?)?)
            }
            "rotate3d" => {
                if parts.len() != 4 {
                    return Err(());
                }
                TransformOp::Rotate3d(
                    parse_num(arg1(0)?)?,
                    parse_num(arg1(1)?)?,
                    parse_num(arg1(2)?)?,
                    parse_angle_deg_cv(arg1(3)?)?,
                )
            }
            "skew" => match parts.len() {
                1 => TransformOp::Skew(parse_angle_deg_cv(arg1(0)?)?, 0.0),
                2 => {
                    TransformOp::Skew(parse_angle_deg_cv(arg1(0)?)?, parse_angle_deg_cv(arg1(1)?)?)
                }
                _ => return Err(()),
            },
            "skewx" => {
                if parts.len() != 1 {
                    return Err(());
                }
                TransformOp::SkewX(parse_angle_deg_cv(arg1(0)?)?)
            }
            "skewy" => {
                if parts.len() != 1 {
                    return Err(());
                }
                TransformOp::SkewY(parse_angle_deg_cv(arg1(0)?)?)
            }
            "matrix" => {
                if parts.len() != 6 {
                    return Err(());
                }
                TransformOp::Matrix([
                    parse_num(arg1(0)?)?,
                    parse_num(arg1(1)?)?,
                    parse_num(arg1(2)?)?,
                    parse_num(arg1(3)?)?,
                    parse_num(arg1(4)?)?,
                    parse_num(arg1(5)?)?,
                ])
            }
            "matrix3d" => {
                if parts.len() != 16 {
                    return Err(());
                }
                let mut m = [0.0f32; 16];
                for (i, slot) in m.iter_mut().enumerate() {
                    *slot = parse_num(arg1(i)?)?;
                }
                TransformOp::Matrix3d(m)
            }
            "perspective" => {
                if parts.len() != 1 {
                    return Err(());
                }
                let a = arg1(0)?;
                if is_ident_eq(a, "none") {
                    TransformOp::Perspective(None)
                } else {
                    TransformOp::Perspective(Some(parse_length_cv(a, false)?))
                }
            }
            _ => return Err(()),
        };
        ops.push(op);
    }
    Ok(ops)
}

fn parse_time_sec_cv(cv: &ComponentValue<'_>) -> Result<f32, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Dimension { num, unit } => {
                let tu = time_unit_from_str(unit).ok_or(())?;
                Ok(match tu {
                    TimeUnit::S => num.value as f32,
                    TimeUnit::Ms => (num.value / 1000.0) as f32,
                })
            }
            _ => Err(()),
        },
        ComponentValue::Function(f) => {
            let expr = parse_math_function(&f.name, &f.value, CalcType::Time)?;
            match eval_calc(&expr, &ValueEvalContext::default(), None, CalcType::Time)? {
                CalcResolved::Sec(s) => Ok(sanitize_computed_float(s, false)),
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

fn parse_timing_fn_cv(cv: &ComponentValue<'_>) -> Result<TimingFunction, ()> {
    match cv {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Ident(s) => match s.to_ascii_lowercase().as_str() {
                "ease" => Ok(TimingFunction::Ease),
                "linear" => Ok(TimingFunction::Linear),
                "ease-in" => Ok(TimingFunction::EaseIn),
                "ease-out" => Ok(TimingFunction::EaseOut),
                "ease-in-out" => Ok(TimingFunction::EaseInOut),
                "step-start" => Ok(TimingFunction::Steps(1, StepPosition::JumpStart)),
                "step-end" => Ok(TimingFunction::Steps(1, StepPosition::JumpEnd)),
                _ => Err(()),
            },
            _ => Err(()),
        },
        ComponentValue::Function(f) => {
            let parts = split_top_level_commas(&f.value);
            match f.name.to_ascii_lowercase().as_str() {
                "cubic-bezier" => {
                    if parts.len() != 4 {
                        return Err(());
                    }
                    let mut v = [0.0f32; 4];
                    for (i, p) in parts.iter().enumerate() {
                        let it = non_ws(p);
                        if it.len() != 1 {
                            return Err(());
                        }
                        let ComponentValue::PreservedToken(t) = it[0] else {
                            return Err(());
                        };
                        let TokenKind::Number(n) = t.kind else {
                            return Err(());
                        };
                        v[i] = n.value as f32;
                    }
                    if !(0.0..=1.0).contains(&v[0]) || !(0.0..=1.0).contains(&v[2]) {
                        return Err(());
                    }
                    Ok(TimingFunction::CubicBezier(v[0], v[1], v[2], v[3]))
                }
                "steps" => {
                    if parts.is_empty() || parts.len() > 2 {
                        return Err(());
                    }
                    let c_it = non_ws(parts[0]);
                    if c_it.len() != 1 {
                        return Err(());
                    }
                    let ComponentValue::PreservedToken(t) = c_it[0] else {
                        return Err(());
                    };
                    let TokenKind::Number(n) = t.kind else {
                        return Err(());
                    };
                    let count = n.int_value.filter(|&v| n.is_integer && v > 0).ok_or(())? as u32;
                    let pos = if parts.len() == 2 {
                        let p_it = non_ws(parts[1]);
                        if p_it.len() != 1 {
                            return Err(());
                        }
                        let ComponentValue::PreservedToken(pt) = p_it[0] else {
                            return Err(());
                        };
                        let TokenKind::Ident(s) = &pt.kind else {
                            return Err(());
                        };
                        match s.to_ascii_lowercase().as_str() {
                            "jump-start" => StepPosition::JumpStart,
                            "jump-end" => StepPosition::JumpEnd,
                            "jump-none" => StepPosition::JumpNone,
                            "jump-both" => StepPosition::JumpBoth,
                            "start" => StepPosition::Start,
                            "end" => StepPosition::End,
                            _ => return Err(()),
                        }
                    } else {
                        StepPosition::End
                    };
                    Ok(TimingFunction::Steps(count, pos))
                }
                _ => Err(()),
            }
        }
        _ => Err(()),
    }
}

fn parse_transition_list(values: &[ComponentValue<'_>]) -> Result<Vec<TransitionSpec>, ()> {
    let parts = split_top_level_commas(values);
    if parts.is_empty() {
        return Err(());
    }
    let mut specs = Vec::with_capacity(parts.len());
    for part in parts {
        let items = non_ws(part);
        if items.is_empty() {
            return Err(());
        }
        let mut prop = None;
        let mut duration = None;
        let mut delay = None;
        let mut timing = None;
        for &cv in &items {
            if let Ok(sec) = parse_time_sec_cv(cv) {
                if duration.is_none() {
                    if sec < 0.0 {
                        return Err(());
                    }
                    duration = Some(sec);
                } else if delay.is_none() {
                    delay = Some(sec);
                } else {
                    return Err(());
                }
                continue;
            }
            if timing.is_none()
                && let Ok(tf) = parse_timing_fn_cv(cv)
            {
                timing = Some(tf);
                continue;
            }
            if prop.is_none()
                && let ComponentValue::PreservedToken(t) = cv
                && let TokenKind::Ident(s) = &t.kind
            {
                prop = Some(s.to_string());
                continue;
            }
            return Err(());
        }
        specs.push(TransitionSpec {
            property: prop.unwrap_or_else(|| "all".to_string()),
            duration_sec: duration.unwrap_or(0.0),
            timing_function: timing.unwrap_or_default(),
            delay_sec: delay.unwrap_or(0.0),
        });
    }
    Ok(specs)
}

fn parse_animation_list(values: &[ComponentValue<'_>]) -> Result<Vec<AnimationSpec>, ()> {
    let parts = split_top_level_commas(values);
    if parts.is_empty() {
        return Err(());
    }
    let mut specs = Vec::with_capacity(parts.len());
    for part in parts {
        let items = non_ws(part);
        if items.is_empty() {
            return Err(());
        }
        let mut name = None;
        let mut duration = None;
        let mut delay = None;
        let mut timing = None;
        let mut iter = None;
        let mut dir = None;
        let mut fill = None;
        let mut play = None;
        for &cv in &items {
            if let Ok(sec) = parse_time_sec_cv(cv) {
                if duration.is_none() {
                    if sec < 0.0 {
                        return Err(());
                    }
                    duration = Some(sec);
                } else if delay.is_none() {
                    delay = Some(sec);
                } else {
                    return Err(());
                }
                continue;
            }
            if timing.is_none()
                && let Ok(tf) = parse_timing_fn_cv(cv)
            {
                timing = Some(tf);
                continue;
            }
            if iter.is_none() {
                if is_ident_eq(cv, "infinite") {
                    iter = Some(AnimationIterationCount::Infinite);
                    continue;
                }
                if let ComponentValue::PreservedToken(t) = cv
                    && let TokenKind::Number(n) = t.kind
                    && n.value >= 0.0
                {
                    iter = Some(AnimationIterationCount::Number(n.value as f32));
                    continue;
                }
            }
            if let ComponentValue::PreservedToken(t) = cv {
                match &t.kind {
                    TokenKind::Ident(s) => match s.to_ascii_lowercase().as_str() {
                        "normal" if dir.is_none() => dir = Some(AnimationDirection::Normal),
                        "reverse" if dir.is_none() => dir = Some(AnimationDirection::Reverse),
                        "alternate" if dir.is_none() => dir = Some(AnimationDirection::Alternate),
                        "alternate-reverse" if dir.is_none() => {
                            dir = Some(AnimationDirection::AlternateReverse)
                        }
                        "none" if fill.is_none() => fill = Some(AnimationFillMode::None),
                        "forwards" if fill.is_none() => fill = Some(AnimationFillMode::Forwards),
                        "backwards" if fill.is_none() => fill = Some(AnimationFillMode::Backwards),
                        "both" if fill.is_none() => fill = Some(AnimationFillMode::Both),
                        "running" if play.is_none() => play = Some(AnimationPlayState::Running),
                        "paused" if play.is_none() => play = Some(AnimationPlayState::Paused),
                        _ if name.is_none() => name = Some(s.to_string()),
                        _ => return Err(()),
                    },
                    TokenKind::String(s) if name.is_none() => name = Some(s.to_string()),
                    _ => return Err(()),
                }
                continue;
            }
            return Err(());
        }
        specs.push(AnimationSpec {
            name: name.unwrap_or_else(|| "none".to_string()),
            duration_sec: duration.unwrap_or(0.0),
            timing_function: timing.unwrap_or_default(),
            delay_sec: delay.unwrap_or(0.0),
            iteration_count: iter.unwrap_or_default(),
            direction: dir.unwrap_or_default(),
            fill_mode: fill.unwrap_or_default(),
            play_state: play.unwrap_or_default(),
        });
    }
    Ok(specs)
}

fn parse_container_type_cv(cv: &ComponentValue<'_>) -> Result<ContainerType, ()> {
    let ComponentValue::PreservedToken(t) = cv else {
        return Err(());
    };
    let TokenKind::Ident(s) = &t.kind else {
        return Err(());
    };
    match s.to_ascii_lowercase().as_str() {
        "normal" => Ok(ContainerType::Normal),
        "size" => Ok(ContainerType::Size),
        "inline-size" => Ok(ContainerType::InlineSize),
        _ => Err(()),
    }
}

fn parse_container_names_items(items: &[&ComponentValue<'_>]) -> Result<Vec<String>, ()> {
    if items.is_empty() {
        return Err(());
    }
    if items.len() == 1 && is_ident_eq(items[0], "none") {
        return Ok(Vec::new());
    }
    let mut names = Vec::with_capacity(items.len());
    for &cv in items {
        let ComponentValue::PreservedToken(t) = cv else {
            return Err(());
        };
        let TokenKind::Ident(s) = &t.kind else {
            return Err(());
        };
        if s.eq_ignore_ascii_case("none")
            || s.eq_ignore_ascii_case("and")
            || s.eq_ignore_ascii_case("or")
            || s.eq_ignore_ascii_case("not")
        {
            return Err(());
        }
        names.push(s.to_string());
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_syntax::parser::parse_list_of_component_values;

    #[test]
    fn absolute_and_font_relative_units() {
        let ctx = ValueEvalContext {
            viewport_width_px: 1000.0,
            viewport_height_px: 800.0,
            root_font_size_px: 20.0,
            element_font_size_px: 10.0,
            root_line_height_px: 24.0,
            element_line_height_px: 15.0,
            ch_advance_px: 6.0,
            ex_height_px: 5.0,
            cap_height_px: 7.0,
            ic_advance_px: 10.0,
            writing_mode: WritingMode::HorizontalTb,
            ..ValueEvalContext::default()
        };

        assert!((resolve_length(&SpecifiedLength::Zero, &ctx) - 0.0).abs() < 1e-5);
        assert!(
            (resolve_length(&SpecifiedLength::Unit(96.0, LengthUnit::Px), &ctx) - 96.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(1.0, LengthUnit::In), &ctx) - 96.0).abs() < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.54, LengthUnit::Cm), &ctx) - 96.0).abs()
                < 1e-3
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(25.4, LengthUnit::Mm), &ctx) - 96.0).abs()
                < 1e-3
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(101.6, LengthUnit::Q), &ctx) - 96.0).abs()
                < 1e-3
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(72.0, LengthUnit::Pt), &ctx) - 96.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(6.0, LengthUnit::Pc), &ctx) - 96.0).abs() < 1e-4
        );

        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.0, LengthUnit::Em), &ctx) - 20.0).abs() < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.0, LengthUnit::Rem), &ctx) - 40.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.0, LengthUnit::Ch), &ctx) - 12.0).abs() < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.0, LengthUnit::Ex), &ctx) - 10.0).abs() < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.0, LengthUnit::Cap), &ctx) - 14.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.0, LengthUnit::Ic), &ctx) - 20.0).abs() < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.0, LengthUnit::Lh), &ctx) - 30.0).abs() < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(2.0, LengthUnit::Rlh), &ctx) - 48.0).abs()
                < 1e-4
        );
    }

    #[test]
    fn viewport_units_and_logical_vi_vb() {
        let mut ctx = ValueEvalContext {
            viewport_width_px: 1200.0,
            viewport_height_px: 600.0,
            writing_mode: WritingMode::HorizontalTb,
            ..ValueEvalContext::default()
        };
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Vw), &ctx) - 120.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Vh), &ctx) - 60.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Svh), &ctx) - 60.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Dvh), &ctx) - 60.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Vmin), &ctx) - 60.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Vmax), &ctx) - 120.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Vi), &ctx) - 120.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Vb), &ctx) - 60.0).abs()
                < 1e-4
        );

        ctx.writing_mode = WritingMode::VerticalRl;
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Vi), &ctx) - 60.0).abs()
                < 1e-4
        );
        assert!(
            (resolve_length(&SpecifiedLength::Unit(10.0, LengthUnit::Vb), &ctx) - 120.0).abs()
                < 1e-4
        );
    }

    #[test]
    fn property_metadata_and_wide_keywords() {
        assert_eq!(property_id_from_name("COLOR"), Some(PropertyId::Color));
        assert_eq!(
            property_id_from_name("--BrandColor"),
            Some(PropertyId::Custom("--BrandColor".to_string()))
        );
        assert_eq!(property_id_from_name("--"), None);

        let color_meta = property_metadata(&PropertyId::Color);
        assert!(color_meta.inherited && color_meta.animatable && color_meta.resets_by_all);
        let dir_meta = property_metadata(&PropertyId::Direction);
        assert!(dir_meta.inherited && !dir_meta.resets_by_all);
        let width_meta = property_metadata(&PropertyId::Width);
        assert!(!width_meta.inherited && width_meta.animatable && width_meta.resets_by_all);

        let kw = parse_list_of_component_values("  REVERT-LAYER  ");
        assert_eq!(
            parse_css_wide_keyword(&kw),
            Some(CssWideKeyword::RevertLayer)
        );
        let not_kw = parse_list_of_component_values("inherit 10px");
        assert_eq!(parse_css_wide_keyword(&not_kw), None);

        assert_eq!(
            resolve_length_percentage_auto(
                &SpecifiedLengthPercentageAuto::Auto,
                &ValueEvalContext::default()
            ),
            LengthPercentageAuto::Auto
        );
        assert_eq!(
            resolve_length_percentage_auto(
                &SpecifiedLengthPercentageAuto::LengthPercentage(
                    SpecifiedLengthPercentage::Percentage(50.0)
                ),
                &ValueEvalContext::default()
            ),
            LengthPercentageAuto::Percent(50.0)
        );
    }

    #[test]
    fn shorthands_logical_and_longhands_expansion() {
        let margin = parse_and_expand_declaration(
            "margin",
            &parse_list_of_component_values("10px 20px 30px"),
            false,
        )
        .unwrap();
        assert_eq!(margin.len(), 4);
        assert_eq!(margin[0].property, PropertyId::MarginTop);
        assert_eq!(margin[1].property, PropertyId::MarginRight);
        assert_eq!(margin[2].property, PropertyId::MarginBottom);
        assert_eq!(margin[3].property, PropertyId::MarginLeft);
        assert_eq!(margin[1].value, margin[3].value);

        let pad_inline = parse_and_expand_declaration(
            "padding-inline",
            &parse_list_of_component_values("4px 8px"),
            true,
        )
        .unwrap();
        assert_eq!(pad_inline.len(), 2);
        assert!(pad_inline[0].important);
        assert_eq!(pad_inline[0].property, PropertyId::PaddingLeft);
        assert_eq!(pad_inline[1].property, PropertyId::PaddingRight);

        // Negative padding must fail parse-time validation
        assert!(
            parse_and_expand_declaration(
                "padding-top",
                &parse_list_of_component_values("-5px"),
                false
            )
            .is_err()
        );
        // Negative margin is valid
        assert!(
            parse_and_expand_declaration(
                "margin-top",
                &parse_list_of_component_values("-5px"),
                false
            )
            .is_ok()
        );

        let border = parse_and_expand_declaration(
            "border",
            &parse_list_of_component_values("2px solid red"),
            false,
        )
        .unwrap();
        assert_eq!(border.len(), 12);

        let btop = parse_and_expand_declaration(
            "border-top",
            &parse_list_of_component_values("thick dashed"),
            false,
        )
        .unwrap();
        assert_eq!(btop.len(), 3);
        assert_eq!(
            btop[0].value,
            SpecifiedPropertyValue::BorderWidth(SpecifiedBorderWidth::Thick)
        );
        assert_eq!(
            btop[1].value,
            SpecifiedPropertyValue::BorderStyle(BorderStyle::Dashed)
        );
        assert_eq!(
            btop[2].value,
            SpecifiedPropertyValue::Color(CssColor::CurrentColor)
        );

        let flex =
            parse_and_expand_declaration("flex", &parse_list_of_component_values("2 1 50%"), false)
                .unwrap();
        assert_eq!(flex.len(), 3);
        assert_eq!(
            flex[0].value,
            SpecifiedPropertyValue::Number(SpecifiedNumber::Value(2.0))
        );
        assert_eq!(
            flex[1].value,
            SpecifiedPropertyValue::Number(SpecifiedNumber::Value(1.0))
        );

        let flex_none =
            parse_and_expand_declaration("flex", &parse_list_of_component_values("none"), false)
                .unwrap();
        assert_eq!(
            flex_none[0].value,
            SpecifiedPropertyValue::Number(SpecifiedNumber::Value(0.0))
        );

        let grid = parse_longhand_value(
            &PropertyId::GridTemplateColumns,
            &parse_list_of_component_values("repeat(3, 1fr) minmax(100px, auto)"),
        )
        .unwrap();
        assert!(
            matches!(grid, SpecifiedPropertyValue::GridTrackList(GridTrackList::Tracks(v)) if v.len() == 2)
        );

        let gcol = parse_and_expand_declaration(
            "grid-column",
            &parse_list_of_component_values("1 / span 2"),
            false,
        )
        .unwrap();
        assert_eq!(
            gcol[0].value,
            SpecifiedPropertyValue::GridLine(GridLine::Line(1, None))
        );
        assert_eq!(
            gcol[1].value,
            SpecifiedPropertyValue::GridLine(GridLine::Span(2, None))
        );

        let tf = parse_longhand_value(
            &PropertyId::Transform,
            &parse_list_of_component_values("translate(10px, 20%) rotate(45deg) scale(2)"),
        )
        .unwrap();
        assert!(matches!(tf, SpecifiedPropertyValue::Transform(ops) if ops.len() == 3));

        let tr = parse_longhand_value(
            &PropertyId::Transition,
            &parse_list_of_component_values("opacity 0.5s ease-in 100ms"),
        )
        .unwrap();
        assert!(
            matches!(tr, SpecifiedPropertyValue::Transitions(v) if v.len() == 1 && (v[0].duration_sec - 0.5).abs() < 1e-5)
        );

        let anim = parse_longhand_value(
            &PropertyId::Animation,
            &parse_list_of_component_values("slide 2s linear infinite alternate both"),
        )
        .unwrap();
        assert!(
            matches!(anim, SpecifiedPropertyValue::Animations(v) if v.len() == 1 && v[0].name == "slide")
        );

        let all_initial =
            parse_and_expand_declaration("all", &parse_list_of_component_values("initial"), false)
                .unwrap();
        assert!(all_initial.len() >= 70);
        assert!(
            !all_initial
                .iter()
                .any(|p| p.property == PropertyId::Direction)
        );

        // var() defers as pending substitution, invalid var() rejected at parse time
        let pending = parse_and_expand_declaration(
            "width",
            &parse_list_of_component_values("var(--w, 10px)"),
            false,
        )
        .unwrap();
        assert!(pending[0].is_pending_substitution);
        assert!(
            parse_and_expand_declaration("width", &parse_list_of_component_values("var()"), false,)
                .is_err()
        );

        let br = parse_longhand_value(
            &PropertyId::BorderRadius,
            &parse_list_of_component_values("10px 20px / 5px"),
        )
        .unwrap();
        assert!(matches!(br, SpecifiedPropertyValue::BorderRadius(_)));

        let font = parse_and_expand_declaration(
            "font",
            &parse_list_of_component_values("italic 700 16px/1.5 \"Open Sans\", sans-serif"),
            false,
        )
        .unwrap();
        assert_eq!(font.len(), 5);
    }
}
