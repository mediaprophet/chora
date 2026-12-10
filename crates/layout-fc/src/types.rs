use browser_abi::dom::NodeId;
pub use browser_abi::layout::{
    AvailableSpace, BoxEdges, ExclusionSpace, FloatExclusion, FormattingContext,
    FormattingContextKind, LayoutBox, LayoutPoint, LayoutRect, LayoutSize, SubSolverKind,
};
pub use browser_abi::style::{
    BoxSizing, ClearMode, DisplayMode, EdgeSizes, FloatMode, LengthPercentageAuto, OverflowMode,
    PositionMode, TextDirection, WritingMode,
};

/// Deferred `calc(px + percent%)` linear combination resolved once containing-block basis is known.
/// `percent` is stored in CSS percentage points (`50.0` means `50%`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CalcLinear {
    pub px: f32,
    pub percent: f32,
}

impl CalcLinear {
    pub const fn new(px: f32, percent: f32) -> Self {
        Self { px, percent }
    }

    #[inline]
    pub fn resolve(self, basis: f32) -> f32 {
        self.px + (self.percent / 100.0) * basis
    }

    #[inline]
    pub fn resolve_option(self, basis: Option<f32>) -> Option<f32> {
        if self.percent.abs() <= 1e-9 {
            Some(self.px)
        } else {
            basis.map(|b| self.resolve(b))
        }
    }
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
pub struct FlexLayoutInput {
    pub direction: FlexDirection,
    pub wrap: FlexWrap,
    pub grow: f32,
    pub shrink: f32,
    pub basis: LengthPercentageAuto,
    pub basis_is_content: bool,
    pub justify_content: JustifyContent,
    pub align_items: AlignItems,
    pub align_self: Option<AlignItems>,
    pub align_content: AlignContent,
    pub row_gap: Option<LengthPercentageAuto>,
    pub column_gap: Option<LengthPercentageAuto>,
    pub order: i32,
}

impl Default for FlexLayoutInput {
    fn default() -> Self {
        Self {
            direction: FlexDirection::Row,
            wrap: FlexWrap::Nowrap,
            grow: 0.0,
            shrink: 1.0,
            basis: LengthPercentageAuto::Auto,
            basis_is_content: false,
            justify_content: JustifyContent::Normal,
            align_items: AlignItems::Normal,
            align_self: None,
            align_content: AlignContent::Normal,
            row_gap: None,
            column_gap: None,
            order: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GridTrackSize {
    Px(f32),
    Percent(f32),
    Fr(f32),
    MinContent,
    MaxContent,
    Auto,
    MinMax(Box<GridTrackSize>, Box<GridTrackSize>),
    FitContentPx(f32),
    FitContentPercent(f32),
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

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GridLayoutInput {
    pub template_columns: Vec<GridTrackEntry>,
    pub template_rows: Vec<GridTrackEntry>,
    pub auto_flow: GridAutoFlow,
    pub auto_columns: Vec<GridTrackSize>,
    pub auto_rows: Vec<GridTrackSize>,
    pub column_start: GridLine,
    pub column_end: GridLine,
    pub row_start: GridLine,
    pub row_end: GridLine,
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

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FontStyleMode {
    #[default]
    Normal,
    Italic,
    Oblique(Option<f32>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextLayoutStyle {
    pub font_family: Vec<String>,
    pub font_size_px: f32,
    pub line_height_px: f32,
    pub font_weight: u16,
    pub font_style: FontStyleMode,
    pub text_align: TextAlignMode,
    pub white_space: WhiteSpaceMode,
    pub direction: TextDirection,
}

impl Default for TextLayoutStyle {
    fn default() -> Self {
        Self {
            font_family: Vec::new(),
            font_size_px: 16.0,
            line_height_px: 19.2,
            font_weight: 400,
            font_style: FontStyleMode::Normal,
            text_align: TextAlignMode::Start,
            white_space: WhiteSpaceMode::Normal,
            direction: TextDirection::Ltr,
        }
    }
}

/// Complete layout style input consumed by `layout-fc` (decoupled from `css-cascade`).
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutStyleInput {
    pub display: DisplayMode,
    pub position: PositionMode,
    pub float: FloatMode,
    pub clear: ClearMode,
    pub box_sizing: BoxSizing,
    pub overflow_x: OverflowMode,
    pub overflow_y: OverflowMode,
    pub writing_mode: WritingMode,
    pub direction: TextDirection,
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
    pub deferred_width: Option<CalcLinear>,
    pub deferred_height: Option<CalcLinear>,
    pub deferred_min_width: Option<CalcLinear>,
    pub deferred_max_width: Option<CalcLinear>,
    pub deferred_min_height: Option<CalcLinear>,
    pub deferred_max_height: Option<CalcLinear>,
    pub z_index: Option<i32>,
    pub opacity: f32,
    pub visible: bool,
    pub flex: FlexLayoutInput,
    pub grid: GridLayoutInput,
    pub text: TextLayoutStyle,
}

impl Default for LayoutStyleInput {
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
            deferred_width: None,
            deferred_height: None,
            deferred_min_width: None,
            deferred_max_width: None,
            deferred_min_height: None,
            deferred_max_height: None,
            z_index: None,
            opacity: 1.0,
            visible: true,
            flex: FlexLayoutInput::default(),
            grid: GridLayoutInput::default(),
            text: TextLayoutStyle::default(),
        }
    }
}

/// Tree abstraction read by `RootLayoutDispatcher`.
pub trait LayoutTreeModel {
    fn children(&self, node: NodeId) -> &[NodeId];
    fn layout_style(&self, node: NodeId) -> &LayoutStyleInput;
    fn text_content(&self, node: NodeId) -> Option<&str>;
    fn intrinsic_replaced_size(&self, node: NodeId) -> Option<LayoutSize>;
}

/// Placed text line fragment emitted during IFC layout for downstream DisplayList construction.
#[derive(Clone, Debug, PartialEq)]
pub struct InlineRunPlacement {
    pub node: NodeId,
    pub origin: LayoutPoint,
    pub text: String,
    pub font_size_px: f32,
}

/// Resolve a `LengthPercentageAuto` against an optional definite basis.
#[inline]
pub fn resolve_lpa(
    val: LengthPercentageAuto,
    deferred: Option<CalcLinear>,
    basis: Option<f32>,
) -> Option<f32> {
    if let Some(calc) = deferred {
        return calc.resolve_option(basis);
    }
    match val {
        LengthPercentageAuto::Auto => None,
        LengthPercentageAuto::Px(px) => Some(px),
        LengthPercentageAuto::Percent(pct) => basis.map(|b| b * (pct / 100.0)),
    }
}

/// Resolve a margin/padding `LengthPercentageAuto` to `0.0` when `Auto` or indefinite.
#[inline]
pub fn resolve_lpa_or_zero(val: LengthPercentageAuto, basis: Option<f32>) -> f32 {
    match val {
        LengthPercentageAuto::Auto => 0.0,
        LengthPercentageAuto::Px(px) => px,
        LengthPercentageAuto::Percent(pct) => basis.map_or(0.0, |b| b * (pct / 100.0)),
    }
}

#[inline]
pub fn box_edges_from_f32(edges: EdgeSizes<f32>) -> BoxEdges {
    BoxEdges {
        top: edges.top,
        right: edges.right,
        bottom: edges.bottom,
        left: edges.left,
    }
}

#[inline]
pub fn edges_horizontal_sum(edges: BoxEdges) -> f32 {
    edges.left + edges.right
}

#[inline]
pub fn edges_vertical_sum(edges: BoxEdges) -> f32 {
    edges.top + edges.bottom
}
