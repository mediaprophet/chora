use crate::types::{
    AlignContent, AlignItems, AvailableSpace as AbiAvailableSpace, BoxEdges, BoxSizing, CalcLinear,
    DisplayMode, EdgeSizes, FlexDirection, FlexWrap, FormattingContextKind, GridAutoFlow, GridLine,
    GridRepeatCount, GridTrackEntry, GridTrackSize, JustifyContent, LayoutBox, LayoutRect,
    LayoutSize, LayoutStyleInput, LayoutTreeModel, LengthPercentageAuto, OverflowMode,
    PositionMode, SubSolverKind, TextDirection, box_edges_from_f32, edges_horizontal_sum,
    edges_vertical_sum,
};
use browser_abi::dom::NodeId;
use std::collections::HashMap;
use taffy::compute::{compute_flexbox_layout, compute_grid_layout};
use taffy::geometry::{Line, Point, Rect, Size};
use taffy::prelude::{TaffyAuto, TaffyFitContent, TaffyMaxContent, TaffyMinContent, TaffyZero};
use taffy::style::{
    AlignContent as TAlignContent, AlignItems as TAlignItems, AlignSelf as TAlignSelf,
    AvailableSpace as TAvailableSpace, BoxSizing as TBoxSizing, CalcHandle,
    Dimension as TDimension, Direction as TDirection, Display as TDisplay,
    FlexDirection as TFlexDirection, FlexWrap as TFlexWrap, GridAutoFlow as TGridAutoFlow,
    GridPlacement as TGridPlacement, GridTemplateComponent, GridTemplateRepetition,
    JustifyContent as TJustifyContent, LengthPercentage as TLengthPercentage,
    LengthPercentageAuto as TLengthPercentageAuto, MaxTrackSizingFunction, MinTrackSizingFunction,
    Overflow as TOverflow, Position as TPosition, RepetitionCount, Style as TStyle,
    TrackSizingFunction,
};
use taffy::tree::{
    Baselines, Layout, LayoutInput, LayoutOutput, LayoutPartialTree, NodeId as TaffyNodeId,
    RunMode, ScrollableOverflow, SizingMode, TraversePartialTree,
};

/// Callback into `RootLayoutDispatcher` so `taffy` flex/grid children can re-enter BFC, IFC, Table, or nested Flex/Grid.
pub trait TaffyChildSolver {
    fn solve_child_from_taffy(
        &mut self,
        node: NodeId,
        available: (AbiAvailableSpace, AbiAvailableSpace),
        known_size: (Option<f32>, Option<f32>),
        perform_layout: bool,
    ) -> LayoutBox;
}

struct TaffyBridgeTree<'a, S: TaffyChildSolver> {
    solver: &'a mut S,
    container_node: NodeId,
    /// Index 0 is the container itself; 1..=N are direct flow children (with `display: contents` flattened).
    nodes: Vec<NodeId>,
    children_of_root: Vec<TaffyNodeId>,
    styles: Vec<TStyle<String>>,
    calcs: Vec<CalcLinear>,
    unrounded_layouts: Vec<Layout>,
    child_boxes: HashMap<usize, LayoutBox>,
    record_child_boxes: bool,
}

impl<'a, S: TaffyChildSolver> TaffyBridgeTree<'a, S> {
    fn new<M: LayoutTreeModel>(
        model: &'a M,
        solver: &'a mut S,
        container_node: NodeId,
        kind: SubSolverKind,
        record_child_boxes: bool,
    ) -> Self {
        let mut calcs = Vec::new();
        let mut container_taffy_style =
            to_taffy_style(model.layout_style(container_node), &mut calcs);
        container_taffy_style.display = match kind {
            SubSolverKind::TaffyFlex => TDisplay::Flex,
            SubSolverKind::TaffyGrid => TDisplay::Grid,
        };

        let mut nodes = vec![container_node];
        let mut styles = vec![container_taffy_style];
        let mut children_of_root = Vec::new();

        let flow_children = crate::bfc::collect_flow_children(model, container_node);
        for child_id in flow_children {
            // CSS Flexbox §4 & Grid §4: whitespace-only text nodes directly inside flex/grid
            // containers do not generate anonymous flex/grid items.
            if let Some(txt) = model.text_content(child_id)
                && txt.chars().all(|c| c.is_ascii_whitespace())
            {
                continue;
            }
            let idx = nodes.len();
            nodes.push(child_id);
            let child_style = to_taffy_style(model.layout_style(child_id), &mut calcs);
            styles.push(child_style);
            children_of_root.push(TaffyNodeId::from(idx));
        }

        let count = nodes.len();
        Self {
            solver,
            container_node,
            nodes,
            children_of_root,
            styles,
            calcs,
            unrounded_layouts: vec![Layout::new(); count],
            child_boxes: HashMap::new(),
            record_child_boxes,
        }
    }
}

impl<'a, S: TaffyChildSolver> TraversePartialTree for TaffyBridgeTree<'a, S> {
    type ChildIter<'c>
        = core::iter::Copied<core::slice::Iter<'c, TaffyNodeId>>
    where
        Self: 'c;

    fn child_ids(&self, parent_node_id: TaffyNodeId) -> Self::ChildIter<'_> {
        let idx = usize::from(parent_node_id);
        if idx == 0 {
            self.children_of_root.iter().copied()
        } else {
            [].iter().copied()
        }
    }

    fn child_count(&self, parent_node_id: TaffyNodeId) -> usize {
        if usize::from(parent_node_id) == 0 {
            self.children_of_root.len()
        } else {
            0
        }
    }

    fn get_child_id(&self, parent_node_id: TaffyNodeId, child_index: usize) -> TaffyNodeId {
        debug_assert_eq!(usize::from(parent_node_id), 0);
        self.children_of_root[child_index]
    }
}

impl<'a, S: TaffyChildSolver> LayoutPartialTree for TaffyBridgeTree<'a, S> {
    type CoreContainerStyle<'c>
        = &'c TStyle<String>
    where
        Self: 'c;
    type CustomIdent = String;

    fn get_core_container_style(&self, node_id: TaffyNodeId) -> Self::CoreContainerStyle<'_> {
        &self.styles[usize::from(node_id)]
    }

    fn resolve_calc_value(&self, val: CalcHandle, basis: f32) -> f32 {
        let bits = val.to_bits();
        let idx = (bits >> 3).saturating_sub(1) as usize;
        self.calcs.get(idx).map_or(0.0, |c| c.resolve(basis))
    }

    fn set_unrounded_layout(&mut self, node_id: TaffyNodeId, layout: &Layout) {
        let idx = usize::from(node_id);
        if let Some(slot) = self.unrounded_layouts.get_mut(idx) {
            *slot = *layout;
        }
    }

    fn compute_child_layout(&mut self, node_id: TaffyNodeId, inputs: LayoutInput) -> LayoutOutput {
        let idx = usize::from(node_id);
        let dom_node = self.nodes[idx];

        if inputs.run_mode == RunMode::PerformHiddenLayout {
            return LayoutOutput::HIDDEN;
        }

        let perform_layout = self.record_child_boxes && inputs.run_mode == RunMode::PerformLayout;

        let map_avail = |known: Option<f32>, avail: TAvailableSpace| -> AbiAvailableSpace {
            if let Some(k) = known {
                AbiAvailableSpace::Definite(k)
            } else {
                match avail {
                    TAvailableSpace::Definite(v) => AbiAvailableSpace::Definite(v),
                    TAvailableSpace::MinContent => AbiAvailableSpace::MinContent,
                    TAvailableSpace::MaxContent => AbiAvailableSpace::MaxContent,
                }
            }
        };

        let avail = (
            map_avail(inputs.known_dimensions.width, inputs.available_space.width),
            map_avail(
                inputs.known_dimensions.height,
                inputs.available_space.height,
            ),
        );

        let solved = self.solver.solve_child_from_taffy(
            dom_node,
            avail,
            (
                inputs.known_dimensions.width,
                inputs.known_dimensions.height,
            ),
            perform_layout,
        );

        let size = Size {
            width: solved.border_box.size.width,
            height: solved.border_box.size.height,
        };
        let baselines = Baselines::from_first(solved.baseline);
        if perform_layout {
            self.child_boxes.insert(idx, solved);
        }

        LayoutOutput::from_sizes_and_baselines(size, ScrollableOverflow::ZERO, baselines)
    }
}

impl<'a, S: TaffyChildSolver> taffy::LayoutFlexboxContainer for TaffyBridgeTree<'a, S> {
    type FlexboxContainerStyle<'c>
        = &'c TStyle<String>
    where
        Self: 'c;
    type FlexboxItemStyle<'c>
        = &'c TStyle<String>
    where
        Self: 'c;

    fn get_flexbox_container_style(&self, node_id: TaffyNodeId) -> Self::FlexboxContainerStyle<'_> {
        &self.styles[usize::from(node_id)]
    }

    fn get_flexbox_child_style(&self, child_node_id: TaffyNodeId) -> Self::FlexboxItemStyle<'_> {
        &self.styles[usize::from(child_node_id)]
    }
}

impl<'a, S: TaffyChildSolver> taffy::LayoutGridContainer for TaffyBridgeTree<'a, S> {
    type GridContainerStyle<'c>
        = &'c TStyle<String>
    where
        Self: 'c;
    type GridItemStyle<'c>
        = &'c TStyle<String>
    where
        Self: 'c;

    fn get_grid_container_style(&self, node_id: TaffyNodeId) -> Self::GridContainerStyle<'_> {
        &self.styles[usize::from(node_id)]
    }

    fn get_grid_child_style(&self, child_node_id: TaffyNodeId) -> Self::GridItemStyle<'_> {
        &self.styles[usize::from(child_node_id)]
    }
}

/// Runs `taffy::compute_flexbox_layout` or `taffy::compute_grid_layout` for `container_node`
/// and translates the output back into `browser_abi::layout::LayoutBox`.
pub fn solve_taffy_container<M: LayoutTreeModel, S: TaffyChildSolver>(
    model: &M,
    solver: &mut S,
    container_node: NodeId,
    kind: SubSolverKind,
    available: (AbiAvailableSpace, AbiAvailableSpace),
    known_size: (Option<f32>, Option<f32>),
    perform_layout: bool,
) -> LayoutBox {
    let mut bridge = TaffyBridgeTree::new(model, solver, container_node, kind, perform_layout);

    let to_taffy_avail = |a: AbiAvailableSpace| match a {
        AbiAvailableSpace::Definite(v) => TAvailableSpace::Definite(v),
        AbiAvailableSpace::MinContent => TAvailableSpace::MinContent,
        AbiAvailableSpace::MaxContent => TAvailableSpace::MaxContent,
    };

    let parent_w = match available.0 {
        AbiAvailableSpace::Definite(v) => Some(v),
        _ => None,
    };
    let parent_h = match available.1 {
        AbiAvailableSpace::Definite(v) => Some(v),
        _ => None,
    };

    let taffy_input = LayoutInput {
        run_mode: if perform_layout {
            RunMode::PerformLayout
        } else {
            RunMode::ComputeSize
        },
        sizing_mode: SizingMode::InherentSize,
        axis: taffy::RequestedAxis::Both,
        known_dimensions: Size {
            width: known_size.0,
            height: known_size.1,
        },
        known_dimensions_are_definite: Size {
            width: known_size.0.is_some(),
            height: known_size.1.is_some(),
        },
        parent_size: Size {
            width: parent_w,
            height: parent_h,
        },
        available_space: Size {
            width: to_taffy_avail(available.0),
            height: to_taffy_avail(available.1),
        },
        vertical_margins_are_collapsible: Line::FALSE,
    };

    let root_id = TaffyNodeId::from(0usize);
    let output = match kind {
        SubSolverKind::TaffyFlex => compute_flexbox_layout(&mut bridge, root_id, taffy_input),
        SubSolverKind::TaffyGrid => compute_grid_layout(&mut bridge, root_id, taffy_input),
    };

    let style = model.layout_style(container_node);
    let padding = box_edges_from_f32(style.padding);
    let border = box_edges_from_f32(style.border_width);
    let margin = BoxEdges {
        top: crate::types::resolve_lpa_or_zero(style.margin.top, parent_w),
        right: crate::types::resolve_lpa_or_zero(style.margin.right, parent_w),
        bottom: crate::types::resolve_lpa_or_zero(style.margin.bottom, parent_w),
        left: crate::types::resolve_lpa_or_zero(style.margin.left, parent_w),
    };

    let mut children = Vec::new();
    if perform_layout {
        for idx in 1..bridge.nodes.len() {
            let child_node = bridge.nodes[idx];
            let child_style = model.layout_style(child_node);
            if matches!(
                child_style.position,
                PositionMode::Absolute | PositionMode::Fixed
            ) {
                continue;
            }
            let tlayout = bridge.unrounded_layouts[idx];
            let mut cbox = bridge
                .child_boxes
                .remove(&idx)
                .unwrap_or_else(|| LayoutBox {
                    node: child_node,
                    fc_kind: FormattingContextKind::Block,
                    border_box: LayoutRect::default(),
                    padding: box_edges_from_f32(child_style.padding),
                    border: box_edges_from_f32(child_style.border_width),
                    margin: BoxEdges::default(),
                    content_size: LayoutSize::default(),
                    baseline: None,
                    children: Vec::new(),
                });
            cbox.border_box = LayoutRect::new(
                tlayout.location.x,
                tlayout.location.y,
                tlayout.size.width,
                tlayout.size.height,
            );
            cbox.content_size = LayoutSize {
                width: (tlayout.size.width
                    - edges_horizontal_sum(cbox.padding)
                    - edges_horizontal_sum(cbox.border))
                .max(0.0),
                height: (tlayout.size.height
                    - edges_vertical_sum(cbox.padding)
                    - edges_vertical_sum(cbox.border))
                .max(0.0),
            };
            cbox.margin = BoxEdges {
                top: tlayout.margin.top,
                right: tlayout.margin.right,
                bottom: tlayout.margin.bottom,
                left: tlayout.margin.left,
            };
            children.push(cbox);
        }
    }

    let cw =
        (output.size.width - edges_horizontal_sum(padding) - edges_horizontal_sum(border)).max(0.0);
    let ch =
        (output.size.height - edges_vertical_sum(padding) - edges_vertical_sum(border)).max(0.0);

    LayoutBox {
        node: bridge.container_node,
        fc_kind: match kind {
            SubSolverKind::TaffyFlex => FormattingContextKind::Flex,
            SubSolverKind::TaffyGrid => FormattingContextKind::Grid,
        },
        border_box: LayoutRect::new(0.0, 0.0, output.size.width, output.size.height),
        padding,
        border,
        margin,
        content_size: LayoutSize {
            width: cw,
            height: ch,
        },
        baseline: output.baselines.first,
        children,
    }
}

fn push_calc(calcs: &mut Vec<CalcLinear>, calc: CalcLinear) -> CalcHandle {
    let idx = calcs.len();
    calcs.push(calc);
    CalcHandle::from_bits(((idx as u64) + 1) << 3)
}

fn lpa_to_taffy_dim(
    val: LengthPercentageAuto,
    deferred: Option<CalcLinear>,
    calcs: &mut Vec<CalcLinear>,
) -> TDimension {
    if let Some(c) = deferred {
        return TDimension::calc(push_calc(calcs, c));
    }
    match val {
        LengthPercentageAuto::Auto => TDimension::auto(),
        LengthPercentageAuto::Px(px) => TDimension::length(px),
        LengthPercentageAuto::Percent(p) => TDimension::percent(p / 100.0),
    }
}

fn lpa_to_taffy_lpa(
    val: LengthPercentageAuto,
    deferred: Option<CalcLinear>,
    calcs: &mut Vec<CalcLinear>,
) -> TLengthPercentageAuto {
    if let Some(c) = deferred {
        return TLengthPercentageAuto::calc(push_calc(calcs, c));
    }
    match val {
        LengthPercentageAuto::Auto => TLengthPercentageAuto::auto(),
        LengthPercentageAuto::Px(px) => TLengthPercentageAuto::length(px),
        LengthPercentageAuto::Percent(p) => TLengthPercentageAuto::percent(p / 100.0),
    }
}

fn lpa_to_taffy_lp(val: LengthPercentageAuto) -> TLengthPercentage {
    match val {
        LengthPercentageAuto::Auto => TLengthPercentage::length(0.0),
        LengthPercentageAuto::Px(px) => TLengthPercentage::length(px),
        LengthPercentageAuto::Percent(p) => TLengthPercentage::percent(p / 100.0),
    }
}

fn map_align_items(a: AlignItems) -> TAlignItems {
    match a {
        AlignItems::Normal => TAlignItems::NORMAL,
        AlignItems::Stretch => TAlignItems::STRETCH,
        AlignItems::Center => TAlignItems::CENTER,
        AlignItems::Start => TAlignItems::START,
        AlignItems::End => TAlignItems::END,
        AlignItems::FlexStart => TAlignItems::FLEX_START,
        AlignItems::FlexEnd => TAlignItems::FLEX_END,
        AlignItems::SelfStart => TAlignItems::SELF_START,
        AlignItems::SelfEnd => TAlignItems::SELF_END,
        AlignItems::Baseline => TAlignItems::BASELINE,
    }
}

fn map_align_content(a: AlignContent) -> TAlignContent {
    match a {
        AlignContent::Normal => TAlignContent::NORMAL,
        AlignContent::Stretch => TAlignContent::STRETCH,
        AlignContent::Center => TAlignContent::CENTER,
        AlignContent::Start => TAlignContent::START,
        AlignContent::End => TAlignContent::END,
        AlignContent::FlexStart => TAlignContent::FLEX_START,
        AlignContent::FlexEnd => TAlignContent::FLEX_END,
        AlignContent::SpaceBetween => TAlignContent::SPACE_BETWEEN,
        AlignContent::SpaceAround => TAlignContent::SPACE_AROUND,
        AlignContent::SpaceEvenly => TAlignContent::SPACE_EVENLY,
        AlignContent::Baseline => TAlignContent::START,
    }
}

fn map_justify_content(j: JustifyContent) -> TJustifyContent {
    match j {
        JustifyContent::Normal => TJustifyContent::NORMAL,
        JustifyContent::FlexStart => TJustifyContent::FLEX_START,
        JustifyContent::FlexEnd => TJustifyContent::FLEX_END,
        JustifyContent::Center => TJustifyContent::CENTER,
        JustifyContent::SpaceBetween => TJustifyContent::SPACE_BETWEEN,
        JustifyContent::SpaceAround => TJustifyContent::SPACE_AROUND,
        JustifyContent::SpaceEvenly => TJustifyContent::SPACE_EVENLY,
        JustifyContent::Start | JustifyContent::Left => TJustifyContent::START,
        JustifyContent::End | JustifyContent::Right => TJustifyContent::END,
        JustifyContent::Stretch => TJustifyContent::STRETCH,
    }
}

fn map_track_size(t: &GridTrackSize) -> TrackSizingFunction {
    match t {
        GridTrackSize::Px(px) => TrackSizingFunction::from(TLengthPercentage::length(*px)),
        GridTrackSize::Percent(p) => {
            TrackSizingFunction::from(TLengthPercentage::percent(*p / 100.0))
        }
        GridTrackSize::Fr(fr_val) => taffy::style_helpers::fr::<f32, TrackSizingFunction>(*fr_val),
        GridTrackSize::MinContent => TrackSizingFunction::MIN_CONTENT,
        GridTrackSize::MaxContent => TrackSizingFunction::MAX_CONTENT,
        GridTrackSize::Auto => TrackSizingFunction::AUTO,
        GridTrackSize::MinMax(min_t, max_t) => {
            let min_fn = map_min_track(min_t);
            let max_fn = map_max_track(max_t);
            TrackSizingFunction {
                min: min_fn,
                max: max_fn,
            }
        }
        GridTrackSize::FitContentPx(px) => {
            TrackSizingFunction::fit_content(TLengthPercentage::length(*px))
        }
        GridTrackSize::FitContentPercent(p) => {
            TrackSizingFunction::fit_content(TLengthPercentage::percent(*p / 100.0))
        }
    }
}

fn map_min_track(t: &GridTrackSize) -> MinTrackSizingFunction {
    match t {
        GridTrackSize::Px(px) => MinTrackSizingFunction::length(*px),
        GridTrackSize::Percent(p) => MinTrackSizingFunction::percent(*p / 100.0),
        GridTrackSize::MinContent => MinTrackSizingFunction::min_content(),
        GridTrackSize::MaxContent => MinTrackSizingFunction::max_content(),
        _ => MinTrackSizingFunction::auto(),
    }
}

fn map_max_track(t: &GridTrackSize) -> MaxTrackSizingFunction {
    match t {
        GridTrackSize::Px(px) => MaxTrackSizingFunction::length(*px),
        GridTrackSize::Percent(p) => MaxTrackSizingFunction::percent(*p / 100.0),
        GridTrackSize::Fr(fr_val) => MaxTrackSizingFunction::fr(*fr_val),
        GridTrackSize::MinContent => MaxTrackSizingFunction::min_content(),
        GridTrackSize::MaxContent => MaxTrackSizingFunction::max_content(),
        GridTrackSize::FitContentPx(px) => MaxTrackSizingFunction::fit_content_px(*px),
        GridTrackSize::FitContentPercent(p) => {
            MaxTrackSizingFunction::fit_content_percent(*p / 100.0)
        }
        _ => MaxTrackSizingFunction::auto(),
    }
}

fn map_track_list(entries: &[GridTrackEntry]) -> Vec<GridTemplateComponent<String>> {
    entries
        .iter()
        .map(|entry| match entry {
            GridTrackEntry::Single(ts) => GridTemplateComponent::Single(map_track_size(ts)),
            GridTrackEntry::Repeat(count, tracks) => {
                let rep_count = match count {
                    GridRepeatCount::Count(n) => {
                        RepetitionCount::Count((*n).clamp(1, u16::MAX as u32) as u16)
                    }
                    GridRepeatCount::AutoFill => RepetitionCount::AutoFill,
                    GridRepeatCount::AutoFit => RepetitionCount::AutoFit,
                };
                GridTemplateComponent::Repeat(GridTemplateRepetition {
                    count: rep_count,
                    tracks: tracks.iter().map(map_track_size).collect(),
                    line_names: Vec::new(),
                })
            }
        })
        .collect()
}

fn map_grid_line(line: &GridLine) -> TGridPlacement<String> {
    match line {
        GridLine::Auto => TGridPlacement::Auto,
        GridLine::Line(idx, None) => {
            taffy::style_helpers::line((*idx).clamp(i16::MIN as i32, i16::MAX as i32) as i16)
        }
        GridLine::Line(idx, Some(name)) => TGridPlacement::NamedLine(
            name.clone(),
            (*idx).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        ),
        GridLine::Span(n, None) => {
            taffy::style_helpers::span((*n).clamp(1, u16::MAX as i32) as u16)
        }
        GridLine::Span(n, Some(name)) => {
            TGridPlacement::NamedSpan(name.clone(), (*n).clamp(1, u16::MAX as i32) as u16)
        }
        GridLine::Ident(name) => TGridPlacement::NamedLine(name.clone(), 1),
    }
}

fn to_taffy_style(s: &LayoutStyleInput, calcs: &mut Vec<CalcLinear>) -> TStyle<String> {
    let mut out = TStyle::DEFAULT;
    out.display = match s.display {
        DisplayMode::None => TDisplay::None,
        DisplayMode::Grid | DisplayMode::InlineGrid => TDisplay::Grid,
        _ => TDisplay::Flex,
    };
    out.box_sizing = match s.box_sizing {
        BoxSizing::ContentBox => TBoxSizing::ContentBox,
        BoxSizing::BorderBox => TBoxSizing::BorderBox,
    };
    out.direction = match s.direction {
        TextDirection::Ltr => TDirection::Ltr,
        TextDirection::Rtl => TDirection::Rtl,
    };
    let map_overflow = |o: OverflowMode| match o {
        OverflowMode::Visible => TOverflow::Visible,
        OverflowMode::Clip => TOverflow::Clip,
        OverflowMode::Hidden | OverflowMode::Auto => TOverflow::Hidden,
        OverflowMode::Scroll => TOverflow::Scroll,
    };
    out.overflow = Point {
        x: map_overflow(s.overflow_x),
        y: map_overflow(s.overflow_y),
    };
    out.position = match s.position {
        PositionMode::Absolute | PositionMode::Fixed => TPosition::Absolute,
        PositionMode::Relative | PositionMode::Sticky | PositionMode::Static => TPosition::Relative,
    };
    out.inset = Rect {
        left: lpa_to_taffy_lpa(s.inset.left, None, calcs),
        right: lpa_to_taffy_lpa(s.inset.right, None, calcs),
        top: lpa_to_taffy_lpa(s.inset.top, None, calcs),
        bottom: lpa_to_taffy_lpa(s.inset.bottom, None, calcs),
    };
    out.margin = Rect {
        left: lpa_to_taffy_lpa(s.margin.left, None, calcs),
        right: lpa_to_taffy_lpa(s.margin.right, None, calcs),
        top: lpa_to_taffy_lpa(s.margin.top, None, calcs),
        bottom: lpa_to_taffy_lpa(s.margin.bottom, None, calcs),
    };
    out.padding = Rect {
        left: TLengthPercentage::length(s.padding.left),
        right: TLengthPercentage::length(s.padding.right),
        top: TLengthPercentage::length(s.padding.top),
        bottom: TLengthPercentage::length(s.padding.bottom),
    };
    out.border = Rect {
        left: TLengthPercentage::length(s.border_width.left),
        right: TLengthPercentage::length(s.border_width.right),
        top: TLengthPercentage::length(s.border_width.top),
        bottom: TLengthPercentage::length(s.border_width.bottom),
    };
    out.size = Size {
        width: lpa_to_taffy_dim(s.width, s.deferred_width, calcs),
        height: lpa_to_taffy_dim(s.height, s.deferred_height, calcs),
    };
    out.min_size = Size {
        width: lpa_to_taffy_lpa(s.min_width, s.deferred_min_width, calcs),
        height: lpa_to_taffy_lpa(s.min_height, s.deferred_min_height, calcs),
    };
    out.max_size = Size {
        width: lpa_to_taffy_lpa(s.max_width, s.deferred_max_width, calcs),
        height: lpa_to_taffy_lpa(s.max_height, s.deferred_max_height, calcs),
    };

    // Flexbox
    out.flex_direction = match s.flex.direction {
        FlexDirection::Row => TFlexDirection::Row,
        FlexDirection::RowReverse => TFlexDirection::RowReverse,
        FlexDirection::Column => TFlexDirection::Column,
        FlexDirection::ColumnReverse => TFlexDirection::ColumnReverse,
    };
    out.flex_wrap = match s.flex.wrap {
        FlexWrap::Nowrap => TFlexWrap::NoWrap,
        FlexWrap::Wrap => TFlexWrap::Wrap,
        FlexWrap::WrapReverse => TFlexWrap::WrapReverse,
    };
    out.flex_grow = s.flex.grow;
    out.flex_shrink = s.flex.shrink;
    out.flex_basis = if s.flex.basis_is_content {
        TDimension::content()
    } else {
        lpa_to_taffy_dim(s.flex.basis, None, calcs)
    };
    out.justify_content = map_justify_content(s.flex.justify_content);
    out.align_items = map_align_items(s.flex.align_items);
    out.align_self = s
        .flex
        .align_self
        .map(|a| -> TAlignSelf { map_align_items(a) });
    out.align_content = map_align_content(s.flex.align_content);
    out.gap = Size {
        width: s
            .flex
            .column_gap
            .map(lpa_to_taffy_lp)
            .unwrap_or(TLengthPercentage::ZERO),
        height: s
            .flex
            .row_gap
            .map(lpa_to_taffy_lp)
            .unwrap_or(TLengthPercentage::ZERO),
    };

    // Grid
    out.grid_template_columns = map_track_list(&s.grid.template_columns);
    out.grid_template_rows = map_track_list(&s.grid.template_rows);
    out.grid_auto_columns = s.grid.auto_columns.iter().map(map_track_size).collect();
    out.grid_auto_rows = s.grid.auto_rows.iter().map(map_track_size).collect();
    out.grid_auto_flow = match s.grid.auto_flow {
        GridAutoFlow::Row => TGridAutoFlow::Row,
        GridAutoFlow::Column => TGridAutoFlow::Column,
        GridAutoFlow::RowDense => TGridAutoFlow::RowDense,
        GridAutoFlow::ColumnDense => TGridAutoFlow::ColumnDense,
    };
    out.grid_column = Line {
        start: map_grid_line(&s.grid.column_start),
        end: map_grid_line(&s.grid.column_end),
    };
    out.grid_row = Line {
        start: map_grid_line(&s.grid.row_start),
        end: map_grid_line(&s.grid.row_end),
    };

    out
}

#[allow(dead_code)]
fn _unused_helpers_check() {
    let _ = EdgeSizes::<f32>::all(0.0);
}
