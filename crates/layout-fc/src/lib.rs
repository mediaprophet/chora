#![forbid(unsafe_code)]
//! Clean-room root formatting context dispatcher (`BFC`, `IFC`, floats, tables)
//! with delegated `taffy` Flex/Grid sub-solvers and `parley` text measurement.

pub mod bfc;
pub mod ifc;
pub mod table;
pub mod taffy_bridge;
pub mod text;
pub mod types;

use crate::bfc::{BfcChildDispatcher, BfcExclusionSpace, collect_flow_children, layout_bfc};
use crate::ifc::{InlineBoxLayouter, layout_ifc_container, layout_ifc_sequence};
use crate::table::{TableCellDispatcher, layout_table};
use crate::taffy_bridge::{TaffyChildSolver, solve_taffy_container};
use crate::text::TextMeasurer;
use crate::types::{
    AvailableSpace, BoxEdges, DisplayMode, ExclusionSpace, FormattingContext,
    FormattingContextKind, InlineRunPlacement, LayoutBox, LayoutPoint, LayoutRect, LayoutSize,
    LayoutStyleInput, LayoutTreeModel, LengthPercentageAuto, PositionMode, SubSolverKind,
    TextDirection, box_edges_from_f32, edges_horizontal_sum, edges_vertical_sum, resolve_lpa,
    resolve_lpa_or_zero,
};
use browser_abi::dom::NodeId;
use std::collections::HashMap;

/// Clean-room Root Formatting Context dispatcher implementing `browser_abi::layout::FormattingContext`.
///
/// Owns BFC, float `ExclusionSpace`, IFC (`ParleyTextMeasurer` / `DeterministicTestMeasurer`),
/// and basic Table layout, while delegating Flex & Grid sub-solvers to `taffy 0.16.1`.
pub struct RootLayoutDispatcher<'a, M: LayoutTreeModel, T: TextMeasurer> {
    model: &'a M,
    measurer: &'a mut T,
    inline_runs: Vec<InlineRunPlacement>,
    runs_by_container: HashMap<NodeId, Vec<InlineRunPlacement>>,
    record_runs: bool,
}

impl<'a, M: LayoutTreeModel, T: TextMeasurer> RootLayoutDispatcher<'a, M, T> {
    pub fn new(model: &'a M, measurer: &'a mut T) -> Self {
        Self {
            model,
            measurer,
            inline_runs: Vec::new(),
            runs_by_container: HashMap::new(),
            record_runs: true,
        }
    }

    /// All text line runs recorded during the most recent `layout_root` / `layout_*` pass.
    pub fn inline_runs(&self) -> &[InlineRunPlacement] {
        &self.inline_runs
    }

    /// Returns inline text runs belonging to a specific enclosing container `NodeId`
    /// (with coordinates relative to that container's `border_box.origin`).
    pub fn container_inline_runs(&self, container: NodeId) -> &[InlineRunPlacement] {
        self.runs_by_container
            .get(&container)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn record_container_runs(&mut self, container: NodeId, runs: Vec<InlineRunPlacement>) {
        if !self.record_runs || runs.is_empty() {
            return;
        }
        self.inline_runs.extend(runs.iter().cloned());
        self.runs_by_container
            .entry(container)
            .or_default()
            .extend(runs);
    }

    fn dispatch_node(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        exclusions: &mut BfcExclusionSpace,
        is_root: bool,
    ) -> LayoutBox {
        let style = self.model.layout_style(node);
        match style.display {
            DisplayMode::None => LayoutBox {
                node,
                fc_kind: FormattingContextKind::Block,
                border_box: LayoutRect::default(),
                padding: BoxEdges::default(),
                border: BoxEdges::default(),
                margin: BoxEdges::default(),
                content_size: LayoutSize::default(),
                baseline: None,
                children: Vec::new(),
            },
            DisplayMode::Flex | DisplayMode::InlineFlex => {
                self.dispatch_sub_solver(SubSolverKind::TaffyFlex, node, available)
            }
            DisplayMode::Grid | DisplayMode::InlineGrid => {
                self.dispatch_sub_solver(SubSolverKind::TaffyGrid, node, available)
            }
            DisplayMode::Table => self.layout_table(node, available),
            DisplayMode::Inline => self.layout_ifc(node, available, exclusions),
            DisplayMode::Block
            | DisplayMode::InlineBlock
            | DisplayMode::TableRow
            | DisplayMode::TableCell
            | DisplayMode::ListItem
            | DisplayMode::Contents => {
                if is_root {
                    layout_bfc(self.model, self, node, available, exclusions, true)
                } else {
                    layout_bfc(self.model, self, node, available, exclusions, false)
                }
            }
        }
    }

    fn resolve_oof_and_relative(&mut self, root_box: &mut LayoutBox, viewport: LayoutSize) {
        let mut fixed_nodes = Vec::new();
        let mut root_abs_nodes = Vec::new();
        self.process_positioned_subtree(root_box, true, &mut fixed_nodes, &mut root_abs_nodes);

        // Place `position: fixed` and uncaptured `position: absolute` against root/ICB
        let icb_rect = LayoutRect::new(0.0, 0.0, viewport.width, viewport.height);
        for oof_node in root_abs_nodes.into_iter().chain(fixed_nodes) {
            let placed = self.layout_oof_node(oof_node, icb_rect);
            root_box.children.push(placed);
        }
    }

    fn process_positioned_subtree(
        &mut self,
        box_node: &mut LayoutBox,
        is_root: bool,
        fixed_out: &mut Vec<NodeId>,
        bubbled_abs_out: &mut Vec<NodeId>,
    ) {
        let style = self.model.layout_style(box_node.node).clone();
        let is_cb = is_root || style.position != PositionMode::Static;

        // First recurse into already-placed in-flow children
        let mut child_abs = Vec::new();
        for child in &mut box_node.children {
            self.process_positioned_subtree(child, false, fixed_out, &mut child_abs);
        }

        // Also scan DOM flow children of this box for direct `Absolute` / `Fixed` nodes
        // (and flatten through `display: contents`)
        for dom_child in collect_flow_children(self.model, box_node.node) {
            let cs = self.model.layout_style(dom_child);
            match cs.position {
                PositionMode::Fixed => fixed_out.push(dom_child),
                PositionMode::Absolute => child_abs.push(dom_child),
                _ => {}
            }
        }

        if !child_abs.is_empty() {
            if is_cb && !is_root {
                // Padding box relative to `box_node.border_box` origin
                let cb_rect = LayoutRect::new(
                    box_node.border.left,
                    box_node.border.top,
                    (box_node.border_box.size.width - box_node.border.left - box_node.border.right)
                        .max(0.0),
                    (box_node.border_box.size.height
                        - box_node.border.top
                        - box_node.border.bottom)
                        .max(0.0),
                );
                for abs_node in child_abs {
                    let placed = self.layout_oof_node(abs_node, cb_rect);
                    box_node.children.push(placed);
                }
            } else {
                bubbled_abs_out.extend(child_abs);
            }
        }

        // Apply `position: relative` / `position: sticky` (at scroll 0,0) visual offsets
        if matches!(
            style.position,
            PositionMode::Relative | PositionMode::Sticky
        ) {
            let cb_w = box_node.border_box.size.width;
            let cb_h = box_node.border_box.size.height;
            let dx = resolve_relative_axis(
                style.inset.left,
                style.inset.right,
                cb_w,
                style.direction == TextDirection::Rtl,
            );
            let dy = resolve_relative_axis(style.inset.top, style.inset.bottom, cb_h, false);
            box_node.border_box.origin.x += dx;
            box_node.border_box.origin.y += dy;
        }
    }

    fn layout_oof_node(&mut self, node: NodeId, cb_rect: LayoutRect) -> LayoutBox {
        let style = self.model.layout_style(node).clone();
        let padding = box_edges_from_f32(style.padding);
        let border = box_edges_from_f32(style.border_width);
        let pb_w = edges_horizontal_sum(padding) + edges_horizontal_sum(border);
        let pb_h = edges_vertical_sum(padding) + edges_vertical_sum(border);

        let left = resolve_lpa(style.inset.left, None, Some(cb_rect.size.width));
        let right = resolve_lpa(style.inset.right, None, Some(cb_rect.size.width));
        let top = resolve_lpa(style.inset.top, None, Some(cb_rect.size.height));
        let bottom = resolve_lpa(style.inset.bottom, None, Some(cb_rect.size.height));

        let m_left = resolve_lpa_or_zero(style.margin.left, Some(cb_rect.size.width));
        let m_right = resolve_lpa_or_zero(style.margin.right, Some(cb_rect.size.width));
        let m_top = resolve_lpa_or_zero(style.margin.top, Some(cb_rect.size.height));
        let m_bottom = resolve_lpa_or_zero(style.margin.bottom, Some(cb_rect.size.height));

        let spec_w =
            resolve_lpa(style.width, style.deferred_width, Some(cb_rect.size.width)).map(|w| {
                match style.box_sizing {
                    types::BoxSizing::ContentBox => w + pb_w,
                    types::BoxSizing::BorderBox => w.max(pb_w),
                }
            });
        let spec_h = resolve_lpa(
            style.height,
            style.deferred_height,
            Some(cb_rect.size.height),
        )
        .map(|h| match style.box_sizing {
            types::BoxSizing::ContentBox => h + pb_h,
            types::BoxSizing::BorderBox => h.max(pb_h),
        });

        let target_border_w = match (spec_w, left, right) {
            (Some(w), _, _) => Some(w),
            (None, Some(l), Some(r)) => {
                Some((cb_rect.size.width - l - r - m_left - m_right).max(pb_w))
            }
            _ => None,
        };
        let target_border_h = match (spec_h, top, bottom) {
            (Some(h), _, _) => Some(h),
            (None, Some(t), Some(b)) => {
                Some((cb_rect.size.height - t - b - m_top - m_bottom).max(pb_h))
            }
            _ => None,
        };

        let avail_w = target_border_w
            .map(AvailableSpace::Definite)
            .unwrap_or(AvailableSpace::Definite(cb_rect.size.width));
        let avail_h = target_border_h
            .map(AvailableSpace::Definite)
            .unwrap_or(AvailableSpace::MaxContent);

        let mut local_excl = BfcExclusionSpace::new();
        let mut lbox = self.dispatch_node(node, (avail_w, avail_h), &mut local_excl, true);

        if let Some(w) = target_border_w {
            lbox.border_box.size.width = w;
            lbox.content_size.width = (w - pb_w).max(0.0);
        }
        if let Some(h) = target_border_h {
            lbox.border_box.size.height = h;
            lbox.content_size.height = (h - pb_h).max(0.0);
        }

        let box_w = lbox.border_box.size.width;
        let box_h = lbox.border_box.size.height;

        let x = match (left, right) {
            (Some(l), Some(r))
                if matches!(style.margin.left, LengthPercentageAuto::Auto)
                    && matches!(style.margin.right, LengthPercentageAuto::Auto) =>
            {
                let rem = (cb_rect.size.width - l - r - box_w).max(0.0);
                cb_rect.origin.x + l + rem * 0.5
            }
            (Some(l), _) => cb_rect.origin.x + l + m_left,
            (None, Some(r)) => cb_rect.origin.x + cb_rect.size.width - r - m_right - box_w,
            (None, None) => cb_rect.origin.x + m_left,
        };

        let y = match (top, bottom) {
            (Some(t), Some(b))
                if matches!(style.margin.top, LengthPercentageAuto::Auto)
                    && matches!(style.margin.bottom, LengthPercentageAuto::Auto) =>
            {
                let rem = (cb_rect.size.height - t - b - box_h).max(0.0);
                cb_rect.origin.y + t + rem * 0.5
            }
            (Some(t), _) => cb_rect.origin.y + t + m_top,
            (None, Some(b)) => cb_rect.origin.y + cb_rect.size.height - b - m_bottom - box_h,
            (None, None) => cb_rect.origin.y + m_top,
        };

        lbox.border_box.origin = LayoutPoint { x, y };
        lbox.fc_kind = FormattingContextKind::Positioned;

        // Recursively resolve any positioned descendants inside this OOF box
        let mut dummy_fixed = Vec::new();
        let mut dummy_abs = Vec::new();
        self.process_positioned_subtree(&mut lbox, false, &mut dummy_fixed, &mut dummy_abs);
        lbox
    }
}

fn resolve_relative_axis(
    start: LengthPercentageAuto,
    end: LengthPercentageAuto,
    basis: f32,
    prefer_end: bool,
) -> f32 {
    let s = resolve_lpa(start, None, Some(basis));
    let e = resolve_lpa(end, None, Some(basis));
    if prefer_end {
        if let Some(ev) = e {
            return -ev;
        }
        if let Some(sv) = s {
            return sv;
        }
    } else {
        if let Some(sv) = s {
            return sv;
        }
        if let Some(ev) = e {
            return -ev;
        }
    }
    0.0
}

impl<'a, M: LayoutTreeModel, T: TextMeasurer> BfcChildDispatcher
    for RootLayoutDispatcher<'a, M, T>
{
    fn layout_child(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        exclusions: &mut BfcExclusionSpace,
    ) -> LayoutBox {
        self.dispatch_node(node, available, exclusions, false)
    }

    fn layout_inline_sequence(
        &mut self,
        parent: NodeId,
        inline_nodes: &[NodeId],
        containing_width: f32,
        start_y: f32,
        exclusions: &BfcExclusionSpace,
    ) -> Option<(LayoutSize, Option<f32>, Vec<LayoutBox>)> {
        let parent_style = self.model.layout_style(parent).clone();
        let off_x = parent_style.padding.left + parent_style.border_width.left;
        let off_y = parent_style.padding.top + parent_style.border_width.top;

        struct InlineBridge<'b, 'a, M: LayoutTreeModel, T: TextMeasurer> {
            disp: &'b mut RootLayoutDispatcher<'a, M, T>,
        }
        impl<'b, 'a, M: LayoutTreeModel, T: TextMeasurer> InlineBoxLayouter for InlineBridge<'b, 'a, M, T> {
            fn layout_inline_atomic(&mut self, node: NodeId, available_width: f32) -> LayoutBox {
                let mut local_excl = BfcExclusionSpace::new();
                self.disp.dispatch_node(
                    node,
                    (
                        AvailableSpace::Definite(available_width),
                        AvailableSpace::MaxContent,
                    ),
                    &mut local_excl,
                    true,
                )
            }
        }

        // Split out the borrows cleanly so `measurer` and `self` don't alias
        let model = self.model;
        let record = self.record_runs;
        let mut temp_runs;
        let (size, first_baseline, child_boxes) = {
            // Lay out inline boxes first using `RootLayoutDispatcher`, then run IFC with `measurer`
            let mut bridge = InlineBridge { disp: self };
            // Wait: `InlineBridge` holds `&mut self`, so we measure using a short-lived helper
            let mut inline_boxes_map: HashMap<NodeId, LayoutBox> = HashMap::new();
            collect_inline_atomic_boxes(
                model,
                inline_nodes,
                available_width_or_zero(containing_width),
                &mut bridge,
                &mut inline_boxes_map,
            );

            struct CachedInlineBoxLayouter {
                boxes: HashMap<NodeId, LayoutBox>,
            }
            impl InlineBoxLayouter for CachedInlineBoxLayouter {
                fn layout_inline_atomic(
                    &mut self,
                    node: NodeId,
                    _available_width: f32,
                ) -> LayoutBox {
                    self.boxes.remove(&node).unwrap_or_else(|| LayoutBox {
                        node,
                        fc_kind: FormattingContextKind::Block,
                        border_box: LayoutRect::default(),
                        padding: BoxEdges::default(),
                        border: BoxEdges::default(),
                        margin: BoxEdges::default(),
                        content_size: LayoutSize::default(),
                        baseline: None,
                        children: Vec::new(),
                    })
                }
            }

            let mut cached = CachedInlineBoxLayouter {
                boxes: inline_boxes_map,
            };
            let res = layout_ifc_sequence(
                model,
                self.measurer,
                &mut cached,
                &parent_style.text,
                inline_nodes,
                containing_width,
                start_y,
                exclusions,
            );
            temp_runs = res.inline_runs;
            (res.size, res.first_baseline, res.child_boxes)
        };

        if record {
            for r in &mut temp_runs {
                r.origin.x += off_x;
                r.origin.y += off_y;
            }
            self.record_container_runs(parent, temp_runs);
        }

        if size.width == 0.0 && size.height == 0.0 && child_boxes.is_empty() {
            None
        } else {
            Some((size, first_baseline, child_boxes))
        }
    }
}

fn available_width_or_zero(w: f32) -> f32 {
    if w.is_finite() { w.max(0.0) } else { 0.0 }
}

fn collect_inline_atomic_boxes<M: LayoutTreeModel, B: InlineBoxLayouter>(
    model: &M,
    nodes: &[NodeId],
    avail_w: f32,
    layouter: &mut B,
    out: &mut HashMap<NodeId, LayoutBox>,
) {
    for &n in nodes {
        if model.text_content(n).is_some() {
            continue;
        }
        let st = model.layout_style(n);
        if st.display == DisplayMode::None
            || matches!(st.position, PositionMode::Absolute | PositionMode::Fixed)
        {
            continue;
        }
        if matches!(
            st.display,
            DisplayMode::InlineBlock | DisplayMode::InlineFlex | DisplayMode::InlineGrid
        ) || model.intrinsic_replaced_size(n).is_some()
        {
            let b = layouter.layout_inline_atomic(n, avail_w);
            out.insert(n, b);
        } else {
            collect_inline_atomic_boxes(model, model.children(n), avail_w, layouter, out);
        }
    }
}

impl<'a, M: LayoutTreeModel, T: TextMeasurer> TaffyChildSolver for RootLayoutDispatcher<'a, M, T> {
    fn solve_child_from_taffy(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        known_size: (Option<f32>, Option<f32>),
        perform_layout: bool,
    ) -> LayoutBox {
        let prev_record = self.record_runs;
        self.record_runs = prev_record && perform_layout;
        let style = self.model.layout_style(node);
        let mut lbox = match style.display {
            DisplayMode::Flex | DisplayMode::InlineFlex => solve_taffy_container(
                self.model,
                self,
                node,
                SubSolverKind::TaffyFlex,
                available,
                known_size,
                perform_layout,
            ),
            DisplayMode::Grid | DisplayMode::InlineGrid => solve_taffy_container(
                self.model,
                self,
                node,
                SubSolverKind::TaffyGrid,
                available,
                known_size,
                perform_layout,
            ),
            DisplayMode::Table => layout_table(self.model, self, node, available, perform_layout),
            _ => {
                let mut local_excl = BfcExclusionSpace::new();
                self.dispatch_node(node, available, &mut local_excl, true)
            }
        };
        if let Some(kw) = known_size.0 {
            let pb_w = edges_horizontal_sum(lbox.padding) + edges_horizontal_sum(lbox.border);
            lbox.border_box.size.width = kw;
            lbox.content_size.width = (kw - pb_w).max(0.0);
        }
        if let Some(kh) = known_size.1 {
            let pb_h = edges_vertical_sum(lbox.padding) + edges_vertical_sum(lbox.border);
            lbox.border_box.size.height = kh;
            lbox.content_size.height = (kh - pb_h).max(0.0);
        }
        self.record_runs = prev_record;
        lbox
    }
}

impl<'a, M: LayoutTreeModel, T: TextMeasurer> TableCellDispatcher
    for RootLayoutDispatcher<'a, M, T>
{
    fn layout_table_cell(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        perform_layout: bool,
    ) -> LayoutBox {
        let prev_record = self.record_runs;
        self.record_runs = prev_record && perform_layout;
        let mut local_excl = BfcExclusionSpace::new();
        let lbox = layout_bfc(self.model, self, node, available, &mut local_excl, true);
        self.record_runs = prev_record;
        lbox
    }
}

impl<'a, M: LayoutTreeModel, T: TextMeasurer> FormattingContext for RootLayoutDispatcher<'a, M, T> {
    fn layout_root(&mut self, root: NodeId, viewport: LayoutSize) -> LayoutBox {
        self.inline_runs.clear();
        self.runs_by_container.clear();
        self.record_runs = true;

        let mut root_excl = BfcExclusionSpace::new();
        let mut root_box = self.dispatch_node(
            root,
            (
                AvailableSpace::Definite(viewport.width),
                AvailableSpace::Definite(viewport.height),
            ),
            &mut root_excl,
            true,
        );
        self.resolve_oof_and_relative(&mut root_box, viewport);
        root_box
    }

    fn layout_bfc(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        exclusions: &mut dyn ExclusionSpace,
    ) -> LayoutBox {
        let mut local_excl = BfcExclusionSpace::new();
        // Seed local_excl with any existing band snapshot if needed
        let _ = exclusions.snapshot_len();
        layout_bfc(self.model, self, node, available, &mut local_excl, false)
    }

    fn layout_ifc(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        exclusions: &dyn ExclusionSpace,
    ) -> LayoutBox {
        let children = self.model.children(node);
        let model = self.model;
        let avail_w = match available.0 {
            AvailableSpace::Definite(w) => w,
            _ => 0.0,
        };
        let mut atomic_boxes = HashMap::new();
        {
            struct AtomicBridge<'b, 'a, M: LayoutTreeModel, T: TextMeasurer> {
                disp: &'b mut RootLayoutDispatcher<'a, M, T>,
            }
            impl<'b, 'a, M: LayoutTreeModel, T: TextMeasurer> InlineBoxLayouter for AtomicBridge<'b, 'a, M, T> {
                fn layout_inline_atomic(
                    &mut self,
                    node: NodeId,
                    available_width: f32,
                ) -> LayoutBox {
                    let mut excl = BfcExclusionSpace::new();
                    self.disp.dispatch_node(
                        node,
                        (
                            AvailableSpace::Definite(available_width),
                            AvailableSpace::MaxContent,
                        ),
                        &mut excl,
                        true,
                    )
                }
            }
            let mut ab = AtomicBridge { disp: self };
            collect_inline_atomic_boxes(model, children, avail_w, &mut ab, &mut atomic_boxes);
        }

        struct CachedBoxes(HashMap<NodeId, LayoutBox>);
        impl InlineBoxLayouter for CachedBoxes {
            fn layout_inline_atomic(&mut self, node: NodeId, _available_width: f32) -> LayoutBox {
                self.0.remove(&node).unwrap_or_else(|| LayoutBox {
                    node,
                    fc_kind: FormattingContextKind::Block,
                    border_box: LayoutRect::default(),
                    padding: BoxEdges::default(),
                    border: BoxEdges::default(),
                    margin: BoxEdges::default(),
                    content_size: LayoutSize::default(),
                    baseline: None,
                    children: Vec::new(),
                })
            }
        }
        let mut cached = CachedBoxes(atomic_boxes);
        let (lbox, runs) = layout_ifc_container(
            self.model,
            self.measurer,
            &mut cached,
            node,
            available,
            exclusions,
        );
        self.record_container_runs(node, runs);
        lbox
    }

    fn layout_table(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
    ) -> LayoutBox {
        layout_table(self.model, self, node, available, self.record_runs)
    }

    fn dispatch_sub_solver(
        &mut self,
        kind: SubSolverKind,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
    ) -> LayoutBox {
        let style = self.model.layout_style(node);
        let is_outer_block = matches!(style.display, DisplayMode::Flex | DisplayMode::Grid)
            && style.float == types::FloatMode::None
            && !matches!(style.position, PositionMode::Absolute | PositionMode::Fixed);

        let known_w = if is_outer_block {
            if let AvailableSpace::Definite(avail_w) = available.0 {
                let padding = box_edges_from_f32(style.padding);
                let border = box_edges_from_f32(style.border_width);
                let constraints = bfc::resolve_box_sizing_constraints(
                    style,
                    padding,
                    border,
                    Some(avail_w),
                    None,
                );
                if constraints.width.is_none() {
                    let (cw, _, _) =
                        bfc::resolve_block_horizontal_geometry(style, &constraints, avail_w, None);
                    Some(cw + edges_horizontal_sum(padding) + edges_horizontal_sum(border))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        solve_taffy_container(
            self.model,
            self,
            node,
            kind,
            available,
            (known_w, None),
            self.record_runs,
        )
    }
}

#[allow(dead_code)]
fn _keep_style_input_in_scope(_: &LayoutStyleInput) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::DeterministicTestMeasurer;
    use crate::types::{
        CalcLinear, EdgeSizes, FlexDirection, GridTrackEntry, GridTrackSize, JustifyContent,
        LayoutStyleInput, LengthPercentageAuto,
    };

    struct MockDomTree {
        children: HashMap<NodeId, Vec<NodeId>>,
        styles: HashMap<NodeId, LayoutStyleInput>,
        texts: HashMap<NodeId, String>,
        default_style: LayoutStyleInput,
    }

    impl MockDomTree {
        fn new() -> Self {
            Self {
                children: HashMap::new(),
                styles: HashMap::new(),
                texts: HashMap::new(),
                default_style: LayoutStyleInput::default(),
            }
        }
    }

    impl LayoutTreeModel for MockDomTree {
        fn children(&self, node: NodeId) -> &[NodeId] {
            self.children.get(&node).map(Vec::as_slice).unwrap_or(&[])
        }

        fn layout_style(&self, node: NodeId) -> &LayoutStyleInput {
            self.styles.get(&node).unwrap_or(&self.default_style)
        }

        fn text_content(&self, node: NodeId) -> Option<&str> {
            self.texts.get(&node).map(String::as_str)
        }

        fn intrinsic_replaced_size(&self, _node: NodeId) -> Option<LayoutSize> {
            None
        }
    }

    #[test]
    fn flex_grid_and_nested_flex_in_bfc_in_grid() {
        let mut tree = MockDomTree::new();
        let grid = NodeId(1);
        let bfc_cell = NodeId(2);
        let inner_flex = NodeId(3);
        let flex_a = NodeId(4);
        let flex_b = NodeId(5);
        let grid_side = NodeId(6);

        tree.children.insert(grid, vec![bfc_cell, grid_side]);
        tree.children.insert(bfc_cell, vec![inner_flex]);
        tree.children.insert(inner_flex, vec![flex_a, flex_b]);

        let mut s_grid = LayoutStyleInput {
            display: DisplayMode::Grid,
            width: LengthPercentageAuto::Px(600.0),
            ..Default::default()
        };
        s_grid.grid.template_columns = vec![
            GridTrackEntry::Single(GridTrackSize::Fr(2.0)),
            GridTrackEntry::Single(GridTrackSize::Fr(1.0)),
        ];
        tree.styles.insert(grid, s_grid);

        let s_bfc = LayoutStyleInput::default();
        tree.styles.insert(bfc_cell, s_bfc);

        let mut s_flex = LayoutStyleInput {
            display: DisplayMode::Flex,
            ..Default::default()
        };
        s_flex.flex.direction = FlexDirection::Row;
        s_flex.flex.justify_content = JustifyContent::SpaceBetween;
        tree.styles.insert(inner_flex, s_flex);

        let s_fa = LayoutStyleInput {
            width: LengthPercentageAuto::Px(100.0),
            height: LengthPercentageAuto::Px(50.0),
            ..Default::default()
        };
        tree.styles.insert(flex_a, s_fa);

        let mut s_fb = LayoutStyleInput {
            height: LengthPercentageAuto::Px(50.0),
            ..Default::default()
        };
        s_fb.flex.grow = 1.0;
        tree.styles.insert(flex_b, s_fb);

        let s_side = LayoutStyleInput {
            height: LengthPercentageAuto::Px(80.0),
            ..Default::default()
        };
        tree.styles.insert(grid_side, s_side);

        let mut measurer = DeterministicTestMeasurer::new();
        let mut disp = RootLayoutDispatcher::new(&tree, &mut measurer);
        let root_box = disp.layout_root(
            grid,
            LayoutSize {
                width: 800.0,
                height: 600.0,
            },
        );

        assert_eq!(root_box.fc_kind, FormattingContextKind::Grid);
        assert_eq!(root_box.children.len(), 2);
        // Column 1 is 400px, Column 2 is 200px
        assert_eq!(root_box.children[0].border_box.size.width, 400.0);
        assert_eq!(root_box.children[1].border_box.origin.x, 400.0);
        assert_eq!(root_box.children[1].border_box.size.width, 200.0);

        let flex_box = &root_box.children[0].children[0];
        assert_eq!(flex_box.fc_kind, FormattingContextKind::Flex);
        assert_eq!(flex_box.children[0].border_box.size.width, 100.0);
        assert_eq!(flex_box.children[1].border_box.size.width, 300.0);
    }

    #[test]
    fn table_and_calc_and_oof_positioning() {
        let mut tree = MockDomTree::new();
        let root = NodeId(1);
        let table = NodeId(2);
        let row = NodeId(3);
        let cell1 = NodeId(4);
        let cell2 = NodeId(5);
        let abs_box = NodeId(6);
        let rel_box = NodeId(7);
        let fixed_box = NodeId(8);
        let text1 = NodeId(9);
        let text2 = NodeId(10);

        tree.children
            .insert(root, vec![table, rel_box, abs_box, fixed_box]);
        tree.children.insert(table, vec![row]);
        tree.children.insert(row, vec![cell1, cell2]);
        tree.children.insert(cell1, vec![text1]);
        tree.children.insert(cell2, vec![text2]);
        tree.texts.insert(text1, "Key".to_string());
        tree.texts.insert(text2, "Value".to_string());

        let s_root = LayoutStyleInput {
            position: PositionMode::Relative,
            padding: EdgeSizes::all(10.0),
            ..Default::default()
        };
        tree.styles.insert(root, s_root);

        let s_tbl = LayoutStyleInput {
            display: DisplayMode::Table,
            deferred_width: Some(CalcLinear::new(-20.0, 50.0)), // 50% of 580 - 20 = 270
            ..Default::default()
        };
        tree.styles.insert(table, s_tbl);

        let s_row = LayoutStyleInput {
            display: DisplayMode::TableRow,
            ..Default::default()
        };
        tree.styles.insert(row, s_row);

        let s_cell = LayoutStyleInput {
            display: DisplayMode::TableCell,
            padding: EdgeSizes::all(4.0),
            ..Default::default()
        };
        tree.styles.insert(cell1, s_cell.clone());
        tree.styles.insert(cell2, s_cell);

        let s_rel = LayoutStyleInput {
            position: PositionMode::Relative,
            height: LengthPercentageAuto::Px(30.0),
            inset: EdgeSizes {
                left: LengthPercentageAuto::Px(12.0),
                top: LengthPercentageAuto::Px(5.0),
                ..EdgeSizes::all(LengthPercentageAuto::Auto)
            },
            ..Default::default()
        };
        tree.styles.insert(rel_box, s_rel);

        let s_abs = LayoutStyleInput {
            position: PositionMode::Absolute,
            width: LengthPercentageAuto::Px(50.0),
            height: LengthPercentageAuto::Px(40.0),
            inset: EdgeSizes {
                right: LengthPercentageAuto::Px(10.0),
                bottom: LengthPercentageAuto::Px(10.0),
                ..EdgeSizes::all(LengthPercentageAuto::Auto)
            },
            ..Default::default()
        };
        tree.styles.insert(abs_box, s_abs);

        let s_fixed = LayoutStyleInput {
            position: PositionMode::Fixed,
            width: LengthPercentageAuto::Px(100.0),
            height: LengthPercentageAuto::Px(25.0),
            inset: EdgeSizes {
                left: LengthPercentageAuto::Px(0.0),
                top: LengthPercentageAuto::Px(0.0),
                ..EdgeSizes::all(LengthPercentageAuto::Auto)
            },
            ..Default::default()
        };
        tree.styles.insert(fixed_box, s_fixed);

        let mut measurer = DeterministicTestMeasurer::new();
        let mut disp = RootLayoutDispatcher::new(&tree, &mut measurer);
        let root_box = disp.layout_root(
            root,
            LayoutSize {
                width: 600.0,
                height: 400.0,
            },
        );

        let tbl_box = root_box
            .children
            .iter()
            .find(|b| b.node == table)
            .expect("table box");
        assert_eq!(tbl_box.fc_kind, FormattingContextKind::Table);
        assert!((tbl_box.border_box.size.width - 270.0).abs() < 0.01);

        let rel = root_box
            .children
            .iter()
            .find(|b| b.node == rel_box)
            .expect("rel box");
        // x = root_padding(10) + rel.left(12) = 22
        assert_eq!(rel.border_box.origin.x, 22.0);

        let fixed = root_box
            .children
            .iter()
            .find(|b| b.node == fixed_box)
            .expect("fixed box");
        assert_eq!(fixed.border_box, LayoutRect::new(0.0, 0.0, 100.0, 25.0));

        let abs = root_box
            .children
            .iter()
            .find(|b| b.node == abs_box)
            .expect("abs box");
        // Positioned against viewport/ICB 600x400: x = 600 - 10 - 50 = 540
        assert_eq!(abs.border_box.origin.x, 540.0);
        assert!(!disp.inline_runs().is_empty());
    }
}
