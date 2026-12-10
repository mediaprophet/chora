//! Extended FormattingContext dispatcher (`10A-6`) orchestrating:
//! - `MultiLevelExclusionSpace` (`exclusion.rs`)
//! - Extended IFC (`ifc_ext.rs`: block-in-inline, inline floats, BiDi UAX #9, Kinsoku, Liang hyphens, vertical-align)
//! - CSS Writing Modes (`writing_modes.rs`: `horizontal-tb`, `vertical-rl`, `vertical-lr`)
//! - CSS 2.2 §17 Table solver (`table_ext.rs`)
//! - MathML 2D layout (`math.rs`)
//! - Delegated Flexbox/Grid via `layout_fc::taffy_bridge::solve_taffy_container`
//! - `position: absolute`/`fixed`/`relative`/`sticky` (`apply_sticky_offsets`)
//! - CSS 2.2 Appendix E 7-layer `build_display_list_css2` (`stacking.rs`).

use crate::exclusion::MultiLevelExclusionSpace;
use crate::ifc_ext::{
    FlowSegment, IfcExtCallbacks, InlineSourceItem, layout_ifc_ext_at,
    split_block_in_inline_segments,
};
use crate::math::layout_math_element;
use crate::stacking::build_display_list_css2;
use crate::style_ext::{ExtendedStyleMap, resolved_style_to_layout};
use crate::table_ext::{TableExtCallbacks, layout_table_ext};
use crate::types::{ExtendedLayoutOutput, ExtendedRunPlacement, MathDrawPrimitive};
use crate::writing_modes::{
    LogicalSize, is_vertical, logical_rect_to_physical, logical_to_physical_size,
    physical_to_logical_edges, physical_to_logical_size,
};
use browser_abi::dom::NodeId;
use browser_abi::layout::{
    AvailableSpace, BoxEdges, ExclusionSpace, FormattingContext, FormattingContextKind, LayoutBox,
    LayoutPoint, LayoutRect, LayoutSize, SubSolverKind,
};
use browser_abi::style::{
    ClearMode, DisplayMode, EdgeSizes, FloatMode, LengthPercentageAuto, OverflowMode, PositionMode,
    RgbaColor, TextDirection, WritingMode,
};
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind};
use layout_fc::bfc::{
    MarginCollapseState, collect_flow_children, resolve_block_horizontal_geometry,
    resolve_box_sizing_constraints,
};
use layout_fc::taffy_bridge::{TaffyChildSolver, solve_taffy_container};
use layout_fc::text::TextMeasurer;
use layout_fc::types::{
    LayoutStyleInput, LayoutTreeModel, box_edges_from_f32, edges_horizontal_sum,
    edges_vertical_sum, resolve_lpa, resolve_lpa_or_zero,
};
use std::collections::{BTreeMap, HashMap};

/// DOM-backed [`LayoutTreeModel`] applying `ExtendedStyleMap` HTML presentational hints
/// (`dir`, `<table border>`, `<table cellpadding>`).
pub struct DomExtendedModel<'a> {
    tree: &'a DocumentTree,
    styles_map: HashMap<NodeId, LayoutStyleInput>,
    colors_map: HashMap<NodeId, RgbaColor>,
    default_style: LayoutStyleInput,
}

impl<'a> DomExtendedModel<'a> {
    pub fn new(
        tree: &'a DocumentTree,
        styles: &'a DocumentStyleHost,
        ext: &'a ExtendedStyleMap,
    ) -> Self {
        let mut styles_map = HashMap::new();
        let mut colors_map = HashMap::new();
        let default_style = LayoutStyleInput::default();

        if let Some(root_el) = tree.document_element() {
            // Stack holds (node_id, active_table_border_px, active_table_cellpadding_px)
            let mut stack: Vec<(NodeId, Option<f32>, Option<f32>)> = vec![(root_el, None, None)];
            while let Some((nid, tbl_border, tbl_cellpad)) = stack.pop() {
                if let Some(node) = tree.node(nid) {
                    match &node.kind {
                        NodeKind::Element(el) => {
                            let mut input = styles
                                .resolved_style(nid)
                                .map(resolved_style_to_layout)
                                .unwrap_or_else(|| default_style.clone());
                            let color = styles
                                .resolved_style(nid)
                                .map_or(RgbaColor::BLACK, |s| s.base.color);
                            colors_map.insert(nid, color);

                            let props = ext.props_ref(nid);
                            if let Some(dir) = props.dir_attr
                                && styles
                                    .resolved_style(nid)
                                    .is_none_or(|s| s.base.direction == TextDirection::Ltr)
                            {
                                input.direction = dir;
                                input.text.direction = dir;
                            }

                            let tag = el.tag_name.to_ascii_lowercase();
                            let next_tbl_b = if tag == "table" {
                                if let Some(b) = props.border_attr_px
                                    && b > 0.0
                                {
                                    if input.border_width == EdgeSizes::all(0.0) {
                                        input.border_width = EdgeSizes::all(b);
                                    }
                                    Some(1.0)
                                } else {
                                    None
                                }
                            } else {
                                tbl_border
                            };

                            let next_tbl_cp = if tag == "table" {
                                props.cellpadding_attr_px.or(tbl_cellpad)
                            } else {
                                tbl_cellpad
                            };

                            if matches!(tag.as_str(), "td" | "th") {
                                if let Some(b) = tbl_border
                                    && input.border_width == EdgeSizes::all(0.0)
                                {
                                    input.border_width = EdgeSizes::all(b);
                                }
                                if let Some(cp) = tbl_cellpad
                                    && input.padding == EdgeSizes::all(0.0)
                                {
                                    input.padding = EdgeSizes::all(cp);
                                }
                            }

                            if ext.is_flow_root(nid) {
                                input.display = DisplayMode::Block;
                            } else if ext.is_inline_table(nid) {
                                input.display = DisplayMode::Table;
                            }

                            // CSS 2.2 §9.7: blockify display for floats and absolute/fixed positioned boxes
                            if input.float != FloatMode::None
                                || matches!(
                                    input.position,
                                    PositionMode::Absolute | PositionMode::Fixed
                                )
                            {
                                input.display = match input.display {
                                    DisplayMode::Inline
                                    | DisplayMode::InlineBlock
                                    | DisplayMode::ListItem => DisplayMode::Block,
                                    DisplayMode::InlineFlex => DisplayMode::Flex,
                                    DisplayMode::InlineGrid => DisplayMode::Grid,
                                    other => other,
                                };
                            }
                            if input.text.font_size_px <= 0.0
                                && (input.text.line_height_px - 19.2).abs() < 0.01
                            {
                                input.text.line_height_px = 0.0;
                            }

                            styles_map.insert(nid, input);
                            for &cid in tree.children(nid) {
                                stack.push((cid, next_tbl_b, next_tbl_cp));
                            }
                        }
                        NodeKind::Text(_) => {
                            let parent_id = tree.parent(nid);
                            let parent_text = parent_id
                                .and_then(|pid| styles.resolved_style(pid))
                                .map(|s| resolved_style_to_layout(s).text)
                                .unwrap_or_default();
                            let parent_color = parent_id
                                .and_then(|pid| styles.resolved_style(pid))
                                .map_or(RgbaColor::BLACK, |s| s.base.color);
                            colors_map.insert(nid, parent_color);
                            styles_map.insert(
                                nid,
                                LayoutStyleInput {
                                    display: DisplayMode::Inline,
                                    text: parent_text,
                                    ..LayoutStyleInput::default()
                                },
                            );
                        }
                        NodeKind::Document | NodeKind::Doctype { .. } | NodeKind::Comment(_) => {
                            styles_map.insert(
                                nid,
                                LayoutStyleInput {
                                    display: DisplayMode::None,
                                    ..LayoutStyleInput::default()
                                },
                            );
                        }
                    }
                }
            }
        }
        Self {
            tree,
            styles_map,
            colors_map,
            default_style,
        }
    }

    pub fn node_color(&self, node: NodeId) -> RgbaColor {
        self.colors_map
            .get(&node)
            .copied()
            .unwrap_or(RgbaColor::BLACK)
    }
}

impl<'a> LayoutTreeModel for DomExtendedModel<'a> {
    fn children(&self, node: NodeId) -> &[NodeId] {
        self.tree.children(node)
    }

    fn layout_style(&self, node: NodeId) -> &LayoutStyleInput {
        self.styles_map.get(&node).unwrap_or(&self.default_style)
    }

    fn text_content(&self, node: NodeId) -> Option<&str> {
        self.tree.text_content(node)
    }

    fn intrinsic_replaced_size(&self, node: NodeId) -> Option<LayoutSize> {
        let dom_node = self.tree.node(node)?;
        let NodeKind::Element(el) = &dom_node.kind else {
            return None;
        };
        let tag = el.tag_name.to_ascii_lowercase();
        if !matches!(tag.as_str(), "img" | "canvas" | "svg" | "video" | "iframe") {
            return None;
        }
        let parse_dim = |name: &str| -> Option<f32> {
            el.attrs
                .iter()
                .find(|a| a.local_name.eq_ignore_ascii_case(name))
                .and_then(|a| a.value.trim().trim_end_matches("px").parse::<f32>().ok())
        };
        Some(LayoutSize {
            width: parse_dim("width").unwrap_or(300.0),
            height: parse_dim("height").unwrap_or(150.0),
        })
    }
}

/// Extended layout dispatcher implementing [`browser_abi::layout::FormattingContext`].
///
/// Delegates Flex & Grid sub-trees to `layout_fc::taffy_bridge::solve_taffy_container`.
pub struct ExtendedLayoutDispatcher<'a, M: LayoutTreeModel, T: TextMeasurer> {
    model: &'a M,
    measurer: &'a mut T,
    ext: &'a ExtendedStyleMap,
    colors: Option<&'a HashMap<NodeId, RgbaColor>>,
    runs_by_container: BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    math_items: Vec<(NodeId, LayoutRect, Vec<MathDrawPrimitive>)>,
    static_positions: HashMap<NodeId, LayoutPoint>,
    record_runs: bool,
}

impl<'a, M: LayoutTreeModel, T: TextMeasurer> ExtendedLayoutDispatcher<'a, M, T> {
    pub fn new(model: &'a M, measurer: &'a mut T, ext: &'a ExtendedStyleMap) -> Self {
        Self {
            model,
            measurer,
            ext,
            colors: None,
            runs_by_container: BTreeMap::new(),
            math_items: Vec::new(),
            static_positions: HashMap::new(),
            record_runs: true,
        }
    }

    fn with_colors(
        model: &'a M,
        measurer: &'a mut T,
        ext: &'a ExtendedStyleMap,
        colors: &'a HashMap<NodeId, RgbaColor>,
    ) -> Self {
        Self {
            model,
            measurer,
            ext,
            colors: Some(colors),
            runs_by_container: BTreeMap::new(),
            math_items: Vec::new(),
            static_positions: HashMap::new(),
            record_runs: true,
        }
    }

    pub fn runs_by_container(&self) -> &BTreeMap<NodeId, Vec<ExtendedRunPlacement>> {
        &self.runs_by_container
    }

    pub fn math_items(&self) -> &[(NodeId, LayoutRect, Vec<MathDrawPrimitive>)] {
        &self.math_items
    }

    fn node_color(&self, node: NodeId) -> RgbaColor {
        self.colors
            .and_then(|m| m.get(&node).copied())
            .unwrap_or(RgbaColor::BLACK)
    }

    fn record_container_runs(&mut self, container: NodeId, runs: Vec<ExtendedRunPlacement>) {
        if !self.record_runs || runs.is_empty() {
            return;
        }
        self.runs_by_container
            .entry(container)
            .or_default()
            .extend(runs);
    }

    fn dispatch_node(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        exclusions: &mut MultiLevelExclusionSpace,
        bfc_offset: LayoutPoint,
        is_root: bool,
    ) -> LayoutBox {
        let props = self.ext.props_ref(node);
        if props.is_math_root
            && let Some(ast) = self.ext.math_ast(node)
        {
            let style = self.model.layout_style(node);
            let font_size = style.text.font_size_px.max(8.0);
            let color = self.node_color(node);
            let mbox = layout_math_element(ast, font_size, color, self.measurer);
            let padding = box_edges_from_f32(style.padding);
            let border = box_edges_from_f32(style.border_width);
            let margin = BoxEdges {
                top: resolve_lpa_or_zero(style.margin.top, None),
                right: resolve_lpa_or_zero(style.margin.right, None),
                bottom: resolve_lpa_or_zero(style.margin.bottom, None),
                left: resolve_lpa_or_zero(style.margin.left, None),
            };
            let bw = mbox.size.width + edges_horizontal_sum(padding) + edges_horizontal_sum(border);
            let bh = mbox.size.height + edges_vertical_sum(padding) + edges_vertical_sum(border);
            let rect = LayoutRect::new(0.0, 0.0, bw, bh);
            if self.record_runs {
                let off_x = padding.left + border.left;
                let off_y = padding.top + border.top;
                let mut prims = mbox.primitives;
                for p in &mut prims {
                    match p {
                        MathDrawPrimitive::Text { origin, .. } => {
                            origin.x += off_x;
                            origin.y += off_y;
                        }
                        MathDrawPrimitive::Line { start, end, .. } => {
                            start.x += off_x;
                            start.y += off_y;
                            end.x += off_x;
                            end.y += off_y;
                        }
                        MathDrawPrimitive::Rect { rect: r, .. } => {
                            r.origin.x += off_x;
                            r.origin.y += off_y;
                        }
                    }
                }
                self.math_items.push((node, rect, prims));
            }
            return LayoutBox {
                node,
                fc_kind: FormattingContextKind::Inline,
                border_box: rect,
                padding,
                border,
                margin,
                content_size: mbox.size,
                baseline: Some(padding.top + border.top + mbox.ascent),
                children: Vec::new(),
            };
        }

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
                self.layout_bfc_ext(node, available, exclusions, bfc_offset, is_root)
            }
        }
    }

    fn establishes_new_bfc(style: &LayoutStyleInput, is_root: bool, is_flow_root: bool) -> bool {
        is_root
            || is_flow_root
            || style.float != FloatMode::None
            || matches!(
                style.display,
                DisplayMode::InlineBlock
                    | DisplayMode::Flex
                    | DisplayMode::InlineFlex
                    | DisplayMode::Grid
                    | DisplayMode::InlineGrid
                    | DisplayMode::Table
                    | DisplayMode::TableCell
            )
            || matches!(style.position, PositionMode::Absolute | PositionMode::Fixed)
            || matches!(
                style.overflow_x,
                OverflowMode::Hidden | OverflowMode::Scroll | OverflowMode::Auto
            )
            || matches!(
                style.overflow_y,
                OverflowMode::Hidden | OverflowMode::Scroll | OverflowMode::Auto
            )
    }

    fn layout_bfc_ext(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        parent_exclusions: &mut MultiLevelExclusionSpace,
        parent_bfc_offset: LayoutPoint,
        is_root: bool,
    ) -> LayoutBox {
        let style = self.model.layout_style(node).clone();
        let padding = box_edges_from_f32(style.padding);
        let border = box_edges_from_f32(style.border_width);

        let avail_w_opt = match available.0 {
            AvailableSpace::Definite(w) => Some(w),
            AvailableSpace::MinContent | AvailableSpace::MaxContent => None,
        };
        let avail_h_opt = match available.1 {
            AvailableSpace::Definite(h) => Some(h),
            AvailableSpace::MinContent | AvailableSpace::MaxContent => None,
        };

        let constraints =
            resolve_box_sizing_constraints(&style, padding, border, avail_w_opt, avail_h_opt);
        let intrinsic_replaced = self.model.intrinsic_replaced_size(node);
        let containing_w = avail_w_opt.unwrap_or(0.0);

        let is_shrink_to_fit = style.float != FloatMode::None
            || matches!(
                style.display,
                DisplayMode::InlineBlock | DisplayMode::InlineFlex | DisplayMode::InlineGrid
            );

        let (content_w, margin_left, margin_right) = if is_shrink_to_fit {
            let w = constraints
                .width
                .or_else(|| intrinsic_replaced.map(|s| s.width))
                .unwrap_or_else(|| {
                    let pb_w = edges_horizontal_sum(padding) + edges_horizontal_sum(border);
                    (containing_w - pb_w).max(0.0)
                });
            (
                constraints.clamp_content_width(w),
                resolve_lpa_or_zero(style.margin.left, avail_w_opt),
                resolve_lpa_or_zero(style.margin.right, avail_w_opt),
            )
        } else if avail_w_opt.is_some() {
            resolve_block_horizontal_geometry(
                &style,
                &constraints,
                containing_w,
                intrinsic_replaced.map(|s| s.width),
            )
        } else {
            let w = constraints
                .width
                .or_else(|| intrinsic_replaced.map(|s| s.width))
                .unwrap_or(0.0);
            (
                constraints.clamp_content_width(w),
                resolve_lpa_or_zero(style.margin.left, avail_w_opt),
                resolve_lpa_or_zero(style.margin.right, avail_w_opt),
            )
        };

        let margin = BoxEdges {
            top: resolve_lpa_or_zero(style.margin.top, avail_w_opt),
            right: margin_right,
            bottom: resolve_lpa_or_zero(style.margin.bottom, avail_w_opt),
            left: margin_left,
        };

        let flow_children = collect_flow_children(self.model, node);
        if flow_children.is_empty()
            && let Some(replaced) = intrinsic_replaced
        {
            let final_cw =
                constraints.clamp_content_width(constraints.width.unwrap_or(replaced.width));
            let final_ch =
                constraints.clamp_content_height(constraints.height.unwrap_or(replaced.height));
            let bw = final_cw + edges_horizontal_sum(padding) + edges_horizontal_sum(border);
            let bh = final_ch + edges_vertical_sum(padding) + edges_vertical_sum(border);
            return LayoutBox {
                node,
                fc_kind: FormattingContextKind::Block,
                border_box: LayoutRect::new(0.0, 0.0, bw, bh),
                padding,
                border,
                margin,
                content_size: LayoutSize {
                    width: final_cw,
                    height: final_ch,
                },
                baseline: Some(bh),
                children: Vec::new(),
            };
        }

        let new_bfc = Self::establishes_new_bfc(&style, is_root, self.ext.is_flow_root(node));
        let mut local_exclusions = MultiLevelExclusionSpace::new();
        let (active_exclusions, bfc_offset) = if new_bfc {
            (&mut local_exclusions, LayoutPoint::default())
        } else {
            (parent_exclusions, parent_bfc_offset)
        };

        let content_origin_x = padding.left + border.left;
        let content_origin_y = padding.top + border.top;
        let my_content_bfc_offset = LayoutPoint {
            x: bfc_offset.x + content_origin_x,
            y: bfc_offset.y + content_origin_y,
        };

        // Vertical writing mode block progression (`vertical-rl` / `vertical-lr`)
        if is_vertical(style.writing_mode) {
            return self.layout_vertical_bfc(
                node,
                &style,
                &flow_children,
                padding,
                border,
                margin,
                constraints,
                content_w,
                avail_h_opt,
                active_exclusions,
            );
        }

        // Horizontal-tb flow with CSS 2.2 §9.2.1.1 block-in-inline splitting & inline floats
        let segments = split_block_in_inline_segments(
            self.model,
            self.ext,
            &|nid| self.node_color(nid),
            &flow_children,
            &style.text,
        );

        let child_avail_w = if is_shrink_to_fit && constraints.width.is_none() {
            AvailableSpace::MaxContent
        } else if avail_w_opt.is_some() || constraints.width.is_some() {
            AvailableSpace::Definite(content_w)
        } else {
            available.0
        };
        let child_avail_h = constraints
            .height
            .map(|h| AvailableSpace::Definite(constraints.clamp_content_height(h)))
            .or_else(|| {
                if is_root && style.position != PositionMode::Static {
                    avail_h_opt.map(AvailableSpace::Definite)
                } else {
                    None
                }
            })
            .unwrap_or(AvailableSpace::MaxContent);

        let mut cursor_y = 0.0_f32;
        let mut pending_margin = MarginCollapseState::ZERO;
        let mut laid_out_children = Vec::new();
        let mut first_baseline: Option<f32> = None;
        let mut last_baseline: Option<f32> = None;
        let mut max_inline_w = 0.0_f32;

        for seg in segments {
            match seg {
                FlowSegment::Inline(items) => {
                    let start_y = cursor_y + pending_margin.resolve();
                    let res = self.run_ifc_items(
                        &items,
                        &style.text,
                        self.ext.props_ref(node),
                        content_w,
                        start_y,
                        my_content_bfc_offset,
                        style.writing_mode,
                        active_exclusions,
                    );
                    max_inline_w = max_inline_w.max(res.size.width);

                    for mut fbox in res.float_boxes {
                        fbox.border_box.origin.x += content_origin_x;
                        fbox.border_box.origin.y += content_origin_y;
                        laid_out_children.push(fbox);
                    }
                    for (aid, pt) in res.static_positions {
                        self.static_positions.insert(
                            aid,
                            LayoutPoint {
                                x: content_origin_x + pt.x,
                                y: content_origin_y + pt.y,
                            },
                        );
                    }
                    if res.size.height > 0.0 || !res.runs.is_empty() || !res.child_boxes.is_empty()
                    {
                        cursor_y = start_y;
                        pending_margin.reset();
                        if let Some(b) = res.first_baseline {
                            let abs_b = content_origin_y + cursor_y + b;
                            if first_baseline.is_none() {
                                first_baseline = Some(abs_b);
                            }
                            last_baseline = Some(abs_b);
                        }
                        for mut ibox in res.child_boxes {
                            ibox.border_box.origin.x += content_origin_x;
                            ibox.border_box.origin.y += content_origin_y;
                            laid_out_children.push(ibox);
                        }
                        let mut shifted_runs = res.runs;
                        for r in &mut shifted_runs {
                            r.origin.x += content_origin_x;
                            r.origin.y += content_origin_y;
                            r.baseline_y += content_origin_y;
                        }
                        self.record_container_runs(node, shifted_runs);
                        cursor_y += res.size.height;
                    }
                }
                FlowSegment::Block {
                    node: child_id,
                    inline_ancestors,
                } => {
                    let child_style = self.model.layout_style(child_id).clone();
                    if child_style.position == PositionMode::Absolute {
                        let static_y = cursor_y + pending_margin.resolve();
                        self.static_positions.insert(
                            child_id,
                            LayoutPoint {
                                x: content_origin_x,
                                y: content_origin_y + static_y,
                            },
                        );
                        continue;
                    }
                    let resolved_clear = MultiLevelExclusionSpace::resolve_clear_mode(
                        child_style.clear,
                        style.direction,
                        style.writing_mode,
                    );
                    let cleared_y = (active_exclusions
                        .clear_y(resolved_clear, cursor_y + my_content_bfc_offset.y)
                        - my_content_bfc_offset.y)
                        .max(cursor_y);

                    let child_margin_top = resolve_lpa_or_zero(child_style.margin.top, avail_w_opt);
                    let child_margin_left =
                        resolve_lpa_or_zero(child_style.margin.left, avail_w_opt);

                    // Compute tentative origin of this child in BFC coordinates BEFORE laying out
                    // non-BFC children so any floats inside `child_id` use the true BFC `y`!
                    pending_margin.push(child_margin_top);
                    let tentative_collapsed_top = pending_margin.resolve();
                    let tentative_y = if cleared_y > cursor_y {
                        cleared_y.max(cursor_y + tentative_collapsed_top)
                    } else {
                        cursor_y + tentative_collapsed_top
                    };
                    let child_bfc_offset = LayoutPoint {
                        x: my_content_bfc_offset.x + child_margin_left,
                        y: my_content_bfc_offset.y + tentative_y,
                    };

                    let mut child_box = self.dispatch_node(
                        child_id,
                        (child_avail_w, child_avail_h),
                        active_exclusions,
                        child_bfc_offset,
                        false,
                    );
                    max_inline_w = max_inline_w.max(
                        child_box.border_box.size.width
                            + child_box.margin.left
                            + child_box.margin.right,
                    );

                    // BFC-avoiding-floats placement (CSS 2.2 §9.5)
                    let child_establishes_bfc = Self::establishes_new_bfc(
                        &child_style,
                        false,
                        self.ext.is_flow_root(child_id),
                    );
                    let is_empty_self_collapsing = child_box.border_box.size.height == 0.0
                        && edges_vertical_sum(child_box.padding) == 0.0
                        && edges_vertical_sum(child_box.border) == 0.0
                        && child_box.children.is_empty();

                    let collapsed_top = tentative_collapsed_top;

                    if child_establishes_bfc && active_exclusions.snapshot_len() > 0 {
                        let base_y =
                            my_content_bfc_offset.y + cleared_y.max(cursor_y + collapsed_top);
                        let is_auto_width = matches!(child_style.width, LengthPercentageAuto::Auto)
                            && child_style.float == FloatMode::None;
                        let needed_w = if is_auto_width {
                            0.0
                        } else {
                            child_box.border_box.size.width
                                + child_box.margin.left
                                + child_box.margin.right
                        };
                        let (bx, by, bw) = active_exclusions.place_bfc_avoiding_floats_in_sub_band(
                            base_y,
                            needed_w,
                            child_box.border_box.size.height,
                            my_content_bfc_offset.x,
                            content_w,
                            child_style.clear,
                            style.direction,
                            style.writing_mode,
                        );
                        if is_auto_width && bw < content_w - 0.01 {
                            child_box = self.dispatch_node(
                                child_id,
                                (AvailableSpace::Definite(bw), child_avail_h),
                                active_exclusions,
                                LayoutPoint { x: bx, y: by },
                                false,
                            );
                        }
                        cursor_y = by - my_content_bfc_offset.y;
                        pending_margin.reset();
                        child_box.border_box.origin = LayoutPoint {
                            x: content_origin_x
                                + (bx - my_content_bfc_offset.x)
                                + child_box.margin.left,
                            y: content_origin_y + cursor_y,
                        };
                    } else {
                        if cleared_y > cursor_y {
                            cursor_y = cleared_y.max(cursor_y + collapsed_top);
                            pending_margin.reset();
                        } else if !is_empty_self_collapsing {
                            cursor_y += collapsed_top;
                            pending_margin.reset();
                        }
                        child_box.border_box.origin = LayoutPoint {
                            x: content_origin_x + child_box.margin.left,
                            y: content_origin_y + cursor_y,
                        };
                    }

                    if let Some(cb) = child_box.baseline {
                        let abs_b = child_box.border_box.origin.y + cb;
                        if first_baseline.is_none() {
                            first_baseline = Some(abs_b);
                        }
                        last_baseline = Some(abs_b);
                    }

                    if !is_empty_self_collapsing {
                        cursor_y += child_box.border_box.size.height;
                    }
                    pending_margin.push(child_box.margin.bottom);

                    // Wrap block-in-inline descendants with any stacking-context inline ancestors
                    // (e.g., `<span style="opacity: 0.5"><div>...</div></span>`).
                    for &anc in inline_ancestors.iter().rev() {
                        let anc_st = self.model.layout_style(anc);
                        let anc_ext = self.ext.props_ref(anc);
                        if anc_st.opacity < 0.999
                            || anc_st.z_index.is_some()
                            || anc_ext.isolation_isolate
                            || anc_ext.has_backdrop_filter
                        {
                            let outer_rect = child_box.border_box;
                            child_box.border_box.origin = LayoutPoint::default();
                            child_box = LayoutBox {
                                node: anc,
                                fc_kind: FormattingContextKind::Inline,
                                border_box: outer_rect,
                                padding: BoxEdges::default(),
                                border: BoxEdges::default(),
                                margin: BoxEdges::default(),
                                content_size: outer_rect.size,
                                baseline: child_box.baseline,
                                children: vec![child_box],
                            };
                        }
                    }

                    laid_out_children.push(child_box);
                }
            }
        }

        let trailing_margin = pending_margin.resolve();
        let flow_content_height = (cursor_y + trailing_margin).max(0.0);
        let auto_content_height = if new_bfc {
            flow_content_height.max(active_exclusions.max_float_bottom())
        } else {
            flow_content_height
        };

        let final_cw = if (avail_w_opt.is_none() || is_shrink_to_fit) && constraints.width.is_none()
        {
            let stf = if avail_w_opt.is_some() {
                max_inline_w.min(content_w)
            } else {
                max_inline_w
            };
            constraints.clamp_content_width(stf)
        } else {
            constraints.clamp_content_width(content_w)
        };
        let final_ch =
            constraints.clamp_content_height(constraints.height.unwrap_or(auto_content_height));
        let border_w = final_cw + edges_horizontal_sum(padding) + edges_horizontal_sum(border);
        let border_h = final_ch + edges_vertical_sum(padding) + edges_vertical_sum(border);
        let non_visible_overflow = !matches!(style.overflow_x, OverflowMode::Visible)
            || !matches!(style.overflow_y, OverflowMode::Visible);
        let baseline = if style.display != DisplayMode::TableCell && non_visible_overflow {
            Some(border_h + margin.bottom)
        } else if style.display == DisplayMode::InlineBlock {
            last_baseline
        } else {
            first_baseline
        };

        LayoutBox {
            node,
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(0.0, 0.0, border_w, border_h),
            padding,
            border,
            margin,
            content_size: LayoutSize {
                width: final_cw,
                height: final_ch,
            },
            baseline,
            children: laid_out_children,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_vertical_bfc(
        &mut self,
        node: NodeId,
        style: &LayoutStyleInput,
        flow_children: &[NodeId],
        padding: BoxEdges,
        border: BoxEdges,
        margin: BoxEdges,
        constraints: layout_fc::bfc::ResolvedBoxConstraints,
        phys_content_w: f32,
        avail_h_opt: Option<f32>,
        exclusions: &mut MultiLevelExclusionSpace,
    ) -> LayoutBox {
        let mode = style.writing_mode;
        let dir = style.direction;
        let content_h = constraints.clamp_content_height(
            constraints
                .height
                .unwrap_or_else(|| avail_h_opt.unwrap_or(400.0)),
        );
        let inline_avail = AvailableSpace::Definite(content_h);

        let mut block_cursor = 0.0_f32;
        let mut child_records: Vec<(LayoutBox, f32, f32, LogicalSize)> = Vec::new();

        for &child_id in flow_children {
            let cs = self.model.layout_style(child_id).clone();
            if matches!(cs.position, PositionMode::Absolute | PositionMode::Fixed) {
                continue;
            }
            let cbox = self.dispatch_node(
                child_id,
                (AvailableSpace::MaxContent, inline_avail),
                exclusions,
                LayoutPoint::default(),
                false,
            );
            let c_log_size = physical_to_logical_size(cbox.border_box.size, mode);
            let c_log_margin = physical_to_logical_edges(cbox.margin, mode, dir);
            block_cursor += c_log_margin.block_start;
            let b_off = block_cursor;
            block_cursor += c_log_size.block_size + c_log_margin.block_end;
            child_records.push((cbox, c_log_margin.inline_start, b_off, c_log_size));
        }

        let total_block_size = constraints.width.unwrap_or(block_cursor).max(0.0);
        let final_phys = logical_to_physical_size(
            LogicalSize {
                inline_size: content_h,
                block_size: total_block_size,
            },
            mode,
        );
        let final_cw = constraints.clamp_content_width(
            constraints.width.unwrap_or(
                final_phys
                    .width
                    .max(phys_content_w * 0.0 + final_phys.width),
            ),
        );
        let final_ch = constraints.clamp_content_height(final_phys.height);
        let container_content_size = LayoutSize {
            width: final_cw,
            height: final_ch,
        };
        let off_x = padding.left + border.left;
        let off_y = padding.top + border.top;

        let mut laid_children = Vec::with_capacity(child_records.len());
        for (mut cbox, i_off, b_off, log_sz) in child_records {
            let phys_rect =
                logical_rect_to_physical(i_off, b_off, log_sz, container_content_size, mode, dir);
            cbox.border_box.origin = LayoutPoint {
                x: off_x + phys_rect.origin.x,
                y: off_y + phys_rect.origin.y,
            };
            laid_children.push(cbox);
        }

        LayoutBox {
            node,
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(
                0.0,
                0.0,
                final_cw + edges_horizontal_sum(padding) + edges_horizontal_sum(border),
                final_ch + edges_vertical_sum(padding) + edges_vertical_sum(border),
            ),
            padding,
            border,
            margin,
            content_size: container_content_size,
            baseline: None,
            children: laid_children,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ifc_items(
        &mut self,
        items: &[InlineSourceItem],
        container_text: &layout_fc::types::TextLayoutStyle,
        container_ext: &crate::types::ExtendedNodeProps,
        containing_width: f32,
        start_y: f32,
        bfc_offset: LayoutPoint,
        writing_mode: WritingMode,
        exclusions: &mut MultiLevelExclusionSpace,
    ) -> crate::ifc_ext::ExtendedIfcResult {
        // Pre-layout inline atomic boxes & inline floats without holding double `&mut self`
        let mut atomic_boxes: HashMap<NodeId, LayoutBox> = HashMap::new();
        let mut float_boxes: HashMap<NodeId, (LayoutBox, FloatMode, ClearMode)> = HashMap::new();

        for item in items {
            match item {
                InlineSourceItem::AtomicBox { node, .. } => {
                    let mut local_excl = MultiLevelExclusionSpace::new();
                    let b = self.dispatch_node(
                        *node,
                        (
                            AvailableSpace::Definite(containing_width),
                            AvailableSpace::MaxContent,
                        ),
                        &mut local_excl,
                        LayoutPoint::default(),
                        true,
                    );
                    atomic_boxes.insert(*node, b);
                }
                InlineSourceItem::Float(fid) => {
                    let st = self.model.layout_style(*fid);
                    let f_side = st.float;
                    let f_clear = st.clear;
                    let mut local_excl = MultiLevelExclusionSpace::new();
                    let b = self.dispatch_node(
                        *fid,
                        (
                            AvailableSpace::Definite(containing_width),
                            AvailableSpace::MaxContent,
                        ),
                        &mut local_excl,
                        LayoutPoint::default(),
                        true,
                    );
                    float_boxes.insert(*fid, (b, f_side, f_clear));
                }
                _ => {}
            }
        }

        struct CachedCallbacks {
            atomics: HashMap<NodeId, LayoutBox>,
            floats: HashMap<NodeId, (LayoutBox, FloatMode, ClearMode)>,
        }
        impl IfcExtCallbacks for CachedCallbacks {
            fn layout_inline_atomic(&mut self, node: NodeId, _avail: f32) -> LayoutBox {
                self.atomics
                    .remove(&node)
                    .unwrap_or_else(|| empty_box(node))
            }
            fn layout_inline_float(&mut self, node: NodeId, _avail: f32) -> LayoutBox {
                self.floats
                    .get(&node)
                    .map(|v| v.0.clone())
                    .unwrap_or_else(|| empty_box(node))
            }
            fn float_side_and_clear(&self, node: NodeId) -> (FloatMode, ClearMode) {
                self.floats
                    .get(&node)
                    .map_or((FloatMode::Left, ClearMode::None), |v| (v.1, v.2))
            }
        }

        let mut cb = CachedCallbacks {
            atomics: atomic_boxes,
            floats: float_boxes,
        };
        layout_ifc_ext_at(
            items,
            container_text,
            container_ext,
            containing_width,
            start_y,
            bfc_offset,
            writing_mode,
            exclusions,
            self.measurer,
            &mut cb,
        )
    }

    fn resolve_oof_and_relative(&mut self, root_box: &mut LayoutBox, viewport: LayoutSize) {
        let mut fixed_nodes = Vec::new();
        let mut root_abs_nodes = Vec::new();
        self.process_positioned_subtree(root_box, true, &mut fixed_nodes, &mut root_abs_nodes);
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

        let mut child_abs = Vec::new();
        for child in &mut box_node.children {
            self.process_positioned_subtree(child, false, fixed_out, &mut child_abs);
        }

        // Shift static positions recorded inside `box_node` into `box_node`'s padding-box coords
        // and scan DOM children (including inside `display: inline` / `contents`) for OOF nodes.
        self.collect_oof_in_flow_children(box_node.node, fixed_out, &mut child_abs);

        if !child_abs.is_empty() {
            if is_cb && !is_root {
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
                for &abs_id in &child_abs {
                    if let Some(pt) = self.static_positions.get_mut(&abs_id) {
                        pt.x += box_node.border_box.origin.x;
                        pt.y += box_node.border_box.origin.y;
                    }
                }
                bubbled_abs_out.extend(child_abs);
            }
        }

        if style.position == PositionMode::Relative {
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

        let constraints = resolve_box_sizing_constraints(
            &style,
            padding,
            border,
            Some(cb_rect.size.width),
            Some(cb_rect.size.height),
        );

        let spec_w =
            resolve_lpa(style.width, style.deferred_width, Some(cb_rect.size.width)).map(|w| {
                match style.box_sizing {
                    browser_abi::style::BoxSizing::ContentBox => w + pb_w,
                    browser_abi::style::BoxSizing::BorderBox => w.max(pb_w),
                }
            });
        let spec_h = resolve_lpa(
            style.height,
            style.deferred_height,
            Some(cb_rect.size.height),
        )
        .map(|h| match style.box_sizing {
            browser_abi::style::BoxSizing::ContentBox => h + pb_h,
            browser_abi::style::BoxSizing::BorderBox => h.max(pb_h),
        });

        let target_border_w = match (spec_w, left, right) {
            (Some(w), _, _) => Some(constraints.clamp_content_width((w - pb_w).max(0.0)) + pb_w),
            (None, Some(l), Some(r)) => {
                let cw = ((cb_rect.size.width - l - r - m_left - m_right) - pb_w).max(0.0);
                Some(constraints.clamp_content_width(cw) + pb_w)
            }
            _ => None,
        };
        let target_border_h = match (spec_h, top, bottom) {
            (Some(h), _, _) => Some(constraints.clamp_content_height((h - pb_h).max(0.0)) + pb_h),
            (None, Some(t), Some(b)) => {
                let ch = ((cb_rect.size.height - t - b - m_top - m_bottom) - pb_h).max(0.0);
                Some(constraints.clamp_content_height(ch) + pb_h)
            }
            _ => None,
        };

        let avail_w = target_border_w
            .map(|bw| AvailableSpace::Definite((bw - pb_w).max(0.0)))
            .unwrap_or(AvailableSpace::Definite(cb_rect.size.width));
        let avail_h = target_border_h
            .map(|bh| AvailableSpace::Definite((bh - pb_h).max(0.0)))
            .unwrap_or(AvailableSpace::MaxContent);

        let mut local_excl = MultiLevelExclusionSpace::new();
        let mut lbox = self.dispatch_node(
            node,
            (avail_w, avail_h),
            &mut local_excl,
            LayoutPoint::default(),
            true,
        );

        let final_cw = target_border_w
            .map(|w| (w - pb_w).max(0.0))
            .unwrap_or_else(|| constraints.clamp_content_width(lbox.content_size.width));
        let final_ch = target_border_h
            .map(|h| (h - pb_h).max(0.0))
            .unwrap_or_else(|| constraints.clamp_content_height(lbox.content_size.height));
        lbox.content_size.width = final_cw;
        lbox.content_size.height = final_ch;
        lbox.border_box.size.width = final_cw + pb_w;
        lbox.border_box.size.height = final_ch + pb_h;

        let box_w = lbox.border_box.size.width;
        let box_h = lbox.border_box.size.height;

        let static_pos = self
            .static_positions
            .get(&node)
            .copied()
            .unwrap_or_default();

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
            (None, None) => static_pos.x + m_left,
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
            (None, None) => static_pos.y + m_top,
        };

        lbox.border_box.origin = LayoutPoint { x, y };
        lbox.fc_kind = FormattingContextKind::Positioned;

        let mut dummy_fixed = Vec::new();
        let mut dummy_abs = Vec::new();
        self.process_positioned_subtree(&mut lbox, false, &mut dummy_fixed, &mut dummy_abs);
        lbox
    }

    fn collect_oof_in_flow_children(
        &self,
        parent: NodeId,
        fixed_out: &mut Vec<NodeId>,
        abs_out: &mut Vec<NodeId>,
    ) {
        for &cid in self.model.children(parent) {
            let cs = self.model.layout_style(cid);
            if cs.display == DisplayMode::None {
                continue;
            }
            match cs.position {
                PositionMode::Fixed => fixed_out.push(cid),
                PositionMode::Absolute => abs_out.push(cid),
                _ => {
                    if matches!(cs.display, DisplayMode::Inline | DisplayMode::Contents) {
                        self.collect_oof_in_flow_children(cid, fixed_out, abs_out);
                    }
                }
            }
        }
    }
}

fn empty_box(node: NodeId) -> LayoutBox {
    LayoutBox {
        node,
        fc_kind: FormattingContextKind::Block,
        border_box: LayoutRect::default(),
        padding: BoxEdges::default(),
        border: BoxEdges::default(),
        margin: BoxEdges::default(),
        content_size: LayoutSize::default(),
        baseline: None,
        children: Vec::new(),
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

impl<'a, M: LayoutTreeModel, T: TextMeasurer> TaffyChildSolver
    for ExtendedLayoutDispatcher<'a, M, T>
{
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
            DisplayMode::Table => self.layout_table(node, available),
            _ => {
                let mut local_excl = MultiLevelExclusionSpace::new();
                self.dispatch_node(
                    node,
                    available,
                    &mut local_excl,
                    LayoutPoint::default(),
                    true,
                )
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

impl<'a, M: LayoutTreeModel, T: TextMeasurer> TableExtCallbacks
    for ExtendedLayoutDispatcher<'a, M, T>
{
    fn layout_table_cell_ext(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        perform_layout: bool,
    ) -> LayoutBox {
        let prev_record = self.record_runs;
        self.record_runs = prev_record && perform_layout;
        let mut local_excl = MultiLevelExclusionSpace::new();
        let lbox = self.layout_bfc_ext(
            node,
            available,
            &mut local_excl,
            LayoutPoint::default(),
            true,
        );
        self.record_runs = prev_record;
        lbox
    }

    fn layout_table_caption(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        perform_layout: bool,
    ) -> LayoutBox {
        let prev_record = self.record_runs;
        self.record_runs = prev_record && perform_layout;
        let mut local_excl = MultiLevelExclusionSpace::new();
        let lbox = self.layout_bfc_ext(
            node,
            available,
            &mut local_excl,
            LayoutPoint::default(),
            true,
        );
        self.record_runs = prev_record;
        lbox
    }

    fn shift_cell_runs(&mut self, cell_node: NodeId, dy: f32) {
        if let Some(runs) = self.runs_by_container.get_mut(&cell_node) {
            for r in runs {
                r.origin.y += dy;
                r.baseline_y += dy;
            }
        }
    }
}

impl<'a, M: LayoutTreeModel, T: TextMeasurer> FormattingContext
    for ExtendedLayoutDispatcher<'a, M, T>
{
    fn layout_root(&mut self, root: NodeId, viewport: LayoutSize) -> LayoutBox {
        self.runs_by_container.clear();
        self.math_items.clear();
        self.static_positions.clear();
        self.record_runs = true;

        let mut root_excl = MultiLevelExclusionSpace::new();
        let mut root_box = self.dispatch_node(
            root,
            (
                AvailableSpace::Definite(viewport.width),
                AvailableSpace::Definite(viewport.height),
            ),
            &mut root_excl,
            LayoutPoint::default(),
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
        let mut local_excl = MultiLevelExclusionSpace::new();
        let _ = exclusions.snapshot_len();
        self.layout_bfc_ext(
            node,
            available,
            &mut local_excl,
            LayoutPoint::default(),
            false,
        )
    }

    fn layout_ifc(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        _exclusions: &dyn ExclusionSpace,
    ) -> LayoutBox {
        let style = self.model.layout_style(node).clone();
        let padding = box_edges_from_f32(style.padding);
        let border = box_edges_from_f32(style.border_width);
        let avail_w = match available.0 {
            AvailableSpace::Definite(w) => {
                (w - edges_horizontal_sum(padding) - edges_horizontal_sum(border)).max(0.0)
            }
            AvailableSpace::MinContent => 0.0,
            AvailableSpace::MaxContent => f32::MAX / 4.0,
        };
        let children = self.model.children(node);
        let items = if children.is_empty() && self.model.text_content(node).is_some() {
            vec![InlineSourceItem::Text {
                node,
                text: self.model.text_content(node).unwrap_or("").to_string(),
                style: style.text.clone(),
                color: self.node_color(node),
                vertical_align: self.ext.props_ref(node).vertical_align,
                hyphens: self.ext.props_ref(node).hyphens,
                line_break: self.ext.props_ref(node).line_break,
                word_break: self.ext.props_ref(node).word_break,
            }]
        } else {
            let segs = split_block_in_inline_segments(
                self.model,
                self.ext,
                &|nid| self.node_color(nid),
                children,
                &style.text,
            );
            segs.into_iter()
                .flat_map(|s| match s {
                    FlowSegment::Inline(v) => v,
                    FlowSegment::Block { .. } => Vec::new(),
                })
                .collect()
        };

        let mut local_excl = MultiLevelExclusionSpace::new();
        let res = self.run_ifc_items(
            &items,
            &style.text,
            self.ext.props_ref(node),
            avail_w,
            0.0,
            LayoutPoint::default(),
            style.writing_mode,
            &mut local_excl,
        );

        let content_w = match available.0 {
            AvailableSpace::Definite(w) => {
                (w - edges_horizontal_sum(padding) - edges_horizontal_sum(border)).max(0.0)
            }
            AvailableSpace::MinContent | AvailableSpace::MaxContent => res.size.width,
        };
        let content_h = match available.1 {
            AvailableSpace::Definite(h) => {
                (h - edges_vertical_sum(padding) - edges_vertical_sum(border)).max(0.0)
            }
            AvailableSpace::MinContent | AvailableSpace::MaxContent => res.size.height,
        };
        let off_x = padding.left + border.left;
        let off_y = padding.top + border.top;

        let mut runs = res.runs;
        for r in &mut runs {
            r.origin.x += off_x;
            r.origin.y += off_y;
            r.baseline_y += off_y;
        }
        self.record_container_runs(node, runs);

        let mut boxes = res.child_boxes;
        for b in &mut boxes {
            b.border_box.origin.x += off_x;
            b.border_box.origin.y += off_y;
        }

        LayoutBox {
            node,
            fc_kind: FormattingContextKind::Inline,
            border_box: LayoutRect::new(
                0.0,
                0.0,
                content_w + edges_horizontal_sum(padding) + edges_horizontal_sum(border),
                content_h + edges_vertical_sum(padding) + edges_vertical_sum(border),
            ),
            padding,
            border,
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: content_w,
                height: content_h,
            },
            baseline: res.first_baseline.map(|b| b + off_y),
            children: boxes,
        }
    }

    fn layout_table(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
    ) -> LayoutBox {
        layout_table_ext(
            self.model,
            self.ext,
            self,
            node,
            available,
            self.record_runs,
        )
    }

    fn dispatch_sub_solver(
        &mut self,
        kind: SubSolverKind,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
    ) -> LayoutBox {
        let style = self.model.layout_style(node);
        let is_outer_block = matches!(style.display, DisplayMode::Flex | DisplayMode::Grid)
            && style.float == FloatMode::None
            && !matches!(style.position, PositionMode::Absolute | PositionMode::Fixed);

        let known_w = if is_outer_block {
            if let AvailableSpace::Definite(avail_w) = available.0 {
                let padding = box_edges_from_f32(style.padding);
                let border = box_edges_from_f32(style.border_width);
                let constraints =
                    resolve_box_sizing_constraints(style, padding, border, Some(avail_w), None);
                if constraints.width.is_none() {
                    let (cw, _, _) =
                        resolve_block_horizontal_geometry(style, &constraints, avail_w, None);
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

/// Top-level extended document layout + CSS 2.2 Appendix E display-list entry point.
pub fn layout_document_extended(
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
    ext: &ExtendedStyleMap,
    viewport: LayoutSize,
    measurer: &mut impl TextMeasurer,
) -> ExtendedLayoutOutput {
    let root_el = tree
        .document_element()
        .unwrap_or_else(|| tree.root_node_id());
    let model = DomExtendedModel::new(tree, styles, ext);
    let mut dispatcher =
        ExtendedLayoutDispatcher::with_colors(&model, measurer, ext, &model.colors_map);
    let root_box = dispatcher.layout_root(root_el, viewport);
    let runs_by_container = dispatcher.runs_by_container.clone();
    let math_items = dispatcher.math_items.clone();
    let display_list = build_display_list_css2(
        &root_box,
        tree,
        styles,
        ext,
        &runs_by_container,
        &math_items,
        viewport,
    );
    ExtendedLayoutOutput {
        root_box,
        runs_by_container,
        math_items,
        display_list,
    }
}

/// Adjusts `position: sticky` box origins against `scroll_offset`, `viewport`, and their containing block.
pub fn apply_sticky_offsets(
    root: &mut LayoutBox,
    ext: &ExtendedStyleMap,
    scroll_offset: LayoutPoint,
    viewport: LayoutSize,
) {
    let cb_rect = LayoutRect::new(
        0.0,
        0.0,
        root.border_box.size.width,
        root.border_box.size.height,
    );
    apply_sticky_recursive(
        root,
        ext,
        cb_rect,
        LayoutPoint::default(),
        scroll_offset,
        viewport,
    );
}

fn apply_sticky_recursive(
    box_node: &mut LayoutBox,
    ext: &ExtendedStyleMap,
    cb_abs_rect: LayoutRect,
    parent_abs: LayoutPoint,
    scroll_offset: LayoutPoint,
    viewport: LayoutSize,
) {
    let props = ext.props_ref(box_node.node);
    let sticky = props.sticky;
    if sticky.top.is_some()
        || sticky.bottom.is_some()
        || sticky.left.is_some()
        || sticky.right.is_some()
    {
        let abs_x = parent_abs.x + box_node.border_box.origin.x;
        let abs_y = parent_abs.y + box_node.border_box.origin.y;
        let box_w = box_node.border_box.size.width;
        let box_h = box_node.border_box.size.height;

        if let Some(top) = sticky.top {
            let min_y = abs_y;
            let max_y = (cb_abs_rect.bottom() - box_h).max(min_y);
            let target = (scroll_offset.y + top).clamp(min_y, max_y);
            box_node.border_box.origin.y += target - abs_y;
        } else if let Some(bottom) = sticky.bottom {
            let max_y = abs_y;
            let min_y = cb_abs_rect.origin.y.min(max_y);
            let target = (scroll_offset.y + viewport.height - bottom - box_h).clamp(min_y, max_y);
            box_node.border_box.origin.y += target - abs_y;
        }

        if let Some(left) = sticky.left {
            let min_x = abs_x;
            let max_x = (cb_abs_rect.right() - box_w).max(min_x);
            let target = (scroll_offset.x + left).clamp(min_x, max_x);
            box_node.border_box.origin.x += target - abs_x;
        } else if let Some(right) = sticky.right {
            let max_x = abs_x;
            let min_x = cb_abs_rect.origin.x.min(max_x);
            let target = (scroll_offset.x + viewport.width - right - box_w).clamp(min_x, max_x);
            box_node.border_box.origin.x += target - abs_x;
        }
    }

    let this_abs = LayoutPoint {
        x: parent_abs.x + box_node.border_box.origin.x,
        y: parent_abs.y + box_node.border_box.origin.y,
    };
    let child_cb = LayoutRect::new(
        this_abs.x + box_node.border.left + box_node.padding.left,
        this_abs.y + box_node.border.top + box_node.padding.top,
        box_node.content_size.width,
        box_node.content_size.height,
    );
    for child in &mut box_node.children {
        apply_sticky_recursive(child, ext, child_cb, this_abs, scroll_offset, viewport);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_selectors::{MatchContext, parse_selector_list, query_selector_all_document};
    use dom_core::parse_html_document;
    use layout_fc::text::DeterministicTestMeasurer;

    #[test]
    fn sticky_positioning_clamps_across_scroll_offsets_and_flex_grid_delegates() {
        let html = r#"<!DOCTYPE html>
<html>
<head>
<style>
  body { margin: 0; }
  #wrap { width: 400px; height: 500px; }
  #hdr { position: sticky; top: 10px; height: 40px; }
  #spacer { height: 200px; }
  #flex { display: flex; justify-content: space-between; width: 300px; }
  .item { width: 80px; height: 30px; }
</style>
</head>
<body>
  <div id="wrap">
    <div style="height: 50px;"></div>
    <div id="hdr">Sticky</div>
    <div id="flex"><div class="item">A</div><div class="item">B</div></div>
    <math id="eq"><mfrac><mi>x</mi><mn>2</mn></mfrac></math>
  </div>
</body>
</html>"#;

        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::new();
        styles.resolve_styles(&mut tree, &[]);
        let ext = ExtendedStyleMap::extract(&tree, &styles);

        let mut measurer = DeterministicTestMeasurer::new();
        let viewport = LayoutSize {
            width: 800.0,
            height: 600.0,
        };
        let mut out = layout_document_extended(&tree, &styles, &ext, viewport, &mut measurer);

        let hdr_id = query_selector_all_document(
            &tree,
            &parse_selector_list("#hdr").unwrap(),
            &MatchContext::new(),
        )[0];
        let flex_id = query_selector_all_document(
            &tree,
            &parse_selector_list("#flex").unwrap(),
            &MatchContext::new(),
        )[0];

        // MathML item recorded
        assert_eq!(out.math_items.len(), 1);
        assert!(!out.math_items[0].2.is_empty());

        // Flex container delegated to Taffy
        fn find_box(b: &LayoutBox, id: NodeId) -> Option<LayoutBox> {
            if b.node == id {
                return Some(b.clone());
            }
            for c in &b.children {
                if let Some(found) = find_box(c, id) {
                    return Some(found);
                }
            }
            None
        }

        let flex_box = find_box(&out.root_box, flex_id).unwrap();
        assert_eq!(flex_box.fc_kind, FormattingContextKind::Flex);
        assert_eq!(flex_box.children[0].border_box.origin.x, 0.0);
        assert_eq!(flex_box.children[1].border_box.origin.x, 220.0);

        // Before scroll: hdr is at y=50 (wrap y=0 + spacer 50)
        let hdr_before = find_box(&out.root_box, hdr_id).unwrap();
        assert_eq!(hdr_before.border_box.origin.y, 50.0);

        // Scroll to y=100 -> sticky top=10 clamps hdr to scroll_y + 10 = 110 (relative to wrap)
        apply_sticky_offsets(
            &mut out.root_box,
            &ext,
            LayoutPoint { x: 0.0, y: 100.0 },
            viewport,
        );
        let hdr_scrolled = find_box(&out.root_box, hdr_id).unwrap();
        assert_eq!(hdr_scrolled.border_box.origin.y, 110.0);

        // Scroll past bottom of wrap (wrap height=500 -> max y = 500 - 40 = 460)
        apply_sticky_offsets(
            &mut out.root_box,
            &ext,
            LayoutPoint { x: 0.0, y: 600.0 },
            viewport,
        );
        let hdr_clamped = find_box(&out.root_box, hdr_id).unwrap();
        assert_eq!(hdr_clamped.border_box.origin.y, 460.0);
    }

    #[test]
    fn formatting_context_trait_methods_work_directly() {
        let html = r#"<!DOCTYPE html><html><body><div>Hello</div></body></html>"#;
        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::new();
        styles.resolve_styles(&mut tree, &[]);
        let ext = ExtendedStyleMap::extract(&tree, &styles);
        let model = DomExtendedModel::new(&tree, &styles, &ext);
        let mut measurer = DeterministicTestMeasurer::new();
        let mut disp = ExtendedLayoutDispatcher::new(&model, &mut measurer, &ext);
        let root_id = tree.document_element().unwrap();
        let root_box = disp.layout_root(
            root_id,
            LayoutSize {
                width: 800.0,
                height: 600.0,
            },
        );
        assert_eq!(root_box.border_box.size.width, 800.0);
    }
}
