use crate::types::{
    AvailableSpace, BoxEdges, BoxSizing, ClearMode, DisplayMode, ExclusionSpace, FloatExclusion,
    FloatMode, FormattingContextKind, LayoutBox, LayoutPoint, LayoutRect, LayoutSize,
    LayoutStyleInput, LayoutTreeModel, LengthPercentageAuto, OverflowMode, PositionMode,
    TextDirection, box_edges_from_f32, edges_horizontal_sum, edges_vertical_sum, resolve_lpa,
    resolve_lpa_or_zero,
};
use browser_abi::dom::NodeId;

/// Float exclusion space tracked across a Block Formatting Context (BFC).
#[derive(Clone, Debug, Default)]
pub struct BfcExclusionSpace {
    floats: Vec<FloatExclusion>,
}

impl BfcExclusionSpace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn floats(&self) -> &[FloatExclusion] {
        &self.floats
    }

    /// Resolves `InlineStart` / `InlineEnd` relative to `direction`.
    #[inline]
    pub fn resolve_float_side(side: FloatMode, direction: TextDirection) -> FloatMode {
        match (side, direction) {
            (FloatMode::InlineStart, TextDirection::Ltr) => FloatMode::Left,
            (FloatMode::InlineStart, TextDirection::Rtl) => FloatMode::Right,
            (FloatMode::InlineEnd, TextDirection::Ltr) => FloatMode::Right,
            (FloatMode::InlineEnd, TextDirection::Rtl) => FloatMode::Left,
            (other, _) => other,
        }
    }

    /// Resolves `ClearMode::InlineStart` / `InlineEnd` relative to `direction`.
    #[inline]
    pub fn resolve_clear_mode(clear: ClearMode, direction: TextDirection) -> ClearMode {
        match (clear, direction) {
            (ClearMode::InlineStart, TextDirection::Ltr) => ClearMode::Left,
            (ClearMode::InlineStart, TextDirection::Rtl) => ClearMode::Right,
            (ClearMode::InlineEnd, TextDirection::Ltr) => ClearMode::Right,
            (ClearMode::InlineEnd, TextDirection::Rtl) => ClearMode::Left,
            (other, _) => other,
        }
    }

    /// Places a float box (whose outer margin-box has `margin_size`) starting at `min_y`
    /// within `[0.0, containing_width]` relative to the BFC's content origin, obeying CSS 2.2 §9.5.1.
    #[allow(clippy::too_many_arguments)]
    pub fn place_float(
        &mut self,
        side: FloatMode,
        direction: TextDirection,
        border_box_size: LayoutSize,
        margin: BoxEdges,
        min_y: f32,
        containing_width: f32,
        clear: ClearMode,
    ) -> FloatExclusion {
        let resolved_side = Self::resolve_float_side(side, direction);
        let resolved_clear = Self::resolve_clear_mode(clear, direction);
        let mut y = self.clear_y(resolved_clear, min_y).max(0.0);

        // Rule: a float's top may not be higher than the top of any earlier float.
        for existing in &self.floats {
            y = y.max(existing.margin_box.origin.y);
        }

        let margin_w = (border_box_size.width + edges_horizontal_sum(margin)).max(0.0);
        let margin_h = (border_box_size.height + edges_vertical_sum(margin)).max(0.0);

        let (band_left, band_width) = loop {
            let (left, avail_w) = self.available_band(y, margin_h.max(1.0), containing_width);
            if avail_w + 0.01 >= margin_w {
                break (left, avail_w);
            }
            // Find the lowest bottom edge among floats overlapping [y, y + max(margin_h, 1.0))
            // that we can step past.
            let next_y = self
                .floats
                .iter()
                .filter(|f| {
                    f.margin_box.bottom() > y && f.margin_box.origin.y < y + margin_h.max(1.0)
                })
                .map(|f| f.margin_box.bottom())
                .fold(f32::INFINITY, f32::min);
            if !next_y.is_finite() || next_y <= y {
                break (left, avail_w);
            }
            y = next_y;
        };

        let margin_x = match resolved_side {
            FloatMode::Right => (band_left + band_width - margin_w).max(band_left),
            FloatMode::Left | FloatMode::None | FloatMode::InlineStart | FloatMode::InlineEnd => {
                band_left
            }
        };

        let margin_box = LayoutRect::new(margin_x, y, margin_w, margin_h);
        let border_rect = LayoutRect::new(
            margin_x + margin.left,
            y + margin.top,
            border_box_size.width,
            border_box_size.height,
        );

        let exclusion = FloatExclusion {
            side: resolved_side,
            rect: border_rect,
            margin_box,
        };
        self.insert_float(exclusion);
        exclusion
    }

    /// Maximum bottom y coordinate across all floats in this exclusion space.
    pub fn max_float_bottom(&self) -> f32 {
        self.floats
            .iter()
            .map(|f| f.margin_box.bottom())
            .fold(0.0_f32, f32::max)
    }
}

impl ExclusionSpace for BfcExclusionSpace {
    fn insert_float(&mut self, exclusion: FloatExclusion) {
        self.floats.push(exclusion);
    }

    fn available_band(&self, y: f32, height: f32, containing_width: f32) -> (f32, f32) {
        let mut left = 0.0_f32;
        let mut right = containing_width.max(0.0);
        let band_bottom = y + height.max(0.0);

        for f in &self.floats {
            let top = f.margin_box.origin.y;
            let bottom = f.margin_box.bottom();
            let overlaps = if height <= 0.0 {
                top <= y && bottom > y
            } else {
                bottom > y && top < band_bottom
            };
            if overlaps {
                match f.side {
                    FloatMode::Left | FloatMode::InlineStart => {
                        left = left.max(f.margin_box.right());
                    }
                    FloatMode::Right | FloatMode::InlineEnd => {
                        right = right.min(f.margin_box.origin.x);
                    }
                    FloatMode::None => {}
                }
            }
        }
        (left, (right - left).max(0.0))
    }

    fn clear_y(&self, clear: ClearMode, current_y: f32) -> f32 {
        let mut target = current_y;
        for f in &self.floats {
            let matches_side = match (clear, f.side) {
                (ClearMode::None, _) => false,
                (ClearMode::Left, FloatMode::Left | FloatMode::InlineStart)
                | (ClearMode::InlineStart, FloatMode::Left | FloatMode::InlineStart) => true,
                (ClearMode::Right, FloatMode::Right | FloatMode::InlineEnd)
                | (ClearMode::InlineEnd, FloatMode::Right | FloatMode::InlineEnd) => true,
                (ClearMode::Both, _) => f.side != FloatMode::None,
                _ => false,
            };
            if matches_side {
                target = target.max(f.margin_box.bottom());
            }
        }
        target
    }

    fn snapshot_len(&self) -> usize {
        self.floats.len()
    }

    fn restore_len(&mut self, len: usize) {
        self.floats.truncate(len);
    }
}

/// Collapsible vertical margin accumulator per CSS 2.2 §8.3.1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MarginCollapseState {
    pub positive: f32,
    pub negative: f32,
}

impl MarginCollapseState {
    pub const ZERO: Self = Self {
        positive: 0.0,
        negative: 0.0,
    };

    #[inline]
    pub fn push(&mut self, margin: f32) {
        if margin >= 0.0 {
            self.positive = self.positive.max(margin);
        } else {
            self.negative = self.negative.min(margin);
        }
    }

    #[inline]
    pub fn resolve(self) -> f32 {
        self.positive + self.negative
    }

    #[inline]
    pub fn reset(&mut self) {
        self.positive = 0.0;
        self.negative = 0.0;
    }
}

/// Callback interface allowing `layout_bfc` to delegate child formatting contexts
/// (`IFC`, `Flex`, `Grid`, `Table`, nested `BFC`) without coupling `bfc.rs` to concrete solvers.
pub trait BfcChildDispatcher {
    fn layout_child(
        &mut self,
        node: NodeId,
        available: (AvailableSpace, AvailableSpace),
        exclusions: &mut BfcExclusionSpace,
    ) -> LayoutBox;

    fn layout_inline_sequence(
        &mut self,
        parent: NodeId,
        inline_nodes: &[NodeId],
        containing_width: f32,
        start_y: f32,
        exclusions: &BfcExclusionSpace,
    ) -> Option<(LayoutSize, Option<f32>, Vec<LayoutBox>)>;
}

/// Returns true if a node establishes an independent Block Formatting Context.
#[inline]
pub fn establishes_new_bfc(style: &LayoutStyleInput, is_root: bool) -> bool {
    is_root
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

/// Resolves content-box `(width, height)` constraints taking `box-sizing`, `min_*`, `max_*`,
/// and deferred `calc()` into account.
pub fn resolve_box_sizing_constraints(
    style: &LayoutStyleInput,
    padding: BoxEdges,
    border: BoxEdges,
    containing_width: Option<f32>,
    containing_height: Option<f32>,
) -> ResolvedBoxConstraints {
    let pb_w = edges_horizontal_sum(padding) + edges_horizontal_sum(border);
    let pb_h = edges_vertical_sum(padding) + edges_vertical_sum(border);

    let to_content_w = |raw: f32| match style.box_sizing {
        BoxSizing::ContentBox => raw.max(0.0),
        BoxSizing::BorderBox => (raw - pb_w).max(0.0),
    };
    let to_content_h = |raw: f32| match style.box_sizing {
        BoxSizing::ContentBox => raw.max(0.0),
        BoxSizing::BorderBox => (raw - pb_h).max(0.0),
    };

    let width = resolve_lpa(style.width, style.deferred_width, containing_width).map(to_content_w);
    let height =
        resolve_lpa(style.height, style.deferred_height, containing_height).map(to_content_h);
    let min_width =
        resolve_lpa(style.min_width, style.deferred_min_width, containing_width).map(to_content_w);
    let max_width =
        resolve_lpa(style.max_width, style.deferred_max_width, containing_width).map(to_content_w);
    let min_height = resolve_lpa(
        style.min_height,
        style.deferred_min_height,
        containing_height,
    )
    .map(to_content_h);
    let max_height = resolve_lpa(
        style.max_height,
        style.deferred_max_height,
        containing_height,
    )
    .map(to_content_h);

    ResolvedBoxConstraints {
        padding,
        border,
        width,
        height,
        min_width,
        max_width,
        min_height,
        max_height,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ResolvedBoxConstraints {
    pub padding: BoxEdges,
    pub border: BoxEdges,
    pub width: Option<f32>,
    pub height: Option<f32>,
    pub min_width: Option<f32>,
    pub max_width: Option<f32>,
    pub min_height: Option<f32>,
    pub max_height: Option<f32>,
}

impl ResolvedBoxConstraints {
    #[inline]
    pub fn clamp_content_width(&self, w: f32) -> f32 {
        let mut out = w.max(0.0);
        if let Some(max_w) = self.max_width {
            out = out.min(max_w);
        }
        if let Some(min_w) = self.min_width {
            out = out.max(min_w);
        }
        out
    }

    #[inline]
    pub fn clamp_content_height(&self, h: f32) -> f32 {
        let mut out = h.max(0.0);
        if let Some(max_h) = self.max_height {
            out = out.min(max_h);
        }
        if let Some(min_h) = self.min_height {
            out = out.max(min_h);
        }
        out
    }
}

/// Resolves horizontal margins and content width for an in-flow block-level box (CSS 2.2 §10.3.3).
pub fn resolve_block_horizontal_geometry(
    style: &LayoutStyleInput,
    constraints: &ResolvedBoxConstraints,
    containing_content_width: f32,
    intrinsic_content_width: Option<f32>,
) -> (f32, f32, f32) {
    let pb_w = edges_horizontal_sum(constraints.padding) + edges_horizontal_sum(constraints.border);
    let basis = Some(containing_content_width);
    let m_left_auto = matches!(style.margin.left, LengthPercentageAuto::Auto);
    let m_right_auto = matches!(style.margin.right, LengthPercentageAuto::Auto);
    let mut m_left = resolve_lpa_or_zero(style.margin.left, basis);
    let mut m_right = resolve_lpa_or_zero(style.margin.right, basis);

    let content_w = if let Some(spec_w) = constraints.width.or(intrinsic_content_width) {
        let clamped_w = constraints.clamp_content_width(spec_w);
        let remaining = containing_content_width - (clamped_w + pb_w);
        if m_left_auto && m_right_auto {
            let half = (remaining * 0.5).max(0.0);
            m_left = half;
            m_right = half;
        } else if m_left_auto {
            m_left = (remaining - m_right).max(0.0);
        } else if m_right_auto {
            m_right = (remaining - m_left).max(0.0);
        }
        clamped_w
    } else {
        // `width: auto` stretches to fill containing block minus margins, padding, border.
        let stretched = (containing_content_width - pb_w - m_left - m_right).max(0.0);
        let clamped = constraints.clamp_content_width(stretched);
        if clamped < stretched {
            let remaining = containing_content_width - (clamped + pb_w);
            if m_left_auto && m_right_auto {
                let half = (remaining * 0.5).max(0.0);
                m_left = half;
                m_right = half;
            } else if m_left_auto {
                m_left = (remaining - m_right).max(0.0);
            } else if m_right_auto {
                m_right = (remaining - m_left).max(0.0);
            }
        }
        clamped
    };

    (content_w, m_left, m_right)
}

/// Flattens `display: contents` descendants into the direct flow child list while skipping `display: none`.
pub fn collect_flow_children<M: LayoutTreeModel>(model: &M, parent: NodeId) -> Vec<NodeId> {
    let mut out = Vec::new();
    for &child in model.children(parent) {
        let style = model.layout_style(child);
        match style.display {
            DisplayMode::None => {}
            DisplayMode::Contents => {
                let nested = collect_flow_children(model, child);
                out.extend(nested);
            }
            _ => out.push(child),
        }
    }
    out
}

fn is_inline_level<M: LayoutTreeModel>(model: &M, node: NodeId) -> bool {
    if model.text_content(node).is_some() {
        return true;
    }
    let style = model.layout_style(node);
    if style.float != FloatMode::None
        || matches!(style.position, PositionMode::Absolute | PositionMode::Fixed)
    {
        return false;
    }
    matches!(
        style.display,
        DisplayMode::Inline
            | DisplayMode::InlineBlock
            | DisplayMode::InlineFlex
            | DisplayMode::InlineGrid
    )
}

/// Core BFC layout routine supporting vertical margin collapsing, `margin: auto`,
/// `box-sizing`, floats (`ExclusionSpace`), `clear`, and anonymous IFC runs.
pub fn layout_bfc<M: LayoutTreeModel, D: BfcChildDispatcher>(
    model: &M,
    dispatcher: &mut D,
    node: NodeId,
    available: (AvailableSpace, AvailableSpace),
    parent_exclusions: &mut BfcExclusionSpace,
    is_root: bool,
) -> LayoutBox {
    let style = model.layout_style(node);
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
        resolve_box_sizing_constraints(style, padding, border, avail_w_opt, avail_h_opt);
    let intrinsic_replaced = model.intrinsic_replaced_size(node);

    let containing_w = avail_w_opt.unwrap_or(0.0);
    let (content_w, margin_left, margin_right) = if style.float != FloatMode::None
        || matches!(
            style.display,
            DisplayMode::InlineBlock | DisplayMode::InlineFlex | DisplayMode::InlineGrid
        ) {
        // Shrink-to-fit / specified width for floats and inline-blocks if width is auto
        let w = constraints
            .width
            .or_else(|| intrinsic_replaced.map(|s| s.width))
            .unwrap_or_else(|| {
                let pb_w = edges_horizontal_sum(padding) + edges_horizontal_sum(border);
                (containing_w - pb_w).max(0.0)
            });
        let w = constraints.clamp_content_width(w);
        (
            w,
            resolve_lpa_or_zero(style.margin.left, avail_w_opt),
            resolve_lpa_or_zero(style.margin.right, avail_w_opt),
        )
    } else if avail_w_opt.is_some() {
        resolve_block_horizontal_geometry(
            style,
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

    let margin_top = resolve_lpa_or_zero(style.margin.top, avail_w_opt);
    let margin_bottom = resolve_lpa_or_zero(style.margin.bottom, avail_w_opt);

    let margin = BoxEdges {
        top: margin_top,
        right: margin_right,
        bottom: margin_bottom,
        left: margin_left,
    };

    let new_bfc = establishes_new_bfc(style, is_root);
    let mut local_exclusions = BfcExclusionSpace::new();
    let active_exclusions = if new_bfc {
        &mut local_exclusions
    } else {
        parent_exclusions
    };

    let content_origin_x = padding.left + border.left;
    let content_origin_y = padding.top + border.top;

    // If this node itself is a replaced element with no children, short-circuit to its intrinsic size.
    let flow_children = collect_flow_children(model, node);
    if flow_children.is_empty()
        && let Some(replaced) = intrinsic_replaced
    {
        let final_cw = constraints.clamp_content_width(constraints.width.unwrap_or(replaced.width));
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

    let mut cursor_y = 0.0_f32;
    let mut pending_margin = MarginCollapseState::ZERO;
    let mut laid_out_children = Vec::new();
    let mut first_baseline: Option<f32> = None;

    let child_avail_w = if avail_w_opt.is_some() || constraints.width.is_some() {
        AvailableSpace::Definite(content_w)
    } else {
        available.0
    };
    let child_avail_h = constraints
        .height
        .map(AvailableSpace::Definite)
        .unwrap_or(AvailableSpace::MaxContent);

    let mut idx = 0;
    while idx < flow_children.len() {
        let child_id = flow_children[idx];
        let child_style = model.layout_style(child_id);

        // Out-of-flow positioned elements do not affect normal BFC flow; OOF pass positions them later.
        if matches!(
            child_style.position,
            PositionMode::Absolute | PositionMode::Fixed
        ) {
            idx += 1;
            continue;
        }

        // Floated child
        if child_style.float != FloatMode::None {
            let child_box = dispatcher.layout_child(
                child_id,
                (child_avail_w, child_avail_h),
                active_exclusions,
            );
            let float_min_y = cursor_y + pending_margin.resolve();
            let placement = active_exclusions.place_float(
                child_style.float,
                style.direction,
                child_box.border_box.size,
                child_box.margin,
                float_min_y,
                content_w,
                child_style.clear,
            );
            let mut placed_box = child_box;
            placed_box.border_box.origin = LayoutPoint {
                x: content_origin_x + placement.rect.origin.x,
                y: content_origin_y + placement.rect.origin.y,
            };
            laid_out_children.push(placed_box);
            idx += 1;
            continue;
        }

        // Consecutive inline-level / text run sequence -> anonymous IFC
        if is_inline_level(model, child_id) {
            let start = idx;
            while idx < flow_children.len() && is_inline_level(model, flow_children[idx]) {
                idx += 1;
            }
            let inline_slice = &flow_children[start..idx];
            if let Some((ifc_size, ifc_baseline, ifc_boxes)) = dispatcher.layout_inline_sequence(
                node,
                inline_slice,
                content_w,
                cursor_y + pending_margin.resolve(),
                active_exclusions,
            ) {
                cursor_y += pending_margin.resolve();
                pending_margin.reset();
                if first_baseline.is_none() {
                    first_baseline = ifc_baseline.map(|b| content_origin_y + cursor_y + b);
                }
                for mut ibox in ifc_boxes {
                    ibox.border_box.origin.x += content_origin_x;
                    ibox.border_box.origin.y += content_origin_y;
                    laid_out_children.push(ibox);
                }
                cursor_y += ifc_size.height;
            }
            continue;
        }

        // In-flow block-level child
        let resolved_clear =
            BfcExclusionSpace::resolve_clear_mode(child_style.clear, style.direction);
        let cleared_y = active_exclusions.clear_y(resolved_clear, cursor_y);

        let mut child_box =
            dispatcher.layout_child(child_id, (child_avail_w, child_avail_h), active_exclusions);

        let is_empty_self_collapsing = child_box.border_box.size.height == 0.0
            && edges_vertical_sum(child_box.padding) == 0.0
            && edges_vertical_sum(child_box.border) == 0.0
            && child_box.children.is_empty();

        pending_margin.push(child_box.margin.top);
        let collapsed_top = pending_margin.resolve();

        if cleared_y > cursor_y {
            cursor_y = cleared_y.max(cursor_y + collapsed_top);
            pending_margin.reset();
        } else if !is_empty_self_collapsing {
            cursor_y += collapsed_top;
            pending_margin.reset();
        }

        let child_x = content_origin_x + child_box.margin.left;
        let child_y = content_origin_y + cursor_y;
        child_box.border_box.origin = LayoutPoint {
            x: child_x,
            y: child_y,
        };

        if first_baseline.is_none()
            && let Some(cb) = child_box.baseline
        {
            first_baseline = Some(child_y + cb);
        }

        if !is_empty_self_collapsing {
            cursor_y += child_box.border_box.size.height;
        }
        pending_margin.push(child_box.margin.bottom);
        laid_out_children.push(child_box);
        idx += 1;
    }

    let trailing_margin = pending_margin.resolve();
    let flow_content_height = (cursor_y + trailing_margin).max(0.0);
    let auto_content_height = if new_bfc {
        flow_content_height.max(active_exclusions.max_float_bottom())
    } else {
        flow_content_height
    };

    let final_cw = constraints.clamp_content_width(content_w);
    let final_ch =
        constraints.clamp_content_height(constraints.height.unwrap_or(auto_content_height));
    let border_w = final_cw + edges_horizontal_sum(padding) + edges_horizontal_sum(border);
    let border_h = final_ch + edges_vertical_sum(padding) + edges_vertical_sum(border);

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
        baseline: first_baseline,
        children: laid_out_children,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::EdgeSizes;
    use std::collections::BTreeMap;

    struct TestTree {
        children: BTreeMap<NodeId, Vec<NodeId>>,
        styles: BTreeMap<NodeId, LayoutStyleInput>,
        texts: BTreeMap<NodeId, String>,
        default_style: LayoutStyleInput,
    }

    impl TestTree {
        fn new() -> Self {
            Self {
                children: BTreeMap::new(),
                styles: BTreeMap::new(),
                texts: BTreeMap::new(),
                default_style: LayoutStyleInput::default(),
            }
        }
    }

    impl LayoutTreeModel for TestTree {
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

    struct RecursiveBfcOnly<'a>(&'a TestTree);

    impl<'a> BfcChildDispatcher for RecursiveBfcOnly<'a> {
        fn layout_child(
            &mut self,
            node: NodeId,
            available: (AvailableSpace, AvailableSpace),
            exclusions: &mut BfcExclusionSpace,
        ) -> LayoutBox {
            layout_bfc(self.0, self, node, available, exclusions, false)
        }

        fn layout_inline_sequence(
            &mut self,
            _parent: NodeId,
            _inline_nodes: &[NodeId],
            _containing_width: f32,
            _start_y: f32,
            _exclusions: &BfcExclusionSpace,
        ) -> Option<(LayoutSize, Option<f32>, Vec<LayoutBox>)> {
            None
        }
    }

    #[test]
    fn vertical_margin_collapsing_positive_and_negative() {
        let mut tree = TestTree::new();
        let root = NodeId(1);
        let a = NodeId(2);
        let b = NodeId(3);
        let c = NodeId(4);
        tree.children.insert(root, vec![a, b, c]);

        let sa = LayoutStyleInput {
            height: LengthPercentageAuto::Px(40.0),
            margin: EdgeSizes {
                bottom: LengthPercentageAuto::Px(25.0),
                ..EdgeSizes::all(LengthPercentageAuto::Px(0.0))
            },
            ..Default::default()
        };
        tree.styles.insert(a, sa);

        let sb = LayoutStyleInput {
            height: LengthPercentageAuto::Px(30.0),
            margin: EdgeSizes {
                top: LengthPercentageAuto::Px(15.0),
                bottom: LengthPercentageAuto::Px(20.0),
                ..EdgeSizes::all(LengthPercentageAuto::Px(0.0))
            },
            ..Default::default()
        };
        tree.styles.insert(b, sb);

        let sc = LayoutStyleInput {
            height: LengthPercentageAuto::Px(20.0),
            margin: EdgeSizes {
                top: LengthPercentageAuto::Px(-8.0),
                ..EdgeSizes::all(LengthPercentageAuto::Px(0.0))
            },
            ..Default::default()
        };
        tree.styles.insert(c, sc);

        let mut disp = RecursiveBfcOnly(&tree);
        let mut excl = BfcExclusionSpace::new();
        let out = layout_bfc(
            &tree,
            &mut disp,
            root,
            (AvailableSpace::Definite(400.0), AvailableSpace::MaxContent),
            &mut excl,
            true,
        );

        assert_eq!(out.children.len(), 3);
        // a at y=0..40; collapsed(25, 15)=25 -> b at y=65..95; collapsed(20, -8)=12 -> c at y=107..127
        assert_eq!(out.children[0].border_box.origin.y, 0.0);
        assert_eq!(out.children[1].border_box.origin.y, 65.0);
        assert_eq!(out.children[2].border_box.origin.y, 107.0);
        assert_eq!(out.content_size.height, 127.0);
    }

    #[test]
    fn margin_auto_centering_and_box_sizing() {
        let mut tree = TestTree::new();
        let root = NodeId(1);
        let child = NodeId(2);
        tree.children.insert(root, vec![child]);

        let sc = LayoutStyleInput {
            box_sizing: BoxSizing::BorderBox,
            width: LengthPercentageAuto::Px(200.0),
            height: LengthPercentageAuto::Px(100.0),
            padding: EdgeSizes::all(10.0),
            border_width: EdgeSizes::all(5.0),
            margin: EdgeSizes {
                left: LengthPercentageAuto::Auto,
                right: LengthPercentageAuto::Auto,
                ..EdgeSizes::all(LengthPercentageAuto::Px(0.0))
            },
            ..Default::default()
        };
        tree.styles.insert(child, sc);

        let mut disp = RecursiveBfcOnly(&tree);
        let mut excl = BfcExclusionSpace::new();
        let out = layout_bfc(
            &tree,
            &mut disp,
            root,
            (AvailableSpace::Definite(600.0), AvailableSpace::MaxContent),
            &mut excl,
            true,
        );

        let cbox = &out.children[0];
        // Border-box width=200 centered in 600 -> x = 200. Content = 200 - 2*(10+5) = 170
        assert_eq!(cbox.border_box.origin.x, 200.0);
        assert_eq!(cbox.border_box.size.width, 200.0);
        assert_eq!(cbox.border_box.size.height, 100.0);
        assert_eq!(cbox.content_size.width, 170.0);
        assert_eq!(cbox.content_size.height, 70.0);
    }

    #[test]
    fn float_placement_clear_and_bfc_containment() {
        let mut tree = TestTree::new();
        let root = NodeId(1);
        let f_left = NodeId(2);
        let f_right = NodeId(3);
        let f_drop = NodeId(4);
        let cleared = NodeId(5);
        tree.children
            .insert(root, vec![f_left, f_right, f_drop, cleared]);

        let s_root = LayoutStyleInput {
            overflow_y: OverflowMode::Hidden,
            ..Default::default()
        };
        tree.styles.insert(root, s_root);

        let s1 = LayoutStyleInput {
            float: FloatMode::Left,
            width: LengthPercentageAuto::Px(180.0),
            height: LengthPercentageAuto::Px(50.0),
            ..Default::default()
        };
        tree.styles.insert(f_left, s1);

        let s2 = LayoutStyleInput {
            float: FloatMode::Right,
            width: LengthPercentageAuto::Px(150.0),
            height: LengthPercentageAuto::Px(80.0),
            ..Default::default()
        };
        tree.styles.insert(f_right, s2);

        // 200px left float won't fit next to 180 + 150 in 400px (only 70px free), so it drops below f_left (y=50)
        // where f_right still occupies [250..400], leaving [0..250] free (250 >= 200)!
        let s3 = LayoutStyleInput {
            float: FloatMode::Left,
            width: LengthPercentageAuto::Px(200.0),
            height: LengthPercentageAuto::Px(40.0),
            ..Default::default()
        };
        tree.styles.insert(f_drop, s3);

        let s4 = LayoutStyleInput {
            clear: ClearMode::Both,
            height: LengthPercentageAuto::Px(20.0),
            ..Default::default()
        };
        tree.styles.insert(cleared, s4);

        let mut disp = RecursiveBfcOnly(&tree);
        let mut excl = BfcExclusionSpace::new();
        let out = layout_bfc(
            &tree,
            &mut disp,
            root,
            (AvailableSpace::Definite(400.0), AvailableSpace::MaxContent),
            &mut excl,
            true,
        );

        assert_eq!(
            out.children[0].border_box,
            LayoutRect::new(0.0, 0.0, 180.0, 50.0)
        );
        assert_eq!(
            out.children[1].border_box,
            LayoutRect::new(250.0, 0.0, 150.0, 80.0)
        );
        assert_eq!(
            out.children[2].border_box,
            LayoutRect::new(0.0, 50.0, 200.0, 40.0)
        );
        // Cleared block starts at max(50, 80, 90) = 90
        assert_eq!(out.children[3].border_box.origin.y, 90.0);
        assert_eq!(out.content_size.height, 110.0);
    }

    #[test]
    fn display_none_and_contents_flatten() {
        let mut tree = TestTree::new();
        let root = NodeId(1);
        let hidden = NodeId(2);
        let wrapper = NodeId(3);
        let inner = NodeId(4);
        tree.children.insert(root, vec![hidden, wrapper]);
        tree.children.insert(wrapper, vec![inner]);

        let s_hidden = LayoutStyleInput {
            display: DisplayMode::None,
            height: LengthPercentageAuto::Px(99.0),
            ..Default::default()
        };
        tree.styles.insert(hidden, s_hidden);

        let s_wrap = LayoutStyleInput {
            display: DisplayMode::Contents,
            ..Default::default()
        };
        tree.styles.insert(wrapper, s_wrap);

        let s_inner = LayoutStyleInput {
            height: LengthPercentageAuto::Px(45.0),
            ..Default::default()
        };
        tree.styles.insert(inner, s_inner);

        let mut disp = RecursiveBfcOnly(&tree);
        let mut excl = BfcExclusionSpace::new();
        let out = layout_bfc(
            &tree,
            &mut disp,
            root,
            (AvailableSpace::Definite(300.0), AvailableSpace::MaxContent),
            &mut excl,
            true,
        );

        assert_eq!(out.children.len(), 1);
        assert_eq!(out.children[0].node, inner);
        assert_eq!(out.content_size.height, 45.0);
    }
}
