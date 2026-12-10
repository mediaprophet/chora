//! CSS 2.2 Appendix E 7-layer StackingContext tree & DisplayList builder (`10A-6`).
//!
//! Implements:
//! - Layer 1: Stacking context root background & border
//! - Layer 2: Child stacking contexts with `z-index < 0` (ascending)
//! - Layer 3: In-flow non-positioned block descendants (background & borders)
//! - Layer 4: Non-positioned floats (background, borders, non-SC subtree)
//! - Layer 5: In-flow inline-level boxes, text `GlyphRun`s, and MathML primitives
//! - Layer 6: Positioned `z-index: auto` descendants & `z-index: 0` stacking contexts
//! - Layer 7: Child stacking contexts with `z-index > 0` (ascending)
//! - `isolation: isolate`, `opacity < 1`, `backdrop-filter`, and `transform` stacking context promotion.

use crate::style_ext::ExtendedStyleMap;
use crate::types::{ExtendedRunPlacement, MathDrawPrimitive};
use browser_abi::dom::NodeId;
use browser_abi::layout::{
    DisplayItem, DisplayList, LayoutBox, LayoutPoint, LayoutRect, LayoutSize,
};
use browser_abi::style::{DisplayMode, FloatMode, OverflowMode, PositionMode, RgbaColor};
use css_cascade::computed::ResolvedStyle;
use css_cascade::values::{BorderStyle, VisibilityMode};
use dom_core::{DocumentStyleHost, DocumentTree};
use std::collections::BTreeMap;

/// Flat snapshot of a `LayoutBox` annotated with absolute coordinates and tree order.
struct FlatBox<'a> {
    lbox: &'a LayoutBox,
    abs_rect: LayoutRect,
    tree_order: usize,
    resolved: Option<&'a ResolvedStyle>,
    is_sc: bool,
    z_index: Option<i32>,
    is_positioned: bool,
    is_float: bool,
    is_inline_atomic: bool,
    clips_descendants: Option<LayoutRect>,
}

/// Builds a CSS 2.2 Appendix E 7-layer paint-ordered [`DisplayList`].
pub fn build_display_list_css2(
    root: &LayoutBox,
    _tree: &DocumentTree,
    styles: &DocumentStyleHost,
    ext: &ExtendedStyleMap,
    runs: &BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    math_items: &[(NodeId, LayoutRect, Vec<MathDrawPrimitive>)],
    viewport: LayoutSize,
) -> DisplayList {
    let mut items = Vec::new();
    let mut order = 0usize;
    paint_stacking_context(
        root,
        LayoutPoint::default(),
        true,
        &mut order,
        styles,
        ext,
        runs,
        math_items,
        &mut items,
    );
    DisplayList { items, viewport }
}

fn is_stacking_context_node(
    lbox: &LayoutBox,
    is_root: bool,
    resolved: Option<&ResolvedStyle>,
    ext: &ExtendedStyleMap,
) -> bool {
    if is_root {
        return true;
    }
    let ext_props = ext.props_ref(lbox.node);
    if ext_props.isolation_isolate || ext_props.has_backdrop_filter {
        return true;
    }
    let Some(st) = resolved else {
        return false;
    };
    if st.base.opacity < 0.999 || !st.transform.is_empty() {
        return true;
    }
    if st.base.position != PositionMode::Static && st.base.z_index.is_some() {
        return true;
    }
    st.base.z_index.is_some()
}

fn classify_box<'a>(
    lbox: &'a LayoutBox,
    abs_origin: LayoutPoint,
    is_root: bool,
    order: &mut usize,
    styles: &'a DocumentStyleHost,
    ext: &ExtendedStyleMap,
) -> FlatBox<'a> {
    let tree_order = *order;
    *order += 1;
    let abs_rect = LayoutRect {
        origin: abs_origin,
        size: lbox.border_box.size,
    };
    let resolved = styles.resolved_style(lbox.node);
    let is_sc = is_stacking_context_node(lbox, is_root, resolved, ext);
    let (z_index, is_positioned, is_float, is_inline_atomic, clips_descendants) =
        if let Some(st) = resolved {
            let positioned = st.base.position != PositionMode::Static;
            let float = st.base.float != FloatMode::None;
            let inline_atomic = matches!(
                st.base.display,
                DisplayMode::InlineBlock | DisplayMode::InlineFlex | DisplayMode::InlineGrid
            );
            let clipped = !matches!(st.base.overflow_x, OverflowMode::Visible)
                || !matches!(st.base.overflow_y, OverflowMode::Visible);
            let clip_rect = if clipped {
                Some(LayoutRect::new(
                    abs_origin.x + lbox.border.left,
                    abs_origin.y + lbox.border.top,
                    (abs_rect.size.width - lbox.border.left - lbox.border.right).max(0.0),
                    (abs_rect.size.height - lbox.border.top - lbox.border.bottom).max(0.0),
                ))
            } else {
                None
            };
            (st.base.z_index, positioned, float, inline_atomic, clip_rect)
        } else {
            (None, false, false, false, None)
        };

    FlatBox {
        lbox,
        abs_rect,
        tree_order,
        resolved,
        is_sc,
        z_index,
        is_positioned,
        is_float,
        is_inline_atomic,
        clips_descendants,
    }
}

struct CollectedLayers<'a> {
    neg_scs: Vec<FlatBox<'a>>,
    blocks: Vec<FlatBox<'a>>,
    floats: Vec<FlatBox<'a>>,
    inline_boxes: Vec<FlatBox<'a>>,
    inline_run_owners: Vec<(NodeId, LayoutPoint, Option<LayoutRect>)>,
    zero_or_auto_pos: Vec<FlatBox<'a>>,
    pos_scs: Vec<FlatBox<'a>>,
}

impl<'a> CollectedLayers<'a> {
    fn new() -> Self {
        Self {
            neg_scs: Vec::new(),
            blocks: Vec::new(),
            floats: Vec::new(),
            inline_boxes: Vec::new(),
            inline_run_owners: Vec::new(),
            zero_or_auto_pos: Vec::new(),
            pos_scs: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_into_sc_layers<'a>(
    lbox: &'a LayoutBox,
    parent_abs: LayoutPoint,
    is_sc_root: bool,
    active_clip: Option<LayoutRect>,
    order: &mut usize,
    styles: &'a DocumentStyleHost,
    ext: &ExtendedStyleMap,
    out: &mut CollectedLayers<'a>,
) {
    let abs_origin = LayoutPoint {
        x: parent_abs.x + lbox.border_box.origin.x,
        y: parent_abs.y + lbox.border_box.origin.y,
    };

    if !is_sc_root {
        let fb = classify_box(lbox, abs_origin, false, order, styles, ext);
        if fb.is_sc {
            let z = fb.z_index.unwrap_or(0);
            if z < 0 {
                out.neg_scs.push(fb);
            } else if z == 0 {
                out.zero_or_auto_pos.push(fb);
            } else {
                out.pos_scs.push(fb);
            }
            return;
        }
        if fb.is_positioned {
            // `z-index: auto` positioned element: paints in Layer 6, yet its own `z-index != auto`
            // descendants escape to the enclosing stacking context!
            let next_clip = fb.clips_descendants.or(active_clip);
            out.zero_or_auto_pos.push(FlatBox {
                lbox: fb.lbox,
                abs_rect: fb.abs_rect,
                tree_order: fb.tree_order,
                resolved: fb.resolved,
                is_sc: false,
                z_index: fb.z_index,
                is_positioned: true,
                is_float: fb.is_float,
                is_inline_atomic: fb.is_inline_atomic,
                clips_descendants: next_clip,
            });
            for child in &lbox.children {
                collect_escaped_scs_only(child, abs_origin, order, styles, ext, out);
            }
            return;
        }
        if fb.is_float {
            let next_clip = fb.clips_descendants.or(active_clip);
            out.floats.push(FlatBox {
                lbox: fb.lbox,
                abs_rect: fb.abs_rect,
                tree_order: fb.tree_order,
                resolved: fb.resolved,
                is_sc: false,
                z_index: fb.z_index,
                is_positioned: false,
                is_float: true,
                is_inline_atomic: false,
                clips_descendants: next_clip,
            });
            for child in &lbox.children {
                collect_escaped_scs_only(child, abs_origin, order, styles, ext, out);
            }
            return;
        }
        if fb.is_inline_atomic {
            let next_clip = fb.clips_descendants.or(active_clip);
            out.inline_boxes.push(FlatBox {
                lbox: fb.lbox,
                abs_rect: fb.abs_rect,
                tree_order: fb.tree_order,
                resolved: fb.resolved,
                is_sc: false,
                z_index: fb.z_index,
                is_positioned: false,
                is_float: false,
                is_inline_atomic: true,
                clips_descendants: next_clip,
            });
            for child in &lbox.children {
                collect_escaped_scs_only(child, abs_origin, order, styles, ext, out);
            }
            return;
        }

        // Normal in-flow non-positioned block (or table/flex/grid container without SC)
        let next_clip = fb.clips_descendants.or(active_clip);
        out.blocks.push(FlatBox {
            lbox: fb.lbox,
            abs_rect: fb.abs_rect,
            tree_order: fb.tree_order,
            resolved: fb.resolved,
            is_sc: false,
            z_index: fb.z_index,
            is_positioned: false,
            is_float: false,
            is_inline_atomic: false,
            clips_descendants: next_clip,
        });
        out.inline_run_owners
            .push((lbox.node, abs_origin, next_clip));

        for child in &lbox.children {
            collect_into_sc_layers(child, abs_origin, false, next_clip, order, styles, ext, out);
        }
    } else {
        out.inline_run_owners
            .push((lbox.node, abs_origin, active_clip));
        for child in &lbox.children {
            collect_into_sc_layers(
                child,
                abs_origin,
                false,
                active_clip,
                order,
                styles,
                ext,
                out,
            );
        }
    }
}

/// Scans non-SC subtrees (floats / inline-blocks / `z-index: auto` positioned boxes)
/// to rescue any descendant stacking contexts (`z-index: <int>`, `isolation: isolate`, etc.)
/// into the enclosing stacking context's negative/zero/positive buckets.
fn collect_escaped_scs_only<'a>(
    lbox: &'a LayoutBox,
    parent_abs: LayoutPoint,
    order: &mut usize,
    styles: &'a DocumentStyleHost,
    ext: &ExtendedStyleMap,
    out: &mut CollectedLayers<'a>,
) {
    let abs_origin = LayoutPoint {
        x: parent_abs.x + lbox.border_box.origin.x,
        y: parent_abs.y + lbox.border_box.origin.y,
    };
    let fb = classify_box(lbox, abs_origin, false, order, styles, ext);
    if fb.is_sc {
        let z = fb.z_index.unwrap_or(0);
        if z < 0 {
            out.neg_scs.push(fb);
        } else if z == 0 {
            out.zero_or_auto_pos.push(fb);
        } else {
            out.pos_scs.push(fb);
        }
        return;
    }
    for child in &lbox.children {
        collect_escaped_scs_only(child, abs_origin, order, styles, ext, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_stacking_context(
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
    is_root: bool,
    order: &mut usize,
    styles: &DocumentStyleHost,
    ext: &ExtendedStyleMap,
    runs: &BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    math_items: &[(NodeId, LayoutRect, Vec<MathDrawPrimitive>)],
    items: &mut Vec<DisplayItem>,
) {
    let abs_origin = LayoutPoint {
        x: parent_abs.x + lbox.border_box.origin.x,
        y: parent_abs.y + lbox.border_box.origin.y,
    };
    let abs_rect = LayoutRect {
        origin: abs_origin,
        size: lbox.border_box.size,
    };
    let st = styles.resolved_style(lbox.node);
    let ext_props = ext.props_ref(lbox.node);
    let opacity = st.map_or(1.0, |s| s.base.opacity);
    let z_index = st.and_then(|s| s.base.z_index);
    let push_sc = !is_root
        || z_index.is_some()
        || opacity < 0.999
        || ext_props.isolation_isolate
        || ext_props.has_backdrop_filter;

    if push_sc {
        items.push(DisplayItem::StackingContextPush {
            z_index: z_index.unwrap_or(0),
            bounds: abs_rect,
            opacity,
        });
    }

    // Layer 1: Background & borders of the stacking context element itself
    emit_box_bg_border(lbox, abs_rect, st, items);

    let sc_clip = st.and_then(|s| {
        if !matches!(s.base.overflow_x, OverflowMode::Visible)
            || !matches!(s.base.overflow_y, OverflowMode::Visible)
        {
            Some(LayoutRect::new(
                abs_origin.x + lbox.border.left,
                abs_origin.y + lbox.border.top,
                (abs_rect.size.width - lbox.border.left - lbox.border.right).max(0.0),
                (abs_rect.size.height - lbox.border.top - lbox.border.bottom).max(0.0),
            ))
        } else {
            None
        }
    });

    let mut layers = CollectedLayers::new();
    collect_into_sc_layers(
        lbox,
        parent_abs,
        true,
        sc_clip,
        order,
        styles,
        ext,
        &mut layers,
    );

    if let Some(clip_rect) = sc_clip {
        items.push(DisplayItem::ClipPush { rect: clip_rect });
    }

    // Layer 2: Negative z-index stacking contexts (ascending, then tree order)
    layers
        .neg_scs
        .sort_by_key(|f| (f.z_index.unwrap_or(0), f.tree_order));
    for sc in layers.neg_scs {
        let p_abs = LayoutPoint {
            x: sc.abs_rect.origin.x - sc.lbox.border_box.origin.x,
            y: sc.abs_rect.origin.y - sc.lbox.border_box.origin.y,
        };
        paint_stacking_context(
            sc.lbox, p_abs, false, order, styles, ext, runs, math_items, items,
        );
    }

    // Layer 3: In-flow non-positioned block backgrounds & borders
    for blk in layers.blocks {
        emit_box_bg_border(blk.lbox, blk.abs_rect, blk.resolved, items);
    }

    // Layer 4: Non-positioned floats (non-SC subtree)
    for fl in layers.floats {
        paint_non_sc_subtree(
            fl.lbox,
            LayoutPoint {
                x: fl.abs_rect.origin.x - fl.lbox.border_box.origin.x,
                y: fl.abs_rect.origin.y - fl.lbox.border_box.origin.y,
            },
            styles,
            ext,
            runs,
            math_items,
            items,
        );
    }

    // Layer 5: In-flow inline-level boxes, GlyphRuns, and MathML primitives
    for ib in layers.inline_boxes {
        paint_non_sc_subtree(
            ib.lbox,
            LayoutPoint {
                x: ib.abs_rect.origin.x - ib.lbox.border_box.origin.x,
                y: ib.abs_rect.origin.y - ib.lbox.border_box.origin.y,
            },
            styles,
            ext,
            runs,
            math_items,
            items,
        );
    }
    for (owner_id, owner_abs, owner_clip) in layers.inline_run_owners {
        let extra_clip = owner_clip.filter(|c| Some(*c) != sc_clip);
        if let Some(cr) = extra_clip {
            items.push(DisplayItem::ClipPush { rect: cr });
        }
        emit_runs_and_math(owner_id, owner_abs, styles, runs, math_items, items);
        if extra_clip.is_some() {
            items.push(DisplayItem::ClipPop);
        }
    }

    // Layer 6: Positioned `z-index: auto` & `z-index: 0` stacking contexts (tree order)
    layers.zero_or_auto_pos.sort_by_key(|f| f.tree_order);
    for item in layers.zero_or_auto_pos {
        let p_abs = LayoutPoint {
            x: item.abs_rect.origin.x - item.lbox.border_box.origin.x,
            y: item.abs_rect.origin.y - item.lbox.border_box.origin.y,
        };
        if item.is_sc {
            paint_stacking_context(
                item.lbox, p_abs, false, order, styles, ext, runs, math_items, items,
            );
        } else {
            paint_non_sc_subtree(item.lbox, p_abs, styles, ext, runs, math_items, items);
        }
    }

    // Layer 7: Positive z-index stacking contexts (ascending, then tree order)
    layers
        .pos_scs
        .sort_by_key(|f| (f.z_index.unwrap_or(0), f.tree_order));
    for sc in layers.pos_scs {
        let p_abs = LayoutPoint {
            x: sc.abs_rect.origin.x - sc.lbox.border_box.origin.x,
            y: sc.abs_rect.origin.y - sc.lbox.border_box.origin.y,
        };
        paint_stacking_context(
            sc.lbox, p_abs, false, order, styles, ext, runs, math_items, items,
        );
    }

    if sc_clip.is_some() {
        items.push(DisplayItem::ClipPop);
    }
    if push_sc {
        items.push(DisplayItem::StackingContextPop);
    }
}

fn paint_non_sc_subtree(
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
    styles: &DocumentStyleHost,
    ext: &ExtendedStyleMap,
    runs: &BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    math_items: &[(NodeId, LayoutRect, Vec<MathDrawPrimitive>)],
    items: &mut Vec<DisplayItem>,
) {
    let abs_origin = LayoutPoint {
        x: parent_abs.x + lbox.border_box.origin.x,
        y: parent_abs.y + lbox.border_box.origin.y,
    };
    let abs_rect = LayoutRect {
        origin: abs_origin,
        size: lbox.border_box.size,
    };
    let st = styles.resolved_style(lbox.node);
    emit_box_bg_border(lbox, abs_rect, st, items);

    let clipped = st.is_some_and(|s| {
        !matches!(s.base.overflow_x, OverflowMode::Visible)
            || !matches!(s.base.overflow_y, OverflowMode::Visible)
    });
    if clipped {
        let clip_rect = LayoutRect::new(
            abs_origin.x + lbox.border.left,
            abs_origin.y + lbox.border.top,
            (abs_rect.size.width - lbox.border.left - lbox.border.right).max(0.0),
            (abs_rect.size.height - lbox.border.top - lbox.border.bottom).max(0.0),
        );
        items.push(DisplayItem::ClipPush { rect: clip_rect });
    }

    emit_runs_and_math(lbox.node, abs_origin, styles, runs, math_items, items);

    for child in &lbox.children {
        let child_st = styles.resolved_style(child.node);
        if !is_stacking_context_node(child, false, child_st, ext) {
            paint_non_sc_subtree(child, abs_origin, styles, ext, runs, math_items, items);
        }
    }

    if clipped {
        items.push(DisplayItem::ClipPop);
    }
}

fn emit_box_bg_border(
    lbox: &LayoutBox,
    abs_rect: LayoutRect,
    st: Option<&ResolvedStyle>,
    items: &mut Vec<DisplayItem>,
) {
    let Some(s) = st else {
        return;
    };
    if s.visibility != VisibilityMode::Visible {
        return;
    }
    if s.base.background_color.a > 0 {
        items.push(DisplayItem::SolidRect {
            rect: abs_rect,
            color: s.base.background_color,
        });
    }
    let has_bw = lbox.border.top > 0.0
        || lbox.border.right > 0.0
        || lbox.border.bottom > 0.0
        || lbox.border.left > 0.0;
    let has_bs = !matches!(
        (
            s.border_style.top,
            s.border_style.right,
            s.border_style.bottom,
            s.border_style.left,
        ),
        (
            BorderStyle::None | BorderStyle::Hidden,
            BorderStyle::None | BorderStyle::Hidden,
            BorderStyle::None | BorderStyle::Hidden,
            BorderStyle::None | BorderStyle::Hidden,
        )
    );
    let b_color = first_visible_border_color(&s.base.border_color, &lbox.border);
    if has_bw && has_bs && b_color.a > 0 {
        items.push(DisplayItem::Border {
            rect: abs_rect,
            widths: lbox.border,
            color: b_color,
        });
    }
}

fn emit_runs_and_math(
    node: NodeId,
    abs_origin: LayoutPoint,
    styles: &DocumentStyleHost,
    runs: &BTreeMap<NodeId, Vec<ExtendedRunPlacement>>,
    math_items: &[(NodeId, LayoutRect, Vec<MathDrawPrimitive>)],
    items: &mut Vec<DisplayItem>,
) {
    let visible = styles
        .resolved_style(node)
        .is_none_or(|s| s.visibility == VisibilityMode::Visible);
    if !visible {
        return;
    }
    if let Some(node_runs) = runs.get(&node) {
        for r in node_runs {
            items.push(DisplayItem::GlyphRun {
                origin: LayoutPoint {
                    x: abs_origin.x + r.origin.x,
                    y: abs_origin.y + r.origin.y,
                },
                text: r.text.clone(),
                font_size_px: r.font_size_px,
                color: r.color,
            });
        }
    }
    for (mid, _, prims) in math_items {
        if *mid == node {
            for p in prims {
                match p {
                    MathDrawPrimitive::Text {
                        origin,
                        text,
                        font_size_px,
                        color,
                    } => items.push(DisplayItem::GlyphRun {
                        origin: LayoutPoint {
                            x: abs_origin.x + origin.x,
                            y: abs_origin.y + origin.y,
                        },
                        text: text.clone(),
                        font_size_px: *font_size_px,
                        color: *color,
                    }),
                    MathDrawPrimitive::Line {
                        start,
                        end,
                        thickness,
                        color,
                    } => items.push(DisplayItem::SolidRect {
                        rect: LayoutRect::new(
                            abs_origin.x + start.x.min(end.x),
                            abs_origin.y + start.y.min(end.y),
                            (end.x - start.x).abs().max(*thickness),
                            (end.y - start.y).abs().max(*thickness),
                        ),
                        color: *color,
                    }),
                    MathDrawPrimitive::Rect { rect, color } => items.push(DisplayItem::SolidRect {
                        rect: LayoutRect::new(
                            abs_origin.x + rect.origin.x,
                            abs_origin.y + rect.origin.y,
                            rect.size.width,
                            rect.size.height,
                        ),
                        color: *color,
                    }),
                }
            }
        }
    }
}

fn first_visible_border_color(
    c: &browser_abi::style::EdgeSizes<RgbaColor>,
    w: &browser_abi::layout::BoxEdges,
) -> RgbaColor {
    if w.top > 0.0 && c.top.a > 0 {
        c.top
    } else if w.right > 0.0 && c.right.a > 0 {
        c.right
    } else if w.bottom > 0.0 && c.bottom.a > 0 {
        c.bottom
    } else if w.left > 0.0 && c.left.a > 0 {
        c.left
    } else {
        RgbaColor::TRANSPARENT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::{BoxEdges, FormattingContextKind};
    use css_selectors::{MatchContext, parse_selector_list, query_selector_all_document};
    use dom_core::parse_html_document;

    #[test]
    fn appendix_e_paint_order_and_isolation_scoping() {
        let html = r#"<!DOCTYPE html>
<html>
<head>
<style>
  #root { width: 400px; height: 400px; }
  #iso { isolation: isolate; background-color: #111111; }
  #neg { position: relative; z-index: -1; background-color: #ff0000; }
  #pos { position: relative; z-index: 5; background-color: #00ff00; }
  #outside_blk { background-color: #0000ff; }
</style>
</head>
<body>
  <div id="root">
    <div id="outside_blk"></div>
    <div id="iso">
      <div id="neg"></div>
      <div id="pos"></div>
    </div>
  </div>
</body>
</html>"#;

        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::new();
        styles.resolve_styles(&mut tree, &[]);
        let ext = ExtendedStyleMap::extract(&tree, &styles);

        let q = |sel: &str| {
            query_selector_all_document(
                &tree,
                &parse_selector_list(sel).unwrap(),
                &MatchContext::new(),
            )[0]
        };

        let root_id = q("#root");
        let outside_id = q("#outside_blk");
        let iso_id = q("#iso");
        let neg_id = q("#neg");
        let pos_id = q("#pos");

        let mk_box = |node, x, y, w, h, children| LayoutBox {
            node,
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(x, y, w, h),
            padding: BoxEdges::default(),
            border: BoxEdges::default(),
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: w,
                height: h,
            },
            baseline: None,
            children,
        };

        let root_box = mk_box(
            root_id,
            0.0,
            0.0,
            400.0,
            400.0,
            vec![
                mk_box(outside_id, 0.0, 0.0, 100.0, 100.0, Vec::new()),
                mk_box(
                    iso_id,
                    0.0,
                    0.0,
                    200.0,
                    200.0,
                    vec![
                        mk_box(neg_id, 0.0, 0.0, 50.0, 50.0, Vec::new()),
                        mk_box(pos_id, 0.0, 0.0, 50.0, 50.0, Vec::new()),
                    ],
                ),
            ],
        );

        let dl = build_display_list_css2(
            &root_box,
            &tree,
            &styles,
            &ext,
            &BTreeMap::new(),
            &[],
            LayoutSize {
                width: 800.0,
                height: 600.0,
            },
        );

        let solid_colors: Vec<RgbaColor> = dl
            .items
            .iter()
            .filter_map(|item| match item {
                DisplayItem::SolidRect { color, .. } => Some(*color),
                _ => None,
            })
            .collect();

        // Because `#iso` has `isolation: isolate`, `#neg` (z-index: -1) is trapped inside `#iso`
        // AFTER `#outside_blk` (#0000ff) and AFTER `#iso` background (#111111), then `#pos` (#00ff00)!
        assert_eq!(
            solid_colors,
            vec![
                RgbaColor::new(0x00, 0x00, 0xff, 255), // outside_blk (Layer 3 of root)
                RgbaColor::new(0x11, 0x11, 0x11, 255), // iso bg (Layer 1 of iso SC in Layer 6 of root)
                RgbaColor::new(0xff, 0x00, 0x00, 255), // neg (Layer 2 of iso SC)
                RgbaColor::new(0x00, 0xff, 0x00, 255), // pos (Layer 7 of iso SC)
            ]
        );
    }
}
