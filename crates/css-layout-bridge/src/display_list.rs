use browser_abi::dom::NodeId;
use browser_abi::layout::{
    DisplayItem, DisplayList, LayoutBox, LayoutPoint, LayoutRect, LayoutSize,
};
use browser_abi::style::{OverflowMode, RgbaColor};
use css_cascade::computed::ResolvedStyle;
use css_cascade::values::{BorderStyle, VisibilityMode};
use dom_core::{DocumentStyleHost, DocumentTree};
use layout_fc::types::InlineRunPlacement;

/// Emits a flat paint-ordered [`DisplayList`] from a laid-out [`LayoutBox`] tree,
/// [`DocumentStyleHost`], and recorded [`InlineRunPlacement`] text runs.
pub fn build_display_list<'a>(
    root: &LayoutBox,
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
    runs_lookup: &impl Fn(NodeId) -> &'a [InlineRunPlacement],
    viewport: LayoutSize,
) -> DisplayList {
    let mut items = Vec::new();
    if let Some(canvas_bg) = resolve_canvas_background(root, tree, styles) {
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(0.0, 0.0, viewport.width, viewport.height),
            color: canvas_bg,
        });
    }
    emit_box_recursive(
        root,
        LayoutPoint { x: 0.0, y: 0.0 },
        tree,
        styles,
        runs_lookup,
        &mut items,
    );
    DisplayList { items, viewport }
}

/// CSS Backgrounds & Borders Level 3 §2.11.2:
/// Propagate the root element (`<html>`) background, or if transparent, the `<body>`
/// element's background, to the full viewport canvas.
fn resolve_canvas_background(
    root: &LayoutBox,
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
) -> Option<RgbaColor> {
    let is_doc_or_html = tree.node(root.node).is_some_and(|n| match &n.kind {
        dom_core::NodeKind::Document => true,
        dom_core::NodeKind::Element(el) => el.tag_name.eq_ignore_ascii_case("html"),
        _ => false,
    });
    if !is_doc_or_html {
        return None;
    }
    if let Some(st) = styles.resolved_style(root.node)
        && st.base.background_color.a > 0
    {
        return Some(st.base.background_color);
    }
    let mut stack: Vec<&LayoutBox> = root.children.iter().rev().collect();
    while let Some(child) = stack.pop() {
        if let Some(node) = tree.node(child.node)
            && let dom_core::NodeKind::Element(el) = &node.kind
        {
            if el.tag_name.eq_ignore_ascii_case("html")
                && let Some(st) = styles.resolved_style(child.node)
                && st.base.background_color.a > 0
            {
                return Some(st.base.background_color);
            }
            if el.tag_name.eq_ignore_ascii_case("body")
                && let Some(st) = styles.resolved_style(child.node)
                && st.base.background_color.a > 0
            {
                return Some(st.base.background_color);
            }
        }
        for c in child.children.iter().rev() {
            stack.push(c);
        }
    }
    None
}

fn emit_box_recursive<'a>(
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
    runs_lookup: &impl Fn(NodeId) -> &'a [InlineRunPlacement],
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

    let resolved: Option<&ResolvedStyle> = styles.resolved_style(lbox.node);
    let (visible, opacity, z_index, bg, border_color, border_style, ox, oy, text_color) =
        if let Some(st) = resolved {
            (
                st.visibility == VisibilityMode::Visible,
                st.base.opacity,
                st.base.z_index,
                st.base.background_color,
                st.base.border_color,
                st.border_style,
                st.base.overflow_x,
                st.base.overflow_y,
                st.base.color,
            )
        } else {
            (
                true,
                1.0,
                None,
                RgbaColor::TRANSPARENT,
                browser_abi::style::EdgeSizes::all(RgbaColor::TRANSPARENT),
                browser_abi::style::EdgeSizes::all(BorderStyle::None),
                OverflowMode::Visible,
                OverflowMode::Visible,
                RgbaColor::BLACK,
            )
        };

    let pushed_stacking = z_index.is_some() || opacity < 0.999;
    if pushed_stacking {
        items.push(DisplayItem::StackingContextPush {
            z_index: z_index.unwrap_or(0),
            bounds: abs_rect,
            opacity,
        });
    }

    if visible {
        if bg.a > 0 {
            items.push(DisplayItem::SolidRect {
                rect: abs_rect,
                color: bg,
            });
        }

        let has_border_w = lbox.border.top > 0.0
            || lbox.border.right > 0.0
            || lbox.border.bottom > 0.0
            || lbox.border.left > 0.0;
        let has_border_style = !matches!(
            (
                border_style.top,
                border_style.right,
                border_style.bottom,
                border_style.left
            ),
            (
                BorderStyle::None | BorderStyle::Hidden,
                BorderStyle::None | BorderStyle::Hidden,
                BorderStyle::None | BorderStyle::Hidden,
                BorderStyle::None | BorderStyle::Hidden
            )
        );
        let b_color = first_visible_border_color(&border_color);
        if has_border_w && (has_border_style || b_color.a > 0) && b_color.a > 0 {
            items.push(DisplayItem::Border {
                rect: abs_rect,
                widths: lbox.border,
                color: b_color,
            });
        }
    }

    let clipped = !matches!(ox, OverflowMode::Visible) || !matches!(oy, OverflowMode::Visible);
    if clipped {
        let clip_rect = LayoutRect::new(
            abs_origin.x + lbox.border.left,
            abs_origin.y + lbox.border.top,
            (abs_rect.size.width - lbox.border.left - lbox.border.right).max(0.0),
            (abs_rect.size.height - lbox.border.top - lbox.border.bottom).max(0.0),
        );
        items.push(DisplayItem::ClipPush { rect: clip_rect });
    }

    // Emit inline glyph runs owned by this box (if any)
    if visible {
        for run in runs_lookup(lbox.node) {
            let run_color = tree
                .parent(run.node)
                .and_then(|pid| styles.resolved_style(pid))
                .map(|s| s.base.color)
                .unwrap_or(text_color);
            items.push(DisplayItem::GlyphRun {
                origin: LayoutPoint {
                    x: abs_origin.x + run.origin.x,
                    y: abs_origin.y + run.origin.y,
                },
                text: run.text.clone(),
                font_size_px: run.font_size_px,
                color: run_color,
            });
        }
    }

    // Sort children by stacking z-index (stable sort preserves DOM order for equal/auto z-index)
    let mut sorted_children: Vec<&LayoutBox> = lbox.children.iter().collect();
    sorted_children.sort_by_key(|c| {
        styles
            .resolved_style(c.node)
            .and_then(|s| s.base.z_index)
            .unwrap_or(0)
    });

    for child in sorted_children {
        emit_box_recursive(child, abs_origin, tree, styles, runs_lookup, items);
    }

    if clipped {
        items.push(DisplayItem::ClipPop);
    }
    if pushed_stacking {
        items.push(DisplayItem::StackingContextPop);
    }
}

fn first_visible_border_color(c: &browser_abi::style::EdgeSizes<RgbaColor>) -> RgbaColor {
    if c.top.a > 0 {
        c.top
    } else if c.right.a > 0 {
        c.right
    } else if c.bottom.a > 0 {
        c.bottom
    } else {
        c.left
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::{BoxEdges, FormattingContextKind};
    use css_cascade::media_supports::MediaEnvironment;
    use dom_core::parse_html_document;

    #[test]
    fn emits_stacking_clip_solid_border_and_glyph_runs() {
        let mut doc = parse_html_document(
            r#"<html><body><div id="card" style="background-color: #112233; border: 2px solid #445566; overflow: hidden; opacity: 0.9; z-index: 3;">Hello</div></body></html>"#,
        );
        let mut styles = DocumentStyleHost::with_media(MediaEnvironment::default());
        styles.resolve_styles(&mut doc, &[]);

        let body_id = doc
            .children(doc.document_element().unwrap())
            .iter()
            .copied()
            .find(|&id| {
                doc.node(id).is_some_and(
                    |n| matches!(&n.kind, dom_core::NodeKind::Element(e) if e.tag_name == "body"),
                )
            })
            .unwrap();
        let card_id = doc.children(body_id)[0];
        let text_id = doc.children(card_id)[0];

        let root_box = LayoutBox {
            node: card_id,
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(10.0, 20.0, 200.0, 60.0),
            padding: BoxEdges::default(),
            border: BoxEdges {
                top: 2.0,
                right: 2.0,
                bottom: 2.0,
                left: 2.0,
            },
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: 196.0,
                height: 56.0,
            },
            baseline: None,
            children: Vec::new(),
        };

        let run = [InlineRunPlacement {
            node: text_id,
            origin: LayoutPoint { x: 4.0, y: 18.0 },
            text: "Hello".to_string(),
            font_size_px: 16.0,
        }];
        let empty: [InlineRunPlacement; 0] = [];
        let dl = build_display_list(
            &root_box,
            &doc,
            &styles,
            &|nid| if nid == card_id { &run } else { &empty },
            LayoutSize {
                width: 800.0,
                height: 600.0,
            },
        );

        assert!(matches!(
            dl.items.first(),
            Some(DisplayItem::StackingContextPush { z_index: 3, .. })
        ));
        assert!(
            dl.items
                .iter()
                .any(|i| matches!(i, DisplayItem::SolidRect { .. }))
        );
        assert!(
            dl.items
                .iter()
                .any(|i| matches!(i, DisplayItem::Border { .. }))
        );
        assert!(
            dl.items
                .iter()
                .any(|i| matches!(i, DisplayItem::ClipPush { .. }))
        );
        assert!(dl.items.iter().any(|i| matches!(
            i,
            DisplayItem::GlyphRun { text, origin, .. }
            if text == "Hello" && (origin.x - 14.0).abs() < 0.01 && (origin.y - 38.0).abs() < 0.01
        )));
        assert!(matches!(
            dl.items.last(),
            Some(DisplayItem::StackingContextPop)
        ));
    }
}
