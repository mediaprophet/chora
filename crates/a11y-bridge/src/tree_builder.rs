use std::collections::HashMap;

use accesskit::{
    Invalid, Node as AccessNode, NodeId as AccessNodeId, Rect as AccessRect, Role, Toggled, TreeId,
    TreeInfo, TreeUpdate,
};
use browser_abi::dom::{ElementState, NodeId};
use browser_abi::layout::{LayoutBox, LayoutPoint, LayoutRect};
use browser_abi::style::DisplayMode;
use css_cascade::values::VisibilityMode;
use dom_core::{DocumentStyleHost, DocumentTree, ElementData, NodeKind};

use crate::role_map::resolve_element_role;

/// Builds a deterministic [`accesskit::TreeUpdate`] from a styled DOM tree and laid-out [`LayoutBox`] tree.
pub fn build_accessibility_tree(
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
    layout_root: &LayoutBox,
    focused: Option<NodeId>,
) -> TreeUpdate {
    let mut abs_bounds: HashMap<NodeId, AccessRect> = HashMap::new();
    collect_layout_bounds(layout_root, LayoutPoint { x: 0.0, y: 0.0 }, &mut abs_bounds);

    let root_dom_id = tree
        .document_element()
        .unwrap_or_else(|| tree.root_node_id());
    let root_access_id = AccessNodeId(root_dom_id.0);

    let mut nodes: Vec<(AccessNodeId, AccessNode)> = Vec::new();
    let mut detected_focus: Option<AccessNodeId> = focused.map(|f| AccessNodeId(f.0));

    build_node_recursive(
        tree,
        styles,
        &abs_bounds,
        root_dom_id,
        true,
        &mut nodes,
        &mut detected_focus,
    );

    if nodes.is_empty() {
        let mut fallback_root = AccessNode::new(Role::RootWebArea);
        if let Some(bounds) = abs_bounds.get(&root_dom_id) {
            fallback_root.set_bounds(*bounds);
        }
        nodes.push((root_access_id, fallback_root));
    }

    let focus_id = detected_focus
        .filter(|fid| nodes.iter().any(|(id, _)| id == fid))
        .unwrap_or(root_access_id);

    TreeUpdate {
        nodes,
        tree: Some(TreeInfo::new(root_access_id)),
        tree_id: TreeId::ROOT,
        focus: focus_id,
    }
}

fn collect_layout_bounds(
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
    out: &mut HashMap<NodeId, AccessRect>,
) {
    let abs_x = parent_abs.x + lbox.border_box.origin.x;
    let abs_y = parent_abs.y + lbox.border_box.origin.y;
    let rect = AccessRect {
        x0: f64::from(abs_x),
        y0: f64::from(abs_y),
        x1: f64::from(abs_x + lbox.border_box.size.width.max(0.0)),
        y1: f64::from(abs_y + lbox.border_box.size.height.max(0.0)),
    };
    out.insert(lbox.node, rect);

    let origin = LayoutPoint { x: abs_x, y: abs_y };
    for child in &lbox.children {
        collect_layout_bounds(child, origin, out);
    }
}

fn is_node_hidden(tree: &DocumentTree, styles: &DocumentStyleHost, id: NodeId) -> bool {
    let Some(node) = tree.node(id) else {
        return true;
    };
    if let Some(resolved) = styles.resolved_style(id)
        && (resolved.base.display == DisplayMode::None
            || resolved.visibility != VisibilityMode::Visible)
    {
        return true;
    }
    match &node.kind {
        NodeKind::Element(el) => {
            if el.attr("hidden").is_some()
                || el
                    .attr("aria-hidden")
                    .is_some_and(|v| v.eq_ignore_ascii_case("true"))
            {
                return true;
            }
            matches!(
                el.tag_name.to_ascii_lowercase().as_str(),
                "head" | "style" | "script" | "title" | "meta" | "link" | "template"
            )
        }
        NodeKind::Comment(_) | NodeKind::Doctype { .. } => true,
        NodeKind::Text(_) | NodeKind::Document => false,
    }
}

fn build_node_recursive(
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
    abs_bounds: &HashMap<NodeId, AccessRect>,
    id: NodeId,
    is_root: bool,
    out: &mut Vec<(AccessNodeId, AccessNode)>,
    detected_focus: &mut Option<AccessNodeId>,
) -> Option<AccessNodeId> {
    if !is_root && is_node_hidden(tree, styles, id) {
        return None;
    }
    let dom_node = tree.node(id)?;
    let access_id = AccessNodeId(id.0);

    match &dom_node.kind {
        NodeKind::Text(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return None;
            }
            let mut node = AccessNode::new(Role::TextRun);
            node.set_value(trimmed.to_string());
            if let Some(bounds) = abs_bounds.get(&id) {
                node.set_bounds(*bounds);
            }
            out.push((access_id, node));
            Some(access_id)
        }
        NodeKind::Element(el) => {
            let (mut role, level) = resolve_element_role(el);
            if is_root && el.tag_name.eq_ignore_ascii_case("html") {
                role = Role::RootWebArea;
            }
            let mut node = AccessNode::new(role);
            if let Some(lvl) = level {
                node.set_level(lvl);
            }
            if let Some(bounds) = abs_bounds.get(&id) {
                node.set_bounds(*bounds);
            }

            apply_accessible_name(tree, styles, id, el, role, &mut node);
            apply_element_states(el, &mut node, access_id, detected_focus);

            let mut child_ids = Vec::new();
            for &cid in tree.children(id) {
                if let Some(child_access_id) =
                    build_node_recursive(tree, styles, abs_bounds, cid, false, out, detected_focus)
                {
                    child_ids.push(child_access_id);
                }
            }
            if !child_ids.is_empty() {
                node.set_children(child_ids);
            }
            out.push((access_id, node));
            Some(access_id)
        }
        NodeKind::Document => {
            let mut node = AccessNode::new(Role::RootWebArea);
            let mut child_ids = Vec::new();
            for &cid in tree.children(id) {
                if let Some(child_access_id) =
                    build_node_recursive(tree, styles, abs_bounds, cid, false, out, detected_focus)
                {
                    child_ids.push(child_access_id);
                }
            }
            if !child_ids.is_empty() {
                node.set_children(child_ids);
            }
            out.push((access_id, node));
            Some(access_id)
        }
        NodeKind::Comment(_) | NodeKind::Doctype { .. } => None,
    }
}

fn apply_accessible_name(
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
    id: NodeId,
    el: &ElementData,
    role: Role,
    node: &mut AccessNode,
) {
    if let Some(label) = el
        .attr("aria-label")
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        node.set_label(label.to_string());
        return;
    }
    if role == Role::Image
        && let Some(alt) = el.attr("alt")
    {
        node.set_label(alt.to_string());
        return;
    }
    if matches!(
        role,
        Role::Button
            | Role::Link
            | Role::Heading
            | Role::Label
            | Role::CheckBox
            | Role::RadioButton
            | Role::ListItem
            | Role::Cell
            | Role::ColumnHeader
            | Role::RowHeader
            | Role::Tab
            | Role::MenuItem
    ) {
        let mut buf = String::new();
        collect_descendant_text(tree, styles, id, &mut buf);
        let collapsed = buf.split_whitespace().collect::<Vec<_>>().join(" ");
        if !collapsed.is_empty() {
            node.set_label(collapsed);
            return;
        }
    }
    if let Some(val) = el.attr("value").filter(|v| !v.is_empty())
        && matches!(
            role,
            Role::Button
                | Role::TextInput
                | Role::SearchInput
                | Role::EmailInput
                | Role::UrlInput
                | Role::NumberInput
        )
    {
        if role == Role::Button {
            node.set_label(val.to_string());
        } else {
            node.set_value(val.to_string());
        }
        return;
    }
    if let Some(title) = el.attr("title").map(str::trim).filter(|s| !s.is_empty()) {
        node.set_label(title.to_string());
    }
}

fn collect_descendant_text(
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
    id: NodeId,
    out: &mut String,
) {
    for &cid in tree.children(id) {
        if is_node_hidden(tree, styles, cid) {
            continue;
        }
        if let Some(node) = tree.node(cid) {
            match &node.kind {
                NodeKind::Text(t) => {
                    if !out.is_empty() && !t.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(t);
                }
                NodeKind::Element(el) => {
                    if el.tag_name.eq_ignore_ascii_case("img")
                        && let Some(alt) = el.attr("alt")
                    {
                        if !out.is_empty() && !alt.is_empty() {
                            out.push(' ');
                        }
                        out.push_str(alt);
                    } else {
                        collect_descendant_text(tree, styles, cid, out);
                    }
                }
                _ => {}
            }
        }
    }
}

fn apply_element_states(
    el: &ElementData,
    node: &mut AccessNode,
    access_id: AccessNodeId,
    detected_focus: &mut Option<AccessNodeId>,
) {
    if el.state.contains(ElementState::DISABLED)
        || el.attr("disabled").is_some()
        || el
            .attr("aria-disabled")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        node.set_disabled();
    }

    if el.state.contains(ElementState::CHECKED)
        || el.attr("checked").is_some()
        || el
            .attr("aria-checked")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        node.set_toggled(Toggled::True);
    } else if el
        .attr("aria-checked")
        .is_some_and(|v| v.eq_ignore_ascii_case("mixed"))
    {
        node.set_toggled(Toggled::Mixed);
    } else if el.tag_name.eq_ignore_ascii_case("input")
        && matches!(
            el.attr("type").map(|t| t.to_ascii_lowercase()).as_deref(),
            Some("checkbox" | "radio")
        )
    {
        node.set_toggled(Toggled::False);
    }

    if el.state.contains(ElementState::READ_ONLY)
        || el.attr("readonly").is_some()
        || el
            .attr("aria-readonly")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        node.set_read_only();
    }

    if el.state.contains(ElementState::REQUIRED)
        || el.attr("required").is_some()
        || el
            .attr("aria-required")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        node.set_required();
    }

    if el.state.contains(ElementState::INVALID)
        || el
            .attr("aria-invalid")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        node.set_invalid(Invalid::True);
    }

    if detected_focus.is_none() && el.state.contains(ElementState::FOCUS) {
        *detected_focus = Some(access_id);
    }
}

/// Helper converting a [`LayoutRect`] into an [`accesskit::Rect`].
#[inline]
pub fn layout_rect_to_accesskit(r: LayoutRect) -> AccessRect {
    AccessRect {
        x0: f64::from(r.origin.x),
        y0: f64::from(r.origin.y),
        x1: f64::from(r.origin.x + r.size.width.max(0.0)),
        y1: f64::from(r.origin.y + r.size.height.max(0.0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::{BoxEdges, FormattingContextKind, LayoutSize};
    use css_cascade::media_supports::MediaEnvironment;
    use dom_core::parse_html_document;

    fn find_by_tag(tree: &DocumentTree, tag: &str) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut stack = vec![tree.root_node_id()];
        while let Some(id) = stack.pop() {
            if let Some(node) = tree.node(id)
                && let NodeKind::Element(el) = &node.kind
                && el.tag_name.eq_ignore_ascii_case(tag)
            {
                out.push(id);
            }
            for &c in tree.children(id).iter().rev() {
                stack.push(c);
            }
        }
        out
    }

    #[test]
    fn builds_landmark_tree_with_bounds_states_and_pruning() {
        let html = r#"<!DOCTYPE html>
<html>
<head><style>.hidden-box { display: none; }</style></head>
<body>
  <header><h1>Wikipedia Clean-Room</h1></header>
  <nav aria-label="Primary"><a href="/wiki/Rust">Rust</a></nav>
  <main>
    <article>
      <p>Clean-room rendering.</p>
      <button disabled>Submit</button>
      <input type="checkbox" checked aria-label="Agree" />
      <img src="x.png" alt="Logo" />
      <div class="hidden-box"><button>Ghost</button></div>
      <div aria-hidden="true">HiddenARIA</div>
    </article>
  </main>
  <footer>End</footer>
</body>
</html>"#;

        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::with_media(MediaEnvironment::default());
        styles.resolve_styles(&mut tree, &[]);

        let html_id = tree.document_element().unwrap();
        let btn_id = find_by_tag(&tree, "button")[0];
        let chk_id = find_by_tag(&tree, "input")[0];
        let h1_id = find_by_tag(&tree, "h1")[0];
        let nav_id = find_by_tag(&tree, "nav")[0];
        let img_id = find_by_tag(&tree, "img")[0];
        tree.set_element_state(chk_id, ElementState::CHECKED | ElementState::FOCUS);

        let dummy_box =
            |id: NodeId, x: f32, y: f32, w: f32, h: f32, children: Vec<LayoutBox>| LayoutBox {
                node: id,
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
        let layout_root = dummy_box(
            html_id,
            0.0,
            0.0,
            800.0,
            600.0,
            vec![
                dummy_box(h1_id, 10.0, 10.0, 300.0, 40.0, vec![]),
                dummy_box(nav_id, 10.0, 60.0, 200.0, 30.0, vec![]),
                dummy_box(btn_id, 10.0, 120.0, 90.0, 32.0, vec![]),
                dummy_box(chk_id, 110.0, 120.0, 18.0, 18.0, vec![]),
                dummy_box(img_id, 140.0, 120.0, 48.0, 48.0, vec![]),
            ],
        );

        let update = build_accessibility_tree(&tree, &styles, &layout_root, None);
        assert_eq!(update.focus, AccessNodeId(chk_id.0));

        let find_node = |nid: NodeId| {
            update
                .nodes
                .iter()
                .find(|(id, _)| *id == AccessNodeId(nid.0))
                .map(|(_, n)| n)
        };

        let h1 = find_node(h1_id).unwrap();
        assert_eq!(h1.role(), Role::Heading);
        assert_eq!(h1.level(), Some(1));
        assert_eq!(h1.label(), Some("Wikipedia Clean-Room"));
        assert_eq!(
            h1.bounds(),
            Some(AccessRect {
                x0: 10.0,
                y0: 10.0,
                x1: 310.0,
                y1: 50.0,
            })
        );

        let nav = find_node(nav_id).unwrap();
        assert_eq!(nav.role(), Role::Navigation);
        assert_eq!(nav.label(), Some("Primary"));

        let btn = find_node(btn_id).unwrap();
        assert_eq!(btn.role(), Role::Button);
        assert!(btn.is_disabled());
        assert_eq!(btn.label(), Some("Submit"));

        let chk = find_node(chk_id).unwrap();
        assert_eq!(chk.role(), Role::CheckBox);
        assert_eq!(chk.toggled(), Some(Toggled::True));
        assert_eq!(chk.label(), Some("Agree"));

        let img = find_node(img_id).unwrap();
        assert_eq!(img.role(), Role::Image);
        assert_eq!(img.label(), Some("Logo"));

        // `display: none` and `aria-hidden="true"` nodes are pruned
        assert!(!update.nodes.iter().any(|(_, n)| n.label() == Some("Ghost")));
        assert!(
            !update
                .nodes
                .iter()
                .any(|(_, n)| n.value() == Some("HiddenARIA"))
        );
    }

    #[test]
    fn maps_aria_role_override_table_list_and_form_validation_states() {
        let html = r#"<!DOCTYPE html>
<html><body>
  <div role="heading" aria-level="3">ARIA Heading</div>
  <input type="text" required readonly aria-invalid="true" value="bad" />
  <table><tr><th>Name</th><td>Alice</td></tr></table>
  <ul><li>Item</li></ul>
</body></html>"#;

        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::with_media(MediaEnvironment::default());
        styles.resolve_styles(&mut tree, &[]);

        let root = tree.document_element().unwrap();
        let layout_root = LayoutBox {
            node: root,
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(0.0, 0.0, 400.0, 300.0),
            padding: BoxEdges::default(),
            border: BoxEdges::default(),
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: 400.0,
                height: 300.0,
            },
            baseline: None,
            children: vec![],
        };

        let update = build_accessibility_tree(&tree, &styles, &layout_root, None);
        assert!(
            update
                .nodes
                .iter()
                .any(|(_, n)| n.role() == Role::Heading && n.level() == Some(3))
        );
        assert!(update.nodes.iter().any(|(_, n)| n.role() == Role::TextInput
            && n.is_required()
            && n.is_read_only()
            && n.invalid() == Some(Invalid::True)
            && n.value() == Some("bad")));
        assert!(update.nodes.iter().any(|(_, n)| n.role() == Role::Table));
        assert!(
            update
                .nodes
                .iter()
                .any(|(_, n)| n.role() == Role::ColumnHeader)
        );
        assert!(update.nodes.iter().any(|(_, n)| n.role() == Role::Cell));
        assert!(update.nodes.iter().any(|(_, n)| n.role() == Role::List));
        assert!(update.nodes.iter().any(|(_, n)| n.role() == Role::ListItem));
    }
}
