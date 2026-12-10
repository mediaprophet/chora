use crate::display_list::build_display_list;
use crate::style_map::style_to_layout;
use browser_abi::dom::NodeId;
use browser_abi::layout::{DisplayList, FormattingContext, LayoutBox, LayoutSize};
use browser_abi::style::DisplayMode;
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind};
use layout_fc::RootLayoutDispatcher;
use layout_fc::text::TextMeasurer;
use layout_fc::types::{LayoutStyleInput, LayoutTreeModel};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Adapter exposing a `dom-core` [`DocumentTree`] + [`DocumentStyleHost`] as a [`LayoutTreeModel`].
pub struct DomLayoutTreeAdapter<'a> {
    tree: &'a DocumentTree,
    styles_map: HashMap<NodeId, LayoutStyleInput>,
    default_style: LayoutStyleInput,
}

impl<'a> DomLayoutTreeAdapter<'a> {
    pub fn new(tree: &'a DocumentTree, styles: &'a DocumentStyleHost) -> Self {
        let mut styles_map = HashMap::new();
        let default_style = LayoutStyleInput::default();

        if let Some(root_el) = tree.document_element() {
            let mut stack = vec![root_el];
            while let Some(nid) = stack.pop() {
                if let Some(node) = tree.node(nid) {
                    match &node.kind {
                        NodeKind::Element(_) => {
                            let input = styles
                                .resolved_style(nid)
                                .map(style_to_layout)
                                .unwrap_or_else(|| default_style.clone());
                            styles_map.insert(nid, input);
                            for &cid in tree.children(nid) {
                                stack.push(cid);
                            }
                        }
                        NodeKind::Text(_) => {
                            let parent_text = tree
                                .parent(nid)
                                .and_then(|pid| styles.resolved_style(pid))
                                .map(|s| style_to_layout(s).text)
                                .unwrap_or_default();
                            let input = LayoutStyleInput {
                                display: DisplayMode::Inline,
                                text: parent_text,
                                ..LayoutStyleInput::default()
                            };
                            styles_map.insert(nid, input);
                        }
                        NodeKind::Document | NodeKind::Doctype { .. } | NodeKind::Comment(_) => {
                            let input = LayoutStyleInput {
                                display: DisplayMode::None,
                                ..LayoutStyleInput::default()
                            };
                            styles_map.insert(nid, input);
                        }
                    }
                }
            }
        }

        Self {
            tree,
            styles_map,
            default_style,
        }
    }
}

impl<'a> LayoutTreeModel for DomLayoutTreeAdapter<'a> {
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
        let w = parse_dim("width").unwrap_or(300.0);
        let h = parse_dim("height").unwrap_or(150.0);
        Some(LayoutSize {
            width: w,
            height: h,
        })
    }
}

/// Combined layout box tree and flat paint display list for a rendered frame.
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutFrameOutput {
    pub root_box: LayoutBox,
    pub display_list: DisplayList,
}

/// Runs clean-room root layout + display-list generation for a styled DOM document.
pub fn layout_and_paint_document(
    tree: &DocumentTree,
    styles: &DocumentStyleHost,
    viewport: LayoutSize,
    measurer: &mut impl TextMeasurer,
) -> LayoutFrameOutput {
    let root_el = tree
        .document_element()
        .unwrap_or_else(|| tree.root_node_id());
    let adapter = DomLayoutTreeAdapter::new(tree, styles);
    let mut dispatcher = RootLayoutDispatcher::new(&adapter, measurer);
    let root_box = dispatcher.layout_root(root_el, viewport);
    let display_list = build_display_list(
        &root_box,
        tree,
        styles,
        &|nid| dispatcher.container_inline_runs(nid),
        viewport,
    );
    LayoutFrameOutput {
        root_box,
        display_list,
    }
}

/// Deterministic JSON snapshot node for layout regression verification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnapshotBoxNode {
    pub node_id: u64,
    pub tag: String,
    pub fc_kind: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub children: Vec<SnapshotBoxNode>,
}

fn round_hundredths(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

/// Converts a [`LayoutBox`] tree into a [`SnapshotBoxNode`] tree.
pub fn to_snapshot_tree(lbox: &LayoutBox, tree: &DocumentTree) -> SnapshotBoxNode {
    let tag = match tree.node(lbox.node).map(|n| &n.kind) {
        Some(NodeKind::Element(e)) => e.tag_name.clone(),
        Some(NodeKind::Text(_)) => "#text".to_string(),
        Some(NodeKind::Document) => "#document".to_string(),
        Some(NodeKind::Comment(_)) => "#comment".to_string(),
        Some(NodeKind::Doctype { .. }) => "#doctype".to_string(),
        None => "#unknown".to_string(),
    };
    let fc_kind = format!("{:?}", lbox.fc_kind);
    SnapshotBoxNode {
        node_id: lbox.node.0,
        tag,
        fc_kind,
        x: round_hundredths(lbox.border_box.origin.x),
        y: round_hundredths(lbox.border_box.origin.y),
        w: round_hundredths(lbox.border_box.size.width),
        h: round_hundredths(lbox.border_box.size.height),
        children: lbox
            .children
            .iter()
            .map(|c| to_snapshot_tree(c, tree))
            .collect(),
    }
}

/// Serializes a laid-out [`LayoutBox`] tree into canonical JSON `(node_id, tag, fc_kind, x, y, w, h)` format.
pub fn to_snapshot_json(root: &LayoutBox, tree: &DocumentTree) -> String {
    let snap = to_snapshot_tree(root, tree);
    serde_json::to_string_pretty(&snap).unwrap_or_else(|_| "{}".to_string())
}
