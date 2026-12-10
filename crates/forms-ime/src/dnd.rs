//! HTML5 Drag-and-Drop controller (`draggable="true"`, drag events, internal
//! data transfer, and OS `winit` file hover/drop handling).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use browser_abi::dom::{DispatchEvent, EventDispatch, EventTargetId, NodeId};
use browser_abi::layout::{LayoutBox, LayoutPoint};
use dom_core::DocumentTree;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::controls::{ControlKind, FormControlRegistry, InputKind, SelectedFile};
use crate::selection::TextSelectionState;

/// Drag-and-drop drop effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DropEffect {
    #[default]
    None,
    Copy,
    Move,
    Link,
}

/// File dropped from the OS windowing layer (`winit::event::WindowEvent::DroppedFile`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DroppedFileInfo {
    pub path: PathBuf,
    pub name: String,
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

/// HTML5 `DataTransfer` payload carried during a drag session.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DragPayload {
    pub text_plain: Option<String>,
    pub text_uri_list: Option<String>,
    pub custom_mime: BTreeMap<String, Vec<u8>>,
    pub files: Vec<DroppedFileInfo>,
}

/// Active drag session state.
#[derive(Clone, Debug, PartialEq)]
pub struct DragSession {
    pub source_node: Option<NodeId>,
    pub payload: DragPayload,
    pub current_target: Option<NodeId>,
    pub cursor_x: f32,
    pub cursor_y: f32,
    pub drop_effect: DropEffect,
}

/// Outcome of a drop operation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropOutcome {
    pub target_node: Option<NodeId>,
    pub drop_effect: DropEffect,
    pub mutated_control: bool,
    pub attached_files: usize,
}

/// Errors emitted by drag-and-drop operations.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum DragDropError {
    #[error("element {0:?} does not have draggable=\"true\"")]
    NotDraggable(NodeId),
    #[error("no active drag session")]
    NoActiveSession,
}

/// Controller for HTML5 `draggable="true"` sessions and OS `winit` file drops.
#[derive(Clone, Debug, Default)]
pub struct DragDropController {
    active: Option<DragSession>,
    hovered_os_files: Vec<PathBuf>,
}

impl DragDropController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_session(&self) -> Option<&DragSession> {
        self.active.as_ref()
    }

    pub fn hovered_os_files(&self) -> &[PathBuf] {
        &self.hovered_os_files
    }

    /// Checks whether `node` has `draggable="true"` (or is an `<a href>`).
    pub fn is_element_draggable(tree: &DocumentTree, node: NodeId) -> bool {
        let Some(el) = tree.node(node).and_then(|n| n.as_element_data()) else {
            return false;
        };
        if el
            .attr("draggable")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
        {
            return true;
        }
        el.tag_name.eq_ignore_ascii_case("a") && el.attr("href").is_some()
    }

    /// Starts an internal HTML5 drag session from `source_node` and dispatches `dragstart`.
    pub fn start_drag(
        &mut self,
        tree: &mut DocumentTree,
        source_node: NodeId,
        payload: DragPayload,
        x: f32,
        y: f32,
    ) -> Result<(), DragDropError> {
        if !Self::is_element_draggable(tree, source_node) {
            return Err(DragDropError::NotDraggable(source_node));
        }
        self.active = Some(DragSession {
            source_node: Some(source_node),
            payload,
            current_target: Some(source_node),
            cursor_x: x,
            cursor_y: y,
            drop_effect: DropEffect::Copy,
        });
        let mut ev =
            DispatchEvent::new("dragstart", EventTargetId(source_node.0), true, true, true);
        tree.dispatch_event(&mut ev);
        Ok(())
    }

    /// Updates cursor position during drag, hit-testing `layout_root` and firing
    /// `dragenter` / `dragleave` / `dragover`.
    pub fn drag_over(
        &mut self,
        tree: &mut DocumentTree,
        layout_root: &LayoutBox,
        x: f32,
        y: f32,
    ) -> Result<Option<NodeId>, DragDropError> {
        let Some(session) = self.active.as_mut() else {
            return Err(DragDropError::NoActiveSession);
        };
        session.cursor_x = x;
        session.cursor_y = y;

        let next_target = hit_test_box(layout_root, LayoutPoint::default(), x, y);
        let prev_target = session.current_target;
        session.current_target = next_target;

        if prev_target != next_target {
            if let Some(prev) = prev_target {
                let mut leave =
                    DispatchEvent::new("dragleave", EventTargetId(prev.0), true, false, true);
                tree.dispatch_event(&mut leave);
            }
            if let Some(next) = next_target {
                let mut enter =
                    DispatchEvent::new("dragenter", EventTargetId(next.0), true, true, true);
                tree.dispatch_event(&mut enter);
            }
        }
        if let Some(target) = next_target {
            let mut over =
                DispatchEvent::new("dragover", EventTargetId(target.0), true, true, true);
            tree.dispatch_event(&mut over);
        }
        Ok(next_target)
    }

    /// Completes the active drag session at `(x, y)`, dispatching `drop` & `dragend` and
    /// applying text or file drop mutations when targeting editable controls or `<input type="file">`.
    pub fn drop(
        &mut self,
        tree: &mut DocumentTree,
        layout_root: &LayoutBox,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        x: f32,
        y: f32,
    ) -> Result<DropOutcome, DragDropError> {
        let target = self.drag_over(tree, layout_root, x, y)?;
        let session = self.active.take().ok_or(DragDropError::NoActiveSession)?;

        let mut mutated_control = false;
        let mut attached_files = 0usize;

        if let Some(target_node) = target {
            let mut drop_ev =
                DispatchEvent::new("drop", EventTargetId(target_node.0), true, true, true);
            let not_prevented = tree.dispatch_event(&mut drop_ev);
            let _ = not_prevented;

            if let Some(ctrl) = controls.get(target_node).cloned() {
                if matches!(ctrl.kind, ControlKind::Input(InputKind::File))
                    && !session.payload.files.is_empty()
                    && !ctrl.is_effectively_disabled()
                {
                    let selected_files: Vec<SelectedFile> = session
                        .payload
                        .files
                        .iter()
                        .map(|f| SelectedFile {
                            name: f.name.clone(),
                            mime_type: f.mime_type.clone(),
                            bytes: f.bytes.clone(),
                        })
                        .collect();
                    attached_files = selected_files.len();
                    if controls
                        .set_files(tree, target_node, selected_files)
                        .is_ok()
                    {
                        mutated_control = true;
                    }
                } else if ctrl.is_text_editable()
                    && let Some(text_drop) = &session.payload.text_plain
                {
                    let (next_val, _) = selection.replace_selection(
                        target_node,
                        &ctrl.value,
                        text_drop,
                        ctrl.maxlength,
                    );
                    if controls.set_value(tree, target_node, &next_val).is_ok() {
                        mutated_control = true;
                    }
                }
            }
        }

        if let Some(src) = session.source_node {
            let mut end_ev = DispatchEvent::new("dragend", EventTargetId(src.0), true, false, true);
            tree.dispatch_event(&mut end_ev);
        }

        Ok(DropOutcome {
            target_node: target,
            drop_effect: session.drop_effect,
            mutated_control,
            attached_files,
        })
    }

    /// Cancels an active drag session and dispatches `dragend`.
    pub fn cancel_drag(&mut self, tree: &mut DocumentTree) {
        if let Some(session) = self.active.take()
            && let Some(src) = session.source_node
        {
            let mut end_ev = DispatchEvent::new("dragend", EventTargetId(src.0), true, false, true);
            tree.dispatch_event(&mut end_ev);
        }
    }

    /// Handles `winit::event::WindowEvent::HoveredFile`.
    pub fn handle_winit_hovered_file(&mut self, path: PathBuf) {
        if !self.hovered_os_files.contains(&path) {
            self.hovered_os_files.push(path);
        }
    }

    /// Handles `winit::event::WindowEvent::HoveredFileCancelled`.
    pub fn handle_winit_hovered_file_cancelled(&mut self) {
        self.hovered_os_files.clear();
    }

    /// Handles `winit::event::WindowEvent::DroppedFile` by attaching file metadata and
    /// routing a drop to `target_x, target_y` (or `<input type="file">` under the pointer).
    #[allow(clippy::too_many_arguments)]
    pub fn handle_winit_dropped_file(
        &mut self,
        tree: &mut DocumentTree,
        layout_root: &LayoutBox,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        path: &Path,
        bytes: Vec<u8>,
        target_x: f32,
        target_y: f32,
    ) -> DropOutcome {
        self.hovered_os_files.clear();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file")
            .to_string();
        let mime_type = guess_mime_from_ext(path);
        let file_info = DroppedFileInfo {
            path: path.to_path_buf(),
            name: name.clone(),
            mime_type,
            bytes,
        };

        self.active = Some(DragSession {
            source_node: None,
            payload: DragPayload {
                text_plain: Some(name),
                text_uri_list: Some(format!("file://{}", path.display())),
                custom_mime: BTreeMap::new(),
                files: vec![file_info],
            },
            current_target: None,
            cursor_x: target_x,
            cursor_y: target_y,
            drop_effect: DropEffect::Copy,
        });

        self.drop(tree, layout_root, controls, selection, target_x, target_y)
            .unwrap_or(DropOutcome {
                target_node: None,
                drop_effect: DropEffect::None,
                mutated_control: false,
                attached_files: 0,
            })
    }
}

fn guess_mime_from_ext(path: &Path) -> String {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png".to_string(),
        Some("jpg" | "jpeg") => "image/jpeg".to_string(),
        Some("txt" | "md") => "text/plain".to_string(),
        Some("html" | "htm") => "text/html".to_string(),
        Some("json") => "application/json".to_string(),
        Some("pdf") => "application/pdf".to_string(),
        _ => "application/octet-stream".to_string(),
    }
}

fn hit_test_box(lbox: &LayoutBox, parent_abs: LayoutPoint, x: f32, y: f32) -> Option<NodeId> {
    let abs_x = parent_abs.x + lbox.border_box.origin.x;
    let abs_y = parent_abs.y + lbox.border_box.origin.y;
    let origin = LayoutPoint { x: abs_x, y: abs_y };
    for child in lbox.children.iter().rev() {
        if let Some(hit) = hit_test_box(child, origin, x, y) {
            return Some(hit);
        }
    }
    if x >= abs_x
        && x <= abs_x + lbox.border_box.size.width
        && y >= abs_y
        && y <= abs_y + lbox.border_box.size.height
    {
        Some(lbox.node)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::{BoxEdges, FormattingContextKind, LayoutRect, LayoutSize};
    use dom_core::parse_html_document;
    use std::sync::{Arc, Mutex};

    fn find_by_id(tree: &DocumentTree, target_id: &str) -> NodeId {
        let mut stack = vec![tree.root_node_id()];
        while let Some(id) = stack.pop() {
            if let Some(el) = tree.node(id).and_then(|n| n.as_element_data())
                && el.id() == Some(target_id)
            {
                return id;
            }
            for &c in tree.children(id).iter().rev() {
                stack.push(c);
            }
        }
        panic!("missing #{target_id}");
    }

    fn mk_box(node: NodeId, x: f32, y: f32, w: f32, h: f32, children: Vec<LayoutBox>) -> LayoutBox {
        LayoutBox {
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
        }
    }

    #[test]
    fn html5_draggable_and_os_file_drop_dispatch_events_and_mutate_controls() {
        let html = r#"<!DOCTYPE html>
<html><body>
  <div id="src" draggable="true">Drag me</div>
  <div id="not-drag">No drag</div>
  <input id="target-txt" type="text" value="Hello " />
  <input id="target-file" type="file" />
</body></html>"#;

        let mut tree = parse_html_document(html);
        let mut controls = FormControlRegistry::new();
        controls.sync_from_dom(&mut tree);
        let mut selection = TextSelectionState::new();

        let src = find_by_id(&tree, "src");
        let not_drag = find_by_id(&tree, "not-drag");
        let target_txt = find_by_id(&tree, "target-txt");
        let target_file = find_by_id(&tree, "target-file");
        let root_el = tree.document_element().unwrap();

        let layout_root = mk_box(
            root_el,
            0.0,
            0.0,
            800.0,
            600.0,
            vec![
                mk_box(src, 10.0, 10.0, 100.0, 30.0, vec![]),
                mk_box(target_txt, 10.0, 60.0, 200.0, 30.0, vec![]),
                mk_box(target_file, 10.0, 110.0, 200.0, 30.0, vec![]),
            ],
        );

        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        for (label, nid) in [("src", src), ("txt", target_txt), ("file", target_file)] {
            for ev_name in ["dragstart", "dragenter", "dragover", "drop", "dragend"] {
                let slot = tree.add_listener_slot(EventTargetId(nid.0), ev_name, false);
                let log = Arc::clone(&events);
                let ev_owned = ev_name.to_string();
                tree.set_event_handler(
                    slot,
                    Box::new(move |_| {
                        log.lock().unwrap().push(format!("{label}:{ev_owned}"));
                    }),
                );
            }
        }

        let mut dnd = DragDropController::new();
        assert_eq!(
            dnd.start_drag(&mut tree, not_drag, DragPayload::default(), 0.0, 0.0),
            Err(DragDropError::NotDraggable(not_drag))
        );

        let payload = DragPayload {
            text_plain: Some("World".to_string()),
            ..Default::default()
        };
        dnd.start_drag(&mut tree, src, payload, 20.0, 20.0).unwrap();
        let outcome = dnd
            .drop(
                &mut tree,
                &layout_root,
                &mut controls,
                &mut selection,
                50.0,
                70.0,
            )
            .unwrap();
        assert_eq!(outcome.target_node, Some(target_txt));
        assert!(outcome.mutated_control);
        assert_eq!(controls.get(target_txt).unwrap().value, "Hello World");

        // OS winit file hover + drop on <input type="file">
        dnd.handle_winit_hovered_file(PathBuf::from("/tmp/sample.png"));
        assert_eq!(dnd.hovered_os_files().len(), 1);
        let file_outcome = dnd.handle_winit_dropped_file(
            &mut tree,
            &layout_root,
            &mut controls,
            &mut selection,
            Path::new("/tmp/sample.png"),
            vec![0x89, 0x50, 0x4E, 0x47],
            50.0,
            120.0,
        );
        assert_eq!(file_outcome.target_node, Some(target_file));
        assert_eq!(file_outcome.attached_files, 1);
        assert_eq!(
            controls.get(target_file).unwrap().files[0].name,
            "sample.png"
        );

        let recorded = events.lock().unwrap();
        assert!(recorded.contains(&"src:dragstart".to_string()));
        assert!(recorded.contains(&"txt:drop".to_string()));
        assert!(recorded.contains(&"src:dragend".to_string()));
        assert!(recorded.contains(&"file:drop".to_string()));
    }
}
