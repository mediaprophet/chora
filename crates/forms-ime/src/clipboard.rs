//! Clipboard abstraction (`ArboardClipboard` via `arboard 3.7.0` + deterministic
//! `InMemoryClipboard`), password-field copy/cut blocking, and `PermissionCapability` gating.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use browser_abi::dom::NodeId;
use browser_abi::ipc::CallerContext;
use dom_core::DocumentTree;
use host_capabilities::net_storage::{PermissionCapability, PermissionDecision, PermissionKind};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::controls::{FormControlError, FormControlRegistry};
use crate::selection::TextSelectionState;

/// Raw RGBA8 image payload exchanged with the clipboard.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipboardImageRgba {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Errors returned by clipboard operations.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ClipboardError {
    #[error("clipboard backend unavailable: {0}")]
    BackendUnavailable(String),
    #[error("clipboard is empty or does not hold requested format")]
    Empty,
    #[error("copy and cut are blocked on <input type=\"password\">")]
    SensitivePasswordField,
    #[error("control is disabled or read-only")]
    ImmutableControl,
    #[error("clipboard permission denied: {0:?}")]
    PermissionDenied(PermissionKind),
    #[error("form control error: {0}")]
    Control(#[from] FormControlError),
}

/// Clean-room OS/headless clipboard backend trait.
pub trait ClipboardBackend {
    fn get_text(&mut self) -> Result<String, ClipboardError>;
    fn set_text(&mut self, text: &str) -> Result<(), ClipboardError>;
    fn get_image_rgba(&mut self) -> Result<ClipboardImageRgba, ClipboardError>;
    fn set_image_rgba(&mut self, image: &ClipboardImageRgba) -> Result<(), ClipboardError>;
}

/// Deterministic in-memory clipboard backend for headless CI and isolated tests.
#[derive(Clone, Debug, Default)]
pub struct InMemoryClipboard {
    state: Arc<Mutex<InMemoryClipboardState>>,
}

#[derive(Clone, Debug, Default)]
struct InMemoryClipboardState {
    text: Option<String>,
    image: Option<ClipboardImageRgba>,
}

impl InMemoryClipboard {
    pub fn new() -> Self {
        Self::default()
    }
}

impl ClipboardBackend for InMemoryClipboard {
    fn get_text(&mut self) -> Result<String, ClipboardError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| ClipboardError::BackendUnavailable("mutex poisoned".to_string()))?;
        guard.text.clone().ok_or(ClipboardError::Empty)
    }

    fn set_text(&mut self, text: &str) -> Result<(), ClipboardError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| ClipboardError::BackendUnavailable("mutex poisoned".to_string()))?;
        guard.text = Some(text.to_string());
        Ok(())
    }

    fn get_image_rgba(&mut self) -> Result<ClipboardImageRgba, ClipboardError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| ClipboardError::BackendUnavailable("mutex poisoned".to_string()))?;
        guard.image.clone().ok_or(ClipboardError::Empty)
    }

    fn set_image_rgba(&mut self, image: &ClipboardImageRgba) -> Result<(), ClipboardError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| ClipboardError::BackendUnavailable("mutex poisoned".to_string()))?;
        guard.image = Some(image.clone());
        Ok(())
    }
}

/// Production OS desktop clipboard backend powered by `arboard 3.7.0`.
pub struct ArboardClipboard {
    inner: Option<arboard::Clipboard>,
}

impl ArboardClipboard {
    pub fn try_new() -> Result<Self, ClipboardError> {
        let clip = arboard::Clipboard::new()
            .map_err(|e| ClipboardError::BackendUnavailable(e.to_string()))?;
        Ok(Self { inner: Some(clip) })
    }

    /// Creates an `ArboardClipboard` lazily (deferring OS open until first access).
    pub fn lazy() -> Self {
        Self { inner: None }
    }

    fn ensure_open(&mut self) -> Result<&mut arboard::Clipboard, ClipboardError> {
        if self.inner.is_none() {
            let clip = arboard::Clipboard::new()
                .map_err(|e| ClipboardError::BackendUnavailable(e.to_string()))?;
            self.inner = Some(clip);
        }
        self.inner.as_mut().ok_or_else(|| {
            ClipboardError::BackendUnavailable("clipboard uninitialized".to_string())
        })
    }
}

impl ClipboardBackend for ArboardClipboard {
    fn get_text(&mut self) -> Result<String, ClipboardError> {
        let clip = self.ensure_open()?;
        clip.get_text().map_err(|e| match e {
            arboard::Error::ContentNotAvailable => ClipboardError::Empty,
            other => ClipboardError::BackendUnavailable(other.to_string()),
        })
    }

    fn set_text(&mut self, text: &str) -> Result<(), ClipboardError> {
        let clip = self.ensure_open()?;
        clip.set_text(text.to_string())
            .map_err(|e| ClipboardError::BackendUnavailable(e.to_string()))
    }

    fn get_image_rgba(&mut self) -> Result<ClipboardImageRgba, ClipboardError> {
        let clip = self.ensure_open()?;
        let img = clip.get_image().map_err(|e| match e {
            arboard::Error::ContentNotAvailable => ClipboardError::Empty,
            other => ClipboardError::BackendUnavailable(other.to_string()),
        })?;
        Ok(ClipboardImageRgba {
            width: img.width as u32,
            height: img.height as u32,
            rgba: img.bytes.into_owned(),
        })
    }

    fn set_image_rgba(&mut self, image: &ClipboardImageRgba) -> Result<(), ClipboardError> {
        let expected_len = (image.width as usize)
            .saturating_mul(image.height as usize)
            .saturating_mul(4);
        if image.rgba.len() != expected_len {
            return Err(ClipboardError::BackendUnavailable(
                "RGBA image buffer length mismatch".to_string(),
            ));
        }
        let clip = self.ensure_open()?;
        let img_data = arboard::ImageData {
            width: image.width as usize,
            height: image.height as usize,
            bytes: Cow::Borrowed(&image.rgba),
        };
        clip.set_image(img_data)
            .map_err(|e| ClipboardError::BackendUnavailable(e.to_string()))
    }
}

/// High-level clipboard controller enforcing password protection & permission policies.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClipboardController;

impl ClipboardController {
    /// Copies the selected substring from `node` into `backend`.
    /// Fails closed on `<input type="password">`.
    pub fn copy_from_control(
        controls: &FormControlRegistry,
        selection: &TextSelectionState,
        backend: &mut dyn ClipboardBackend,
        node: NodeId,
    ) -> Result<String, ClipboardError> {
        let ctrl = controls.get(node).ok_or(FormControlError::NotFound(node))?;
        if ctrl.is_password() {
            return Err(ClipboardError::SensitivePasswordField);
        }
        let selected = selection
            .selected_text(node, &ctrl.value)
            .unwrap_or("")
            .to_string();
        if selected.is_empty() {
            return Ok(String::new());
        }
        backend.set_text(&selected)?;
        Ok(selected)
    }

    /// Cuts the selected substring from `node` into `backend` and removes it from the control.
    /// Fails closed on `<input type="password">`, disabled, or read-only controls.
    pub fn cut_from_control(
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        tree: &mut DocumentTree,
        backend: &mut dyn ClipboardBackend,
        node: NodeId,
    ) -> Result<String, ClipboardError> {
        let (is_password, is_editable, current_val) = {
            let ctrl = controls.get(node).ok_or(FormControlError::NotFound(node))?;
            (
                ctrl.is_password(),
                ctrl.is_text_editable(),
                ctrl.value.clone(),
            )
        };
        if is_password {
            return Err(ClipboardError::SensitivePasswordField);
        }
        if !is_editable {
            return Err(ClipboardError::ImmutableControl);
        }
        let selected = selection
            .selected_text(node, &current_val)
            .unwrap_or("")
            .to_string();
        if selected.is_empty() {
            return Ok(String::new());
        }
        backend.set_text(&selected)?;
        let (next_val, _) = selection.replace_selection(node, &current_val, "", None);
        controls.set_value(tree, node, &next_val)?;
        Ok(selected)
    }

    /// Pastes text from `backend` into `node` at the active caret/selection.
    pub fn paste_into_control(
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        tree: &mut DocumentTree,
        backend: &mut dyn ClipboardBackend,
        node: NodeId,
    ) -> Result<String, ClipboardError> {
        let (is_editable, current_val, maxlength) = {
            let ctrl = controls.get(node).ok_or(FormControlError::NotFound(node))?;
            (ctrl.is_text_editable(), ctrl.value.clone(), ctrl.maxlength)
        };
        if !is_editable {
            return Err(ClipboardError::ImmutableControl);
        }
        let clip_text = backend.get_text()?;
        let (next_val, _) = selection.replace_selection(node, &current_val, &clip_text, maxlength);
        controls.set_value(tree, node, &next_val)?;
        Ok(next_val)
    }

    /// Programmatic Web `navigator.clipboard.readText()` gated by `PermissionKind::ClipboardRead`.
    pub fn read_text_programmatic(
        permissions: &dyn PermissionCapability,
        caller: &CallerContext,
        backend: &mut dyn ClipboardBackend,
    ) -> Result<String, ClipboardError> {
        if permissions.query_permission(caller, PermissionKind::ClipboardRead)
            != PermissionDecision::Granted
        {
            return Err(ClipboardError::PermissionDenied(
                PermissionKind::ClipboardRead,
            ));
        }
        backend.get_text()
    }

    /// Programmatic Web `navigator.clipboard.writeText()` gated by `PermissionKind::ClipboardWrite`.
    pub fn write_text_programmatic(
        permissions: &dyn PermissionCapability,
        caller: &CallerContext,
        backend: &mut dyn ClipboardBackend,
        text: &str,
    ) -> Result<(), ClipboardError> {
        if permissions.query_permission(caller, PermissionKind::ClipboardWrite)
            != PermissionDecision::Granted
        {
            return Err(ClipboardError::PermissionDenied(
                PermissionKind::ClipboardWrite,
            ));
        }
        backend.set_text(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_core::parse_html_document;
    use host_capabilities::CapabilityError;
    use std::collections::HashMap;

    struct MockPermissions {
        grants: HashMap<(String, PermissionKind), PermissionDecision>,
    }

    impl PermissionCapability for MockPermissions {
        fn query_permission(
            &self,
            caller: &CallerContext,
            kind: PermissionKind,
        ) -> PermissionDecision {
            self.grants
                .get(&(caller.origin.clone(), kind))
                .copied()
                .unwrap_or(PermissionDecision::Denied)
        }

        fn request_permission(
            &mut self,
            caller: &CallerContext,
            kind: PermissionKind,
        ) -> Result<PermissionDecision, CapabilityError> {
            Ok(self.query_permission(caller, kind))
        }
    }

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

    #[test]
    fn copy_cut_paste_blocks_password_and_checks_permissions() {
        let html = r#"<!DOCTYPE html>
<html><body>
  <input id="txt" type="text" value="Hello World" maxlength="16" />
  <input id="pw" type="password" value="top-secret" />
</body></html>"#;

        let mut tree = parse_html_document(html);
        let mut controls = FormControlRegistry::new();
        controls.sync_from_dom(&mut tree);
        let txt_id = find_by_id(&tree, "txt");
        let pw_id = find_by_id(&tree, "pw");

        let mut sel = TextSelectionState::new();
        let mut clip = InMemoryClipboard::new();

        // Select "World" and cut -> "Hello "
        sel.set_range(txt_id, 6, 11, "Hello World");
        let cut = ClipboardController::cut_from_control(
            &mut controls,
            &mut sel,
            &mut tree,
            &mut clip,
            txt_id,
        )
        .unwrap();
        assert_eq!(cut, "World");
        assert_eq!(controls.get(txt_id).unwrap().value, "Hello ");

        // Paste back -> "Hello World"
        let pasted = ClipboardController::paste_into_control(
            &mut controls,
            &mut sel,
            &mut tree,
            &mut clip,
            txt_id,
        )
        .unwrap();
        assert_eq!(pasted, "Hello World");

        // Password copy & cut MUST be blocked
        sel.select_all(pw_id, "top-secret");
        assert_eq!(
            ClipboardController::copy_from_control(&controls, &sel, &mut clip, pw_id),
            Err(ClipboardError::SensitivePasswordField)
        );
        assert_eq!(
            ClipboardController::cut_from_control(
                &mut controls,
                &mut sel,
                &mut tree,
                &mut clip,
                pw_id,
            ),
            Err(ClipboardError::SensitivePasswordField)
        );

        // Image clipboard roundtrip
        let img = ClipboardImageRgba {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 255, 0, 255],
        };
        clip.set_image_rgba(&img).unwrap();
        assert_eq!(clip.get_image_rgba().unwrap(), img);

        // Programmatic clipboard permissions gate
        let caller = CallerContext {
            engine_instance: [1; 16],
            webview: "wv1".to_string(),
            pipeline: "p1".to_string(),
            navigation_epoch: [2; 16],
            origin: "https://example.org".to_string(),
            private_browsing: false,
        };
        let mut grants = HashMap::new();
        grants.insert(
            (
                "https://example.org".to_string(),
                PermissionKind::ClipboardWrite,
            ),
            PermissionDecision::Granted,
        );
        let perms = MockPermissions { grants };

        assert!(
            ClipboardController::write_text_programmatic(&perms, &caller, &mut clip, "granted")
                .is_ok()
        );
        assert_eq!(
            ClipboardController::read_text_programmatic(&perms, &caller, &mut clip),
            Err(ClipboardError::PermissionDenied(
                PermissionKind::ClipboardRead
            ))
        );

        // Smoke test real ArboardClipboard constructor without failing headless CI
        let _ = ArboardClipboard::try_new();
    }
}
