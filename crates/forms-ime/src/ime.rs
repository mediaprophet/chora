//! CJK IME composition state machine & clean-room dead-key diacritic composer.
//!
//! Handles `winit::event::Ime` and `browser_abi::ipc::WireImeEvent::{Preedit, Commit, Dismiss}`,
//! emits `compositionstart` / `compositionupdate` / `compositionend` and `input` DOM events,
//! supports Esc rollback, and emits preedit underline `DisplayItem` chrome.

use browser_abi::dom::{DispatchEvent, EventDispatch, EventTargetId, NodeId};
use browser_abi::ipc::WireImeEvent;
use browser_abi::layout::{DisplayItem, LayoutRect};
use browser_abi::style::RgbaColor;
use dom_core::DocumentTree;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use winit::event::Ime as WinitImeEvent;

use crate::controls::{FormControlError, FormControlRegistry};
use crate::selection::{TextSelectionState, clamp_to_grapheme_boundary};

/// Supported dead-key accent classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeadKeyKind {
    Acute,
    Grave,
    Circumflex,
    Tilde,
    Diaeresis,
    Cedilla,
    RingAbove,
}

impl DeadKeyKind {
    pub fn from_symbol(ch: char) -> Option<Self> {
        match ch {
            '´' | '\u{0301}' => Some(Self::Acute),
            '`' | '\u{0300}' => Some(Self::Grave),
            '^' | '\u{02C6}' | '\u{0302}' => Some(Self::Circumflex),
            '~' | '\u{02DC}' | '\u{0303}' => Some(Self::Tilde),
            '¨' | '\u{0308}' => Some(Self::Diaeresis),
            '¸' | '\u{0327}' => Some(Self::Cedilla),
            '°' | '\u{030A}' => Some(Self::RingAbove),
            _ => None,
        }
    }

    pub const fn standalone_char(self) -> char {
        match self {
            Self::Acute => '´',
            Self::Grave => '`',
            Self::Circumflex => '^',
            Self::Tilde => '~',
            Self::Diaeresis => '¨',
            Self::Cedilla => '¸',
            Self::RingAbove => '°',
        }
    }
}

/// Result of feeding a dead-key or base character into `DeadKeyComposer`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeadKeyStep {
    PendingPreedit(String),
    Commit(String),
    PassThrough(char),
}

/// Clean-room dead-key diacritic composer (`´`+`e`->`é`, `` ` ``+`a`->`à`, etc.).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeadKeyComposer {
    pending: Option<DeadKeyKind>,
}

impl DeadKeyComposer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pending(&self) -> Option<DeadKeyKind> {
        self.pending
    }

    pub fn reset(&mut self) {
        self.pending = None;
    }

    pub fn feed_dead_key(&mut self, kind: DeadKeyKind) -> DeadKeyStep {
        if let Some(prev) = self.pending.take() {
            if prev == kind {
                return DeadKeyStep::Commit(kind.standalone_char().to_string());
            }
            let mut out = String::new();
            out.push(prev.standalone_char());
            self.pending = Some(kind);
            return DeadKeyStep::Commit(out);
        }
        self.pending = Some(kind);
        DeadKeyStep::PendingPreedit(kind.standalone_char().to_string())
    }

    pub fn feed_char(&mut self, ch: char) -> DeadKeyStep {
        let Some(kind) = self.pending.take() else {
            return DeadKeyStep::PassThrough(ch);
        };
        if ch == ' ' {
            return DeadKeyStep::Commit(kind.standalone_char().to_string());
        }
        if let Some(composed) = compose_dead_key(kind, ch) {
            DeadKeyStep::Commit(composed.to_string())
        } else {
            let mut out = String::with_capacity(2);
            out.push(kind.standalone_char());
            out.push(ch);
            DeadKeyStep::Commit(out)
        }
    }
}

pub fn compose_dead_key(kind: DeadKeyKind, base: char) -> Option<char> {
    match (kind, base) {
        (DeadKeyKind::Acute, 'a') => Some('á'),
        (DeadKeyKind::Acute, 'e') => Some('é'),
        (DeadKeyKind::Acute, 'i') => Some('í'),
        (DeadKeyKind::Acute, 'o') => Some('ó'),
        (DeadKeyKind::Acute, 'u') => Some('ú'),
        (DeadKeyKind::Acute, 'y') => Some('ý'),
        (DeadKeyKind::Acute, 'c') => Some('ć'),
        (DeadKeyKind::Acute, 'n') => Some('ń'),
        (DeadKeyKind::Acute, 's') => Some('ś'),
        (DeadKeyKind::Acute, 'z') => Some('ź'),
        (DeadKeyKind::Acute, 'A') => Some('Á'),
        (DeadKeyKind::Acute, 'E') => Some('É'),
        (DeadKeyKind::Acute, 'I') => Some('Í'),
        (DeadKeyKind::Acute, 'O') => Some('Ó'),
        (DeadKeyKind::Acute, 'U') => Some('Ú'),
        (DeadKeyKind::Acute, 'Y') => Some('Ý'),
        (DeadKeyKind::Acute, 'C') => Some('Ć'),
        (DeadKeyKind::Acute, 'N') => Some('Ń'),
        (DeadKeyKind::Acute, 'S') => Some('Ś'),
        (DeadKeyKind::Acute, 'Z') => Some('Ź'),

        (DeadKeyKind::Grave, 'a') => Some('à'),
        (DeadKeyKind::Grave, 'e') => Some('è'),
        (DeadKeyKind::Grave, 'i') => Some('ì'),
        (DeadKeyKind::Grave, 'o') => Some('ò'),
        (DeadKeyKind::Grave, 'u') => Some('ù'),
        (DeadKeyKind::Grave, 'A') => Some('À'),
        (DeadKeyKind::Grave, 'E') => Some('È'),
        (DeadKeyKind::Grave, 'I') => Some('Ì'),
        (DeadKeyKind::Grave, 'O') => Some('Ò'),
        (DeadKeyKind::Grave, 'U') => Some('Ù'),

        (DeadKeyKind::Circumflex, 'a') => Some('â'),
        (DeadKeyKind::Circumflex, 'e') => Some('ê'),
        (DeadKeyKind::Circumflex, 'i') => Some('î'),
        (DeadKeyKind::Circumflex, 'o') => Some('ô'),
        (DeadKeyKind::Circumflex, 'u') => Some('û'),
        (DeadKeyKind::Circumflex, 'A') => Some('Â'),
        (DeadKeyKind::Circumflex, 'E') => Some('Ê'),
        (DeadKeyKind::Circumflex, 'I') => Some('Î'),
        (DeadKeyKind::Circumflex, 'O') => Some('Ô'),
        (DeadKeyKind::Circumflex, 'U') => Some('Û'),

        (DeadKeyKind::Tilde, 'a') => Some('ã'),
        (DeadKeyKind::Tilde, 'n') => Some('ñ'),
        (DeadKeyKind::Tilde, 'o') => Some('õ'),
        (DeadKeyKind::Tilde, 'A') => Some('Ã'),
        (DeadKeyKind::Tilde, 'N') => Some('Ñ'),
        (DeadKeyKind::Tilde, 'O') => Some('Õ'),

        (DeadKeyKind::Diaeresis, 'a') => Some('ä'),
        (DeadKeyKind::Diaeresis, 'e') => Some('ë'),
        (DeadKeyKind::Diaeresis, 'i') => Some('ï'),
        (DeadKeyKind::Diaeresis, 'o') => Some('ö'),
        (DeadKeyKind::Diaeresis, 'u') => Some('ü'),
        (DeadKeyKind::Diaeresis, 'y') => Some('ÿ'),
        (DeadKeyKind::Diaeresis, 'A') => Some('Ä'),
        (DeadKeyKind::Diaeresis, 'E') => Some('Ë'),
        (DeadKeyKind::Diaeresis, 'I') => Some('Ï'),
        (DeadKeyKind::Diaeresis, 'O') => Some('Ö'),
        (DeadKeyKind::Diaeresis, 'U') => Some('Ü'),
        (DeadKeyKind::Diaeresis, 'Y') => Some('Ÿ'),

        (DeadKeyKind::Cedilla, 'c') => Some('ç'),
        (DeadKeyKind::Cedilla, 'C') => Some('Ç'),

        (DeadKeyKind::RingAbove, 'a') => Some('å'),
        (DeadKeyKind::RingAbove, 'A') => Some('Å'),
        _ => None,
    }
}

/// Errors returned by IME composition handling.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ImeError {
    #[error("no editable form control is focused")]
    NoFocusedEditableControl,
    #[error("invalid preedit cursor range ({start}, {end}) for byte length {len}")]
    InvalidCursorRange {
        start: usize,
        end: usize,
        len: usize,
    },
    #[error("form control error: {0}")]
    Control(#[from] FormControlError),
}

/// Active IME composition state for a focused editable control.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveComposition {
    pub node: NodeId,
    pub preedit: String,
    pub cursor_range: Option<(usize, usize)>,
    pub base_value: String,
    pub insert_offset: usize,
}

/// Controller coordinating CJK preedit/commit, `winit::event::Ime`, `WireImeEvent`,
/// and dead-key diacritic composition.
#[derive(Clone, Debug, Default)]
pub struct ImeCompositionController {
    pub enabled: bool,
    pub active: Option<ActiveComposition>,
    pub dead_keys: DeadKeyComposer,
}

impl ImeCompositionController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_composing(&self) -> bool {
        self.active.is_some()
    }

    pub fn active_preedit(&self) -> Option<&str> {
        self.active.as_ref().map(|c| c.preedit.as_str())
    }

    /// Processes a `winit::event::Ime` event into the currently focused editable control.
    pub fn handle_winit_ime(
        &mut self,
        tree: &mut DocumentTree,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        event: &WinitImeEvent,
    ) -> Result<(), ImeError> {
        match event {
            WinitImeEvent::Enabled => {
                self.enabled = true;
                Ok(())
            }
            WinitImeEvent::Disabled => {
                self.enabled = false;
                self.dismiss(tree, controls, selection)
            }
            WinitImeEvent::Preedit(text, cursor) => {
                if text.is_empty() {
                    return self.dismiss(tree, controls, selection);
                }
                self.apply_preedit(tree, controls, selection, text, *cursor)
            }
            WinitImeEvent::Commit(text) => self.commit_text(tree, controls, selection, text),
        }
    }

    /// Processes a frozen `browser_abi::ipc::WireImeEvent` from IPC/worker framing.
    pub fn handle_wire_ime(
        &mut self,
        tree: &mut DocumentTree,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        event: &WireImeEvent,
    ) -> Result<(), ImeError> {
        match event {
            WireImeEvent::Preedit {
                text,
                cursor_start,
                cursor_end,
            } => {
                let cursor = match (cursor_start, cursor_end) {
                    (Some(s), Some(e)) => Some((*s as usize, *e as usize)),
                    _ => None,
                };
                if text.is_empty() {
                    self.dismiss(tree, controls, selection)
                } else {
                    self.apply_preedit(tree, controls, selection, text, cursor)
                }
            }
            WireImeEvent::Commit { text } => self.commit_text(tree, controls, selection, text),
            WireImeEvent::Dismiss => self.dismiss(tree, controls, selection),
        }
    }

    /// Feeds a dead-key accent symbol (e.g. `'´'`, `` '`' ``, `'^'`, `'~'`, `'¨'`).
    pub fn feed_dead_key(
        &mut self,
        tree: &mut DocumentTree,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        kind: DeadKeyKind,
    ) -> Result<(), ImeError> {
        match self.dead_keys.feed_dead_key(kind) {
            DeadKeyStep::PendingPreedit(pre) => {
                let len = pre.len();
                self.apply_preedit(tree, controls, selection, &pre, Some((0, len)))
            }
            DeadKeyStep::Commit(txt) => self.commit_text(tree, controls, selection, &txt),
            DeadKeyStep::PassThrough(ch) => {
                self.commit_text(tree, controls, selection, &ch.to_string())
            }
        }
    }

    /// Feeds a character through the dead-key composer (e.g. `'e'` after `'´'` commits `'é'`).
    pub fn feed_char_with_dead_key(
        &mut self,
        tree: &mut DocumentTree,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        ch: char,
    ) -> Result<(), ImeError> {
        if self.dead_keys.pending().is_none()
            && let Some(kind) = DeadKeyKind::from_symbol(ch)
        {
            return self.feed_dead_key(tree, controls, selection, kind);
        }

        match self.dead_keys.feed_char(ch) {
            DeadKeyStep::PendingPreedit(pre) => {
                let len = pre.len();
                self.apply_preedit(tree, controls, selection, &pre, Some((0, len)))
            }
            DeadKeyStep::Commit(composed) => self.commit_text(tree, controls, selection, &composed),
            DeadKeyStep::PassThrough(plain) => {
                self.insert_plain_text(tree, controls, selection, &plain.to_string())
            }
        }
    }

    /// Applies or updates a live preedit string (`compositionstart` on first update,
    /// `compositionupdate` on every update).
    pub fn apply_preedit(
        &mut self,
        tree: &mut DocumentTree,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        preedit: &str,
        cursor_range: Option<(usize, usize)>,
    ) -> Result<(), ImeError> {
        if let Some((s, e)) = cursor_range
            && (s > e || !preedit.is_char_boundary(s) || !preedit.is_char_boundary(e))
        {
            return Err(ImeError::InvalidCursorRange {
                start: s,
                end: e,
                len: preedit.len(),
            });
        }

        let focused_node = controls
            .focused_node()
            .ok_or(ImeError::NoFocusedEditableControl)?;
        let (initial_val, maxlength) = {
            let ctrl = controls
                .get(focused_node)
                .ok_or(ImeError::NoFocusedEditableControl)?;
            if !ctrl.is_text_editable() {
                return Err(ImeError::NoFocusedEditableControl);
            }
            (ctrl.value.clone(), ctrl.maxlength)
        };

        let started_now = match &self.active {
            Some(comp) if comp.node == focused_node => false,
            Some(_) => {
                self.dismiss(tree, controls, selection)?;
                true
            }
            None => true,
        };

        if started_now {
            let (base_value, insert_offset) =
                selection.replace_selection(focused_node, &initial_val, "", maxlength);
            self.active = Some(ActiveComposition {
                node: focused_node,
                preedit: String::new(),
                cursor_range: None,
                base_value,
                insert_offset,
            });
            let mut start_ev = DispatchEvent::new(
                "compositionstart",
                EventTargetId(focused_node.0),
                true,
                true,
                true,
            );
            tree.dispatch_event(&mut start_ev);
        }

        let comp = self.active.as_mut().expect("composition initialized");
        comp.preedit = preedit.to_string();
        comp.cursor_range = cursor_range;

        let composed_val = splice_text(&comp.base_value, comp.insert_offset, &comp.preedit);
        controls.set_value(tree, focused_node, &composed_val)?;
        let caret_in_preedit = cursor_range.map(|(_, e)| e).unwrap_or(comp.preedit.len());
        selection.set_caret(
            focused_node,
            comp.insert_offset + caret_in_preedit,
            &composed_val,
        );

        let mut upd_ev = DispatchEvent::new(
            "compositionupdate",
            EventTargetId(focused_node.0),
            true,
            false,
            true,
        );
        tree.dispatch_event(&mut upd_ev);
        Ok(())
    }

    /// Commits `text`, ending active composition (`compositionend` + `input`).
    pub fn commit_text(
        &mut self,
        tree: &mut DocumentTree,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        text: &str,
    ) -> Result<(), ImeError> {
        self.dead_keys.reset();
        let focused_node = controls
            .focused_node()
            .ok_or(ImeError::NoFocusedEditableControl)?;
        let ctrl = controls
            .get(focused_node)
            .ok_or(ImeError::NoFocusedEditableControl)?;
        if !ctrl.is_text_editable() {
            return Err(ImeError::NoFocusedEditableControl);
        }
        let maxlength = ctrl.maxlength;

        if let Some(comp) = self.active.take()
            && comp.node == focused_node
        {
            let mut commit_owned = text.to_string();
            if let Some(max_len) = maxlength {
                let base_chars = comp.base_value.chars().count();
                let room = max_len.saturating_sub(base_chars);
                if commit_owned.chars().count() > room {
                    commit_owned = commit_owned.chars().take(room).collect();
                }
            }
            let final_val = splice_text(&comp.base_value, comp.insert_offset, &commit_owned);
            controls.set_value(tree, focused_node, &final_val)?;
            selection.set_caret(
                focused_node,
                comp.insert_offset + commit_owned.len(),
                &final_val,
            );

            let mut end_ev = DispatchEvent::new(
                "compositionend",
                EventTargetId(focused_node.0),
                true,
                false,
                true,
            );
            tree.dispatch_event(&mut end_ev);
            return Ok(());
        }

        // No prior preedit: start+end composition or direct commit
        let mut start_ev = DispatchEvent::new(
            "compositionstart",
            EventTargetId(focused_node.0),
            true,
            true,
            true,
        );
        tree.dispatch_event(&mut start_ev);

        let current_val = controls
            .get(focused_node)
            .map(|c| c.value.clone())
            .unwrap_or_default();
        let (final_val, _) =
            selection.replace_selection(focused_node, &current_val, text, maxlength);
        controls.set_value(tree, focused_node, &final_val)?;

        let mut end_ev = DispatchEvent::new(
            "compositionend",
            EventTargetId(focused_node.0),
            true,
            false,
            true,
        );
        tree.dispatch_event(&mut end_ev);
        Ok(())
    }

    /// Cancels/rolls back any active preedit (e.g., on Esc) and emits `compositionend`.
    pub fn dismiss(
        &mut self,
        tree: &mut DocumentTree,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
    ) -> Result<(), ImeError> {
        self.dead_keys.reset();
        let Some(comp) = self.active.take() else {
            return Ok(());
        };
        if controls
            .get(comp.node)
            .is_some_and(|c| c.is_text_editable())
        {
            controls.set_value(tree, comp.node, &comp.base_value)?;
            selection.set_caret(comp.node, comp.insert_offset, &comp.base_value);
        }
        let mut end_ev = DispatchEvent::new(
            "compositionend",
            EventTargetId(comp.node.0),
            true,
            false,
            true,
        );
        tree.dispatch_event(&mut end_ev);
        Ok(())
    }

    fn insert_plain_text(
        &mut self,
        tree: &mut DocumentTree,
        controls: &mut FormControlRegistry,
        selection: &mut TextSelectionState,
        text: &str,
    ) -> Result<(), ImeError> {
        let focused_node = controls
            .focused_node()
            .ok_or(ImeError::NoFocusedEditableControl)?;
        let ctrl = controls
            .get(focused_node)
            .ok_or(ImeError::NoFocusedEditableControl)?;
        if !ctrl.is_text_editable() {
            return Err(ImeError::NoFocusedEditableControl);
        }
        let (next_val, _) =
            selection.replace_selection(focused_node, &ctrl.value, text, ctrl.maxlength);
        controls.set_value(tree, focused_node, &next_val)?;
        Ok(())
    }

    /// Emits preedit underline + active composition caret `DisplayItem` primitives.
    pub fn emit_preedit_display_items(
        &self,
        control_rect: LayoutRect,
        char_width_px: f32,
        line_height_px: f32,
    ) -> Vec<DisplayItem> {
        let Some(comp) = &self.active else {
            return Vec::new();
        };
        if comp.preedit.is_empty() {
            return Vec::new();
        }
        let start_cols = comp.base_value[..comp.insert_offset.min(comp.base_value.len())]
            .chars()
            .count() as f32;
        let pre_cols = comp.preedit.chars().count() as f32;
        let x0 = control_rect.origin.x + 6.0 + start_cols * char_width_px;
        let underline_y = control_rect.origin.y + line_height_px + 2.0;
        let mut items = vec![DisplayItem::SolidRect {
            rect: LayoutRect::new(x0, underline_y, (pre_cols * char_width_px).max(4.0), 2.0),
            color: RgbaColor::new(32, 108, 224, 255),
        }];

        if let Some((cs, ce)) = comp.cursor_range {
            let sub_start = comp.preedit[..cs.min(comp.preedit.len())].chars().count() as f32;
            let sub_end = comp.preedit[..ce.min(comp.preedit.len())].chars().count() as f32;
            let cx = x0 + sub_start * char_width_px;
            let cw = ((sub_end - sub_start) * char_width_px).max(2.0);
            items.push(DisplayItem::SolidRect {
                rect: LayoutRect::new(cx, control_rect.origin.y + 4.0, cw, line_height_px),
                color: RgbaColor::new(32, 108, 224, 90),
            });
        }
        items
    }
}

fn splice_text(base: &str, offset: usize, insert: &str) -> String {
    let clamped = clamp_to_grapheme_boundary(base, offset);
    let mut out = String::with_capacity(base.len() + insert.len());
    out.push_str(&base[..clamped]);
    out.push_str(insert);
    out.push_str(&base[clamped..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn cjk_preedit_commit_esc_rollback_and_dead_keys() {
        let html = r#"<!DOCTYPE html>
<html><body>
  <input id="jp" type="text" value="Hello " />
</body></html>"#;
        let mut tree = parse_html_document(html);
        let mut controls = FormControlRegistry::new();
        controls.sync_from_dom(&mut tree);
        let jp = find_by_id(&tree, "jp");
        controls.focus_control(&mut tree, jp, true).unwrap();

        let mut selection = TextSelectionState::new();
        selection.set_caret(jp, 6, "Hello ");

        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        for ev in [
            "compositionstart",
            "compositionupdate",
            "compositionend",
            "input",
        ] {
            let slot = tree.add_listener_slot(EventTargetId(jp.0), ev, false);
            let l = Arc::clone(&log);
            let name = ev.to_string();
            tree.set_event_handler(
                slot,
                Box::new(move |_| {
                    l.lock().unwrap().push(name.clone());
                }),
            );
        }

        let mut ime = ImeCompositionController::new();

        // 1. Preedit -> Esc dismiss rollback
        ime.handle_wire_ime(
            &mut tree,
            &mut controls,
            &mut selection,
            &WireImeEvent::Preedit {
                text: "nihon".to_string(),
                cursor_start: Some(0),
                cursor_end: Some(5),
            },
        )
        .unwrap();
        assert_eq!(controls.get(jp).unwrap().value, "Hello nihon");
        assert!(ime.is_composing());

        let pre_items =
            ime.emit_preedit_display_items(LayoutRect::new(0.0, 0.0, 200.0, 30.0), 8.0, 16.0);
        assert_eq!(pre_items.len(), 2);

        ime.handle_wire_ime(
            &mut tree,
            &mut controls,
            &mut selection,
            &WireImeEvent::Dismiss,
        )
        .unwrap();
        assert!(!ime.is_composing());
        assert_eq!(controls.get(jp).unwrap().value, "Hello ");

        // 2. Winit preedit + commit
        ime.handle_winit_ime(
            &mut tree,
            &mut controls,
            &mut selection,
            &WinitImeEvent::Preedit("にほん".to_string(), Some((0, 9))),
        )
        .unwrap();
        assert_eq!(controls.get(jp).unwrap().value, "Hello にほん");

        ime.handle_winit_ime(
            &mut tree,
            &mut controls,
            &mut selection,
            &WinitImeEvent::Commit("日本".to_string()),
        )
        .unwrap();
        assert_eq!(controls.get(jp).unwrap().value, "Hello 日本");
        assert!(!ime.is_composing());

        // 3. Dead-key accent sequences: ´+e -> é, `+a -> à, ^+o -> ô, ¨+u -> ü, ~+n -> ñ
        for (dk, base, expected_ch) in [
            (DeadKeyKind::Acute, 'e', "é"),
            (DeadKeyKind::Grave, 'a', "à"),
            (DeadKeyKind::Circumflex, 'o', "ô"),
            (DeadKeyKind::Diaeresis, 'u', "ü"),
            (DeadKeyKind::Tilde, 'n', "ñ"),
        ] {
            ime.feed_dead_key(&mut tree, &mut controls, &mut selection, dk)
                .unwrap();
            assert!(ime.is_composing());
            ime.feed_char_with_dead_key(&mut tree, &mut controls, &mut selection, base)
                .unwrap();
            assert!(!ime.is_composing());
            assert!(controls.get(jp).unwrap().value.ends_with(expected_ch));
        }
        assert_eq!(controls.get(jp).unwrap().value, "Hello 日本éàôüñ");

        let events = log.lock().unwrap();
        assert!(events.contains(&"compositionstart".to_string()));
        assert!(events.contains(&"compositionupdate".to_string()));
        assert!(events.contains(&"compositionend".to_string()));
        assert!(events.contains(&"input".to_string()));
    }
}
