//! Native HTML5 form controls, `<fieldset disabled>`, `<label for=...>`,
//! constraint validation, form submission serialization, `DisplayItem` chrome,
//! and `accesskit` synchronization.

use std::collections::{BTreeMap, BTreeSet};

use a11y_bridge::build_accessibility_tree;
use accesskit::{Invalid, NodeId as AccessNodeId, Toggled, TreeUpdate};
use browser_abi::dom::{DispatchEvent, ElementState, EventDispatch, EventTargetId, NodeId};
use browser_abi::layout::{BoxEdges, DisplayItem, LayoutBox, LayoutPoint, LayoutRect};
use browser_abi::style::RgbaColor;
use dom_core::{DocumentStyleHost, DocumentTree, ElementData, NodeKind};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// HTML `<input type="...">` variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputKind {
    #[default]
    Text,
    Password,
    Search,
    Email,
    Url,
    Number,
    Checkbox,
    Radio,
    Range,
    Date,
    Color,
    File,
    Submit,
    Reset,
    Button,
}

impl InputKind {
    pub fn from_attr(raw: Option<&str>) -> Self {
        match raw.unwrap_or("text").trim().to_ascii_lowercase().as_str() {
            "password" => Self::Password,
            "search" => Self::Search,
            "email" => Self::Email,
            "url" => Self::Url,
            "number" => Self::Number,
            "checkbox" => Self::Checkbox,
            "radio" => Self::Radio,
            "range" => Self::Range,
            "date" => Self::Date,
            "color" => Self::Color,
            "file" => Self::File,
            "submit" => Self::Submit,
            "reset" => Self::Reset,
            "button" => Self::Button,
            _ => Self::Text,
        }
    }

    pub fn is_text_entry(self) -> bool {
        matches!(
            self,
            Self::Text
                | Self::Password
                | Self::Search
                | Self::Email
                | Self::Url
                | Self::Number
                | Self::Date
        )
    }

    pub fn is_checkable(self) -> bool {
        matches!(self, Self::Checkbox | Self::Radio)
    }

    pub fn is_button(self) -> bool {
        matches!(self, Self::Submit | Self::Reset | Self::Button)
    }
}

/// HTML `<button type="...">` variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ButtonKind {
    #[default]
    Submit,
    Reset,
    Button,
}

impl ButtonKind {
    pub fn from_attr(raw: Option<&str>) -> Self {
        match raw.unwrap_or("submit").trim().to_ascii_lowercase().as_str() {
            "reset" => Self::Reset,
            "button" => Self::Button,
            _ => Self::Submit,
        }
    }
}

/// High-level form control classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ControlKind {
    Input(InputKind),
    Textarea,
    Select,
    Button(ButtonKind),
}

/// Option inside a `<select>` control.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectOption {
    pub node: NodeId,
    pub value: String,
    pub label: String,
    pub disabled: bool,
    pub selected: bool,
}

/// File metadata attached to `<input type="file">`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectedFile {
    pub name: String,
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

/// HTML5 `ValidityState` flags for constraint validation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidityState {
    pub value_missing: bool,
    pub type_mismatch: bool,
    pub pattern_mismatch: bool,
    pub too_short: bool,
    pub too_long: bool,
    pub range_underflow: bool,
    pub range_overflow: bool,
    pub step_mismatch: bool,
    pub custom_error: Option<String>,
}

impl ValidityState {
    pub fn is_valid(&self) -> bool {
        !self.value_missing
            && !self.type_mismatch
            && !self.pattern_mismatch
            && !self.too_short
            && !self.too_long
            && !self.range_underflow
            && !self.range_overflow
            && !self.step_mismatch
            && self.custom_error.is_none()
    }

    pub fn validation_message(&self) -> String {
        if let Some(msg) = &self.custom_error {
            return msg.clone();
        }
        if self.value_missing {
            return "Please fill out this field.".to_string();
        }
        if self.type_mismatch {
            return "Please enter a valid value for this field type.".to_string();
        }
        if self.pattern_mismatch {
            return "Please match the requested format.".to_string();
        }
        if self.too_short {
            return "Value is shorter than the minimum length.".to_string();
        }
        if self.too_long {
            return "Value exceeds the maximum length.".to_string();
        }
        if self.range_underflow {
            return "Value must be greater than or equal to the minimum.".to_string();
        }
        if self.range_overflow {
            return "Value must be less than or equal to the maximum.".to_string();
        }
        if self.step_mismatch {
            return "Please enter a valid value aligned with step.".to_string();
        }
        String::new()
    }
}

/// Errors emitted by form control operations or submission.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum FormControlError {
    #[error("control node {0:?} not found")]
    NotFound(NodeId),
    #[error("control {0:?} is disabled or readonly")]
    Immutable(NodeId),
    #[error("invalid operation for control {0:?}: {1}")]
    InvalidOperation(NodeId, String),
    #[error("form validation failed on node {node:?}: {message}")]
    ValidationFailed { node: NodeId, message: String },
}

/// Live state for a single HTML form control.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FormControlState {
    pub node: NodeId,
    pub kind: ControlKind,
    pub form_node: Option<NodeId>,
    pub name: Option<String>,
    pub value: String,
    pub default_value: String,
    pub placeholder: String,
    pub checked: bool,
    pub default_checked: bool,
    pub disabled: bool,
    pub fieldset_disabled: bool,
    pub readonly: bool,
    pub required: bool,
    pub multiple: bool,
    pub pattern: Option<String>,
    pub min: Option<String>,
    pub max: Option<String>,
    pub step: Option<String>,
    pub minlength: Option<usize>,
    pub maxlength: Option<usize>,
    pub rows: u32,
    pub cols: u32,
    pub options: Vec<SelectOption>,
    pub files: Vec<SelectedFile>,
    pub focused: bool,
    pub focus_visible: bool,
    pub custom_error: Option<String>,
    pub validity: ValidityState,
}

impl FormControlState {
    pub fn is_effectively_disabled(&self) -> bool {
        self.disabled || self.fieldset_disabled
    }

    pub fn is_password(&self) -> bool {
        matches!(self.kind, ControlKind::Input(InputKind::Password))
    }

    pub fn is_text_editable(&self) -> bool {
        !self.is_effectively_disabled()
            && !self.readonly
            && matches!(
                self.kind,
                ControlKind::Textarea
                    | ControlKind::Input(
                        InputKind::Text
                            | InputKind::Password
                            | InputKind::Search
                            | InputKind::Email
                            | InputKind::Url
                            | InputKind::Number
                            | InputKind::Date
                    )
            )
    }

    /// Returns masked `●` string for password fields or raw value otherwise.
    pub fn display_text(&self) -> String {
        if self.is_password() {
            "●".repeat(self.value.chars().count())
        } else if self.value.is_empty() && !self.placeholder.is_empty() {
            self.placeholder.clone()
        } else {
            self.value.clone()
        }
    }

    /// Recomputes HTML5 constraint validity for this control.
    pub fn recompute_validity(&mut self) {
        let mut v = ValidityState {
            custom_error: self.custom_error.clone(),
            ..Default::default()
        };

        // Disabled or readonly controls are barred from constraint validation except custom errors.
        if self.is_effectively_disabled() || self.readonly {
            self.validity = v;
            return;
        }

        match self.kind {
            ControlKind::Input(InputKind::Submit | InputKind::Reset | InputKind::Button)
            | ControlKind::Button(_) => {
                self.validity = v;
                return;
            }
            ControlKind::Input(InputKind::Checkbox) => {
                if self.required && !self.checked {
                    v.value_missing = true;
                }
                self.validity = v;
                return;
            }
            ControlKind::Input(InputKind::Radio) => {
                // Radio group requiredness is handled across the group in registry too,
                // single-node check flags when unchecked & required.
                if self.required && !self.checked {
                    v.value_missing = true;
                }
                self.validity = v;
                return;
            }
            ControlKind::Input(InputKind::File) => {
                if self.required && self.files.is_empty() {
                    v.value_missing = true;
                }
                self.validity = v;
                return;
            }
            ControlKind::Select => {
                if self.required && self.value.is_empty() {
                    v.value_missing = true;
                }
                self.validity = v;
                return;
            }
            _ => {}
        }

        let char_len = self.value.chars().count();
        if self.required && self.value.is_empty() {
            v.value_missing = true;
        }

        if !self.value.is_empty() {
            if let Some(min_len) = self.minlength
                && char_len < min_len
            {
                v.too_short = true;
            }
            if let Some(max_len) = self.maxlength
                && char_len > max_len
            {
                v.too_long = true;
            }

            match self.kind {
                ControlKind::Input(InputKind::Email) => {
                    if !is_valid_html_email(&self.value) {
                        v.type_mismatch = true;
                    }
                }
                ControlKind::Input(InputKind::Url) => {
                    if !is_valid_html_url(&self.value) {
                        v.type_mismatch = true;
                    }
                }
                ControlKind::Input(InputKind::Number | InputKind::Range) => {
                    if let Ok(num) = self.value.trim().parse::<f64>()
                        && num.is_finite()
                    {
                        if let Some(min_v) = self.min.as_deref().and_then(|s| s.parse::<f64>().ok())
                            && num < min_v
                        {
                            v.range_underflow = true;
                        }
                        if let Some(max_v) = self.max.as_deref().and_then(|s| s.parse::<f64>().ok())
                            && num > max_v
                        {
                            v.range_overflow = true;
                        }
                        if let Some(step_s) = self.step.as_deref()
                            && !step_s.eq_ignore_ascii_case("any")
                            && let Ok(step_v) = step_s.parse::<f64>()
                            && step_v > 0.0
                        {
                            let base = self
                                .min
                                .as_deref()
                                .and_then(|s| s.parse::<f64>().ok())
                                .unwrap_or(0.0);
                            let rem = ((num - base) / step_v).fract().abs();
                            if rem > 1e-6 && (1.0 - rem) > 1e-6 {
                                v.step_mismatch = true;
                            }
                        }
                    } else {
                        v.type_mismatch = true;
                    }
                }
                ControlKind::Input(InputKind::Date) => {
                    if !is_valid_iso_date(&self.value) {
                        v.type_mismatch = true;
                    } else {
                        if let Some(min_d) = &self.min
                            && is_valid_iso_date(min_d)
                            && self.value.as_str() < min_d.as_str()
                        {
                            v.range_underflow = true;
                        }
                        if let Some(max_d) = &self.max
                            && is_valid_iso_date(max_d)
                            && self.value.as_str() > max_d.as_str()
                        {
                            v.range_overflow = true;
                        }
                    }
                }
                ControlKind::Input(InputKind::Color) if !is_valid_hex_color(&self.value) => {
                    v.type_mismatch = true;
                }
                _ => {}
            }

            if let Some(pattern) = &self.pattern
                && !matches_simple_anchored_pattern(pattern, &self.value)
            {
                v.pattern_mismatch = true;
            }
        }

        self.validity = v;
    }
}

/// Registry owning live HTML5 form controls synchronized with `dom_core::DocumentTree`.
#[derive(Clone, Debug, Default)]
pub struct FormControlRegistry {
    controls: BTreeMap<NodeId, FormControlState>,
    focused_node: Option<NodeId>,
    open_select: Option<NodeId>,
}

impl FormControlRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn focused_node(&self) -> Option<NodeId> {
        self.focused_node
    }

    pub fn open_select(&self) -> Option<NodeId> {
        self.open_select
    }

    pub fn get(&self, node: NodeId) -> Option<&FormControlState> {
        self.controls.get(&node)
    }

    pub fn get_mut(&mut self, node: NodeId) -> Option<&mut FormControlState> {
        self.controls.get_mut(&node)
    }

    pub fn all_controls(&self) -> impl Iterator<Item = (&NodeId, &FormControlState)> {
        self.controls.iter()
    }

    /// Scans `tree` for HTML form controls, resolves `<fieldset disabled>` cascading
    /// and `<form>` ownership, preserves existing live user values where present, and
    /// syncs `ElementState` back to `tree`.
    pub fn sync_from_dom(&mut self, tree: &mut DocumentTree) {
        let mut discovered = Vec::new();
        let mut forms_by_id: BTreeMap<String, NodeId> = BTreeMap::new();
        collect_forms_by_id(tree, tree.root_node_id(), &mut forms_by_id);

        scan_dom_controls(
            tree,
            tree.root_node_id(),
            None,
            false,
            &forms_by_id,
            &mut discovered,
        );

        let discovered_ids: BTreeSet<NodeId> = discovered.iter().map(|c| c.node).collect();
        self.controls.retain(|id, _| discovered_ids.contains(id));

        for mut ctrl in discovered {
            if let Some(prev) = self.controls.get(&ctrl.node) {
                ctrl.value = prev.value.clone();
                ctrl.checked = prev.checked;
                ctrl.files = prev.files.clone();
                ctrl.focused = prev.focused;
                ctrl.focus_visible = prev.focus_visible;
                ctrl.custom_error = prev.custom_error.clone();
                if matches!(ctrl.kind, ControlKind::Select) {
                    let prev_selected: BTreeSet<NodeId> = prev
                        .options
                        .iter()
                        .filter(|o| o.selected)
                        .map(|o| o.node)
                        .collect();
                    if !prev_selected.is_empty() {
                        for opt in &mut ctrl.options {
                            opt.selected = prev_selected.contains(&opt.node);
                        }
                    }
                    if let Some(sel_opt) = ctrl.options.iter().find(|o| o.selected) {
                        ctrl.value = sel_opt.value.clone();
                    }
                }
            }
            ctrl.recompute_validity();
            let nid = ctrl.node;
            self.controls.insert(nid, ctrl);
        }

        // Reconcile radio group requiredness: if any radio in `(form, name)` is checked,
        // none of the radios in that group has `value_missing`.
        self.reconcile_radio_group_validity();
        self.push_states_to_dom(tree);
    }

    fn reconcile_radio_group_validity(&mut self) {
        let mut checked_groups: BTreeSet<(Option<NodeId>, String)> = BTreeSet::new();
        for ctrl in self.controls.values() {
            if matches!(ctrl.kind, ControlKind::Input(InputKind::Radio))
                && ctrl.checked
                && let Some(name) = &ctrl.name
            {
                checked_groups.insert((ctrl.form_node, name.clone()));
            }
        }
        for ctrl in self.controls.values_mut() {
            if matches!(ctrl.kind, ControlKind::Input(InputKind::Radio))
                && let Some(name) = &ctrl.name
                && checked_groups.contains(&(ctrl.form_node, name.clone()))
            {
                ctrl.validity.value_missing = false;
            }
        }
    }

    fn push_states_to_dom(&self, tree: &mut DocumentTree) {
        for (&nid, ctrl) in &self.controls {
            let mut state = tree
                .node(nid)
                .and_then(|n| n.as_element_data())
                .map(|e| e.state)
                .unwrap_or_default();
            state.set(ElementState::FOCUS, ctrl.focused);
            state.set(ElementState::FOCUS_VISIBLE, ctrl.focus_visible);
            state.set(ElementState::CHECKED, ctrl.checked);
            state.set(ElementState::DISABLED, ctrl.is_effectively_disabled());
            state.set(ElementState::READ_ONLY, ctrl.readonly);
            state.set(ElementState::REQUIRED, ctrl.required);
            state.set(ElementState::INVALID, !ctrl.validity.is_valid());
            tree.set_element_state(nid, state);
        }
    }

    /// Focuses `node` (if it is an enabled control), blurring any previously focused control.
    pub fn focus_control(
        &mut self,
        tree: &mut DocumentTree,
        node: NodeId,
        focus_visible: bool,
    ) -> Result<(), FormControlError> {
        let ctrl = self
            .controls
            .get(&node)
            .ok_or(FormControlError::NotFound(node))?;
        if ctrl.is_effectively_disabled() {
            return Err(FormControlError::Immutable(node));
        }

        if let Some(prev) = self.focused_node
            && prev != node
        {
            if let Some(prev_ctrl) = self.controls.get_mut(&prev) {
                prev_ctrl.focused = false;
                prev_ctrl.focus_visible = false;
            }
            let mut blur_ev = DispatchEvent::new("blur", EventTargetId(prev.0), false, false, true);
            tree.dispatch_event(&mut blur_ev);
        }

        if let Some(cur) = self.controls.get_mut(&node) {
            cur.focused = true;
            cur.focus_visible = focus_visible;
        }
        self.focused_node = Some(node);
        self.push_states_to_dom(tree);

        let mut focus_ev = DispatchEvent::new("focus", EventTargetId(node.0), false, false, true);
        tree.dispatch_event(&mut focus_ev);
        Ok(())
    }

    /// Clears focus from the active form control.
    pub fn blur(&mut self, tree: &mut DocumentTree) {
        if let Some(prev) = self.focused_node.take() {
            if let Some(ctrl) = self.controls.get_mut(&prev) {
                ctrl.focused = false;
                ctrl.focus_visible = false;
            }
            self.push_states_to_dom(tree);
            let mut blur_ev = DispatchEvent::new("blur", EventTargetId(prev.0), false, false, true);
            tree.dispatch_event(&mut blur_ev);
        }
        self.open_select = None;
    }

    /// Resolves `<label for="...">` or ancestor `<label>` target control.
    pub fn resolve_label_target(&self, tree: &DocumentTree, label_node: NodeId) -> Option<NodeId> {
        let el = tree.node(label_node)?.as_element_data()?;
        if !el.tag_name.eq_ignore_ascii_case("label") {
            return None;
        }
        if let Some(for_id) = el.attr("for").filter(|s| !s.is_empty()) {
            return find_element_by_dom_id(tree, tree.root_node_id(), for_id)
                .filter(|nid| self.controls.contains_key(nid));
        }
        find_first_labelable_descendant(tree, label_node, &self.controls)
    }

    /// Activates `<label>` by focusing/clicking its target control.
    pub fn activate_label(
        &mut self,
        tree: &mut DocumentTree,
        label_node: NodeId,
    ) -> Result<Option<NodeId>, FormControlError> {
        let Some(target) = self.resolve_label_target(tree, label_node) else {
            return Ok(None);
        };
        if self
            .controls
            .get(&target)
            .is_some_and(FormControlState::is_effectively_disabled)
        {
            return Err(FormControlError::Immutable(target));
        }
        self.focus_control(tree, target, true)?;
        let kind = self.controls.get(&target).map(|c| c.kind);
        match kind {
            Some(ControlKind::Input(InputKind::Checkbox)) => {
                self.toggle_checkbox(tree, target)?;
            }
            Some(ControlKind::Input(InputKind::Radio)) => {
                self.select_radio(tree, target)?;
            }
            _ => {}
        }
        Ok(Some(target))
    }

    /// Sets a text/number/date/color/range value, clamping `maxlength`, updating DOM and validity.
    pub fn set_value(
        &mut self,
        tree: &mut DocumentTree,
        node: NodeId,
        new_value: &str,
    ) -> Result<(), FormControlError> {
        let (is_disabled, is_readonly, kind, maxlength) = {
            let ctrl = self
                .controls
                .get(&node)
                .ok_or(FormControlError::NotFound(node))?;
            (
                ctrl.is_effectively_disabled(),
                ctrl.readonly,
                ctrl.kind,
                ctrl.maxlength,
            )
        };
        if is_disabled || is_readonly {
            return Err(FormControlError::Immutable(node));
        }

        let mut normalized = match kind {
            ControlKind::Input(InputKind::Range) => {
                let ctrl = self.controls.get(&node).expect("present");
                let min_v = ctrl
                    .min
                    .as_deref()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let max_v = ctrl
                    .max
                    .as_deref()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(100.0);
                let parsed = new_value.trim().parse::<f64>().unwrap_or(min_v);
                let clamped = parsed.clamp(min_v.min(max_v), min_v.max(max_v));
                format_number_clean(clamped)
            }
            _ => new_value.to_string(),
        };

        if let Some(max_len) = maxlength {
            let char_count = normalized.chars().count();
            if char_count > max_len {
                normalized = normalized.chars().take(max_len).collect();
            }
        }

        if let Some(ctrl) = self.controls.get_mut(&node) {
            ctrl.value = normalized.clone();
            ctrl.recompute_validity();
        }
        self.push_states_to_dom(tree);

        let mut ev = DispatchEvent::new("input", EventTargetId(node.0), true, false, true);
        tree.dispatch_event(&mut ev);
        Ok(())
    }

    pub fn toggle_checkbox(
        &mut self,
        tree: &mut DocumentTree,
        node: NodeId,
    ) -> Result<bool, FormControlError> {
        let ctrl = self
            .controls
            .get_mut(&node)
            .ok_or(FormControlError::NotFound(node))?;
        if ctrl.is_effectively_disabled() {
            return Err(FormControlError::Immutable(node));
        }
        if !matches!(ctrl.kind, ControlKind::Input(InputKind::Checkbox)) {
            return Err(FormControlError::InvalidOperation(
                node,
                "control is not a checkbox".to_string(),
            ));
        }
        ctrl.checked = !ctrl.checked;
        let next = ctrl.checked;
        ctrl.recompute_validity();
        self.push_states_to_dom(tree);

        let mut ev = DispatchEvent::new("change", EventTargetId(node.0), true, false, false);
        tree.dispatch_event(&mut ev);
        Ok(next)
    }

    pub fn select_radio(
        &mut self,
        tree: &mut DocumentTree,
        node: NodeId,
    ) -> Result<(), FormControlError> {
        let (form_node, name, disabled) = {
            let ctrl = self
                .controls
                .get(&node)
                .ok_or(FormControlError::NotFound(node))?;
            if !matches!(ctrl.kind, ControlKind::Input(InputKind::Radio)) {
                return Err(FormControlError::InvalidOperation(
                    node,
                    "control is not a radio button".to_string(),
                ));
            }
            (
                ctrl.form_node,
                ctrl.name.clone(),
                ctrl.is_effectively_disabled(),
            )
        };
        if disabled {
            return Err(FormControlError::Immutable(node));
        }

        for (&other_id, ctrl) in self.controls.iter_mut() {
            if matches!(ctrl.kind, ControlKind::Input(InputKind::Radio)) {
                let same_group = match (&name, &ctrl.name) {
                    (Some(a), Some(b)) => a == b && ctrl.form_node == form_node,
                    _ => other_id == node,
                };
                if same_group {
                    ctrl.checked = other_id == node;
                    ctrl.recompute_validity();
                }
            }
        }
        self.reconcile_radio_group_validity();
        self.push_states_to_dom(tree);

        let mut ev = DispatchEvent::new("change", EventTargetId(node.0), true, false, false);
        tree.dispatch_event(&mut ev);
        Ok(())
    }

    pub fn set_select_open(&mut self, node: NodeId, open: bool) -> Result<(), FormControlError> {
        let ctrl = self
            .controls
            .get(&node)
            .ok_or(FormControlError::NotFound(node))?;
        if ctrl.is_effectively_disabled() {
            return Err(FormControlError::Immutable(node));
        }
        if !matches!(ctrl.kind, ControlKind::Select) {
            return Err(FormControlError::InvalidOperation(
                node,
                "control is not a <select>".to_string(),
            ));
        }
        self.open_select = if open { Some(node) } else { None };
        Ok(())
    }

    pub fn select_option_by_index(
        &mut self,
        tree: &mut DocumentTree,
        select_node: NodeId,
        option_index: usize,
    ) -> Result<String, FormControlError> {
        let ctrl = self
            .controls
            .get_mut(&select_node)
            .ok_or(FormControlError::NotFound(select_node))?;
        if ctrl.is_effectively_disabled() {
            return Err(FormControlError::Immutable(select_node));
        }
        if !matches!(ctrl.kind, ControlKind::Select) {
            return Err(FormControlError::InvalidOperation(
                select_node,
                "control is not a <select>".to_string(),
            ));
        }
        let Some(opt) = ctrl.options.get(option_index) else {
            return Err(FormControlError::InvalidOperation(
                select_node,
                format!("option index {option_index} out of bounds"),
            ));
        };
        if opt.disabled {
            return Err(FormControlError::Immutable(opt.node));
        }
        let chosen_value = opt.value.clone();
        for (idx, option) in ctrl.options.iter_mut().enumerate() {
            option.selected = idx == option_index;
        }
        ctrl.value = chosen_value.clone();
        ctrl.recompute_validity();
        self.open_select = None;
        self.push_states_to_dom(tree);

        let mut ev = DispatchEvent::new("change", EventTargetId(select_node.0), true, false, false);
        tree.dispatch_event(&mut ev);
        Ok(chosen_value)
    }

    pub fn set_files(
        &mut self,
        tree: &mut DocumentTree,
        node: NodeId,
        files: Vec<SelectedFile>,
    ) -> Result<(), FormControlError> {
        let ctrl = self
            .controls
            .get_mut(&node)
            .ok_or(FormControlError::NotFound(node))?;
        if ctrl.is_effectively_disabled() {
            return Err(FormControlError::Immutable(node));
        }
        if !matches!(ctrl.kind, ControlKind::Input(InputKind::File)) {
            return Err(FormControlError::InvalidOperation(
                node,
                "control is not <input type=\"file\">".to_string(),
            ));
        }
        let chosen = if ctrl.multiple {
            files
        } else {
            files.into_iter().take(1).collect()
        };
        ctrl.value = chosen.first().map(|f| f.name.clone()).unwrap_or_default();
        ctrl.files = chosen;
        ctrl.recompute_validity();
        self.push_states_to_dom(tree);

        let mut ev = DispatchEvent::new("change", EventTargetId(node.0), true, false, false);
        tree.dispatch_event(&mut ev);
        Ok(())
    }

    pub fn set_custom_validity(
        &mut self,
        tree: &mut DocumentTree,
        node: NodeId,
        error: Option<String>,
    ) -> Result<(), FormControlError> {
        let ctrl = self
            .controls
            .get_mut(&node)
            .ok_or(FormControlError::NotFound(node))?;
        ctrl.custom_error = error.filter(|s| !s.is_empty());
        ctrl.recompute_validity();
        self.reconcile_radio_group_validity();
        self.push_states_to_dom(tree);
        Ok(())
    }

    /// Resets every control belonging to `form_node` to its initial DOM default.
    pub fn reset_form(&mut self, tree: &mut DocumentTree, form_node: NodeId) {
        for ctrl in self.controls.values_mut() {
            if ctrl.form_node == Some(form_node) {
                ctrl.value = ctrl.default_value.clone();
                ctrl.checked = ctrl.default_checked;
                ctrl.files.clear();
                ctrl.custom_error = None;
                if matches!(ctrl.kind, ControlKind::Select) {
                    let mut chosen = None;
                    for (idx, opt) in ctrl.options.iter_mut().enumerate() {
                        opt.selected = idx == 0;
                        if opt.selected && chosen.is_none() {
                            chosen = Some(opt.value.clone());
                        }
                    }
                    ctrl.value = chosen.unwrap_or_default();
                }
                ctrl.recompute_validity();
            }
        }
        self.reconcile_radio_group_validity();
        self.push_states_to_dom(tree);
        let mut ev = DispatchEvent::new("reset", EventTargetId(form_node.0), true, true, false);
        tree.dispatch_event(&mut ev);
    }

    /// Validates all controls belonging to `form_node`.
    pub fn check_form_validity(&self, form_node: NodeId) -> Result<(), FormControlError> {
        for (&nid, ctrl) in &self.controls {
            if ctrl.form_node == Some(form_node) && !ctrl.validity.is_valid() {
                return Err(FormControlError::ValidationFailed {
                    node: nid,
                    message: ctrl.validity.validation_message(),
                });
            }
        }
        Ok(())
    }

    /// Collects `(name, value)` pairs for submission following HTML5 form dataset rules.
    pub fn collect_form_entries(
        &self,
        form_node: NodeId,
        submitter: Option<NodeId>,
    ) -> Result<Vec<(String, String)>, FormControlError> {
        self.check_form_validity(form_node)?;
        let mut out = Vec::new();
        for (&nid, ctrl) in &self.controls {
            if ctrl.form_node != Some(form_node) || ctrl.is_effectively_disabled() {
                continue;
            }
            let Some(name) = ctrl.name.as_deref().filter(|n| !n.is_empty()) else {
                continue;
            };
            match ctrl.kind {
                ControlKind::Input(InputKind::Submit) | ControlKind::Button(ButtonKind::Submit) => {
                    if submitter == Some(nid) {
                        out.push((name.to_string(), ctrl.value.clone()));
                    }
                }
                ControlKind::Input(InputKind::Reset | InputKind::Button)
                | ControlKind::Button(ButtonKind::Reset | ButtonKind::Button) => {}
                ControlKind::Input(InputKind::Checkbox | InputKind::Radio) => {
                    if ctrl.checked {
                        let val = if ctrl.value.is_empty() {
                            "on".to_string()
                        } else {
                            ctrl.value.clone()
                        };
                        out.push((name.to_string(), val));
                    }
                }
                ControlKind::Input(InputKind::File) => {
                    for f in &ctrl.files {
                        out.push((name.to_string(), f.name.clone()));
                    }
                }
                ControlKind::Select => {
                    for opt in &ctrl.options {
                        if opt.selected && !opt.disabled {
                            out.push((name.to_string(), opt.value.clone()));
                        }
                    }
                }
                _ => {
                    out.push((name.to_string(), ctrl.value.clone()));
                }
            }
        }
        Ok(out)
    }

    /// Serializes a validated form as `application/x-www-form-urlencoded`.
    pub fn submit_form_urlencoded(
        &self,
        tree: &mut DocumentTree,
        form_node: NodeId,
        submitter: Option<NodeId>,
    ) -> Result<String, FormControlError> {
        let entries = self.collect_form_entries(form_node, submitter)?;
        let mut ev = DispatchEvent::new("submit", EventTargetId(form_node.0), true, true, false);
        tree.dispatch_event(&mut ev);
        Ok(entries
            .into_iter()
            .map(|(k, v)| format!("{}={}", form_urlencode(&k), form_urlencode(&v)))
            .collect::<Vec<_>>()
            .join("&"))
    }

    /// Serializes a validated form as `multipart/form-data` including attached files.
    pub fn submit_form_multipart(
        &self,
        tree: &mut DocumentTree,
        form_node: NodeId,
        submitter: Option<NodeId>,
        boundary: &str,
    ) -> Result<Vec<u8>, FormControlError> {
        self.check_form_validity(form_node)?;
        let mut ev = DispatchEvent::new("submit", EventTargetId(form_node.0), true, true, false);
        tree.dispatch_event(&mut ev);

        let mut body = Vec::new();
        for (&nid, ctrl) in &self.controls {
            if ctrl.form_node != Some(form_node) || ctrl.is_effectively_disabled() {
                continue;
            }
            let Some(name) = ctrl.name.as_deref().filter(|n| !n.is_empty()) else {
                continue;
            };
            match ctrl.kind {
                ControlKind::Input(InputKind::File) => {
                    if ctrl.files.is_empty() {
                        append_multipart_file(
                            &mut body,
                            boundary,
                            name,
                            "",
                            "application/octet-stream",
                            &[],
                        );
                    } else {
                        for f in &ctrl.files {
                            append_multipart_file(
                                &mut body,
                                boundary,
                                name,
                                &f.name,
                                &f.mime_type,
                                &f.bytes,
                            );
                        }
                    }
                }
                ControlKind::Input(InputKind::Submit) | ControlKind::Button(ButtonKind::Submit) => {
                    if submitter == Some(nid) {
                        append_multipart_field(&mut body, boundary, name, &ctrl.value);
                    }
                }
                ControlKind::Input(InputKind::Reset | InputKind::Button)
                | ControlKind::Button(ButtonKind::Reset | ButtonKind::Button) => {}
                ControlKind::Input(InputKind::Checkbox | InputKind::Radio) => {
                    if ctrl.checked {
                        let val = if ctrl.value.is_empty() {
                            "on"
                        } else {
                            &ctrl.value
                        };
                        append_multipart_field(&mut body, boundary, name, val);
                    }
                }
                ControlKind::Select => {
                    for opt in &ctrl.options {
                        if opt.selected && !opt.disabled {
                            append_multipart_field(&mut body, boundary, name, &opt.value);
                        }
                    }
                }
                _ => append_multipart_field(&mut body, boundary, name, &ctrl.value),
            }
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        Ok(body)
    }

    /// Emits `DisplayItem` primitives for all laid-out form controls (password values masked with `●`).
    pub fn emit_display_items(
        &self,
        layout_boxes: &BTreeMap<NodeId, LayoutRect>,
    ) -> Vec<DisplayItem> {
        let mut items = Vec::new();
        for (&nid, ctrl) in &self.controls {
            let Some(&rect) = layout_boxes.get(&nid) else {
                continue;
            };
            let disabled = ctrl.is_effectively_disabled();
            let bg = if disabled {
                RgbaColor::new(236, 238, 241, 255)
            } else if matches!(
                ctrl.kind,
                ControlKind::Button(_)
                    | ControlKind::Input(InputKind::Submit | InputKind::Reset | InputKind::Button)
            ) {
                RgbaColor::new(230, 236, 245, 255)
            } else {
                RgbaColor::WHITE
            };
            let border_color = if !ctrl.validity.is_valid() {
                RgbaColor::new(205, 45, 45, 255)
            } else if ctrl.focused {
                RgbaColor::new(32, 108, 224, 255)
            } else {
                RgbaColor::new(138, 145, 156, 255)
            };

            match ctrl.kind {
                ControlKind::Input(InputKind::Checkbox) => {
                    items.push(DisplayItem::SolidRect { rect, color: bg });
                    items.push(DisplayItem::Border {
                        rect,
                        widths: BoxEdges {
                            top: 1.5,
                            right: 1.5,
                            bottom: 1.5,
                            left: 1.5,
                        },
                        color: border_color,
                    });
                    if ctrl.checked {
                        let inset = LayoutRect::new(
                            rect.origin.x + 4.0,
                            rect.origin.y + 4.0,
                            (rect.size.width - 8.0).max(4.0),
                            (rect.size.height - 8.0).max(4.0),
                        );
                        items.push(DisplayItem::SolidRect {
                            rect: inset,
                            color: RgbaColor::new(32, 108, 224, 255),
                        });
                    }
                }
                ControlKind::Input(InputKind::Radio) => {
                    items.push(DisplayItem::SolidRect { rect, color: bg });
                    items.push(DisplayItem::Border {
                        rect,
                        widths: BoxEdges {
                            top: 1.5,
                            right: 1.5,
                            bottom: 1.5,
                            left: 1.5,
                        },
                        color: border_color,
                    });
                    if ctrl.checked {
                        let dot = LayoutRect::new(
                            rect.origin.x + rect.size.width * 0.28,
                            rect.origin.y + rect.size.height * 0.28,
                            (rect.size.width * 0.44).max(4.0),
                            (rect.size.height * 0.44).max(4.0),
                        );
                        items.push(DisplayItem::SolidRect {
                            rect: dot,
                            color: RgbaColor::new(32, 108, 224, 255),
                        });
                    }
                }
                ControlKind::Input(InputKind::Range) => {
                    let track_y = rect.origin.y + rect.size.height * 0.5 - 2.0;
                    items.push(DisplayItem::SolidRect {
                        rect: LayoutRect::new(rect.origin.x, track_y, rect.size.width, 4.0),
                        color: RgbaColor::new(205, 212, 222, 255),
                    });
                    let min_v = ctrl
                        .min
                        .as_deref()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    let max_v = ctrl
                        .max
                        .as_deref()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(100.0);
                    let cur = ctrl.value.parse::<f32>().unwrap_or(min_v);
                    let frac = if (max_v - min_v).abs() > 1e-6 {
                        ((cur - min_v) / (max_v - min_v)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let thumb_x = rect.origin.x + frac * (rect.size.width - 12.0).max(0.0);
                    items.push(DisplayItem::SolidRect {
                        rect: LayoutRect::new(
                            thumb_x,
                            rect.origin.y + 2.0,
                            12.0,
                            (rect.size.height - 4.0).max(8.0),
                        ),
                        color: RgbaColor::new(32, 108, 224, 255),
                    });
                }
                ControlKind::Input(InputKind::Color) => {
                    let swatch = parse_hex_color(&ctrl.value).unwrap_or(RgbaColor::BLACK);
                    items.push(DisplayItem::Border {
                        rect,
                        widths: BoxEdges {
                            top: 1.5,
                            right: 1.5,
                            bottom: 1.5,
                            left: 1.5,
                        },
                        color: border_color,
                    });
                    items.push(DisplayItem::SolidRect {
                        rect: LayoutRect::new(
                            rect.origin.x + 3.0,
                            rect.origin.y + 3.0,
                            (rect.size.width - 6.0).max(4.0),
                            (rect.size.height - 6.0).max(4.0),
                        ),
                        color: swatch,
                    });
                }
                _ => {
                    items.push(DisplayItem::SolidRect { rect, color: bg });
                    items.push(DisplayItem::Border {
                        rect,
                        widths: BoxEdges {
                            top: if ctrl.focused { 2.0 } else { 1.0 },
                            right: if ctrl.focused { 2.0 } else { 1.0 },
                            bottom: if ctrl.focused { 2.0 } else { 1.0 },
                            left: if ctrl.focused { 2.0 } else { 1.0 },
                        },
                        color: border_color,
                    });
                    let text = ctrl.display_text();
                    if !text.is_empty() {
                        let text_color = if disabled {
                            RgbaColor::new(125, 130, 140, 255)
                        } else if ctrl.value.is_empty() && !ctrl.placeholder.is_empty() {
                            RgbaColor::new(140, 146, 156, 255)
                        } else {
                            RgbaColor::BLACK
                        };
                        items.push(DisplayItem::GlyphRun {
                            origin: LayoutPoint {
                                x: rect.origin.x + 6.0,
                                y: rect.origin.y + (rect.size.height * 0.65).max(14.0),
                            },
                            text,
                            font_size_px: 14.0,
                            color: text_color,
                        });
                    }
                }
            }
        }
        items
    }

    /// Builds `accesskit::TreeUpdate` via `a11y-bridge` and synchronizes live form states,
    /// redacting plaintext on `<input type="password">`.
    pub fn sync_accessibility_tree(
        &self,
        tree: &DocumentTree,
        styles: &DocumentStyleHost,
        layout_root: &LayoutBox,
    ) -> TreeUpdate {
        let mut update = build_accessibility_tree(tree, styles, layout_root, self.focused_node);
        for (access_id, node) in &mut update.nodes {
            let nid = NodeId(access_id.0);
            if let Some(ctrl) = self.controls.get(&nid) {
                if ctrl.is_effectively_disabled() {
                    node.set_disabled();
                } else {
                    node.clear_disabled();
                }
                if ctrl.readonly {
                    node.set_read_only();
                }
                if ctrl.required {
                    node.set_required();
                }
                if !ctrl.validity.is_valid() {
                    node.set_invalid(Invalid::True);
                } else {
                    node.clear_invalid();
                }
                if ctrl.kind.is_checkable_control() {
                    node.set_toggled(if ctrl.checked {
                        Toggled::True
                    } else {
                        Toggled::False
                    });
                } else if ctrl.is_password() {
                    // Never expose plaintext password value to accessibility snapshots.
                    node.set_value("●".repeat(ctrl.value.chars().count()));
                } else if !ctrl.value.is_empty()
                    && !matches!(
                        ctrl.kind,
                        ControlKind::Button(_)
                            | ControlKind::Input(
                                InputKind::Submit | InputKind::Reset | InputKind::Button
                            )
                    )
                {
                    node.set_value(ctrl.value.clone());
                }
            }
        }
        if let Some(focused) = self.focused_node {
            let fid = AccessNodeId(focused.0);
            if update.nodes.iter().any(|(id, _)| *id == fid) {
                update.focus = fid;
            }
        }
        update
    }
}

impl ControlKind {
    fn is_checkable_control(self) -> bool {
        matches!(
            self,
            ControlKind::Input(InputKind::Checkbox | InputKind::Radio)
        )
    }
}

fn collect_forms_by_id(tree: &DocumentTree, node_id: NodeId, out: &mut BTreeMap<String, NodeId>) {
    if let Some(node) = tree.node(node_id)
        && let NodeKind::Element(el) = &node.kind
        && el.tag_name.eq_ignore_ascii_case("form")
        && let Some(id) = el.id()
    {
        out.insert(id.to_string(), node_id);
    }
    for &cid in tree.children(node_id) {
        collect_forms_by_id(tree, cid, out);
    }
}

fn scan_dom_controls(
    tree: &DocumentTree,
    node_id: NodeId,
    current_form: Option<NodeId>,
    inherited_fieldset_disabled: bool,
    forms_by_id: &BTreeMap<String, NodeId>,
    out: &mut Vec<FormControlState>,
) {
    let Some(node) = tree.node(node_id) else {
        return;
    };
    let mut next_form = current_form;
    let mut next_fieldset_disabled = inherited_fieldset_disabled;

    if let NodeKind::Element(el) = &node.kind {
        let tag = el.tag_name.to_ascii_lowercase();
        if tag == "form" {
            next_form = Some(node_id);
        } else if tag == "fieldset" && el.attr("disabled").is_some() {
            next_fieldset_disabled = true;
        }

        let explicit_form = el
            .attr("form")
            .and_then(|fid| forms_by_id.get(fid).copied())
            .or(next_form);

        if let Some(ctrl) = build_control_from_element(
            tree,
            node_id,
            el,
            explicit_form,
            inherited_fieldset_disabled,
        ) {
            out.push(ctrl);
        }

        if tag == "fieldset" && el.attr("disabled").is_some() {
            // HTML5 §4.10.15: The first `<legend>` child of a disabled `<fieldset>` is exempt!
            let mut seen_first_legend = false;
            for &cid in tree.children(node_id) {
                let is_first_legend = if !seen_first_legend {
                    tree.node(cid)
                        .and_then(|n| n.as_element_data())
                        .is_some_and(|ce| ce.tag_name.eq_ignore_ascii_case("legend"))
                } else {
                    false
                };
                if is_first_legend {
                    seen_first_legend = true;
                    scan_dom_controls(
                        tree,
                        cid,
                        next_form,
                        inherited_fieldset_disabled,
                        forms_by_id,
                        out,
                    );
                } else {
                    scan_dom_controls(
                        tree,
                        cid,
                        next_form,
                        next_fieldset_disabled,
                        forms_by_id,
                        out,
                    );
                }
            }
            return;
        }
    }

    for &cid in tree.children(node_id) {
        scan_dom_controls(
            tree,
            cid,
            next_form,
            next_fieldset_disabled,
            forms_by_id,
            out,
        );
    }
}

fn build_control_from_element(
    tree: &DocumentTree,
    node_id: NodeId,
    el: &ElementData,
    form_node: Option<NodeId>,
    fieldset_disabled: bool,
) -> Option<FormControlState> {
    let tag = el.tag_name.to_ascii_lowercase();
    let kind = match tag.as_str() {
        "input" => ControlKind::Input(InputKind::from_attr(el.attr("type"))),
        "textarea" => ControlKind::Textarea,
        "select" => ControlKind::Select,
        "button" => ControlKind::Button(ButtonKind::from_attr(el.attr("type"))),
        _ => return None,
    };

    let disabled = el.attr("disabled").is_some();
    let readonly = el.attr("readonly").is_some();
    let required = el.attr("required").is_some();
    let multiple = el.attr("multiple").is_some();
    let name = el.attr("name").map(str::to_string);
    let placeholder = el.attr("placeholder").unwrap_or("").to_string();
    let pattern = el.attr("pattern").map(str::to_string);
    let min = el.attr("min").map(str::to_string);
    let max = el.attr("max").map(str::to_string);
    let step = el.attr("step").map(str::to_string);
    let minlength = el
        .attr("minlength")
        .and_then(|s| s.trim().parse::<usize>().ok());
    let maxlength = el
        .attr("maxlength")
        .and_then(|s| s.trim().parse::<usize>().ok());
    let rows = el
        .attr("rows")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(2);
    let cols = el
        .attr("cols")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(20);

    let mut options = Vec::new();
    let mut default_value = match kind {
        ControlKind::Textarea => collect_text_children(tree, node_id),
        ControlKind::Select => {
            collect_select_options(tree, node_id, &mut options);
            if !options.is_empty() && !options.iter().any(|o| o.selected) {
                options[0].selected = true;
            }
            options
                .iter()
                .find(|o| o.selected)
                .map(|o| o.value.clone())
                .unwrap_or_default()
        }
        ControlKind::Button(_) => el
            .attr("value")
            .map(str::to_string)
            .unwrap_or_else(|| collect_text_children(tree, node_id)),
        ControlKind::Input(InputKind::Range) => el.attr("value").unwrap_or("50").to_string(),
        ControlKind::Input(InputKind::Color) => el.attr("value").unwrap_or("#000000").to_string(),
        ControlKind::Input(_) => el.attr("value").unwrap_or("").to_string(),
    };
    if matches!(
        kind,
        ControlKind::Input(InputKind::Checkbox | InputKind::Radio)
    ) && el.attr("value").is_none()
    {
        default_value = "on".to_string();
    }

    let default_checked = el.attr("checked").is_some();

    let mut state = FormControlState {
        node: node_id,
        kind,
        form_node,
        name,
        value: default_value.clone(),
        default_value,
        placeholder,
        checked: default_checked,
        default_checked,
        disabled,
        fieldset_disabled,
        readonly,
        required,
        multiple,
        pattern,
        min,
        max,
        step,
        minlength,
        maxlength,
        rows,
        cols,
        options,
        files: Vec::new(),
        focused: el.state.contains(ElementState::FOCUS),
        focus_visible: el.state.contains(ElementState::FOCUS_VISIBLE),
        custom_error: None,
        validity: ValidityState::default(),
    };
    state.recompute_validity();
    Some(state)
}

fn collect_text_children(tree: &DocumentTree, node_id: NodeId) -> String {
    let mut out = String::new();
    for &cid in tree.children(node_id) {
        if let Some(txt) = tree.text_content(cid) {
            out.push_str(txt);
        }
    }
    out
}

fn collect_select_options(tree: &DocumentTree, node_id: NodeId, out: &mut Vec<SelectOption>) {
    for &cid in tree.children(node_id) {
        if let Some(node) = tree.node(cid)
            && let NodeKind::Element(el) = &node.kind
        {
            if el.tag_name.eq_ignore_ascii_case("option") {
                let label = collect_text_children(tree, cid).trim().to_string();
                let value = el
                    .attr("value")
                    .map(str::to_string)
                    .unwrap_or_else(|| label.clone());
                let disabled = el.attr("disabled").is_some();
                let selected = el.attr("selected").is_some();
                out.push(SelectOption {
                    node: cid,
                    value,
                    label,
                    disabled,
                    selected,
                });
            } else if el.tag_name.eq_ignore_ascii_case("optgroup") {
                collect_select_options(tree, cid, out);
            }
        }
    }
}

fn find_element_by_dom_id(tree: &DocumentTree, node_id: NodeId, target_id: &str) -> Option<NodeId> {
    if let Some(node) = tree.node(node_id)
        && let NodeKind::Element(el) = &node.kind
        && el.id() == Some(target_id)
    {
        return Some(node_id);
    }
    for &cid in tree.children(node_id) {
        if let Some(found) = find_element_by_dom_id(tree, cid, target_id) {
            return Some(found);
        }
    }
    None
}

fn find_first_labelable_descendant(
    tree: &DocumentTree,
    node_id: NodeId,
    controls: &BTreeMap<NodeId, FormControlState>,
) -> Option<NodeId> {
    for &cid in tree.children(node_id) {
        if controls.contains_key(&cid) {
            return Some(cid);
        }
        if let Some(found) = find_first_labelable_descendant(tree, cid, controls) {
            return Some(found);
        }
    }
    None
}

fn is_valid_html_email(val: &str) -> bool {
    let trimmed = val.trim();
    let Some((local, domain)) = trimmed.split_once('@') else {
        return false;
    };
    !local.is_empty()
        && !domain.is_empty()
        && !trimmed.chars().any(char::is_whitespace)
        && !domain.contains('@')
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
}

fn is_valid_html_url(val: &str) -> bool {
    let trimmed = val.trim();
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        !scheme.is_empty()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
            && !rest.is_empty()
            && !trimmed.chars().any(char::is_whitespace)
    } else {
        false
    }
}

fn is_valid_iso_date(val: &str) -> bool {
    let bytes = val.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    let Ok(year) = val[0..4].parse::<u32>() else {
        return false;
    };
    let Ok(month) = val[5..7].parse::<u32>() else {
        return false;
    };
    let Ok(day) = val[8..10].parse::<u32>() else {
        return false;
    };
    if year == 0 || !(1..=12).contains(&month) {
        return false;
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400) {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    (1..=max_day).contains(&day)
}

fn is_valid_hex_color(val: &str) -> bool {
    parse_hex_color(val).is_some()
}

fn parse_hex_color(val: &str) -> Option<RgbaColor> {
    let hex = val.strip_prefix('#')?;
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some(RgbaColor::new(r, g, b, 255))
}

/// Clean-room anchored pattern matcher supporting character classes (`[A-Z]`, `[0-9]`, `[^...]`),
/// `\d`, `\w`, `\s`, `.`, literals, and quantifiers (`*`, `+`, `?`, `{m}`, `{m,n}`).
fn matches_simple_anchored_pattern(pattern: &str, input: &str) -> bool {
    #[derive(Clone)]
    enum Atom {
        Any,
        Literal(char),
        Digit,
        Word,
        Space,
        Class {
            negated: bool,
            ranges: Vec<(char, char)>,
        },
    }
    #[derive(Clone)]
    struct Token {
        atom: Atom,
        min: usize,
        max: Option<usize>,
    }

    fn parse_tokens(pat: &str) -> Option<Vec<Token>> {
        let chars: Vec<char> = pat.chars().collect();
        let mut i = 0;
        if chars.first() == Some(&'^') {
            i += 1;
        }
        let end = if chars.last() == Some(&'$') && chars.len() > i {
            chars.len() - 1
        } else {
            chars.len()
        };
        let mut tokens = Vec::new();
        while i < end {
            let atom = match chars[i] {
                '.' => {
                    i += 1;
                    Atom::Any
                }
                '\\' if i + 1 < end => {
                    i += 1;
                    let c = chars[i];
                    i += 1;
                    match c {
                        'd' => Atom::Digit,
                        'w' => Atom::Word,
                        's' => Atom::Space,
                        other => Atom::Literal(other),
                    }
                }
                '[' => {
                    i += 1;
                    let negated = if i < end && chars[i] == '^' {
                        i += 1;
                        true
                    } else {
                        false
                    };
                    let mut ranges = Vec::new();
                    while i < end && chars[i] != ']' {
                        let start = chars[i];
                        if i + 2 < end && chars[i + 1] == '-' && chars[i + 2] != ']' {
                            let finish = chars[i + 2];
                            ranges.push((start.min(finish), start.max(finish)));
                            i += 3;
                        } else {
                            ranges.push((start, start));
                            i += 1;
                        }
                    }
                    if i >= end || chars[i] != ']' {
                        return None;
                    }
                    i += 1;
                    Atom::Class { negated, ranges }
                }
                c => {
                    i += 1;
                    Atom::Literal(c)
                }
            };

            let (min, max) = if i < end {
                match chars[i] {
                    '*' => {
                        i += 1;
                        (0, None)
                    }
                    '+' => {
                        i += 1;
                        (1, None)
                    }
                    '?' => {
                        i += 1;
                        (0, Some(1))
                    }
                    '{' => {
                        if let Some(close_rel) = chars[i + 1..end].iter().position(|&c| c == '}') {
                            let inner: String = chars[i + 1..i + 1 + close_rel].iter().collect();
                            i += close_rel + 2;
                            if let Some((a, b)) = inner.split_once(',') {
                                let min_v = a.trim().parse::<usize>().ok()?;
                                let max_v = if b.trim().is_empty() {
                                    None
                                } else {
                                    Some(b.trim().parse::<usize>().ok()?)
                                };
                                (min_v, max_v)
                            } else {
                                let exact = inner.trim().parse::<usize>().ok()?;
                                (exact, Some(exact))
                            }
                        } else {
                            (1, Some(1))
                        }
                    }
                    _ => (1, Some(1)),
                }
            } else {
                (1, Some(1))
            };
            tokens.push(Token { atom, min, max });
        }
        Some(tokens)
    }

    fn atom_matches(atom: &Atom, c: char) -> bool {
        match atom {
            Atom::Any => c != '\n',
            Atom::Literal(lit) => *lit == c,
            Atom::Digit => c.is_ascii_digit(),
            Atom::Word => c.is_ascii_alphanumeric() || c == '_',
            Atom::Space => c.is_whitespace(),
            Atom::Class { negated, ranges } => {
                let hit = ranges.iter().any(|&(lo, hi)| c >= lo && c <= hi);
                if *negated { !hit } else { hit }
            }
        }
    }

    fn match_rec(tokens: &[Token], ti: usize, chars: &[char], ci: usize) -> bool {
        if ti == tokens.len() {
            return ci == chars.len();
        }
        let tok = &tokens[ti];
        let max_possible = match tok.max {
            Some(m) => m.min(chars.len() - ci),
            None => chars.len() - ci,
        };
        let mut count = 0;
        while count < max_possible && atom_matches(&tok.atom, chars[ci + count]) {
            count += 1;
        }
        if count < tok.min {
            return false;
        }
        for len in (tok.min..=count).rev() {
            if match_rec(tokens, ti + 1, chars, ci + len) {
                return true;
            }
        }
        false
    }

    let Some(tokens) = parse_tokens(pattern) else {
        return false;
    };
    let chars: Vec<char> = input.chars().collect();
    match_rec(&tokens, 0, &chars, 0)
}

fn format_number_clean(val: f64) -> String {
    if (val - val.round()).abs() < 1e-9 {
        format!("{}", val.round() as i64)
    } else {
        format!("{val}")
    }
}

fn form_urlencode(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'*' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

fn append_multipart_field(out: &mut Vec<u8>, boundary: &str, name: &str, value: &str) {
    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        )
        .as_bytes(),
    );
}

fn append_multipart_file(
    out: &mut Vec<u8>,
    boundary: &str,
    name: &str,
    filename: &str,
    mime_type: &str,
    bytes: &[u8],
) {
    out.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {mime_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    out.extend_from_slice(bytes);
    out.extend_from_slice(b"\r\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::layout::{FormattingContextKind, LayoutSize};
    use css_cascade::media_supports::MediaEnvironment;
    use dom_core::parse_html_document;

    fn find_by_id(tree: &DocumentTree, dom_id: &str) -> NodeId {
        find_element_by_dom_id(tree, tree.root_node_id(), dom_id).expect("dom id should exist")
    }

    trait ElementStateExt {
        fn element_state_of(&self, id: NodeId) -> ElementState;
    }

    impl ElementStateExt for DocumentTree {
        fn element_state_of(&self, id: NodeId) -> ElementState {
            self.node(id)
                .and_then(|n| n.as_element_data())
                .map(|e| e.state)
                .unwrap_or_default()
        }
    }

    #[test]
    fn checkbox_radio_groups_fieldset_disable_and_label_activation() {
        let html = r#"<!DOCTYPE html>
<html><body>
  <form id="f1">
    <label id="lbl-chk" for="agree">Agree</label>
    <input id="agree" type="checkbox" name="agree" required />
    <input id="r1" type="radio" name="plan" value="free" required />
    <input id="r2" type="radio" name="plan" value="pro" required />
    <fieldset disabled>
      <legend><input id="legend-in" type="text" name="legend_in" value="active" /></legend>
      <input id="fs-in" type="text" name="fs_in" value="locked" />
    </fieldset>
  </form>
</body></html>"#;

        let mut tree = parse_html_document(html);
        let mut reg = FormControlRegistry::new();
        reg.sync_from_dom(&mut tree);

        let agree = find_by_id(&tree, "agree");
        let lbl = find_by_id(&tree, "lbl-chk");
        let r1 = find_by_id(&tree, "r1");
        let r2 = find_by_id(&tree, "r2");
        let legend_in = find_by_id(&tree, "legend-in");
        let fs_in = find_by_id(&tree, "fs-in");
        let form = find_by_id(&tree, "f1");

        // Fieldset disabled cascades to fs-in, but exempts first legend child!
        assert!(reg.get(fs_in).unwrap().is_effectively_disabled());
        assert!(!reg.get(legend_in).unwrap().is_effectively_disabled());
        assert!(
            tree.element_state_of(fs_in)
                .contains(ElementState::DISABLED)
        );
        assert!(
            !tree
                .element_state_of(legend_in)
                .contains(ElementState::DISABLED)
        );

        // Required checkbox starts invalid, label activation checks and clears invalid
        assert!(!reg.get(agree).unwrap().validity.is_valid());
        assert_eq!(reg.activate_label(&mut tree, lbl).unwrap(), Some(agree));
        assert!(reg.get(agree).unwrap().checked);
        assert!(reg.get(agree).unwrap().validity.is_valid());
        assert!(tree.element_state_of(agree).contains(ElementState::CHECKED));

        // Radio group mutual exclusion + validity clearing
        reg.select_radio(&mut tree, r2).unwrap();
        assert!(!reg.get(r1).unwrap().checked);
        assert!(reg.get(r2).unwrap().checked);
        assert!(reg.get(r1).unwrap().validity.is_valid());
        assert!(reg.get(r2).unwrap().validity.is_valid());

        let encoded = reg.submit_form_urlencoded(&mut tree, form, None).unwrap();
        assert_eq!(encoded, "agree=on&plan=pro&legend_in=active");
    }

    #[test]
    fn constraint_validation_password_masking_select_and_multipart() {
        let html = r##"<!DOCTYPE html>
<html><body>
  <form id="signup">
    <input id="email" type="email" name="email" required />
    <input id="code" type="text" name="code" pattern="[A-Z]{3}-\d{2}" minlength="6" maxlength="6" />
    <input id="age" type="number" name="age" min="18" max="120" step="1" value="25" />
    <input id="pw" type="password" name="pw" value="secret123" />
    <select id="country" name="country">
      <option value="au">Australia</option>
      <option value="jp">Japan</option>
    </select>
    <input id="avatar" type="file" name="avatar" />
    <input id="slider" type="range" min="0" max="10" value="5" />
    <input id="col" type="color" value="#336699" />
    <input id="dt" type="date" min="2020-01-01" max="2030-12-31" value="2026-06-15" />
    <button id="go" type="submit" name="action" value="send">Send</button>
  </form>
</body></html>"##;

        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::with_media(MediaEnvironment::default());
        styles.resolve_styles(&mut tree, &[]);

        let mut reg = FormControlRegistry::new();
        reg.sync_from_dom(&mut tree);

        let form = find_by_id(&tree, "signup");
        let email = find_by_id(&tree, "email");
        let code = find_by_id(&tree, "code");
        let age = find_by_id(&tree, "age");
        let pw = find_by_id(&tree, "pw");
        let country = find_by_id(&tree, "country");
        let avatar = find_by_id(&tree, "avatar");
        let slider = find_by_id(&tree, "slider");
        let go = find_by_id(&tree, "go");

        // Email starts missing -> invalid
        assert!(reg.check_form_validity(form).is_err());
        reg.set_value(&mut tree, email, "not-an-email").unwrap();
        assert!(reg.get(email).unwrap().validity.type_mismatch);
        reg.set_value(&mut tree, email, "alice@example.org")
            .unwrap();
        assert!(reg.get(email).unwrap().validity.is_valid());

        // Pattern + maxlength clamp
        reg.set_value(&mut tree, code, "abc-12").unwrap();
        assert!(reg.get(code).unwrap().validity.pattern_mismatch);
        reg.set_value(&mut tree, code, "ABC-42999").unwrap();
        assert_eq!(reg.get(code).unwrap().value, "ABC-42");
        assert!(reg.get(code).unwrap().validity.is_valid());

        // Number range bounds
        reg.set_value(&mut tree, age, "15").unwrap();
        assert!(reg.get(age).unwrap().validity.range_underflow);
        reg.set_value(&mut tree, age, "30").unwrap();
        assert!(reg.get(age).unwrap().validity.is_valid());

        // Select dropdown
        assert_eq!(
            reg.select_option_by_index(&mut tree, country, 1).unwrap(),
            "jp"
        );

        // Range clamping
        reg.set_value(&mut tree, slider, "99").unwrap();
        assert_eq!(reg.get(slider).unwrap().value, "10");

        // File upload + multipart
        reg.set_files(
            &mut tree,
            avatar,
            vec![SelectedFile {
                name: "pic.png".to_string(),
                mime_type: "image/png".to_string(),
                bytes: vec![1, 2, 3, 4],
            }],
        )
        .unwrap();

        let multipart = reg
            .submit_form_multipart(&mut tree, form, Some(go), "BOUNDARY")
            .unwrap();
        let multipart_str = String::from_utf8_lossy(&multipart);
        assert!(multipart_str.contains("name=\"country\"\r\n\r\njp"));
        assert!(multipart_str.contains("filename=\"pic.png\""));
        assert!(multipart_str.contains("name=\"action\"\r\n\r\nsend"));

        // Password masking in DisplayItem and accesskit TreeUpdate
        let mut boxes = BTreeMap::new();
        boxes.insert(pw, LayoutRect::new(10.0, 10.0, 180.0, 28.0));
        let display_items = reg.emit_display_items(&boxes);
        assert!(display_items.iter().any(|item| matches!(
            item,
            DisplayItem::GlyphRun { text, .. } if text == "●●●●●●●●●"
        )));
        assert!(!display_items.iter().any(|item| matches!(
            item,
            DisplayItem::GlyphRun { text, .. } if text.contains("secret123")
        )));

        let root_el = tree.document_element().unwrap();
        let layout_root = LayoutBox {
            node: root_el,
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(0.0, 0.0, 800.0, 600.0),
            padding: BoxEdges::default(),
            border: BoxEdges::default(),
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: 800.0,
                height: 600.0,
            },
            baseline: None,
            children: Vec::new(),
        };
        reg.focus_control(&mut tree, pw, true).unwrap();
        let tree_update = reg.sync_accessibility_tree(&tree, &styles, &layout_root);
        let pw_a11y = tree_update
            .nodes
            .iter()
            .find(|(id, _)| *id == AccessNodeId(pw.0))
            .map(|(_, n)| n)
            .unwrap();
        assert_eq!(pw_a11y.value(), Some("●●●●●●●●●"));
        assert_eq!(tree_update.focus, AccessNodeId(pw.0));
    }
}
