//! End-to-end headless tests for `forms-ime` (`ATP-11A-1`..`11A-4`) integrated with
//! `dom-core`, `css-cascade`, `layout-fc`, `css-layout-bridge`, `render-vello-etalon`,
//! and `a11y-bridge`.

use std::collections::BTreeMap;
use std::path::Path;

use accesskit::{Invalid, NodeId as AccessNodeId, Role, Toggled};
use browser_abi::dom::{ElementState, NodeId};
use browser_abi::ipc::{CallerContext, WireImeEvent};
use browser_abi::layout::{DisplayItem, LayoutBox, LayoutPoint, LayoutRect, LayoutSize};
use css_cascade::media_supports::MediaEnvironment;
use css_layout_bridge::layout_and_paint_document;
use dom_core::{DocumentStyleHost, DocumentTree, parse_html_document};
use forms_ime::{
    ClipboardBackend, ClipboardController, ClipboardError, DeadKeyKind, DragDropController,
    DragPayload, FormControlError, FormControlRegistry, ImeCompositionController,
    InMemoryClipboard, TextSelectionState,
};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{PermissionCapability, PermissionDecision, PermissionKind};
use layout_fc::text::DeterministicTestMeasurer;
use render_vello_etalon::{CompositorRenderer, RenderBackendPolicy};
use winit::event::Ime as WinitImeEvent;

fn find_by_id(tree: &DocumentTree, dom_id: &str) -> NodeId {
    let mut stack = vec![tree.root_node_id()];
    while let Some(id) = stack.pop() {
        if let Some(el) = tree.node(id).and_then(|n| n.as_element_data())
            && el.id() == Some(dom_id)
        {
            return id;
        }
        for &c in tree.children(id).iter().rev() {
            stack.push(c);
        }
    }
    panic!("element #{dom_id} not found");
}

fn collect_layout_rects(
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
    out: &mut BTreeMap<NodeId, LayoutRect>,
) {
    let abs = LayoutRect::new(
        parent_abs.x + lbox.border_box.origin.x,
        parent_abs.y + lbox.border_box.origin.y,
        lbox.border_box.size.width,
        lbox.border_box.size.height,
    );
    out.insert(lbox.node, abs);
    let next_origin = abs.origin;
    for child in &lbox.children {
        collect_layout_rects(child, next_origin, out);
    }
}

struct DeniedClipboardPerms;

impl PermissionCapability for DeniedClipboardPerms {
    fn query_permission(
        &self,
        _caller: &CallerContext,
        _kind: PermissionKind,
    ) -> PermissionDecision {
        PermissionDecision::Denied
    }

    fn request_permission(
        &mut self,
        _caller: &CallerContext,
        _kind: PermissionKind,
    ) -> Result<PermissionDecision, CapabilityError> {
        Ok(PermissionDecision::Denied)
    }
}

#[test]
fn full_html5_form_ime_selection_clipboard_dnd_render_and_a11y_e2e() {
    let html = r#"<!DOCTYPE html>
<html>
<head>
  <style>
    body { margin: 12px; width: 640px; }
    form { display: block; }
    input, textarea, select, button { display: block; width: 240px; height: 28px; margin-bottom: 8px; }
    textarea { height: 64px; }
  </style>
</head>
<body>
  <form id="profile-form">
    <div id="drag-chip" draggable="true">Café</div>
    <label id="lbl-name" for="name">Name</label>
    <input id="name" type="text" name="name" required />
    <input id="email" type="email" name="email" required />
    <input id="pw" type="password" name="password" value="s3cr3t!" />
    <input id="age" type="number" name="age" min="18" max="99" value="22" />
    <textarea id="bio" name="bio">Bio:</textarea>
    <select id="region" name="region">
      <option value="apac">APAC</option>
      <option value="emea">EMEA</option>
    </select>
    <input id="agree" type="checkbox" name="agree" required />
    <input id="tier-a" type="radio" name="tier" value="a" required />
    <input id="tier-b" type="radio" name="tier" value="b" required />
    <input id="avatar" type="file" name="avatar" />
    <fieldset disabled>
      <legend><input id="legend-note" type="text" name="legend_note" value="ok" /></legend>
      <input id="locked" type="text" name="locked" value="disabled-val" />
    </fieldset>
    <button id="submit-btn" type="submit" name="submit_action" value="save">Save</button>
  </form>
</body>
</html>"#;

    let mut tree = parse_html_document(html);
    let mut styles = DocumentStyleHost::with_media(MediaEnvironment::default());
    styles.resolve_styles(&mut tree, &[]);

    let mut controls = FormControlRegistry::new();
    controls.sync_from_dom(&mut tree);

    let form = find_by_id(&tree, "profile-form");
    let drag_chip = find_by_id(&tree, "drag-chip");
    let lbl_name = find_by_id(&tree, "lbl-name");
    let name_in = find_by_id(&tree, "name");
    let email_in = find_by_id(&tree, "email");
    let pw_in = find_by_id(&tree, "pw");
    let bio = find_by_id(&tree, "bio");
    let region = find_by_id(&tree, "region");
    let agree = find_by_id(&tree, "agree");
    let tier_b = find_by_id(&tree, "tier-b");
    let avatar = find_by_id(&tree, "avatar");
    let legend_note = find_by_id(&tree, "legend-note");
    let locked = find_by_id(&tree, "locked");
    let submit_btn = find_by_id(&tree, "submit-btn");

    // Fieldset disabled check
    assert!(controls.get(locked).unwrap().is_effectively_disabled());
    assert!(!controls.get(legend_note).unwrap().is_effectively_disabled());
    assert!(matches!(
        controls.set_value(&mut tree, locked, "hack"),
        Err(FormControlError::Immutable(_))
    ));

    // Layout & initial render
    let mut measurer = DeterministicTestMeasurer::new();
    let frame_out = layout_and_paint_document(
        &tree,
        &styles,
        LayoutSize {
            width: 800.0,
            height: 700.0,
        },
        &mut measurer,
    );
    let mut box_rects = BTreeMap::new();
    collect_layout_rects(&frame_out.root_box, LayoutPoint::default(), &mut box_rects);

    // Label click focuses #name
    assert_eq!(
        controls.activate_label(&mut tree, lbl_name).unwrap(),
        Some(name_in)
    );
    assert_eq!(controls.focused_node(), Some(name_in));

    // CJK preedit -> Esc rollback -> re-type preedit -> commit
    let mut selection = TextSelectionState::new();
    let mut ime = ImeCompositionController::new();
    ime.handle_winit_ime(
        &mut tree,
        &mut controls,
        &mut selection,
        &WinitImeEvent::Enabled,
    )
    .unwrap();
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
    assert_eq!(controls.get(name_in).unwrap().value, "nihon");
    ime.handle_wire_ime(
        &mut tree,
        &mut controls,
        &mut selection,
        &WireImeEvent::Dismiss,
    )
    .unwrap();
    assert_eq!(controls.get(name_in).unwrap().value, "");

    ime.handle_winit_ime(
        &mut tree,
        &mut controls,
        &mut selection,
        &WinitImeEvent::Preedit("にほん".to_string(), Some((0, 9))),
    )
    .unwrap();
    ime.handle_winit_ime(
        &mut tree,
        &mut controls,
        &mut selection,
        &WinitImeEvent::Commit("日本 ".to_string()),
    )
    .unwrap();

    // Dead-key sequence ´ + e -> é
    ime.feed_dead_key(&mut tree, &mut controls, &mut selection, DeadKeyKind::Acute)
        .unwrap();
    ime.feed_char_with_dead_key(&mut tree, &mut controls, &mut selection, 'e')
        .unwrap();
    assert_eq!(controls.get(name_in).unwrap().value, "日本 é");

    // Selection + clipboard copy/paste + password copy rejection
    let cur_name = controls.get(name_in).unwrap().value.clone();
    selection.set_caret(name_in, cur_name.len(), &cur_name);
    selection.move_left(name_in, &cur_name, true);
    assert_eq!(selection.selected_text(name_in, &cur_name), Some("é"));

    let mut clipboard = InMemoryClipboard::new();
    let copied =
        ClipboardController::copy_from_control(&controls, &selection, &mut clipboard, name_in)
            .unwrap();
    assert_eq!(copied, "é");
    assert_eq!(clipboard.get_text().unwrap(), "é");

    // Password copy is blocked
    selection.select_all(pw_in, "s3cr3t!");
    assert_eq!(
        ClipboardController::copy_from_control(&controls, &selection, &mut clipboard, pw_in),
        Err(ClipboardError::SensitivePasswordField)
    );

    // Programmatic clipboard denied without permission
    let caller = CallerContext {
        engine_instance: [3; 16],
        webview: "wv".to_string(),
        pipeline: "p".to_string(),
        navigation_epoch: [4; 16],
        origin: "https://untrusted.example".to_string(),
        private_browsing: false,
    };
    assert_eq!(
        ClipboardController::read_text_programmatic(&DeniedClipboardPerms, &caller, &mut clipboard),
        Err(ClipboardError::PermissionDenied(
            PermissionKind::ClipboardRead
        ))
    );

    // Drag-and-drop onto textarea + OS file drop onto <input type="file">
    controls.focus_control(&mut tree, bio, true).unwrap();
    let bio_val = controls.get(bio).unwrap().value.clone();
    selection.set_caret(bio, bio_val.len(), &bio_val);
    let bio_rect = box_rects[&bio];
    let mut dnd = DragDropController::new();
    dnd.start_drag(
        &mut tree,
        drag_chip,
        DragPayload {
            text_plain: Some(" Café".to_string()),
            ..Default::default()
        },
        15.0,
        15.0,
    )
    .unwrap();
    let drop_res = dnd
        .drop(
            &mut tree,
            &frame_out.root_box,
            &mut controls,
            &mut selection,
            bio_rect.origin.x + 10.0,
            bio_rect.origin.y + 10.0,
        )
        .unwrap();
    assert!(drop_res.mutated_control);
    assert_eq!(controls.get(bio).unwrap().value, "Bio: Café");

    let avatar_rect = box_rects[&avatar];
    let os_file_drop = dnd.handle_winit_dropped_file(
        &mut tree,
        &frame_out.root_box,
        &mut controls,
        &mut selection,
        Path::new("/tmp/avatar.png"),
        vec![0x89, 0x50, 0x4E, 0x47],
        avatar_rect.origin.x + 10.0,
        avatar_rect.origin.y + 10.0,
    );
    assert_eq!(os_file_drop.attached_files, 1);

    // Constraint validation: email invalid -> valid, checkbox & radio required -> valid
    assert!(controls.check_form_validity(form).is_err());
    controls
        .set_value(&mut tree, email_in, "bad-email")
        .unwrap();
    assert!(
        tree.node(email_in)
            .unwrap()
            .as_element_data()
            .unwrap()
            .state
            .contains(ElementState::INVALID)
    );
    controls
        .set_value(&mut tree, email_in, "user@example.org")
        .unwrap();
    controls
        .select_option_by_index(&mut tree, region, 1)
        .unwrap();
    controls.toggle_checkbox(&mut tree, agree).unwrap();
    controls.select_radio(&mut tree, tier_b).unwrap();

    // Form submission succeeds once all constraints are satisfied
    let submitted = controls
        .submit_form_urlencoded(&mut tree, form, Some(submit_btn))
        .unwrap();
    assert!(submitted.contains("email=user%40example.org"));
    assert!(submitted.contains("region=emea"));
    assert!(submitted.contains("tier=b"));
    assert!(submitted.contains("submit_action=save"));
    assert!(!submitted.contains("locked="));

    // Composite DisplayList + CPU render via render-vello-etalon + accesskit TreeUpdate
    let mut dl = frame_out.display_list;
    let form_items = controls.emit_display_items(&box_rects);
    assert!(form_items.iter().any(|i| matches!(
        i,
        DisplayItem::GlyphRun { text, .. } if text == "●●●●●●●"
    )));
    dl.items.extend(form_items);

    let mut compositor = CompositorRenderer::new(RenderBackendPolicy::CpuOnly);
    let rendered = compositor.render_display_list(&dl, None, None).unwrap();
    assert_eq!(rendered.width, 800);
    assert_eq!(rendered.height, 700);
    assert_eq!(rendered.rgba.len(), 800 * 700 * 4);

    let a11y = controls.sync_accessibility_tree(&tree, &styles, &frame_out.root_box);
    let pw_node = a11y
        .nodes
        .iter()
        .find(|(id, _)| *id == AccessNodeId(pw_in.0))
        .map(|(_, n)| n)
        .unwrap();
    assert_eq!(pw_node.role(), Role::PasswordInput);
    assert_eq!(pw_node.value(), Some("●●●●●●●"));

    let agree_node = a11y
        .nodes
        .iter()
        .find(|(id, _)| *id == AccessNodeId(agree.0))
        .map(|(_, n)| n)
        .unwrap();
    assert_eq!(agree_node.toggled(), Some(Toggled::True));
    assert!(agree_node.invalid() != Some(Invalid::True));
}
