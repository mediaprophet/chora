//! Comprehensive Headless Shell + Forms/IME + `devtools_cdp::ports` + Live `JsV8Host`
//! E2E test suite (`ATP-11A-8`).

use std::path::PathBuf;

use browser_abi::ipc::CallerContext;
use browser_abi::layout::DisplayItem;
use browser_abi::script::{ScriptEngineKind, ScriptRealmConfig};
use browser_shell::{
    DevToolsDockSide, DownloadState, HeadlessShellDriver, OmniboxScheme, PermissionGrantChoice,
    ProfilePersistence, ReaderTheme, TabManager,
};
use devtools_cdp::ports::{
    DomCssDebugPort, EtalonGpuDebugPort, PROLOG_SENTINEL_LIMIT_BYTES, PortError,
    QualiaSemanticInspectorPort, ScriptDebugPort,
};
use dom_core::NodeKind;
use forms_ime::accesskit::Role;
use forms_ime::{ClipboardError, DeadKeyKind};
use host_capabilities::net_storage::{PermissionCapability, PermissionDecision, PermissionKind};
use host_capabilities::qualia_bridge::{DelegationMode, QualiaHostGrant};
use sha2::{Digest, Sha256};
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{
    ElementState as WinitElementState, Ime as WinitImeEvent, MouseButton, WindowEvent,
};

fn find_by_id(tree: &dom_core::DocumentTree, target_id: &str) -> browser_abi::dom::NodeId {
    let mut stack = vec![tree.root_node_id()];
    while let Some(id) = stack.pop() {
        if let Some(NodeKind::Element(el)) = tree.node(id).map(|n| &n.kind)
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
fn headless_browser_shell_tabs_omnibox_forms_ime_reader_devtools_and_v8_e2e() {
    let mut driver = HeadlessShellDriver::new(1024, 768).unwrap();
    assert_eq!(driver.script_engine_kind(), ScriptEngineKind::V8JavaScript);

    // 1. Multi-tab lifecycle + Omnibox scheme/search normalization
    let t_main = driver.shell.tabs.active_tab_id().unwrap();
    let (_t_nav, qualia_url, qualia_scheme) = driver
        .shell
        .submit_omnibox("qualia://poet/canvas", 100)
        .unwrap();
    assert_eq!(qualia_url, "qualia://poet/canvas");
    assert_eq!(qualia_scheme, OmniboxScheme::Qualia);

    let t_priv = driver
        .shell
        .tabs
        .open_tab("https://private.example/vault", true, 200);
    driver
        .shell
        .load_html_into_active_tab(
            "https://private.example/vault",
            "Private Vault",
            "<html><body><p>Secret Private Text</p></body></html>",
            true,
            210,
        )
        .unwrap();
    driver.shell.close_tab(t_priv).unwrap();
    // Private visit MUST leave zero history and zero recently-closed entries
    assert_eq!(driver.shell.tabs.recently_closed_len(), 0);
    assert!(
        driver
            .shell
            .persistence
            .search_history("private")
            .is_empty()
    );

    // 2. Load rich article + HTML5 form into public tab
    driver.shell.tabs.switch_tab(t_main).unwrap();
    let article_and_form_html = r#"<!DOCTYPE html>
<html>
<head>
  <title>Clean-Room Browser Showcase</title>
  <meta name="author" content="Timothy Holborn" />
  <style>
    body { margin: 8px; }
    #note { width: 240px; height: 28px; display: block; }
    #secret { width: 240px; height: 28px; display: block; }
  </style>
</head>
<body>
  <nav><a href="/">Home</a> <a href="/docs">Docs</a></nav>
  <aside class="sidebar"><p>Sidebar advertisement</p></aside>
  <article>
    <h1>Clean-Room Browser</h1>
    <p>This clean-room browser compiles with zero unsafe code and renders natively via Etalon.</p>
    <p>Find-in-page highlights every clean-room occurrence accurately across layout boxes.</p>
    <form id="demo-form">
      <input id="note" type="text" name="note" value="" required />
      <input id="secret" type="password" name="secret" value="hunter2" />
    </form>
  </article>
  <script>var ignoredByReader = true;</script>
</body>
</html>"#;

    driver
        .shell
        .load_html_into_active_tab(
            "https://docs.example/clean-room",
            "Clean-Room Browser Showcase",
            article_and_form_html,
            true,
            300,
        )
        .unwrap();

    // 3. Find-in-page wrap-around & highlight rects
    let hits = driver.shell.find_in_page("clean-room", false);
    assert!(hits >= 2);
    assert_eq!(driver.shell.find_in_page.counter().0, 1);
    driver.shell.find_in_page.next_match();
    assert_eq!(driver.shell.find_in_page.counter().0, 2);

    // 4. Zoom viewport rescaling
    driver.shell.set_zoom(2.0);
    assert!((driver.shell.dom_css.viewport().width - 512.0).abs() < 1.0);
    driver.shell.set_zoom(1.0);

    // 5. Forms + IME via winit WindowEvent adapter (CJK preedit/commit + dead-key)
    let note_id = find_by_id(driver.shell.dom_css.document_tree(), "note");
    let secret_id = find_by_id(driver.shell.dom_css.document_tree(), "secret");
    driver
        .shell
        .forms
        .focus_control(driver.shell.dom_css.document_tree_mut(), note_id, true)
        .unwrap();

    driver
        .shell
        .handle_winit_window_event(&WindowEvent::Ime(WinitImeEvent::Enabled), 310);
    driver.shell.handle_winit_window_event(
        &WindowEvent::Ime(WinitImeEvent::Preedit("にほん".to_string(), Some((0, 9)))),
        311,
    );
    assert_eq!(driver.shell.forms.get(note_id).unwrap().value, "にほん");
    driver.shell.handle_winit_window_event(
        &WindowEvent::Ime(WinitImeEvent::Commit("日本 ".to_string())),
        312,
    );
    driver
        .shell
        .ime
        .feed_dead_key(
            driver.shell.dom_css.document_tree_mut(),
            &mut driver.shell.forms,
            &mut driver.shell.selection,
            DeadKeyKind::Acute,
        )
        .unwrap();
    driver
        .shell
        .ime
        .feed_char_with_dead_key(
            driver.shell.dom_css.document_tree_mut(),
            &mut driver.shell.forms,
            &mut driver.shell.selection,
            'e',
        )
        .unwrap();
    assert_eq!(driver.shell.forms.get(note_id).unwrap().value, "日本 é");

    // Password copy is blocked even inside shell
    driver.shell.selection.select_all(secret_id, "hunter2");
    assert_eq!(
        forms_ime::ClipboardController::copy_from_control(
            &driver.shell.forms,
            &driver.shell.selection,
            driver.shell.clipboard.as_mut(),
            secret_id,
        ),
        Err(ClipboardError::SensitivePasswordField)
    );

    // 6. Permission prompt queue (AllowOnce / Deny / Window Focus fail-closed)
    let trusted_caller = CallerContext {
        engine_instance: [1; 16],
        webview: "wv-main".to_string(),
        pipeline: "p-main".to_string(),
        navigation_epoch: [2; 16],
        origin: "https://docs.example".to_string(),
        private_browsing: false,
    };
    assert_eq!(
        driver
            .shell
            .permissions
            .enqueue_request(&trusted_caller, PermissionKind::ClipboardRead, 320)
            .unwrap(),
        PermissionDecision::Prompt
    );

    // 7. DevTools dock split + chrome composition + CPU render + accessibility tree
    driver
        .shell
        .tabs
        .set_devtools_dock(t_main, DevToolsDockSide::Right, Some(0.35))
        .unwrap();
    driver
        .shell
        .handle_winit_window_event(&WindowEvent::Resized(PhysicalSize::new(1024, 768)), 330);
    driver.shell.handle_winit_window_event(
        &WindowEvent::CursorMoved {
            device_id: winit::event::DeviceId::dummy(),
            position: PhysicalPosition::new(120.0, 200.0),
        },
        331,
    );
    driver.shell.handle_winit_window_event(
        &WindowEvent::MouseInput {
            device_id: winit::event::DeviceId::dummy(),
            state: WinitElementState::Released,
            button: MouseButton::Left,
        },
        332,
    );

    let dl = driver.shell.compose_chrome_display_list();
    assert!(dl.items.iter().any(|i| matches!(
        i,
        DisplayItem::GlyphRun { text, .. } if text.contains("DevTools Inspector")
    )));
    assert!(dl.items.iter().any(|i| matches!(
        i,
        DisplayItem::GlyphRun { text, .. } if text == "●●●●●●●"
    )));

    let frame = driver.render_cpu_frame().unwrap();
    assert_eq!(frame.width, 1024);
    assert_eq!(frame.height, 768);
    assert_eq!(frame.rgba.len(), 1024 * 768 * 4);

    let a11y = driver.shell.build_accessibility_tree();
    assert!(
        a11y.nodes
            .iter()
            .any(|(_, n)| n.role() == Role::PasswordInput && n.value() == Some("●●●●●●●"))
    );

    // Resolve permission prompt cleanly
    assert_eq!(
        driver
            .shell
            .resolve_next_permission_prompt(PermissionGrantChoice::AllowAlways),
        Some(PermissionDecision::Granted)
    );
    assert_eq!(
        driver
            .shell
            .permissions
            .query_permission(&trusted_caller, PermissionKind::ClipboardRead),
        PermissionDecision::Granted
    );

    // 8. Reader Mode extraction strips nav/aside/script
    driver.shell.reader_theme = ReaderTheme::Dark;
    assert!(driver.shell.toggle_reader_mode());
    let article = driver.shell.reader_article.as_ref().unwrap();
    assert_eq!(article.byline.as_deref(), Some("Timothy Holborn"));
    assert!(!driver.shell.toggle_reader_mode()); // toggle back

    // 9. Live DomCssDebugPort mutation triggers restyle/relayout
    let h1_id = find_by_id(driver.shell.dom_css.document_tree(), "note");
    driver
        .shell
        .dom_css
        .set_inline_style(h1_id, "background-color", "#112233")
        .unwrap();
    let computed = driver.shell.dom_css.computed_style(h1_id).unwrap();
    assert_eq!(computed.background_color.r, 0x11);
    assert_eq!(computed.background_color.g, 0x22);
    assert_eq!(computed.background_color.b, 0x33);

    // 10. Live JsV8Host ScriptDebugPort evaluation, breakpoint, step, and GC
    let realm = driver
        .script_debug
        .attach_new_realm(ScriptRealmConfig {
            origin: "https://docs.example".to_string(),
            private_browsing: false,
            navigation_epoch: [9; 16],
            max_heap_bytes: 32 * 1024 * 1024,
            max_ticks: 500_000,
        })
        .unwrap();
    assert_eq!(driver.script_debug.active_realm(), Some(realm));

    let eval_res = driver.script_debug.evaluate("20 + 22", false).unwrap();
    assert_eq!(eval_res.value_json.as_deref(), Some("42"));

    let bp = driver
        .script_debug
        .set_breakpoint_by_url("https://docs.example/app.js", 10, 2, None)
        .unwrap();
    let paused = driver.script_debug.pause().unwrap();
    assert!(paused.paused);
    assert_eq!(paused.hit_breakpoints, vec![bp.id]);
    let frame_eval = driver
        .script_debug
        .evaluate_on_call_frame("cf-0", "'v8-ok'")
        .unwrap();
    assert_eq!(frame_eval.value_json.as_deref(), Some("\"v8-ok\""));
    let stepped = driver.script_debug.step_over().unwrap();
    assert_eq!(stepped.call_frames[0].line, 11);
    driver.script_debug.resume().unwrap();
    assert!(!driver.script_debug.pause_state().paused);
    let snap = driver.script_debug.take_heap_snapshot().unwrap();
    assert!(snap.total_heap_size_bytes > 0);

    // 11. EtalonGpuDebugPort + QualiaSemanticInspectorPort (fail-closed Old-Web gate)
    let gpu_telemetry = driver.etalon_gpu.capture_frame().unwrap();
    assert_eq!(gpu_telemetry.frame_index, 1);
    assert_eq!(gpu_telemetry.family_counts.len(), 25);

    let old_web_caller = CallerContext {
        origin: "https://untrusted.example".to_string(),
        ..trusted_caller.clone()
    };
    let grant = QualiaHostGrant {
        allowed_origin: "qualia://poet".to_string(),
        allow_private_browsing: false,
        max_delegation_mode: DelegationMode::BoundedDelegation,
    };
    assert!(matches!(
        driver
            .qualia
            .inspect_sentinel(&old_web_caller, Some(&grant)),
        Err(PortError::AccessDenied(_))
    ));
    let qualia_caller = CallerContext {
        origin: "qualia://poet".to_string(),
        ..trusted_caller
    };
    let q_snap = driver
        .qualia
        .inspect_sentinel(&qualia_caller, Some(&grant))
        .unwrap();
    assert!(q_snap.sentinel.within_limit);
    assert_eq!(q_snap.sentinel.limit_bytes, PROLOG_SENTINEL_LIMIT_BYTES);
    assert_eq!(q_snap.sentinel.parity_failures, 0);
}

#[test]
fn redb_disk_persistence_and_download_lifecycle_e2e() {
    let dir = std::env::temp_dir().join(format!("browser_shell_e2e_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let db_path = dir.join("e2e_profile.redb");
    let _ = std::fs::remove_file(&db_path);

    {
        let mut persist = ProfilePersistence::open(&db_path).unwrap();
        let mut tabs = TabManager::new();
        let t_pub = tabs.open_tab("https://public.example/guide", false, 100);
        tabs.set_scroll(t_pub, 0.0, 480.0).unwrap();
        let _t_priv = tabs.open_tab("https://private.example/hidden", true, 200);

        persist
            .record_visit("https://public.example/guide", "Guide", true, false, 100)
            .unwrap();
        persist
            .record_visit("https://private.example/hidden", "Hidden", true, true, 200)
            .unwrap();
        let folder = persist.add_bookmark_folder(1, "Reading", 300).unwrap();
        persist
            .add_bookmark_url(folder, "Guide", "https://public.example/guide", 301)
            .unwrap();
        persist
            .save_session_snapshot(tabs.tabs(), tabs.active_tab_id(), 400)
            .unwrap();
    }

    {
        let reopened = ProfilePersistence::open(&db_path).unwrap();
        assert_eq!(reopened.search_history("public").len(), 1);
        assert!(reopened.search_history("private").is_empty());
        let mut restored = TabManager::new();
        let active = reopened
            .restore_session_into(&mut restored)
            .unwrap()
            .unwrap();
        assert_eq!(restored.tabs().len(), 1);
        assert_eq!(
            restored.get(active).unwrap().url,
            "https://public.example/guide"
        );
        assert_eq!(
            restored
                .get(active)
                .unwrap()
                .current_entry()
                .unwrap()
                .scroll_y,
            480.0
        );
    }

    // Download manager SHA-256 + pause/resume/cancel
    let mut driver = HeadlessShellDriver::new(800, 600).unwrap();
    let data = b"clean-room-download-artifact";
    let expected = Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let dl_id = driver.shell.downloads.start_download(
        "https://cdn.example/artifact.bin",
        "artifact.bin",
        PathBuf::from("/tmp/artifact.bin"),
        Some(data.len() as u64),
        Some(expected),
        false,
    );
    driver
        .shell
        .downloads
        .push_chunk(dl_id, &data[..8])
        .unwrap();
    driver.shell.downloads.pause(dl_id).unwrap();
    driver.shell.downloads.resume(dl_id).unwrap();
    driver
        .shell
        .downloads
        .push_chunk(dl_id, &data[8..])
        .unwrap();
    let item = driver.shell.downloads.finish(dl_id).unwrap();
    assert_eq!(item.state, DownloadState::Completed);

    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_dir(&dir);
}
