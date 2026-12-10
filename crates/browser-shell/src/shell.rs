//! Browser shell coordinator, `winit 0.30.13` window event adapter,
//! `render-vello-etalon` + `a11y-bridge` chrome composition (tab strip, omnibox,
//! find bar, permission banner, page viewport, DevTools dock), and deterministic
//! `HeadlessShellDriver` (`ATP-11A-8`).

use std::collections::BTreeMap;
use std::path::Path;

use browser_abi::dom::NodeId;
use browser_abi::layout::{
    BoxEdges, DisplayItem, DisplayList, LayoutBox, LayoutPoint, LayoutRect, LayoutSize,
};
use browser_abi::script::ScriptHost;
use browser_abi::style::RgbaColor;
use css_layout_bridge::layout_and_paint_document;
use devtools_cdp::ports::DomCssDebugPort;
use dom_core::parse_html_document;
use forms_ime::{
    ArboardClipboard, ClipboardBackend, ClipboardController, DragDropController,
    FormControlRegistry, ImeCompositionController, InMemoryClipboard, TextSelectionState,
};
use host_capabilities::net_storage::PermissionDecision;
use js_v8_host::realm::JsV8Host;
use layout_fc::text::DeterministicTestMeasurer;
use render_vello_etalon::{CompositorRenderer, RenderBackendPolicy, RenderError, RenderedFrame};
use winit::event::{ElementState as WinitElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::{Key, ModifiersState, NamedKey};

use crate::devtools_bridge::{
    ShellDomCssAdapter, ShellEtalonGpuAdapter, ShellNetworkTraceAdapter, ShellQualiaAdapter,
    ShellScriptDebugAdapter, ShellWebNnAdapter,
};
use crate::downloads::DownloadManager;
use crate::find_zoom::{FindInPageController, ZoomController};
use crate::omnibox::{OmniboxScheme, OmniboxState};
use crate::permissions::{PermissionGrantChoice, PermissionPromptQueue};
use crate::persistence::{PersistenceError, ProfilePersistence};
use crate::reader::{ReaderArticle, ReaderModeExtractor, ReaderTheme};
use crate::tabs::{DevToolsDockSide, TabId, TabManager};

const TAB_BAR_HEIGHT: f32 = 34.0;
const OMNIBOX_BAR_HEIGHT: f32 = 38.0;
const FIND_BAR_HEIGHT: f32 = 32.0;
const PERMISSION_BANNER_HEIGHT: f32 = 34.0;

/// High-level UI chrome regions computed for layout & pointer hit-testing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChromeLayoutGeometry {
    pub total_viewport: LayoutSize,
    pub tab_bar: LayoutRect,
    pub omnibox_bar: LayoutRect,
    pub find_bar: Option<LayoutRect>,
    pub permission_banner: Option<LayoutRect>,
    pub page_viewport: LayoutRect,
    pub devtools_pane: Option<LayoutRect>,
}

/// Complete clean-room browser shell integrating tabs, omnibox, `redb` persistence,
/// downloads, find-in-page, zoom, Reader Mode, permissions, forms/IME, and chrome rendering.
pub struct BrowserShell {
    pub tabs: TabManager,
    pub omnibox: OmniboxState,
    pub persistence: ProfilePersistence,
    pub downloads: DownloadManager,
    pub find_in_page: FindInPageController,
    pub zoom: ZoomController,
    pub permissions: PermissionPromptQueue,
    pub forms: FormControlRegistry,
    pub selection: TextSelectionState,
    pub ime: ImeCompositionController,
    pub dnd: DragDropController,
    pub clipboard: Box<dyn ClipboardBackend>,
    pub dom_css: ShellDomCssAdapter,
    pub reader_mode_active: bool,
    pub reader_theme: ReaderTheme,
    pub reader_article: Option<ReaderArticle>,
    pub physical_size: (u32, u32),
    pub device_pixel_ratio: f32,
    pub cursor_pos: LayoutPoint,
    pub modifiers: ModifiersState,
    pub scroll_y: f32,
    last_page_source_html: String,
    node_rects_cache: BTreeMap<NodeId, LayoutRect>,
}

impl BrowserShell {
    /// Creates a deterministic headless `BrowserShell` with in-memory `redb` & `InMemoryClipboard`.
    pub fn new_headless(width: u32, height: u32) -> Result<Self, PersistenceError> {
        let persistence = ProfilePersistence::in_memory()?;
        let clipboard: Box<dyn ClipboardBackend> = Box::new(InMemoryClipboard::new());
        Ok(Self::with_backends(width, height, persistence, clipboard))
    }

    /// Creates a `BrowserShell` backed by on-disk `redb` profile persistence and OS `arboard` clipboard.
    pub fn open_desktop(
        profile_db_path: impl AsRef<Path>,
        width: u32,
        height: u32,
    ) -> Result<Self, PersistenceError> {
        let persistence = ProfilePersistence::open(profile_db_path)?;
        let clipboard: Box<dyn ClipboardBackend> = Box::new(ArboardClipboard::lazy());
        Ok(Self::with_backends(width, height, persistence, clipboard))
    }

    fn with_backends(
        width: u32,
        height: u32,
        persistence: ProfilePersistence,
        clipboard: Box<dyn ClipboardBackend>,
    ) -> Self {
        let mut tabs = TabManager::new();
        tabs.open_tab("about:newtab", false, 0);
        let initial_html = "<!DOCTYPE html><html><body><main><h1>New Tab</h1></main></body></html>";
        let tree = parse_html_document(initial_html);
        let zoom = ZoomController::new();
        let css_vp = zoom.effective_css_viewport(width.max(1), height.max(1), 1.0);
        let dom_css = ShellDomCssAdapter::new(tree, css_vp);

        let mut shell = Self {
            tabs,
            omnibox: OmniboxState::new(),
            persistence,
            downloads: DownloadManager::new(),
            find_in_page: FindInPageController::new(),
            zoom,
            permissions: PermissionPromptQueue::new(true),
            forms: FormControlRegistry::new(),
            selection: TextSelectionState::new(),
            ime: ImeCompositionController::new(),
            dnd: DragDropController::new(),
            clipboard,
            dom_css,
            reader_mode_active: false,
            reader_theme: ReaderTheme::Light,
            reader_article: None,
            physical_size: (width.max(1), height.max(1)),
            device_pixel_ratio: 1.0,
            cursor_pos: LayoutPoint::default(),
            modifiers: ModifiersState::empty(),
            scroll_y: 0.0,
            last_page_source_html: initial_html.to_string(),
            node_rects_cache: BTreeMap::new(),
        };
        shell.refresh_forms_and_rects();
        shell
    }

    /// Loads HTML content into the active tab, syncing DOM, styles, layout, forms,
    /// omnibox, and (when `!private_browsing`) recording a visit in `ProfilePersistence`.
    pub fn load_html_into_active_tab(
        &mut self,
        url: &str,
        title: &str,
        html: &str,
        typed: bool,
        now_ms: u64,
    ) -> Result<(), PersistenceError> {
        let tab_id = self
            .tabs
            .active_tab_id()
            .unwrap_or_else(|| self.tabs.open_tab(url, false, now_ms));
        let _ = self.tabs.navigate(tab_id, url, now_ms);
        let _ = self.tabs.set_title(tab_id, title);
        let _ = self.tabs.set_loading(tab_id, false);
        let private_browsing = self.tabs.get(tab_id).is_some_and(|t| t.private_browsing);

        self.persistence
            .record_visit(url, title, typed, private_browsing, now_ms)?;

        self.omnibox.sync_from_active_tab(url);
        self.reader_mode_active = false;
        self.reader_article = None;
        self.last_page_source_html = html.to_string();
        self.scroll_y = 0.0;

        let tree = parse_html_document(html);
        let css_vp = self.page_css_viewport();
        self.dom_css = ShellDomCssAdapter::new(tree, css_vp);
        self.refresh_forms_and_rects();

        if self.find_in_page.open && !self.find_in_page.query.is_empty() {
            let q = self.find_in_page.query.clone();
            let cs = self.find_in_page.case_sensitive;
            self.find_in_page.search(
                self.dom_css.document_tree(),
                self.dom_css.root_layout_box(),
                &q,
                cs,
            );
        }
        Ok(())
    }

    /// Submits raw omnibox input, normalizing URL vs search query and navigating the active tab.
    pub fn submit_omnibox(
        &mut self,
        input: &str,
        now_ms: u64,
    ) -> Result<(TabId, String, OmniboxScheme), PersistenceError> {
        let history = self.persistence.history_for_omnibox();
        let bookmarks = self.persistence.bookmarks_for_omnibox();
        self.omnibox
            .update_input(input, &history, &bookmarks, now_ms);
        let (url, scheme) = self.omnibox.accept();
        let tab_id = self
            .tabs
            .active_tab_id()
            .unwrap_or_else(|| self.tabs.open_tab(&url, false, now_ms));
        let _ = self.tabs.navigate(tab_id, &url, now_ms);
        let private = self.tabs.get(tab_id).is_some_and(|t| t.private_browsing);
        self.persistence
            .record_visit(&url, &url, true, private, now_ms)?;
        Ok((tab_id, url, scheme))
    }

    /// Toggles Reader Mode on the active document.
    pub fn toggle_reader_mode(&mut self) -> bool {
        if self.reader_mode_active {
            self.reader_mode_active = false;
            let tree = parse_html_document(&self.last_page_source_html);
            self.dom_css = ShellDomCssAdapter::new(tree, self.page_css_viewport());
            self.refresh_forms_and_rects();
            return false;
        }
        if let Some(article) = ReaderModeExtractor::extract(self.dom_css.document_tree()) {
            let reader_html = ReaderModeExtractor::render_reader_html(&article, self.reader_theme);
            self.reader_article = Some(article);
            self.reader_mode_active = true;
            let tree = parse_html_document(&reader_html);
            self.dom_css = ShellDomCssAdapter::new(tree, self.page_css_viewport());
            self.refresh_forms_and_rects();
            return true;
        }
        false
    }

    pub fn set_zoom(&mut self, factor: f32) -> f32 {
        let z = self.zoom.set_zoom(factor);
        if let Some(tab) = self.tabs.active_tab_mut() {
            tab.zoom_factor = z;
        }
        let vp = self.page_css_viewport();
        self.dom_css.set_viewport(vp);
        self.refresh_forms_and_rects();
        z
    }

    pub fn find_in_page(&mut self, query: &str, case_sensitive: bool) -> usize {
        self.find_in_page.open_bar();
        self.find_in_page.search(
            self.dom_css.document_tree(),
            self.dom_css.root_layout_box(),
            query,
            case_sensitive,
        )
    }

    pub fn resolve_next_permission_prompt(
        &mut self,
        choice: PermissionGrantChoice,
    ) -> Option<PermissionDecision> {
        let prompt_id = self.permissions.pending_prompts().front()?.id;
        self.permissions
            .resolve_prompt(prompt_id, choice, Some(&mut self.persistence))
            .ok()
    }

    /// Closes a private tab and purges all private ephemeral persistence/permissions/downloads
    /// if no private tabs remain open.
    pub fn close_tab(&mut self, id: TabId) -> Result<(), crate::tabs::TabError> {
        let removed = self.tabs.close_tab(id)?;
        if removed.private_browsing && !self.tabs.tabs().iter().any(|t| t.private_browsing) {
            self.persistence.clear_private_ephemeral_state();
            self.permissions.clear_private_decisions();
            self.downloads.purge_private_downloads();
        }
        Ok(())
    }

    /// Computes layout geometry for the shell chrome, page viewport, and DevTools split.
    pub fn chrome_geometry(&self) -> ChromeLayoutGeometry {
        let w = self.physical_size.0 as f32;
        let h = self.physical_size.1 as f32;
        let mut y = 0.0_f32;

        let tab_bar = LayoutRect::new(0.0, y, w, TAB_BAR_HEIGHT);
        y += TAB_BAR_HEIGHT;

        let omnibox_bar = LayoutRect::new(0.0, y, w, OMNIBOX_BAR_HEIGHT);
        y += OMNIBOX_BAR_HEIGHT;

        let find_bar = if self.find_in_page.open {
            let r = LayoutRect::new(0.0, y, w, FIND_BAR_HEIGHT);
            y += FIND_BAR_HEIGHT;
            Some(r)
        } else {
            None
        };

        let permission_banner = if !self.permissions.pending_prompts().is_empty() {
            let r = LayoutRect::new(0.0, y, w, PERMISSION_BANNER_HEIGHT);
            y += PERMISSION_BANNER_HEIGHT;
            Some(r)
        } else {
            None
        };

        let rem_h = (h - y).max(1.0);
        let (dock, ratio) = self
            .tabs
            .active_tab()
            .map(|t| (t.devtools_dock, t.devtools_split_ratio))
            .unwrap_or((DevToolsDockSide::None, 0.35));

        let (page_viewport, devtools_pane) = match dock {
            DevToolsDockSide::Bottom => {
                let dt_h = (rem_h * ratio).max(60.0).min(rem_h * 0.7);
                let page_h = (rem_h - dt_h).max(1.0);
                (
                    LayoutRect::new(0.0, y, w, page_h),
                    Some(LayoutRect::new(0.0, y + page_h, w, dt_h)),
                )
            }
            DevToolsDockSide::Right => {
                let dt_w = (w * ratio).max(120.0).min(w * 0.7);
                let page_w = (w - dt_w).max(1.0);
                (
                    LayoutRect::new(0.0, y, page_w, rem_h),
                    Some(LayoutRect::new(page_w, y, dt_w, rem_h)),
                )
            }
            DevToolsDockSide::None | DevToolsDockSide::Undocked => {
                (LayoutRect::new(0.0, y, w, rem_h), None)
            }
        };

        ChromeLayoutGeometry {
            total_viewport: LayoutSize {
                width: w,
                height: h,
            },
            tab_bar,
            omnibox_bar,
            find_bar,
            permission_banner,
            page_viewport,
            devtools_pane,
        }
    }

    /// Processes a `winit::event::WindowEvent` deterministically.
    pub fn handle_winit_window_event(&mut self, event: &WindowEvent, now_ms: u64) {
        match event {
            WindowEvent::Resized(size) => {
                self.physical_size = (size.width.max(1), size.height.max(1));
                let vp = self.page_css_viewport();
                self.dom_css.set_viewport(vp);
                self.refresh_forms_and_rects();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.device_pixel_ratio = (*scale_factor as f32).clamp(0.5, 4.0);
                let vp = self.page_css_viewport();
                self.dom_css.set_viewport(vp);
                self.refresh_forms_and_rects();
            }
            WindowEvent::Focused(focused) => {
                self.permissions.set_window_focused(*focused);
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = LayoutPoint {
                    x: position.x as f32,
                    y: position.y as f32,
                };
                if self.selection.dragging
                    && let Some(focused_node) = self.forms.focused_node()
                    && let Some(&rect) = self.node_rects_cache.get(&focused_node)
                    && let Some(ctrl) = self.forms.get(focused_node)
                {
                    let geom = self.chrome_geometry();
                    let page_x =
                        (self.cursor_pos.x - geom.page_viewport.origin.x) / self.zoom.factor();
                    let page_y = (self.cursor_pos.y - geom.page_viewport.origin.y + self.scroll_y)
                        / self.zoom.factor();
                    self.selection.update_drag_in_control(
                        focused_node,
                        &ctrl.value,
                        rect,
                        page_x,
                        page_y,
                        Some(rect.size.width),
                        8.0,
                        16.0,
                    );
                }
            }
            WindowEvent::MouseInput {
                state: WinitElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                let geom = self.chrome_geometry();
                if self.cursor_pos.y >= geom.omnibox_bar.origin.y
                    && self.cursor_pos.y <= geom.omnibox_bar.bottom()
                {
                    self.omnibox.focus_and_select_all();
                    return;
                }
                if self.cursor_pos.y >= geom.page_viewport.origin.y
                    && self.cursor_pos.y <= geom.page_viewport.bottom()
                {
                    self.omnibox.blur();
                    let page_x =
                        (self.cursor_pos.x - geom.page_viewport.origin.x) / self.zoom.factor();
                    let page_y = (self.cursor_pos.y - geom.page_viewport.origin.y + self.scroll_y)
                        / self.zoom.factor();
                    self.hit_test_and_focus_form_control(page_x, page_y);
                }
            }
            WindowEvent::MouseInput {
                state: WinitElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                self.selection.end_drag();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => -y * 36.0,
                    MouseScrollDelta::PixelDelta(p) => -(p.y as f32),
                };
                self.scroll_y = (self.scroll_y + dy).max(0.0);
                if let Some(tab_id) = self.tabs.active_tab_id() {
                    let _ = self.tabs.set_scroll(tab_id, 0.0, self.scroll_y);
                }
            }
            WindowEvent::Ime(ime_ev) => {
                let _ = self.ime.handle_winit_ime(
                    self.dom_css.document_tree_mut(),
                    &mut self.forms,
                    &mut self.selection,
                    ime_ev,
                );
                self.refresh_forms_and_rects();
            }
            WindowEvent::HoveredFile(path) => {
                self.dnd.handle_winit_hovered_file(path.clone());
            }
            WindowEvent::HoveredFileCancelled => {
                self.dnd.handle_winit_hovered_file_cancelled();
            }
            WindowEvent::DroppedFile(path) => {
                let geom = self.chrome_geometry();
                let page_x = (self.cursor_pos.x - geom.page_viewport.origin.x) / self.zoom.factor();
                let page_y = (self.cursor_pos.y - geom.page_viewport.origin.y + self.scroll_y)
                    / self.zoom.factor();
                let bytes = std::fs::read(path).unwrap_or_default();
                if let Some(root_box) = self.dom_css.root_layout_box().cloned() {
                    let _ = self.dnd.handle_winit_dropped_file(
                        self.dom_css.document_tree_mut(),
                        &root_box,
                        &mut self.forms,
                        &mut self.selection,
                        path,
                        bytes,
                        page_x,
                        page_y,
                    );
                }
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == WinitElementState::Pressed =>
            {
                self.handle_key_press(&event.logical_key, now_ms);
            }
            _ => {}
        }
    }

    fn handle_key_press(&mut self, key: &Key, now_ms: u64) {
        let ctrl = self.modifiers.control_key() || self.modifiers.super_key();
        let shift = self.modifiers.shift_key();

        if ctrl {
            match key {
                Key::Character(c) if c.eq_ignore_ascii_case("l") => {
                    self.omnibox.focus_and_select_all();
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("f") => {
                    self.find_in_page.open_bar();
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("t") && shift => {
                    let _ = self.tabs.reopen_last_closed();
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("t") => {
                    self.tabs.open_tab("about:newtab", false, now_ms);
                    return;
                }
                Key::Character(c) if c == "=" || c == "+" => {
                    let z = self.zoom.zoom_in();
                    self.set_zoom(z);
                    return;
                }
                Key::Character(c) if c == "-" => {
                    let z = self.zoom.zoom_out();
                    self.set_zoom(z);
                    return;
                }
                Key::Character(c) if c == "0" => {
                    let z = self.zoom.reset();
                    self.set_zoom(z);
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("c") => {
                    if let Some(nid) = self.forms.focused_node() {
                        let _ = ClipboardController::copy_from_control(
                            &self.forms,
                            &self.selection,
                            self.clipboard.as_mut(),
                            nid,
                        );
                    }
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("x") => {
                    if let Some(nid) = self.forms.focused_node() {
                        let _ = ClipboardController::cut_from_control(
                            &mut self.forms,
                            &mut self.selection,
                            self.dom_css.document_tree_mut(),
                            self.clipboard.as_mut(),
                            nid,
                        );
                    }
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("v") => {
                    if let Some(nid) = self.forms.focused_node() {
                        let _ = ClipboardController::paste_into_control(
                            &mut self.forms,
                            &mut self.selection,
                            self.dom_css.document_tree_mut(),
                            self.clipboard.as_mut(),
                            nid,
                        );
                    }
                    return;
                }
                Key::Character(c) if c.eq_ignore_ascii_case("a") => {
                    if let Some(nid) = self.forms.focused_node()
                        && let Some(ctrl_state) = self.forms.get(nid)
                    {
                        self.selection.select_all(nid, &ctrl_state.value);
                    }
                    return;
                }
                _ => {}
            }
        }

        if let Some(nid) = self.forms.focused_node()
            && let Some(ctrl_state) = self.forms.get(nid).cloned()
            && ctrl_state.is_text_editable()
        {
            match key {
                Key::Named(NamedKey::Escape) => {
                    let _ = self.ime.dismiss(
                        self.dom_css.document_tree_mut(),
                        &mut self.forms,
                        &mut self.selection,
                    );
                }
                Key::Named(NamedKey::Backspace) => {
                    let (next, _) = self.selection.backspace(nid, &ctrl_state.value);
                    let _ = self
                        .forms
                        .set_value(self.dom_css.document_tree_mut(), nid, &next);
                }
                Key::Named(NamedKey::Delete) => {
                    let (next, _) = self.selection.delete_forward(nid, &ctrl_state.value);
                    let _ = self
                        .forms
                        .set_value(self.dom_css.document_tree_mut(), nid, &next);
                }
                Key::Named(NamedKey::ArrowLeft) => {
                    if ctrl {
                        self.selection.move_word_left(nid, &ctrl_state.value, shift);
                    } else {
                        self.selection.move_left(nid, &ctrl_state.value, shift);
                    }
                }
                Key::Named(NamedKey::ArrowRight) => {
                    if ctrl {
                        self.selection
                            .move_word_right(nid, &ctrl_state.value, shift);
                    } else {
                        self.selection.move_right(nid, &ctrl_state.value, shift);
                    }
                }
                Key::Named(NamedKey::Space) => {
                    let _ = self.ime.feed_char_with_dead_key(
                        self.dom_css.document_tree_mut(),
                        &mut self.forms,
                        &mut self.selection,
                        ' ',
                    );
                }
                Key::Character(text) => {
                    for ch in text.chars() {
                        let _ = self.ime.feed_char_with_dead_key(
                            self.dom_css.document_tree_mut(),
                            &mut self.forms,
                            &mut self.selection,
                            ch,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    fn hit_test_and_focus_form_control(&mut self, page_x: f32, page_y: f32) {
        let mut hit_node = None;
        for (&nid, rect) in &self.node_rects_cache {
            if page_x >= rect.origin.x
                && page_x <= rect.right()
                && page_y >= rect.origin.y
                && page_y <= rect.bottom()
                && self.forms.get(nid).is_some()
            {
                hit_node = Some((nid, *rect));
                break;
            }
        }
        if let Some((nid, rect)) = hit_node {
            let _ = self
                .forms
                .focus_control(self.dom_css.document_tree_mut(), nid, true);
            if let Some(ctrl) = self.forms.get(nid)
                && ctrl.is_text_editable()
            {
                self.selection.begin_drag_in_control(
                    nid,
                    &ctrl.value,
                    rect,
                    page_x,
                    page_y,
                    Some(rect.size.width),
                    8.0,
                    16.0,
                );
            }
        } else {
            self.forms.blur(self.dom_css.document_tree_mut());
        }
    }

    /// Composes full browser chrome (`TabBar`, `Omnibox`, `FindBar`, `PermissionBanner`,
    /// `PageViewport` + `forms-ime` + highlights, and `DevToolsDock`) into a `DisplayList`.
    pub fn compose_chrome_display_list(&self) -> DisplayList {
        let geom = self.chrome_geometry();
        let mut items = Vec::new();

        // 1. Background
        items.push(DisplayItem::SolidRect {
            rect: LayoutRect::new(
                0.0,
                0.0,
                geom.total_viewport.width,
                geom.total_viewport.height,
            ),
            color: RgbaColor::new(245, 247, 250, 255),
        });

        // 2. Tab Strip
        items.push(DisplayItem::SolidRect {
            rect: geom.tab_bar,
            color: RgbaColor::new(222, 226, 232, 255),
        });
        let mut tab_x = 8.0_f32;
        for tab in self.tabs.tabs() {
            let tab_w = if tab.pinned { 64.0 } else { 168.0 };
            let is_active = self.tabs.active_tab_id() == Some(tab.id);
            let tab_bg = if tab.private_browsing {
                if is_active {
                    RgbaColor::new(56, 44, 78, 255)
                } else {
                    RgbaColor::new(38, 30, 54, 255)
                }
            } else if is_active {
                RgbaColor::WHITE
            } else {
                RgbaColor::new(204, 210, 219, 255)
            };
            let tab_fg = if tab.private_browsing {
                RgbaColor::WHITE
            } else {
                RgbaColor::new(28, 32, 38, 255)
            };
            items.push(DisplayItem::SolidRect {
                rect: LayoutRect::new(
                    tab_x,
                    geom.tab_bar.origin.y + 4.0,
                    tab_w,
                    TAB_BAR_HEIGHT - 4.0,
                ),
                color: tab_bg,
            });
            items.push(DisplayItem::GlyphRun {
                origin: LayoutPoint {
                    x: tab_x + 8.0,
                    y: geom.tab_bar.origin.y + 22.0,
                },
                text: tab.title.chars().take(18).collect(),
                font_size_px: 12.0,
                color: tab_fg,
            });
            tab_x += tab_w + 4.0;
        }

        // 3. Omnibox Bar
        items.push(DisplayItem::SolidRect {
            rect: geom.omnibox_bar,
            color: RgbaColor::WHITE,
        });
        let omni_box = LayoutRect::new(
            76.0,
            geom.omnibox_bar.origin.y + 6.0,
            (geom.omnibox_bar.size.width - 152.0).max(80.0),
            OMNIBOX_BAR_HEIGHT - 12.0,
        );
        items.push(DisplayItem::SolidRect {
            rect: omni_box,
            color: RgbaColor::new(241, 243, 246, 255),
        });
        items.push(DisplayItem::Border {
            rect: omni_box,
            widths: BoxEdges {
                top: 1.0,
                right: 1.0,
                bottom: 1.0,
                left: 1.0,
            },
            color: if self.omnibox.focused {
                RgbaColor::new(32, 108, 224, 255)
            } else {
                RgbaColor::new(186, 192, 201, 255)
            },
        });
        items.push(DisplayItem::GlyphRun {
            origin: LayoutPoint {
                x: omni_box.origin.x + 10.0,
                y: omni_box.origin.y + 18.0,
            },
            text: self.omnibox.text.clone(),
            font_size_px: 13.0,
            color: RgbaColor::new(24, 28, 34, 255),
        });

        // 4. Find Bar
        if let Some(find_rect) = geom.find_bar {
            items.push(DisplayItem::SolidRect {
                rect: find_rect,
                color: RgbaColor::new(250, 251, 253, 255),
            });
            let (cur, total) = self.find_in_page.counter();
            items.push(DisplayItem::GlyphRun {
                origin: LayoutPoint {
                    x: find_rect.origin.x + 12.0,
                    y: find_rect.origin.y + 20.0,
                },
                text: format!("Find: {} ({cur}/{total})", self.find_in_page.query),
                font_size_px: 12.0,
                color: RgbaColor::BLACK,
            });
        }

        // 5. Permission Prompt Banner
        if let Some(perm_rect) = geom.permission_banner
            && let Some(prompt) = self.permissions.pending_prompts().front()
        {
            items.push(DisplayItem::SolidRect {
                rect: perm_rect,
                color: RgbaColor::new(255, 248, 225, 255),
            });
            items.push(DisplayItem::GlyphRun {
                origin: LayoutPoint {
                    x: perm_rect.origin.x + 12.0,
                    y: perm_rect.origin.y + 21.0,
                },
                text: format!("{} requests {:?}", prompt.origin, prompt.kind),
                font_size_px: 12.0,
                color: RgbaColor::new(66, 48, 0, 255),
            });
        }

        // 6. Clipped Page Viewport
        items.push(DisplayItem::ClipPush {
            rect: geom.page_viewport,
        });
        items.push(DisplayItem::SolidRect {
            rect: geom.page_viewport,
            color: RgbaColor::WHITE,
        });

        let mut measurer = DeterministicTestMeasurer::new();
        let page_out = layout_and_paint_document(
            self.dom_css.document_tree(),
            self.dom_css.style_host(),
            self.page_css_viewport(),
            &mut measurer,
        );
        let scale = self.zoom.factor();
        let ox = geom.page_viewport.origin.x;
        let oy = geom.page_viewport.origin.y - self.scroll_y;

        for item in page_out.display_list.items {
            items.push(offset_and_scale_display_item(item, ox, oy, scale));
        }

        for item in self.forms.emit_display_items(&self.node_rects_cache) {
            items.push(offset_and_scale_display_item(item, ox, oy, scale));
        }

        if let Some(focused_nid) = self.forms.focused_node()
            && let Some(&ctrl_rect) = self.node_rects_cache.get(&focused_nid)
        {
            for item in self.ime.emit_preedit_display_items(ctrl_rect, 8.0, 16.0) {
                items.push(offset_and_scale_display_item(item, ox, oy, scale));
            }
        }

        for (rect, is_active) in self.find_in_page.highlight_rects() {
            let scaled = scale_rect(rect, ox, oy, scale);
            items.push(DisplayItem::SolidRect {
                rect: scaled,
                color: if is_active {
                    RgbaColor::new(255, 165, 0, 140)
                } else {
                    RgbaColor::new(255, 235, 59, 100)
                },
            });
        }

        if let Some(overlay) = self.dom_css.current_highlight() {
            items.push(DisplayItem::SolidRect {
                rect: scale_rect(overlay.rect, ox, oy, scale),
                color: overlay.content_color,
            });
        }
        items.push(DisplayItem::ClipPop);

        // 7. DevTools Dock Pane
        if let Some(dt_rect) = geom.devtools_pane {
            items.push(DisplayItem::SolidRect {
                rect: dt_rect,
                color: RgbaColor::new(30, 34, 42, 255),
            });
            items.push(DisplayItem::Border {
                rect: dt_rect,
                widths: BoxEdges {
                    top: 2.0,
                    right: 0.0,
                    bottom: 0.0,
                    left: 2.0,
                },
                color: RgbaColor::new(72, 82, 98, 255),
            });
            items.push(DisplayItem::GlyphRun {
                origin: LayoutPoint {
                    x: dt_rect.origin.x + 12.0,
                    y: dt_rect.origin.y + 22.0,
                },
                text: "DevTools Inspector (Elements | Console | Network | Etalon | WebNN | Qualia)"
                    .to_string(),
                font_size_px: 12.0,
                color: RgbaColor::new(216, 222, 233, 255),
            });
        }

        DisplayList {
            items,
            viewport: geom.total_viewport,
        }
    }

    /// Renders the complete shell + page composite into straight-alpha RGBA8 pixels.
    pub fn render_frame(&self, policy: RenderBackendPolicy) -> Result<RenderedFrame, RenderError> {
        let dl = self.compose_chrome_display_list();
        let mut compositor = CompositorRenderer::new(policy);
        compositor.render_display_list(&dl, None, None)
    }

    /// Builds `accesskit::TreeUpdate` synchronized with live form control states.
    pub fn build_accessibility_tree(&self) -> forms_ime::accesskit::TreeUpdate {
        let fallback_root;
        let root_box = match self.dom_css.root_layout_box() {
            Some(rb) => rb,
            None => {
                let doc_el = self
                    .dom_css
                    .document_tree()
                    .document_element()
                    .unwrap_or_else(|| self.dom_css.document_tree().root_node_id());
                fallback_root = LayoutBox {
                    node: doc_el,
                    fc_kind: browser_abi::layout::FormattingContextKind::Block,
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
                &fallback_root
            }
        };
        self.forms.sync_accessibility_tree(
            self.dom_css.document_tree(),
            self.dom_css.style_host(),
            root_box,
        )
    }

    fn page_css_viewport(&self) -> LayoutSize {
        let geom = self.chrome_geometry();
        self.zoom.effective_css_viewport(
            geom.page_viewport.size.width.ceil().max(1.0) as u32,
            geom.page_viewport.size.height.ceil().max(1.0) as u32,
            self.device_pixel_ratio,
        )
    }

    fn refresh_forms_and_rects(&mut self) {
        self.forms.sync_from_dom(self.dom_css.document_tree_mut());
        self.node_rects_cache.clear();
        if let Some(root) = self.dom_css.root_layout_box() {
            collect_rects(root, LayoutPoint::default(), &mut self.node_rects_cache);
        }
    }
}

/// Deterministic headless driver combining `BrowserShell` with live `JsV8Host`
/// and all 6 `devtools_cdp::ports` inspection adapters.
pub struct HeadlessShellDriver {
    pub shell: BrowserShell,
    pub script_debug: ShellScriptDebugAdapter<JsV8Host>,
    pub network_trace: ShellNetworkTraceAdapter,
    pub etalon_gpu: ShellEtalonGpuAdapter,
    pub webnn: ShellWebNnAdapter,
    pub qualia: ShellQualiaAdapter,
}

impl HeadlessShellDriver {
    pub fn new(width: u32, height: u32) -> Result<Self, PersistenceError> {
        Ok(Self {
            shell: BrowserShell::new_headless(width, height)?,
            script_debug: ShellScriptDebugAdapter::new(JsV8Host::new()),
            network_trace: ShellNetworkTraceAdapter::new(),
            etalon_gpu: ShellEtalonGpuAdapter::new(),
            webnn: ShellWebNnAdapter::new(),
            qualia: ShellQualiaAdapter::default(),
        })
    }

    pub fn render_cpu_frame(&self) -> Result<RenderedFrame, RenderError> {
        self.shell.render_frame(RenderBackendPolicy::CpuOnly)
    }

    /// Exposes the underlying `ScriptHost` engine kind for verification.
    pub fn script_engine_kind(&self) -> browser_abi::script::ScriptEngineKind {
        self.script_debug.host().engine_kind()
    }
}

fn collect_rects(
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
    for child in &lbox.children {
        collect_rects(child, abs.origin, out);
    }
}

fn scale_rect(r: LayoutRect, ox: f32, oy: f32, scale: f32) -> LayoutRect {
    LayoutRect::new(
        ox + r.origin.x * scale,
        oy + r.origin.y * scale,
        r.size.width * scale,
        r.size.height * scale,
    )
}

fn offset_and_scale_display_item(item: DisplayItem, ox: f32, oy: f32, scale: f32) -> DisplayItem {
    match item {
        DisplayItem::SolidRect { rect, color } => DisplayItem::SolidRect {
            rect: scale_rect(rect, ox, oy, scale),
            color,
        },
        DisplayItem::Border {
            rect,
            widths,
            color,
        } => DisplayItem::Border {
            rect: scale_rect(rect, ox, oy, scale),
            widths: BoxEdges {
                top: widths.top * scale,
                right: widths.right * scale,
                bottom: widths.bottom * scale,
                left: widths.left * scale,
            },
            color,
        },
        DisplayItem::GlyphRun {
            origin,
            text,
            font_size_px,
            color,
        } => DisplayItem::GlyphRun {
            origin: LayoutPoint {
                x: ox + origin.x * scale,
                y: oy + origin.y * scale,
            },
            text,
            font_size_px: font_size_px * scale,
            color,
        },
        DisplayItem::ClipPush { rect } => DisplayItem::ClipPush {
            rect: scale_rect(rect, ox, oy, scale),
        },
        DisplayItem::ClipPop => DisplayItem::ClipPop,
        DisplayItem::StackingContextPush {
            z_index,
            bounds,
            opacity,
        } => DisplayItem::StackingContextPush {
            z_index,
            bounds: scale_rect(bounds, ox, oy, scale),
            opacity,
        },
        DisplayItem::StackingContextPop => DisplayItem::StackingContextPop,
        DisplayItem::GpuCanvasLayer { rect, surface_id } => DisplayItem::GpuCanvasLayer {
            rect: scale_rect(rect, ox, oy, scale),
            surface_id,
        },
    }
}
