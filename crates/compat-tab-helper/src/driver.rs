// Copyright (c) 2026 Timothy Charles Holborn.
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Backend driver boundary (`CompatWebViewDriver`) and deterministic CI driver (`HeadlessCompatDriver`).

use browser_abi::ipc::{
    ExecutionProfile, MAX_URL_BYTES, WireImeEvent, WireKeyEvent, WirePointerEvent, WireWheelEvent,
    WorkerFailure, checked_frame_layout,
};
use url::Url;

/// Input event forwarded from parent browser chrome to an isolated compat tab driver.
#[derive(Clone, Debug, PartialEq)]
pub enum CompatInputEvent {
    Pointer(WirePointerEvent),
    Wheel(WireWheelEvent),
    Key(WireKeyEvent),
    Ime(WireImeEvent),
}

/// Validates that a URL routed to `compat-tab-helper` is strictly `http://` or `https://`
/// and never a Qualia/Solid scheme or artifact (`.qap`, `.q42`, `.10d`, `.vibe`).
pub fn validate_compat_http_url(raw_url: &str) -> Result<Url, WorkerFailure> {
    if raw_url.is_empty() || raw_url.len() > MAX_URL_BYTES {
        return Err(WorkerFailure::Protocol);
    }
    let parsed = Url::parse(raw_url).map_err(|_| WorkerFailure::Protocol)?;
    let scheme = parsed.scheme().to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "https") {
        return Err(WorkerFailure::Protocol);
    }
    let path_lower = parsed.path().to_ascii_lowercase();
    if [".qap", ".q42", ".10d", ".vibe"]
        .iter()
        .any(|ext| path_lower.ends_with(ext))
    {
        return Err(WorkerFailure::Protocol);
    }
    Ok(parsed)
}

/// Decouples the `CHOR` v1 IPC worker loop from the concrete OS WebView backend.
pub trait CompatWebViewDriver: Send {
    fn initialize(
        &mut self,
        profile: ExecutionProfile,
        private_browsing: bool,
    ) -> Result<(), WorkerFailure>;

    fn navigate(&mut self, url: &str) -> Result<(), WorkerFailure>;

    fn resize(&mut self, width: u32, height: u32) -> Result<(), WorkerFailure>;

    fn dispatch_input(&mut self, event: CompatInputEvent) -> Result<(), WorkerFailure>;

    fn set_focus(&mut self, focused: bool) -> Result<(), WorkerFailure>;

    fn capture_frame(&mut self, width: u32, height: u32) -> Result<Vec<u8>, WorkerFailure>;

    fn shutdown(&mut self) -> Result<(), WorkerFailure>;
}

/// Deterministic, zero-WebView, script-stub-free headless driver for CI multiprocess testing.
#[derive(Debug)]
pub struct HeadlessCompatDriver {
    initialized: bool,
    private_browsing: bool,
    current_url: Option<String>,
    url_hash: u64,
    nav_count: u64,
    input_count: u64,
    focused: bool,
    width: u32,
    height: u32,
    shutdown_called: bool,
}

impl Default for HeadlessCompatDriver {
    fn default() -> Self {
        Self {
            initialized: false,
            private_browsing: false,
            current_url: None,
            url_hash: 0,
            nav_count: 0,
            input_count: 0,
            focused: false,
            width: 320,
            height: 240,
            shutdown_called: false,
        }
    }
}

impl HeadlessCompatDriver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn current_url(&self) -> Option<&str> {
        self.current_url.as_deref()
    }

    pub fn nav_count(&self) -> u64 {
        self.nav_count
    }

    pub fn input_count(&self) -> u64 {
        self.input_count
    }

    pub fn is_focused(&self) -> bool {
        self.focused
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl CompatWebViewDriver for HeadlessCompatDriver {
    fn initialize(
        &mut self,
        _profile: ExecutionProfile,
        private_browsing: bool,
    ) -> Result<(), WorkerFailure> {
        if self.initialized || self.shutdown_called {
            return Err(WorkerFailure::Initialization);
        }
        self.initialized = true;
        self.private_browsing = private_browsing;
        Ok(())
    }

    fn navigate(&mut self, url: &str) -> Result<(), WorkerFailure> {
        if !self.initialized || self.shutdown_called {
            return Err(WorkerFailure::Protocol);
        }
        let parsed = validate_compat_http_url(url)?;
        self.url_hash = fnv1a_64(parsed.as_str().as_bytes());
        self.current_url = Some(parsed.into());
        self.nav_count = self.nav_count.saturating_add(1);
        Ok(())
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), WorkerFailure> {
        if !self.initialized || self.shutdown_called {
            return Err(WorkerFailure::Protocol);
        }
        checked_frame_layout(width, height).map_err(|_| WorkerFailure::Rendering)?;
        self.width = width;
        self.height = height;
        Ok(())
    }

    fn dispatch_input(&mut self, _event: CompatInputEvent) -> Result<(), WorkerFailure> {
        if !self.initialized || self.shutdown_called {
            return Err(WorkerFailure::Protocol);
        }
        self.input_count = self.input_count.saturating_add(1);
        Ok(())
    }

    fn set_focus(&mut self, focused: bool) -> Result<(), WorkerFailure> {
        if !self.initialized || self.shutdown_called {
            return Err(WorkerFailure::Protocol);
        }
        self.focused = focused;
        Ok(())
    }

    fn capture_frame(&mut self, width: u32, height: u32) -> Result<Vec<u8>, WorkerFailure> {
        if !self.initialized || self.shutdown_called {
            return Err(WorkerFailure::Rendering);
        }
        let layout = checked_frame_layout(width, height).map_err(|_| WorkerFailure::Rendering)?;
        let mut rgba = vec![0u8; layout.rgba_bytes];
        let seed_r = (self.url_hash & 0xff) as u8;
        let seed_g = ((self.url_hash >> 8) & 0xff) as u8;
        let seed_b = (self.nav_count & 0xff) as u8;
        let focus_flag = if self.focused { 0xff } else { 0x80 };
        let input_low = (self.input_count & 0xff) as u8;

        for y in 0..height {
            for x in 0..width {
                let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
                rgba[idx] = seed_r.wrapping_add((x & 0xff) as u8);
                rgba[idx + 1] = seed_g.wrapping_add((y & 0xff) as u8);
                rgba[idx + 2] = seed_b ^ input_low;
                rgba[idx + 3] = focus_flag;
            }
        }
        Ok(rgba)
    }

    fn shutdown(&mut self) -> Result<(), WorkerFailure> {
        self.shutdown_called = true;
        Ok(())
    }
}
