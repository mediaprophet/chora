//! Multi-tab lifecycle state machine, back/forward history stacks, pinned/muted/private
//! tabs, recently-closed reopen (strictly excluding private tabs), and DevTools dock split state.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Unique tab identifier within a `BrowserShell` window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TabId(pub u64);

/// Unique window identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WindowId(pub u64);

/// DevTools panel docking mode inside a tab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DevToolsDockSide {
    #[default]
    None,
    Bottom,
    Right,
    Undocked,
}

/// Single back/forward navigation entry in a tab's session history.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NavigationEntry {
    pub url: String,
    pub title: String,
    pub scroll_x: f32,
    pub scroll_y: f32,
    pub timestamp_ms: u64,
}

/// Full state of an open browser tab.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TabState {
    pub id: TabId,
    pub title: String,
    pub url: String,
    pub pinned: bool,
    pub muted: bool,
    pub private_browsing: bool,
    pub loading: bool,
    pub zoom_factor: f32,
    pub history: Vec<NavigationEntry>,
    pub history_index: usize,
    pub favicon_url: Option<String>,
    pub devtools_dock: DevToolsDockSide,
    pub devtools_split_ratio: f32,
}

impl TabState {
    pub fn can_go_back(&self) -> bool {
        self.history_index > 0
    }

    pub fn can_go_forward(&self) -> bool {
        self.history_index + 1 < self.history.len()
    }

    pub fn current_entry(&self) -> Option<&NavigationEntry> {
        self.history.get(self.history_index)
    }
}

/// Snapshot stored for `Ctrl+Shift+T` tab reopen (never recorded for private tabs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClosedTabSnapshot {
    pub title: String,
    pub url: String,
    pub pinned: bool,
    pub history: Vec<NavigationEntry>,
    pub history_index: usize,
}

/// Errors emitted by `TabManager`.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum TabError {
    #[error("tab {0:?} not found")]
    NotFound(TabId),
    #[error("no recently closed non-private tabs to reopen")]
    NothingToReopen,
}

/// Clean-room multi-tab lifecycle manager.
#[derive(Clone, Debug)]
pub struct TabManager {
    next_tab_id: u64,
    tabs: Vec<TabState>,
    active_tab: Option<TabId>,
    recently_closed: Vec<ClosedTabSnapshot>,
    max_closed_history: usize,
}

impl Default for TabManager {
    fn default() -> Self {
        Self::new()
    }
}

impl TabManager {
    pub fn new() -> Self {
        Self {
            next_tab_id: 1,
            tabs: Vec::new(),
            active_tab: None,
            recently_closed: Vec::new(),
            max_closed_history: 32,
        }
    }

    pub fn tabs(&self) -> &[TabState] {
        &self.tabs
    }

    pub fn active_tab_id(&self) -> Option<TabId> {
        self.active_tab
    }

    pub fn active_tab(&self) -> Option<&TabState> {
        let id = self.active_tab?;
        self.get(id)
    }

    pub fn active_tab_mut(&mut self) -> Option<&mut TabState> {
        let id = self.active_tab?;
        self.get_mut(id)
    }

    pub fn get(&self, id: TabId) -> Option<&TabState> {
        self.tabs.iter().find(|t| t.id == id)
    }

    pub fn get_mut(&mut self, id: TabId) -> Option<&mut TabState> {
        self.tabs.iter_mut().find(|t| t.id == id)
    }

    pub fn non_private_tabs(&self) -> impl Iterator<Item = &TabState> {
        self.tabs.iter().filter(|t| !t.private_browsing)
    }

    /// Opens a new tab at `url` (or `about:newtab` if empty) and makes it active.
    pub fn open_tab(&mut self, url: &str, private_browsing: bool, now_ms: u64) -> TabId {
        let id = TabId(self.next_tab_id);
        self.next_tab_id = self.next_tab_id.saturating_add(1);

        let initial_url = if url.trim().is_empty() {
            "about:newtab".to_string()
        } else {
            url.trim().to_string()
        };
        let title = initial_url.clone();
        let tab = TabState {
            id,
            title: title.clone(),
            url: initial_url.clone(),
            pinned: false,
            muted: false,
            private_browsing,
            loading: false,
            zoom_factor: 1.0,
            history: vec![NavigationEntry {
                url: initial_url,
                title,
                scroll_x: 0.0,
                scroll_y: 0.0,
                timestamp_ms: now_ms,
            }],
            history_index: 0,
            favicon_url: None,
            devtools_dock: DevToolsDockSide::None,
            devtools_split_ratio: 0.35,
        };
        self.tabs.push(tab);
        self.active_tab = Some(id);
        id
    }

    /// Restores a tab from persisted session data (always non-private).
    #[allow(clippy::too_many_arguments)]
    pub fn restore_tab_snapshot(
        &mut self,
        title: String,
        url: String,
        pinned: bool,
        muted: bool,
        zoom_factor: f32,
        history: Vec<NavigationEntry>,
        history_index: usize,
    ) -> TabId {
        let id = TabId(self.next_tab_id);
        self.next_tab_id = self.next_tab_id.saturating_add(1);

        let safe_history = if history.is_empty() {
            vec![NavigationEntry {
                url: url.clone(),
                title: title.clone(),
                scroll_x: 0.0,
                scroll_y: 0.0,
                timestamp_ms: 0,
            }]
        } else {
            history
        };
        let safe_idx = history_index.min(safe_history.len() - 1);

        self.tabs.push(TabState {
            id,
            title,
            url,
            pinned,
            muted,
            private_browsing: false,
            loading: false,
            zoom_factor: zoom_factor.clamp(0.25, 5.0),
            history: safe_history,
            history_index: safe_idx,
            favicon_url: None,
            devtools_dock: DevToolsDockSide::None,
            devtools_split_ratio: 0.35,
        });
        self.sort_pinned_first();
        if self.active_tab.is_none() {
            self.active_tab = Some(id);
        }
        id
    }

    /// Closes `id`, recording a reopen snapshot ONLY if `!tab.private_browsing`.
    pub fn close_tab(&mut self, id: TabId) -> Result<TabState, TabError> {
        let pos = self
            .tabs
            .iter()
            .position(|t| t.id == id)
            .ok_or(TabError::NotFound(id))?;
        let removed = self.tabs.remove(pos);

        if !removed.private_browsing {
            self.recently_closed.push(ClosedTabSnapshot {
                title: removed.title.clone(),
                url: removed.url.clone(),
                pinned: removed.pinned,
                history: removed.history.clone(),
                history_index: removed.history_index,
                // scroll offsets preserved inside `history[history_index]`
            });
            if self.recently_closed.len() > self.max_closed_history {
                self.recently_closed.remove(0);
            }
        }

        if self.active_tab == Some(id) {
            self.active_tab = if self.tabs.is_empty() {
                None
            } else {
                let next_idx = pos.min(self.tabs.len() - 1);
                Some(self.tabs[next_idx].id)
            };
        }
        Ok(removed)
    }

    /// Reopens the most recently closed non-private tab (`Ctrl+Shift+T`).
    pub fn reopen_last_closed(&mut self) -> Result<TabId, TabError> {
        let snap = self
            .recently_closed
            .pop()
            .ok_or(TabError::NothingToReopen)?;
        let id = self.restore_tab_snapshot(
            snap.title,
            snap.url,
            snap.pinned,
            false,
            1.0,
            snap.history,
            snap.history_index,
        );
        self.active_tab = Some(id);
        Ok(id)
    }

    pub fn switch_tab(&mut self, id: TabId) -> Result<(), TabError> {
        if !self.tabs.iter().any(|t| t.id == id) {
            return Err(TabError::NotFound(id));
        }
        self.active_tab = Some(id);
        Ok(())
    }

    pub fn set_pinned(&mut self, id: TabId, pinned: bool) -> Result<(), TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        tab.pinned = pinned;
        self.sort_pinned_first();
        Ok(())
    }

    pub fn set_muted(&mut self, id: TabId, muted: bool) -> Result<(), TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        tab.muted = muted;
        Ok(())
    }

    pub fn set_devtools_dock(
        &mut self,
        id: TabId,
        dock: DevToolsDockSide,
        split_ratio: Option<f32>,
    ) -> Result<(), TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        tab.devtools_dock = dock;
        if let Some(ratio) = split_ratio {
            tab.devtools_split_ratio = ratio.clamp(0.15, 0.85);
        }
        Ok(())
    }

    /// Navigates `id` to `url`, truncating any forward history entries after `history_index`.
    pub fn navigate(&mut self, id: TabId, url: &str, now_ms: u64) -> Result<(), TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        let trimmed = url.trim().to_string();
        if tab.history_index + 1 < tab.history.len() {
            tab.history.truncate(tab.history_index + 1);
        }
        tab.history.push(NavigationEntry {
            url: trimmed.clone(),
            title: trimmed.clone(),
            scroll_x: 0.0,
            scroll_y: 0.0,
            timestamp_ms: now_ms,
        });
        tab.history_index = tab.history.len() - 1;
        tab.url = trimmed.clone();
        tab.title = trimmed;
        tab.loading = true;
        Ok(())
    }

    pub fn go_back(&mut self, id: TabId) -> Result<Option<String>, TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        if !tab.can_go_back() {
            return Ok(None);
        }
        tab.history_index -= 1;
        let entry = &tab.history[tab.history_index];
        tab.url = entry.url.clone();
        tab.title = entry.title.clone();
        Ok(Some(tab.url.clone()))
    }

    pub fn go_forward(&mut self, id: TabId) -> Result<Option<String>, TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        if !tab.can_go_forward() {
            return Ok(None);
        }
        tab.history_index += 1;
        let entry = &tab.history[tab.history_index];
        tab.url = entry.url.clone();
        tab.title = entry.title.clone();
        Ok(Some(tab.url.clone()))
    }

    pub fn set_title(&mut self, id: TabId, title: &str) -> Result<(), TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        tab.title = title.to_string();
        if let Some(entry) = tab.history.get_mut(tab.history_index) {
            entry.title = title.to_string();
        }
        Ok(())
    }

    pub fn set_scroll(&mut self, id: TabId, scroll_x: f32, scroll_y: f32) -> Result<(), TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        if let Some(entry) = tab.history.get_mut(tab.history_index) {
            entry.scroll_x = scroll_x;
            entry.scroll_y = scroll_y;
        }
        Ok(())
    }

    pub fn set_loading(&mut self, id: TabId, loading: bool) -> Result<(), TabError> {
        let tab = self.get_mut(id).ok_or(TabError::NotFound(id))?;
        tab.loading = loading;
        Ok(())
    }

    pub fn recently_closed_len(&self) -> usize {
        self.recently_closed.len()
    }

    fn sort_pinned_first(&mut self) {
        self.tabs.sort_by_key(|t| !t.pinned);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab_lifecycle_back_forward_truncation_pinning_and_private_reopen_exclusion() {
        let mut mgr = TabManager::new();
        let t1 = mgr.open_tab("https://one.example", false, 100);
        let t2 = mgr.open_tab("https://two.example", false, 200);
        let priv_tab = mgr.open_tab("https://secret.example", true, 300);
        assert_eq!(mgr.active_tab_id(), Some(priv_tab));

        // Pinning t2 moves it before t1
        mgr.set_pinned(t2, true).unwrap();
        assert_eq!(mgr.tabs()[0].id, t2);
        assert!(mgr.tabs()[0].pinned);

        // Private tab close MUST NOT enter recently_closed
        mgr.close_tab(priv_tab).unwrap();
        assert_eq!(mgr.recently_closed_len(), 0);
        assert!(matches!(
            mgr.reopen_last_closed(),
            Err(TabError::NothingToReopen)
        ));

        // Normal tab navigation & back/forward stack truncation
        mgr.switch_tab(t1).unwrap();
        mgr.navigate(t1, "https://one.example/a", 400).unwrap();
        mgr.navigate(t1, "https://one.example/b", 500).unwrap();
        assert_eq!(
            mgr.go_back(t1).unwrap().as_deref(),
            Some("https://one.example/a")
        );
        mgr.navigate(t1, "https://one.example/c", 600).unwrap();
        assert!(!mgr.get(t1).unwrap().can_go_forward());
        assert_eq!(mgr.get(t1).unwrap().history.len(), 3);

        // Normal tab close & reopen
        mgr.close_tab(t1).unwrap();
        assert_eq!(mgr.recently_closed_len(), 1);
        let reopened = mgr.reopen_last_closed().unwrap();
        assert_eq!(mgr.get(reopened).unwrap().url, "https://one.example/c");
        assert!(!mgr.get(reopened).unwrap().private_browsing);
    }
}
