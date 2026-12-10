//! `storage-redb` (`redb 5.0.1`) profile persistence: bitemporal visit history,
//! nested bookmark folders + JSON import/export, persistent permission decisions,
//! and crash-safe session restore strictly excluding `private_browsing == true` tabs.

use std::collections::HashMap;
use std::path::Path;

use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{
    PermissionDecision, PermissionKind, StorageAreaKind, StorageCapability,
};
use serde::{Deserialize, Serialize};
use storage_redb::{RedbStorageService, StorageQuotaConfig};
use thiserror::Error;

use crate::omnibox::{OmniboxBookmarkSource, OmniboxHistorySource};
use crate::tabs::{NavigationEntry, TabId, TabManager, TabState};

const PROFILE_ORIGIN: &str = "chrome://profile";
const KEY_HISTORY: &str = "profile:history_v1";
const KEY_BOOKMARKS: &str = "profile:bookmarks_v1";
const KEY_SESSION: &str = "profile:session_restore_v1";
const KEY_PERMISSIONS: &str = "profile:permissions_v1";

/// Errors emitted by `ProfilePersistence`.
#[derive(Clone, Debug, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum PersistenceError {
    #[error("storage backend error: {0}")]
    Storage(String),
    #[error("serialization error: {0}")]
    Codec(String),
    #[error("bookmark node {0} not found")]
    BookmarkNotFound(u64),
}

impl From<CapabilityError> for PersistenceError {
    fn from(value: CapabilityError) -> Self {
        Self::Storage(value.to_string())
    }
}

/// Bitemporal browser history entry (never persisted for private tabs).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub url: String,
    pub title: String,
    pub first_visited_ms: u64,
    pub last_visited_ms: u64,
    pub superseded_at_ms: Option<u64>,
    pub visit_count: u32,
    pub typed_count: u32,
}

/// Bookmark node kind (`Folder` or `Bookmark`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BookmarkKind {
    Folder { children: Vec<BookmarkNode> },
    Url { url: String },
}

/// Nested bookmark node inside the profile's bookmark tree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookmarkNode {
    pub id: u64,
    pub title: String,
    pub created_at_ms: u64,
    pub kind: BookmarkKind,
}

/// Persisted snapshot of a single non-private tab.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersistedTabSnapshot {
    pub title: String,
    pub url: String,
    pub pinned: bool,
    pub muted: bool,
    pub zoom_factor: f32,
    pub history: Vec<NavigationEntry>,
    pub history_index: usize,
}

/// Crash-safe session restore snapshot containing strictly non-private tabs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionRestoreSnapshot {
    pub tabs: Vec<PersistedTabSnapshot>,
    pub active_index: Option<usize>,
    pub saved_at_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedPermissionEntry {
    origin: String,
    kind: PermissionKind,
    decision: PermissionDecision,
}

/// Profile persistence owner backed by `storage_redb::RedbStorageService`.
pub struct ProfilePersistence {
    storage: RedbStorageService,
    history: Vec<HistoryEntry>,
    bookmarks_root: BookmarkNode,
    next_bookmark_id: u64,
    persistent_permissions: HashMap<(String, PermissionKind), PermissionDecision>,
    ephemeral_private_permissions: HashMap<(String, PermissionKind), PermissionDecision>,
}

impl ProfilePersistence {
    /// Opens a file-backed `redb` profile store at `path` and rehydrates saved state.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PersistenceError> {
        let storage = RedbStorageService::open(path, StorageQuotaConfig::default())?;
        Self::from_storage(storage)
    }

    /// Creates an in-memory `redb` profile store for hermetic headless tests.
    pub fn in_memory() -> Result<Self, PersistenceError> {
        let storage = RedbStorageService::in_memory(StorageQuotaConfig::default())?;
        Self::from_storage(storage)
    }

    fn from_storage(storage: RedbStorageService) -> Result<Self, PersistenceError> {
        let history: Vec<HistoryEntry> = match storage.get_item(
            PROFILE_ORIGIN,
            false,
            StorageAreaKind::LocalStorage,
            KEY_HISTORY,
        )? {
            Some(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| PersistenceError::Codec(e.to_string()))?,
            None => Vec::new(),
        };

        let bookmarks_root: BookmarkNode = match storage.get_item(
            PROFILE_ORIGIN,
            false,
            StorageAreaKind::LocalStorage,
            KEY_BOOKMARKS,
        )? {
            Some(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| PersistenceError::Codec(e.to_string()))?,
            None => BookmarkNode {
                id: 1,
                title: "Bookmarks Root".to_string(),
                created_at_ms: 0,
                kind: BookmarkKind::Folder {
                    children: Vec::new(),
                },
            },
        };
        let next_bookmark_id = max_bookmark_id(&bookmarks_root).saturating_add(1);

        let mut persistent_permissions = HashMap::new();
        if let Some(bytes) = storage.get_item(
            PROFILE_ORIGIN,
            false,
            StorageAreaKind::LocalStorage,
            KEY_PERMISSIONS,
        )? {
            let entries: Vec<PersistedPermissionEntry> = serde_json::from_slice(&bytes)
                .map_err(|e| PersistenceError::Codec(e.to_string()))?;
            for e in entries {
                persistent_permissions.insert((e.origin, e.kind), e.decision);
            }
        }

        Ok(Self {
            storage,
            history,
            bookmarks_root,
            next_bookmark_id,
            persistent_permissions,
            ephemeral_private_permissions: HashMap::new(),
        })
    }

    /// Records a page visit. When `private_browsing == true`, this is a strict no-op
    /// (zero memory history and zero disk rows).
    pub fn record_visit(
        &mut self,
        url: &str,
        title: &str,
        typed: bool,
        private_browsing: bool,
        now_ms: u64,
    ) -> Result<(), PersistenceError> {
        if private_browsing || url.trim().is_empty() {
            return Ok(());
        }
        if let Some(existing) = self
            .history
            .iter_mut()
            .find(|h| h.url == url && h.superseded_at_ms.is_none())
        {
            existing.title = title.to_string();
            existing.last_visited_ms = now_ms;
            existing.visit_count = existing.visit_count.saturating_add(1);
            if typed {
                existing.typed_count = existing.typed_count.saturating_add(1);
            }
        } else {
            self.history.push(HistoryEntry {
                url: url.to_string(),
                title: title.to_string(),
                first_visited_ms: now_ms,
                last_visited_ms: now_ms,
                superseded_at_ms: None,
                visit_count: 1,
                typed_count: u32::from(typed),
            });
        }
        self.flush_history()
    }

    pub fn search_history(&self, query: &str) -> Vec<&HistoryEntry> {
        let q = query.trim().to_ascii_lowercase();
        let mut matches: Vec<&HistoryEntry> = self
            .history
            .iter()
            .filter(|h| {
                h.superseded_at_ms.is_none()
                    && (q.is_empty()
                        || h.url.to_ascii_lowercase().contains(&q)
                        || h.title.to_ascii_lowercase().contains(&q))
            })
            .collect();
        matches.sort_by_key(|a| std::cmp::Reverse(a.last_visited_ms));
        matches
    }

    pub fn clear_history(&mut self, now_ms: u64) -> Result<(), PersistenceError> {
        for h in &mut self.history {
            if h.superseded_at_ms.is_none() {
                h.superseded_at_ms = Some(now_ms);
            }
        }
        self.flush_history()
    }

    pub fn history_for_omnibox(&self) -> Vec<OmniboxHistorySource> {
        self.history
            .iter()
            .filter(|h| h.superseded_at_ms.is_none())
            .map(|h| OmniboxHistorySource {
                url: h.url.clone(),
                title: h.title.clone(),
                visit_count: h.visit_count,
                typed_count: h.typed_count,
                last_visited_ms: h.last_visited_ms,
            })
            .collect()
    }

    fn flush_history(&mut self) -> Result<(), PersistenceError> {
        let bytes = serde_json::to_vec(&self.history)
            .map_err(|e| PersistenceError::Codec(e.to_string()))?;
        self.storage.set_item(
            PROFILE_ORIGIN,
            false,
            StorageAreaKind::LocalStorage,
            KEY_HISTORY,
            &bytes,
        )?;
        Ok(())
    }

    pub fn bookmarks_root(&self) -> &BookmarkNode {
        &self.bookmarks_root
    }

    pub fn add_bookmark_folder(
        &mut self,
        parent_folder_id: u64,
        title: &str,
        now_ms: u64,
    ) -> Result<u64, PersistenceError> {
        let id = self.next_bookmark_id;
        self.next_bookmark_id = self.next_bookmark_id.saturating_add(1);
        let node = BookmarkNode {
            id,
            title: title.to_string(),
            created_at_ms: now_ms,
            kind: BookmarkKind::Folder {
                children: Vec::new(),
            },
        };
        insert_bookmark_into_folder(&mut self.bookmarks_root, parent_folder_id, node)?;
        self.flush_bookmarks()?;
        Ok(id)
    }

    pub fn add_bookmark_url(
        &mut self,
        parent_folder_id: u64,
        title: &str,
        url: &str,
        now_ms: u64,
    ) -> Result<u64, PersistenceError> {
        let id = self.next_bookmark_id;
        self.next_bookmark_id = self.next_bookmark_id.saturating_add(1);
        let node = BookmarkNode {
            id,
            title: title.to_string(),
            created_at_ms: now_ms,
            kind: BookmarkKind::Url {
                url: url.to_string(),
            },
        };
        insert_bookmark_into_folder(&mut self.bookmarks_root, parent_folder_id, node)?;
        self.flush_bookmarks()?;
        Ok(id)
    }

    pub fn remove_bookmark(&mut self, bookmark_id: u64) -> Result<(), PersistenceError> {
        if bookmark_id == self.bookmarks_root.id {
            return Err(PersistenceError::BookmarkNotFound(bookmark_id));
        }
        if !remove_bookmark_recursive(&mut self.bookmarks_root, bookmark_id) {
            return Err(PersistenceError::BookmarkNotFound(bookmark_id));
        }
        self.flush_bookmarks()
    }

    pub fn export_bookmarks_json(&self) -> Result<String, PersistenceError> {
        serde_json::to_string_pretty(&self.bookmarks_root)
            .map_err(|e| PersistenceError::Codec(e.to_string()))
    }

    pub fn import_bookmarks_json(&mut self, json: &str) -> Result<(), PersistenceError> {
        let parsed: BookmarkNode =
            serde_json::from_str(json).map_err(|e| PersistenceError::Codec(e.to_string()))?;
        self.bookmarks_root = parsed;
        self.next_bookmark_id = max_bookmark_id(&self.bookmarks_root).saturating_add(1);
        self.flush_bookmarks()
    }

    pub fn bookmarks_for_omnibox(&self) -> Vec<OmniboxBookmarkSource> {
        let mut out = Vec::new();
        collect_bookmarks_flat(&self.bookmarks_root, &mut out);
        out
    }

    fn flush_bookmarks(&mut self) -> Result<(), PersistenceError> {
        let bytes = serde_json::to_vec(&self.bookmarks_root)
            .map_err(|e| PersistenceError::Codec(e.to_string()))?;
        self.storage.set_item(
            PROFILE_ORIGIN,
            false,
            StorageAreaKind::LocalStorage,
            KEY_BOOKMARKS,
            &bytes,
        )?;
        Ok(())
    }

    /// Saves crash-safe session restore snapshot strictly excluding `private_browsing == true` tabs.
    pub fn save_session_snapshot(
        &mut self,
        tabs: &[TabState],
        active_tab: Option<TabId>,
        now_ms: u64,
    ) -> Result<SessionRestoreSnapshot, PersistenceError> {
        let mut persisted_tabs = Vec::new();
        let mut active_index = None;

        for tab in tabs {
            if tab.private_browsing {
                continue;
            }
            if active_tab == Some(tab.id) {
                active_index = Some(persisted_tabs.len());
            }
            persisted_tabs.push(PersistedTabSnapshot {
                title: tab.title.clone(),
                url: tab.url.clone(),
                pinned: tab.pinned,
                muted: tab.muted,
                zoom_factor: tab.zoom_factor,
                history: tab.history.clone(),
                history_index: tab.history_index,
            });
        }

        if active_index.is_none() && !persisted_tabs.is_empty() {
            active_index = Some(0);
        }

        let snapshot = SessionRestoreSnapshot {
            tabs: persisted_tabs,
            active_index,
            saved_at_ms: now_ms,
        };
        let bytes =
            serde_json::to_vec(&snapshot).map_err(|e| PersistenceError::Codec(e.to_string()))?;
        self.storage.set_item(
            PROFILE_ORIGIN,
            false,
            StorageAreaKind::LocalStorage,
            KEY_SESSION,
            &bytes,
        )?;
        Ok(snapshot)
    }

    pub fn load_session_snapshot(
        &self,
    ) -> Result<Option<SessionRestoreSnapshot>, PersistenceError> {
        match self.storage.get_item(
            PROFILE_ORIGIN,
            false,
            StorageAreaKind::LocalStorage,
            KEY_SESSION,
        )? {
            Some(bytes) => {
                let snap: SessionRestoreSnapshot = serde_json::from_slice(&bytes)
                    .map_err(|e| PersistenceError::Codec(e.to_string()))?;
                Ok(Some(snap))
            }
            None => Ok(None),
        }
    }

    pub fn restore_session_into(
        &self,
        tab_mgr: &mut TabManager,
    ) -> Result<Option<TabId>, PersistenceError> {
        let Some(snap) = self.load_session_snapshot()? else {
            return Ok(None);
        };
        let mut restored_ids = Vec::with_capacity(snap.tabs.len());
        for t in snap.tabs {
            let id = tab_mgr.restore_tab_snapshot(
                t.title,
                t.url,
                t.pinned,
                t.muted,
                t.zoom_factor,
                t.history,
                t.history_index,
            );
            restored_ids.push(id);
        }
        if let Some(idx) = snap.active_index
            && let Some(&active_id) = restored_ids.get(idx)
        {
            let _ = tab_mgr.switch_tab(active_id);
            return Ok(Some(active_id));
        }
        Ok(restored_ids.first().copied())
    }

    pub fn query_permission(
        &self,
        origin: &str,
        kind: PermissionKind,
        private_browsing: bool,
    ) -> Option<PermissionDecision> {
        if private_browsing {
            return self
                .ephemeral_private_permissions
                .get(&(origin.to_string(), kind))
                .copied();
        }
        self.persistent_permissions
            .get(&(origin.to_string(), kind))
            .copied()
    }

    /// Saves a permission decision. Private-browsing decisions are stored strictly in
    /// ephemeral memory and NEVER written to `redb`.
    pub fn set_permission_decision(
        &mut self,
        origin: &str,
        kind: PermissionKind,
        decision: PermissionDecision,
        private_browsing: bool,
    ) -> Result<(), PersistenceError> {
        if private_browsing {
            self.ephemeral_private_permissions
                .insert((origin.to_string(), kind), decision);
            return Ok(());
        }
        self.persistent_permissions
            .insert((origin.to_string(), kind), decision);
        let entries: Vec<PersistedPermissionEntry> = self
            .persistent_permissions
            .iter()
            .map(|((o, k), d)| PersistedPermissionEntry {
                origin: o.clone(),
                kind: *k,
                decision: *d,
            })
            .collect();
        let bytes =
            serde_json::to_vec(&entries).map_err(|e| PersistenceError::Codec(e.to_string()))?;
        self.storage.set_item(
            PROFILE_ORIGIN,
            false,
            StorageAreaKind::LocalStorage,
            KEY_PERMISSIONS,
            &bytes,
        )?;
        Ok(())
    }

    /// Zeroizes/clears all ephemeral private browsing state on private window/tab close.
    pub fn clear_private_ephemeral_state(&mut self) {
        self.ephemeral_private_permissions.clear();
    }

    pub fn storage(&self) -> &RedbStorageService {
        &self.storage
    }
}

fn insert_bookmark_into_folder(
    node: &mut BookmarkNode,
    folder_id: u64,
    new_node: BookmarkNode,
) -> Result<(), PersistenceError> {
    if node.id == folder_id {
        if let BookmarkKind::Folder { children } = &mut node.kind {
            children.push(new_node);
            return Ok(());
        }
        return Err(PersistenceError::BookmarkNotFound(folder_id));
    }
    if let BookmarkKind::Folder { children } = &mut node.kind {
        for child in children {
            if insert_bookmark_into_folder(child, folder_id, new_node.clone()).is_ok() {
                return Ok(());
            }
        }
    }
    Err(PersistenceError::BookmarkNotFound(folder_id))
}

fn remove_bookmark_recursive(node: &mut BookmarkNode, target_id: u64) -> bool {
    if let BookmarkKind::Folder { children } = &mut node.kind {
        if let Some(pos) = children.iter().position(|c| c.id == target_id) {
            children.remove(pos);
            return true;
        }
        for child in children {
            if remove_bookmark_recursive(child, target_id) {
                return true;
            }
        }
    }
    false
}

fn max_bookmark_id(node: &BookmarkNode) -> u64 {
    let mut max_id = node.id;
    if let BookmarkKind::Folder { children } = &node.kind {
        for child in children {
            max_id = max_id.max(max_bookmark_id(child));
        }
    }
    max_id
}

fn collect_bookmarks_flat(node: &BookmarkNode, out: &mut Vec<OmniboxBookmarkSource>) {
    match &node.kind {
        BookmarkKind::Url { url } => out.push(OmniboxBookmarkSource {
            url: url.clone(),
            title: node.title.clone(),
        }),
        BookmarkKind::Folder { children } => {
            for child in children {
                collect_bookmarks_flat(child, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redb_persistence_history_bookmarks_session_restore_and_private_isolation() {
        let dir = std::env::temp_dir().join(format!(
            "browser_shell_persist_{}_{}",
            std::process::id(),
            42
        ));
        let _ = std::fs::create_dir_all(&dir);
        let db_path = dir.join("profile.redb");
        let _ = std::fs::remove_file(&db_path);

        let exported_json = {
            let mut persist = ProfilePersistence::open(&db_path).unwrap();
            persist
                .record_visit("https://public.example/", "Public Site", true, false, 100)
                .unwrap();
            // Private visit MUST NOT be stored
            persist
                .record_visit("https://private.example/", "Secret Site", true, true, 200)
                .unwrap();

            assert_eq!(persist.search_history("private").len(), 0);
            assert_eq!(persist.search_history("public").len(), 1);

            let folder_id = persist.add_bookmark_folder(1, "Work", 300).unwrap();
            let bm_id = persist
                .add_bookmark_url(folder_id, "Public", "https://public.example/", 301)
                .unwrap();
            assert!(bm_id > folder_id);

            persist
                .set_permission_decision(
                    "https://public.example",
                    PermissionKind::ClipboardRead,
                    PermissionDecision::Granted,
                    false,
                )
                .unwrap();
            persist
                .set_permission_decision(
                    "https://private.example",
                    PermissionKind::Geolocation,
                    PermissionDecision::Granted,
                    true,
                )
                .unwrap();

            let mut tabs = TabManager::new();
            let t_pub = tabs.open_tab("https://public.example/", false, 100);
            tabs.set_scroll(t_pub, 0.0, 240.0).unwrap();
            let _t_priv = tabs.open_tab("https://private.example/", true, 200);

            let snap = persist
                .save_session_snapshot(tabs.tabs(), tabs.active_tab_id(), 400)
                .unwrap();
            assert_eq!(snap.tabs.len(), 1);
            assert_eq!(snap.tabs[0].url, "https://public.example/");

            persist.export_bookmarks_json().unwrap()
        };

        // Re-open from disk: public history, bookmarks, permissions, and session restore survive;
        // private history, private tabs, and private permissions leave ZERO disk rows.
        {
            let mut reopened = ProfilePersistence::open(&db_path).unwrap();
            assert_eq!(reopened.search_history("public").len(), 1);
            assert_eq!(reopened.search_history("private").len(), 0);
            assert_eq!(
                reopened.query_permission(
                    "https://public.example",
                    PermissionKind::ClipboardRead,
                    false
                ),
                Some(PermissionDecision::Granted)
            );
            assert_eq!(
                reopened.query_permission(
                    "https://private.example",
                    PermissionKind::Geolocation,
                    true
                ),
                None
            );

            let mut restored_tabs = TabManager::new();
            let active = reopened
                .restore_session_into(&mut restored_tabs)
                .unwrap()
                .unwrap();
            assert_eq!(restored_tabs.tabs().len(), 1);
            assert_eq!(
                restored_tabs
                    .get(active)
                    .unwrap()
                    .current_entry()
                    .unwrap()
                    .scroll_y,
                240.0
            );

            reopened.import_bookmarks_json(&exported_json).unwrap();
            assert_eq!(reopened.bookmarks_for_omnibox().len(), 1);
        }

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_dir(&dir);
    }
}
