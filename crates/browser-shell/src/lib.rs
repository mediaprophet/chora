#![forbid(unsafe_code)]
//! Clean-room multi-tab browser shell, omnibox, `redb` persistence, downloads,
//! find-in-page, zoom, Reader Mode, permissions, and `winit`/headless driver (`WP-11`).

pub mod devtools_bridge;
pub mod downloads;
pub mod find_zoom;
pub mod omnibox;
pub mod permissions;
pub mod persistence;
pub mod reader;
pub mod shell;
pub mod tabs;

pub use devtools_bridge::{
    ShellDomCssAdapter, ShellEtalonGpuAdapter, ShellNetworkTraceAdapter, ShellQualiaAdapter,
    ShellScriptDebugAdapter, ShellWebNnAdapter,
};
pub use downloads::{DownloadError, DownloadId, DownloadItem, DownloadManager, DownloadState};
pub use find_zoom::{
    DEFAULT_ZOOM_FACTOR, FindInPageController, FindMatch, MAX_ZOOM_FACTOR, MIN_ZOOM_FACTOR,
    ZoomController,
};
pub use omnibox::{
    OmniboxBookmarkSource, OmniboxHistorySource, OmniboxInputKind, OmniboxScheme, OmniboxState,
    OmniboxSuggestion, OmniboxSuggestionKind, compute_frecency_suggestions,
};
pub use permissions::{
    PendingPermissionPrompt, PermissionGrantChoice, PermissionPromptQueue, PermissionQueueError,
};
pub use persistence::{
    BookmarkKind, BookmarkNode, HistoryEntry, PersistedTabSnapshot, PersistenceError,
    ProfilePersistence, SessionRestoreSnapshot,
};
pub use reader::{ReaderArticle, ReaderBlock, ReaderModeExtractor, ReaderTheme};
pub use shell::{BrowserShell, ChromeLayoutGeometry, HeadlessShellDriver};
pub use tabs::{
    ClosedTabSnapshot, DevToolsDockSide, NavigationEntry, TabError, TabId, TabManager, TabState,
    WindowId,
};
