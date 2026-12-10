# 05 — Lifecycle-Managed `HostMessaging` Behavioral Specification

**Target Clean-Room Work Packets:** `WP-9` (`dom-v8-bindings`), `WP-12` (`qualia-web-bridge`, `protocol-router`)  
**Companion WebIDL:** [`HostMessaging.webidl`](./HostMessaging.webidl)  
**Extraction Mode:** Pure Black-Box Behavioral Specification (Room 1; zero Rust source code copied)

---

## 1. Purpose & Non-Ambient Authority Invariant

`HostMessaging` (exposed to Window globals via `navigator.host` / `[SameObject] readonly attribute HostMessaging`) provides a bounded, lifecycle-managed request/response transport between eligible web documents and the host User-Agent.

**Fundamental Invariant:** Possessing the `HostMessaging` interface or sending a message confers **zero** host authority. Payload contents never establish identity or permissions. The host MUST authorize every request exclusively using the engine-supplied `CallerContext` and its own profile/grant policy. Unhandled or dropped requests MUST default to denied (`Denied`).

---

## 2. Hard Bounds & Validation Rules

| Parameter | Limit / Rule | Error on Violation |
| :--- | :--- | :--- |
| `channel` length | `1..=128` bytes | `0` bytes -> `Denied`; `> 128` bytes -> `TooLarge` |
| `channel` character set | ASCII alphanumeric (`a-z`, `A-Z`, `0-9`), `.`, `_`, `-` only (no newlines, spaces, colons, control chars) | `Denied` |
| `payload` length | `<= 16,384` bytes (`16 * 1024`) | `TooLarge` |
| `reply` body length | `<= 65,536` bytes (`64 * 1024`) | `TooLarge` (enforced by `bound_reply` before delivery to page) |
| Max concurrent pending requests | `64` (enforced BOTH per-DOM-object in content AND globally in constellation `PendingRequests`) | `Busy` |
| Request deadline / timeout | `30` seconds from constellation admission | `TimedOut` |

---

## 3. Eligibility & Origin Scoping Gates (Dual Enforcement)

Eligibility MUST be enforced at **both** the DOM/Script boundary (before IPC send) AND the trusted Constellation boundary (using authoritative engine state, never trusting script-claimed values):

### 3.1 Content-Side Preconditions
1. Global MUST be a `Window` (workers and worklets are excluded by `[Exposed=Window]` and rejected).
2. `window.is_top_level()` MUST be `true` (iframes / subframes denied).
3. `document.is_fully_active()` MUST be `true`.
4. `document.creation_sandboxing_flag_set_considering_parent_iframe()` MUST be empty (sandboxed documents denied).
5. `global.get_url().scheme()` MUST be `"https"` or `"http"`.
6. `global.origin().immutable().scheme()` MUST be `"https"` or `"http"`.
7. Local `pending < 64`.
- Failure of (1)–(6) rejects the returned `Promise` immediately with `InvalidContext`. Failure of (7) rejects with `Busy`.

### 3.2 Constellation-Side Authoritative Validation (`CallerContext` Construction)
1. Engine MUST NOT be shutting down (`!shutting_down`).
2. Look up `pipeline` and top-level `browsing_context` (`BrowsingContextId::from(webview_id)`). Verify:
   - `pipeline.webview_id == webview_id`
   - `pipeline.browsing_context_id == BrowsingContextId::from(webview_id)`
   - `browsing_context.parent_pipeline_id.is_none()` (top-level only)
   - `browsing_context.pipeline_id == pipeline_id`
   - `browsing_context.pipelines.contains(&pipeline_id)`
   - `get_activity(pipeline_id) == DocumentActivity::FullyActive`
3. **Authoritative Origin Verification (`validate_document_origin`):**
   - Compute `origin = pipeline.url.origin()` from the engine's final pipeline URL (never from message payload).
   - Verify `pipeline.url.scheme()` is `"http"` or `"https"`, `origin.scheme()` is `"http"` or `"https"`, and `origin == script_reported_document_origin` (exact scheme + host + port tuple equality).
   - Opaque origins, `blob:`, `data:`, `about:blank`, inherited origins, and sandboxed-origin documents MUST all fail with `InvalidContext`.
4. **Active Route Epoch Lookup:** Look up `(active_pipeline, navigation_epoch, active_url)` in `routes[webview_id]`. Verify `active_pipeline == pipeline_id`.
5. Construct engine-owned `CallerContext`:
   - `engine_instance`: `UUIDv4` (`16` bytes), generated once per Constellation instance.
   - `webview_id`: `WebViewId`
   - `pipeline_id`: `PipelineId`
   - `navigation_epoch`: `UUIDv4` (`16` bytes), rotated on every active document/URL change.
   - `origin`: validated `ImmutableOrigin`
   - `private_browsing`: `browsing_context.is_private` (bool, derived from browsing context—never from page).

---

## 4. Lifecycle State Machine & Teardown Semantics (`PendingRequests`)

### 4.1 Error Variants & Canonical Messages

| Error Code | Trigger | Canonical Message |
| :--- | :--- | :--- |
| `Denied` | Host delegate denied or dropped request without responding, or invalid channel characters | `"host denied the message"` |
| `Cancelled` | Navigation, same-document URL change, BFCache traversal, WebView close, or explicit `request.cancel()` | `"message route was cancelled"` |
| `TimedOut` | Exceeded 30-second constellation deadline (even when page is idle) | `"host message timed out"` |
| `Unavailable` | Engine shutting down, WebView absent, or IPC callback channel torn down | `"host messaging is unavailable"` |
| `TooLarge` | Channel `> 128` B, payload `> 16` KiB, or reply `> 64` KiB | `"host message exceeds its size limit"` |
| `InvalidContext` | Subframe, worker, inactive document, sandboxed document, non-HTTP(S), or origin mismatch | `"document is not eligible for host messaging"` |
| `Busy` | `>= 64` pending requests | `"too many pending host messages"` |

### 4.2 Route Epoch Synchronization (`sync_routes`)
Run on every Constellation loop turn (before/after request handling, including BFCache traversal and navigation):
1. Snapshot all `WebViewId`s whose top-level `browsing_context` has a `FullyActive` `pipeline_id` and `pipeline.url`.
2. Retain existing `routes[webview_id]` entries **only** if both `pipeline_id` AND exact `pipeline.url` still match (so even same-document `history.pushState` / `replaceState` / fragment URL changes invalidate old routes and rotate `navigation_epoch`).
3. Insert fresh `navigation_epoch` (`UUIDv4`) for newly active WebViews.
4. Cancel all entries in `PendingRequests` whose `(pipeline_id, navigation_epoch)` no longer matches `routes[webview_id]` with `Cancelled`.

### 4.3 Timeout & Idle Expiration
- Constellation event loop `select` uses `PendingRequests::wait_duration(now)` (minimum remaining time to next deadline) as its `select_timeout`.
- When `select_timeout` fires—even with zero incoming page or embedder events—`expire(now)` removes all entries with `deadline <= now` and rejects them with `TimedOut`.

### 4.4 Dual-Side Cancellation & Teardown Flow
1. **Unique Consumption:** `PendingRequests::take(id)` removes the entry atomically on first reply, cancellation, or expiration. Duplicate, late, stale, or cross-instance replies find no entry and are silently ignored (a retained host request handle can NEVER resurrect a cancelled/expired/stale route).
2. **Rejection Notification to Host (`EmbedderMsg::MessageCancelled`):**
   - Whenever Constellation rejects an already-dispatched pending request (`Cancelled`, `TimedOut`, `Unavailable` on exit), it both resolves the script callback with `Err(reason)` AND sends `MessageCancelled(webview_id, id, reason)` to the embedder.
3. **Cancellation Token (`AtomicBool`) on Host Side:**
   - When the embedder receives `HostMessage`, the engine creates an `Arc<AtomicBool>` (initially `false`) and retains only a `Weak` reference keyed by `id` (so retained tokens never keep `WebView` or `EmbedderMessageRequest` alive).
   - When `MessageCancelled` arrives, or when the engine `Drop`s (both before and after spinning down the event loop), all stored `Weak` tokens are upgraded and set to `true` (`Release`).
   - `EmbedderMessageRequest::is_cancelled()` reads this atomic flag (`Acquire`), allowing async host workers to abort scheduled work immediately even if the WebView/engine was dropped.
   - Calling `request.respond(...)` when `is_cancelled()` is `true` is a silent no-op.
   - Dropping `EmbedderMessageRequest` without calling `respond()` or `cancel()` when `!is_cancelled()` automatically replies `Err(Denied)` (fail-closed default).
4. **Navigation & Shutdown Hooks:**
   - Navigating a `webview_id` immediately cancels all pending requests for that `webview_id` with `Cancelled` and rotates its `navigation_epoch`.
   - Constellation `handle_exit` cancels all pending requests across all WebViews with `Unavailable`.
   - Embedder receiving `HostMessage` while `shutdown_state != NotShuttingDown` or for a missing `WebView` immediately replies `Err(Unavailable)`.

---

## 5. Out-of-Process Ring B Bridge Mapping (`aether-chora-bridge-protocol`)

When the browser runs as an out-of-process worker, `HostMessaging` maps onto the framed binary/JSON pipe protocol (`MAGIC = "CHOR"`, `VERSION = 1`, `kind = 1` Control, `MAX_CONTROL_BYTES = 128 KiB`):
- **Worker -> Parent:** `Control::PageRequest { id: Nonce, caller: BridgeCallerContext, channel, payload }` (where `RouteStamp { session, view, generation, document, viewport }` binds the pipe frame to parent-owned `generation`/`viewport` and worker-committed `document` epoch).
- **Parent -> Worker:** `Control::PageReply { id: Nonce, result: Result<String, ReplyError> }`.
- **Either -> Either:** `Control::Cancel { id: Nonce, reason: ReplyError }`.
- **Pipe Framing Invariants:**
  - Monotonic `u64` sequence numbers (`sequence == 0` or `<= received` -> terminal `ProtocolError::Replay`).
  - Session `Nonce` equality check (`WrongSession` -> terminal close).
  - Strict direction check (`PeerGuard`: `PageRequest` only from `Worker`, `PageReply` only from `Parent`; `Cancel` permitted from either).
  - Any framing or validation error marks `PeerGuard` permanently closed (`ProtocolError::Closed`); callers MUST close the pipe rather than resynchronize.
