# 04 — Custom Protocol Handlers & Native Solid Support Behavioral Specification

**Target Clean-Room Work Packets:** `WP-7` (`net-http3`, `web-security-policy`), `WP-12` (`protocol-router`, `qualia-web-bridge`)  
**Extraction Mode:** Pure Black-Box Behavioral Specification (Room 1; zero Rust source code copied)

---

## 1. Custom Protocol Registry (`ProtocolRegistry` & `ProtocolHandler`)

### 1.1 Built-In & Forbidden Schemes
- **Internal Default Schemes:** `data`, `blob`, `file` are registered at initialization (`with_internal_protocols`).
- **Forbidden Registration Schemes:** `http`, `https`, `chrome`, `about` MUST NEVER be overridden by custom protocol handlers. Attempting to register any of these returns `ProtocolRegisterError::ForbiddenScheme` (and `merge` skips them with an error log).
- **Duplicate Registration:** Attempting to register a scheme already present in the registry returns `ProtocolRegisterError::SchemeAlreadyRegistered`. On `merge`, existing handlers take precedence (`or_insert`).

### 1.2 Handler Capability Attributes

| Attribute | Default | Security / Fetch Effect |
| :--- | :--- | :--- |
| `load(request, done_chan, context)` | Required | Asynchronously produces an HTTP-shaped `Response` (recommended minimum: valid `StatusCode` + `Content-Type` header + body). Invalid numeric status codes map to `HttpStatus::new_error()`. |
| `is_fetchable()` | `false` | When `true`, `fetch()` requests targeting this scheme may retrieve response content directly with `ResponseTainting::Basic` (bypassing the cross-origin / non-HTTP scheme block) without requiring `no-cors` opaque tainting. |
| `is_secure()` | `false` | When `true`, `is_url_potentially_trustworthy()` returns `true` for URLs of this scheme. This exempts subresource requests/responses from Mixed Content blocking and Mixed Content upgrade checks. |
| `privileged_paths()` | `&[]` | Schema-less paths resolved as `{scheme}:{path}` (e.g., `qualia://...`) collected into `privileged_urls` for host/engine internal privilege checks (distinct from `HostMessaging`, which strictly restricts to active top-level `http`/`https` documents unless explicitly broadened by host policy). |

### 1.3 Synchronous Closure Adapter (`SyncClosureProtocolHandler`)
- Allows host embedders to register custom schemes (such as `qualia://`, `webizen://`, `solid://`) backed by a thread-safe synchronous callback `(url: &str) -> (status_code: u16, content_type: String, body_bytes: Vec<u8>)`.
- Defaults for closure handlers: `fetchable = true`, `secure = true`, `privileged_paths = &[]` (configurable via builder methods).

### 1.4 Web-Page Protocol Substitution (`register_page_content_handler`)
- Implements HTML `registerProtocolHandler` invocation semantics:
  1. Verify input URL scheme matches registered scheme.
  2. Strip `username` and `password` from input URL.
  3. Extract URL string after scheme + `:`, substitute the first `%s` in the template URL.
  4. Parse resulting URL; on parse failure return `NetworkError::ProtocolHandlerSubstitutionError`.
  5. Assert substituted URL scheme is `http` or `https`, append to `request.url_list`, and re-dispatch via `fetch`.

---

## 2. Native Solid Protocol / LDP / WebID Client Support

The browser engine acts as an independent **Solid-native** HTTP/LDP/WebID client without requiring QualiaDB. When QualiaDB is present in the host (Ring B), the host plugs in via the generic `SocialWebBackend` seam.

### 2.1 Dual Social-Web Modes (`SocialWebBackend`)

| Mode | Description | `intercepts_writes()` |
| :--- | :--- | :--- |
| `SolidNative` | Default built-in backend (`SolidNativeBackend`). Speaks standard HTTP Solid/LDP/WebID to any Solid pod (CSS, NSS, personal pod). | `false` (writes go over HTTP) |
| `HostPlugged` | Host (e.g., QualiaDB `qualia-solid-bridge`) supplies identity (`webid()`) and optionally intercepts local vault writes. | Host-defined (`true` for local vault interception; remote pods still use HTTP) |

### 2.2 Document Content Negotiation (`Accept` Header)
- Controlled by preference `network_solid_content_negotiation` (default `true` for the browser; set to `false` in Fetch-spec WPT runs via `wpt-prefs.json` and ignored for `Initiator::Prefetch`).
- When enabled and a request for `Destination::Document | Frame | IFrame` lacks an explicit `Accept` header, set `Accept` to:
  `text/html,application/xhtml+xml,application/xml;q=0.9,text/turtle;q=0.88,application/ld+json;q=0.87,text/n3;q=0.86,*/*;q=0.8`
- Notice that RDF media types (`text/turtle`, `application/ld+json`, `text/n3`) have quality weights strictly below HTML/XML (`0.9`) and strictly above `*/*` (`0.8`), ensuring HTML websites still receive HTML while RDF-only Solid resources negotiate Turtle/JSON-LD/N3 instead of falling back to generic binary.

### 2.3 RDF Media-Type Recognition (`is_rdf_media_type`)
- Strip `;` parameters (e.g., `; charset=utf-8`), trim whitespace, ASCII-lowercase, and match:
  - `text/turtle`
  - `application/ld+json`
  - `text/n3`
  - `application/n-triples`
  - `application/n3`
- SPARQL Update write media type constant: `application/sparql-update`.

### 2.4 RFC 8288 `Link` Header Discovery (`SolidDiscovery`)
Because Solid pods commonly emit relative `Link` targets (such as `<.acl>` or `</inbox/>`), standard strict absolute-URI `Link` parsers fail. The Solid discovery parser MUST support relative IRI references:

1. **Splitting Entries:** Split on `,` only when outside double quotes (`"..."`) and outside angle brackets (`<...>`).
2. **Parsing Each Entry:**
   - Must start with `<` and contain matching `>`; non-empty trimmed target between `<` and `>`.
   - Parse `;`-separated `key=value` parameters (stripping surrounding `"` on `value`; case-insensitive `key`).
   - On `rel`: take the first whitespace-delimited relation token if `rel` is not yet set.
   - On `type`: record `type_hint`.
3. **Extracted Discovery Fields:**

| Relation (`rel`) | Discovery Field | Semantics |
| :--- | :--- | :--- |
| `"acl"` | `acl: Option<String>` | WAC Access Control List resource (first seen) |
| `"describedby"` | `describedby: Option<String>` | Auxiliary description resource (first seen) |
| `"type"` | `types: Vec<String>` (deduplicated) | RDF/LDP classes (e.g., `ldp:Resource`, `ldp:RDFSource`, `ldp:NonRDFSource`, `ldp:Container`, `ldp:BasicContainer`) |
| `"http://www.w3.org/ns/ldp#inbox"` | `inbox: Option<String>` | Linked Data Notifications inbox (first seen) |
| `"http://www.w3.org/ns/solid/terms#storage"` | `storage: Option<String>` | Solid pod storage root (first seen) |
| `"http://www.w3.org/ns/solid/terms#typeIndex"` | `type_index: Option<String>` | Solid Type Index (first seen) |

- Helper predicates:
  - `is_ldp_container()`: `true` if `types` contains `ldp:BasicContainer` or `ldp:Container`.
  - `is_rdf_source()`: `true` if `types` contains `ldp:RDFSource` or `ldp:Resource`.

### 2.5 Read-Write Web Intent (`SolidWriteRequest`)
Models Solid Protocol HTTP write intents without coupling to Qualia types:
- **Methods:** `Put` (`PUT` create/replace), `Patch` (`PATCH` N3 / SPARQL-update), `Post` (`POST` create inside LDP Basic Container), `Delete` (`DELETE` remove).
- **Fields:** `url`, `content_type`, `body`, `if_match: Option<String>` (ETag optimistic concurrency / lost-update guard), `slug: Option<String>` (`Slug` header for container `POST`), `link_type: Option<String>` (`Link: <...>; rel="type"` for `POST`).

### 2.6 WebID-TLS Session Reuse (`WebIdTlsSession`)
Avoids prompting the user for a client certificate on every HTTP request to a Solid pod:
- **Session Choices (`WebIdTlsChoice`):**
  - `UseIdentity(identity_id)`: Opaque keystore identity handle (never raw certificate/key bytes).
  - `Decline`: Sticky opt-out for the origin for the remainder of the session.
- **Lookup Precedence (`remembered(origin)`):** Exact `origin` match first, falling back to `SESSION_WIDE` (`"*"`) wildcard if configured (`remember_session_wide`).
- **Prompt-At-Most-Once (`choose(origin, ask)`):**
  - If `remembered(origin)` exists: return `None` if `Decline`, else `Some(choice)` without calling `ask`.
  - Otherwise invoke `ask()` once, store the returned choice under `origin`, and return `None` (if `Decline` or `ask` returned `None`) or `Some(choice)`.
- **Revocation:** `forget(origin)` clears one origin's cached choice; `forget_all()` clears all cached choices (forcing re-prompt on next request).
