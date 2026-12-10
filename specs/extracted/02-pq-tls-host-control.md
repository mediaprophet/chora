# 02 — Post-Quantum TLS 1.3 & Host TLS Control Behavioral Specification

**Target Clean-Room Work Packet:** `WP-7` (`net-http3`, TLS/PKI stack)  
**Extraction Mode:** Pure Black-Box Behavioral Specification (Room 1; zero Rust source code copied)

---

## 1. Cryptographic Provider & Post-Quantum Key Exchange Policy

1. **Backing Provider:** TLS uses `rustls` configured with `aws-lc-rs` (`default-features = false` on `rustls`, zero `ring` dependency).
2. **Post-Quantum Hybrid Key Exchange:**
   - TLS 1.3 handshakes prioritize hybrid post-quantum key exchange (`X25519MLKEM768`) whenever both client and server support it.
   - `TlsHandshakeInfo` captures per-connection metadata (`protocol_version`, `cipher_suite`, `kea_group_name`, `signature_scheme_name`, `alpn_protocol`, `certificate_chain_der`, `used_ech`) and exposes `is_post_quantum_kea()` returning `true` for `X25519MLKEM768`, `secp256r1MLKEM768`, `MLKEM512`, `MLKEM768`, `MLKEM1024`, or any `NamedGroup` whose canonical identifier contains `MLKEM` or `Kyber`.
3. **Prewarming:** An asynchronous prewarm routine (`prewarm_tls`) initializes entropy/CSPRNG state on a background thread (`Net-TLS-prewarm`) at engine startup to avoid first-connection latency spikes on async runtime threads.

---

## 2. Host-Controlled Trust Configuration Model

All TLS trust policies are **host-owned**. Page/script processes have zero authority to inspect, supply, or mutate root stores, custom verifiers, or client identities.

### 2.1 Root Trust Policies (`RootTrustPolicy` -> `CACertificates`)

| Policy Variant | Behavior |
| :--- | :--- |
| `EmbedderRootsOnly` | Trust **only** the embedder-supplied root certificates (zero Mozilla WebPKI or OS roots). Empty root set is invalid and rejected at preparation time. |
| `EmbedderAndWebPki` | Combine embedder-supplied roots with bundled Mozilla `webpki-roots`. |
| `EmbedderAndPlatform` | Combine embedder-supplied roots with OS platform certificate store (`rustls-platform-verifier`). Explicitly rejected as unsupported on Android if platform verifier setup is unavailable. |
| `Default` | Use `network_use_webpki_roots` preference (or WebPKI on Android) combined with any embedder roots. |

### 2.2 Strict Fail-Closed Root Parsing & Startup Validation
- `parse_root_certificates(bytes)` parses PEM (when `-----BEGIN ` marker is present) or single DER certificate bytes:
  - Empty bundles, empty byte slices, malformed PEM blocks (even if preceded by a valid PEM certificate in the same bundle), or invalid X.509 DER bytes MUST fail with `TlsConfigurationError` rather than being silently ignored or falling back to default roots.
  - Every supplied root certificate MUST be validated against `RootCertStore::add` even when `EmbedderAndPlatform` is selected.
- During engine initialization (`try_build`), startup fails with `InitializationError::Tls` **before** creating resource/network threads if any configured root bundle file cannot be read, fails parsing, or fails `TlsConfiguration::prepare()`.

---

## 3. Server Certificate Verification Pipeline & Decision Ordering

Verification is implemented via a custom `ServerCertVerifier` (`CertificateVerificationOverrideVerifier`) wrapping the configured `main_verifier` (WebPKI or platform verifier):

1. **Standard Verification:** Invoke `main_verifier.verify_server_cert(end_entity, intermediates, server_name, ocsp_response, now)` (enforcing hostname matching, validity window, chain building, and signature validity).
2. **Host Embedder Verifier Hook (`EmbedderCertVerifier`):**
   - If an `embedder_verifier` is configured, invoke `verify_server_cert(end_entity_der, intermediates_der, server_name, ocsp_response, standard_verify_result)`.
   - Decision outcomes:
     - `Allow`: Accept certificate immediately (host verifier is responsible for enforcing its own hostname/validity/chain/revocation policy, e.g., for PQ/ML-DSA X.509 certificates or community/regional CAs). TLS handshake signatures still execute via the configured `CryptoProvider`.
     - `Deny(reason)`: Immediately fail the TLS handshake (`rustls::Error::General(reason)`), **even if** `standard_verify_result` succeeded or `ignore_certificate_errors` is set.
     - `DeferToStandard`: Fall through to standard handling below.
3. **Standard Result Evaluation:**
   - If `standard_result` is `Ok`, verification succeeds.
   - If `ignore_certificate_errors` is `true`, log a warning and accept.
   - If `end_entity` matches an entry in the profile's `CertificateErrorOverrideManager::overrides`, accept.
   - Otherwise, record `(server_name, end_entity)` in `certificates_failing_to_verify` (for host UI inspection/override prompting) and return the verification error.

---

## 4. Profile Isolation (Public vs. Private Browsing)

Each network profile (`public` and `private`) maintains an independent `HttpState` containing:
- Independent `HttpConnectionState` (`tls_configuration`, `client`, `generation`) behind an `RwLock`.
- Independent `CertificateErrorOverrideManager` (a host-accepted cert override in `public` MUST NOT bypass verification in `private`, and vice versa).
- Independent `TlsConfig` TLS session resumption store (`Resumption::default()` created per `PreparedTlsConfiguration::create_config` call, **never** shared across profiles so private browsing cannot consume or replace public TLS session tickets).
- Independent `cookie_jar`, `http_cache`, `hsts_list`, and `auth_cache`.

---

## 5. Live Host TLS Control (`TlsController`) & Atomic Reload Semantics

### 5.1 Capability Isolation
- `TlsController` holds only `Weak` references to `public` and `private` `HttpState`.
- It MUST NOT implement `Clone` or `Serialize`/`Deserialize`, and MUST NOT be reachable from `ResourceThreads` or any page/script process.
- Using `Weak` ensures the controller does not keep stopped network profiles alive; if either profile has stopped, updates fail with `io::ErrorKind::NotConnected`.

### 5.2 Reload Scopes (`TlsReloadScope`)

| Scope | Behavior |
| :--- | :--- |
| `FutureConnections` | Supported. Atomically installs new `PreparedTlsConfiguration` + fresh `ServoClient` HTTP connection pool + fresh TLS session resumption cache, incrementing `generation`. Operations that already cloned a prior `HttpConnectionState` snapshot (including in-flight HTTP requests and open WebSockets) continue to completion against their immutable snapshot; all future connection acquisitions use the new pool and roots (removed roots cannot be reused via pooled connections). Preserves HTTP cache, cookies, `CertificateErrorOverrideManager` overrides, `ignore_certificate_errors`, `embedder_verifier`, and `client_cert_resolver`. |
| `ImmediateRevocation` | Explicitly unsupported. Fails immediately with `io::ErrorKind::Unsupported` without modifying either profile. |

### 5.3 Two-Phase Atomic Update Invariant
1. **Preparation Phase (Unlocked):** Read-lock each profile briefly to clone `(tls_configuration, generation)`. Parse and validate all new root certificates and build new `PreparedTlsConfiguration` and `ServoClient` for *both* `public` and `private` **before** mutating either profile. If preparation fails on either profile (e.g., invalid root certificate in second profile or generation `u64` overflow), **neither** profile is modified and `generation` remains unchanged.
2. **Swap Phase (Ordered Write Locks):** Acquire write locks strictly in `public` then `private` order to prevent lock-order deadlocks. Perform non-blocking `std::mem::replace` of `HttpConnectionState` in both profiles. Drop old pools outside the locks.

---

## 6. Mutual TLS (mTLS) Client Certificate Resolution

- `TlsConfiguration` accepts an optional `client_cert_resolver` (`rustls::client::ResolvesClientCert`).
- `PreparedTlsConfiguration::with_root_certificates` preserves both `embedder_verifier` and `client_cert_resolver` across live root reloads.
- If a server requires client authentication and no matching client identity is resolved, the TLS handshake fails fail-closed.
