# 03 — Host Keystore Delegation & WebCrypto Key Admission Behavioral Specification

**Target Clean-Room Work Packets:** `WP-8` (`host-keystore`), `WP-9` (`dom-v8-bindings`, WebCrypto)  
**Extraction Mode:** Pure Black-Box Behavioral Specification (Room 1; zero Rust source code copied)

---

## 1. Core Security Principle: Zero Ambient Key Authority

Private keys managed by the host Sanctuary / QualiaDB keystore MUST NEVER be exposed to renderer memory, SpiderMonkey/V8 heaps, or `StructuredSerialize` transfers. Furthermore, **ambient or lexical selection of host keys by untrusted web content is strictly forbidden**:

1. **Lexical Byte Markers Are Never Authority:** Passing raw or formatted key bytes to `SubtleCrypto.importKey()` (such as `"chora-host-key:..."`, `"raw-host-handle:..."`, or similar prefixes) MUST be treated strictly as ordinary algorithm key material—never parsed as a host keystore handle or routed to a host provider.
2. **Global Provider Registration Is Never Caller Authority:** Registering a process-wide keystore provider (`EmbedderKeystoreProvider`) does NOT authorize any web origin, document, or in-memory `CryptoKey` handle to invoke host cryptographic operations.
3. **Fail-Closed Unscoped Handle Rejection:** Any `CryptoKey` backed by a host keystore handle that lacks explicit, verified caller-scoped host authority MUST fail closed with `NotSupportedError` on `sign`, `verify`, `encapsulate`, and `decapsulate`—never reaching the `EmbedderKeystoreProvider`.
4. **Non-Extractable & Non-Serializable:**
   - Every host-delegated `CryptoKey` MUST have `extractable === false`. `exportKey()` and `wrapKey()` MUST reject with `InvalidAccessError`.
   - `CryptoKey` serialization (`StructuredSerialize` / `postMessage` / `IndexedDB` storage via `SerializableCryptoKeyHandle`) MUST reject host keystore handles (returns serialization failure) so an internal host handle cannot be cloned or smuggled across realms/origins.

---

## 2. Host Keystore Provider Contract (`EmbedderKeystoreProvider`)

When an authorized, caller-scoped path delegates to the host keystore (e.g., `sanctuary_keychain` / `key_provider` in `WP-8`), the host boundary exposes four opaque handle operations where `key_id` is an opaque host-issued identifier and `algorithm` is the canonical algorithm name:

| Host Operation | Inputs | Output on Success | Failure |
| :--- | :--- | :--- | :--- |
| `sign` | `key_id`, `algorithm`, `data` (bytes) | Signature bytes | Error string -> DOM `OperationError` |
| `verify` | `key_id`, `algorithm`, `data` (bytes), `signature` (bytes) | `bool` | Error string -> DOM `OperationError` |
| `encapsulate` | `key_id`, `algorithm` | `(ciphertext_bytes, shared_secret_bytes)` | Error string -> DOM `OperationError` |
| `decapsulate` | `key_id`, `algorithm`, `ciphertext` (bytes) | `shared_secret_bytes` | Error string -> DOM `OperationError` |

### 2.1 Authorized Admission Path Requirements (for `WP-8` / `WP-9`)
To admit a host-managed `CryptoKey` safely into a renderer without ambient authority:
1. The request for key access or handle issuance MUST originate through a caller-scoped, origin-authenticated host boundary (e.g., `HostCapabilities` IPC / lifecycle-bound `HostMessaging` channel carrying verified `CallerContext`), never through `SubtleCrypto.importKey` raw byte parsing.
2. The host authorizes `(origin, webview, navigation_epoch, private_browsing, key_id, allowed_usages, algorithm)` against Sanctuary / user-consent policy before issuing an opaque, non-transferable handle scoped to that origin/context.
3. On navigation, origin change, or capability revocation, the host invalidates the scoped handle so subsequent operations fail closed.

---

## 3. Supported WebCrypto Algorithms & Key Types

The browser WebCrypto implementation supports standard W3C WebCrypto algorithms alongside post-quantum and modern symmetric extensions:

### 3.1 Classical & Modern Algorithms
- **RSA:** `RSASSA-PKCS1-v1_5`, `RSA-PSS`, `RSA-OAEP`
- **Elliptic Curve:** `ECDSA`, `ECDH` (`P-256`, `P-384`, `P-521`), `Ed25519`, `X25519`, `Ed448`, `X448`
- **Symmetric / AEAD:** `AES-CTR`, `AES-CBC`, `AES-GCM`, `AES-KW`, `AES-OCB`, `ChaCha20-Poly1305`
- **MAC / KDF / Password:** `HMAC`, `KMAC128`, `KMAC256`, `HKDF`, `PBKDF2`, `Argon2d`, `Argon2i`, `Argon2id`

### 3.2 Post-Quantum & Hybrid KEM / Signature Extensions
- **Signatures:** `ML-DSA-44`, `ML-DSA-65`, `ML-DSA-87` (FIPS 204)
- **Key Encapsulation (`encapsulate` / `decapsulate`):**
  - `ML-KEM-512`, `ML-KEM-768`, `ML-KEM-1024` (FIPS 203)
  - `ML-KEM-768-X25519` / `X-Wing` hybrid KEM

### 3.3 KeyType & Usage Admission Rules
- **KeyType Mapping:**
  - `sign` usage -> `KeyType::Private`
  - `verify` usage -> `KeyType::Public`
  - `decapsulate` / `decapsulateBits` / `decapsulateKey` usage -> `KeyType::Private`
  - `encapsulate` / `encapsulateBits` / `encapsulateKey` usage -> `KeyType::Public`
  - Symmetric / derivation usages -> `KeyType::Secret`
- **Usage Normalization & Enforcement:**
  - Recognized usages are intersected and sorted deterministically (`normalized_value`).
  - Passing unrecognized or disallowed usages for an algorithm rejects with `SyntaxError`.
  - Calling an operation with a key whose `[[usages]]` does not include that operation rejects with `InvalidAccessError`.
  - Calling a private-key operation on a public key (or vice versa) rejects with `InvalidAccessError` (`ensure_type`).
- **Memory Zeroization:**
  - Any software-resident secret key material in the renderer (symmetric keys, HMAC/KDF secrets, software private keys) MUST wrap secret bytes in `Zeroizing` / `ZeroizeOnDrop` so secrets are wiped on drop.
  - Host-delegated keys hold zero secret bytes in renderer memory—only `(key_id, algorithm)` metadata.
