# Supply-Chain Verification (`cargo-vet`)

This directory stores `cargo-vet` configuration (`config.toml`), local audits (`audits.toml`), and imported audit locks (`imports.lock`) for `clean-room-browser`.

## Upstream Imports
- `google`: `https://raw.githubusercontent.com/google/supply-chain/main/audits.toml`
- `mozilla`: `https://raw.githubusercontent.com/mozilla/supply-chain/main/audits.toml`

## Staged Policies for Incoming FFI Crates

`cargo vet --locked` rejects `[policy.*]` stanzas for crates not yet present in `Cargo.lock`. Enable the following stanzas as their corresponding crates enter the workspace lockfile:

### `v8` (active in `config.toml` for `webidl-codegen` integration / `WP-9`)
```toml
[policy."v8:158.1.0"]
criteria = "safe-to-deploy"
notes = "Prebuilt crates.io v8 158.1.0; FFI boundary isolated to js-v8-host and dom-v8-bindings"
```

### `aws-lc-sys` (`WP-7` / `WP-8`)
```toml
[policy.aws-lc-sys]
criteria = "safe-to-deploy"
notes = "PQ TLS 1.3 + WebCrypto provider; gated with cargo-deny clarify + cargo-vet"
```
