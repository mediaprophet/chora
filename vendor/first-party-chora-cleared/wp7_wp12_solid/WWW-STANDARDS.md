<!-- Copyright (c) 2026 Timothy Charles Holborn | SPDX-License-Identifier: CC-BY-NC-ND-4.0 -->

# webizen-WWW-engine — WWW, Solid, and licence rings

**Date:** 2026-11-20  
**Status:** Clean-room protocol reference. CC-BY-NC-ND-4.0 (transitioning to Permissive Commons). Planning + first client modules.  
**Product:** webizen-WWW-engine (Servo-derived). Local tree `C:\github\chora`.  
**Not Chora.** Chora is QualiaDB's spatial commons canvas (Ring B).

## Why this engine exists

Tim Berners-Lee's WWW included a **read-write web**: a person can browse
*and* edit. Solid is that protocol family (LDP, WAC, WebID, Solid-OIDC).
This fork keeps Servo's HTML/CSS/JS engine and adds Solid as ordinary WWW
behaviour, so the Webizen Web Browser can speak the social web.

## Two hosts, one engine

The engine is **independent**. It must run without QualiaDB.

| Host | Who it is for | How identity and storage work |
|---|---|---|
| **Solid-native** | People on Solid who never install Qualia | WebID, WebID-TLS / Solid-OIDC, HTTP PUT/PATCH/POST to any pod |
| **Qualia-plugged** | Webizen product | Ring B host implements `SocialWebBackend` and embedder traits. Qualia vault / identifier fabric. Engine still speaks HTTP Solid when the page names a pod. |

`components/net/solid/backend.rs` is the seam. No Qualia types in this tree.

## Read-write web (the "edit button")

Solid Protocol writes are HTTP:

- `PUT` create/replace
- `PATCH` N3 / SPARQL-update
- `POST` into an LDP Basic Container (`Slug`, `Link: rel=type`)
- `DELETE`

`SolidWriteRequest` records that intent. Fetch already performs HTTP.
Chrome (Webizen Web Browser Qap) paints the edit UI in Ring B. The engine
supplies protocol, not Qualia widgets.

## WebID-TLS without constant pop-ups

`components/net/solid/webid_tls.rs` remembers the certificate **choice**
for the session (per origin, or session-wide). The embedder is asked at
most once until `forget`. rustls `ResolvesClientCert` is already on
`TlsConfiguration`; this session is the policy so mTLS does not pop a
picker on every request.

## W3C / Solid client work in this tree

Already from Servo: HTML, CSS, Fetch, WebIDL, WebCrypto, WebGPU, WebXR, TLS.

Landed this pass:

- LDP/Solid `Link` header discovery (`acl`, `type`, `inbox`, `storage`, `typeIndex`)
- RDF types on document `Accept` when `network_solid_content_negotiation` is true
  (default on; WPT turns it off)
- `SocialWebBackend` / `SolidNativeBackend`
- WebID-TLS session reuse

Later, still in this repo (generic, no Qualia):

- Wire `WebIdTlsSession` into `ResolvesClientCert`
- DPoP / Solid-OIDC client (alongside WebID-TLS)
- Turtle / JSON-LD as navigable documents
- WAC ACL fetch from `rel=acl`

Qualia-only (Ring B, stay there):

- `qualia-solid-bridge` personal pod and `export-solid`
- Binding a Qualia identifier to a WebID
- Vault as a Solid resource server

## Licence ring-fence (must hold)

See [`LICENSE-BOUNDARY.md`](../LICENSE-BOUNDARY.md).

| Ring | Work | Licence |
|---|---|---|
| A | Device OS | Upstream |
| B | Qualia, Webizen, Aether, Chora canvas, Synth, Poet | CC BY-NC-ND 4.0 now; **anti-slavery licence later** |
| C | **Clean-room browser engine** | **CC-BY-NC-ND-4.0** (transitioning to Permissive Commons) |

Clean-room browser modules are authored standalone under `CC-BY-NC-ND-4.0`
(transitioning to Permissive Commons), with zero dependency on external
`servo` crates or upstream Covered Software. See
`C:\github\webizenai\docs\planning\05-licence-ring-fence.md`.
