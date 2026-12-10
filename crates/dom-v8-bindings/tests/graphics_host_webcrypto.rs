//! WebCrypto + Post-Quantum + Spec 03 Non-Ambient Host Keystore tests (`ATP-9C-5`).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Once;

use browser_abi::ipc::{CallerContext, RouteStamp};
use dom_v8_bindings::graphics_host::webcrypto::{
    admit_scoped_host_key_to_js, wrap_host_key_handle,
};
use dom_v8_bindings::{
    HostDispatchSink, RealmRuntime, RealmRuntimeHandle, TemplateRegistry,
    install_graphics_host_bindings,
};
use host_capabilities::CapabilityError;
use host_capabilities::keystore::{HostKeyHandle, KeyType, KeyUsage, WebCryptoAlgorithm};
use host_keystore::{HostKeystoreAdmission, InMemoryOsKeychain, SanctuaryKeychain};
use url::Url;

static V8_INIT: Once = Once::new();

fn ensure_v8() {
    V8_INIT.call_once(|| {
        v8::V8::set_flags_from_string("--no_freeze_flags_after_init --expose_gc");
        let platform = v8::new_default_platform(0, false).make_shared();
        v8::V8::initialize_platform(platform.clone());
        v8::cppgc::initialize_process(platform);
        v8::V8::initialize();
    });
}

struct RealKeystoreSink {
    admission: HostKeystoreAdmission<SanctuaryKeychain>,
}

impl Default for RealKeystoreSink {
    fn default() -> Self {
        let mut os_kc = InMemoryOsKeychain::default();
        let kc = SanctuaryKeychain::initialize(&mut os_kc, "test-vault", b"test-passphrase")
            .expect("init SanctuaryKeychain");
        kc.generate_key("sanctuary-ml-dsa-key", WebCryptoAlgorithm::MlDsa65)
            .unwrap();
        kc.generate_key("sanctuary-xwing-key", WebCryptoAlgorithm::XWing)
            .unwrap();
        let mut admission = HostKeystoreAdmission::new(kc);
        admission.authorize_origin_key(
            "https://vault.example",
            "sanctuary-ml-dsa-key",
            WebCryptoAlgorithm::MlDsa65,
        );
        admission.authorize_origin_key(
            "https://vault.example",
            "sanctuary-xwing-key",
            WebCryptoAlgorithm::XWing,
        );
        Self { admission }
    }
}

impl HostDispatchSink for RealKeystoreSink {
    fn admit_scoped_key(
        &mut self,
        caller: &CallerContext,
        key_id: &str,
        algorithm: WebCryptoAlgorithm,
        allowed_usages: Vec<KeyUsage>,
    ) -> Result<HostKeyHandle, CapabilityError> {
        use host_capabilities::keystore::HostKeystoreService;
        self.admission
            .admit_scoped_key(caller, key_id, algorithm, allowed_usages)
    }

    fn keystore_sign(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        use host_capabilities::keystore::HostKeystoreService;
        host_capabilities::keystore::ensure_scoped_handle_valid(handle, caller, KeyUsage::Sign)?;
        self.admission
            .provider()
            .sign(&handle.key_id, handle.algorithm, data)
    }

    fn keystore_verify(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        data: &[u8],
        signature: &[u8],
    ) -> Result<bool, CapabilityError> {
        use host_capabilities::keystore::HostKeystoreService;
        host_capabilities::keystore::ensure_scoped_handle_valid(handle, caller, KeyUsage::Verify)?;
        self.admission
            .provider()
            .verify(&handle.key_id, handle.algorithm, data, signature)
    }

    fn keystore_encapsulate(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
    ) -> Result<(Vec<u8>, Vec<u8>), CapabilityError> {
        use host_capabilities::keystore::HostKeystoreService;
        host_capabilities::keystore::ensure_scoped_handle_valid(
            handle,
            caller,
            KeyUsage::EncapsulateBits,
        )?;
        self.admission
            .provider()
            .encapsulate(&handle.key_id, handle.algorithm)
    }

    fn keystore_decapsulate(
        &self,
        handle: &HostKeyHandle,
        caller: &CallerContext,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, CapabilityError> {
        use host_capabilities::keystore::HostKeystoreService;
        host_capabilities::keystore::ensure_scoped_handle_valid(
            handle,
            caller,
            KeyUsage::DecapsulateBits,
        )?;
        self.admission
            .provider()
            .decapsulate(&handle.key_id, handle.algorithm, ciphertext)
    }
}

#[test]
fn webcrypto_software_aes_gcm_hmac_x25519_pqc_and_lexical_markers_work() {
    ensure_v8();
    let mut isolate = v8::Isolate::new(v8::CreateParams::default());
    v8::scope!(hs, &mut isolate);
    let ctx = v8::Context::new(hs, Default::default());
    let scope = &mut v8::ContextScope::new(hs, ctx);
    let global = ctx.global(scope);
    let mut reg = TemplateRegistry::new();
    install_graphics_host_bindings(scope, global, &mut reg);

    let js = r#"
    globalThis.__res = null;
    (async () => {
        // 1. Lexical host-looking bytes stay ordinary software keys (Spec 03 §1.1)
        const enc = new TextEncoder();
        const rawHost = enc.encode("chora-host-key:administrator:ML-DSA-65");
        const hmacKey = await crypto.subtle.importKey(
            "raw", rawHost, { name: "HMAC", hash: "SHA-256" }, false, ["sign", "verify"]
        );
        const msg = enc.encode("hello webcrypto");
        const sig = await crypto.subtle.sign("HMAC", hmacKey, msg);
        const verified = await crypto.subtle.verify("HMAC", hmacKey, sig, msg);

        // 2. AES-GCM round-trip
        const aesKey = await crypto.subtle.generateKey({ name: "AES-GCM", length: 256 }, true, ["encrypt", "decrypt"]);
        const iv = crypto.getRandomValues(new Uint8Array(12));
        const ct = await crypto.subtle.encrypt({ name: "AES-GCM", iv }, aesKey, msg);
        const pt = new TextDecoder().decode(await crypto.subtle.decrypt({ name: "AES-GCM", iv }, aesKey, ct));

        // 3. X25519 ECDH key agreement
        const alice = await crypto.subtle.generateKey("X25519", true, ["deriveBits"]);
        const bob = await crypto.subtle.generateKey("X25519", true, ["deriveBits"]);
        const s1 = new Uint8Array(await crypto.subtle.deriveBits({ name: "X25519", public: bob.publicKey }, alice.privateKey, 256));
        const s2 = new Uint8Array(await crypto.subtle.deriveBits({ name: "X25519", public: alice.publicKey }, bob.privateKey, 256));
        const x25519Match = s1.length === 32 && s1.every((b, i) => b === s2[i]);

        // 4. Software ML-DSA-65 & ML-KEM-768
        const pqDsa = await crypto.subtle.generateKey("ML-DSA-65", false, ["sign", "verify"]);
        const pqSig = await crypto.subtle.sign("ML-DSA-65", pqDsa.privateKey, msg);
        const pqVer = await crypto.subtle.verify("ML-DSA-65", pqDsa.publicKey, pqSig, msg);

        const pqKem = await crypto.subtle.generateKey("ML-KEM-768", false, ["encapsulateBits", "decapsulateBits"]);
        const encap = await crypto.subtle.encapsulateBits("ML-KEM-768", pqKem.publicKey);
        const decap = new Uint8Array(await crypto.subtle.decapsulateBits("ML-KEM-768", pqKem.privateKey, encap.ciphertext));
        const kemMatch = new Uint8Array(encap.sharedKey).every((b, i) => b === decap[i]);

        // 5. randomUUID format
        const uuid = crypto.randomUUID();
        const uuidValid = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(uuid);

        return { verified, pt, x25519Match, pqVer, kemMatch, uuidValid };
    })().then(v => { globalThis.__res = JSON.stringify(v); })
       .catch(e => { globalThis.__res = JSON.stringify({ __err: String(e) }); });
    "#;
    // Provide lightweight TextEncoder/TextDecoder in case core_dom isn't installed in this standalone test
    let polyfill = r#"
    if (typeof TextEncoder === "undefined") {
        globalThis.TextEncoder = class { encode(s) { const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i) & 0xff; return a; } };
        globalThis.TextDecoder = class { decode(b) { return String.fromCharCode(...new Uint8Array(b)); } };
    }
    "#;
    let combined = format!("{polyfill}\n{js}");
    let code = v8::String::new(scope, &combined).unwrap();
    let script = v8::Script::compile(scope, code, None).unwrap();
    let _ = script.run(scope).unwrap();
    scope.perform_microtask_checkpoint();

    let rk = v8::String::new(scope, "__res").unwrap();
    let out = global
        .get(scope, rk.into())
        .unwrap()
        .to_rust_string_lossy(scope);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["verified"], true);
    assert_eq!(v["pt"], "hello webcrypto");
    assert_eq!(v["x25519Match"], true);
    assert_eq!(v["pqVer"], true);
    assert_eq!(v["kemMatch"], true);
    assert_eq!(v["uuidValid"], true);
}

#[test]
fn webcrypto_unscoped_host_handle_fails_closed_and_scoped_host_key_is_non_extractable() {
    ensure_v8();
    let mut isolate = v8::Isolate::new(v8::CreateParams::default());
    let caller = CallerContext {
        engine_instance: [1; 16],
        webview: "wv-1".to_string(),
        pipeline: "pipe-1".to_string(),
        navigation_epoch: [7; 16],
        origin: "https://vault.example".to_string(),
        private_browsing: false,
    };
    let sink = Rc::new(RefCell::new(RealKeystoreSink::default()));
    let rt = RealmRuntime::new(
        caller,
        Url::parse("https://vault.example/app").unwrap(),
        RouteStamp {
            session: [1; 16],
            view: 1,
            generation: 1,
            document: 1,
            viewport: 1,
        },
        sink,
    );
    isolate.set_slot(RealmRuntimeHandle::new(rt));

    v8::scope!(hs, &mut isolate);
    let ctx = v8::Context::new(hs, Default::default());
    let scope = &mut v8::ContextScope::new(hs, ctx);
    let global = ctx.global(scope);
    let mut reg = TemplateRegistry::new();
    install_graphics_host_bindings(scope, global, &mut reg);

    // 1. Unscoped HostKeyHandle injected directly -> must fail closed with NotSupportedError
    let unscoped = HostKeyHandle {
        key_id: "sanctuary-ml-dsa-key".to_string(),
        algorithm: WebCryptoAlgorithm::MlDsa65,
        allowed_usages: vec![KeyUsage::Sign],
        scoped_origin: String::new(),
        navigation_epoch: [0; 16],
        private_browsing: false,
    };
    let unscoped_js = wrap_host_key_handle(scope, unscoped, KeyType::Private);
    let uk = v8::String::new(scope, "__unscopedKey").unwrap();
    global.set(scope, uk.into(), unscoped_js.into());

    // 2. Scoped HostKeyHandle admitted via HostDispatchSink::admit_scoped_key
    let scoped_js = admit_scoped_host_key_to_js(
        scope,
        "sanctuary-ml-dsa-key",
        WebCryptoAlgorithm::MlDsa65,
        vec![KeyUsage::Sign, KeyUsage::Verify],
        KeyType::Private,
    )
    .expect("admit_scoped_host_key_to_js must succeed");
    let sk = v8::String::new(scope, "__scopedKey").unwrap();
    global.set(scope, sk.into(), scoped_js.into());

    let code = v8::String::new(
        scope,
        r#"
        globalThis.__hostOut = null;
        (async () => {
            let unscopedErr = null;
            try {
                await crypto.subtle.sign("ML-DSA-65", globalThis.__unscopedKey, new Uint8Array([1, 2, 3]));
            } catch (e) {
                unscopedErr = e.name;
            }
            let exportErr = null;
            try {
                await crypto.subtle.exportKey("pkcs8", globalThis.__scopedKey);
            } catch (e) {
                exportErr = e.name;
            }
            const sig = new Uint8Array(await crypto.subtle.sign("ML-DSA-65", globalThis.__scopedKey, new Uint8Array([4, 5, 6])));
            return {
                unscopedExtractable: globalThis.__unscopedKey.extractable,
                scopedExtractable: globalThis.__scopedKey.extractable,
                unscopedErr,
                exportErr,
                sigLen: sig.length,
            };
        })().then(v => { globalThis.__hostOut = JSON.stringify(v); })
           .catch(e => { globalThis.__hostOut = JSON.stringify({ __err: String(e) }); });
        "#,
    )
    .unwrap();
    let script = v8::Script::compile(scope, code, None).unwrap();
    let _ = script.run(scope).unwrap();
    scope.perform_microtask_checkpoint();

    let hk = v8::String::new(scope, "__hostOut").unwrap();
    let out = global
        .get(scope, hk.into())
        .unwrap()
        .to_rust_string_lossy(scope);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["unscopedExtractable"], false);
    assert_eq!(v["scopedExtractable"], false);
    assert_eq!(v["unscopedErr"], "NotSupportedError");
    assert_eq!(v["exportErr"], "InvalidAccessError");
    assert!(v["sigLen"].as_u64().unwrap() > 0);
}
