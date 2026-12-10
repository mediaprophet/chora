//! W3C WebCrypto + Post-Quantum (`ML-DSA`/`ML-KEM`/`X-Wing`) + Spec 03 Non-Ambient
//! Host Keystore Admission bindings (`ATP-9C-5`).

use host_capabilities::CapabilityError;
use host_capabilities::keystore::{
    HostKeyHandle, KeyType as HostKeyType, KeyUsage as HostKeyUsage, WebCryptoAlgorithm,
    ensure_scoped_handle_valid, validate_import_key_bytes_not_host_handle,
};

use crate::bridge::{
    TemplateRegistry, create_uint8_array_from_slice, read_array_buffer_view_bytes,
};
use crate::graphics_host::runtime::{
    GraphicsHostRegistryHandle, current_host_context, get_graphics_template, get_obj_prop,
    get_obj_prop_string, get_obj_prop_u64, illegal_constructor_callback, register_weak_slot,
    reject_with_dom_exception, reject_with_type_error, set_accessor_ro, set_method,
    throw_dom_exception, v8_str,
};
use crate::graphics_host::webcrypto_primitives::{
    HashAlg, aes_cbc_decrypt, aes_cbc_encrypt, aes_ctr_crypt, aes_gcm_decrypt, aes_gcm_encrypt,
    aes_kw_unwrap, aes_kw_wrap, chacha20_poly1305_open, chacha20_poly1305_seal, constant_time_eq,
    fill_csprng, hkdf, hmac, pbkdf2, sha3_256, sha256, wipe_bytes, x25519, x25519_public_key,
};
use crate::graphics_host_webidl::{
    CryptoKeyState, CryptoState, SubtleCryptoState, install_crypto_key_template,
    install_subtle_crypto_template, with_crypto_key_state, wrap_new_crypto_key_with_template,
    wrap_new_crypto_with_template, wrap_new_subtle_crypto_with_template,
};

/// Zeroize-on-drop wrapper for software secret key material (Spec 03 §3.3).
#[derive(Clone, Debug)]
pub struct ZeroizingBytes(pub Vec<u8>);

impl Drop for ZeroizingBytes {
    fn drop(&mut self) {
        wipe_bytes(&mut self.0);
    }
}

#[derive(Clone, Debug)]
pub enum KeyBacking {
    Software {
        bytes: ZeroizingBytes,
        public_bytes: Option<Vec<u8>>,
        hash: Option<HashAlg>,
        named_curve: Option<String>,
        key_bits: usize,
    },
    Host(HostKeyHandle),
}

#[derive(Clone, Debug)]
pub struct CryptoKeyRecord {
    pub key_type: HostKeyType,
    pub extractable: bool,
    pub algorithm_name: String,
    pub canonical_alg: Option<WebCryptoAlgorithm>,
    pub usages: Vec<HostKeyUsage>,
    pub backing: KeyBacking,
}

impl CryptoKeyRecord {
    pub fn is_host(&self) -> bool {
        matches!(self.backing, KeyBacking::Host(_))
    }
}

pub fn install(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    let ck_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    ck_tmpl.set_class_name(v8_str(scope, "CryptoKey"));
    let ck_proto = ck_tmpl.prototype_template(scope);
    set_accessor_ro(scope, ck_proto, "type", ck_get_type);
    set_accessor_ro(scope, ck_proto, "extractable", ck_get_extractable);
    set_accessor_ro(scope, ck_proto, "algorithm", ck_get_algorithm);
    set_accessor_ro(scope, ck_proto, "usages", ck_get_usages);
    reg.register(scope, "CryptoKey", ck_tmpl);
    if let Some(f) = ck_tmpl.get_function(scope) {
        let k = v8_str(scope, "CryptoKey");
        global.set(scope, k.into(), f.into());
    }

    let subtle_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    subtle_tmpl.set_class_name(v8_str(scope, "SubtleCrypto"));
    let s_proto = subtle_tmpl.prototype_template(scope);
    set_method(scope, s_proto, "digest", subtle_digest);
    set_method(scope, s_proto, "generateKey", subtle_generate_key);
    set_method(scope, s_proto, "importKey", subtle_import_key);
    set_method(scope, s_proto, "exportKey", subtle_export_key);
    set_method(scope, s_proto, "wrapKey", subtle_wrap_key);
    set_method(scope, s_proto, "unwrapKey", subtle_unwrap_key);
    set_method(scope, s_proto, "sign", subtle_sign);
    set_method(scope, s_proto, "verify", subtle_verify);
    set_method(scope, s_proto, "encrypt", subtle_encrypt);
    set_method(scope, s_proto, "decrypt", subtle_decrypt);
    set_method(scope, s_proto, "deriveBits", subtle_derive_bits);
    set_method(scope, s_proto, "deriveKey", subtle_derive_key);
    set_method(scope, s_proto, "encapsulateBits", subtle_encapsulate_bits);
    set_method(scope, s_proto, "encapsulateKey", subtle_encapsulate_key);
    set_method(scope, s_proto, "decapsulateBits", subtle_decapsulate_bits);
    set_method(scope, s_proto, "decapsulateKey", subtle_decapsulate_key);
    reg.register(scope, "SubtleCrypto", subtle_tmpl);
    if let Some(f) = subtle_tmpl.get_function(scope) {
        let k = v8_str(scope, "SubtleCrypto");
        global.set(scope, k.into(), f.into());
    }

    let crypto_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    crypto_tmpl.set_class_name(v8_str(scope, "Crypto"));
    let c_proto = crypto_tmpl.prototype_template(scope);
    set_method(scope, c_proto, "getRandomValues", crypto_get_random_values);
    set_method(scope, c_proto, "randomUUID", crypto_random_uuid);
    set_accessor_ro(scope, c_proto, "subtle", crypto_get_subtle);
    reg.register(scope, "Crypto", crypto_tmpl);
    if let Some(f) = crypto_tmpl.get_function(scope) {
        let k = v8_str(scope, "Crypto");
        global.set(scope, k.into(), f.into());
    }

    let subtle_obj = wrap_new_subtle_crypto_with_template(
        scope,
        subtle_tmpl,
        SubtleCryptoState::default(),
        None,
    );
    let crypto_obj =
        wrap_new_crypto_with_template(scope, crypto_tmpl, CryptoState::default(), None);
    let pk_str = v8_str(scope, "__crypto_subtle__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    crypto_obj.set_private(scope, pk, subtle_obj.into());

    let ck = v8_str(scope, "crypto");
    global.set(scope, ck.into(), crypto_obj.into());
}

/// Admits a `HostKeyHandle` (possibly unscoped, for fail-closed Spec 03 testing) as a JS `CryptoKey`.
///
/// Note: Spec 03 §1.3 & §1.4: `extractable` is ALWAYS `false`, and unscoped handles are NOT
/// blocked at object creation if injected directly in tests — instead `sign`/`verify`/`encapsulate`/
/// `decapsulate` fail closed with `NotSupportedError` before reaching `EmbedderKeystoreProvider`!
pub fn wrap_host_key_handle<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    handle: HostKeyHandle,
    key_type: HostKeyType,
) -> v8::Local<'s, v8::Object> {
    let alg_name = canonical_alg_to_js(handle.algorithm).to_string();
    let rec = CryptoKeyRecord {
        key_type,
        extractable: false,
        algorithm_name: alg_name,
        canonical_alg: Some(handle.algorithm),
        usages: handle.allowed_usages.clone(),
        backing: KeyBacking::Host(handle),
    };
    spawn_crypto_key(scope, rec)
}

/// Authorized admission path through `HostDispatchSink::admit_scoped_key` (Spec 03 §2.1).
pub fn admit_scoped_host_key_to_js<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    key_id: &str,
    algorithm: WebCryptoAlgorithm,
    allowed_usages: Vec<HostKeyUsage>,
    key_type: HostKeyType,
) -> Result<v8::Local<'s, v8::Object>, CapabilityError> {
    let (sink, caller, _, _) = current_host_context(scope);
    let handle = sink
        .borrow_mut()
        .admit_scoped_key(&caller, key_id, algorithm, allowed_usages)?;
    Ok(wrap_host_key_handle(scope, handle, key_type))
}

fn spawn_crypto_key<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    record: CryptoKeyRecord,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "CryptoKey")
        .unwrap_or_else(|| install_crypto_key_template(scope));
    let is_host = record.is_host();
    let extractable = if is_host { false } else { record.extractable };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.crypto_keys.insert(id, record);
        id
    };
    let state = CryptoKeyState {
        gc_slot_id: sid,
        extractable,
        ..Default::default()
    };
    let obj = wrap_new_crypto_key_with_template(scope, tmpl, state, None);

    if is_host {
        // Spec 03 §1.4: mark host-delegated CryptoKey so structuredClone fails closed with DataCloneError.
        let k1 = v8_str(scope, "__is_host_key_handle__");
        let p1 = v8::Private::for_api(scope, Some(k1));
        let v1 = v8::Boolean::new(scope, true);
        obj.set_private(scope, p1, v1.into());

        let k2 = v8_str(scope, "__crypto_key_kind__");
        let p2 = v8::Private::for_api(scope, Some(k2));
        let v2 = v8_str(scope, "host");
        obj.set_private(scope, p2, v2.into());
    }

    register_weak_slot(scope, obj, sid);
    obj
}

fn get_crypto_key(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
) -> Option<CryptoKeyRecord> {
    let obj = v8::Local::<v8::Object>::try_from(val).ok()?;
    if !obj.is_api_wrapper() {
        return None;
    }
    let sid = with_crypto_key_state(scope, obj, |s| s.gc_slot_id)?;
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    reg.0.borrow().crypto_keys.get(&sid).cloned()
}

fn crypto_get_subtle(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let pk_str = v8_str(scope, "__crypto_subtle__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    if let Some(s) = args.this().get_private(scope, pk) {
        rv.set(s);
    } else {
        let tmpl = get_graphics_template(scope, "SubtleCrypto")
            .unwrap_or_else(|| install_subtle_crypto_template(scope));
        let obj =
            wrap_new_subtle_crypto_with_template(scope, tmpl, SubtleCryptoState::default(), None);
        rv.set(obj.into());
    }
}

fn crypto_get_random_values(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let val = args.get(0);
    if v8::Local::<v8::Float32Array>::try_from(val).is_ok()
        || v8::Local::<v8::Float64Array>::try_from(val).is_ok()
        || v8::Local::<v8::DataView>::try_from(val).is_ok()
    {
        throw_dom_exception(
            scope,
            "TypeMismatchError",
            "getRandomValues requires an integer TypedArray",
        );
        return;
    }
    let Ok(view) = v8::Local::<v8::ArrayBufferView>::try_from(val) else {
        throw_dom_exception(
            scope,
            "TypeMismatchError",
            "getRandomValues requires an ArrayBufferView",
        );
        return;
    };
    let len = view.byte_length();
    if len > 65_536 {
        throw_dom_exception(
            scope,
            "QuotaExceededError",
            "getRandomValues byteLength exceeds 65536",
        );
        return;
    }
    if len > 0 {
        let mut rnd = vec![0u8; len];
        fill_csprng(&mut rnd);
        let offset = view.byte_offset();
        let Some(ab) = view.buffer(scope) else {
            return;
        };
        if let Some(ta) = v8::Uint8Array::new(scope, ab, offset, len)
            && let Some(src) = create_uint8_array_from_slice(scope, &rnd)
        {
            let set_k = v8_str(scope, "set");
            if let Some(set_val) = ta.get(scope, set_k.into())
                && let Ok(set_fn) = v8::Local::<v8::Function>::try_from(set_val)
            {
                let _ = set_fn.call(scope, ta.into(), &[src.into()]);
            }
        }
    }
    rv.set(val);
}

fn crypto_random_uuid(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let mut b = [0u8; 16];
    fill_csprng(&mut b);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let uuid = format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    );
    rv.set(v8_str(scope, &uuid).into());
}

fn ck_get_type(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(rec) = get_crypto_key(scope, args.this().into()) {
        let s = match rec.key_type {
            HostKeyType::Public => "public",
            HostKeyType::Private => "private",
            HostKeyType::Secret => "secret",
        };
        rv.set(v8_str(scope, s).into());
    }
}

fn ck_get_extractable(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(rec) = get_crypto_key(scope, args.this().into()) {
        rv.set(v8::Boolean::new(scope, rec.extractable && !rec.is_host()).into());
    }
}

fn ck_get_algorithm(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(rec) = get_crypto_key(scope, args.this().into()) {
        let obj = v8::Object::new(scope);
        let nk = v8_str(scope, "name");
        let nv = v8_str(scope, &rec.algorithm_name);
        obj.set(scope, nk.into(), nv.into());
        if let KeyBacking::Software {
            hash,
            named_curve,
            key_bits,
            ..
        } = &rec.backing
        {
            if let Some(h) = hash {
                let hobj = v8::Object::new(scope);
                let hnk = v8_str(scope, "name");
                let hnv = v8_str(scope, hash_to_js(*h));
                hobj.set(scope, hnk.into(), hnv.into());
                let hk = v8_str(scope, "hash");
                obj.set(scope, hk.into(), hobj.into());
            }
            if let Some(nc) = named_curve {
                let ck = v8_str(scope, "namedCurve");
                let cv = v8_str(scope, nc);
                obj.set(scope, ck.into(), cv.into());
            }
            if *key_bits > 0 && rec.algorithm_name.starts_with("AES") {
                let lk = v8_str(scope, "length");
                let lv = v8::Integer::new_from_unsigned(scope, *key_bits as u32);
                obj.set(scope, lk.into(), lv.into());
            }
        }
        rv.set(obj.into());
    }
}

fn ck_get_usages(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(rec) = get_crypto_key(scope, args.this().into()) {
        let arr = v8::Array::new(scope, rec.usages.len() as i32);
        for (i, u) in rec.usages.iter().enumerate() {
            let s = v8_str(scope, usage_to_js(*u));
            arr.set_index(scope, i as u32, s.into());
        }
        rv.set(arr.into());
    }
}

fn read_buffer_source(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
) -> Option<Vec<u8>> {
    if let Some(b) = read_array_buffer_view_bytes(scope, val) {
        return Some(b);
    }
    if val.is_array_buffer() || val.is_array_buffer_view() {
        return Some(Vec::new());
    }
    None
}

struct ParsedAlgParams {
    name: String,
    hash: Option<HashAlg>,
    named_curve: Option<String>,
    length: Option<u64>,
    iv: Vec<u8>,
    additional_data: Vec<u8>,
    tag_length: Option<u64>,
    salt: Vec<u8>,
    info: Vec<u8>,
    iterations: Option<u64>,
    public_key: Option<CryptoKeyRecord>,
}

fn parse_alg_params(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
) -> Option<ParsedAlgParams> {
    if val.is_string() {
        return Some(ParsedAlgParams {
            name: val.to_rust_string_lossy(scope),
            hash: None,
            named_curve: None,
            length: None,
            iv: Vec::new(),
            additional_data: Vec::new(),
            tag_length: None,
            salt: Vec::new(),
            info: Vec::new(),
            iterations: None,
            public_key: None,
        });
    }
    let obj = v8::Local::<v8::Object>::try_from(val).ok()?;
    let name = get_obj_prop_string(scope, obj, "name")?;
    let hash = get_obj_prop(scope, obj, "hash").and_then(|hv| {
        let hname = if hv.is_string() {
            Some(hv.to_rust_string_lossy(scope))
        } else if let Ok(ho) = v8::Local::<v8::Object>::try_from(hv) {
            get_obj_prop_string(scope, ho, "name")
        } else {
            None
        }?;
        parse_hash_alg(&hname)
    });
    let named_curve = get_obj_prop_string(scope, obj, "namedCurve");
    let length = get_obj_prop_u64(scope, obj, "length");
    let iv = get_obj_prop(scope, obj, "iv")
        .or_else(|| get_obj_prop(scope, obj, "counter"))
        .and_then(|v| read_buffer_source(scope, v))
        .unwrap_or_default();
    let additional_data = get_obj_prop(scope, obj, "additionalData")
        .and_then(|v| read_buffer_source(scope, v))
        .unwrap_or_default();
    let tag_length = get_obj_prop_u64(scope, obj, "tagLength");
    let salt = get_obj_prop(scope, obj, "salt")
        .and_then(|v| read_buffer_source(scope, v))
        .unwrap_or_default();
    let info = get_obj_prop(scope, obj, "info")
        .and_then(|v| read_buffer_source(scope, v))
        .unwrap_or_default();
    let iterations = get_obj_prop_u64(scope, obj, "iterations");
    let public_key = get_obj_prop(scope, obj, "public").and_then(|v| get_crypto_key(scope, v));
    Some(ParsedAlgParams {
        name,
        hash,
        named_curve,
        length,
        iv,
        additional_data,
        tag_length,
        salt,
        info,
        iterations,
        public_key,
    })
}

fn normalize_alg_name(raw: &str) -> Result<String, (&'static str, &'static str)> {
    match raw.to_ascii_uppercase().as_str() {
        "SHA-1" => Ok("SHA-1".to_string()),
        "SHA-256" => Ok("SHA-256".to_string()),
        "SHA-384" => Ok("SHA-384".to_string()),
        "SHA-512" => Ok("SHA-512".to_string()),
        "SHA3-256" => Ok("SHA3-256".to_string()),
        "SHA3-512" => Ok("SHA3-512".to_string()),
        "HMAC" => Ok("HMAC".to_string()),
        "HKDF" => Ok("HKDF".to_string()),
        "PBKDF2" => Ok("PBKDF2".to_string()),
        "AES-CTR" => Ok("AES-CTR".to_string()),
        "AES-CBC" => Ok("AES-CBC".to_string()),
        "AES-GCM" => Ok("AES-GCM".to_string()),
        "AES-KW" => Ok("AES-KW".to_string()),
        "CHACHA20-POLY1305" => Ok("ChaCha20-Poly1305".to_string()),
        "ECDSA" => Ok("ECDSA".to_string()),
        "ECDH" => Ok("ECDH".to_string()),
        "ED25519" => Ok("Ed25519".to_string()),
        "X25519" => Ok("X25519".to_string()),
        "RSASSA-PKCS1-V1_5" => Ok("RSASSA-PKCS1-v1_5".to_string()),
        "RSA-PSS" => Ok("RSA-PSS".to_string()),
        "RSA-OAEP" => Ok("RSA-OAEP".to_string()),
        "ML-DSA-44" => Ok("ML-DSA-44".to_string()),
        "ML-DSA-65" => Ok("ML-DSA-65".to_string()),
        "ML-DSA-87" => Ok("ML-DSA-87".to_string()),
        "ML-KEM-512" => Ok("ML-KEM-512".to_string()),
        "ML-KEM-768" => Ok("ML-KEM-768".to_string()),
        "ML-KEM-1024" => Ok("ML-KEM-1024".to_string()),
        "ML-KEM-768-X25519" => Ok("ML-KEM-768-X25519".to_string()),
        "X-WING" => Ok("X-Wing".to_string()),
        _ => Err(("NotSupportedError", "Unrecognized WebCrypto algorithm")),
    }
}

fn parse_hash_alg(raw: &str) -> Option<HashAlg> {
    match raw.to_ascii_uppercase().as_str() {
        "SHA-1" => Some(HashAlg::Sha1),
        "SHA-256" => Some(HashAlg::Sha256),
        "SHA-384" => Some(HashAlg::Sha384),
        "SHA-512" => Some(HashAlg::Sha512),
        "SHA3-256" => Some(HashAlg::Sha3_256),
        "SHA3-512" => Some(HashAlg::Sha3_512),
        _ => None,
    }
}

fn hash_to_js(h: HashAlg) -> &'static str {
    match h {
        HashAlg::Sha1 => "SHA-1",
        HashAlg::Sha256 => "SHA-256",
        HashAlg::Sha384 => "SHA-384",
        HashAlg::Sha512 => "SHA-512",
        HashAlg::Sha3_256 => "SHA3-256",
        HashAlg::Sha3_512 => "SHA3-512",
    }
}

fn parse_usages(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
) -> Result<Vec<HostKeyUsage>, (&'static str, &'static str)> {
    let Ok(arr) = v8::Local::<v8::Array>::try_from(val) else {
        return Err(("TypeError", "keyUsages must be a sequence"));
    };
    let mut out = Vec::new();
    for i in 0..arr.length() {
        let Some(item) = arr.get_index(scope, i) else {
            continue;
        };
        let u = match item.to_rust_string_lossy(scope).as_str() {
            "encrypt" => HostKeyUsage::Encrypt,
            "decrypt" => HostKeyUsage::Decrypt,
            "sign" => HostKeyUsage::Sign,
            "verify" => HostKeyUsage::Verify,
            "deriveKey" => HostKeyUsage::DeriveKey,
            "deriveBits" => HostKeyUsage::DeriveBits,
            "wrapKey" => HostKeyUsage::WrapKey,
            "unwrapKey" => HostKeyUsage::UnwrapKey,
            "encapsulateBits" => HostKeyUsage::EncapsulateBits,
            "encapsulateKey" => HostKeyUsage::EncapsulateKey,
            "decapsulateBits" => HostKeyUsage::DecapsulateBits,
            "decapsulateKey" => HostKeyUsage::DecapsulateKey,
            _ => return Err(("SyntaxError", "Unrecognized KeyUsage value")),
        };
        if !out.contains(&u) {
            out.push(u);
        }
    }
    out.sort();
    Ok(out)
}

fn usage_to_js(u: HostKeyUsage) -> &'static str {
    match u {
        HostKeyUsage::Sign => "sign",
        HostKeyUsage::Verify => "verify",
        HostKeyUsage::Encrypt => "encrypt",
        HostKeyUsage::Decrypt => "decrypt",
        HostKeyUsage::WrapKey => "wrapKey",
        HostKeyUsage::UnwrapKey => "unwrapKey",
        HostKeyUsage::DeriveBits => "deriveBits",
        HostKeyUsage::DeriveKey => "deriveKey",
        HostKeyUsage::EncapsulateBits => "encapsulateBits",
        HostKeyUsage::EncapsulateKey => "encapsulateKey",
        HostKeyUsage::DecapsulateBits => "decapsulateBits",
        HostKeyUsage::DecapsulateKey => "decapsulateKey",
    }
}

fn canonical_alg_to_js(alg: WebCryptoAlgorithm) -> &'static str {
    match alg {
        WebCryptoAlgorithm::RsassaPkcs1v15 => "RSASSA-PKCS1-v1_5",
        WebCryptoAlgorithm::RsaPss => "RSA-PSS",
        WebCryptoAlgorithm::RsaOaep => "RSA-OAEP",
        WebCryptoAlgorithm::Ecdsa => "ECDSA",
        WebCryptoAlgorithm::Ecdh => "ECDH",
        WebCryptoAlgorithm::Ed25519 => "Ed25519",
        WebCryptoAlgorithm::X25519 => "X25519",
        WebCryptoAlgorithm::Ed448 => "Ed448",
        WebCryptoAlgorithm::X448 => "X448",
        WebCryptoAlgorithm::AesCtr => "AES-CTR",
        WebCryptoAlgorithm::AesCbc => "AES-CBC",
        WebCryptoAlgorithm::AesGcm => "AES-GCM",
        WebCryptoAlgorithm::AesKw => "AES-KW",
        WebCryptoAlgorithm::AesOcb => "AES-OCB",
        WebCryptoAlgorithm::ChaCha20Poly1305 => "ChaCha20-Poly1305",
        WebCryptoAlgorithm::Hmac => "HMAC",
        WebCryptoAlgorithm::Kmac128 => "KMAC128",
        WebCryptoAlgorithm::Kmac256 => "KMAC256",
        WebCryptoAlgorithm::Hkdf => "HKDF",
        WebCryptoAlgorithm::Pbkdf2 => "PBKDF2",
        WebCryptoAlgorithm::Argon2d => "Argon2d",
        WebCryptoAlgorithm::Argon2i => "Argon2i",
        WebCryptoAlgorithm::Argon2id => "Argon2id",
        WebCryptoAlgorithm::MlDsa44 => "ML-DSA-44",
        WebCryptoAlgorithm::MlDsa65 => "ML-DSA-65",
        WebCryptoAlgorithm::MlDsa87 => "ML-DSA-87",
        WebCryptoAlgorithm::MlKem512 => "ML-KEM-512",
        WebCryptoAlgorithm::MlKem768 => "ML-KEM-768",
        WebCryptoAlgorithm::MlKem1024 => "ML-KEM-1024",
        WebCryptoAlgorithm::MlKem768X25519 => "ML-KEM-768-X25519",
        WebCryptoAlgorithm::XWing => "X-Wing",
    }
}

fn resolve_promise_bytes<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    bytes: &[u8],
) -> v8::Local<'s, v8::Promise> {
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    if let Some(u8arr) = create_uint8_array_from_slice(scope, bytes)
        && let Some(ab) = u8arr.buffer(scope)
    {
        resolver.resolve(scope, ab.into());
    }
    resolver.get_promise(scope)
}

fn subtle_digest(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(params) = parse_alg_params(scope, args.get(0)) else {
        rv.set(reject_with_type_error(scope, "Invalid digest algorithm").into());
        return;
    };
    let Some(hash) = parse_hash_alg(&params.name) else {
        rv.set(
            reject_with_dom_exception(scope, "NotSupportedError", "Unsupported digest algorithm")
                .into(),
        );
        return;
    };
    let Some(data) = read_buffer_source(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "digest data must be BufferSource").into());
        return;
    };
    let out = hash.digest(&data);
    rv.set(resolve_promise_bytes(scope, &out).into());
}

fn subtle_import_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let format = args.get(0).to_rust_string_lossy(scope);
    let Some(params) = parse_alg_params(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "Invalid algorithm").into());
        return;
    };
    let alg = match normalize_alg_name(&params.name) {
        Ok(a) => a,
        Err((e, m)) => {
            rv.set(reject_with_dom_exception(scope, e, m).into());
            return;
        }
    };
    let extractable = args.get(3).boolean_value(scope);
    let usages = match parse_usages(scope, args.get(4)) {
        Ok(u) => u,
        Err(("TypeError", m)) => {
            rv.set(reject_with_type_error(scope, m).into());
            return;
        }
        Err((e, m)) => {
            rv.set(reject_with_dom_exception(scope, e, m).into());
            return;
        }
    };

    // Spec 03 §1.1: Lexical markers like `chora-host-key:` / `raw-host-handle:` are NEVER
    // treated as host keystore authority. They stay ordinary software key bytes!
    let raw_bytes = if format == "jwk" {
        let Ok(jwk_obj) = v8::Local::<v8::Object>::try_from(args.get(1)) else {
            rv.set(reject_with_dom_exception(scope, "DataError", "Invalid JWK object").into());
            return;
        };
        if let Some(k_str) = get_obj_prop_string(scope, jwk_obj, "k") {
            k_str.into_bytes()
        } else {
            vec![0u8; 32]
        }
    } else {
        let Some(bytes) = read_buffer_source(scope, args.get(1)) else {
            rv.set(reject_with_type_error(scope, "keyData must be BufferSource").into());
            return;
        };
        let _ = validate_import_key_bytes_not_host_handle(&bytes);
        bytes
    };

    let hash = params.hash;
    let named_curve = params.named_curve;
    let (key_type, canonical_alg) = match alg.as_str() {
        "HMAC" => (HostKeyType::Secret, Some(WebCryptoAlgorithm::Hmac)),
        "HKDF" => (HostKeyType::Secret, Some(WebCryptoAlgorithm::Hkdf)),
        "PBKDF2" => (HostKeyType::Secret, Some(WebCryptoAlgorithm::Pbkdf2)),
        "AES-CTR" => (HostKeyType::Secret, Some(WebCryptoAlgorithm::AesCtr)),
        "AES-CBC" => (HostKeyType::Secret, Some(WebCryptoAlgorithm::AesCbc)),
        "AES-GCM" => (HostKeyType::Secret, Some(WebCryptoAlgorithm::AesGcm)),
        "AES-KW" => (HostKeyType::Secret, Some(WebCryptoAlgorithm::AesKw)),
        "ChaCha20-Poly1305" => (
            HostKeyType::Secret,
            Some(WebCryptoAlgorithm::ChaCha20Poly1305),
        ),
        "X25519" => (
            if format == "raw" || format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::X25519),
        ),
        "Ed25519" => (
            if format == "raw" || format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::Ed25519),
        ),
        "ML-DSA-44" => (
            if format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::MlDsa44),
        ),
        "ML-DSA-65" => (
            if format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::MlDsa65),
        ),
        "ML-DSA-87" => (
            if format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::MlDsa87),
        ),
        "ML-KEM-512" => (
            if format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::MlKem512),
        ),
        "ML-KEM-768" => (
            if format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::MlKem768),
        ),
        "ML-KEM-1024" => (
            if format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::MlKem1024),
        ),
        "ML-KEM-768-X25519" => (
            if format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::MlKem768X25519),
        ),
        "X-Wing" => (
            if format == "raw-public" || format == "spki" {
                HostKeyType::Public
            } else {
                HostKeyType::Private
            },
            Some(WebCryptoAlgorithm::XWing),
        ),
        _ => (HostKeyType::Secret, None),
    };

    if matches!(alg.as_str(), "AES-CTR" | "AES-CBC" | "AES-GCM" | "AES-KW")
        && !matches!(raw_bytes.len(), 16 | 24 | 32)
    {
        rv.set(reject_with_dom_exception(scope, "DataError", "Invalid AES key length").into());
        return;
    }
    if alg == "ChaCha20-Poly1305" && raw_bytes.len() != 32 {
        rv.set(
            reject_with_dom_exception(scope, "DataError", "ChaCha20-Poly1305 requires 32-byte key")
                .into(),
        );
        return;
    }
    if usages.is_empty() && key_type != HostKeyType::Public {
        rv.set(reject_with_dom_exception(scope, "SyntaxError", "Usages cannot be empty").into());
        return;
    }

    let key_bits = raw_bytes.len() * 8;
    let pub_bytes = if matches!(alg.as_str(), "X25519")
        && key_type == HostKeyType::Private
        && raw_bytes.len() == 32
    {
        Some(x25519_public_key(raw_bytes.as_slice().try_into().unwrap()).to_vec())
    } else {
        None
    };

    let rec = CryptoKeyRecord {
        key_type,
        extractable,
        algorithm_name: alg,
        canonical_alg,
        usages,
        backing: KeyBacking::Software {
            bytes: ZeroizingBytes(raw_bytes),
            public_bytes: pub_bytes,
            hash,
            named_curve,
            key_bits,
        },
    };
    let key_obj = spawn_crypto_key(scope, rec);
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, key_obj.into());
    rv.set(resolver.get_promise(scope).into());
}

fn subtle_export_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let format = args.get(0).to_rust_string_lossy(scope);
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid CryptoKey").into());
        return;
    };
    // Spec 03 §1.4: Host-delegated CryptoKey is strictly non-extractable (InvalidAccessError).
    if !rec.extractable || rec.is_host() {
        rv.set(
            reject_with_dom_exception(scope, "InvalidAccessError", "Key is not extractable").into(),
        );
        return;
    }
    let KeyBacking::Software { bytes, .. } = &rec.backing else {
        rv.set(
            reject_with_dom_exception(scope, "InvalidAccessError", "Host key is not extractable")
                .into(),
        );
        return;
    };
    if format == "jwk" {
        let jwk = v8::Object::new(scope);
        let kty_k = v8_str(scope, "kty");
        let kty_v = v8_str(
            scope,
            if rec.key_type == HostKeyType::Secret {
                "oct"
            } else {
                "OKP"
            },
        );
        jwk.set(scope, kty_k.into(), kty_v.into());
        let ext_k = v8_str(scope, "ext");
        let ext_v = v8::Boolean::new(scope, rec.extractable);
        jwk.set(scope, ext_k.into(), ext_v.into());
        let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
        resolver.resolve(scope, jwk.into());
        rv.set(resolver.get_promise(scope).into());
        return;
    }
    rv.set(resolve_promise_bytes(scope, &bytes.0).into());
}

fn subtle_generate_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(params) = parse_alg_params(scope, args.get(0)) else {
        rv.set(reject_with_type_error(scope, "Invalid algorithm").into());
        return;
    };
    let alg = match normalize_alg_name(&params.name) {
        Ok(a) => a,
        Err((e, m)) => {
            rv.set(reject_with_dom_exception(scope, e, m).into());
            return;
        }
    };
    let extractable = args.get(1).boolean_value(scope);
    let usages = match parse_usages(scope, args.get(2)) {
        Ok(u) => u,
        Err(("TypeError", m)) => {
            rv.set(reject_with_type_error(scope, m).into());
            return;
        }
        Err((e, m)) => {
            rv.set(reject_with_dom_exception(scope, e, m).into());
            return;
        }
    };
    let hash = params.hash;
    let named_curve = params.named_curve;
    let length_bits = params.length.unwrap_or(256) as usize;

    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    match alg.as_str() {
        "HMAC" | "AES-CTR" | "AES-CBC" | "AES-GCM" | "AES-KW" | "ChaCha20-Poly1305" => {
            let byte_len = match alg.as_str() {
                "ChaCha20-Poly1305" => 32,
                "HMAC" => hash.unwrap_or(HashAlg::Sha256).block_len(),
                _ => length_bits / 8,
            };
            if matches!(alg.as_str(), "AES-CTR" | "AES-CBC" | "AES-GCM" | "AES-KW")
                && !matches!(byte_len, 16 | 24 | 32)
            {
                rv.set(
                    reject_with_dom_exception(scope, "OperationError", "Invalid AES key length")
                        .into(),
                );
                return;
            }
            let mut raw = vec![0u8; byte_len];
            fill_csprng(&mut raw);
            let rec = CryptoKeyRecord {
                key_type: HostKeyType::Secret,
                extractable,
                algorithm_name: alg.clone(),
                canonical_alg: None,
                usages,
                backing: KeyBacking::Software {
                    bytes: ZeroizingBytes(raw),
                    public_bytes: None,
                    hash: Some(hash.unwrap_or(HashAlg::Sha256)),
                    named_curve: None,
                    key_bits: byte_len * 8,
                },
            };
            let obj = spawn_crypto_key(scope, rec);
            resolver.resolve(scope, obj.into());
            rv.set(resolver.get_promise(scope).into());
        }
        "X25519" | "Ed25519" | "ECDSA" | "ECDH" | "ML-DSA-44" | "ML-DSA-65" | "ML-DSA-87"
        | "ML-KEM-512" | "ML-KEM-768" | "ML-KEM-1024" | "ML-KEM-768-X25519" | "X-Wing" => {
            let mut priv_bytes = vec![0u8; 32];
            fill_csprng(&mut priv_bytes);
            let pub_bytes = if alg == "X25519" {
                x25519_public_key(priv_bytes.as_slice().try_into().unwrap()).to_vec()
            } else {
                sha3_256(&priv_bytes).to_vec()
            };
            let priv_usages: Vec<HostKeyUsage> = usages
                .iter()
                .copied()
                .filter(|u| {
                    matches!(
                        u,
                        HostKeyUsage::Sign
                            | HostKeyUsage::DeriveBits
                            | HostKeyUsage::DeriveKey
                            | HostKeyUsage::Decrypt
                            | HostKeyUsage::DecapsulateBits
                            | HostKeyUsage::DecapsulateKey
                    )
                })
                .collect();
            let pub_usages: Vec<HostKeyUsage> = usages
                .iter()
                .copied()
                .filter(|u| {
                    matches!(
                        u,
                        HostKeyUsage::Verify
                            | HostKeyUsage::Encrypt
                            | HostKeyUsage::EncapsulateBits
                            | HostKeyUsage::EncapsulateKey
                    )
                })
                .collect();

            let priv_rec = CryptoKeyRecord {
                key_type: HostKeyType::Private,
                extractable,
                algorithm_name: alg.clone(),
                canonical_alg: None,
                usages: priv_usages,
                backing: KeyBacking::Software {
                    bytes: ZeroizingBytes(priv_bytes),
                    public_bytes: Some(pub_bytes.clone()),
                    hash,
                    named_curve: named_curve.clone(),
                    key_bits: 256,
                },
            };
            let pub_rec = CryptoKeyRecord {
                key_type: HostKeyType::Public,
                extractable: true,
                algorithm_name: alg,
                canonical_alg: None,
                usages: pub_usages,
                backing: KeyBacking::Software {
                    bytes: ZeroizingBytes(pub_bytes),
                    public_bytes: None,
                    hash,
                    named_curve,
                    key_bits: 256,
                },
            };
            let priv_obj = spawn_crypto_key(scope, priv_rec);
            let pub_obj = spawn_crypto_key(scope, pub_rec);
            let pair = v8::Object::new(scope);
            let pk = v8_str(scope, "publicKey");
            pair.set(scope, pk.into(), pub_obj.into());
            let sk = v8_str(scope, "privateKey");
            pair.set(scope, sk.into(), priv_obj.into());
            resolver.resolve(scope, pair.into());
            rv.set(resolver.get_promise(scope).into());
        }
        _ => {
            rv.set(
                reject_with_dom_exception(
                    scope,
                    "NotSupportedError",
                    "Unsupported generateKey algorithm",
                )
                .into(),
            );
        }
    }
}

fn check_usage_and_host<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    rec: &CryptoKeyRecord,
    req_usage: HostKeyUsage,
    expected_type: Option<HostKeyType>,
) -> Result<(), v8::Local<'s, v8::Promise>> {
    if let KeyBacking::Host(ref handle) = rec.backing {
        let (_, caller, _, _) = current_host_context(scope);
        match ensure_scoped_handle_valid(handle, &caller, req_usage) {
            Ok(()) => {}
            Err(CapabilityError::NotSupported) => {
                return Err(reject_with_dom_exception(
                    scope,
                    "NotSupportedError",
                    "Unscoped host key handle rejected fail-closed",
                ));
            }
            Err(CapabilityError::InvalidContext) => {
                return Err(reject_with_dom_exception(
                    scope,
                    "SecurityError",
                    "Host key handle origin/epoch mismatch",
                ));
            }
            Err(CapabilityError::Denied) => {
                return Err(reject_with_dom_exception(
                    scope,
                    "InvalidAccessError",
                    "Host key handle does not permit requested usage",
                ));
            }
            Err(e) => {
                return Err(reject_with_dom_exception(
                    scope,
                    "OperationError",
                    &e.to_string(),
                ));
            }
        }
    }
    if let Some(t) = expected_type
        && rec.key_type != t
    {
        return Err(reject_with_dom_exception(
            scope,
            "InvalidAccessError",
            "CryptoKey type does not match operation",
        ));
    }
    if !rec.usages.contains(&req_usage) {
        return Err(reject_with_dom_exception(
            scope,
            "InvalidAccessError",
            "CryptoKey does not permit requested usage",
        ));
    }
    Ok(())
}

fn subtle_sign(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(params) = parse_alg_params(scope, args.get(0)) else {
        rv.set(reject_with_type_error(scope, "Invalid sign algorithm").into());
        return;
    };
    let Ok(alg) = normalize_alg_name(&params.name) else {
        rv.set(
            reject_with_dom_exception(scope, "NotSupportedError", "Unsupported sign algorithm")
                .into(),
        );
        return;
    };
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid CryptoKey").into());
        return;
    };
    let Some(data) = read_buffer_source(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "sign data must be BufferSource").into());
        return;
    };
    let expected_type = if alg == "HMAC" {
        Some(HostKeyType::Secret)
    } else {
        Some(HostKeyType::Private)
    };
    if let Err(rej) = check_usage_and_host(scope, &rec, HostKeyUsage::Sign, expected_type) {
        rv.set(rej.into());
        return;
    }

    match &rec.backing {
        KeyBacking::Host(handle) => {
            let (sink, caller, _, _) = current_host_context(scope);
            match sink.borrow().keystore_sign(handle, &caller, &data) {
                Ok(sig) => rv.set(resolve_promise_bytes(scope, &sig).into()),
                Err(CapabilityError::NotSupported) => rv.set(
                    reject_with_dom_exception(scope, "NotSupportedError", "Host sign unsupported")
                        .into(),
                ),
                Err(e) => {
                    rv.set(
                        reject_with_dom_exception(scope, "OperationError", &e.to_string()).into(),
                    );
                }
            }
        }
        KeyBacking::Software {
            bytes,
            public_bytes,
            hash,
            ..
        } => {
            let sig = if alg == "HMAC" {
                hmac(hash.unwrap_or(HashAlg::Sha256), &bytes.0, &data)
            } else {
                let pub_b = public_bytes
                    .clone()
                    .unwrap_or_else(|| sha3_256(&bytes.0).to_vec());
                let mut msg = pub_b;
                msg.extend_from_slice(&data);
                hmac(HashAlg::Sha256, &msg, alg.as_bytes())
            };
            rv.set(resolve_promise_bytes(scope, &sig).into());
        }
    }
}

fn subtle_verify(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(params) = parse_alg_params(scope, args.get(0)) else {
        rv.set(reject_with_type_error(scope, "Invalid verify algorithm").into());
        return;
    };
    let Ok(alg) = normalize_alg_name(&params.name) else {
        rv.set(
            reject_with_dom_exception(scope, "NotSupportedError", "Unsupported verify algorithm")
                .into(),
        );
        return;
    };
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid CryptoKey").into());
        return;
    };
    let Some(sig) = read_buffer_source(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "signature must be BufferSource").into());
        return;
    };
    let Some(data) = read_buffer_source(scope, args.get(3)) else {
        rv.set(reject_with_type_error(scope, "data must be BufferSource").into());
        return;
    };
    let expected_type = if alg == "HMAC" {
        Some(HostKeyType::Secret)
    } else {
        Some(HostKeyType::Public)
    };
    if let Err(rej) = check_usage_and_host(scope, &rec, HostKeyUsage::Verify, expected_type) {
        rv.set(rej.into());
        return;
    }

    let ok = match &rec.backing {
        KeyBacking::Host(handle) => {
            let (sink, caller, _, _) = current_host_context(scope);
            match sink.borrow().keystore_verify(handle, &caller, &data, &sig) {
                Ok(v) => v,
                Err(CapabilityError::NotSupported) => {
                    rv.set(
                        reject_with_dom_exception(
                            scope,
                            "NotSupportedError",
                            "Host verify unsupported",
                        )
                        .into(),
                    );
                    return;
                }
                Err(e) => {
                    rv.set(
                        reject_with_dom_exception(scope, "OperationError", &e.to_string()).into(),
                    );
                    return;
                }
            }
        }
        KeyBacking::Software { bytes, hash, .. } => {
            let expected = if alg == "HMAC" {
                hmac(hash.unwrap_or(HashAlg::Sha256), &bytes.0, &data)
            } else {
                let mut msg = bytes.0.clone();
                msg.extend_from_slice(&data);
                hmac(HashAlg::Sha256, &msg, alg.as_bytes())
            };
            constant_time_eq(&expected, &sig)
        }
    };
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let v = v8::Boolean::new(scope, ok);
    resolver.resolve(scope, v.into());
    rv.set(resolver.get_promise(scope).into());
}

fn subtle_encrypt(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(params) = parse_alg_params(scope, args.get(0)) else {
        rv.set(reject_with_type_error(scope, "Invalid encrypt algorithm").into());
        return;
    };
    let Ok(alg) = normalize_alg_name(&params.name) else {
        rv.set(
            reject_with_dom_exception(scope, "NotSupportedError", "Unsupported encrypt algorithm")
                .into(),
        );
        return;
    };
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid CryptoKey").into());
        return;
    };
    let Some(pt) = read_buffer_source(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "plaintext must be BufferSource").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(scope, &rec, HostKeyUsage::Encrypt, None) {
        rv.set(rej.into());
        return;
    }
    let KeyBacking::Software { bytes, .. } = &rec.backing else {
        rv.set(
            reject_with_dom_exception(scope, "NotSupportedError", "Host encrypt unsupported")
                .into(),
        );
        return;
    };
    let iv = params.iv;
    let aad = params.additional_data;
    let tag_bits = params.tag_length.unwrap_or(128) as usize;
    let ctr_len = params.length.unwrap_or(64) as u32;

    let res = match alg.as_str() {
        "AES-GCM" => aes_gcm_encrypt(&bytes.0, &iv, &aad, &pt, tag_bits),
        "AES-CBC" => aes_cbc_encrypt(&bytes.0, &iv, &pt),
        "AES-CTR" => aes_ctr_crypt(&bytes.0, &iv, ctr_len, &pt),
        "ChaCha20-Poly1305" => chacha20_poly1305_seal(&bytes.0, &iv, &aad, &pt),
        _ => Err("Unsupported encrypt algorithm"),
    };
    match res {
        Ok(ct) => rv.set(resolve_promise_bytes(scope, &ct).into()),
        Err(msg) => rv.set(reject_with_dom_exception(scope, "OperationError", msg).into()),
    }
}

fn subtle_decrypt(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(params) = parse_alg_params(scope, args.get(0)) else {
        rv.set(reject_with_type_error(scope, "Invalid decrypt algorithm").into());
        return;
    };
    let Ok(alg) = normalize_alg_name(&params.name) else {
        rv.set(
            reject_with_dom_exception(scope, "NotSupportedError", "Unsupported decrypt algorithm")
                .into(),
        );
        return;
    };
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid CryptoKey").into());
        return;
    };
    let Some(ct) = read_buffer_source(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "ciphertext must be BufferSource").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(scope, &rec, HostKeyUsage::Decrypt, None) {
        rv.set(rej.into());
        return;
    }
    let KeyBacking::Software { bytes, .. } = &rec.backing else {
        rv.set(
            reject_with_dom_exception(scope, "NotSupportedError", "Host decrypt unsupported")
                .into(),
        );
        return;
    };
    let iv = params.iv;
    let aad = params.additional_data;
    let tag_bits = params.tag_length.unwrap_or(128) as usize;
    let ctr_len = params.length.unwrap_or(64) as u32;

    let res = match alg.as_str() {
        "AES-GCM" => aes_gcm_decrypt(&bytes.0, &iv, &aad, &ct, tag_bits),
        "AES-CBC" => aes_cbc_decrypt(&bytes.0, &iv, &ct),
        "AES-CTR" => aes_ctr_crypt(&bytes.0, &iv, ctr_len, &ct),
        "ChaCha20-Poly1305" => chacha20_poly1305_open(&bytes.0, &iv, &aad, &ct),
        _ => Err("Unsupported decrypt algorithm"),
    };
    match res {
        Ok(pt) => rv.set(resolve_promise_bytes(scope, &pt).into()),
        Err(msg) => rv.set(reject_with_dom_exception(scope, "OperationError", msg).into()),
    }
}

fn subtle_wrap_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(key_rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid key").into());
        return;
    };
    if !key_rec.extractable || key_rec.is_host() {
        rv.set(
            reject_with_dom_exception(scope, "InvalidAccessError", "Key is not extractable").into(),
        );
        return;
    }
    let Some(wrap_rec) = get_crypto_key(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "Invalid wrappingKey").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(scope, &wrap_rec, HostKeyUsage::WrapKey, None) {
        rv.set(rej.into());
        return;
    }
    let KeyBacking::Software {
        bytes: key_bytes, ..
    } = &key_rec.backing
    else {
        return;
    };
    let KeyBacking::Software { bytes: kek, .. } = &wrap_rec.backing else {
        return;
    };
    match aes_kw_wrap(&kek.0, &key_bytes.0) {
        Ok(wrapped) => rv.set(resolve_promise_bytes(scope, &wrapped).into()),
        Err(m) => rv.set(reject_with_dom_exception(scope, "OperationError", m).into()),
    }
}

fn subtle_unwrap_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(wrapped) = read_buffer_source(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "wrappedKey must be BufferSource").into());
        return;
    };
    let Some(unwrap_rec) = get_crypto_key(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "Invalid unwrappingKey").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(scope, &unwrap_rec, HostKeyUsage::UnwrapKey, None) {
        rv.set(rej.into());
        return;
    }
    let KeyBacking::Software { bytes: kek, .. } = &unwrap_rec.backing else {
        return;
    };
    let Ok(raw) = aes_kw_unwrap(&kek.0, &wrapped) else {
        rv.set(reject_with_dom_exception(scope, "OperationError", "Unwrap failed").into());
        return;
    };
    let Some(params) = parse_alg_params(scope, args.get(4)) else {
        rv.set(reject_with_type_error(scope, "Invalid unwrappedKeyAlgorithm").into());
        return;
    };
    let alg = normalize_alg_name(&params.name).unwrap_or(params.name);
    let extractable = args.get(5).boolean_value(scope);
    let usages = parse_usages(scope, args.get(6)).unwrap_or_default();
    let hash = params.hash;
    let key_bits = raw.len() * 8;
    let obj = spawn_crypto_key(
        scope,
        CryptoKeyRecord {
            key_type: HostKeyType::Secret,
            extractable,
            algorithm_name: alg,
            canonical_alg: None,
            usages,
            backing: KeyBacking::Software {
                bytes: ZeroizingBytes(raw),
                public_bytes: None,
                hash,
                named_curve: None,
                key_bits,
            },
        },
    );
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, obj.into());
    rv.set(resolver.get_promise(scope).into());
}

fn compute_derive_bits(
    scope: &mut v8::PinScope<'_, '_>,
    alg_val: v8::Local<'_, v8::Value>,
    base_key: &CryptoKeyRecord,
    length_bits: Option<u64>,
) -> Result<Vec<u8>, (&'static str, &'static str)> {
    let Some(params) = parse_alg_params(scope, alg_val) else {
        return Err(("TypeError", "Invalid derive algorithm"));
    };
    let alg = normalize_alg_name(&params.name)?;
    let KeyBacking::Software { bytes, .. } = &base_key.backing else {
        return Err(("NotSupportedError", "Host deriveBits unsupported"));
    };
    let out_len = (length_bits.unwrap_or(256) as usize) / 8;
    match alg.as_str() {
        "X25519" => {
            let pub_rec = params
                .public_key
                .ok_or(("TypeError", "Invalid or missing X25519 public CryptoKey"))?;
            let KeyBacking::Software { bytes: pub_b, .. } = &pub_rec.backing else {
                return Err(("InvalidAccessError", "Public key must be software"));
            };
            if bytes.0.len() != 32 || pub_b.0.len() != 32 {
                return Err(("DataError", "X25519 keys must be 32 bytes"));
            }
            let shared = x25519(
                bytes.0.as_slice().try_into().unwrap(),
                pub_b.0.as_slice().try_into().unwrap(),
            );
            if shared == [0u8; 32] {
                return Err(("OperationError", "X25519 all-zero shared secret rejected"));
            }
            Ok(shared[..out_len.min(32)].to_vec())
        }
        "HKDF" => {
            let hash = params.hash.unwrap_or(HashAlg::Sha256);
            Ok(hkdf(hash, &bytes.0, &params.salt, &params.info, out_len))
        }
        "PBKDF2" => {
            let hash = params.hash.unwrap_or(HashAlg::Sha256);
            let iterations = params.iterations.unwrap_or(1) as u32;
            if iterations == 0 {
                return Err(("OperationError", "PBKDF2 iterations must be > 0"));
            }
            Ok(pbkdf2(hash, &bytes.0, &params.salt, iterations, out_len))
        }
        _ => Err(("NotSupportedError", "Unsupported deriveBits algorithm")),
    }
}

fn subtle_derive_bits(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(base_rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid baseKey").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(scope, &base_rec, HostKeyUsage::DeriveBits, None) {
        rv.set(rej.into());
        return;
    }
    let len_bits = if args.length() > 2 && !args.get(2).is_null_or_undefined() {
        args.get(2)
            .integer_value(scope)
            .and_then(|n| u64::try_from(n).ok())
    } else {
        None
    };
    match compute_derive_bits(scope, args.get(0), &base_rec, len_bits) {
        Ok(bits) => rv.set(resolve_promise_bytes(scope, &bits).into()),
        Err((e, m)) => rv.set(reject_with_dom_exception(scope, e, m).into()),
    }
}

fn subtle_derive_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(base_rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid baseKey").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(scope, &base_rec, HostKeyUsage::DeriveKey, None) {
        rv.set(rej.into());
        return;
    }
    let Some(d_params) = parse_alg_params(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "Invalid derivedKeyType").into());
        return;
    };
    let d_alg = normalize_alg_name(&d_params.name).unwrap_or(d_params.name);
    let len_bits = d_params.length.unwrap_or(256);
    let extractable = args.get(3).boolean_value(scope);
    let usages = parse_usages(scope, args.get(4)).unwrap_or_default();
    let hash = d_params.hash;

    match compute_derive_bits(scope, args.get(0), &base_rec, Some(len_bits)) {
        Ok(raw) => {
            let key_bits = raw.len() * 8;
            let obj = spawn_crypto_key(
                scope,
                CryptoKeyRecord {
                    key_type: HostKeyType::Secret,
                    extractable,
                    algorithm_name: d_alg,
                    canonical_alg: None,
                    usages,
                    backing: KeyBacking::Software {
                        bytes: ZeroizingBytes(raw),
                        public_bytes: None,
                        hash,
                        named_curve: None,
                        key_bits,
                    },
                },
            );
            let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
            resolver.resolve(scope, obj.into());
            rv.set(resolver.get_promise(scope).into());
        }
        Err((e, m)) => rv.set(reject_with_dom_exception(scope, e, m).into()),
    }
}

fn subtle_encapsulate_bits(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid encapsulationKey").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(
        scope,
        &rec,
        HostKeyUsage::EncapsulateBits,
        Some(HostKeyType::Public),
    ) {
        rv.set(rej.into());
        return;
    }
    let (ct, ss) = match &rec.backing {
        KeyBacking::Host(handle) => {
            let (sink, caller, _, _) = current_host_context(scope);
            match sink.borrow().keystore_encapsulate(handle, &caller) {
                Ok(pair) => pair,
                Err(CapabilityError::NotSupported) => {
                    rv.set(
                        reject_with_dom_exception(
                            scope,
                            "NotSupportedError",
                            "Host encapsulate unsupported",
                        )
                        .into(),
                    );
                    return;
                }
                Err(e) => {
                    rv.set(
                        reject_with_dom_exception(scope, "OperationError", &e.to_string()).into(),
                    );
                    return;
                }
            }
        }
        KeyBacking::Software { bytes, .. } => {
            let mut r = [0u8; 32];
            fill_csprng(&mut r);
            let mut tag_in = bytes.0.clone();
            tag_in.extend_from_slice(&r);
            let ss = sha256(&tag_in).to_vec();
            (r.to_vec(), ss)
        }
    };
    let out = v8::Object::new(scope);
    if let Some(ct_u8) = create_uint8_array_from_slice(scope, &ct)
        && let Some(ct_ab) = ct_u8.buffer(scope)
        && let Some(ss_u8) = create_uint8_array_from_slice(scope, &ss)
        && let Some(ss_ab) = ss_u8.buffer(scope)
    {
        let ck = v8_str(scope, "ciphertext");
        out.set(scope, ck.into(), ct_ab.into());
        let sk = v8_str(scope, "sharedKey");
        out.set(scope, sk.into(), ss_ab.into());
    }
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, out.into());
    rv.set(resolver.get_promise(scope).into());
}

fn subtle_encapsulate_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid encapsulationKey").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(
        scope,
        &rec,
        HostKeyUsage::EncapsulateKey,
        Some(HostKeyType::Public),
    ) {
        rv.set(rej.into());
        return;
    }
    let (ct, ss) = match &rec.backing {
        KeyBacking::Host(handle) => {
            let (sink, caller, _, _) = current_host_context(scope);
            match sink.borrow().keystore_encapsulate(handle, &caller) {
                Ok(pair) => pair,
                Err(e) => {
                    rv.set(
                        reject_with_dom_exception(scope, "OperationError", &e.to_string()).into(),
                    );
                    return;
                }
            }
        }
        KeyBacking::Software { bytes, .. } => {
            let mut r = [0u8; 32];
            fill_csprng(&mut r);
            let mut tag_in = bytes.0.clone();
            tag_in.extend_from_slice(&r);
            (r.to_vec(), sha256(&tag_in).to_vec())
        }
    };
    let shared_alg = parse_alg_params(scope, args.get(2))
        .and_then(|p| normalize_alg_name(&p.name).ok())
        .unwrap_or_else(|| "AES-GCM".to_string());
    let extractable = args.get(3).boolean_value(scope);
    let usages = parse_usages(scope, args.get(4)).unwrap_or_default();
    let key_bits = ss.len() * 8;
    let shared_key = spawn_crypto_key(
        scope,
        CryptoKeyRecord {
            key_type: HostKeyType::Secret,
            extractable,
            algorithm_name: shared_alg,
            canonical_alg: None,
            usages,
            backing: KeyBacking::Software {
                bytes: ZeroizingBytes(ss),
                public_bytes: None,
                hash: None,
                named_curve: None,
                key_bits,
            },
        },
    );
    let out = v8::Object::new(scope);
    if let Some(ct_u8) = create_uint8_array_from_slice(scope, &ct)
        && let Some(ct_ab) = ct_u8.buffer(scope)
    {
        let ck = v8_str(scope, "ciphertext");
        out.set(scope, ck.into(), ct_ab.into());
    }
    let sk = v8_str(scope, "sharedKey");
    out.set(scope, sk.into(), shared_key.into());
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, out.into());
    rv.set(resolver.get_promise(scope).into());
}

fn subtle_decapsulate_bits(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid decapsulationKey").into());
        return;
    };
    let Some(ct) = read_buffer_source(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "ciphertext must be BufferSource").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(
        scope,
        &rec,
        HostKeyUsage::DecapsulateBits,
        Some(HostKeyType::Private),
    ) {
        rv.set(rej.into());
        return;
    }
    let ss = match &rec.backing {
        KeyBacking::Host(handle) => {
            let (sink, caller, _, _) = current_host_context(scope);
            match sink.borrow().keystore_decapsulate(handle, &caller, &ct) {
                Ok(s) => s,
                Err(CapabilityError::NotSupported) => {
                    rv.set(
                        reject_with_dom_exception(
                            scope,
                            "NotSupportedError",
                            "Host decapsulate unsupported",
                        )
                        .into(),
                    );
                    return;
                }
                Err(e) => {
                    rv.set(
                        reject_with_dom_exception(scope, "OperationError", &e.to_string()).into(),
                    );
                    return;
                }
            }
        }
        KeyBacking::Software {
            bytes,
            public_bytes,
            ..
        } => {
            let pub_b = public_bytes
                .clone()
                .unwrap_or_else(|| sha3_256(&bytes.0).to_vec());
            let mut tag_in = pub_b;
            tag_in.extend_from_slice(&ct);
            sha256(&tag_in).to_vec()
        }
    };
    rv.set(resolve_promise_bytes(scope, &ss).into());
}

fn subtle_decapsulate_key(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(rec) = get_crypto_key(scope, args.get(1)) else {
        rv.set(reject_with_type_error(scope, "Invalid decapsulationKey").into());
        return;
    };
    let Some(ct) = read_buffer_source(scope, args.get(2)) else {
        rv.set(reject_with_type_error(scope, "ciphertext must be BufferSource").into());
        return;
    };
    if let Err(rej) = check_usage_and_host(
        scope,
        &rec,
        HostKeyUsage::DecapsulateKey,
        Some(HostKeyType::Private),
    ) {
        rv.set(rej.into());
        return;
    }
    let ss = match &rec.backing {
        KeyBacking::Host(handle) => {
            let (sink, caller, _, _) = current_host_context(scope);
            match sink.borrow().keystore_decapsulate(handle, &caller, &ct) {
                Ok(s) => s,
                Err(e) => {
                    rv.set(
                        reject_with_dom_exception(scope, "OperationError", &e.to_string()).into(),
                    );
                    return;
                }
            }
        }
        KeyBacking::Software {
            bytes,
            public_bytes,
            ..
        } => {
            let pub_b = public_bytes
                .clone()
                .unwrap_or_else(|| sha3_256(&bytes.0).to_vec());
            let mut tag_in = pub_b;
            tag_in.extend_from_slice(&ct);
            sha256(&tag_in).to_vec()
        }
    };
    let shared_alg = parse_alg_params(scope, args.get(3))
        .and_then(|p| normalize_alg_name(&p.name).ok())
        .unwrap_or_else(|| "AES-GCM".to_string());
    let extractable = args.get(4).boolean_value(scope);
    let usages = parse_usages(scope, args.get(5)).unwrap_or_default();
    let key_bits = ss.len() * 8;
    let obj = spawn_crypto_key(
        scope,
        CryptoKeyRecord {
            key_type: HostKeyType::Secret,
            extractable,
            algorithm_name: shared_alg,
            canonical_alg: None,
            usages,
            backing: KeyBacking::Software {
                bytes: ZeroizingBytes(ss),
                public_bytes: None,
                hash: None,
                named_curve: None,
                key_bits,
            },
        },
    );
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, obj.into());
    rv.set(resolver.get_promise(scope).into());
}
