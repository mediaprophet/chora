//! WHATWG `TextEncoder`/`TextDecoder` (`encoding_rs`), `URL`/`URLSearchParams` (`url`),
//! `URLPattern` (`urlpattern`), clean-room WHATWG Streams, and `structuredClone` (`ATP-9B-8`).

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

use crate::bridge::{
    TemplateRegistry, allocate_and_wrap, create_uint8_array_from_slice,
    read_array_buffer_view_bytes,
};
use crate::core_dom::common::{
    create_dom_exception, get_obj_prop, get_private_bool, get_private_str, get_private_u32,
    get_private_u64, get_private_val, illegal_constructor_callback, next_object_id, set_obj_prop,
    set_private_bool, set_private_str, set_private_u64, set_private_val, set_proto_accessor,
    set_proto_accessor_rw, set_proto_method, set_static_method, take_core_lifecycle,
    throw_dom_exception, throw_range_error, throw_type_error, to_rust_string, v8_str,
};
use crate::core_webidl;

#[derive(Default)]
struct BuiltinsAuxState {
    decoders: BTreeMap<
        u64,
        (
            &'static encoding_rs::Encoding,
            bool,
            bool,
            encoding_rs::Decoder,
        ),
    >,
    patterns: BTreeMap<u64, urlpattern::UrlPattern>,
}

#[derive(Clone)]
struct BuiltinsAuxHandle(Rc<RefCell<BuiltinsAuxState>>);

impl BuiltinsAuxHandle {
    fn ensure(scope: &mut v8::PinScope<'_, '_>) -> Self {
        if let Some(h) = scope.get_slot::<Self>().cloned() {
            return h;
        }
        let h = Self(Rc::new(RefCell::new(BuiltinsAuxState::default())));
        scope.set_slot(h.clone());
        h
    }
}

pub fn register_templates(scope: &mut v8::PinScope<'_, '_>, reg: &mut TemplateRegistry) {
    BuiltinsAuxHandle::ensure(scope);

    // TextEncoder
    let te_tmpl = v8::FunctionTemplate::new(scope, text_encoder_ctor);
    te_tmpl.set_class_name(v8_str(scope, "TextEncoder"));
    let te_proto = te_tmpl.prototype_template(scope);
    set_proto_accessor(scope, te_proto, "encoding", te_get_encoding);
    set_proto_method(scope, te_proto, "encode", te_encode);
    set_proto_method(scope, te_proto, "encodeInto", te_encode_into);
    reg.register(scope, "TextEncoder", te_tmpl);

    // TextDecoder
    let td_tmpl = v8::FunctionTemplate::new(scope, text_decoder_ctor);
    td_tmpl.set_class_name(v8_str(scope, "TextDecoder"));
    let td_proto = td_tmpl.prototype_template(scope);
    set_proto_accessor(scope, td_proto, "encoding", td_get_encoding);
    set_proto_accessor(scope, td_proto, "fatal", td_get_fatal);
    set_proto_accessor(scope, td_proto, "ignoreBOM", td_get_ignore_bom);
    set_proto_method(scope, td_proto, "decode", td_decode);
    reg.register(scope, "TextDecoder", td_tmpl);

    // URLSearchParams
    let usp_tmpl = v8::FunctionTemplate::new(scope, usp_ctor);
    usp_tmpl.set_class_name(v8_str(scope, "URLSearchParams"));
    let usp_proto = usp_tmpl.prototype_template(scope);
    set_proto_accessor(scope, usp_proto, "size", usp_get_size);
    set_proto_method(scope, usp_proto, "append", usp_append);
    set_proto_method(scope, usp_proto, "delete", usp_delete);
    set_proto_method(scope, usp_proto, "get", usp_get);
    set_proto_method(scope, usp_proto, "getAll", usp_get_all);
    set_proto_method(scope, usp_proto, "has", usp_has);
    set_proto_method(scope, usp_proto, "set", usp_set);
    set_proto_method(scope, usp_proto, "sort", usp_sort);
    set_proto_method(scope, usp_proto, "toString", usp_to_string);
    set_proto_method(scope, usp_proto, "forEach", usp_for_each);
    set_proto_method(scope, usp_proto, "entries", usp_entries);
    set_proto_method(scope, usp_proto, "keys", usp_keys);
    set_proto_method(scope, usp_proto, "values", usp_values);
    reg.register(scope, "URLSearchParams", usp_tmpl);

    // URL
    let url_tmpl = v8::FunctionTemplate::new(scope, url_ctor);
    url_tmpl.set_class_name(v8_str(scope, "URL"));
    set_static_method(scope, url_tmpl, "canParse", url_static_can_parse);
    set_static_method(scope, url_tmpl, "parse", url_static_parse);
    let url_proto = url_tmpl.prototype_template(scope);
    set_proto_accessor_rw(scope, url_proto, "href", url_get_href, url_set_href);
    set_proto_accessor(scope, url_proto, "origin", url_get_origin);
    set_proto_accessor_rw(
        scope,
        url_proto,
        "protocol",
        url_get_protocol,
        url_set_protocol,
    );
    set_proto_accessor_rw(
        scope,
        url_proto,
        "username",
        url_get_username,
        url_set_username,
    );
    set_proto_accessor_rw(
        scope,
        url_proto,
        "password",
        url_get_password,
        url_set_password,
    );
    set_proto_accessor_rw(scope, url_proto, "host", url_get_host, url_set_host);
    set_proto_accessor_rw(
        scope,
        url_proto,
        "hostname",
        url_get_hostname,
        url_set_hostname,
    );
    set_proto_accessor_rw(scope, url_proto, "port", url_get_port, url_set_port);
    set_proto_accessor_rw(
        scope,
        url_proto,
        "pathname",
        url_get_pathname,
        url_set_pathname,
    );
    set_proto_accessor_rw(scope, url_proto, "search", url_get_search, url_set_search);
    set_proto_accessor(scope, url_proto, "searchParams", url_get_search_params);
    set_proto_accessor_rw(scope, url_proto, "hash", url_get_hash, url_set_hash);
    set_proto_method(scope, url_proto, "toJSON", url_get_href);
    set_proto_method(scope, url_proto, "toString", url_get_href);
    reg.register(scope, "URL", url_tmpl);

    // URLPattern
    let up_tmpl = v8::FunctionTemplate::new(scope, urlpattern_ctor);
    up_tmpl.set_class_name(v8_str(scope, "URLPattern"));
    let up_proto = up_tmpl.prototype_template(scope);
    set_proto_method(scope, up_proto, "test", urlpattern_test);
    set_proto_method(scope, up_proto, "exec", urlpattern_exec);
    set_proto_accessor(scope, up_proto, "protocol", up_get_protocol);
    set_proto_accessor(scope, up_proto, "username", up_get_username);
    set_proto_accessor(scope, up_proto, "password", up_get_password);
    set_proto_accessor(scope, up_proto, "hostname", up_get_hostname);
    set_proto_accessor(scope, up_proto, "port", up_get_port);
    set_proto_accessor(scope, up_proto, "pathname", up_get_pathname);
    set_proto_accessor(scope, up_proto, "search", up_get_search);
    set_proto_accessor(scope, up_proto, "hash", up_get_hash);
    set_proto_accessor(scope, up_proto, "hasRegExpGroups", up_get_has_regexp_groups);
    reg.register(scope, "URLPattern", up_tmpl);

    // Streams
    register_stream_templates(scope, reg);
}

pub fn install_globals(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &TemplateRegistry,
) {
    for name in [
        "TextEncoder",
        "TextDecoder",
        "URLSearchParams",
        "URL",
        "URLPattern",
        "ReadableStream",
        "ReadableStreamDefaultReader",
        "ReadableStreamBYOBReader",
        "ReadableStreamBYOBRequest",
        "ReadableStreamDefaultController",
        "ReadableByteStreamController",
        "WritableStream",
        "WritableStreamDefaultWriter",
        "WritableStreamDefaultController",
        "TransformStream",
        "TransformStreamDefaultController",
        "ByteLengthQueuingStrategy",
        "CountQueuingStrategy",
    ] {
        if let Some(tmpl) = reg.get(scope, name)
            && let Some(func) = tmpl.get_function(scope)
        {
            let k = v8_str(scope, name);
            let _ = global.set(scope, k.into(), func.into());
        }
    }

    let sc_fn = v8::FunctionTemplate::new(scope, structured_clone_cb)
        .get_function(scope)
        .expect("structuredClone fn");
    set_obj_prop(scope, global, "structuredClone", sc_fn.into());
}

// ============================================================================
// TextEncoder & TextDecoder
// ============================================================================

fn text_encoder_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let this = args.this();
    let id = next_object_id();
    let mut s = core_webidl::TextEncoderState {
        gc_slot_id: id,
        encoding: "utf-8".to_string(),
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::TEXT_ENCODER_GC_TAG }, core_webidl::TextEncoderWrapper>(
        scope,
        this,
        core_webidl::TextEncoderWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    rv.set(this.into());
}

fn te_get_encoding(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8_str(scope, "utf-8").into());
}

fn te_encode(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let input = if args.length() >= 1 && !args.get(0).is_undefined() {
        to_rust_string(scope, args.get(0))
    } else {
        String::new()
    };
    if let Some(arr) = create_uint8_array_from_slice(scope, input.as_bytes()) {
        rv.set(arr.into());
    }
}

fn te_encode_into(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 2 {
        throw_type_error(scope, "TextEncoder.encodeInto requires 2 arguments.");
        return;
    }
    let src = to_rust_string(scope, args.get(0));
    let Ok(dest) = v8::Local::<v8::Uint8Array>::try_from(args.get(1)) else {
        throw_type_error(
            scope,
            "Failed to execute 'encodeInto': parameter 2 is not of type 'Uint8Array'.",
        );
        return;
    };
    let cap = dest.byte_length();
    let mut read_u16 = 0usize;
    let mut written = 0usize;
    let mut buf = [0u8; 4];

    for ch in src.chars() {
        let encoded = ch.encode_utf8(&mut buf);
        if written + encoded.len() > cap {
            break;
        }
        for &b in encoded.as_bytes() {
            let bv = v8::Integer::new_from_unsigned(scope, u32::from(b)).into();
            let _ = dest.set_index(scope, written as u32, bv);
            written += 1;
        }
        read_u16 += ch.len_utf16();
    }

    let res = v8::Object::new(scope);
    let r_v = v8::Number::new(scope, read_u16 as f64).into();
    let w_v = v8::Number::new(scope, written as f64).into();
    set_obj_prop(scope, res, "read", r_v);
    set_obj_prop(scope, res, "written", w_v);
    rv.set(res.into());
}

fn text_decoder_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let label = if args.length() >= 1 && !args.get(0).is_undefined() {
        to_rust_string(scope, args.get(0))
    } else {
        "utf-8".to_string()
    };
    let trimmed = label.trim();
    if trimmed.eq_ignore_ascii_case("replacement") {
        throw_range_error(
            scope,
            &format!("The encoding label provided ('{label}') is invalid."),
        );
        return;
    }
    let Some(enc) = encoding_rs::Encoding::for_label(trimmed.as_bytes()) else {
        throw_range_error(
            scope,
            &format!("The encoding label provided ('{label}') is invalid."),
        );
        return;
    };
    if enc == encoding_rs::REPLACEMENT {
        throw_range_error(
            scope,
            &format!("The encoding label provided ('{label}') is invalid."),
        );
        return;
    }
    let mut fatal = false;
    let mut ignore_bom = false;
    if let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(1)) {
        fatal = get_obj_prop(scope, opts, "fatal").is_some_and(|v| v.boolean_value(scope));
        ignore_bom = get_obj_prop(scope, opts, "ignoreBOM").is_some_and(|v| v.boolean_value(scope));
    }

    let this = args.this();
    let id = next_object_id();
    let enc_name = enc.name().to_ascii_lowercase();
    let mut s = core_webidl::TextDecoderState {
        gc_slot_id: id,
        encoding: enc_name.clone(),
        fatal,
        ignore_bom,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::TEXT_DECODER_GC_TAG }, core_webidl::TextDecoderWrapper>(
        scope,
        this,
        core_webidl::TextDecoderWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    set_private_u64(scope, this, "__td_id__", id);
    set_private_str(scope, this, "__td_enc__", &enc_name);
    set_private_bool(scope, this, "__td_fatal__", fatal);
    set_private_bool(scope, this, "__td_ignore_bom__", ignore_bom);

    let aux = BuiltinsAuxHandle::ensure(scope);
    let decoder = if ignore_bom {
        enc.new_decoder_without_bom_handling()
    } else {
        enc.new_decoder_with_bom_removal()
    };
    aux.0
        .borrow_mut()
        .decoders
        .insert(id, (enc, fatal, ignore_bom, decoder));

    rv.set(this.into());
}

fn td_get_encoding(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s =
        get_private_str(scope, args.this(), "__td_enc__").unwrap_or_else(|| "utf-8".to_string());
    rv.set(v8_str(scope, &s).into());
}

fn td_get_fatal(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__td_fatal__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn td_get_ignore_bom(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__td_ignore_bom__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn td_decode(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(id) = get_private_u64(scope, args.this(), "__td_id__") else {
        throw_type_error(scope, "Illegal invocation");
        return;
    };
    let bytes = if args.length() >= 1 && !args.get(0).is_undefined() {
        let Some(b) = read_array_buffer_view_bytes(scope, args.get(0)) else {
            throw_type_error(
                scope,
                "Failed to execute 'decode': The provided value is not of type '(ArrayBuffer or ArrayBufferView)'.",
            );
            return;
        };
        b
    } else {
        Vec::new()
    };
    let stream = v8::Local::<v8::Object>::try_from(args.get(1))
        .ok()
        .and_then(|o| get_obj_prop(scope, o, "stream"))
        .is_some_and(|v| v.boolean_value(scope));

    let aux = BuiltinsAuxHandle::ensure(scope);
    let mut aux_b = aux.0.borrow_mut();
    let Some((enc, fatal, ignore_bom, dec)) = aux_b.decoders.get_mut(&id) else {
        return;
    };
    let mut out = String::with_capacity(
        dec.max_utf8_buffer_length(bytes.len())
            .unwrap_or(bytes.len() * 3 + 4),
    );
    let res = if *fatal {
        let (result, _) = dec.decode_to_string_without_replacement(&bytes, &mut out, !stream);
        match result {
            encoding_rs::DecoderResult::InputEmpty => Ok(out),
            encoding_rs::DecoderResult::OutputFull => Ok(out),
            encoding_rs::DecoderResult::Malformed(_, _) => Err(()),
        }
    } else {
        let _ = dec.decode_to_string(&bytes, &mut out, !stream);
        Ok(out)
    };
    if !stream {
        *dec = if *ignore_bom {
            enc.new_decoder_without_bom_handling()
        } else {
            enc.new_decoder_with_bom_removal()
        };
    }
    drop(aux_b);

    match res {
        Ok(s) => rv.set(v8_str(scope, &s).into()),
        Err(()) => throw_type_error(scope, "The encoded data was not valid."),
    }
}

// ============================================================================
// URL & URLSearchParams
// ============================================================================

fn create_usp_from_pairs<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    pairs: &[(String, String)],
    owner_url: Option<v8::Local<'_, v8::Object>>,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, "URLSearchParams")?;
    let obj = tmpl.instance_template(scope).new_instance(scope)?;
    init_usp_instance(scope, obj, pairs, owner_url);
    Some(obj)
}

fn init_usp_instance(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    pairs: &[(String, String)],
    owner_url: Option<v8::Local<'_, v8::Object>>,
) {
    let id = next_object_id();
    let mut s = core_webidl::URLSearchParamsState {
        gc_slot_id: id,
        size: pairs.len() as u32,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<
        { core_webidl::URL_SEARCH_PARAMS_GC_TAG },
        core_webidl::URLSearchParamsWrapper,
    >(
        scope,
        obj,
        core_webidl::URLSearchParamsWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    write_usp_pairs(scope, obj, pairs);
    if let Some(u) = owner_url {
        set_private_val(scope, obj, "__usp_url__", u.into());
    }
}

fn read_usp_pairs(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> Vec<(String, String)> {
    let encoded = get_private_str(scope, obj, "__usp_raw__").unwrap_or_default();
    url::form_urlencoded::parse(encoded.as_bytes())
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect()
}

fn serialize_usp_pairs(pairs: &[(String, String)]) -> String {
    let mut ser = url::form_urlencoded::Serializer::new(String::new());
    for (k, v) in pairs {
        ser.append_pair(k, v);
    }
    ser.finish()
}

fn write_usp_pairs(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    pairs: &[(String, String)],
) {
    let encoded = serialize_usp_pairs(pairs);
    set_private_str(scope, obj, "__usp_raw__", &encoded);
    if let Some(url_v) = get_private_val(scope, obj, "__usp_url__")
        && let Ok(url_obj) = v8::Local::<v8::Object>::try_from(url_v)
        && let Some(href) = get_private_str(scope, url_obj, "__url_href__")
        && let Ok(mut parsed) = url::Url::parse(&href)
    {
        parsed.set_query((!encoded.is_empty()).then_some(encoded.as_str()));
        set_private_str(scope, url_obj, "__url_href__", parsed.as_str());
    }
}

fn usp_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let mut pairs = Vec::new();
    if args.length() >= 1 && !args.get(0).is_undefined() {
        let init = args.get(0);
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(init) {
            for i in 0..arr.length() {
                if let Some(item_v) = arr.get_index(scope, i)
                    && let Ok(pair) = v8::Local::<v8::Array>::try_from(item_v)
                {
                    if pair.length() != 2 {
                        throw_type_error(
                            scope,
                            "URLSearchParams sequence pair must have length 2.",
                        );
                        return;
                    }
                    let k = pair
                        .get_index(scope, 0)
                        .map(|v| to_rust_string(scope, v))
                        .unwrap_or_default();
                    let v = pair
                        .get_index(scope, 1)
                        .map(|v| to_rust_string(scope, v))
                        .unwrap_or_default();
                    pairs.push((k, v));
                }
            }
        } else if init.is_object() && !init.is_string() {
            if let Ok(obj) = v8::Local::<v8::Object>::try_from(init)
                && let Some(keys) = obj.get_own_property_names(scope, Default::default())
            {
                for i in 0..keys.length() {
                    if let Some(kv) = keys.get_index(scope, i)
                        && let Some(vv) = obj.get(scope, kv)
                    {
                        pairs.push((to_rust_string(scope, kv), to_rust_string(scope, vv)));
                    }
                }
            }
        } else {
            let raw = to_rust_string(scope, init);
            let q = raw.strip_prefix('?').unwrap_or(&raw);
            pairs = url::form_urlencoded::parse(q.as_bytes())
                .map(|(k, v)| (k.into_owned(), v.into_owned()))
                .collect();
        }
    }
    let this = args.this();
    init_usp_instance(scope, this, &pairs, None);
    rv.set(this.into());
}

fn usp_get_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let pairs = read_usp_pairs(scope, args.this());
    rv.set(v8::Integer::new_from_unsigned(scope, pairs.len() as u32).into());
}

fn usp_append(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let k = to_rust_string(scope, args.get(0));
    let v = to_rust_string(scope, args.get(1));
    let mut pairs = read_usp_pairs(scope, this);
    pairs.push((k, v));
    write_usp_pairs(scope, this, &pairs);
}

fn usp_delete(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let k = to_rust_string(scope, args.get(0));
    let val_opt = (args.length() >= 2 && !args.get(1).is_undefined())
        .then(|| to_rust_string(scope, args.get(1)));
    let mut pairs = read_usp_pairs(scope, this);
    pairs.retain(|(pk, pv)| pk != &k || val_opt.as_ref().is_some_and(|v| pv != v));
    write_usp_pairs(scope, this, &pairs);
}

fn usp_get(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let k = to_rust_string(scope, args.get(0));
    let pairs = read_usp_pairs(scope, args.this());
    match pairs.into_iter().find(|(pk, _)| pk == &k) {
        Some((_, v)) => rv.set(v8_str(scope, &v).into()),
        None => rv.set(v8::null(scope).into()),
    }
}

fn usp_get_all(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let k = to_rust_string(scope, args.get(0));
    let pairs = read_usp_pairs(scope, args.this());
    let vals: Vec<String> = pairs
        .into_iter()
        .filter(|(pk, _)| pk == &k)
        .map(|(_, v)| v)
        .collect();
    let arr = v8::Array::new(scope, vals.len() as i32);
    for (i, v) in vals.iter().enumerate() {
        let s = v8_str(scope, v).into();
        let _ = arr.set_index(scope, i as u32, s);
    }
    rv.set(arr.into());
}

fn usp_has(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let k = to_rust_string(scope, args.get(0));
    let val_opt = (args.length() >= 2 && !args.get(1).is_undefined())
        .then(|| to_rust_string(scope, args.get(1)));
    let pairs = read_usp_pairs(scope, args.this());
    let found = pairs
        .iter()
        .any(|(pk, pv)| pk == &k && val_opt.as_ref().is_none_or(|v| pv == v));
    rv.set(v8::Boolean::new(scope, found).into());
}

fn usp_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let k = to_rust_string(scope, args.get(0));
    let v = to_rust_string(scope, args.get(1));
    let mut pairs = read_usp_pairs(scope, this);
    let mut replaced = false;
    let mut next = Vec::with_capacity(pairs.len() + 1);
    for (pk, pv) in pairs.drain(..) {
        if pk == k {
            if !replaced {
                next.push((k.clone(), v.clone()));
                replaced = true;
            }
        } else {
            next.push((pk, pv));
        }
    }
    if !replaced {
        next.push((k, v));
    }
    write_usp_pairs(scope, this, &next);
}

fn usp_sort(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    let mut pairs = read_usp_pairs(scope, this);
    pairs.sort_by(|a, b| a.0.encode_utf16().cmp(b.0.encode_utf16()));
    write_usp_pairs(scope, this, &pairs);
}

fn usp_to_string(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_private_str(scope, args.this(), "__usp_raw__").unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn usp_for_each(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(cb) = v8::Local::<v8::Function>::try_from(args.get(0)) else {
        return;
    };
    let this_arg = if args.length() >= 2 && !args.get(1).is_undefined() {
        args.get(1)
    } else {
        v8::undefined(scope).into()
    };
    let this = args.this();
    let pairs = read_usp_pairs(scope, this);
    for (k, v) in pairs {
        let kv = v8_str(scope, &k).into();
        let vv = v8_str(scope, &v).into();
        let _ = cb.call(scope, this_arg, &[vv, kv, this.into()]);
    }
}

fn usp_entries(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let pairs = read_usp_pairs(scope, args.this());
    let arr = v8::Array::new(scope, pairs.len() as i32);
    for (i, (k, v)) in pairs.iter().enumerate() {
        let p = v8::Array::new(scope, 2);
        let ks = v8_str(scope, k).into();
        let vs = v8_str(scope, v).into();
        let _ = p.set_index(scope, 0, ks);
        let _ = p.set_index(scope, 1, vs);
        let _ = arr.set_index(scope, i as u32, p.into());
    }
    rv.set(arr.into());
}

fn usp_keys(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let pairs = read_usp_pairs(scope, args.this());
    let arr = v8::Array::new(scope, pairs.len() as i32);
    for (i, (k, _)) in pairs.iter().enumerate() {
        let ks = v8_str(scope, k).into();
        let _ = arr.set_index(scope, i as u32, ks);
    }
    rv.set(arr.into());
}

fn usp_values(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let pairs = read_usp_pairs(scope, args.this());
    let arr = v8::Array::new(scope, pairs.len() as i32);
    for (i, (_, v)) in pairs.iter().enumerate() {
        let vs = v8_str(scope, v).into();
        let _ = arr.set_index(scope, i as u32, vs);
    }
    rv.set(arr.into());
}

fn parse_url_with_optional_base(
    input: &str,
    base: Option<&str>,
) -> Result<url::Url, url::ParseError> {
    if let Some(b) = base {
        let base_url = url::Url::parse(b)?;
        base_url.join(input)
    } else {
        url::Url::parse(input)
    }
}

fn init_url_instance(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
    parsed: &url::Url,
) {
    let id = next_object_id();
    let mut s = core_webidl::URLState {
        gc_slot_id: id,
        href: parsed.to_string(),
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(obj.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::URL_GC_TAG }, core_webidl::URLWrapper>(
        scope,
        obj,
        core_webidl::URLWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    set_private_str(scope, obj, "__url_href__", parsed.as_str());
    let pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    if let Some(usp) = create_usp_from_pairs(scope, &pairs, Some(obj)) {
        set_private_val(scope, obj, "__url_usp__", usp.into());
    }
}

fn url_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() || args.length() < 1 {
        throw_type_error(scope, "Failed to construct 'URL': 1 argument required.");
        return;
    }
    let raw = to_rust_string(scope, args.get(0));
    let base = (args.length() >= 2 && !args.get(1).is_undefined())
        .then(|| to_rust_string(scope, args.get(1)));
    let parsed = match parse_url_with_optional_base(&raw, base.as_deref()) {
        Ok(u) => u,
        Err(e) => {
            throw_type_error(scope, &format!("Invalid URL '{raw}': {e}"));
            return;
        }
    };
    let this = args.this();
    init_url_instance(scope, this, &parsed);
    rv.set(this.into());
}

fn url_static_can_parse(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    let base = (args.length() >= 2 && !args.get(1).is_undefined())
        .then(|| to_rust_string(scope, args.get(1)));
    let ok = parse_url_with_optional_base(&raw, base.as_deref()).is_ok();
    rv.set(v8::Boolean::new(scope, ok).into());
}

fn url_static_parse(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    let base = (args.length() >= 2 && !args.get(1).is_undefined())
        .then(|| to_rust_string(scope, args.get(1)));
    let Ok(parsed) = parse_url_with_optional_base(&raw, base.as_deref()) else {
        rv.set(v8::null(scope).into());
        return;
    };
    if let Some(reg_w) = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()
        && let Some(tmpl) = reg_w.0.get(scope, "URL")
        && let Some(obj) = tmpl.instance_template(scope).new_instance(scope)
    {
        init_url_instance(scope, obj, &parsed);
        rv.set(obj.into());
        return;
    }
    rv.set(v8::null(scope).into());
}

fn read_url(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>) -> Option<url::Url> {
    let href = get_private_str(scope, obj, "__url_href__")?;
    url::Url::parse(&href).ok()
}

fn update_url(scope: &mut v8::PinScope<'_, '_>, obj: v8::Local<'_, v8::Object>, parsed: &url::Url) {
    set_private_str(scope, obj, "__url_href__", parsed.as_str());
    if let Some(usp_v) = get_private_val(scope, obj, "__url_usp__")
        && let Ok(usp) = v8::Local::<v8::Object>::try_from(usp_v)
    {
        let q = parsed.query().unwrap_or("");
        set_private_str(scope, usp, "__usp_raw__", q);
    }
}

fn url_get_href(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = get_private_str(scope, args.this(), "__url_href__").unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_href(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let raw = to_rust_string(scope, args.get(0));
    match url::Url::parse(&raw) {
        Ok(u) => update_url(scope, args.this(), &u),
        Err(e) => throw_type_error(scope, &format!("Invalid URL: {e}")),
    }
}
fn url_get_origin(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .map(|u| u.origin().ascii_serialization())
        .unwrap_or_else(|| "null".to_string());
    rv.set(v8_str(scope, &s).into());
}
fn url_get_protocol(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .map(|u| format!("{}:", u.scheme()))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_protocol(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this()) {
        let raw = to_rust_string(scope, args.get(0));
        let _ = u.set_scheme(raw.trim_end_matches(':'));
        update_url(scope, args.this(), &u);
    }
}
fn url_get_username(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .map(|u| u.username().to_string())
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_username(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this()) {
        let _ = u.set_username(&to_rust_string(scope, args.get(0)));
        update_url(scope, args.this(), &u);
    }
}
fn url_get_password(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .and_then(|u| u.password().map(str::to_string))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_password(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this()) {
        let p = to_rust_string(scope, args.get(0));
        let _ = u.set_password((!p.is_empty()).then_some(p.as_str()));
        update_url(scope, args.this(), &u);
    }
}
fn url_get_host(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .map(|u| match u.port() {
            Some(p) => format!("{}:{p}", u.host_str().unwrap_or("")),
            None => u.host_str().unwrap_or("").to_string(),
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_host(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this()) {
        let raw = to_rust_string(scope, args.get(0));
        let (h, p) = match raw.split_once(':') {
            Some((h, p)) => (h, p.parse::<u16>().ok()),
            None => (raw.as_str(), None),
        };
        if u.set_host(Some(h)).is_ok() {
            let _ = u.set_port(p);
            update_url(scope, args.this(), &u);
        }
    }
}
fn url_get_hostname(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_hostname(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this())
        && u.set_host(Some(&to_rust_string(scope, args.get(0))))
            .is_ok()
    {
        update_url(scope, args.this(), &u);
    }
}
fn url_get_port(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .and_then(|u| u.port().map(|p| p.to_string()))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_port(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this()) {
        let raw = to_rust_string(scope, args.get(0));
        let p = if raw.is_empty() {
            None
        } else {
            raw.parse::<u16>().ok()
        };
        let _ = u.set_port(p);
        update_url(scope, args.this(), &u);
    }
}
fn url_get_pathname(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .map(|u| u.path().to_string())
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_pathname(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this()) {
        u.set_path(&to_rust_string(scope, args.get(0)));
        update_url(scope, args.this(), &u);
    }
}
fn url_get_search(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .and_then(|u| u.query().filter(|q| !q.is_empty()).map(|q| format!("?{q}")))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_search(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this()) {
        let raw = to_rust_string(scope, args.get(0));
        let q = raw.strip_prefix('?').unwrap_or(&raw);
        u.set_query((!q.is_empty()).then_some(q));
        update_url(scope, args.this(), &u);
    }
}
fn url_get_search_params(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__url_usp__") {
        rv.set(v);
    }
}
fn url_get_hash(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let s = read_url(scope, args.this())
        .and_then(|u| {
            u.fragment()
                .filter(|f| !f.is_empty())
                .map(|f| format!("#{f}"))
        })
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}
fn url_set_hash(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(mut u) = read_url(scope, args.this()) {
        let raw = to_rust_string(scope, args.get(0));
        let h = raw.strip_prefix('#').unwrap_or(&raw);
        u.set_fragment((!h.is_empty()).then_some(h));
        update_url(scope, args.this(), &u);
    }
}

// ============================================================================
// URLPattern (urlpattern 0.3.0)
// ============================================================================

fn extract_urlpattern_string_or_init(
    scope: &mut v8::PinScope<'_, '_>,
    val: v8::Local<'_, v8::Value>,
) -> urlpattern::quirks::StringOrInit {
    if val.is_string() {
        return urlpattern::quirks::StringOrInit::String(to_rust_string(scope, val));
    }
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(val) {
        let get_opt = |scope: &mut v8::PinScope<'_, '_>, name: &str| -> Option<String> {
            get_obj_prop(scope, obj, name).map(|v| to_rust_string(scope, v))
        };
        return urlpattern::quirks::StringOrInit::Init(urlpattern::quirks::UrlPatternInit {
            protocol: get_opt(scope, "protocol"),
            username: get_opt(scope, "username"),
            password: get_opt(scope, "password"),
            hostname: get_opt(scope, "hostname"),
            port: get_opt(scope, "port"),
            pathname: get_opt(scope, "pathname"),
            search: get_opt(scope, "search"),
            hash: get_opt(scope, "hash"),
            base_url: get_opt(scope, "baseURL"),
        });
    }
    urlpattern::quirks::StringOrInit::Init(Default::default())
}

fn urlpattern_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let input = if args.length() >= 1 && !args.get(0).is_undefined() {
        extract_urlpattern_string_or_init(scope, args.get(0))
    } else {
        urlpattern::quirks::StringOrInit::Init(Default::default())
    };
    let mut base_url: Option<String> = None;
    let mut ignore_case = false;
    if args.length() >= 2 && !args.get(1).is_undefined() {
        if args.get(1).is_object() && !args.get(1).is_string() {
            if let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(1)) {
                ignore_case =
                    get_obj_prop(scope, opts, "ignoreCase").is_some_and(|v| v.boolean_value(scope));
            }
        } else {
            base_url = Some(to_rust_string(scope, args.get(1)));
        }
    }
    if args.length() >= 3
        && let Ok(opts) = v8::Local::<v8::Object>::try_from(args.get(2))
    {
        ignore_case =
            get_obj_prop(scope, opts, "ignoreCase").is_some_and(|v| v.boolean_value(scope));
    }

    let init = match urlpattern::quirks::process_construct_pattern_input(input, base_url.as_deref())
    {
        Ok(i) => i,
        Err(e) => {
            throw_type_error(scope, &format!("Invalid URLPattern input: {e}"));
            return;
        }
    };
    let pattern =
        match urlpattern::UrlPattern::parse(init, urlpattern::UrlPatternOptions { ignore_case }) {
            Ok(p) => p,
            Err(e) => {
                throw_type_error(scope, &format!("Failed to parse URLPattern: {e}"));
                return;
            }
        };

    let this = args.this();
    let id = next_object_id();
    let mut s = core_webidl::URLPatternState {
        gc_slot_id: id,
        protocol: pattern.protocol().to_string(),
        username: pattern.username().to_string(),
        password: pattern.password().to_string(),
        hostname: pattern.hostname().to_string(),
        port: pattern.port().to_string(),
        pathname: pattern.pathname().to_string(),
        search: pattern.search().to_string(),
        hash: pattern.hash().to_string(),
        has_reg_exp_groups: pattern.has_regexp_groups(),
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::URL_PATTERN_GC_TAG }, core_webidl::URLPatternWrapper>(
        scope,
        this,
        core_webidl::URLPatternWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    set_private_u64(scope, this, "__up_id__", id);
    BuiltinsAuxHandle::ensure(scope)
        .0
        .borrow_mut()
        .patterns
        .insert(id, pattern);
    rv.set(this.into());
}

fn urlpattern_test(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(id) = get_private_u64(scope, args.this(), "__up_id__") else {
        return;
    };
    let input = if args.length() >= 1 && !args.get(0).is_undefined() {
        extract_urlpattern_string_or_init(scope, args.get(0))
    } else {
        urlpattern::quirks::StringOrInit::Init(Default::default())
    };
    let base_url = (args.length() >= 2 && !args.get(1).is_undefined())
        .then(|| to_rust_string(scope, args.get(1)));
    let match_input = match urlpattern::quirks::process_match_input(input, base_url.as_deref()) {
        Ok(Some((m, _))) => m,
        Ok(None) => {
            rv.set(v8::Boolean::new(scope, false).into());
            return;
        }
        Err(e) => {
            throw_type_error(scope, &format!("Invalid URLPattern match input: {e}"));
            return;
        }
    };
    let aux = BuiltinsAuxHandle::ensure(scope);
    let aux_b = aux.0.borrow();
    let Some(pat) = aux_b.patterns.get(&id) else {
        return;
    };
    let ok = pat.test(match_input).unwrap_or(false);
    rv.set(v8::Boolean::new(scope, ok).into());
}

fn component_res_to_v8<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    comp: &urlpattern::UrlPatternComponentResult,
) -> v8::Local<'s, v8::Object> {
    let obj = v8::Object::new(scope);
    let inp = v8_str(scope, &comp.input).into();
    set_obj_prop(scope, obj, "input", inp);
    let groups = v8::Object::new(scope);
    for (k, v) in &comp.groups {
        let val: v8::Local<v8::Value> = match v {
            Some(s) => v8_str(scope, s).into(),
            None => v8::undefined(scope).into(),
        };
        set_obj_prop(scope, groups, k, val);
    }
    set_obj_prop(scope, obj, "groups", groups.into());
    obj
}

fn urlpattern_exec(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(id) = get_private_u64(scope, args.this(), "__up_id__") else {
        return;
    };
    let input = if args.length() >= 1 && !args.get(0).is_undefined() {
        extract_urlpattern_string_or_init(scope, args.get(0))
    } else {
        urlpattern::quirks::StringOrInit::Init(Default::default())
    };
    let base_url = (args.length() >= 2 && !args.get(1).is_undefined())
        .then(|| to_rust_string(scope, args.get(1)));
    let match_input = match urlpattern::quirks::process_match_input(input, base_url.as_deref()) {
        Ok(Some((m, _))) => m,
        Ok(None) => {
            rv.set(v8::null(scope).into());
            return;
        }
        Err(e) => {
            throw_type_error(scope, &format!("Invalid URLPattern match input: {e}"));
            return;
        }
    };
    let aux = BuiltinsAuxHandle::ensure(scope);
    let exec_res = {
        let aux_b = aux.0.borrow();
        let Some(pat) = aux_b.patterns.get(&id) else {
            return;
        };
        pat.exec(match_input)
    };
    match exec_res {
        Ok(Some(res)) => {
            let out = v8::Object::new(scope);
            let inputs_arr = v8::Array::new(scope, 1);
            if args.length() >= 1 {
                let _ = inputs_arr.set_index(scope, 0, args.get(0));
            }
            set_obj_prop(scope, out, "inputs", inputs_arr.into());
            for (name, comp) in [
                ("protocol", &res.protocol),
                ("username", &res.username),
                ("password", &res.password),
                ("hostname", &res.hostname),
                ("port", &res.port),
                ("pathname", &res.pathname),
                ("search", &res.search),
                ("hash", &res.hash),
            ] {
                let c = component_res_to_v8(scope, comp);
                set_obj_prop(scope, out, name, c.into());
            }
            rv.set(out.into());
        }
        Ok(None) => rv.set(v8::null(scope).into()),
        Err(e) => throw_type_error(scope, &format!("URLPattern exec error: {e}")),
    }
}

macro_rules! up_comp_getter {
    ($fn_name:ident, $field:ident) => {
        fn $fn_name(
            scope: &mut v8::PinScope<'_, '_>,
            args: v8::FunctionCallbackArguments,
            mut rv: v8::ReturnValue,
        ) {
            let s = core_webidl::with_url_pattern_state(scope, args.this(), |st| st.$field.clone())
                .unwrap_or_default();
            rv.set(v8_str(scope, &s).into());
        }
    };
}
up_comp_getter!(up_get_protocol, protocol);
up_comp_getter!(up_get_username, username);
up_comp_getter!(up_get_password, password);
up_comp_getter!(up_get_hostname, hostname);
up_comp_getter!(up_get_port, port);
up_comp_getter!(up_get_pathname, pathname);
up_comp_getter!(up_get_search, search);
up_comp_getter!(up_get_hash, hash);

fn up_get_has_regexp_groups(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = core_webidl::with_url_pattern_state(scope, args.this(), |st| st.has_reg_exp_groups)
        .unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

// ============================================================================
// Clean-room WHATWG Streams
// ============================================================================

fn register_stream_templates(scope: &mut v8::PinScope<'_, '_>, reg: &mut TemplateRegistry) {
    // ByteLengthQueuingStrategy & CountQueuingStrategy
    let bl_tmpl = v8::FunctionTemplate::new(scope, byte_len_qs_ctor);
    bl_tmpl.set_class_name(v8_str(scope, "ByteLengthQueuingStrategy"));
    let bl_proto = bl_tmpl.prototype_template(scope);
    set_proto_accessor(scope, bl_proto, "highWaterMark", qs_get_hwm);
    set_proto_method(scope, bl_proto, "size", bl_qs_size);
    reg.register(scope, "ByteLengthQueuingStrategy", bl_tmpl);

    let cnt_tmpl = v8::FunctionTemplate::new(scope, count_qs_ctor);
    cnt_tmpl.set_class_name(v8_str(scope, "CountQueuingStrategy"));
    let cnt_proto = cnt_tmpl.prototype_template(scope);
    set_proto_accessor(scope, cnt_proto, "highWaterMark", qs_get_hwm);
    set_proto_method(scope, cnt_proto, "size", count_qs_size);
    reg.register(scope, "CountQueuingStrategy", cnt_tmpl);

    // ReadableStreamDefaultController
    let rdc_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    rdc_tmpl.set_class_name(v8_str(scope, "ReadableStreamDefaultController"));
    let rdc_proto = rdc_tmpl.prototype_template(scope);
    set_proto_accessor(scope, rdc_proto, "desiredSize", rdc_get_desired_size);
    set_proto_method(scope, rdc_proto, "close", rdc_close);
    set_proto_method(scope, rdc_proto, "enqueue", rdc_enqueue);
    set_proto_method(scope, rdc_proto, "error", rdc_error);
    reg.register(scope, "ReadableStreamDefaultController", rdc_tmpl);

    // ReadableByteStreamController
    let rbc_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    rbc_tmpl.set_class_name(v8_str(scope, "ReadableByteStreamController"));
    let rbc_proto = rbc_tmpl.prototype_template(scope);
    set_proto_accessor(scope, rbc_proto, "byobRequest", rbc_get_byob_request);
    set_proto_accessor(scope, rbc_proto, "desiredSize", rdc_get_desired_size);
    set_proto_method(scope, rbc_proto, "close", rdc_close);
    set_proto_method(scope, rbc_proto, "enqueue", rdc_enqueue);
    set_proto_method(scope, rbc_proto, "error", rdc_error);
    reg.register(scope, "ReadableByteStreamController", rbc_tmpl);

    // ReadableStreamBYOBRequest
    let byob_req_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    byob_req_tmpl.set_class_name(v8_str(scope, "ReadableStreamBYOBRequest"));
    let byob_req_proto = byob_req_tmpl.prototype_template(scope);
    set_proto_accessor(scope, byob_req_proto, "view", byob_req_get_view);
    set_proto_method(scope, byob_req_proto, "respond", byob_req_respond);
    set_proto_method(
        scope,
        byob_req_proto,
        "respondWithNewView",
        byob_req_respond_with_new_view,
    );
    reg.register(scope, "ReadableStreamBYOBRequest", byob_req_tmpl);

    // ReadableStreamDefaultReader
    let rdr_tmpl = v8::FunctionTemplate::new(scope, rdr_ctor);
    rdr_tmpl.set_class_name(v8_str(scope, "ReadableStreamDefaultReader"));
    let rdr_proto = rdr_tmpl.prototype_template(scope);
    set_proto_accessor(scope, rdr_proto, "closed", reader_get_closed);
    set_proto_method(scope, rdr_proto, "read", rdr_read);
    set_proto_method(scope, rdr_proto, "releaseLock", reader_release_lock);
    set_proto_method(scope, rdr_proto, "cancel", reader_cancel);
    reg.register(scope, "ReadableStreamDefaultReader", rdr_tmpl);

    // ReadableStreamBYOBReader
    let byob_rdr_tmpl = v8::FunctionTemplate::new(scope, byob_rdr_ctor);
    byob_rdr_tmpl.set_class_name(v8_str(scope, "ReadableStreamBYOBReader"));
    let byob_rdr_proto = byob_rdr_tmpl.prototype_template(scope);
    set_proto_accessor(scope, byob_rdr_proto, "closed", reader_get_closed);
    set_proto_method(scope, byob_rdr_proto, "read", byob_rdr_read);
    set_proto_method(scope, byob_rdr_proto, "releaseLock", reader_release_lock);
    set_proto_method(scope, byob_rdr_proto, "cancel", reader_cancel);
    reg.register(scope, "ReadableStreamBYOBReader", byob_rdr_tmpl);

    // ReadableStream
    let rs_tmpl = v8::FunctionTemplate::new(scope, readable_stream_ctor);
    rs_tmpl.set_class_name(v8_str(scope, "ReadableStream"));
    let rs_proto = rs_tmpl.prototype_template(scope);
    set_proto_accessor(scope, rs_proto, "locked", rs_get_locked);
    set_proto_method(scope, rs_proto, "cancel", rs_cancel);
    set_proto_method(scope, rs_proto, "getReader", rs_get_reader);
    set_proto_method(scope, rs_proto, "pipeThrough", rs_pipe_through);
    set_proto_method(scope, rs_proto, "pipeTo", rs_pipe_to);
    set_proto_method(scope, rs_proto, "tee", rs_tee);
    reg.register(scope, "ReadableStream", rs_tmpl);

    // WritableStreamDefaultController
    let wdc_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    wdc_tmpl.set_class_name(v8_str(scope, "WritableStreamDefaultController"));
    let wdc_proto = wdc_tmpl.prototype_template(scope);
    set_proto_method(scope, wdc_proto, "error", wdc_error);
    reg.register(scope, "WritableStreamDefaultController", wdc_tmpl);

    // WritableStreamDefaultWriter
    let wdw_tmpl = v8::FunctionTemplate::new(scope, wdw_ctor);
    wdw_tmpl.set_class_name(v8_str(scope, "WritableStreamDefaultWriter"));
    let wdw_proto = wdw_tmpl.prototype_template(scope);
    set_proto_accessor(scope, wdw_proto, "closed", wdw_get_closed);
    set_proto_accessor(scope, wdw_proto, "desiredSize", wdw_get_desired_size);
    set_proto_accessor(scope, wdw_proto, "ready", wdw_get_ready);
    set_proto_method(scope, wdw_proto, "abort", wdw_abort);
    set_proto_method(scope, wdw_proto, "close", wdw_close);
    set_proto_method(scope, wdw_proto, "releaseLock", wdw_release_lock);
    set_proto_method(scope, wdw_proto, "write", wdw_write);
    reg.register(scope, "WritableStreamDefaultWriter", wdw_tmpl);

    // WritableStream
    let ws_tmpl = v8::FunctionTemplate::new(scope, writable_stream_ctor);
    ws_tmpl.set_class_name(v8_str(scope, "WritableStream"));
    let ws_proto = ws_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ws_proto, "locked", ws_get_locked);
    set_proto_method(scope, ws_proto, "abort", ws_abort);
    set_proto_method(scope, ws_proto, "close", ws_close);
    set_proto_method(scope, ws_proto, "getWriter", ws_get_writer);
    reg.register(scope, "WritableStream", ws_tmpl);

    // TransformStreamDefaultController
    let tsc_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    tsc_tmpl.set_class_name(v8_str(scope, "TransformStreamDefaultController"));
    let tsc_proto = tsc_tmpl.prototype_template(scope);
    set_proto_accessor(scope, tsc_proto, "desiredSize", tsc_get_desired_size);
    set_proto_method(scope, tsc_proto, "enqueue", tsc_enqueue);
    set_proto_method(scope, tsc_proto, "error", tsc_error);
    set_proto_method(scope, tsc_proto, "terminate", tsc_terminate);
    reg.register(scope, "TransformStreamDefaultController", tsc_tmpl);

    // TransformStream
    let ts_tmpl = v8::FunctionTemplate::new(scope, transform_stream_ctor);
    ts_tmpl.set_class_name(v8_str(scope, "TransformStream"));
    let ts_proto = ts_tmpl.prototype_template(scope);
    set_proto_accessor(scope, ts_proto, "readable", ts_get_readable);
    set_proto_accessor(scope, ts_proto, "writable", ts_get_writable);
    reg.register(scope, "TransformStream", ts_tmpl);
}

fn byte_len_qs_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Ok(init) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "ByteLengthQueuingStrategy requires an init object.");
        return;
    };
    let hwm = get_obj_prop(scope, init, "highWaterMark")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(f64::NAN);
    if hwm.is_nan() {
        throw_type_error(scope, "highWaterMark is required.");
        return;
    }
    let this = args.this();
    let v = v8::Number::new(scope, hwm).into();
    set_private_val(scope, this, "__qs_hwm__", v);
    rv.set(this.into());
}

fn count_qs_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Ok(init) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "CountQueuingStrategy requires an init object.");
        return;
    };
    let hwm = get_obj_prop(scope, init, "highWaterMark")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(f64::NAN);
    if hwm.is_nan() {
        throw_type_error(scope, "highWaterMark is required.");
        return;
    }
    let this = args.this();
    let v = v8::Number::new(scope, hwm).into();
    set_private_val(scope, this, "__qs_hwm__", v);
    rv.set(this.into());
}

fn qs_get_hwm(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__qs_hwm__")
        .unwrap_or_else(|| v8::Number::new(scope, 1.0).into());
    rv.set(v);
}

fn bl_qs_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| get_obj_prop(scope, o, "byteLength"))
        .unwrap_or_else(|| v8::undefined(scope).into());
    rv.set(v);
}

fn count_qs_size(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::Integer::new(scope, 1).into());
}

fn instantiate_template<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    name: &str,
) -> Option<v8::Local<'s, v8::Object>> {
    let reg_w = scope
        .get_slot::<crate::core_dom::event_target::TemplateRegistryWrapper>()
        .cloned()?;
    let tmpl = reg_w.0.get(scope, name)?;
    tmpl.instance_template(scope).new_instance(scope)
}

fn make_read_result<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    value: v8::Local<'_, v8::Value>,
    done: bool,
) -> v8::Local<'s, v8::Object> {
    let obj = v8::Object::new(scope);
    set_obj_prop(scope, obj, "value", value);
    let dv = v8::Boolean::new(scope, done).into();
    set_obj_prop(scope, obj, "done", dv);
    obj
}

fn resolved_promise<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    val: v8::Local<'_, v8::Value>,
) -> v8::Local<'s, v8::Value> {
    if let Some(res) = v8::PromiseResolver::new(scope) {
        res.resolve(scope, val);
        return res.get_promise(scope).into();
    }
    v8::undefined(scope).into()
}

fn rejected_promise<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    err: v8::Local<'_, v8::Value>,
) -> v8::Local<'s, v8::Value> {
    if let Some(res) = v8::PromiseResolver::new(scope) {
        res.reject(scope, err);
        return res.get_promise(scope).into();
    }
    v8::undefined(scope).into()
}

fn init_readable_stream_obj(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    source_opt: Option<v8::Local<'_, v8::Object>>,
    hwm: f64,
) {
    let id = next_object_id();
    let mut s = core_webidl::ReadableStreamState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::READABLE_STREAM_GC_TAG }, core_webidl::ReadableStreamWrapper>(
        scope,
        this,
        core_webidl::ReadableStreamWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    let is_bytes = source_opt
        .and_then(|src| get_obj_prop(scope, src, "type"))
        .is_some_and(|v| to_rust_string(scope, v) == "bytes");

    set_private_str(scope, this, "__rs_state__", "readable"); // readable | closed | errored
    set_private_bool(scope, this, "__rs_locked__", false);
    set_private_bool(scope, this, "__rs_bytes__", is_bytes);
    let hwm_v = v8::Number::new(scope, hwm).into();
    set_private_val(scope, this, "__rs_hwm__", hwm_v);
    let queue = v8::Array::new(scope, 0);
    set_private_val(scope, this, "__rs_queue__", queue.into());
    let pending_reads = v8::Array::new(scope, 0);
    set_private_val(scope, this, "__rs_pending_reads__", pending_reads.into());

    let ctrl_name = if is_bytes {
        "ReadableByteStreamController"
    } else {
        "ReadableStreamDefaultController"
    };
    if let Some(ctrl) = instantiate_template(scope, ctrl_name) {
        set_private_val(scope, ctrl, "__rc_stream__", this.into());
        set_private_val(scope, this, "__rs_ctrl__", ctrl.into());
        if let Some(src) = source_opt {
            set_private_val(scope, this, "__rs_source__", src.into());
            if let Some(start_v) = get_obj_prop(scope, src, "start")
                && let Ok(start_fn) = v8::Local::<v8::Function>::try_from(start_v)
            {
                let _ = start_fn.call(scope, src.into(), &[ctrl.into()]);
            }
        }
    }
}

fn readable_stream_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let src = v8::Local::<v8::Object>::try_from(args.get(0)).ok();
    let hwm = v8::Local::<v8::Object>::try_from(args.get(1))
        .ok()
        .and_then(|o| get_obj_prop(scope, o, "highWaterMark"))
        .and_then(|v| v.number_value(scope))
        .unwrap_or(1.0);
    let this = args.this();
    init_readable_stream_obj(scope, this, src, hwm);
    rv.set(this.into());
}

fn rs_get_locked(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__rs_locked__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn make_deferred<'s>(
    scope: &mut v8::PinScope<'s, '_>,
) -> Option<(v8::Local<'s, v8::Promise>, v8::Local<'s, v8::Object>)> {
    let global = scope.get_current_context().global(scope);
    let promise_ctor = get_obj_prop(scope, global, "Promise")
        .and_then(|v| v8::Local::<v8::Object>::try_from(v).ok())?;
    let with_res_fn = get_obj_prop(scope, promise_ctor, "withResolvers")
        .and_then(|v| v8::Local::<v8::Function>::try_from(v).ok())?;
    let res_val = with_res_fn.call(scope, promise_ctor.into(), &[])?;
    let res_obj = v8::Local::<v8::Object>::try_from(res_val).ok()?;
    let p_val = get_obj_prop(scope, res_obj, "promise")?;
    let promise = v8::Local::<v8::Promise>::try_from(p_val).ok()?;
    Some((promise, res_obj))
}

fn settle_deferred(
    scope: &mut v8::PinScope<'_, '_>,
    deferred_val: v8::Local<'_, v8::Value>,
    method: &str,
    arg: v8::Local<'_, v8::Value>,
) {
    if let Ok(obj) = v8::Local::<v8::Object>::try_from(deferred_val)
        && let Some(fn_v) = get_obj_prop(scope, obj, method)
        && let Ok(func) = v8::Local::<v8::Function>::try_from(fn_v)
    {
        let undef = v8::undefined(scope).into();
        let _ = func.call(scope, undef, &[arg]);
    }
}

fn rs_enqueue_chunk(
    scope: &mut v8::PinScope<'_, '_>,
    stream: v8::Local<'_, v8::Object>,
    chunk: v8::Local<'_, v8::Value>,
) {
    let state = get_private_str(scope, stream, "__rs_state__").unwrap_or_default();
    if state != "readable" {
        return;
    }
    // Check if there is a waiting read() resolver.
    if let Some(pr_v) = get_private_val(scope, stream, "__rs_pending_reads__")
        && let Ok(pr) = v8::Local::<v8::Array>::try_from(pr_v)
        && pr.length() > 0
        && let Some(first) = pr.get_index(scope, 0)
    {
        // Pop front
        let next_pr = v8::Array::new(scope, (pr.length() - 1) as i32);
        for i in 1..pr.length() {
            if let Some(item) = pr.get_index(scope, i) {
                let _ = next_pr.set_index(scope, i - 1, item);
            }
        }
        set_private_val(scope, stream, "__rs_pending_reads__", next_pr.into());
        let rr = make_read_result(scope, chunk, false);
        settle_deferred(scope, first, "resolve", rr.into());
        return;
    }
    if let Some(q_v) = get_private_val(scope, stream, "__rs_queue__")
        && let Ok(q) = v8::Local::<v8::Array>::try_from(q_v)
    {
        let idx = q.length();
        let _ = q.set_index(scope, idx, chunk);
    }
}

fn rs_close_stream(scope: &mut v8::PinScope<'_, '_>, stream: v8::Local<'_, v8::Object>) {
    let state = get_private_str(scope, stream, "__rs_state__").unwrap_or_default();
    if state != "readable" {
        return;
    }
    set_private_str(scope, stream, "__rs_state__", "closed");
    if let Some(pr_v) = get_private_val(scope, stream, "__rs_pending_reads__")
        && let Ok(pr) = v8::Local::<v8::Array>::try_from(pr_v)
    {
        for i in 0..pr.length() {
            if let Some(item) = pr.get_index(scope, i) {
                let undef = v8::undefined(scope).into();
                let rr = make_read_result(scope, undef, true);
                settle_deferred(scope, item, "resolve", rr.into());
            }
        }
        let empty = v8::Array::new(scope, 0);
        set_private_val(scope, stream, "__rs_pending_reads__", empty.into());
    }
    if let Some(rdr_v) = get_private_val(scope, stream, "__rs_reader__")
        && let Ok(rdr) = v8::Local::<v8::Object>::try_from(rdr_v)
        && let Some(c_res_v) = get_private_val(scope, rdr, "__rdr_closed_resolver__")
    {
        let undef = v8::undefined(scope).into();
        settle_deferred(scope, c_res_v, "resolve", undef);
    }
}

fn rs_error_stream(
    scope: &mut v8::PinScope<'_, '_>,
    stream: v8::Local<'_, v8::Object>,
    err: v8::Local<'_, v8::Value>,
) {
    set_private_str(scope, stream, "__rs_state__", "errored");
    set_private_val(scope, stream, "__rs_err__", err);
    if let Some(pr_v) = get_private_val(scope, stream, "__rs_pending_reads__")
        && let Ok(pr) = v8::Local::<v8::Array>::try_from(pr_v)
    {
        for i in 0..pr.length() {
            if let Some(item) = pr.get_index(scope, i) {
                settle_deferred(scope, item, "reject", err);
            }
        }
        let empty = v8::Array::new(scope, 0);
        set_private_val(scope, stream, "__rs_pending_reads__", empty.into());
    }
    if let Some(rdr_v) = get_private_val(scope, stream, "__rs_reader__")
        && let Ok(rdr) = v8::Local::<v8::Object>::try_from(rdr_v)
        && let Some(c_res_v) = get_private_val(scope, rdr, "__rdr_closed_resolver__")
    {
        settle_deferred(scope, c_res_v, "reject", err);
    }
}

fn rdc_get_desired_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(stream_v) = get_private_val(scope, args.this(), "__rc_stream__") else {
        return;
    };
    let Ok(stream) = v8::Local::<v8::Object>::try_from(stream_v) else {
        return;
    };
    let state = get_private_str(scope, stream, "__rs_state__").unwrap_or_default();
    if state == "closed" {
        rv.set(v8::Number::new(scope, 0.0).into());
        return;
    }
    if state == "errored" {
        rv.set(v8::null(scope).into());
        return;
    }
    let hwm = get_private_val(scope, stream, "__rs_hwm__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(1.0);
    let q_len = get_private_val(scope, stream, "__rs_queue__")
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
        .map(|a| a.length() as f64)
        .unwrap_or(0.0);
    rv.set(v8::Number::new(scope, hwm - q_len).into());
}

fn rdc_enqueue(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(sv) = get_private_val(scope, args.this(), "__rc_stream__")
        && let Ok(stream) = v8::Local::<v8::Object>::try_from(sv)
    {
        rs_enqueue_chunk(scope, stream, args.get(0));
    }
}

fn rdc_close(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(sv) = get_private_val(scope, args.this(), "__rc_stream__")
        && let Ok(stream) = v8::Local::<v8::Object>::try_from(sv)
    {
        rs_close_stream(scope, stream);
    }
}

fn rdc_error(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(sv) = get_private_val(scope, args.this(), "__rc_stream__")
        && let Ok(stream) = v8::Local::<v8::Object>::try_from(sv)
    {
        rs_error_stream(scope, stream, args.get(0));
    }
}

fn rbc_get_byob_request(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::null(scope).into());
}

fn byob_req_get_view(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8::null(scope).into());
}
fn byob_req_respond(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}
fn byob_req_respond_with_new_view(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}

fn rs_get_reader(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if get_private_bool(scope, this, "__rs_locked__").unwrap_or(false) {
        throw_type_error(scope, "ReadableStream is locked to a reader.");
        return;
    }
    let is_byob = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| get_obj_prop(scope, o, "mode"))
        .is_some_and(|v| to_rust_string(scope, v) == "byob");
    let ctor_name = if is_byob {
        if !get_private_bool(scope, this, "__rs_bytes__").unwrap_or(false) {
            throw_type_error(scope, "BYOB reader requires a byte stream.");
            return;
        }
        "ReadableStreamBYOBReader"
    } else {
        "ReadableStreamDefaultReader"
    };
    if let Some(rdr) = instantiate_template(scope, ctor_name) {
        attach_reader_to_stream(scope, rdr, this);
        rv.set(rdr.into());
    }
}

fn attach_reader_to_stream(
    scope: &mut v8::PinScope<'_, '_>,
    reader: v8::Local<'_, v8::Object>,
    stream: v8::Local<'_, v8::Object>,
) {
    set_private_bool(scope, stream, "__rs_locked__", true);
    set_private_val(scope, stream, "__rs_reader__", reader.into());
    set_private_val(scope, reader, "__rdr_stream__", stream.into());
    if let Some((p, c_res)) = make_deferred(scope) {
        set_private_val(scope, reader, "__rdr_closed_resolver__", c_res.into());
        set_private_val(scope, reader, "__rdr_closed_promise__", p.into());
        let state = get_private_str(scope, stream, "__rs_state__").unwrap_or_default();
        if state == "closed" {
            let undef = v8::undefined(scope).into();
            settle_deferred(scope, c_res.into(), "resolve", undef);
        } else if state == "errored"
            && let Some(err) = get_private_val(scope, stream, "__rs_err__")
        {
            settle_deferred(scope, c_res.into(), "reject", err);
        }
    }
}

fn rdr_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Ok(stream) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'ReadableStream'.");
        return;
    };
    if get_private_bool(scope, stream, "__rs_locked__").unwrap_or(false) {
        throw_type_error(scope, "ReadableStream is locked.");
        return;
    }
    let this = args.this();
    attach_reader_to_stream(scope, this, stream);
    rv.set(this.into());
}

fn byob_rdr_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Ok(stream) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'ReadableStream'.");
        return;
    };
    if get_private_bool(scope, stream, "__rs_locked__").unwrap_or(false)
        || !get_private_bool(scope, stream, "__rs_bytes__").unwrap_or(false)
    {
        throw_type_error(scope, "ReadableStream cannot acquire BYOB reader.");
        return;
    }
    let this = args.this();
    attach_reader_to_stream(scope, this, stream);
    rv.set(this.into());
}

fn reader_get_closed(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__rdr_closed_promise__")
        .unwrap_or_else(|| resolved_promise(scope, v8::undefined(scope).into()));
    rv.set(v);
}

fn reader_release_lock(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(sv) = get_private_val(scope, this, "__rdr_stream__")
        && let Ok(stream) = v8::Local::<v8::Object>::try_from(sv)
    {
        set_private_bool(scope, stream, "__rs_locked__", false);
        let undef = v8::undefined(scope).into();
        set_private_val(scope, stream, "__rs_reader__", undef);
    }
    let undef = v8::undefined(scope).into();
    set_private_val(scope, this, "__rdr_stream__", undef);
}

fn reader_cancel(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(sv) = get_private_val(scope, this, "__rdr_stream__") else {
        let s = v8_str(scope, "Reader has no stream.");
        let err = v8::Exception::type_error(scope, s);
        rv.set(rejected_promise(scope, err));
        return;
    };
    let Ok(stream) = v8::Local::<v8::Object>::try_from(sv) else {
        return;
    };
    let p = cancel_readable_stream(scope, stream, args.get(0));
    rv.set(p);
}

fn rs_cancel(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if get_private_bool(scope, this, "__rs_locked__").unwrap_or(false) {
        let s = v8_str(scope, "Cannot cancel a locked ReadableStream.");
        let err = v8::Exception::type_error(scope, s);
        rv.set(rejected_promise(scope, err));
        return;
    }
    let p = cancel_readable_stream(scope, this, args.get(0));
    rv.set(p);
}

fn cancel_readable_stream<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    stream: v8::Local<'_, v8::Object>,
    reason: v8::Local<'_, v8::Value>,
) -> v8::Local<'s, v8::Value> {
    let empty = v8::Array::new(scope, 0);
    set_private_val(scope, stream, "__rs_queue__", empty.into());
    rs_close_stream(scope, stream);
    if let Some(src_v) = get_private_val(scope, stream, "__rs_source__")
        && let Ok(src) = v8::Local::<v8::Object>::try_from(src_v)
        && let Some(cancel_v) = get_obj_prop(scope, src, "cancel")
        && let Ok(cancel_fn) = v8::Local::<v8::Function>::try_from(cancel_v)
    {
        let _ = cancel_fn.call(scope, src.into(), &[reason]);
    }
    resolved_promise(scope, v8::undefined(scope).into())
}

fn trigger_pull(scope: &mut v8::PinScope<'_, '_>, stream: v8::Local<'_, v8::Object>) {
    if let (Some(src_v), Some(ctrl_v)) = (
        get_private_val(scope, stream, "__rs_source__"),
        get_private_val(scope, stream, "__rs_ctrl__"),
    ) && let Ok(src) = v8::Local::<v8::Object>::try_from(src_v)
        && let Some(pull_v) = get_obj_prop(scope, src, "pull")
        && let Ok(pull_fn) = v8::Local::<v8::Function>::try_from(pull_v)
    {
        let _ = pull_fn.call(scope, src.into(), &[ctrl_v]);
    }
}

fn read_next_chunk<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reader: v8::Local<'_, v8::Object>,
) -> v8::Local<'s, v8::Value> {
    let Some(sv) = get_private_val(scope, reader, "__rdr_stream__") else {
        let s = v8_str(scope, "Reader is not attached to a stream.");
        return rejected_promise(scope, v8::Exception::type_error(scope, s));
    };
    let Ok(stream) = v8::Local::<v8::Object>::try_from(sv) else {
        let s = v8_str(scope, "Reader is not attached to a stream.");
        return rejected_promise(scope, v8::Exception::type_error(scope, s));
    };

    if let Some(q_v) = get_private_val(scope, stream, "__rs_queue__")
        && let Ok(q) = v8::Local::<v8::Array>::try_from(q_v)
    {
        if q.length() == 0 {
            trigger_pull(scope, stream);
        }
        // Re-check queue after synchronous pull()
        if let Some(q2_v) = get_private_val(scope, stream, "__rs_queue__")
            && let Ok(q2) = v8::Local::<v8::Array>::try_from(q2_v)
            && q2.length() > 0
            && let Some(first) = q2.get_index(scope, 0)
        {
            let rest = v8::Array::new(scope, (q2.length() - 1) as i32);
            for i in 1..q2.length() {
                if let Some(item) = q2.get_index(scope, i) {
                    let _ = rest.set_index(scope, i - 1, item);
                }
            }
            set_private_val(scope, stream, "__rs_queue__", rest.into());
            let rr = make_read_result(scope, first, false);
            return resolved_promise(scope, rr.into());
        }
    }

    let state = get_private_str(scope, stream, "__rs_state__").unwrap_or_default();
    if state == "closed" {
        let undef = v8::undefined(scope).into();
        let rr = make_read_result(scope, undef, true);
        return resolved_promise(scope, rr.into());
    }
    if state == "errored" {
        let err = get_private_val(scope, stream, "__rs_err__")
            .unwrap_or_else(|| v8::undefined(scope).into());
        return rejected_promise(scope, err);
    }

    let Some((p, resolver)) = make_deferred(scope) else {
        return v8::undefined(scope).into();
    };
    if let Some(pr_v) = get_private_val(scope, stream, "__rs_pending_reads__")
        && let Ok(pr) = v8::Local::<v8::Array>::try_from(pr_v)
    {
        let idx = pr.length();
        let _ = pr.set_index(scope, idx, resolver.into());
    }
    p.into()
}

fn rdr_read(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let p = read_next_chunk(scope, args.this());
    rv.set(p);
}

fn byob_rdr_read(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let view_val = args.get(0);
    let Some(view_bytes) = read_array_buffer_view_bytes(scope, view_val) else {
        let s = v8_str(scope, "BYOB read requires an ArrayBufferView.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    };
    let max_len = view_bytes.len();
    if max_len == 0 {
        let s = v8_str(scope, "BYOB view must have non-zero byteLength.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    }
    let Some(sv) = get_private_val(scope, args.this(), "__rdr_stream__") else {
        let s = v8_str(scope, "Reader is not attached to a stream.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    };
    let Ok(stream) = v8::Local::<v8::Object>::try_from(sv) else {
        return;
    };
    if let Some(q_v) = get_private_val(scope, stream, "__rs_queue__")
        && let Ok(q) = v8::Local::<v8::Array>::try_from(q_v)
    {
        if q.length() == 0 {
            trigger_pull(scope, stream);
        }
        if let Some(q2_v) = get_private_val(scope, stream, "__rs_queue__")
            && let Ok(q2) = v8::Local::<v8::Array>::try_from(q2_v)
            && q2.length() > 0
            && let Some(first) = q2.get_index(scope, 0)
        {
            let rest = v8::Array::new(scope, (q2.length() - 1) as i32);
            for i in 1..q2.length() {
                if let Some(item) = q2.get_index(scope, i) {
                    let _ = rest.set_index(scope, i - 1, item);
                }
            }
            set_private_val(scope, stream, "__rs_queue__", rest.into());
            let chunk_bytes = read_array_buffer_view_bytes(scope, first).unwrap_or_default();
            let take = chunk_bytes.len().min(max_len);
            if let Some(out_u8) = create_uint8_array_from_slice(scope, &chunk_bytes[..take]) {
                let rr = make_read_result(scope, out_u8.into(), false);
                rv.set(resolved_promise(scope, rr.into()));
                return;
            }
        }
    }
    let p = read_next_chunk(scope, args.this());
    rv.set(p);
}

fn rs_tee(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if get_private_bool(scope, this, "__rs_locked__").unwrap_or(false) {
        throw_type_error(scope, "Cannot tee a locked ReadableStream.");
        return;
    }
    let (Some(b1), Some(b2)) = (
        instantiate_template(scope, "ReadableStream"),
        instantiate_template(scope, "ReadableStream"),
    ) else {
        return;
    };
    init_readable_stream_obj(scope, b1, None, 1.0);
    init_readable_stream_obj(scope, b2, None, 1.0);

    // Drain any queued/pullable chunks synchronously into both branches.
    if let Some(rdr) = instantiate_template(scope, "ReadableStreamDefaultReader") {
        attach_reader_to_stream(scope, rdr, this);
        trigger_pull(scope, this);
        if let Some(q_v) = get_private_val(scope, this, "__rs_queue__")
            && let Ok(q) = v8::Local::<v8::Array>::try_from(q_v)
        {
            for i in 0..q.length() {
                if let Some(chunk) = q.get_index(scope, i) {
                    rs_enqueue_chunk(scope, b1, chunk);
                    rs_enqueue_chunk(scope, b2, chunk);
                }
            }
            let empty = v8::Array::new(scope, 0);
            set_private_val(scope, this, "__rs_queue__", empty.into());
        }
        if get_private_str(scope, this, "__rs_state__").as_deref() == Some("closed") {
            rs_close_stream(scope, b1);
            rs_close_stream(scope, b2);
        }
    }
    let out = v8::Array::new(scope, 2);
    let _ = out.set_index(scope, 0, b1.into());
    let _ = out.set_index(scope, 1, b2.into());
    rv.set(out.into());
}

fn rs_pipe_to(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Ok(dest) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        let s = v8_str(scope, "pipeTo requires a WritableStream.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    };
    if get_private_bool(scope, this, "__rs_locked__").unwrap_or(false)
        || get_private_bool(scope, dest, "__ws_locked__").unwrap_or(false)
    {
        let s = v8_str(scope, "Streams must not be locked for pipeTo.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    }
    let prevent_close = v8::Local::<v8::Object>::try_from(args.get(1))
        .ok()
        .and_then(|o| get_obj_prop(scope, o, "preventClose"))
        .is_some_and(|v| v.boolean_value(scope));

    // Pump via JS promise loop so async pull() / async write() / TransformStream work seamlessly!
    let pump_src = v8_str(
        scope,
        "(function(readable, writable, preventClose) {\
          const reader = readable.getReader();\
          const writer = writable.getWriter();\
          function step() {\
            return reader.read().then(function(res) {\
              if (res.done) {\
                reader.releaseLock();\
                if (!preventClose) { return writer.close().then(function() { writer.releaseLock(); }); }\
                writer.releaseLock();\
                return undefined;\
              }\
              return writer.write(res.value).then(step);\
            });\
          }\
          return step();\
        })",
    );
    if let Some(script) = v8::Script::compile(scope, pump_src, None)
        && let Some(fn_v) = script.run(scope)
        && let Ok(pump_fn) = v8::Local::<v8::Function>::try_from(fn_v)
    {
        let pc = v8::Boolean::new(scope, prevent_close).into();
        if let Some(p) = pump_fn.call(
            scope,
            v8::undefined(scope).into(),
            &[this.into(), dest.into(), pc],
        ) {
            rv.set(p);
            return;
        }
    }
    rv.set(resolved_promise(scope, v8::undefined(scope).into()));
}

fn rs_pipe_through(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Ok(pair) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "pipeThrough requires a { readable, writable } pair.");
        return;
    };
    let (Some(readable), Some(writable)) = (
        get_obj_prop(scope, pair, "readable"),
        get_obj_prop(scope, pair, "writable"),
    ) else {
        throw_type_error(scope, "pipeThrough pair must have readable and writable.");
        return;
    };
    if let Some(pipe_to_v) = get_obj_prop(scope, this, "pipeTo")
        && let Ok(pipe_to_fn) = v8::Local::<v8::Function>::try_from(pipe_to_v)
    {
        let opts = args.get(1);
        let _ = pipe_to_fn.call(scope, this.into(), &[writable, opts]);
    }
    rv.set(readable);
}

// --- WritableStream ---

fn init_writable_stream_obj(
    scope: &mut v8::PinScope<'_, '_>,
    this: v8::Local<'_, v8::Object>,
    sink_opt: Option<v8::Local<'_, v8::Object>>,
    hwm: f64,
) {
    let id = next_object_id();
    let mut s = core_webidl::WritableStreamState {
        gc_slot_id: id,
        ..Default::default()
    };
    s.js_wrapper.reset(scope, Some(this.into()));
    let lc = take_core_lifecycle(scope);
    allocate_and_wrap::<{ core_webidl::WRITABLE_STREAM_GC_TAG }, core_webidl::WritableStreamWrapper>(
        scope,
        this,
        core_webidl::WritableStreamWrapper {
            inner: v8::cppgc::GcCell::new(s),
            lifecycle: lc,
        },
    );
    set_private_str(scope, this, "__ws_state__", "writable");
    set_private_bool(scope, this, "__ws_locked__", false);
    let hwm_v = v8::Number::new(scope, hwm).into();
    set_private_val(scope, this, "__ws_hwm__", hwm_v);

    if let Some(ctrl) = instantiate_template(scope, "WritableStreamDefaultController") {
        set_private_val(scope, ctrl, "__wc_stream__", this.into());
        set_private_val(scope, this, "__ws_ctrl__", ctrl.into());
        if let Some(sink) = sink_opt {
            set_private_val(scope, this, "__ws_sink__", sink.into());
            if let Some(start_v) = get_obj_prop(scope, sink, "start")
                && let Ok(start_fn) = v8::Local::<v8::Function>::try_from(start_v)
            {
                let _ = start_fn.call(scope, sink.into(), &[ctrl.into()]);
            }
        }
    }
}

fn writable_stream_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let sink = v8::Local::<v8::Object>::try_from(args.get(0)).ok();
    let hwm = v8::Local::<v8::Object>::try_from(args.get(1))
        .ok()
        .and_then(|o| get_obj_prop(scope, o, "highWaterMark"))
        .and_then(|v| v.number_value(scope))
        .unwrap_or(1.0);
    let this = args.this();
    init_writable_stream_obj(scope, this, sink, hwm);
    rv.set(this.into());
}

fn ws_get_locked(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let b = get_private_bool(scope, args.this(), "__ws_locked__").unwrap_or(false);
    rv.set(v8::Boolean::new(scope, b).into());
}

fn wdc_error(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(sv) = get_private_val(scope, args.this(), "__wc_stream__")
        && let Ok(stream) = v8::Local::<v8::Object>::try_from(sv)
    {
        set_private_str(scope, stream, "__ws_state__", "errored");
        set_private_val(scope, stream, "__ws_err__", args.get(0));
    }
}

fn attach_writer_to_stream(
    scope: &mut v8::PinScope<'_, '_>,
    writer: v8::Local<'_, v8::Object>,
    stream: v8::Local<'_, v8::Object>,
) {
    set_private_bool(scope, stream, "__ws_locked__", true);
    set_private_val(scope, stream, "__ws_writer__", writer.into());
    set_private_val(scope, writer, "__wdw_stream__", stream.into());
    if let Some((p, c_res)) = make_deferred(scope) {
        set_private_val(scope, writer, "__wdw_closed_resolver__", c_res.into());
        set_private_val(scope, writer, "__wdw_closed_promise__", p.into());
        if get_private_str(scope, stream, "__ws_state__").as_deref() == Some("closed") {
            let undef = v8::undefined(scope).into();
            settle_deferred(scope, c_res.into(), "resolve", undef);
        }
    }
}

fn ws_get_writer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if get_private_bool(scope, this, "__ws_locked__").unwrap_or(false) {
        throw_type_error(scope, "WritableStream is locked to a writer.");
        return;
    }
    if let Some(writer) = instantiate_template(scope, "WritableStreamDefaultWriter") {
        attach_writer_to_stream(scope, writer, this);
        rv.set(writer.into());
    }
}

fn ws_abort(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if get_private_bool(scope, this, "__ws_locked__").unwrap_or(false) {
        let s = v8_str(scope, "Cannot abort a locked WritableStream.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    }
    let p = abort_writable_stream(scope, this, args.get(0));
    rv.set(p);
}

fn ws_close(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    if get_private_bool(scope, this, "__ws_locked__").unwrap_or(false) {
        let s = v8_str(scope, "Cannot close a locked WritableStream.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    }
    let p = close_writable_stream(scope, this);
    rv.set(p);
}

fn abort_writable_stream<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    stream: v8::Local<'_, v8::Object>,
    reason: v8::Local<'_, v8::Value>,
) -> v8::Local<'s, v8::Value> {
    set_private_str(scope, stream, "__ws_state__", "errored");
    set_private_val(scope, stream, "__ws_err__", reason);
    if let Some(sink_v) = get_private_val(scope, stream, "__ws_sink__")
        && let Ok(sink) = v8::Local::<v8::Object>::try_from(sink_v)
        && let Some(abort_v) = get_obj_prop(scope, sink, "abort")
        && let Ok(abort_fn) = v8::Local::<v8::Function>::try_from(abort_v)
    {
        let _ = abort_fn.call(scope, sink.into(), &[reason]);
    }
    resolved_promise(scope, v8::undefined(scope).into())
}

fn close_writable_stream<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    stream: v8::Local<'_, v8::Object>,
) -> v8::Local<'s, v8::Value> {
    set_private_str(scope, stream, "__ws_state__", "closed");
    if let Some(sink_v) = get_private_val(scope, stream, "__ws_sink__")
        && let Ok(sink) = v8::Local::<v8::Object>::try_from(sink_v)
        && let Some(close_v) = get_obj_prop(scope, sink, "close")
        && let Ok(close_fn) = v8::Local::<v8::Function>::try_from(close_v)
    {
        let _ = close_fn.call(scope, sink.into(), &[]);
    }
    if let Some(w_v) = get_private_val(scope, stream, "__ws_writer__")
        && let Ok(writer) = v8::Local::<v8::Object>::try_from(w_v)
        && let Some(c_res_v) = get_private_val(scope, writer, "__wdw_closed_resolver__")
    {
        let undef = v8::undefined(scope).into();
        settle_deferred(scope, c_res_v, "resolve", undef);
    }
    resolved_promise(scope, v8::undefined(scope).into())
}

fn wdw_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let Ok(stream) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "Parameter 1 is not of type 'WritableStream'.");
        return;
    };
    if get_private_bool(scope, stream, "__ws_locked__").unwrap_or(false) {
        throw_type_error(scope, "WritableStream is locked.");
        return;
    }
    let this = args.this();
    attach_writer_to_stream(scope, this, stream);
    rv.set(this.into());
}

fn wdw_get_closed(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_private_val(scope, args.this(), "__wdw_closed_promise__")
        .unwrap_or_else(|| resolved_promise(scope, v8::undefined(scope).into()));
    rv.set(v);
}

fn wdw_get_desired_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sv) = get_private_val(scope, args.this(), "__wdw_stream__") else {
        rv.set(v8::null(scope).into());
        return;
    };
    let Ok(stream) = v8::Local::<v8::Object>::try_from(sv) else {
        rv.set(v8::null(scope).into());
        return;
    };
    let state = get_private_str(scope, stream, "__ws_state__").unwrap_or_default();
    if state == "closed" {
        rv.set(v8::Number::new(scope, 0.0).into());
        return;
    }
    if state == "errored" {
        rv.set(v8::null(scope).into());
        return;
    }
    let hwm = get_private_val(scope, stream, "__ws_hwm__")
        .and_then(|v| v.number_value(scope))
        .unwrap_or(1.0);
    rv.set(v8::Number::new(scope, hwm).into());
}

fn wdw_get_ready(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let p = resolved_promise(scope, v8::undefined(scope).into());
    rv.set(p);
}

fn wdw_write(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sv) = get_private_val(scope, args.this(), "__wdw_stream__") else {
        let s = v8_str(scope, "Writer is released.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    };
    let Ok(stream) = v8::Local::<v8::Object>::try_from(sv) else {
        return;
    };
    let state = get_private_str(scope, stream, "__ws_state__").unwrap_or_default();
    if state != "writable" {
        let s = v8_str(scope, "Cannot write to closed or errored stream.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    }
    let chunk = args.get(0);
    if let (Some(sink_v), Some(ctrl_v)) = (
        get_private_val(scope, stream, "__ws_sink__"),
        get_private_val(scope, stream, "__ws_ctrl__"),
    ) && let Ok(sink) = v8::Local::<v8::Object>::try_from(sink_v)
        && let Some(write_v) = get_obj_prop(scope, sink, "write")
        && let Ok(write_fn) = v8::Local::<v8::Function>::try_from(write_v)
    {
        v8::tc_scope!(tc, scope);
        let res = write_fn.call(tc, sink.into(), &[chunk, ctrl_v]);
        if tc.has_caught() {
            let exc = tc.exception().unwrap_or_else(|| v8::undefined(tc).into());
            rv.set(rejected_promise(tc, exc));
            return;
        }
        if let Some(r_v) = res
            && r_v.is_promise()
        {
            rv.set(r_v);
            return;
        }
    }
    let p = resolved_promise(scope, v8::undefined(scope).into());
    rv.set(p);
}

fn wdw_close(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sv) = get_private_val(scope, args.this(), "__wdw_stream__") else {
        let s = v8_str(scope, "Writer is released.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    };
    let Ok(stream) = v8::Local::<v8::Object>::try_from(sv) else {
        return;
    };
    let p = close_writable_stream(scope, stream);
    rv.set(p);
}

fn wdw_abort(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sv) = get_private_val(scope, args.this(), "__wdw_stream__") else {
        let s = v8_str(scope, "Writer is released.");
        rv.set(rejected_promise(scope, v8::Exception::type_error(scope, s)));
        return;
    };
    let Ok(stream) = v8::Local::<v8::Object>::try_from(sv) else {
        return;
    };
    let p = abort_writable_stream(scope, stream, args.get(0));
    rv.set(p);
}

fn wdw_release_lock(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    if let Some(sv) = get_private_val(scope, this, "__wdw_stream__")
        && let Ok(stream) = v8::Local::<v8::Object>::try_from(sv)
    {
        set_private_bool(scope, stream, "__ws_locked__", false);
        let undef = v8::undefined(scope).into();
        set_private_val(scope, stream, "__ws_writer__", undef);
    }
    let undef = v8::undefined(scope).into();
    set_private_val(scope, this, "__wdw_stream__", undef);
}

// --- TransformStream ---

fn transform_stream_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Illegal constructor");
        return;
    }
    let this = args.this();
    let transformer = v8::Local::<v8::Object>::try_from(args.get(0)).ok();

    let (Some(readable), Some(writable), Some(ts_ctrl)) = (
        instantiate_template(scope, "ReadableStream"),
        instantiate_template(scope, "WritableStream"),
        instantiate_template(scope, "TransformStreamDefaultController"),
    ) else {
        return;
    };

    init_readable_stream_obj(scope, readable, None, 1.0);
    set_private_val(scope, ts_ctrl, "__tsc_readable__", readable.into());

    // Build an underlying sink for `writable` whose `write` & `close` forward to `transformer.transform` & `transformer.flush`.
    let sink = v8::Object::new(scope);
    if let Some(tr) = transformer {
        set_private_val(scope, ts_ctrl, "__tsc_transformer__", tr.into());
        if let Some(start_v) = get_obj_prop(scope, tr, "start")
            && let Ok(start_fn) = v8::Local::<v8::Function>::try_from(start_v)
        {
            let _ = start_fn.call(scope, tr.into(), &[ts_ctrl.into()]);
        }
    }

    let write_fn_tmpl = v8::FunctionTemplate::new(
        scope,
        |scope: &mut v8::PinScope<'_, '_>,
         args: v8::FunctionCallbackArguments,
         mut rv: v8::ReturnValue| {
            let chunk = args.get(0);
            let sink_this = args.this();
            let Some(ctrl_v) = get_private_val(scope, sink_this, "__ts_ctrl__") else {
                return;
            };
            let Ok(ctrl) = v8::Local::<v8::Object>::try_from(ctrl_v) else {
                return;
            };
            if let Some(tr_v) = get_private_val(scope, ctrl, "__tsc_transformer__")
                && let Ok(tr) = v8::Local::<v8::Object>::try_from(tr_v)
                && let Some(tf_v) = get_obj_prop(scope, tr, "transform")
                && let Ok(tf_fn) = v8::Local::<v8::Function>::try_from(tf_v)
            {
                let res = tf_fn.call(scope, tr.into(), &[chunk, ctrl.into()]);
                if let Some(r) = res {
                    rv.set(r);
                }
                return;
            }
            if let Some(rd_v) = get_private_val(scope, ctrl, "__tsc_readable__")
                && let Ok(rd) = v8::Local::<v8::Object>::try_from(rd_v)
            {
                rs_enqueue_chunk(scope, rd, chunk);
            }
        },
    );
    let close_fn_tmpl = v8::FunctionTemplate::new(
        scope,
        |scope: &mut v8::PinScope<'_, '_>,
         args: v8::FunctionCallbackArguments,
         _rv: v8::ReturnValue| {
            let sink_this = args.this();
            let Some(ctrl_v) = get_private_val(scope, sink_this, "__ts_ctrl__") else {
                return;
            };
            let Ok(ctrl) = v8::Local::<v8::Object>::try_from(ctrl_v) else {
                return;
            };
            if let Some(tr_v) = get_private_val(scope, ctrl, "__tsc_transformer__")
                && let Ok(tr) = v8::Local::<v8::Object>::try_from(tr_v)
                && let Some(fl_v) = get_obj_prop(scope, tr, "flush")
                && let Ok(fl_fn) = v8::Local::<v8::Function>::try_from(fl_v)
            {
                let _ = fl_fn.call(scope, tr.into(), &[ctrl.into()]);
            }
            if let Some(rd_v) = get_private_val(scope, ctrl, "__tsc_readable__")
                && let Ok(rd) = v8::Local::<v8::Object>::try_from(rd_v)
            {
                rs_close_stream(scope, rd);
            }
        },
    );
    set_private_val(scope, sink, "__ts_ctrl__", ts_ctrl.into());
    if let Some(wf) = write_fn_tmpl.get_function(scope) {
        set_obj_prop(scope, sink, "write", wf.into());
    }
    if let Some(cf) = close_fn_tmpl.get_function(scope) {
        set_obj_prop(scope, sink, "close", cf.into());
    }
    init_writable_stream_obj(scope, writable, Some(sink), 1.0);

    set_private_val(scope, this, "__ts_readable__", readable.into());
    set_private_val(scope, this, "__ts_writable__", writable.into());
    rv.set(this.into());
}

fn ts_get_readable(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__ts_readable__") {
        rv.set(v);
    }
}

fn ts_get_writable(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(v) = get_private_val(scope, args.this(), "__ts_writable__") {
        rv.set(v);
    }
}

fn tsc_get_desired_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(rd_v) = get_private_val(scope, args.this(), "__tsc_readable__")
        && let Ok(rd) = v8::Local::<v8::Object>::try_from(rd_v)
    {
        let q_len = get_private_val(scope, rd, "__rs_queue__")
            .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok())
            .map(|a| a.length() as f64)
            .unwrap_or(0.0);
        rv.set(v8::Number::new(scope, 1.0 - q_len).into());
        return;
    }
    rv.set(v8::Number::new(scope, 1.0).into());
}

fn tsc_enqueue(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(rd_v) = get_private_val(scope, args.this(), "__tsc_readable__")
        && let Ok(rd) = v8::Local::<v8::Object>::try_from(rd_v)
    {
        rs_enqueue_chunk(scope, rd, args.get(0));
    }
}

fn tsc_error(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(rd_v) = get_private_val(scope, args.this(), "__tsc_readable__")
        && let Ok(rd) = v8::Local::<v8::Object>::try_from(rd_v)
    {
        rs_error_stream(scope, rd, args.get(0));
    }
}

fn tsc_terminate(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(rd_v) = get_private_val(scope, args.this(), "__tsc_readable__")
        && let Ok(rd) = v8::Local::<v8::Object>::try_from(rd_v)
    {
        rs_close_stream(scope, rd);
    }
}

// ============================================================================
// structuredClone (Cycles, Transfer, Fail-Closed HostKeyHandle Rejection)
// ============================================================================

fn structured_clone_cb(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if args.length() < 1 {
        throw_type_error(
            scope,
            "Failed to execute 'structuredClone': 1 argument required.",
        );
        return;
    }
    let transfer_arr = v8::Local::<v8::Object>::try_from(args.get(1))
        .ok()
        .and_then(|o| get_obj_prop(scope, o, "transfer"))
        .and_then(|v| v8::Local::<v8::Array>::try_from(v).ok());

    match structured_clone_value(scope, args.get(0), transfer_arr) {
        Ok(cloned) => rv.set(cloned),
        Err((name, msg)) => throw_dom_exception(scope, name, &msg),
    }
}

pub fn structured_clone_value<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    val_in: v8::Local<'_, v8::Value>,
    transfer_arr: Option<v8::Local<'_, v8::Array>>,
) -> Result<v8::Local<'s, v8::Value>, (&'static str, String)> {
    let val = v8::Local::new(scope, val_in);
    let mut transfer_list: Vec<v8::Local<'_, v8::Value>> = Vec::new();
    if let Some(arr) = transfer_arr {
        for i in 0..arr.length() {
            if let Some(item) = arr.get_index(scope, i) {
                if !item.is_array_buffer()
                    && get_private_u32(
                        scope,
                        v8::Local::<v8::Object>::try_from(item).map_err(|_| {
                            (
                                "DataCloneError",
                                "Transferable object is invalid.".to_string(),
                            )
                        })?,
                        "__core_dom_kind__",
                    ) != Some(crate::core_dom::common::DomWrapperKind::MessagePort as u32)
                {
                    return Err((
                        "DataCloneError",
                        "Object cannot be transferred.".to_string(),
                    ));
                }
                if transfer_list.iter().any(|t| t.strict_equals(item)) {
                    return Err((
                        "DataCloneError",
                        "Duplicate transferable object.".to_string(),
                    ));
                }
                transfer_list.push(item);
            }
        }
    }

    let mut memory: Vec<(v8::Local<'s, v8::Value>, v8::Local<'s, v8::Value>)> = Vec::new();
    let cloned = clone_recursive(scope, val, &transfer_list, &mut memory)?;

    // Detach transferred ArrayBuffers after cloning completes.
    for item in &transfer_list {
        if let Ok(ab) = v8::Local::<v8::ArrayBuffer>::try_from(*item) {
            if ab.was_detached() {
                return Err((
                    "DataCloneError",
                    "ArrayBuffer is already detached.".to_string(),
                ));
            }
            let _ = ab.detach(None);
        }
    }
    Ok(cloned)
}

fn is_host_delegated_crypto_key(
    scope: &mut v8::PinScope<'_, '_>,
    obj: v8::Local<'_, v8::Object>,
) -> bool {
    if get_private_bool(scope, obj, "__is_host_key_handle__").unwrap_or(false)
        || get_private_val(scope, obj, "__host_key_handle__").is_some()
        || get_private_str(scope, obj, "__crypto_key_kind__").as_deref() == Some("host")
    {
        return true;
    }
    if let Some(ctor_v) = get_obj_prop(scope, obj, "constructor")
        && let Ok(ctor) = v8::Local::<v8::Object>::try_from(ctor_v)
        && let Some(cname) = get_obj_prop(scope, ctor, "name").map(|v| to_rust_string(scope, v))
        && cname == "CryptoKey"
    {
        // Spec 03 §1.4: Host-delegated CryptoKeys are non-extractable and fail-closed on structuredClone.
        let extractable =
            get_obj_prop(scope, obj, "extractable").is_some_and(|v| v.boolean_value(scope));
        if !extractable {
            return true;
        }
    }
    false
}

fn clone_recursive<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    val: v8::Local<'s, v8::Value>,
    transfer_list: &[v8::Local<'_, v8::Value>],
    memory: &mut Vec<(v8::Local<'s, v8::Value>, v8::Local<'s, v8::Value>)>,
) -> Result<v8::Local<'s, v8::Value>, (&'static str, String)> {
    // Primitives
    if val.is_undefined()
        || val.is_null()
        || val.is_boolean()
        || val.is_number()
        || val.is_string()
        || val.is_big_int()
    {
        return Ok(val);
    }

    if val.is_symbol()
        || val.is_function()
        || val.is_promise()
        || val.is_weak_map()
        || val.is_weak_set()
    {
        return Err(("DataCloneError", "Value cannot be cloned.".to_string()));
    }

    // Check cycle cache
    for (orig, cloned) in memory.iter() {
        if orig.strict_equals(val) {
            return Ok(*cloned);
        }
    }

    // ArrayBuffer
    if let Ok(ab) = v8::Local::<v8::ArrayBuffer>::try_from(val) {
        if ab.was_detached() {
            return Err((
                "DataCloneError",
                "Cannot clone detached ArrayBuffer.".to_string(),
            ));
        }
        let bytes = read_array_buffer_view_bytes(scope, val)
            .ok_or(("DataCloneError", "Failed to read ArrayBuffer.".to_string()))?;
        let backing = v8::ArrayBuffer::new_backing_store_from_vec(bytes).make_shared();
        let new_ab: v8::Local<v8::Value> =
            v8::ArrayBuffer::with_backing_store(scope, &backing).into();
        memory.push((val, new_ab));
        return Ok(new_ab);
    }

    // ArrayBufferView (TypedArrays / DataView)
    if let Ok(view) = v8::Local::<v8::ArrayBufferView>::try_from(val) {
        if let Some(ab) = view.buffer(scope)
            && ab.was_detached()
        {
            return Err((
                "DataCloneError",
                "Cannot clone view of detached ArrayBuffer.".to_string(),
            ));
        }
        let bytes = read_array_buffer_view_bytes(scope, val).ok_or((
            "DataCloneError",
            "Failed to read ArrayBufferView.".to_string(),
        ))?;
        let backing = v8::ArrayBuffer::new_backing_store_from_vec(bytes.clone()).make_shared();
        let new_ab = v8::ArrayBuffer::with_backing_store(scope, &backing);
        let cloned_view: v8::Local<v8::Value> = if val.is_uint8_array() {
            v8::Uint8Array::new(scope, new_ab, 0, bytes.len()).map(Into::into)
        } else if val.is_int8_array() {
            v8::Int8Array::new(scope, new_ab, 0, bytes.len()).map(Into::into)
        } else if val.is_uint8_clamped_array() {
            v8::Uint8ClampedArray::new(scope, new_ab, 0, bytes.len()).map(Into::into)
        } else if val.is_int16_array() {
            v8::Int16Array::new(scope, new_ab, 0, bytes.len() / 2).map(Into::into)
        } else if val.is_uint16_array() {
            v8::Uint16Array::new(scope, new_ab, 0, bytes.len() / 2).map(Into::into)
        } else if val.is_int32_array() {
            v8::Int32Array::new(scope, new_ab, 0, bytes.len() / 4).map(Into::into)
        } else if val.is_uint32_array() {
            v8::Uint32Array::new(scope, new_ab, 0, bytes.len() / 4).map(Into::into)
        } else if val.is_float32_array() {
            v8::Float32Array::new(scope, new_ab, 0, bytes.len() / 4).map(Into::into)
        } else if val.is_float64_array() {
            v8::Float64Array::new(scope, new_ab, 0, bytes.len() / 8).map(Into::into)
        } else if val.is_data_view() {
            Some(v8::DataView::new(scope, new_ab, 0, bytes.len()).into())
        } else {
            v8::Uint8Array::new(scope, new_ab, 0, bytes.len()).map(Into::into)
        }
        .ok_or((
            "DataCloneError",
            "Failed to allocate cloned TypedArray.".to_string(),
        ))?;
        memory.push((val, cloned_view));
        return Ok(cloned_view);
    }

    // Date
    if let Ok(d) = v8::Local::<v8::Date>::try_from(val) {
        let ms = d.value_of();
        let new_d: v8::Local<v8::Value> = v8::Date::new(scope, ms)
            .ok_or(("DataCloneError", "Failed to clone Date.".to_string()))?
            .into();
        memory.push((val, new_d));
        return Ok(new_d);
    }

    // RegExp
    if let Ok(re) = v8::Local::<v8::RegExp>::try_from(val) {
        let src = re.get_source(scope);
        let re_obj: v8::Local<v8::Object> = re.into();
        let flags_str = get_obj_prop(scope, re_obj, "flags")
            .map(|v| to_rust_string(scope, v))
            .unwrap_or_default();
        let mut flags = v8::RegExpCreationFlags::empty();
        for ch in flags_str.chars() {
            match ch {
                'g' => flags |= v8::RegExpCreationFlags::GLOBAL,
                'i' => flags |= v8::RegExpCreationFlags::IGNORE_CASE,
                'm' => flags |= v8::RegExpCreationFlags::MULTILINE,
                'y' => flags |= v8::RegExpCreationFlags::STICKY,
                'u' => flags |= v8::RegExpCreationFlags::UNICODE,
                's' => flags |= v8::RegExpCreationFlags::DOT_ALL,
                'd' => flags |= v8::RegExpCreationFlags::HAS_INDICES,
                'v' => flags |= v8::RegExpCreationFlags::UNICODE_SETS,
                _ => {}
            }
        }
        let new_re: v8::Local<v8::Value> = v8::RegExp::new(scope, src, flags)
            .ok_or(("DataCloneError", "Failed to clone RegExp.".to_string()))?
            .into();
        memory.push((val, new_re));
        return Ok(new_re);
    }

    // Map
    if let Ok(map) = v8::Local::<v8::Map>::try_from(val) {
        let new_map = v8::Map::new(scope);
        memory.push((val, new_map.into()));
        let kv_arr = map.as_array(scope);
        let len = kv_arr.length();
        let mut i = 0u32;
        while i + 1 < len {
            if let (Some(k), Some(v)) = (kv_arr.get_index(scope, i), kv_arr.get_index(scope, i + 1))
            {
                let ck = clone_recursive(scope, k, transfer_list, memory)?;
                let cv = clone_recursive(scope, v, transfer_list, memory)?;
                let _ = new_map.set(scope, ck, cv);
            }
            i += 2;
        }
        return Ok(new_map.into());
    }

    // Set
    if let Ok(set) = v8::Local::<v8::Set>::try_from(val) {
        let new_set = v8::Set::new(scope);
        memory.push((val, new_set.into()));
        let items = set.as_array(scope);
        for i in 0..items.length() {
            if let Some(item) = items.get_index(scope, i) {
                let c_item = clone_recursive(scope, item, transfer_list, memory)?;
                let _ = new_set.add(scope, c_item);
            }
        }
        return Ok(new_set.into());
    }

    // Array
    if let Ok(arr) = v8::Local::<v8::Array>::try_from(val) {
        let len = arr.length();
        let new_arr = v8::Array::new(scope, len as i32);
        memory.push((val, new_arr.into()));
        for i in 0..len {
            if let Some(item) = arr.get_index(scope, i) {
                let c_item = clone_recursive(scope, item, transfer_list, memory)?;
                let _ = new_arr.set_index(scope, i, c_item);
            }
        }
        return Ok(new_arr.into());
    }

    // Plain Object (rejecting host CryptoKeys, DOM nodes, and platform objects)
    let Ok(obj) = v8::Local::<v8::Object>::try_from(val) else {
        return Err((
            "DataCloneError",
            "Unsupported value in structuredClone.".to_string(),
        ));
    };
    if is_host_delegated_crypto_key(scope, obj) {
        return Err((
            "DataCloneError",
            "Host-delegated CryptoKey cannot be cloned via structuredClone.".to_string(),
        ));
    }
    if let Some(kind_u32) = get_private_u32(scope, obj, "__core_dom_kind__") {
        if kind_u32 == crate::core_dom::common::DomWrapperKind::MessagePort as u32 {
            if transfer_list.iter().any(|t| t.strict_equals(val)) {
                return Ok(val);
            }
            return Err((
                "DataCloneError",
                "MessagePort must be transferred, not cloned.".to_string(),
            ));
        }
        if kind_u32 == crate::core_dom::common::DomWrapperKind::DomException as u32 {
            let name = get_private_str(scope, obj, "__dom_exc_name__").unwrap_or_default();
            let msg = get_private_str(scope, obj, "__dom_exc_msg__").unwrap_or_default();
            return Ok(create_dom_exception(scope, &name, &msg));
        }
        return Err((
            "DataCloneError",
            "DOM / platform object cannot be cloned.".to_string(),
        ));
    }
    if obj.is_native_error() {
        let msg = get_obj_prop(scope, obj, "message")
            .map(|v| to_rust_string(scope, v))
            .unwrap_or_default();
        let ms = v8_str(scope, &msg);
        let cloned_err = v8::Exception::error(scope, ms);
        memory.push((val, cloned_err));
        return Ok(cloned_err);
    }

    let new_obj = v8::Object::new(scope);
    memory.push((val, new_obj.into()));
    if let Some(keys) = obj.get_own_property_names(scope, Default::default()) {
        for i in 0..keys.length() {
            if let Some(k) = keys.get_index(scope, i)
                && let Some(prop_v) = obj.get(scope, k)
            {
                let c_prop = clone_recursive(scope, prop_v, transfer_list, memory)?;
                let _ = new_obj.set(scope, k, c_prop);
            }
        }
    }
    Ok(new_obj.into())
}

// Keep unused imports silent if any
#[allow(dead_code)]
fn _keep_vecdeque() {
    let _: VecDeque<u8> = VecDeque::new();
}
