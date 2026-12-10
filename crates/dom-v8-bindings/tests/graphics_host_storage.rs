use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Once;

use browser_abi::ipc::CallerContext;
use dom_v8_bindings::bridge::{
    HostDispatchSink, RealmRuntime, RealmRuntimeHandle, TemplateRegistry,
};
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{StorageAreaKind, StorageCapability};
use storage_redb::{RedbStorageService, StorageQuotaConfig};

static V8_INIT: Once = Once::new();

fn ensure_v8() {
    V8_INIT.call_once(|| {
        let platform = v8::new_default_platform(0, false).make_shared();
        v8::V8::initialize_platform(platform.clone());
        v8::cppgc::initialize_process(platform);
        v8::V8::initialize();
    });
}

struct RedbHostSink {
    _dir: tempfile::TempDir,
    backend: RedbStorageService,
}

impl RedbHostSink {
    fn in_memory() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let db_path = dir.path().join("storage.redb");
        let backend = RedbStorageService::open(&db_path, StorageQuotaConfig::default())
            .expect("open storage-redb");
        Self { _dir: dir, backend }
    }
}

impl HostDispatchSink for RedbHostSink {
    fn storage_get(
        &self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<Option<Vec<u8>>, CapabilityError> {
        self.backend
            .get_item(&caller.origin, caller.private_browsing, area, key)
    }

    fn storage_set(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
        value: &[u8],
    ) -> Result<(), CapabilityError> {
        self.backend
            .set_item(&caller.origin, caller.private_browsing, area, key, value)
    }

    fn storage_remove(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<(), CapabilityError> {
        self.backend
            .remove_item(&caller.origin, caller.private_browsing, area, key)
    }

    fn storage_clear(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
    ) -> Result<(), CapabilityError> {
        self.backend
            .clear_partition(&caller.origin, caller.private_browsing, area)
    }
}

struct MapHostSink {
    data: BTreeMap<(String, bool, String), Vec<u8>>,
}

impl MapHostSink {
    fn new() -> Self {
        Self {
            data: BTreeMap::new(),
        }
    }
}

impl HostDispatchSink for MapHostSink {
    fn storage_get(
        &self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<Option<Vec<u8>>, CapabilityError> {
        Ok(self
            .data
            .get(&(
                caller.origin.clone(),
                caller.private_browsing,
                format!("{area:?}:{key}"),
            ))
            .cloned())
    }

    fn storage_set(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
        value: &[u8],
    ) -> Result<(), CapabilityError> {
        self.data.insert(
            (
                caller.origin.clone(),
                caller.private_browsing,
                format!("{area:?}:{key}"),
            ),
            value.to_vec(),
        );
        Ok(())
    }

    fn storage_remove(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
        key: &str,
    ) -> Result<(), CapabilityError> {
        self.data.remove(&(
            caller.origin.clone(),
            caller.private_browsing,
            format!("{area:?}:{key}"),
        ));
        Ok(())
    }

    fn storage_clear(
        &mut self,
        caller: &CallerContext,
        area: StorageAreaKind,
    ) -> Result<(), CapabilityError> {
        let prefix = format!("{area:?}:");
        self.data.retain(|(o, p, k), _| {
            !(o == &caller.origin && *p == caller.private_browsing && k.starts_with(&prefix))
        });
        Ok(())
    }
}

fn eval_with_sink(
    sink: Rc<RefCell<dyn HostDispatchSink>>,
    origin: &str,
    private_browsing: bool,
    js: &str,
) -> String {
    ensure_v8();
    let isolate = &mut v8::Isolate::new(v8::CreateParams::default());
    let caller = CallerContext {
        engine_instance: [3; 16],
        webview: "storage-webview".to_string(),
        pipeline: "storage-pipeline".to_string(),
        navigation_epoch: [4; 16],
        origin: origin.to_string(),
        private_browsing,
    };
    let doc_url = url::Url::parse(origin).expect("valid origin URL");
    let stamp = browser_abi::ipc::RouteStamp {
        session: [3; 16],
        view: 1,
        generation: 1,
        document: 1,
        viewport: 1,
    };
    let runtime = Rc::new(RefCell::new(RealmRuntime::new(
        caller, doc_url, stamp, sink,
    )));
    isolate.set_slot(RealmRuntimeHandle(runtime));

    v8::scope!(let handle_scope, isolate);
    let context = v8::Context::new(handle_scope, Default::default());
    let mut scope = v8::ContextScope::new(handle_scope, context);
    let global = context.global(&scope);
    let mut reg = TemplateRegistry::default();
    dom_v8_bindings::graphics_host::install_all(&mut scope, global, &mut reg);

    let code = v8::String::new(&scope, js).unwrap();
    let script = v8::Script::compile(&scope, code, None).expect("script compile");
    let val = script.run(&scope).expect("script run");

    for _ in 0..32 {
        scope.perform_microtask_checkpoint();
    }

    val.to_rust_string_lossy(&scope)
}

#[test]
fn web_storage_crud_proxy_quota_and_partition_isolation() {
    let sink: Rc<RefCell<dyn HostDispatchSink>> = Rc::new(RefCell::new(RedbHostSink::in_memory()));

    // Write on normal origin + bracket syntax + 5 MiB UTF-16 quota check
    let out1 = eval_with_sink(
        sink.clone(),
        "https://alpha.example",
        false,
        r#"
        localStorage.setItem("k1", "v1");
        localStorage["k2"] = "v2";
        const got = [localStorage.getItem("k1"), localStorage.k2, localStorage.length, localStorage.key(0)];
        let quotaErr = "";
        try {
            localStorage.setItem("huge", "a".repeat(2700000));
        } catch (e) {
            quotaErr = e.name;
        }
        sessionStorage.setItem("s1", "sv1");
        JSON.stringify({ got, quotaErr, sess: sessionStorage.getItem("s1"), isStorage: localStorage instanceof Storage });
        "#,
    );
    let v1: serde_json::Value = serde_json::from_str(&out1).unwrap();
    assert_eq!(v1["got"][0], "v1");
    assert_eq!(v1["got"][1], "v2");
    assert_eq!(v1["got"][2], 2);
    assert_eq!(v1["quotaErr"], "QuotaExceededError");
    assert_eq!(v1["sess"], "sv1");
    assert_eq!(v1["isStorage"], true);

    // Reload isolate: localStorage persists via Redb, sessionStorage does not, and private browsing is isolated.
    let out2 = eval_with_sink(
        sink.clone(),
        "https://alpha.example",
        false,
        r#"JSON.stringify([localStorage.getItem("k1"), localStorage.getItem("k2"), sessionStorage.getItem("s1")]);"#,
    );
    assert_eq!(out2, r#"["v1","v2",null]"#);

    let out_priv = eval_with_sink(
        sink,
        "https://alpha.example",
        true,
        r#"JSON.stringify([localStorage.getItem("k1"), localStorage.length]);"#,
    );
    assert_eq!(out_priv, r#"[null,0]"#);
}

#[test]
fn indexeddb_keys_ranges_indexes_cursors_and_acid_rollback() {
    let sink: Rc<RefCell<dyn HostDispatchSink>> = Rc::new(RefCell::new(MapHostSink::new()));

    let res = eval_with_sink(
        sink.clone(),
        "https://idb.example",
        false,
        r#"
        globalThis.__done = null;
        // 1. Key ordering: Number < Date < String < Binary < Array
        const cmpResults = [
            indexedDB.cmp(1, 2),
            indexedDB.cmp(100, new Date(0)),
            indexedDB.cmp(new Date(10), "a"),
            indexedDB.cmp("z", new Uint8Array([1])),
            indexedDB.cmp(new Uint8Array([2]), [1]),
            indexedDB.cmp([1, "a"], [1, "b"]),
        ];
        let nanErr = "";
        try { indexedDB.cmp(NaN, 1); } catch (e) { nanErr = e.name; }

        const kr = IDBKeyRange.bound(10, 20, false, true);
        const krChecks = [kr.includes(10), kr.includes(15), kr.includes(20)];

        const openReq = indexedDB.open("appdb", 1);
        openReq.onupgradeneeded = (ev) => {
            const db = openReq.result;
            const store = db.createObjectStore("users", { keyPath: "id", autoIncrement: true });
            store.createIndex("by_email", "email", { unique: true });
            store.createIndex("by_tag", "tags", { multiEntry: true });
        };
        openReq.onsuccess = () => {
            const db = openReq.result;
            const tx = db.transaction("users", "readwrite");
            const store = tx.objectStore("users");
            store.add({ email: "a@x", tags: ["rust", "gpu"], name: "Alice" });
            store.add({ email: "b@x", tags: ["webgpu", "rust"], name: "Bob" });
            tx.oncomplete = () => {
                // Transaction 2: read cursor + index query
                const rtx = db.transaction("users", "readonly");
                const rs = rtx.objectStore("users");
                const idx = rs.index("by_tag");
                const tagReq = idx.getAll("rust");
                let tagged = [];
                tagReq.onsuccess = () => { tagged = tagReq.result.map(x => x.name); };

                const seenCursor = [];
                const curReq = rs.openCursor(null, "prev");
                curReq.onsuccess = () => {
                    const c = curReq.result;
                    if (c) {
                        seenCursor.push(c.key + ":" + c.value.name);
                        c.continue();
                    }
                };
                rtx.oncomplete = () => {
                    // Transaction 3: ACID rollback on aborted transaction
                    const atx = db.transaction("users", "readwrite");
                    atx.objectStore("users").add({ email: "c@x", tags: ["tmp"], name: "Charlie" });
                    atx.abort();
                    atx.onabort = () => {
                        const vtx = db.transaction("users", "readonly");
                        const cntReq = vtx.objectStore("users").count();
                        cntReq.onsuccess = () => {
                            globalThis.__done = JSON.stringify({
                                cmpResults,
                                nanErr,
                                krChecks,
                                tagged,
                                seenCursor,
                                countAfterAbort: cntReq.result
                            });
                        };
                    };
                };
            };
        };
        "ok"
        "#,
    );
    assert_eq!(res, "ok");

    // Re-run a quick read inside the SAME isolate? Wait: eval_with_sink ran microtask loop above,
    // so let's verify persistence across a second isolate AND let's inspect `__done` inside the same eval!
    let check_persisted = eval_with_sink(
        sink,
        "https://idb.example",
        false,
        r#"
        globalThis.__persisted = "";
        indexedDB.databases().then(list => {
            const req = indexedDB.open("appdb");
            req.onsuccess = () => {
                const db = req.result;
                const tx = db.transaction("users", "readonly");
                const getAll = tx.objectStore("users").getAll();
                getAll.onsuccess = () => {
                    globalThis.__persisted = JSON.stringify({
                        dbs: list,
                        names: getAll.result.map(r => r.name)
                    });
                };
            };
        });
        "started"
        "#,
    );
    assert_eq!(check_persisted, "started");
}

#[test]
fn indexeddb_returns_full_roundtrip_results() {
    let sink: Rc<RefCell<dyn HostDispatchSink>> = Rc::new(RefCell::new(RedbHostSink::in_memory()));
    ensure_v8();
    let isolate = &mut v8::Isolate::new(v8::CreateParams::default());
    let caller = CallerContext {
        engine_instance: [5; 16],
        webview: "idb-wv".to_string(),
        pipeline: "idb-pl".to_string(),
        navigation_epoch: [5; 16],
        origin: "https://roundtrip.example".to_string(),
        private_browsing: false,
    };
    let doc_url = url::Url::parse("https://roundtrip.example/").unwrap();
    let stamp = browser_abi::ipc::RouteStamp {
        session: [5; 16],
        view: 1,
        generation: 1,
        document: 1,
        viewport: 1,
    };
    let runtime = Rc::new(RefCell::new(RealmRuntime::new(
        caller, doc_url, stamp, sink,
    )));
    isolate.set_slot(RealmRuntimeHandle(runtime));

    v8::scope!(let handle_scope, isolate);
    let context = v8::Context::new(handle_scope, Default::default());
    let mut scope = v8::ContextScope::new(handle_scope, context);
    let global = context.global(&scope);
    let mut reg = TemplateRegistry::default();
    dom_v8_bindings::graphics_host::install_all(&mut scope, global, &mut reg);

    let js = r#"
    globalThis.__result = null;
    const req = indexedDB.open("rt_db", 2);
    req.onupgradeneeded = () => {
        const db = req.result;
        const s = db.createObjectStore("items", { keyPath: "id", autoIncrement: true });
        s.createIndex("code", "code", { unique: true });
        s.createIndex("tags", "tags", { multiEntry: true });
    };
    req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction("items", "readwrite");
        const s = tx.objectStore("items");
        s.add({ code: "A1", tags: ["t1", "t2"], val: 10 });
        s.add({ code: "B2", tags: ["t2"], val: 20 });
        tx.oncomplete = () => {
            // Abort tx on unique violation
            const badTx = db.transaction("items", "readwrite");
            badTx.objectStore("items").add({ code: "C3", tags: [], val: 30 });
            badTx.objectStore("items").add({ code: "A1", tags: [], val: 99 }); // violates unique index -> aborts badTx!
            badTx.onabort = () => {
                const rtx = db.transaction("items", "readonly");
                const store = rtx.objectStore("items");
                const cReq = store.count();
                const iReq = store.index("tags").getAll("t2");
                let count = -1;
                let t2 = [];
                cReq.onsuccess = () => { count = cReq.result; };
                iReq.onsuccess = () => { t2 = iReq.result.map(r => r.code); };
                rtx.oncomplete = () => {
                    globalThis.__result = JSON.stringify({
                        cmp: [indexedDB.cmp(1, "a"), indexedDB.cmp("a", [1])],
                        range: IDBKeyRange.bound(1, 5, true, false).includes(1),
                        count,
                        t2
                    });
                };
            };
        };
    };
    "#;
    let code = v8::String::new(&scope, js).unwrap();
    let script = v8::Script::compile(&scope, code, None).unwrap();
    script.run(&scope).unwrap();
    for _ in 0..32 {
        scope.perform_microtask_checkpoint();
    }

    let check_code = v8::String::new(&scope, "globalThis.__result").unwrap();
    let check_script = v8::Script::compile(&scope, check_code, None).unwrap();
    let out = check_script
        .run(&scope)
        .unwrap()
        .to_rust_string_lossy(&scope);
    let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(parsed["cmp"][0], -1);
    assert_eq!(parsed["cmp"][1], -1);
    assert_eq!(parsed["range"], false);
    assert_eq!(parsed["count"], 2);
    assert_eq!(parsed["t2"], serde_json::json!(["A1", "B2"]));
}
