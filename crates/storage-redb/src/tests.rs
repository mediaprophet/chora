use super::*;
use host_capabilities::CapabilityError;
use host_capabilities::net_storage::{StorageAreaKind, StorageCapability};
use serde_json::json;
use tempfile::NamedTempFile;

#[test]
fn redb_partition_isolation_and_private_browsing_never_writes_disk() {
    let tmp = NamedTempFile::new().unwrap();
    let db_path = tmp.path().to_path_buf();
    // Remove empty temp file so redb creates fresh file at db_path.
    drop(tmp);
    let _ = std::fs::remove_file(&db_path);

    let mut svc = RedbStorageService::open(&db_path, StorageQuotaConfig::default()).unwrap();
    let baseline_len = std::fs::metadata(&db_path).unwrap().len();

    // Private browsing writes ONLY to InMemoryBackend — disk file bytes must not grow,
    // and persistent partition must not see private writes.
    svc.set_item(
        "https://priv.example",
        true,
        StorageAreaKind::LocalStorage,
        "secret_tok",
        b"ephemeral-value",
    )
    .unwrap();
    svc.set_item(
        "https://priv.example",
        true,
        StorageAreaKind::Opfs,
        "/draft.bin",
        &[0xAA; 4096],
    )
    .unwrap();
    assert_eq!(std::fs::metadata(&db_path).unwrap().len(), baseline_len);

    assert_eq!(
        svc.get_item(
            "https://priv.example",
            false,
            StorageAreaKind::LocalStorage,
            "secret_tok"
        )
        .unwrap(),
        None
    );
    assert_eq!(
        svc.get_item(
            "https://priv.example",
            true,
            StorageAreaKind::LocalStorage,
            "secret_tok"
        )
        .unwrap()
        .as_deref(),
        Some(b"ephemeral-value".as_slice())
    );

    // Cross-origin & cross-area isolation.
    svc.set_item(
        "https://a.example",
        false,
        StorageAreaKind::LocalStorage,
        "k",
        b"val-a-ls",
    )
    .unwrap();
    svc.set_item(
        "https://a.example",
        false,
        StorageAreaKind::CacheApi,
        "k",
        b"val-a-cache",
    )
    .unwrap();
    svc.set_item(
        "https://b.example",
        false,
        StorageAreaKind::LocalStorage,
        "k",
        b"val-b-ls",
    )
    .unwrap();

    assert_eq!(
        svc.get_item(
            "https://a.example",
            false,
            StorageAreaKind::LocalStorage,
            "k"
        )
        .unwrap()
        .as_deref(),
        Some(b"val-a-ls".as_slice())
    );
    assert_eq!(
        svc.get_item("https://a.example", false, StorageAreaKind::CacheApi, "k")
            .unwrap()
            .as_deref(),
        Some(b"val-a-cache".as_slice())
    );
    assert_eq!(
        svc.get_item(
            "https://b.example",
            false,
            StorageAreaKind::LocalStorage,
            "k"
        )
        .unwrap()
        .as_deref(),
        Some(b"val-b-ls".as_slice())
    );

    // Clear partition clears only that (origin, private_browsing, area).
    svc.clear_partition("https://a.example", false, StorageAreaKind::LocalStorage)
        .unwrap();
    assert_eq!(
        svc.get_item(
            "https://a.example",
            false,
            StorageAreaKind::LocalStorage,
            "k"
        )
        .unwrap(),
        None
    );
    assert_eq!(
        svc.get_item("https://a.example", false, StorageAreaKind::CacheApi, "k")
            .unwrap()
            .as_deref(),
        Some(b"val-a-cache".as_slice())
    );

    // Remove item + empty origin rejection.
    svc.remove_item(
        "https://b.example",
        false,
        StorageAreaKind::LocalStorage,
        "k",
    )
    .unwrap();
    assert_eq!(
        svc.get_item(
            "https://b.example",
            false,
            StorageAreaKind::LocalStorage,
            "k"
        )
        .unwrap(),
        None
    );
    assert_eq!(
        svc.set_item("", false, StorageAreaKind::LocalStorage, "k", b"v"),
        Err(CapabilityError::InvalidContext)
    );

    let _ = std::fs::remove_file(&db_path);
}

#[test]
fn redb_quotas_and_localstorage_5mib_limit_fail_closed() {
    let mut svc = RedbStorageService::in_memory(StorageQuotaConfig {
        origin_quota_bytes: 1024,
        local_storage_quota_bytes: 512,
    })
    .unwrap();

    // LocalStorage UTF-16 budget (512 bytes) fails closed before origin quota (1024).
    let ascii_300 = vec![b'a'; 300]; // 300 UTF-16 code units = 600 bytes > 512!
    assert_eq!(
        svc.set_item(
            "https://q.example",
            false,
            StorageAreaKind::LocalStorage,
            "k1",
            &ascii_300
        ),
        Err(CapabilityError::TooLarge)
    );

    // Fits in 512 UTF-16 bytes.
    let ascii_100 = vec![b'a'; 100]; // 200 UTF-16 bytes
    svc.set_item(
        "https://q.example",
        false,
        StorageAreaKind::LocalStorage,
        "k1",
        &ascii_100,
    )
    .unwrap();

    // Exceeds total origin quota (1024 bytes) in IndexedDb/Opfs.
    let big = vec![0x55u8; 950];
    assert_eq!(
        svc.set_item(
            "https://q.example",
            false,
            StorageAreaKind::Opfs,
            "blob",
            &big
        ),
        Err(CapabilityError::TooLarge)
    );
}

#[test]
fn wpt_idb_key_ordering_and_ranges() {
    // Number < Date < String < Binary < Array, and -0.0 == 0.0, NaN rejected.
    assert!(IdbKey::number(f64::NAN).is_err());
    assert!(IdbKey::date(f64::NAN).is_err());
    assert_eq!(IdbKey::number(-0.0).unwrap(), IdbKey::number(0.0).unwrap());

    let ordered = vec![
        IdbKey::number(f64::NEG_INFINITY).unwrap(),
        IdbKey::number(-10.5).unwrap(),
        IdbKey::number(0.0).unwrap(),
        IdbKey::number(42.0).unwrap(),
        IdbKey::date(0.0).unwrap(),
        IdbKey::date(1_700_000_000_000.0).unwrap(),
        IdbKey::String(String::new()),
        IdbKey::String("a".to_string()),
        IdbKey::String("b".to_string()),
        IdbKey::Binary(vec![]),
        IdbKey::Binary(vec![0x00]),
        IdbKey::Binary(vec![0xFF]),
        IdbKey::array(vec![]).unwrap(),
        IdbKey::array(vec![IdbKey::number(1.0).unwrap()]).unwrap(),
        IdbKey::array(vec![IdbKey::String("a".to_string())]).unwrap(),
    ];
    for pair in ordered.windows(2) {
        assert!(pair[0] < pair[1], "{:?} should be < {:?}", pair[0], pair[1]);
    }

    // Invalid ranges fail closed with DataError.
    assert!(matches!(
        IdbKeyRange::bound(
            IdbKey::number(5.0).unwrap(),
            IdbKey::number(1.0).unwrap(),
            false,
            false
        ),
        Err(IdbError::DataError(_))
    ));
    assert!(matches!(
        IdbKeyRange::bound(
            IdbKey::number(5.0).unwrap(),
            IdbKey::number(5.0).unwrap(),
            true,
            false
        ),
        Err(IdbError::DataError(_))
    ));

    let range = IdbKeyRange::bound(
        IdbKey::number(2.0).unwrap(),
        IdbKey::number(5.0).unwrap(),
        true,
        false,
    )
    .unwrap();
    assert!(!range.includes(&IdbKey::number(2.0).unwrap()));
    assert!(range.includes(&IdbKey::number(3.0).unwrap()));
    assert!(range.includes(&IdbKey::number(5.0).unwrap()));
    assert!(!range.includes(&IdbKey::number(6.0).unwrap()));
}

#[test]
fn wpt_idb_acid_transactions_indexes_explicit_commit_and_partitioning() {
    let engine = IdbEngine::in_memory().unwrap();
    let origin_a = "https://books.example";
    let origin_b = "https://other.example";

    let info = engine
        .open_database(origin_a, false, "library", Some(1))
        .unwrap();
    assert_eq!(info.version, 1);
    assert!(matches!(
        engine.open_database(origin_a, false, "library", Some(0)),
        Err(IdbError::DataError(_))
    ));
    // Version downgrade fails closed.
    engine
        .open_database(origin_a, false, "library", Some(2))
        .unwrap();
    assert!(matches!(
        engine.open_database(origin_a, false, "library", Some(1)),
        Err(IdbError::VersionError(_))
    ));

    // databases() scoped per (origin, private_browsing).
    assert_eq!(engine.databases(origin_a, false).unwrap().len(), 1);
    assert_eq!(engine.databases(origin_a, true).unwrap().len(), 0);
    assert_eq!(engine.databases(origin_b, false).unwrap().len(), 0);

    engine
        .create_object_store(
            origin_a,
            false,
            "library",
            "books",
            Some("isbn".to_string()),
            true,
        )
        .unwrap();
    engine
        .create_index(
            origin_a,
            false,
            "library",
            "books",
            IdbIndexSpec {
                name: "by_title".to_string(),
                key_path: "title".to_string(),
                unique: true,
                multi_entry: false,
            },
        )
        .unwrap();
    engine
        .create_index(
            origin_a,
            false,
            "library",
            "books",
            IdbIndexSpec {
                name: "by_tags".to_string(),
                key_path: "tags".to_string(),
                unique: false,
                multi_entry: true,
            },
        )
        .unwrap();

    // WPT idb-explicit-commit: explicit commit persists and becomes inactive immediately.
    let mut txn = engine
        .begin_transaction(
            origin_a,
            false,
            "library",
            &["books"],
            IdbTransactionMode::ReadWrite,
        )
        .unwrap();
    txn.put(
        "books",
        None,
        json!({"isbn": "one", "title": "Rust Clean Room", "tags": ["rust", "browser"]}),
    )
    .unwrap();
    txn.put(
        "books",
        None,
        json!({"isbn": "two", "title": "PQC Handbook", "tags": ["crypto", "rust"]}),
    )
    .unwrap();
    // Unique index violation leaves prior staged records intact and fails with ConstraintError.
    assert!(matches!(
        txn.put(
            "books",
            None,
            json!({"isbn": "three", "title": "PQC Handbook", "tags": ["dup"]}),
        ),
        Err(IdbError::ConstraintError(_))
    ));
    txn.commit().unwrap();

    // After commit, transaction is inactive.
    assert!(matches!(
        txn.put("books", None, json!({"isbn": "four", "title": "Late"})),
        Err(IdbError::TransactionInactiveError(_))
    ));

    // Abort rolls back staged mutations.
    let mut abort_txn = engine
        .begin_transaction(
            origin_a,
            false,
            "library",
            &["books"],
            IdbTransactionMode::ReadWrite,
        )
        .unwrap();
    abort_txn
        .put(
            "books",
            None,
            json!({"isbn": "ghost", "title": "Should Rollback"}),
        )
        .unwrap();
    abort_txn.abort().unwrap();
    assert!(matches!(
        abort_txn.commit(),
        Err(IdbError::InvalidStateError(_))
    ));

    // ReadOnly transaction verifies committed records and multiEntry index lookup.
    let mut ro = engine
        .begin_transaction(
            origin_a,
            false,
            "library",
            &["books"],
            IdbTransactionMode::ReadOnly,
        )
        .unwrap();
    assert!(matches!(
        ro.put("books", None, json!({"isbn": "ro", "title": "Fail"})),
        Err(IdbError::ReadOnlyError(_))
    ));
    assert_eq!(ro.count("books", None).unwrap(), 2);
    assert!(
        ro.get("books", &IdbKey::String("ghost".to_string()))
            .unwrap()
            .is_none()
    );

    let rust_books = ro
        .index_get_all(
            "books",
            "by_tags",
            Some(&IdbKeyRange::only(IdbKey::String("rust".to_string())).unwrap()),
        )
        .unwrap();
    assert_eq!(rust_books.len(), 2);

    let by_title = ro
        .index_get(
            "books",
            "by_title",
            &IdbKey::String("PQC Handbook".to_string()),
        )
        .unwrap()
        .unwrap();
    assert_eq!(by_title["isbn"], "two");
}

#[test]
fn sanctuary_nquin48_q42_v3_and_qar_round_trip() {
    let q = NQuin48::new(10, 20, 30, 40, 50);
    assert!(q.verify_parity());
    let mut bytes = q.to_le_bytes();
    assert_eq!(NQuin48::from_le_bytes(&bytes).unwrap(), q);
    bytes[0] ^= 0x01;
    assert!(NQuin48::from_le_bytes(&bytes).is_err());

    let mut q42 = Q42VolumeHeaderV3::new(7);
    q42.add_block("shards/0001.q42", b"sample-nquin-payload", 1_700_000_000);
    let encoded_q42 = q42.encode_cbor().unwrap();
    let decoded_q42 = Q42VolumeHeaderV3::decode_and_verify(&encoded_q42).unwrap();
    assert_eq!(decoded_q42, q42);

    let ts = PreservedEvidentiaryTimestamps {
        original_created_at_unix: 1_700_000_000,
        original_modified_at_unix: 1_700_000_100,
        sanctuary_ingested_at_unix: 1_700_000_200,
        archived_superseded_at_unix: 1_700_000_300,
    };
    let mut bridge = SanctuaryVolumeBridge::new();
    bridge
        .push_qar_entry(
            "entry-1",
            "sanctuary://idb/books/v1",
            1,
            b"archived-snapshot-v1".to_vec(),
            ts,
            "did:qualia:steward-1",
        )
        .unwrap();
    bridge
        .push_qar_entry(
            "entry-2",
            "sanctuary://idb/books/v2",
            2,
            b"archived-snapshot-v2".to_vec(),
            ts,
            "did:qualia:steward-1",
        )
        .unwrap();

    struct MemSink {
        qar: Vec<u8>,
        q42: Vec<u8>,
    }
    impl SanctuaryArchiveSink for MemSink {
        fn write_qar_snapshot(&mut self, container_bytes: &[u8]) -> Result<(), String> {
            self.qar = container_bytes.to_vec();
            Ok(())
        }
        fn write_q42_volume(&mut self, volume_bytes: &[u8]) -> Result<(), String> {
            self.q42 = volume_bytes.to_vec();
            Ok(())
        }
    }

    let mut sink = MemSink {
        qar: Vec::new(),
        q42: Vec::new(),
    };
    bridge.flush_to_sink(&mut sink, &q42).unwrap();
    let recalled = SanctuaryVolumeBridge::verify_and_read_qar(&sink.qar).unwrap();
    assert_eq!(recalled.len(), 2);
    assert_eq!(recalled[0].1, b"archived-snapshot-v1");
    assert_eq!(recalled[1].1, b"archived-snapshot-v2");
    assert_eq!(recalled[0].0.offset % (QAR_ENTRY_ALIGN as u64), 0);
    assert_eq!(recalled[1].0.offset % (QAR_ENTRY_ALIGN as u64), 0);

    // Tampered QAR payload fails closed.
    let mut tampered = sink.qar.clone();
    let off = recalled[0].0.offset as usize;
    tampered[off] ^= 0xFF;
    assert!(SanctuaryVolumeBridge::verify_and_read_qar(&tampered).is_err());
}
