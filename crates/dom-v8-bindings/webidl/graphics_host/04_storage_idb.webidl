// W3C Web Storage & IndexedDB 3.0 WebIDL slice for Worker 9C.

enum IDBRequestReadyState {
  "pending",
  "done"
};

enum IDBTransactionMode {
  "readonly",
  "readwrite",
  "versionchange"
};

enum IDBTransactionDurability {
  "default",
  "strict",
  "relaxed"
};

enum IDBCursorDirection {
  "next",
  "nextunique",
  "prev",
  "prevunique"
};

dictionary IDBObjectStoreParameters {
  (DOMString or sequence<DOMString>)? keyPath = null;
  boolean autoIncrement = false;
};

dictionary IDBIndexParameters {
  boolean unique = false;
  boolean multiEntry = false;
};

dictionary IDBTransactionOptions {
  IDBTransactionDurability durability = "default";
};

dictionary IDBDatabaseInfo {
  DOMString name;
  unsigned long long version;
};

interface Storage {
  readonly attribute unsigned long length;
  DOMString? key(unsigned long index);
  DOMString? getItem(DOMString key);
  undefined setItem(DOMString key, DOMString value);
  undefined removeItem(DOMString key);
  undefined clear();
};

interface StorageEvent {
  constructor(DOMString type, optional object eventInitDict = {});
  readonly attribute DOMString? key;
  readonly attribute DOMString? oldValue;
  readonly attribute DOMString? newValue;
  readonly attribute USVString url;
  readonly attribute Storage? storageArea;
};

interface IDBVersionChangeEvent {
  constructor(DOMString type, optional object eventInitDict = {});
  readonly attribute unsigned long long oldVersion;
  readonly attribute unsigned long long? newVersion;
};

interface IDBKeyRange {
  readonly attribute any lower;
  readonly attribute any upper;
  readonly attribute boolean lowerOpen;
  readonly attribute boolean upperOpen;
  boolean includes(any key);
  static IDBKeyRange only(any value);
  static IDBKeyRange lowerBound(any lower, optional boolean open = false);
  static IDBKeyRange upperBound(any upper, optional boolean open = false);
  static IDBKeyRange bound(any lower, any upper, optional boolean lowerOpen = false, optional boolean upperOpen = false);
};

interface IDBRequest {
  readonly attribute any result;
  readonly attribute any error;
  readonly attribute any source;
  readonly attribute IDBTransaction? transaction;
  readonly attribute IDBRequestReadyState readyState;
  readonly attribute any onsuccess;
  readonly attribute any onerror;
};

interface IDBOpenDBRequest : IDBRequest {
  readonly attribute any onblocked;
  readonly attribute any onupgradeneeded;
};

interface IDBDatabase {
  readonly attribute DOMString name;
  readonly attribute unsigned long long version;
  readonly attribute any objectStoreNames;
  readonly attribute any onabort;
  readonly attribute any onclose;
  readonly attribute any onerror;
  readonly attribute any onversionchange;
  IDBTransaction transaction((DOMString or sequence<DOMString>) storeNames, optional IDBTransactionMode mode = "readonly", optional IDBTransactionOptions options = {});
  undefined close();
  IDBObjectStore createObjectStore(DOMString name, optional IDBObjectStoreParameters options = {});
  undefined deleteObjectStore(DOMString name);
};

interface IDBTransaction {
  readonly attribute any objectStoreNames;
  readonly attribute IDBTransactionMode mode;
  readonly attribute IDBTransactionDurability durability;
  readonly attribute IDBDatabase db;
  readonly attribute any error;
  readonly attribute any onabort;
  readonly attribute any oncomplete;
  readonly attribute any onerror;
  IDBObjectStore objectStore(DOMString name);
  undefined commit();
  undefined abort();
};

interface IDBObjectStore {
  attribute DOMString name;
  readonly attribute any keyPath;
  readonly attribute any indexNames;
  readonly attribute IDBTransaction transaction;
  readonly attribute boolean autoIncrement;
  IDBRequest put(any value, optional any key);
  IDBRequest add(any value, optional any key);
  IDBRequest delete(any query);
  IDBRequest clear();
  IDBRequest get(any query);
  IDBRequest getKey(any query);
  IDBRequest getAll(optional any query = null, optional unsigned long count);
  IDBRequest getAllKeys(optional any query = null, optional unsigned long count);
  IDBRequest count(optional any query = null);
  IDBRequest openCursor(optional any query = null, optional IDBCursorDirection direction = "next");
  IDBRequest openKeyCursor(optional any query = null, optional IDBCursorDirection direction = "next");
  IDBIndex createIndex(DOMString name, (DOMString or sequence<DOMString>) keyPath, optional IDBIndexParameters options = {});
  IDBIndex index(DOMString name);
  undefined deleteIndex(DOMString name);
};

interface IDBIndex {
  attribute DOMString name;
  readonly attribute IDBObjectStore objectStore;
  readonly attribute any keyPath;
  readonly attribute boolean multiEntry;
  readonly attribute boolean unique;
  IDBRequest get(any query);
  IDBRequest getKey(any query);
  IDBRequest getAll(optional any query = null, optional unsigned long count);
  IDBRequest getAllKeys(optional any query = null, optional unsigned long count);
  IDBRequest count(optional any query = null);
  IDBRequest openCursor(optional any query = null, optional IDBCursorDirection direction = "next");
  IDBRequest openKeyCursor(optional any query = null, optional IDBCursorDirection direction = "next");
};

interface IDBCursor {
  readonly attribute any source;
  readonly attribute IDBCursorDirection direction;
  readonly attribute any key;
  readonly attribute any primaryKey;
  readonly attribute IDBRequest request;
  undefined advance(unsigned long count);
  undefined continue(optional any key);
  undefined continuePrimaryKey(any key, any primaryKey);
  IDBRequest update(any value);
  IDBRequest delete();
};

interface IDBCursorWithValue : IDBCursor {
  readonly attribute any value;
};

interface IDBFactory {
  IDBOpenDBRequest open(DOMString name, optional unsigned long long version);
  IDBOpenDBRequest deleteDatabase(DOMString name);
  Promise<sequence<IDBDatabaseInfo>> databases();
  short cmp(any first, any second);
};
