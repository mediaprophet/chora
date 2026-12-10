// WHATWG Fetch, File API, WebSockets & WebTransport WebIDL slice for Worker 9C.

enum BinaryType {
  "blob",
  "arraybuffer"
};

enum RequestMode {
  "navigate",
  "same-origin",
  "no-cors",
  "cors"
};

enum RequestCredentials {
  "omit",
  "same-origin",
  "include"
};

enum ResponseType {
  "basic",
  "cors",
  "default",
  "error",
  "opaque",
  "opaqueredirect"
};

dictionary BlobPropertyBag {
  DOMString type = "";
  DOMString endings = "transparent";
};

dictionary FilePropertyBag {
  DOMString type = "";
  DOMString endings = "transparent";
  long long lastModified;
};

interface Blob {
  constructor(optional sequence<any> blobParts, optional BlobPropertyBag options = {});
  readonly attribute unsigned long long size;
  readonly attribute DOMString type;
  Blob slice(optional long long start, optional long long end, optional DOMString contentType);
  any stream();
  Promise<USVString> text();
  Promise<ArrayBuffer> arrayBuffer();
  Promise<Uint8Array> bytes();
};

interface File : Blob {
  constructor(sequence<any> fileBits, USVString fileName, optional FilePropertyBag options = {});
  readonly attribute DOMString name;
  readonly attribute long long lastModified;
};

interface FormData {
  constructor();
  undefined append(USVString name, any value, optional USVString filename);
  undefined delete(USVString name);
  any get(USVString name);
  sequence<any> getAll(USVString name);
  boolean has(USVString name);
  undefined set(USVString name, any value, optional USVString filename);
};

interface Headers {
  constructor(optional any init);
  undefined append(ByteString name, ByteString value);
  undefined delete(ByteString name);
  ByteString? get(ByteString name);
  sequence<ByteString> getSetCookie();
  boolean has(ByteString name);
  undefined set(ByteString name, ByteString value);
};

interface Request {
  constructor(any input, optional object init = {});
  readonly attribute ByteString method;
  readonly attribute USVString url;
  [SameObject] readonly attribute Headers headers;
  readonly attribute DOMString destination;
  readonly attribute USVString referrer;
  readonly attribute RequestMode mode;
  readonly attribute RequestCredentials credentials;
  readonly attribute any signal;
  readonly attribute any body;
  readonly attribute boolean bodyUsed;
  Request clone();
  Promise<ArrayBuffer> arrayBuffer();
  Promise<Blob> blob();
  Promise<FormData> formData();
  Promise<any> json();
  Promise<USVString> text();
  Promise<Uint8Array> bytes();
};

interface Response {
  constructor(optional any body = null, optional object init = {});
  static Response error();
  static Response redirect(USVString url, optional unsigned short status = 302);
  static Response json(any data, optional object init = {});
  readonly attribute ResponseType type;
  readonly attribute USVString url;
  readonly attribute boolean redirected;
  readonly attribute unsigned short status;
  readonly attribute boolean ok;
  readonly attribute ByteString statusText;
  [SameObject] readonly attribute Headers headers;
  readonly attribute any body;
  readonly attribute boolean bodyUsed;
  Response clone();
  Promise<ArrayBuffer> arrayBuffer();
  Promise<Blob> blob();
  Promise<FormData> formData();
  Promise<any> json();
  Promise<USVString> text();
  Promise<Uint8Array> bytes();
};

interface CloseEvent {
  constructor(DOMString type, optional object eventInitDict = {});
  readonly attribute boolean wasClean;
  readonly attribute unsigned short code;
  readonly attribute USVString reason;
};

interface WebSocket {
  const unsigned short CONNECTING = 0;
  const unsigned short OPEN = 1;
  const unsigned short CLOSING = 2;
  const unsigned short CLOSED = 3;

  constructor(USVString url, optional (DOMString or sequence<DOMString>) protocols = []);
  readonly attribute USVString url;
  readonly attribute unsigned short readyState;
  readonly attribute unsigned long long bufferedAmount;
  readonly attribute any onopen;
  readonly attribute any onerror;
  readonly attribute any onclose;
  readonly attribute any onmessage;
  readonly attribute DOMString extensions;
  readonly attribute DOMString protocol;
  attribute DOMString binaryType;
  undefined close(optional unsigned short code, optional USVString reason);
  undefined send(any data);
};

interface WebTransport {
  constructor(USVString url, optional object options = {});
  readonly attribute Promise<undefined> ready;
  readonly attribute Promise<object> closed;
  readonly attribute Promise<undefined> draining;
  undefined close(optional object closeInfo = {});
  Promise<object> createBidirectionalStream(optional object options = {});
  readonly attribute any incomingBidirectionalStreams;
  Promise<any> createUnidirectionalStream(optional object options = {});
  readonly attribute any incomingUnidirectionalStreams;
  readonly attribute any datagrams;
};
