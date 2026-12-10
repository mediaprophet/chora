// Curated W3C HTML Window, Navigator, Location, History, Performance, Console, CSSStyleDeclaration, and MessageChannel WebIDL slice (`ATP-9B-1`).

typedef double DOMHighResTimeStamp;

enum ScrollRestoration { "auto", "manual" };

dictionary StructuredSerializeOptions {
  sequence<object> transfer = [];
};

[Exposed=Window]
interface Location {
  attribute USVString href;
  readonly attribute USVString origin;
  attribute USVString protocol;
  attribute USVString host;
  attribute USVString hostname;
  attribute USVString port;
  attribute USVString pathname;
  attribute USVString search;
  attribute USVString hash;

  undefined assign(USVString url);
  undefined replace(USVString url);
  undefined reload();
};

[Exposed=Window]
interface History {
  readonly attribute unsigned long length;
  readonly attribute ScrollRestoration scrollRestoration;
  readonly attribute any state;
  undefined go(optional long delta = 0);
  undefined back();
  undefined forward();
  undefined pushState(any data, DOMString unused, optional USVString? url = null);
  undefined replaceState(any data, DOMString unused, optional USVString? url = null);
};

[Exposed=Window]
interface Navigator {
  readonly attribute DOMString userAgent;
  readonly attribute DOMString language;
  readonly attribute boolean onLine;
  readonly attribute unsigned long hardwareConcurrency;
};

[Exposed=*]
interface Performance : EventTarget {
  DOMHighResTimeStamp now();
  readonly attribute DOMHighResTimeStamp timeOrigin;
};

[Exposed=*]
namespace console {
  undefined assert(optional boolean condition = false, any... data);
  undefined clear();
  undefined debug(any... data);
  undefined error(any... data);
  undefined info(any... data);
  undefined log(any... data);
  undefined warn(any... data);
};

[Exposed=Window]
interface CSSStyleDeclaration {
  attribute DOMString cssText;
  readonly attribute unsigned long length;
  DOMString item(unsigned long index);
  DOMString getPropertyValue(DOMString property);
  undefined setProperty(DOMString property, DOMString value, optional DOMString priority = "");
  DOMString removeProperty(DOMString property);
};

[Exposed=*]
interface MessagePort : EventTarget {
  undefined postMessage(any message, optional sequence<object> transfer = []);
  undefined start();
  undefined close();
};

[Exposed=*]
interface MessageChannel {
  constructor();
  readonly attribute MessagePort port1;
  readonly attribute MessagePort port2;
};

[Exposed=Window]
interface Window : EventTarget {
  readonly attribute Window window;
  readonly attribute Window self;
  [SameObject] readonly attribute Document document;
  readonly attribute Location location;
  readonly attribute History history;
  readonly attribute Navigator navigator;
  readonly attribute Performance performance;
  readonly attribute DOMString origin;
  readonly attribute boolean isSecureContext;

  CSSStyleDeclaration getComputedStyle(Element elt, optional DOMString? pseudoElt = null);
  DOMString btoa(DOMString data);
  ByteString atob(DOMString data);
  long setTimeout(any handler, optional long timeout = 0, any... arguments);
  undefined clearTimeout(optional long id = 0);
  long setInterval(any handler, optional long timeout = 0, any... arguments);
  undefined clearInterval(optional long id = 0);
  undefined queueMicrotask(any callback);
  unsigned long requestAnimationFrame(any callback);
  undefined cancelAnimationFrame(unsigned long handle);
  any structuredClone(any value, optional StructuredSerializeOptions options = {});
};
