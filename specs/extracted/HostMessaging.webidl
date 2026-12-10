// Clean-Room Black-Box WebIDL Contract for Lifecycle-Managed Host Messaging
// Extracted for WP-0B (`webidl-codegen`) and WP-9 (`dom-v8-bindings`)

// This transport confers no ambient host capability.
// All requests are origin-scoped, lifecycle-bound, and denied if unhandled.
[Exposed=Window]
interface HostMessaging {
    Promise<DOMString> request(DOMString channel, DOMString payload);
};

partial interface Navigator {
    [SameObject] readonly attribute HostMessaging host;
};
