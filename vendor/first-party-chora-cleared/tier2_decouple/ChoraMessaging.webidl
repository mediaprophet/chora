// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

// This transport confers no host capability. Unhandled requests are denied.
[Exposed=Window]
interface ChoraMessaging {
    Promise<DOMString> request(DOMString channel, DOMString payload);
};

partial interface Navigator {
    [SameObject] readonly attribute ChoraMessaging chora;
};
