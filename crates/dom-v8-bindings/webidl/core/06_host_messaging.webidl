// Lifecycle-managed HostMessaging WebIDL slice + WPT-compat Navigator.chora alias (`ATP-9B-1`).

[Exposed=Window]
interface HostMessaging {
  Promise<DOMString> request(DOMString channel, DOMString payload);
};

[Exposed=Window]
interface ChoraMessaging {
  Promise<DOMString> request(DOMString channel, DOMString payload);
};

partial interface Navigator {
  [SameObject] readonly attribute HostMessaging host;
  [SameObject] readonly attribute ChoraMessaging chora;
};
