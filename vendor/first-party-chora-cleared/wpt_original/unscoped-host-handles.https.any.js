// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

// META: global=window,worker

promise_test(async () => {
  for (const reference of [
    "chora-host-key:administrator:ML-DSA-65",
    "chora-host-key:",
    "raw-host-handle",
    "raw-host-handle:default",
  ]) {
    const key = await crypto.subtle.importKey(
      "raw", new TextEncoder().encode(reference),
      {name: "HMAC", hash: "SHA-256"}, false, ["sign", "verify"]
    );
    assert_equals(key.type, "secret");
    assert_equals(key.algorithm.name, "HMAC");
    const message = new TextEncoder().encode("software key material");
    const signature = await crypto.subtle.sign("HMAC", key, message);
    assert_true(await crypto.subtle.verify("HMAC", key, signature, message));
  }
}, "Host-looking bytes import as ordinary software HMAC keys");

promise_test(async () => {
  const marker = new TextEncoder().encode("raw-host-handle:");
  const malformed = new Uint8Array(marker.length + 1);
  malformed.set(marker);
  malformed[marker.length] = 255;
  const key = await crypto.subtle.importKey(
    "raw", malformed, {name: "HMAC", hash: "SHA-256"}, false, ["sign", "verify"]
  );
  const signature = await crypto.subtle.sign("HMAC", key, malformed);
  assert_true(await crypto.subtle.verify("HMAC", key, signature, malformed));
}, "Raw software key bytes do not require valid UTF-8");

promise_test(async () => {
  const key = await crypto.subtle.importKey(
    "raw", new Uint8Array(32).fill(42),
    {name: "HMAC", hash: "SHA-256"}, false, ["sign", "verify"]
  );
  const message = new TextEncoder().encode("ordinary software WebCrypto");
  const signature = await crypto.subtle.sign("HMAC", key, message);
  assert_equals(signature.byteLength, 32);
  assert_true(await crypto.subtle.verify("HMAC", key, signature, message));
}, "Ordinary software keys still import, sign and verify");
