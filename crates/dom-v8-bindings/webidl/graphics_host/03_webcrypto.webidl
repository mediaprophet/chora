// W3C WebCrypto + Post-Quantum & Host Keystore Admission WebIDL slice for Worker 9C.

typedef (object or DOMString) AlgorithmIdentifier;
typedef (ArrayBuffer or ArrayBufferView) CryptoBufferSource;

enum KeyType {
  "public",
  "private",
  "secret"
};

enum KeyUsage {
  "encrypt",
  "decrypt",
  "sign",
  "verify",
  "deriveKey",
  "deriveBits",
  "wrapKey",
  "unwrapKey",
  "encapsulateBits",
  "encapsulateKey",
  "decapsulateBits",
  "decapsulateKey"
};

enum KeyFormat {
  "raw",
  "raw-public",
  "raw-secret",
  "spki",
  "pkcs8",
  "jwk"
};

interface CryptoKey {
  readonly attribute KeyType type;
  readonly attribute boolean extractable;
  readonly attribute object algorithm;
  readonly attribute object usages;
};

interface SubtleCrypto {
  Promise<any> encrypt(AlgorithmIdentifier algorithm, CryptoKey key, CryptoBufferSource data);
  Promise<any> decrypt(AlgorithmIdentifier algorithm, CryptoKey key, CryptoBufferSource data);
  Promise<any> sign(AlgorithmIdentifier algorithm, CryptoKey key, CryptoBufferSource data);
  Promise<any> verify(AlgorithmIdentifier algorithm, CryptoKey key, CryptoBufferSource signature, CryptoBufferSource data);
  Promise<any> digest(AlgorithmIdentifier algorithm, CryptoBufferSource data);
  Promise<any> generateKey(AlgorithmIdentifier algorithm, boolean extractable, sequence<KeyUsage> keyUsages);
  Promise<any> deriveKey(AlgorithmIdentifier algorithm, CryptoKey baseKey, AlgorithmIdentifier derivedKeyType, boolean extractable, sequence<KeyUsage> keyUsages);
  Promise<ArrayBuffer> deriveBits(AlgorithmIdentifier algorithm, CryptoKey baseKey, optional unsigned long? length = null);
  Promise<CryptoKey> importKey(KeyFormat format, any keyData, AlgorithmIdentifier algorithm, boolean extractable, sequence<KeyUsage> keyUsages);
  Promise<any> exportKey(KeyFormat format, CryptoKey key);
  Promise<any> wrapKey(KeyFormat format, CryptoKey key, CryptoKey wrappingKey, AlgorithmIdentifier wrapAlgorithm);
  Promise<CryptoKey> unwrapKey(KeyFormat format, CryptoBufferSource wrappedKey, CryptoKey unwrappingKey, AlgorithmIdentifier unwrapAlgorithm, AlgorithmIdentifier unwrappedKeyAlgorithm, boolean extractable, sequence<KeyUsage> keyUsages);
  Promise<any> encapsulateBits(AlgorithmIdentifier encapsulationAlgorithm, CryptoKey encapsulationKey);
  Promise<any> encapsulateKey(AlgorithmIdentifier encapsulationAlgorithm, CryptoKey encapsulationKey, AlgorithmIdentifier sharedKeyAlgorithm, boolean extractable, sequence<KeyUsage> keyUsages);
  Promise<ArrayBuffer> decapsulateBits(AlgorithmIdentifier decapsulationAlgorithm, CryptoKey decapsulationKey, CryptoBufferSource ciphertext);
  Promise<CryptoKey> decapsulateKey(AlgorithmIdentifier decapsulationAlgorithm, CryptoKey decapsulationKey, CryptoBufferSource ciphertext, AlgorithmIdentifier sharedKeyAlgorithm, boolean extractable, sequence<KeyUsage> keyUsages);
};

interface Crypto {
  ArrayBufferView getRandomValues(ArrayBufferView array);
  DOMString randomUUID();
  [SameObject] readonly attribute SubtleCrypto subtle;
};
