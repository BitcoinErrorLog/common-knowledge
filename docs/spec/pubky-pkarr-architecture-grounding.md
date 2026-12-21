<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pubky and PKARR Architecture Grounding for Common Knowledge

Code-verified engineering reference grounding **Common Knowledge** (`BitcoinErrorLog/common-knowledge`, CLI `ck`, `/pub/common-knowledge/v1/`, `/priv/common-knowledge/v1/`, `common-knowledge.*.v1`; per `OL2`, renamed from the initial seed Pubky Open Lab and temporary codename Mixup) in the live Pubky, PKARR, Mainline DHT, Indexer, Social/Market specs, and Paykit v0.2 source trees. Every crate name, version, commit SHA, struct, function signature, URI pattern, wire format, and constant below is verified directly against source code.
- **Related normative specifications:** [`docs/spec/common-knowledge-v1.md`](common-knowledge-v1.md), [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md), [`docs/spec/phase-0-harnesses.md`](phase-0-harnesses.md), [`plans/common-knowledge-phase-0.plan.md`](../../plans/common-knowledge-phase-0.plan.md), [`docs/decisions.md`](../decisions.md)

## 0. Audited Repository Baseline

| Repository | Audited Commit | Crate / Package Version | Status Notes |
| --- | --- | --- | --- |
| `pubky/pkarr` | `ff0ee2e` (`main`) | `pkarr` `9.0.0`, `pkarr-relay` `0.6.4` | Active; uses `ed25519-dalek` v3, `mainline` v8, `simple-dns`, `rustls` RFC 7250 RPK |
| `pubky/mainline` | `f362949` (`main`) | `mainline` `8.0.1` | Active; single-actor UDP KRPC DHT supporting BEP 5, BEP 42, and BEP 44 |
| `pubky/pubky-homeserver` | `a6ec75b4` (local `/workspace`) | `pubky`, `pubky-common`, `pubky-homeserver`, `pubky-testnet`, `@synonymdev/pubky` `0.20.0` | Workspace on `main` (ahead of `0.18.0` tag; includes parent/child grants, `pkarr` v9) |
| `pubky/pubky-social-specs` | `7682986` (`main`) | `pubky-social-specs` `1.0.0` | Merged v1 rewrite (`/pub/social/v1/`, `/priv/social/v1/`); supersedes `pubky-app-specs` `0.8.1` |
| `pubky/pubky-market-specs` | `5a3e943` (`main`) | `pubky-market-specs` `0.3.0` | Defines EdDSA compact JWS attestations and `pubky-priv-aead/v1` encrypted `/priv/` format |
| `pubky/pubky-indexer` | `75c7afc` (`main`) | `@synonymdev/pubky-indexer` `0.3.0` | Client-side homeserver crawler, BLAKE3 hash verifier, AES-256-GCM saved index v8 |
| `pubky/paykit-rs` | `73316bf` (`master`) | `paykit-lib`, `paykit-sdk`, `paykit-router`, `paykit-ffi` `0.2.0-rc1` | Built on `pubky/pubky-dispatch` (pinned rev `de85a1f3`, spec rev `9914f7c2`) |
| `pubky/agent-skills` | `71da9ae` (`main`) | N/A (reference docs) | Production guardrails snapshot (tracks released `0.18.0` / `0.8.1` vs unreleased `main`) |
| `pubky/pubky-crypto` | `04d6a8d` (`main`) | None (`README.MD` contains only `WIP`) | Empty placeholder repository; no shipped Rust or JS code yet |
| `pubky/keys-management-spec` | Does not exist under `pubky` | N/A | Verified absent across all 82 `pubky/*` repos; `:rwe` scoped encryption key spec and `signedApprovalV1` live in `pubky/pubky-homeserver` (`docs/scoped-encryption-keys.md`, `pubky-common/src/encryption_keys.rs`) |

---

## 1. PKARR Identity and Mainline DHT (`pubky/pkarr` and `pubky/mainline`)

### 1.1 Ed25519 Key Encoding (`z-base-32`)

In `pkarr/src/types/keys.rs`, `pkarr::Keypair` wraps `ed25519_dalek::SigningKey` (v3) and `pkarr::PublicKey` wraps `ed25519_dalek::VerifyingKey`.

- **Wire and identifier encoding:** `PublicKey::to_z32()` (and `pkarr::PublicKey`'s `Display`) encodes the 32-byte compressed Ed25519 public key with `base32::encode(base32::Alphabet::Z, self.0.as_bytes())` using alphabet `ybndrfg8ejkmcpqxot1uwisza345h769` (unpadded, lowercase). Every valid public key is **exact length 52 ASCII characters**. Because `256 mod 5 = 1`, the 52nd character's top bit carries the final key bit while its lower 4 bits are zero, so the trailing character is always `y` (index 0) or `o` (index 16).
- **URI string form:** `PublicKey::to_uri_string()` returns `pk:<52-char-z32>`.
- **Flexible parsing (`PublicKey::from_str` / `TryFrom<String>`):** strips optional scheme (`pk:`, `https://`, etc.), userinfo, port, path, query, fragment, and trailing dot, then extracts the TLD label (last dot-separated segment) before z-base-32 decoding and Edwards point decompression. Errors are `PublicKeyError::{InvalidPublicKeyLength, InvalidEd25519PublicKey, InvalidPublicKeyEncoding}`.
- **Keypair and PublicKey methods:**
  - `pkarr::Keypair`: `random()`, `from_secret_key(&[u8; 32])`, `secret_key()` (returns `[u8; 32]`), `public_key()` (returns `PublicKey`), `sign(&[u8])` (returns `Signature`), `verify(&[u8], &Signature)`, `to_z32()`, `to_uri_string()`, `from_secret_key_file(&Path)`, `write_secret_key_file(&Path)`.
  - `pkarr::PublicKey`: `to_z32()`, `to_uri_string()`, `verify(&[u8], &Signature)`, `verifying_key()`, `to_bytes()` (returns `[u8; 32]`), `as_bytes()` (returns `&[u8; 32]`), `to_public_key_der()` (RFC 7250 SPKI DER).
- **Pubky wrapper nuance (`pubky-common/src/keys.rs`):** `pubky_common::crypto::PublicKey` wraps `pkarr::PublicKey` and changes `Display` to render `pubky<z32>` (57 chars), while `Serialize`/`Deserialize` (human-readable) and `PublicKey::z32()` produce the bare 52-char z-base-32 string. **Always call `.z32()`** (never `.to_string()`) when writing hostnames, query parameters, JSON fields, or `pubky-social-specs` `PubkyId` values.

### 1.2 `SignedPacket` Wire Format over BEP 44

Defined in `pkarr/src/types/signed_packet.rs`, `pkarr/src/types/timestamp.rs`, and `pkarr/src/dht/client.rs`:

- **DNS payload (`v`):** A compressed DNS reply packet built via `simple_dns::Packet::new_reply(0)` and `packet.build_bytes_vec_compressed()`. Strictly capped at **1,000 bytes** (`SignedPacketBuildError::PacketTooLarge`).
- **Full binary representation (`SignedPacket::as_bytes()`):**
  - `bytes[0..32]`: 32-byte Ed25519 public key.
  - `bytes[32..96]`: 64-byte Ed25519 signature.
  - `bytes[96..104]`: 8-byte big-endian `u64` UNIX timestamp in microseconds (`seq`).
  - `bytes[104..]`: `0..=1000` bytes compressed DNS packet.
  - `SignedPacket::MAX_BYTES = 104 + 1000 = 1104`.
- **Relay HTTP payload (`to_relay_payload()` / `from_relay_payload(&PublicKey, Bytes)`):** Omits the 32-byte public key (which travels in the URL path): `<64B sig><8B BE u64 micros><0..=1000B DNS>`, maximum **1,072 bytes**.
- **Persistent storage serialization (`serialize()` / `deserialize()`):** Prepends an unsigned 8-byte big-endian `last_seen` timestamp in microseconds (`1112` bytes max). On `deserialize()`, a `last_seen` more than 60 seconds in the future is reset to `0`, and **signature verification is skipped** (only public key and DNS structure are checked; treat deserialized cache entries as trusted local storage only).
- **BEP 44 signing preimage (no salt):**
  - Bencoded concatenation `3:seqi<timestamp_u64>e1:v<len>:<encoded_dns_packet>`.
  - DHT target `Id`: `SHA-1(32-byte public key)` (`mainline::MutableItem::target_from_key(pubkey, None)`).
- **Timestamp `seq` monotonicity (`pkarr/src/types/timestamp.rs`):**
  - `Timestamp::now()` guards a process-wide `static LAST_TIMESTAMP: Mutex<u64>` and computes `micros.max(last.saturating_add(1))`, guaranteeing strictly increasing microsecond sequence numbers within one process (saturating at `u64::MAX`).
  - `SignedPacket::more_recent_than(&other)`: higher `timestamp()` wins; equal `timestamp()` tie-breaks by lexicographically greater `encoded_packet()`.
  - `Timestamp::fmt` encodes the 8 big-endian bytes in Crockford Base32.
- **Caching and republishing TTLs (`pkarr/src/lib.rs`, `client/builder.rs`, `client/client_impl.rs`):**
  - `DEFAULT_MINIMUM_TTL: u32 = 300` (5 minutes).
  - `DEFAULT_MAXIMUM_TTL: u32 = 86_400` (24 hours).
  - `DEFAULT_CACHE_SIZE: usize = 1000` (in-memory LRU cache).
  - `SignedPacket::ttl(min, max)` takes the smallest resource-record TTL in the DNS answers section (or `min` when answers are empty) and clamps it to `[min, max]`. For standard Pubky `_pubky` records (`3,600 s` RR TTL, SDK stale threshold 1 hour), Common Knowledge clients MUST honor the clamped signed RR TTL (`3,600 s` default) rather than overriding cache lifetime with a longer window such as 6 hours, which would retain stale moved homeserver endpoints.
  - `DEFAULT_DHT_REQUEST_TIMEOUT = Duration::from_secs(2)`.
  - `DEFAULT_RELAY_REQUEST_TIMEOUT = Duration::from_secs(5)`.
  - `DEFAULT_MAX_RECURSION_DEPTH: u8 = 7` (for recursive `HTTPS`/`SVCB` target resolution).
  - `ResolvePolicy`: `CacheOnly`, `CacheFirst`, `NetworkOnly`.
  - `CombinedBackend`: runs DHT and HTTP relays concurrently on `publish()` (returns max `StoredNodeCount`), races them on `CacheFirst`, and joins both on `NetworkOnly` (returning the most recent packet across both).
  - **Multi-device sequence coordination:** Because `Timestamp::now()` is only process-monotonic, any multi-device publisher writing PKARR packets for the same key MUST read the latest published packet first, persist its last published `seq`, and publish with `max(now_micros, observed_seq + 1, persisted_seq + 1)` to prevent rejected or divergent publishes (`PublishError::NotMostRecent`).

### 1.3 HTTP Relay Protocol vs Direct Mainline UDP DHT Mode

Defined in `pkarr/src/relay_client.rs` and `pkarr/relay/src/{handlers,config,rate_limiting}.rs`:

- **Default mainnet relays (`DEFAULT_RELAYS`):** `["https://pkarr.pubky.app", "https://pkarr.pubky.org"]`.
- **Publish (`PUT /<z32-pubkey>`):**
  - Request body: `RelayPayload` (at most 1,072 bytes).
  - Responses:
    - `204 No Content` with optional `Pkarr-Dht-Stored-Nodes: <n>` header (client defaults to `1` when omitted).
    - `400 Bad Request` (invalid key or signature).
    - `409 Conflict` or `428 Precondition Required` (mapped to `PublishError::NotMostRecent`).
    - `413 Payload Too Large` (body exceeds 1,072 bytes).
    - `429 Too Many Requests` / `503 Service Unavailable`.
- **Resolve (`GET /<z32-pubkey>`):**
  - Query parameter: `?policy=cache-only|cache-first|network-only`.
  - Request headers: optional `If-Modified-Since` (clamped to `Fri, 31 Dec 9999 23:59:59 GMT` for out-of-range timestamps); `Cache-Control: no-cache, no-store, must-revalidate` when `ResolvePolicy::NetworkOnly`.
  - Responses:
    - `200 OK`: `Content-Type: application/pkarr.org/relays#payload`, `Memento-Datetime` (parsed as `last_seen`), `Last-Modified`, `Cache-Control: public, max-age=<ttl>`, body = `RelayPayload`.
    - `304 Not Modified`: cache hit remains fresh.
    - `404 Not Found`: may carry `Pkarr-Invalid-Signed-Packet-Seq: <i64>` if the DHT holds a higher-seq BEP 44 item that is not a valid `SignedPacket`.
- **Relay operator defaults (`pkarr-relay`):** `DEFAULT_HTTP_PORT = 6881`, `DEFAULT_CACHE_SIZE = 1_000_000` (LMDB), `RateLimiterConfig::default()` sets `quota`, `dht_quota`, and `user_dht_quota` to `2 req/s` per normalized IP. Common Knowledge relay clients MUST default their outbound PKARR relay rate limiter to **`2 req/s`** and adapt upward or downward strictly on explicit operator policy or HTTP `429` (`Retry-After`), never assuming a `5 req/s` baseline across arbitrary community relays.
- **Upstream `pkarr` bug to avoid in Common Knowledge:** In `pkarr` `ff0ee2e` (`pkarr/src/extra/endpoints/mod.rs:53-63`), `Client::resolve_svcb_endpoint(qname)` mistakenly invokes `self.resolve_https_endpoints(qname)` instead of `self.resolve_svcb_endpoints(qname)`. Callers resolving `SVCB` records must call the stream API `resolve_svcb_endpoints(qname)` directly.

### 1.4 Sharing One `mainline::Dht` Between PKARR (`BEP 44`) and BitTorrent v2 (`BEP 52`)

In `pubky/mainline` `v8.0.1` (`mainline/src/{dht.rs, async_dht.rs, common/id.rs, rpc/config.rs}`):

- **Single actor and UDP socket:** `mainline::Dht::new(config)` or `Dht::builder()...build()` spawns one background OS thread (`"Mainline Dht actor thread"`) owning one `KrpcSocket` (single UDP port) and one `RoutingTable` with BEP 42 secure node IDs (CRC32C Castagnoli) and `DEFAULT_BOOTSTRAP_NODES = ["router.bittorrent.com:6881", "dht.transmissionbt.com:6881", "dht.libtorrent.org:25401", "relay.pkarr.org:6881"]`.
- **Async handle (`AsyncDht`):** Synchronous `Dht` methods are deprecated in v8; call `dht.as_async()` to obtain `mainline::async_dht::AsyncDht`, which wraps a cheaply `Clone`-able `flume::Sender<ActorMessage>`.
- **Combined BEP 44 + BEP 5 API on the SAME `AsyncDht`:**
  - **BEP 44 (PKARR):**
    - `put_mutable(item: MutableItem, cas: Option<i64>)` (returns `Result<PutOutcome, PutMutableError>`)
    - `get_mutable(public_key: &[u8; 32], salt: Option<&[u8]>, more_recent_than: Option<i64>)` (returns `GetStream<MutableItem>`)
    - `get_mutable_detailed(...)` (returns `GetMutableDetailed`)
    - `get_mutable_most_recent(public_key: &[u8; 32], salt: Option<&[u8]>)` (returns `Option<MutableItem>`)
    - `put_immutable(value: &[u8])` (returns `Result<Id, PutQueryError>`)
    - `get_immutable(target: Id)` (returns `Option<Box<[u8]>>`)
  - **BEP 5 (BitTorrent peer discovery, compatible with BEP 52 v2):**
    - `get_peers(info_hash: Id)` (returns `GetStream<Vec<SocketAddrV4>>`)
    - `announce_peer(info_hash: Id, port: Option<u16>)` (returns `Result<Id, PutQueryError>`)
    - `find_node(target: Id)` (returns `Box<[Node]>`)
  - **BEP 52 info-hash truncation rule:** `mainline::Id` is 20 bytes (`ID_SIZE = 20`). For BitTorrent v2 (`BEP 52`), the Mainline DHT `info_hash` passed to `get_peers` and `announce_peer` is the **first 20 bytes** of the 32-byte SHA-256 v2 info-hash.
- **CRITICAL INTEGRATION GAP IN `pkarr` `v9.0.0` AND `libtorrent` COEXISTENCE RULES:**
  - In `pkarr/src/dht/client.rs`, `pkarr::dht::DhtClient` stores `inner: AsyncDht` as a private field and unconditionally constructs a brand-new `mainline::Dht::new(config.into_mainline())` inside `DhtClient::build()`. Neither `pkarr::ClientBuilder` nor `pkarr::Client` accepts an externally constructed `mainline::AsyncDht` or exposes its internal `AsyncDht`.
  - **Exact `pkarr` v9 public API constraint (`PG-P1-02`):** `SignedPacket::from_bytes` is **private** (`fn from_bytes`) and cannot be called from external crates. The public verifying constructor is `SignedPacket::from_relay_payload(public_key: &PublicKey, payload: &Bytes)` where `payload` is `[64B signature][8B big-endian u64 timestamp][encoded DNS bytes]`.
  - **Mandatory `libtorrent` single-DHT coexistence settings (`PG-P1-03`):** `libtorrent::session_params` cannot accept an externally owned Rust UDP socket and defaults `enable_dht: true`, which would otherwise spin up a second DHT and UDP socket. To guarantee a true single-DHT architecture, `crates/ck-dht` MUST be the **sole** Mainline DHT owner (`mainline::AsyncDht`) and `libtorrent` MUST be configured with:
    - `enable_dht: false`
    - `enable_upnp: false`
    - `enable_natpmp: false`
    - `enable_lsd: false`
    - explicit `listen_interfaces` (bound to a known BitTorrent TCP/uTP listen port)
    - explicit peer injection into `libtorrent` (`connect_peer`) from `mainline::AsyncDht::get_peers(btih_v2[0..20])`
    - explicit port announcement when seeding (`seed: true`): pass `Some(libtorrent_listen_port)` to `AsyncDht::announce_peer(info_hash, Some(bt_listen_port))`; NEVER pass `None`, which would advertise the DHT UDP port instead of the BitTorrent listen port.
  - **Separated DHT privacy controls and `mainline` v8 mode caveat:** `mainline` v8 defaults to adaptive mode (automatically promoting to server mode when unfirewalled) rather than a permanent `seed: false` BEP 43 read-only switch, and BEP 43 (`ro = 1`) only suppresses inbound query serving without blocking outbound PKARR publishes or peer announces. Separate `serve_dht`, `announce_peer`, and `publish_pkarr` toggles explicitly in Common Knowledge node configuration.
  - **Engineering pattern for Common Knowledge native nodes:**
    1. **Preferred long-term path (upstream patches):** Contribute `DhtClient::from_async_dht(AsyncDht)` / `ClientBuilder::dht_handle(AsyncDht)` upstream to `pubky/pkarr` (retaining full native `DhtClient` cache, diagnostics, and `CombinedBackend` behavior) AND contribute an explicit permanent BEP 43 `read_only` builder option upstream to `pubky/mainline`.
    2. **Immediate zero-fork adapter (preserving full `DhtClient` semantics):** Own one `mainline::Dht` / `AsyncDht` inside `crates/ck-dht`. Convert outbound `SignedPacket` values via `MutableItem::new_signed_unchecked(packet.public_key().to_bytes(), packet.signature().to_bytes(), packet.encoded_packet().into(), packet.timestamp().as_u64() as i64, None)`. Convert inbound verified `MutableItem` responses by assembling `payload = [item.signature() (64B)][(item.seq() as u64).to_be_bytes() (8B)][item.value()]` and calling public `SignedPacket::from_relay_payload(&public_key, &payload)`. The adapter MUST port full `DhtClient` freshness semantics: track `highest_seq` across all returned `MutableItem` responses, return `ResolveError::InvalidSignedPacket { seq: highest_seq }` whenever a higher-`seq` valid-signature BEP 44 item fails DNS decoding (never silently falling back to an older packet), clamp RR TTL to `[300, 86_400]` (`3,600 s` default for `_pubky`), apply `2 req/s` relay pacing when combined with `pkarr::Client::builder().no_dht()`, and coordinate multi-device sequence numbers (`max(now, observed + 1, persisted + 1)`).
    3. **Browser / constrained WASM clients:** Use `pkarr::Client` in relay-only mode (`no_dht()`), since browsers cannot bind raw UDP sockets for Mainline DHT.
    4. **Rust 1.83 MSRV clean-room engine (`crates/ck-dht`):** Because upstream `mainline` `v8.0.1` requires Rust `1.85+` and transitive `edition2024` crates (`digest` `0.11`, `sha2` `0.11`, Rust `1.88`), Ring 1 `crates/ck-dht` ships a wire-compatible, `#![forbid(unsafe_code)]`, Rust `1.83`-compatible single-socket Mainline DHT actor implementing BEP 5 (`find_node`, `get_peers`, `announce_peer`, 26-byte compact `nodes`), BEP 32 (38-byte `nodes6`), permanent BEP 43 (`ro = 1`), BEP 44 mutable PKARR (`get`/`put`, `205`/`301`/`302`), iterative `alpha = 3` XOR-distance `k = 20` Kademlia traversal, and PKARR freshness/rollback/LKG-cache rules on top of the exact same single-DHT `libtorrent` coexistence contract.

---

## 2. Pubky Homeserver, SDK, and Testnet (`pubky/pubky-homeserver` `v0.20.0`)

### 2.1 URI, Display, and HTTP Transport Addressing

Verified in `pubky-common/src/{keys.rs, storage_path.rs}`, `pubky-sdk/src/actors/storage/resource.rs`, and `docs/STORAGE_ADDRESSING_MIGRATION.md`:

| Representation | Exact Format | Where Used |
| --- | --- | --- |
| Raw public key (`z32`) | `<52-char lowercase z-base-32>` | JSON serde, hostnames, query params (`user=`, `spk=`), `PubkyId`, DB keys |
| Display public key | `pubky<52-char z32>` (57 chars) | Human UI display (`pubky_common::crypto::PublicKey::Display`); **rejected** in `user=` query params, `spk=`, and `PubkyId` |
| Owner-relative `ResourcePath` | `/pub/...` or `/priv/...` | `SessionStorage` method arguments |
| Canonical deep-link `PubkyResource` | `pubky://<z32>/pub/...` | Directory listing lines, `/events-stream` data lines, cross-app references (`PubkySocialTag`, `PubkySocialCollectionItem`). Rejects `pubky://pubky<z32>/...` |
| Compact display `PubkyResource` | `pubky<z32>/pub/...` | Accepted on input by `PubkyResource::from_str` and `canonicalize_pubky_uri`; **never** stored as canonical URI in v1 specs |
| PKDNS resolution host | `_pubky.<z32>` | DNS QNAME queried via PKARR to locate the user's homeserver |
| Canonical HTTP transport URL | `https://_pubky.<owner_z32>/storage/<owner_z32><percent_encoded_path>` | Current path-addressed transport (SDK `v0.12.0+`, feature-detected via `GET /info` `"path-addressed-storage"`) |
| Legacy HTTP transport URL (deprecated) | `https://<homeserver>/<path>` + `pubky-host: <owner_z32>` (or `Host` / `?pubky-host=`) | Deprecated; earliest maintainer removal review date in `docs/STORAGE_ADDRESSING_MIGRATION.md` is `2027-09-14` |

- **`StoragePath` validation rules (`pubky-common/src/storage_path.rs`):**
  - `MAX_STORAGE_PATH_SEGMENT_LENGTH = 255` UTF-8 bytes.
  - `MAX_STORAGE_PATH_TOTAL_LENGTH = 972` UTF-8 bytes (reserves 52 bytes for the owner's z32 prefix inside a 1,024-byte object store key).
  - Rejects `.`, `..`, `//`, `\`, ASCII control characters, and trailing Unicode whitespace.
  - **Plain-name convention (SDK `v0.18.0+`):** Pass plain decoded UTF-8 paths (never pre-percent-encode); the SDK percent-encodes on HTTP transport and returns plain paths in `list()` and `/events-stream`.

### 2.2 PKARR-TLS and Homeserver Endpoint Discovery

Verified in `pubky-homeserver/src/republishers/{key_republisher.rs, user_keys_republisher.rs}`, `pubky-common/src/homeserver.rs`, `pkarr/src/extra/tls.rs`, and `pubky-sdk/src/client/http_targets/native.rs`:

- **User PKARR packet (`_pubky` RR):**
  - Publishes an `HTTPS` (or `SVCB`) resource record at QNAME `_pubky.<user_z32>` with priority `0` and target `<homeserver_z32>` (or `_pubky.<homeserver_z32>`), TTL `3600` seconds.
  - SDK `DEFAULT_STALE_AFTER = 1 hour`; homeserver republishes user packets every `14400` seconds (4 hours).
  - `homeserver_key_from_packet` reads the **first** `_pubky` `HTTPS`/`SVCB` answer record in packet order regardless of SVCB priority.
- **Homeserver PKARR packet (`key_republisher.rs`):**
  - Priority `1` apex `HTTPS` SVCB targeting `.` with `port = public_pubky_tls_port` and `ipv4hint`/`ipv6hint = public_ip` (TTL `3600`s) for native PubkyTLS clients.
  - Priority `10` apex `HTTPS` SVCB targeting `<icann_domain>` (TTL `3600`s; on `localhost`, sets private param key `pubky_common::constants::reserved_param_keys::HTTP_PORT` = `65280` to 2-byte BE `public_icann_http_port`) for browser/ICANN fallback.
  - Apex `A`/`AAAA` record for `public_ip` (TTL `3600`s).
- **Custom RFC 7250 Raw Public Key (RPK) TLS 1.3 verification:**
  - Server side: `pkarr::Keypair::to_rpk_certified_key()` / `to_rpk_rustls_server_config()` presents the Ed25519 SubjectPublicKeyInfo (SPKI) DER directly (`SignatureScheme::ED25519`, `aws_lc_rs`).
  - Client side: `pkarr::extra::tls::CertVerifier` implements `rustls::client::danger::ServerCertVerifier` with `requires_raw_public_keys() == true`, verifying that the server's end-entity SPKI DER equals `endpoint.public_key().to_public_key_der()` across resolved `HTTPS` (then `SVCB`) endpoints, rejecting non-empty intermediate chains and non-Ed25519 schemes.
- **Native dual-transport selection (`TransportResolver`):**
  - Resolves `_pubky.<user>` via `pkarr.resolve_https_endpoints`, caching for `TRANSPORT_CACHE_TTL = 60` seconds.
  - When both a direct IP:port PubkyTLS endpoint and an ICANN domain exist, performs a TCP probe on the direct endpoint (`PROBE_TIMEOUT = 1500` ms) and transparently falls back to standard ICANN HTTPS TLS if direct TCP is unreachable (e.g., corporate firewalls).

### 2.3 `pubky-auth` Capabilities, Grant Sessions, and `/info` Feature Detection

Verified in `pubky-common/src/{capabilities.rs, auth/grant.rs, auth/jws.rs}` and `pubky-homeserver/src/client_server/routes/info.rs`:

- **Capability grammar (`Capabilities`):**
  - Comma-separated `<scope>:<actions>`, where `<actions>` is a non-empty subset of `r` (read), `w` (write), and `e` (scoped encryption key delivery).
  - Trailing `/` denotes a directory scope covering the directory and all descendants (e.g., `/pub/common-knowledge/v1/:rw`, `/priv/common-knowledge/v1/:rwe`). No trailing `/` denotes an exact single-file match.
  - Root scopes are `/:r`, `/:rw`, `/:rwe`.
  - **`e` grants zero HTTP storage access:** an app requesting `/priv/common-knowledge/v1/:e` receives encryption keys but gets HTTP `403` on storage reads/writes unless `r` and `w` are also granted.
- **Grant-based sessions (current, required for new apps):**
  - `POST /auth/grant/session` exchanges a user-signed `pubky-grant` JWS (`EdDSA`, RFC 7515/8037: claims `iss`, `client_id` <= 253 B, `caps`, `cnf`, `jti` <= 22-char base64url 128-bit ID, `iat`, `exp`) plus a client-signed `pubky-pop` Proof-of-Possession JWS for a short-lived `Authorization: Bearer <token>` (max 1-hour lifetime; auto-refreshed by SDK).
  - Anonymous `GET` and `HEAD` on `/pub/` require no session or bearer token (stateless).
  - `GET /account` requires a grant session with root read (`/:r` or `/:rw`); path-scoped sessions receive `403`.
- **Delegated parent/child grants (on `main` / `v0.20.0`, feature-detect first):**
  - `pubky-parent-grant` (user-signed; `MAX_PARENT_GRANT_LIFETIME_SECS = 730 days`, ceiling `/pub/:rwe,/priv/:rwe`, max caps length `4096`, max `64` active child grants) authorizes a holder (e.g., Pubky Accounts) to issue `pubky-child-grant` JWS tokens carrying `parent_jti`.
  - Check support via `GET /info` `"grant-delegation"` or `pubky.grant_delegation_support(&user)` / `pubky.grantDelegationSupport(pk)`.
- **Cookie sessions (`/signup`, `/session`):** Deprecated since `v0.10.0` (browser cross-origin cookie-sharing vulnerability) and scheduled for removal in August 2027 per `v0.18.0` release notes. Common Knowledge must use grant auth exclusively.
- **`GET /info` feature flags (`routes/info.rs`):** Returns `{ "features": [...] }` with `Cache-Control: no-store`. Flags on `v0.20.0`: `path-addressed-storage`, `grant-proof-logout`, `grant-delegation`, `webdav-locks`, and (when `[drive] websites = true`) `websites`. Feature-detect via `/info`, never via version numbers.

### 2.4 Storage HTTP Verbs, `BLAKE3` ETags, Listings, Event Streams, and Quotas

Verified in `pubky-homeserver/src/client_server/routes/{tenants/mod.rs, tenants/read.rs, tenants/write.rs, events.rs}`, `pubky-homeserver/src/services/events_service/{service.rs, query.rs}`, `pubky-homeserver/src/persistence/files/write_finalization_layer/quota.rs`, and `pubky-homeserver/src/data_directory/config.default.toml`:

- **Storage routes and HTTP verbs (`/storage/{user_z32}/{*path}`):**
  - Writes are restricted to `/pub/` and `/priv/`; any other root returns `403 Forbidden`.
  - `GET` / `HEAD`: read file or check metadata (`200 OK`, `304 Not Modified`, `404 Not Found`; `401`/`403` on `/priv/` without valid owner grant).
  - `PUT`: create or overwrite file (`201 Created`). **No conditional write (`If-Match`) exists on homeservers**; serialize multi-device read-modify-write via WebDAV locks or merge rules.
  - `DELETE`: delete file (`204 No Content`).
  - WebDAV `LOCK` / `UNLOCK` (RFC 4918): exclusive write locks with default timeout `30` s and cap `60` s (`423 Locked` on contention, `412 Precondition Failed` on expired token).
- **`/priv/` caveats (mandatory for Common Knowledge docs and UX):**
  - Marked **alpha** since `v0.10.0` (not lifted in released docs).
  - **Access control only, not encryption from the homeserver operator:** the admin API and admin event stream can read `/priv/`. Common Knowledge must client-encrypt sensitive policies before `PUT` (Section 3.5).
  - Private reads return `Cache-Control: private, no-cache` without `Clear-Site-Data`; browser clients must pass `cache: 'no-store'` on private reads so decrypted or raw bodies are not retained in shared browser caches after sign-out.
- **`BLAKE3` ETag format:**
  - Exact header value: `"<base64_standard_padded(blake3_32_bytes)>"` (double-quoted 44-character standard Base64 string, e.g. `"r0NJufX5oaagQE3qNtzJSZvLJcmtwRK3zJqTyuQfMmI="`).
  - Conditional reads: `If-None-Match` takes precedence over `If-Modified-Since` and returns `304 Not Modified`.
- **Directory listing (`GET` on trailing `/` path):**
  - Response: `200 OK`, `Content-Type: text/plain`, newline-separated canonical `pubky://<owner_z32><path>` lines (`404 Directory Not Found` if directory does not exist).
  - Query parameters (`ListQueryParams`):
    - `cursor`: optional `EntryPath` (with or without `pubky://` prefix).
    - `limit`: `Option<u16>` (`DEFAULT_LIST_LIMIT = 100`, `DEFAULT_MAX_LIST_LIMIT = 1000`).
    - `shallow`: `bool` (default `false`; `true` returns immediate children only).
    - `reverse`: `bool` (default `false`; because Postgres sorts paths with `COLLATE "C"`, fixed-width uppercase Crockford `TimestampId` paths sort chronologically, making `reverse=true` newest-first).
- **`/events-stream` SSE wire format and query limits:**
  - Legacy `GET /events/` is public-only plain text (`<PUT|DEL> pubky://<user><path>` + trailing `cursor: <u64>`). Prefer `GET /events-stream`.
  - SSE frame format (`event: PUT` or `event: DEL`), multiline `data:` block terminated by blank line:
    ```text
    event: PUT
    data: pubky://<user_z32>/pub/common-knowledge/v1/projects/<id>.json
    data: cursor: 42
    data: content_hash: r0NJufX5oaagQE3qNtzJSZvLJcmtwRK3zJqTyuQfMmI=
    data: event_time: <RFC3339_UTC>
    ```
    (`content_hash` is the unquoted 44-char standard Base64 32-byte BLAKE3 digest on `PUT`, omitted on `DEL`.)
  - **Query parameters and hard caps (`events_service/{service,query}.rs`):**
    - `user=<z32>` or `user=<z32>:<cursor>` (repeatable; **rejects** `pubky<z32>` prefix; `MAX_EVENT_STREAM_USERS = 50`).
    - `cursor=<u64>` (global cursor; cannot be combined with per-user `:cursor` suffixes). Since `v0.18.0`, cursors MUST be decimal integers in `0..=i64::MAX` (Postgres `BIGINT`); legacy Base32 timestamp cursors return `400`.
    - `path=<prefix>` (repeatable union; `MAX_EVENT_STREAM_PATHS = 5`; defaults to `/pub/` when omitted, silently excluding `/priv/`).
    - `limit=<u16>` (`>= 1`; `0` rejected).
    - `live=true|1` (SSE live tailing) and `reverse=true|1` (newest-first batch); **combining `live` and `reverse` returns `400`**.
    - Private streams require: single `user` equal to session owner, Bearer auth attached (`.session(&session)`), explicit `/priv/...` `path`, and read cap covering every requested private path. Streams close cleanly without an error event on credential revocation or (on `main`/`v0.20.0`) bearer expiry (<= 1 hour), so subscribers must reconnect and resume from their last numeric cursor.
- **Quotas and upload limits:**
  - **No hard homeserver PUT body cap (`PG-P2-03`):** Although `tenants/mod.rs` registers an Axum `DefaultBodyLimit` middleware, the `PUT` handler extracts streaming `axum::body::Body` (which bypasses Axum's body-limit extractor) and the separate `MAX_UPLOAD_BYTES` check was reverted upstream. Do NOT cite a `100 MiB` homeserver PUT cap in Common Knowledge operational contracts. Instead, Common Knowledge enforces explicit client-side record byte ceilings (**`64 KiB`** for compact records and **`512 KiB`** for `DatasetManifest`, `CheckpointManifest`, and `ReleaseRecord`) and routes all bulk model weights, checkpoints, `.tok16` token shards, and unpacked source FileSets exclusively over BitTorrent v2 (`BEP 52`) plus HTTPS WebSeeds (`BEP 19`).
  - **Concurrency and timeouts:** `max_concurrent_uploads_per_user_per_replica = 4` (excess returns `429` + `Retry-After`), 60 s stalled-upload timeout (`408`), 10 s first-request timeout.
  - **Storage quotas and byte-adaptive Homegate retention (`V1-P1-08`):** `config.default.toml` sets `user_storage_quota_mb = 0` (unlimited default), overridable per user via admin API `PATCH /users/{pubkey}/quota`. Every new entry is also charged `FILE_METADATA_SIZE = 256` bytes (`quota.rs`). Over-quota writes return `507 Insufficient Storage`. On the 20 MB Homegate tier (`8 MB` reserved for `@synonymdev/pubky-indexer` saved index + private policies/state, `10 MB` public partition), Common Knowledge enforces byte-adaptive origin retention (`B_budget = 8,000,000 B`, permanently pinning genesis `checkpoint_seq == 0` + latest clean anchor + active release/fork anchors in `B_pinned`, dynamically computing `N_keep = max(2, floor((B_budget - B_pinned) / max_measured_checkpoint_bytes))`, and triggering mandatory migration to Passport or a self-hosted homeserver before pinned anchors exceed `6,000,000 B`).
  - **Active SDK baseline (`PG-P2-04`):** All Common Knowledge Phase 0 test suites default to pinned `pubky/pubky-homeserver` `v0.20.0` (`a6ec75b4`, including grant delegation, path-addressed storage, and numeric `/events-stream` cursors), retaining `v0.18.0` only as an explicit legacy compatibility lane.

### 2.5 `pubky-testnet` and `@synonymdev/pubky` JS/WASM Surface

- **Rust integration test runner (`pubky-testnet/src/{ephemeral_testnet.rs, static_testnet.rs, lib.rs}`):**
  - `EphemeralTestnet::builder().config(...).keypair(...).postgres(...).with_http_relay().with_docker_postgres().build().await` launches an isolated DHT, PKARR relay, optional HTTP relay, and in-memory homeserver on random ports backed by a throwaway Postgres DB.
  - Default homeserver keypair is derived from `[0u8; 32]`, yielding z32 public key `8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo`.
  - Accessors: `.sdk()`, `.client()`, `.client_builder()`, `.pkarr_client_builder()`, `.homeserver_app()`, `.http_relay()`.
  - `StaticTestnet` binds fixed `pubky_common::constants::testnet_ports`: `BOOTSTRAP = 6881`, `PKARR_RELAY = 15411`, `HTTP_RELAY = 15412`, `HOMESERVER_ICANN_HTTP = 6286`, `HOMESERVER_PUBKY_HTTPS = 6287`, `HOMESERVER_ADMIN = 6288`.
  - Annotate async integration tests with `#[pubky_testnet::test]` (re-export of `pubky_test_utils::test`) for automatic per-test Postgres DB creation and teardown.
- **JS/WASM bindings (`@synonymdev/pubky`, `pubky-sdk/bindings/js/src/`):**
  - Entrypoints: `new Pubky()`, `Pubky.testnet(host?)`, `Pubky.withClient(client)`, `pubky.signer(keypair)`, `pubky.publicStorage` (`PublicStorage`), `pubky.eventStreamForUser(pk, cursor)` / `pubky.eventStreamFor(homeserver)` (`EventStreamBuilder` with `.addUsers()`, `.limit()`, `.live()`, `.reverse()`, `.path()`, `.session()`).
  - Grant auth: `pubky.startGrantAuthFlow(capabilities, kind, { clientId, relay?, xCallback?, approvalFormat: "signedApprovalV1", expectedSigner?, parentGrant? })`.
  - Session storage (`session.storage: SessionStorage`): `getBytes`, `getText`, `getJson`, `putBytes`, `putText`, `putJson`, `delete`, `list`, `exists`, `stats`, plus WebDAV lock methods `lock`, `refreshLock`, `unlock`, `putBytesLocked`, `putTextLocked`, `deleteLocked`.
  - Scoped encryption keys (`session.grant.encryptionKeys: EncryptionKeys | undefined`): `.scopes`, `.deriveForPath(path): Uint8Array`, `.deriveCryptoKeyForPath(path): Promise<CryptoKey>` (non-extractable WebCrypto `AES-GCM` 256-bit key; zeroes temporary JS bytes in `finally`), and offline recovery `EncryptionKeys.fromLocalSecret(token): RecoveredEncryptionKeys | undefined`. Always call `keys.free()` in `finally` after guarding against `undefined`.

---

## 3. Idiomatic Pubky App Specs, Indexer, Offline Verification, and Private AEAD

### 3.1 Idiomatic Namespace Layout and Record IDs

Verified in `pubky-social-specs` `v1.0.0` (`src/{constants.rs, common.rs, traits.rs, limits.rs, canonicalize.rs}`) and `pubky-market-specs` `v0.3.0` (`SPEC.md`):

- **Path assembly convention:** `/{root}/{namespace}/v1/{collection}/{id}.json` where `{root}` is `pub` or `priv`, `{namespace}` is the app namespace (`social` in `pubky-social-specs` v1; `common-knowledge` for Common Knowledge), and `v1` is the data-format epoch segment. Singletons use fixed names (e.g., `/pub/social/v1/profile.json`, `/pub/pubky.app/marketplace/v1/shop.json`).
- **Three standard Pubky record ID types:**
  1. **`TimestampId` (chronological, sortable):** 13-character canonical uppercase Crockford Base32 (`0123456789ABCDEFGHJKMNPQRSTVWXYZ`, no `I`, `L`, `O`, `U`) of an 8-byte big-endian `i64` microsecond UNIX timestamp.
     - 13 * 5 = 65 bits: the lowest 1 dangling bit MUST be `0` (final char must be in `0 2 4 6 8 A C E G J M P R T W Y`).
     - Bounds in `pubky-social-specs`: `>= MIN_TIMESTAMP_ID_MICROS` (`1_727_740_800_000_000`, `2024-10-01T00:00:00Z`) and `<= now + MAX_FUTURE_MICROS` (2 hours).
     - Strictly increasing per process via `mint_timestamp_micros()` (`AtomicI64` CAS with 1 s rollback tolerance); versioned edits use `mint_timestamp_micros_above(floor, salt)` with `SUCCESSOR_SPREAD_MICROS = 60s`.
     - **JS/WASM gotcha:** browser `Date.now() * 1000` has millisecond granularity; tight loops in older `pubky-app-specs` collided on the same ID and overwrote files unless guarded by a monotonic minter like `pubky-social-specs` v1's `mint_timestamp_micros`.
     - **Advantage:** Bytewise (`COLLATE "C"`) directory listing order equals chronological order, so `GET .../?reverse=true` returns newest records first.
  2. **`HashId` (idempotent, content- or target-addressed):** 26-character canonical uppercase Crockford Base32 of `BLAKE3(identity_data)[..16]` (first 16 bytes = 128 bits).
     - 26 * 5 = 130 bits: the lowest 2 dangling bits MUST be `0` (final char must be in `0 4 8 C G M R W`).
     - Used for tags (`BLAKE3("{uri}:{label}")[..16]`), blobs/media, reviews, and deduplicated attestations so identical semantic targets collide deterministically on the same path.
  3. **Path-safe Entity IDs (`pubky-market-specs`):** Writer-chosen `[A-Za-z0-9_-]` (1 to 128 chars) or lowercase hyphenated UUID v4/v7 (36 chars) for named drops, collections, or externally keyed receipts.
- **Canonical validation rules from `pubky-social-specs` `v1.0.0` (worth adopting in Common Knowledge):**
  - **No `url::Url` on stored URIs:** `canonicalize_pubky_uri` validates exact `pubky://<52-char-z32>/<segments>` without engine-dependent URL repairs; rejects `%`, `?`, `#`, empty segments (`//`, trailing `/`), `.`, `..`, ASCII control characters, and `FROZEN_WHITESPACE` (the exact 25 Unicode 15.1 `White_Space=Yes` code points). Stored URIs must be fixed points of canonicalization.
  - **JSON-safe integers:** Every wire integer must lie in `[-MAX_SAFE_JSON_INT, MAX_SAFE_JSON_INT]` (`2^53 - 1 = 9_007_199_254_740_991`) so JS/Python/Rust round-trip without precision loss.
  - **Forward-compatible open-world payloads vs closed-world envelopes:** Data records tolerate unknown fields (preserving `#[serde(flatten)] extra` or ignoring unknown members), whereas security-critical envelopes and headers use `#[serde(deny_unknown_fields)]`.
  - **Byte caps:** `pubky-social-specs` enforces `object_max_bytes = 64 * 1024` (64 KiB) for ordinary records and `post_max_bytes = 512 * 1024` (512 KiB) for posts before parsing.

### 3.2 Referencing Common Knowledge URIs from Pubky Social (`buildTag`, Posts, Collections)

Verified in `pubky-social-specs/src/{canonicalize.rs, models/tag.rs, models/post/mod.rs, models/post/content/collection.rs}` and `pkg/src/models/graph.ts`:

- **`PubkySocialTag` / JS `buildTag(owner, uri, label)`:**
  - Stored at `/pub/social/v1/tags/<26-char-HashId>.json`, where `id = Crockford(BLAKE3("{uri}:{label}")[..16])`.
  - Label rules: 1 to 20 Unicode code points, trimmed and ASCII-lowercased (`sanitize_tag_label`), forbidding `FROZEN_WHITESPACE`, `,`, and `:`.
  - Target URI gate: `AllowedSchemes::Universal` under `PUB_CTX` with cap `reference_uri_max_length = 1024` code points.
  - **Result:** Any canonical public Common Knowledge URI such as `pubky://<author_z32>/pub/common-knowledge/v1/releases/<id>.json` passes `PubkySocialTag` and `buildTag` validation **verbatim**. Private URIs (`/priv/common-knowledge/v1/...`) are strictly rejected by the root rule.
- **Social Posts (`PubkySocialPost`, `/pub/social/v1/posts/{id}/{editId}.json`):**
  - `parent` and `embed` run through `AllowedSchemes::Universal` (max 1024 code points), so social posts can quote/embed Common Knowledge project, checkpoint, or release URIs directly.
  - `attachments[].uri` runs through `AllowedSchemes::PubkyHttpHttps` (max 1024 code points), accepting Common Knowledge `pubky://` URIs.
- **Social Collections (`PubkySocialPostKind::Collection`):**
  - `PubkySocialCollectionContent` holds up to `collection_items_max_count = 100` `PubkySocialCollectionItem { uri, note? }` entries (`collection_content_max_length = 40_000` chars).
  - In `pubky-social-specs` `v1.0.0`, collection item URIs moved to `AllowedSchemes::Universal` (explicitly tested with foreign-app paths like `/pub/mapky/v1/reviews/...`), so curated Pubky Collections can aggregate Common Knowledge projects, checkpoints, and releases across authors. (Note: legacy `pubky-app-specs` `0.8.1` restricted collection items strictly to 94-char `/pub/pubky.app/posts/<id>` URIs; Common Knowledge social integration should target `pubky-social-specs` `1.0.0`.)
- **Zero-RCE discovery-only rule on `/pub/social/v1/tags/` (`OL11`):**
  - Tags written under `/pub/social/v1/tags/` are strictly subjective discovery and curation annotations. They MUST NEVER authorize code execution, bypass deterministic `ck-verifier` execution, or trigger Credible-Exit `P_hard_violation` or permanent FSM lockouts.
- **Nexus indexing caveat and strict untrusted-accelerator boundary (`OL13`, `agent-skills/skills/pubky/references/app-specs.md`):**
  - Target `pubky-social-specs` `v1.0.0` exclusively (never legacy `pubky-app-specs`). On Nexus `main`, tags under `/pub/social/v1/tags/` pointing to foreign-app resources (such as `/pub/common-knowledge/v1/...`) are indexed as generic `Resource` tags, whereas tags stored under another app's folder (`/pub/<other-app>/tags/`) are skipped (`SkipReason::AppFolderTag`). Always write social discovery tags via `pubky-social-specs` `v1.0.0` into `/pub/social/v1/tags/`, never expect Nexus to index `/pub/common-knowledge/v1/tags/`.
  - **Untrusted accelerator rule (`OL13`):** Treat `pubky-nexus`, Nexus Scout, and `pubky/pinakes` (`MIT`) strictly as opt-in untrusted accelerators, never as authoritative sources of truth. Any Perspective query compiles a typed declarative Perspective AST rather than executing raw LLM Cypher; clients MUST verify strict RFC 8032 Ed25519 signatures and `OL9` licenses locally with `@synonymdev/pubky-indexer` as sovereign fallback, and exclude Pinakes' optional `ODbL` catalogues and repo-only Hugging Face identifiers (`pubky/pinakes` remains untouched in Phase 0).

### 3.3 How `@synonymdev/pubky-indexer` Works (and Its Offline Trust Boundary)

Verified in `pubky-indexer/src/{domain.types.ts, crawler.fill.ts, social/contentHash.ts, indexFile.ts, indexSealer.ts, saved-index-format.md}`:

- **Architecture (`OL13` sovereign fallback):** `@synonymdev/pubky-indexer` (`v0.3.0`) is a zero-dependency-core, client-side homeserver crawler with a pluggable `Domain<D>` interface (`groups: PathGroup[]`, `scopeGroup`, `linksOf`, `needsBody`, `reduce`, `timeOfPath`, `matchesHash`, `reviveData`) and injected `IndexerTransport` (`resolveHomeserver`, `readEvents`, `getPublic`, `indexFiles`). Common Knowledge implements `CommonKnowledgeDomain` over this exact runtime as the mandatory sovereign fallback whenever untrusted accelerators (`pubky-nexus`, Nexus Scout, `pubky/pinakes`) are absent or disconnected.
- **What the indexer DOES verify while online:**
  1. Resolves each author's homeserver via PKARR (`signedAt` monotonic packet check; never trusts homeserver names written by another device in a saved index file).
  2. Reads `/events-stream` (batches up to `50` users, `1000` events/page) directly from that author's PKARR-verified homeserver over TLS.
  3. Verifies each homeserver's log continuity via a high-water `mark` (`cursor`, `author`, `type`, `path`, `hash`) so log rollbacks drop stale state.
  4. Checks fetched file bytes against the homeserver's BLAKE3 `content_hash` via `matchesContentHash` (`src/social/contentHash.ts`, checking the first 16 bytes / 128 bits in Crockford Base32 so both full 32-byte SSE hashes and 16-byte saved-index `shortHash` pointers verify).
  5. Persists the user's own multi-device saved index (format version `8`) under `/priv/<app>/v1/index/8/g<tag>/{hot, p/<S>/<b>, d/<writer>}` coordinated by WebDAV `LOCK` on `indexer.lock` / `hot`, compressed with gzip and sealed per file by `createIndexSealer` using `AES-256-GCM` with per-path `:rwe` keys and `additionalData = relative_path`.
- **THE CRITICAL OFFLINE GAP FOR COMMON KNOWLEDGE'S CREDIBLE-EXIT DRILL:**
  - Pubky homeserver storage and `/events-stream` **do not carry author Ed25519 signatures on files or events**. Online authenticity relies purely on PKARR + TLS to the author's homeserver (`https://_pubky.<author>/storage/<author>/...`).
  - When an author's homeserver goes offline (Common Knowledge Track C Credible-Exit disconnect drill):
    - `@synonymdev/pubky-indexer` serves whatever records the local device already crawled into its own store (or loaded from its own sealed saved index), **only because that local device previously trusted the origin homeserver**.
    - A **new peer** or a **community mirror / cache** handing over a cached Common Knowledge `CheckpointManifest`, `ExperimentRecord`, `DatasetManifest`, `ReproductionAttestation`, `ForkRecord`, or `ReleaseRecord` for an offline author CANNOT prove authorship via BLAKE3 `content_hash` or saved-index AES-256-GCM sealing: BLAKE3 is unkeyed (any mirror can hash a forged manifest), and AES-256-GCM is keyed to the *indexer owner's* private key, not the *record author's* public key.
    - Furthermore, `pubky/pubky-crypto` is currently an empty `WIP` repo, and `agent-skills` explicitly lists general data signing and homeserver mirroring as **not shipped** in Pubky core.

### 3.4 Canonical Common Knowledge v1 Ed25519 Signature Envelope (RFC 8785 JCS, Zero Foreign JOSE Crates)

Two upstream signature conventions appear across `pubky/*` repositories (both using direct `ed25519-dalek` / `pkarr::Keypair` without third-party JOSE/JWT crates): (1) Pubky compact EdDSA JWS (`pubky_common::auth::jws::sign_jws`, `pubky-market-specs` attestations) and (2) Pubky Dispatch / Paykit v0.2 length-prefixed `lp(...)` `{body, sig}` carrying envelopes (`pubky-dispatch` wire 1.4, 2.1, 2.2; documented here strictly as upstream context for Paykit/Dispatch wire records, NOT as an alternate Common Knowledge record format).

**Single Normative Common Knowledge v1 Signature Format (`PG-P1-01`, `V1-P1-13`, `RP-P1-06`, aligned 1-for-1 with [`docs/spec/common-knowledge-v1.md`](common-knowledge-v1.md) Section 5.1 `additionalProperties: false`):**

Every Common Knowledge v1 public JSON record (`common-knowledge.*.v1`) under `/pub/common-knowledge/v1/` embeds a closed top-level `"signature"` object directly inside the human-readable JSON document, signed and verified using `pkarr::Keypair` / `ed25519-dalek` (zero foreign JOSE/JWT dependencies):

```json
{
  "alg": "Ed25519",
  "signer": "<52-char lowercase z-base-32 Ed25519 pubkey>",
  "canonicalization": "JCS-RFC8785",
  "canonical_storage_path": "/pub/common-knowledge/v1/projects/<projectSlug>.json",
  "payload_blake3": "<64-char lowercase hex BLAKE3(utf8(jcs_without_signature))>",
  "sig": "<86-char canonical unpadded Base64url 64-byte Ed25519 signature>"
}
```

- **Exact signing preimage (`common-knowledge-record-v1`):**
  ```text
  canonical_storage_path = signature.canonical_storage_path  ("/pub/common-knowledge/v1/...")
  jcs_without_signature  = rfc8785_jcs(record_without_top_level_signature_member)

  preimage = b"common-knowledge-record-v1\x00"
          || utf8(signature.canonical_storage_path)
          || b"\x00"
          || utf8(jcs_without_signature)

  sig = pkarr::Keypair::sign(preimage)
  ```
- **Mandatory cryptographic and parser strictness rules:**
  1. **Strict RFC 8032 Ed25519 verification:** All Rust, Python, and JS/WASM verifiers MUST enforce strict RFC 8032 validation (`ed25519_dalek::VerifyingKey::verify_strict`, rejecting small-order identity points and non-canonical `S` scalars).
  2. **Canonical 86-char Base64url encoding:** `signature.sig` MUST be unpadded RFC 4648 Base64url of exact length 86 with zero trailing unused bits (the 86th character restricted to `[AEIMQUYcgkosw048]`, verified by decode-then-reencode equality).
  3. **Strict I-JSON / JCS parsing:** Reject duplicate JSON keys and non-finite IEEE-754 numbers before JCS canonicalization; verify `BLAKE3(utf8(jcs_without_signature))` equals `signature.payload_blake3` (lowercase hex).
  4. **Mandatory path and author binding (`PG-P1-12`):** `signature.canonical_storage_path` MUST be a canonical `/pub/common-knowledge/v1/...` `StoragePath` of at most `964` UTF-8 bytes so the full URI `pubky://<signer><canonical_storage_path>` stays `<= 1,024` UTF-8 code points (bulk dataset URNs `urn:common-knowledge:dataset:{author_pubkey}/{project_slug}/{dataset_id}` live in separate fields while the signature still binds `signature.canonical_storage_path`). Verifiers MUST assert that `signature.signer == record.author_pubkey`, that when fetched online from `pubky://<host><path>`, `<host> == record.author_pubkey` and `<path> == signature.canonical_storage_path`, and that every path template parameter extracted from `signature.canonical_storage_path` equals its corresponding body field.
  5. **Single atomic homeserver `PUT` and cross-protocol separation:** Storing one self-authenticating JSON object avoids detached `.sig` write races, binds one BLAKE3 `content_hash` in `/events-stream`, and separates `b"common-knowledge-record-v1\x00"` cleanly from `PUBKY:AUTH`, JWS base64url inputs, PKARR `3:seq`, and `pubky-dispatch` `lp(...)` preimages.
  6. **Key custody clarity:** Because root identity signers (such as Pubky Ring) do not sign arbitrary app payloads, automated training/indexing nodes sign with their dedicated worker Pubky identity `pkarr::Keypair` (authorized explicitly in the project/experiment record), while maintainers sign project, release, and fork records with their maintainer identity keypair.

### 3.5 `:rwe` Scoped Encryption Keys and AEAD Wire Format for `/priv/common-knowledge/v1/`

Verified in `pubky-homeserver/docs/scoped-encryption-keys.md`, `pubky-common/src/encryption_keys.rs`, `pubky-sdk/src/actors/auth/grant/{approval.rs, approval_envelope.rs, approval_encryption.rs}`, `pubky-indexer/src/indexSealer.ts`, and `pubky-market-specs/SPEC.md`:

#### Exact `signedApprovalV1` Grant and HPKE Relay Transport
1. App initiates grant auth flow requesting `e` alongside `r`/`w` on the narrowest scope (for Common Knowledge: `/pub/common-knowledge/v1/:rw,/priv/common-knowledge/v1/:rwe`) with `approvalFormat = "signedApprovalV1"` (`af=v1` and `epk=<base64url-32B-X25519-pubkey>` in the auth deep link).
2. Relay channel ID: `base64url_no_pad(BLAKE3(b"pubky-grant-relay-channel-v1\x00" || epk_32B))`.
3. Signer builds `GrantApprovalEnvelope` (`#[serde(deny_unknown_fields)]`):
   - `{ "version": "v1", "grant": "<pubky-grant JWS>", "encryption_keys": { "version": "v1", "keys": [{ "scope": "/priv/common-knowledge/v1/", "secret": "<b64url-32B>" }] } }`.
   - Outer signature: EdDSA JWS with `typ: "pubky-grant-approval"` signed by the user's identity key (`claims.iss`). Inner `grant` JWS never contains encryption keys.
4. Signer encrypts the JWS over the relay using RFC 9180 HPKE Base mode:
   - KEM: `DHKEM(X25519, HKDF-SHA256)`; KDF: `HKDF-SHA256`; AEAD: `ChaCha20Poly1305`.
   - `info = b"pubky-grant-approval-hpke-v1"`, `aad = b""`.
   - Wire bytes: `b"pubky-hpke-v1\x00" || encapped_key_32B || ciphertext_with_16B_tag`.
5. **Relay size limit and exact sealed-byte preflight check (`PG-P2-01`, `V1-P1-07`):** Default `http-relay` 0.7 and `pubky-testnet` enforce a **2 KiB (2,048 bytes)** body limit (`413` if exceeded), although SDK clients accept up to 1 MiB. Path count alone NEVER guarantees fit. Verified exact HPKE-sealed `GrantApprovalEnvelope` byte budgets for Common Knowledge (`pubky-sdk` `v0.20.0`):
   - Base 2-scope profile (`/pub/common-knowledge/v1/:rw,/priv/common-knowledge/v1/:rwe`, `client_id = "common-knowledge.app"`): **`1,136` B** (`912` B headroom to `2,048` B; **`1,121` B** / `927` B headroom with `client_id = "ck.pubky.app"`).
   - Minimal 3-scope WoT profile (base + `/priv/social/v1/mutes/:rwe` so the client can decrypt its own private mutes): **`1,308` B** (`740` B headroom with `common-knowledge.app`; **`1,293` B** / `755` B headroom with `ck.pubky.app`).
   - **Standard 5-scope Common Knowledge profile** (`/pub/common-knowledge/v1/:rw,/priv/common-knowledge/v1/:rwe,/pub/social/v1/tags/:rw,/pub/social/v1/posts/:rw,/priv/social/v1/mutes/:rwe`): **`1,401` B** (`647` B headroom with `common-knowledge.app`; **`1,388` B** / `660` B headroom with `ck.pubky.app`; **`1,816` B** / `232` B headroom even with a maximal 253-byte `client_id`), well within `len(hpke_wire_bytes) <= 2,048 B`.
   - 6-scope profile adding Dispatch public (`/pub/pubky-dispatch/v1/:rw`): **`1,453` B** (`595` B headroom), or **`1,868` B** (`180` B headroom) with a maximal 253-byte `client_id`.
   - Four legal 965-byte `:rwe` scopes: **`13,319` B** (`13,732` B with a 253-byte `client_id`), failing with HTTP `413`.
   - Clients and signers MUST execute an **exact sealed-byte preflight check (`len(hpke_wire_bytes) <= 2,048` bytes)** before initiating relay auth, rejecting or splitting oversized capability sets before hitting the relay.
6. Receiver verifies outer `pubky-grant-approval` signature BEFORE decoding the key bundle, checks that the bundle's scope set matches the grant's `e` scopes one-to-one (no missing or unsolicited keys), and rejects bare-grant downgrades.

#### Exact HKDF-SHA-256 Hierarchical Derivation (`pubky-common/src/encryption_keys.rs`)
- Constants:
  - `DERIVATION_VERSION = "v1"`
  - `ROOT_INFO = b"pubky/hierarchical-keys/v1/root"`
  - `DIRECTORY_INFO = b"pubky/hierarchical-keys/v1/directory"`
  - `FILE_CONTENT_INFO = b"pubky/hierarchical-keys/v1/file-content"`
- Root seed from 32-byte Ed25519 identity secret:
  - `root_seed = HKDF-SHA-256(salt = None [32 zero bytes], ikm = identity_secret_32B).expand(ROOT_INFO)` (32 bytes)
- Per-segment descent (using raw decoded UTF-8 bytes of each canonical `StoragePath` segment; **no NFC/NFD Unicode normalization**):
  - Intermediate or target directory segment: `seed = HKDF-Expand-SHA-256(prk = parent_seed, info = DIRECTORY_INFO || 0x00 || segment_utf8)` (32 bytes)
  - Terminal file segment: `file_key = HKDF-Expand-SHA-256(prk = parent_seed, info = FILE_CONTENT_INFO || 0x00 || segment_utf8)` (32 bytes)
- **Security properties enforced by SDK:**
  - `ScopedEncryptionKeyBundle::derive_for_path(&StoragePath)` (Rust) and `EncryptionKeys.deriveForPath(path)` / `deriveCryptoKeyForPath(path)` (JS) reject directory paths and paths outside approved `e` scopes; directory seeds are never exposed directly.
  - **Keys are permanent:** derived deterministically from the identity secret, with no rotation, no revocation, and no forward secrecy. Revoking a grant does NOT invalidate already-delivered keys.
  - **Keys are symmetric:** they protect confidentiality and integrity against the homeserver operator, not writer authentication between two holders of the same key.

#### AEAD Wire Format Comparison and Recommendation for `/priv/common-knowledge/v1/`

The SDK delivers 32-byte per-file symmetric keys only; it does **not** encrypt files. Three AEAD constructions exist in `pubky/*`:

| Source | Cipher | Nonce | AAD Binding | Notes for Common Knowledge |
| --- | --- | --- | --- | --- |
| `pubky_common::crypto::{encrypt, decrypt}` | `XSalsa20Poly1305` (`crypto_secretbox`) | 24-byte random prefix | **None** | **Do NOT use for `/priv/common-knowledge/v1/`:** lacks AAD path binding, allowing a malicious homeserver operator to swap ciphertexts across paths (or copy empty files, since empty plaintext returns empty vec) |
| `@synonymdev/pubky-indexer` (`createIndexSealer`) | `AES-256-GCM` | 12-byte random prefix (`nonce_12B \|\| ct \|\| tag_16B`) | `relative_path` UTF-8 | Native match for `EncryptionKeys.deriveCryptoKeyForPath(path)` (non-extractable WebCrypto `AES-GCM` key) |
| `pubky-market-specs` (`pubky-priv-aead/v1`) | `XChaCha20-Poly1305` | 24-byte random (`base64url`) in JSON `{enc, kid, nonce, ct}` | `{owner}\|{family}\|{entry_name}\|{kid}` | 192-bit random nonce eliminates birthday collision risk under high write churn; supports key rotation via `kid` and optional HMAC-SHA256 filename obfuscation, but requires external key management (`kid` list) rather than pure `:rwe` SDK keys |

**Normative AEAD construction for `/priv/common-knowledge/v1/` (`V1-P2-06`, `V1-P1-05`, `PG-P2-06`):**
- Derive the 32-byte per-file key directly from the user's `/priv/common-knowledge/v1/:rwe` grant via `derive_for_path(full_path)` (Rust) or `deriveCryptoKeyForPath(full_path)` (JS/browser).
- Use **`AES-256-GCM`** with a fresh 12-byte (96-bit) CSPRNG nonce per write and explicit **versioned AAD** = `"common-knowledge-priv-aes256gcm/v1|{owner_z32}|{full_storage_path}"` (UTF-8), formatted as a compact versioned binary envelope (`b"ck-priv-v1\x00"` (11 B) `|| nonce_12B || ciphertext || tag_16B`) for `.enc` policy and state files under `/priv/common-knowledge/v1/policies/{deviceId}/` and `/priv/common-knowledge/v1/state/{projectSlug}/`, or closed-world JSON `{ "enc": "common-knowledge-priv-aes256gcm/v1", "nonce": "<16-char b64url>", "ct": "<b64url-ct-plus-16B-tag>" }`.
- **Explicit separation from `@synonymdev/pubky-indexer` (`createIndexSealer`):** Files under `/priv/common-knowledge/v1/index/8/...` are owned exclusively by `@synonymdev/pubky-indexer`'s native `createIndexSealer`, which writes raw `nonce_12B || ciphertext || tag_16B` (no `ck-priv-v1\x00` prefix) with `additionalData = relative_path`. Common Knowledge's private envelope reader/writer MUST explicitly exempt `/priv/common-knowledge/v1/index/8/...` and never double-wrap or re-parse `createIndexSealer` blobs.
- **Exact 96-bit nonce collision math and rollback defense:** Under random 96-bit nonces in `AES-256-GCM`, collision probability at `q = 2^32` writes per key is `p ~ q^2 / 2^97 ~ 1.16e-10` (and `0.393` at `2^48`, reaching 50% at `~2^48.23`). Common Knowledge enforces **`2^32 - 1` writes per key** as a conservative operational rotation ceiling (rotating to `/{deviceId}-{epoch}.json.enc` well before reaching the ceiling, or switching high-churn per-device files to deterministic counter nonces / `XChaCha20-Poly1305` via `deriveForPath`). Because homeservers lack conditional `If-Match` PUTs, mutable `/priv/common-knowledge/v1/state/{projectSlug}/{deviceId}.json.enc` files MUST embed a monotonic `state_seq` counter and `prev_state_blake3` chain checked against a local OS WAL rollback anchor, use per-device `{deviceId}` paths with deterministic sticky-lock CRDT merge rules, and coordinate shared writes with WebDAV `LOCK`/`UNLOCK`.
- **Schema scoping (`PG-P2-06`) and operational rules for `/priv/common-knowledge/v1/`:**
  - Concrete versioned JSON Schemas for all three private payloads (`common-knowledge.priv.node_policy.v1` at `/priv/common-knowledge/v1/policies/{deviceId}/node-policy.json.enc`, `common-knowledge.priv.sponsor_allowances.v1` at `/priv/common-knowledge/v1/policies/{deviceId}/sponsor-allowances.json.enc`, and `common-knowledge.priv.fsm_state.v1` at `/priv/common-knowledge/v1/state/{projectSlug}/{deviceId}.json.enc`) are defined normatively in [`docs/spec/common-knowledge-v1.md`](common-knowledge-v1.md) Sections 5.10 through 5.12.
  - Never overwrite a sealed entry that failed to open (prevents data loss on wrong key or corruption).
  - Always pass `cache: 'no-store'` on browser fetches of `/priv/` files.
  - Remember that filenames, entry counts, sizes, and write timestamps under `/priv/common-knowledge/v1/` remain visible to the homeserver operator unless entry names are HMAC-obfuscated using a `pubky-priv-aead/v1`-style path subkey.

---

## 4. Paykit v0.2 Integration (`pubky/paykit-rs` `0.2.0-rc1`)

### 4.1 v0.1 vs v0.2 Architecture Shift and Exact Dispatch Coupling Boundary (`PG-P1-05`)

Paykit v0.2 (`pubky/paykit-rs` `master`, `0.2.0-rc1`) is a complete protocol rewrite on top of **Pubky Dispatch** (`pubky/pubky-dispatch`, pinned commit `de85a1f3`, spec `9914f7c2`).

- **Legacy v0.1 vs live v0.2 paths:** In v0.1, public payment endpoints lived as plain UTF-8 string-valued files at `/pub/paykit/v0/{method_id}` (alongside retired `/pub/paykit/ext/` and `/pub/paykit-authority/v0/current-key.json`). In Paykit v0.2, public payment endpoints move into the signed Dispatch app record at `/pub/pubky-dispatch/v1/apps/<app_id>.json` (`protocols.paykit.public_endpoints`), while remaining **string-valued** opaque UTF-8 payloads (never nested JSON objects). Legacy v0.1 `/pub/paykit/v0/{method_id}` paths remain string-valued if ever read for backward compatibility, but are superseded by v0.2.
- **PKARR role and exact Dispatch runtime boundary (`PG-P1-05`):**
  - Paykit defines **no custom PKARR DNS resource records**; PKARR is used solely through standard Pubky PKDNS (`_pubky.<z32>`) to resolve the payee's homeserver.
  - **What works with zero Dispatch uptime:** Reading `/pub/pubky-dispatch/v1/identity.json` and `/pub/pubky-dispatch/v1/apps/<app_id>.json` from the payee's homeserver for **static payment endpoint discovery**, plus **unrequested payments to reusable public endpoints** (e.g., static BOLT12 offers or on-chain addresses).
  - **What requires Dispatch state and conditional writes:** Interactive `paykit.payment_request` exchange, recurring billing, `allowance_*` coordination, Private Payment Lists, and parallel identity equivocation checks.
  - **Accurate Common Knowledge architectural boundary:** "No Common Knowledge-owned Dispatch protocol development and no Dispatch uptime requirement for static endpoint discovery."

### 4.2 Exact Homeserver Discovery Paths, 26-Char `z-base-32` AppId, and Schemas (`PG-P1-06`)

Verified in `paykit-rs/specs/v0.2/{spec.md, wire-format.md}`, `paykit-lib/src/app_record.rs`, `paykit-rs/specs/v0.2/vectors/documents.json`, and `pubky/pubky-dispatch/spec/wire-format.md`:

1. **Identity document:** `/pub/pubky-dispatch/v1/identity.json`
   - Signed carrying form `{ "body": "<b64url>", "sig": "<b64url-64B>" }` signed by the identity key under label `pubky-dispatch/v1/identity`.
   - Inner `kind`: `"pubky-dispatch.identity"`, `v: 1`, containing `identity` (52-char z32), `version`, `generation`, `signer`, `inbox: { url, service_key }`, `policy: { admission: "peer_list", connect_requests }`, `apps: [{ app_id, cert }]` (cert = BLAKE3 document hash), `removed`, `data_epoch`, `recovery_from`, and optional `record_max_age` (seconds; defaults to **90 days** when absent).
   - **Freshness rule before paying:** Payers revalidate their own `identity.json` within 60 s and check the payee's `identity.json` (plus parallel check against Dispatch when online) before transferring funds; two differing valid identity documents at the same `version` trigger an equivocation halt.
2. **Public App Record (Payment Endpoint Discovery):** `/pub/pubky-dispatch/v1/apps/<app_id>.json`
   - **Exact Dispatch `AppId` encoding and deterministic derivation (`pubky-dispatch` wire 1.3):** `<app_id>` MUST be the exact **26-character lowercase `z-base-32`** encoding (`ybndrfg8ejkmcpqxot1uwisza345h769`, no padding) of `BLAKE3(app_signing_pubkey_32B)[0..16]` (128 bits in 130 bit positions; the final 2 bits MUST be zero, restricting the 26th char to `y`, `r`, `e`, `c`, `o`, `w`, `a`, `h`). Crucially, `app_signing_pubkey_32B` is the **app's own** 32-byte compressed Ed25519 signing public key (distinct from the user's identity `PubkyId`); therefore any conformance vector table listing a 26-char Paykit `AppId` MUST explicitly record the app's deterministic 32-byte RFC 8032 `app_signing_seed` or raw `app_signing_pubkey` hex alongside the user identity seed so verifiers can reproduce `AppId` deterministically. Reference TEST-ONLY derivation check: `app_signing_seed = aa..aa` (32 bytes) derives `app_signing_pubkey = e734ea6c2b6257de72355e472aa05a4c487e6b463c029ed306df2f01b5636b58` (`hh4qw5bmcjm7hhtim3d1ien4jtr8h44g8obj7wag5hzodpmdppcy`), whose `BLAKE3(app_signing_pubkey)[0..16]` is `6019b589a5fb58271a5606f333078e51`, encoding in lowercase `z-base-32` as `cyc5mnpf9pcnqg1sy53ugbhqkr` (26 chars, trailing `r` in `[acehorwy]`). Arbitrary human aliases such as `ck.sponsor.v1` are invalid and will miss `/pub/pubky-dispatch/v1/apps/<app_id>.json`.
   - Signed carrying form signed by the app's Ed25519 signing key under label `pubky-dispatch/v1/app-record`, carrying the identity-signed `cert` (`pubky-dispatch.app_cert`).
   - Inner `kind`: `"pubky-dispatch.app"`, `v: 1`, fields: `identity`, `app_id`, `signing_key`, `cert`, `accepts`, `protocols`, `updated_at` (RFC 3339 UTC), `expires_at` (RFC 3339 UTC or `null`, always written).
   - **Paykit member (`protocols.paykit`, `paykit_lib::app_record::PaykitMember`):**
     ```json
     {
       "capabilities": {
         "endpoint_identifiers": ["btc-lightning-bolt11", "btc-bitcoin-p2wpkh"]
       },
       "public_endpoints": {
         "btc-lightning-bolt12": "lno1qgsqvgnwgcg35z6ee2h3yczraddm72xrfua9uve2rlrm9deu7xyfzr"
       }
     }
     ```
   - **Validity rules:**
     - Only apps holding plain `paykit_request` (not merely labelled `paykit_request:<label>`) publish `public_endpoints`.
     - Payer enforces a global cap of **256 endpoints** and **4 MiB** of payloads across an identity's apps.
     - Usable strictly before `min(updated_at + record_max_age, expires_at)` (or strictly before `updated_at + record_max_age` when `expires_at` is `null`) against both device clock and highest verified service time; rejects `updated_at` more than 5 minutes in the future.
     - Missing or `null` `protocols.paykit`, `capabilities`, `endpoint_identifiers`, or `public_endpoints` read as empty; unknown members are ignored.

### 4.3 Payment Endpoint Identifiers, Amounts, Requests, Proofs, and Receipts

Verified in `paykit-lib/src/{amount.rs, bodies.rs, identifiers.rs}` and `specs/v0.2/wire-format.md` Sections 1 and 4:

- **`PaymentEndpointIdentifier` (`specs/payment-endpoint-identifier.md`):**
  - **Structural grammar (Paykit core):** ASCII `[A-Za-z0-9._-]`, max 64 chars, rejecting `.`, `..`, and `private`. Common Knowledge parsers MUST distinguish this structural Paykit core grammar from the recommended 3-segment convention below so valid non-3-segment Paykit identifiers are not falsely rejected at the wire layer.
  - **Recommended 3-segment convention (required for conversion terms and automatic routing):** `{asset}-{rail}-{endpoint_format}` using lowercase `[a-z0-9]+` segments separated by `-`, compared byte-for-byte (e.g., `btc-lightning-bolt11`, `btc-lightning-bolt12`, `btc-bitcoin-p2tr`, `usdt-ethereum-address`).
  - **String-valued payloads:** `PaymentEndpointPayload` values in both `protocols.paykit.public_endpoints` and legacy `/pub/paykit/v0/{method_id}` files are **opaque non-empty UTF-8 strings** (never nested JSON objects).
- **`PaymentAmount` (`paykit-lib/src/amount.rs`):**
  - Wire object: `{ "asset": "<lowercase ticker>", "value": "<decimal string>" }`.
  - `Decimal` grammar: `[0-9]+(\.[0-9]*)?` or `\.[0-9]+` (ASCII digits, at most one `.`, no sign/exponent/whitespace), strict cap `MAX_FRACTION_DIGITS = 18`, scaled in `u128` by `SCALE = 10^18` (whole asset units, e.g., `"0.00025"` `btc`, not integer satoshis). Original spelling is preserved for signing; normalized spelling strips redundant zeros. `amount_for_endpoint()` computes exact rate multiplication rounded **up** once to the endpoint's `fraction_digits`.
- **Core Paykit v0.2 Dispatch Message Bodies (`paykit-lib/src/bodies.rs`):**
  - All messages travel inside signed, HPKE-sealed Dispatch envelopes (`v: 1`, `kind`, `msg_id` lowercase UUID v4, `created_at` RFC 3339 ms, `from: { identity, app_id }`, `to`, `refs: [b64url_32B_msg_hash, ...]`, `body`). Stored activity JSON max is **16 KiB**.
  - **`paykit.payment_request` (`PaymentRequest`):**
    - Required: `amount` (`PaymentAmount`), `payment_reference` (1 to 256 chars, no control chars), `proposal_expires_at` (RFC 3339 or `null`, always written).
    - Optional: `payment_deadline` (`{ "type": "at", "timestamp" }` or `{ "type": "period_start", "seconds" }`), `recurrence`, `payment_endpoints` (map of identifier to string payload; mutually exclusive with `required_app_id`), `required_app_id` (26-char z-base-32 AppId), `per_period_endpoints` (`bool`), `label` (`paykit_request:<label>`), `accepted_payment_endpoint_identifiers`, `conversion` (`{ "type": "fixed", "rates": [{ "asset", "value" }] }` or `{ "type": "per_period" }`), `metadata` (opaque object).
    - Identified everywhere by `request_hash = BLAKE3(request_message_json_bytes)` (base64url 32 B).
  - **`paykit.payment_proof` (`PaymentProof`):**
    - Required: `attempt_id` (`b64url(16B)` = 22 chars), `payment_endpoint_identifier`, `payment_app_id` (26-char z-base-32 AppId), `proof` (opaque method-specific JSON object in Paykit v0.2 core).
    - Conditional/optional: `billing_period` (recurring), `list_version` (`{ "generation": u64, "counter": u64 }` when paid to a Private Payment List), `amount` (required iff unrequested, i.e., `refs` empty; forbidden when `refs` non-empty), `allowance_id` (UUID v4), `label`, `payment_reference`.
    - `refs`: `[request_hash]` (or `[request_hash, period_details_hash]`; empty for unrequested payment).
  - **`paykit.payment_receipt` (`PaymentReceipt`):**
    - Required: `attempt_id` (`b64url(16B)`).
    - Conditional/optional: `billing_period` (recurring), `metadata` (payee opaque object), `payment_reference` (unrequested payments only; forbidden when `refs` includes `request_hash`).
    - `refs`: `[proof_hash]` (unrequested) or `[proof_hash, request_hash]` (requested).
    - Signed by the payee app's certified signing key (`paykit_request` or matching `paykit_request:<label>`).

### 4.4 Normative Identifier Facts, BOLT11/12 Network Checks, Local Spend Caps, and Draft `routed-fill-v1` (`PG-P1-04`, `PG-P1-06`, `PG-P1-07`)

Verified in `paykit-router/src/identifiers.rs`, `specs/payment-endpoint-identifier.md` Section 7, and `specs/v0.2/capabilities-and-routing.md`:

- **Normative Identifier Table (`paykit_router::identifiers::IdentifierTable`, `IDENTIFIER_TABLE_VERSION = 1`):**
  - **Only the `asset`, `unit` (`fraction_digits`), and `network` columns of these 19 Bitcoin/Lightning entries are normative** (`added_in = 1`):
    - Lightning (`asset = "btc"`, `unit = 11` millisatoshis, `network = None`): `btc-lightning-bolt11`, `btc-lightning-bolt12`, `btc-lightning-lnurl`.
    - On-chain (`asset = "btc"`, `unit = 8` satoshis, `network = Some("bitcoin" | "testnet" | "signet" | "regtest")`): `btc-{network}-{p2tr|p2wpkh|p2sh|p2pkh}`.
  - **USDT deferral:** `usdt-arbitrum-address`, `usdt-ethereum-address`, `usdt-tron-address`, and `btc-testnet4-*` are explicitly **absent** from table version `1` and return `is_auto_routable == false` pending Paykit v0.2's USDT proof profile.
- **Mandatory BOLT11 / BOLT12 network prefix validation (`PG-P1-06`, `V1-P1-06`):**
  - Because `btc-lightning-{bolt11,bolt12,lnurl}` carry `network = None` in Table Version 1, Common Knowledge clients MUST validate the Lightning invoice/offer network directly against the declared `network_mode` (Phase 0 profile restricted strictly to `regtest` / `signet`, blocking `mainnet` until Track C passes):
    - **BOLT11 HRP check:** `lnbc` = mainnet, `lntb` = testnet, `lntbs` = signet, `lnbcrt` = regtest. Reject any mismatch immediately before signing or paying.
    - **BOLT12 offer check (`lno1...`):** Decode the BOLT12 TLV `chains` field (type 2); match against the expected chain genesis hash (`regtest`, `signet`, `testnet`, or `bitcoin`), and treat an omitted `chains` TLV as Bitcoin mainnet per BOLT 12 (rejecting it under `regtest`/`signet` profiles).
- **Informative / Draft Proof Profiles (`PG-P1-04`):**
  - The settling-proof column of `specs/payment-endpoint-identifier.md` (`bitcoin-bolt11-preimage`, `bitcoin-bolt12-preimage`, `bitcoin-onchain-txout`) is **informative** in Paykit v0.2 core (`PaymentProof.proof` is opaque JSON on the wire; verification lives in host `Rail` extensions).
  - **`PROOF_ROUTED_FILL_V1 = "routed-fill-v1"` and `paykit-features/1` are explicitly draft / experimental** outside frozen Paykit v0.2 conformance (`capabilities-and-routing.md` Section 2.2, `payment-endpoint-identifier.md` Section 7.4). Common Knowledge Phase 0 conformance tests MUST disable `routed-fill-v1` and treat proof profiles strictly as host extensions until frozen upstream. Any experimental `paykit-router` prototype evaluating `routed-fill-v1` must label it draft/experimental and verify explicit payee opt-in plus delivered-leg settlement-ID binding in `Rail::settlement_id` (matching `paykit.settlements` blinded buckets).
- **Mandatory Local Spend Caps and Allowance Enforcement (`PG-P1-07`, `V1-P1-06`):**
  - Neither Dispatch nor Paykit reads Common Knowledge's local Credible-Exit FSM state; any `allowance_policy_hint` carried in a public Common Knowledge record is strictly advisory.
  - Every Common Knowledge sponsor executor MUST enforce a mandatory **local** policy stored in `/priv/common-knowledge/v1/policies/{deviceId}/sponsor-allowances.json.enc` (`PrivateSponsorAllowances`) specifying:
    - `max_total_sats_per_period` (mandatory period-wide ceiling preventing unbounded spend from repeated small requests)
    - `max_per_payment_sats`, `max_executions_per_period`, `expires_at`, and exact `payee_pubkey`, `project_uri`, `asset`, and `network_mode` equality checks.
  - Executors MUST verify accepted Paykit Allowance terms against local caps before acceptance and before every automatic execution, fail closed on any terms mismatch, invoke `paykit.allowance_end` for hard revocation when permanently exiting a paused/forked project, and document FSM pause gating explicitly as local-policy only.
- **Concrete Reuse Contract for Common Knowledge (Zero Parallel Payment Fields):**
  - Common Knowledge core records (`ProjectRecord`, `ContributionRecord`, `ReleaseRecord`) MUST NEVER invent custom `currency_code`, `satoshis_u64`, `tx_hash`, or nested JSON endpoint objects for sponsorships or bounties.
  - Instead, rely on the contributor's or maintainer's Pubky `z-base-32` identity to discover `/pub/pubky-dispatch/v1/identity.json` and `/pub/pubky-dispatch/v1/apps/<26-char-z32-app_id>.json` (`protocols.paykit.public_endpoints` with string-valued endpoints), reuse `PaymentAmount` (`{ "asset", "value" }` with `<= 18` fraction digits), `PaymentEndpointIdentifier`, 26-char `z-base-32` `required_app_id`, and `payment_reference` verbatim, and pin `paykit-lib` / `paykit-router` behind an optional `paykit` Cargo feature (or validate against `specs/v0.2/vectors/`).

---

## 5. Concrete Common Knowledge Engineering Blueprint Grounded in Live Pubky Code

### 5.1 Storage Layout, 8 Canonical Public Records, Sharding, and Ceilings (`PG-P1-09`, `PG-P1-10`, `PG-P1-11`, `PG-P1-14`, `PG-P3-01`)

All **8** canonical public Common Knowledge records (`common-knowledge.*.v1`, retaining single canonical names; legacy aliases `ProjectManifest` and `RunSpec` are non-normative) embed the RFC 8785 JCS Ed25519 `"signature"` object (Section 3.4, with `signature.canonical_storage_path`), honor a combined `<= 964`-byte storage path / `<= 1,024`-char `pubky://` URI ceiling, and reference bulk weights, `.tok16` (`uint16_le` with exact `byte_length == 2 * token_count`) token shards, and unpacked deterministic source FileSets (zero `.tar`/`.gz`/`.zip`/`.bin` archives) exclusively via BitTorrent v2 (`BEP 52`) + HTTPS WebSeeds (`BEP 19`) pinned by `bundle_merkle_blake3` and per-file `SHA-256` / `BLAKE3` / `pieces_root` digests. Every code, weight, and dataset artifact enforces the three-ring `OL9` license boundary in [`docs/decisions.md`](../decisions.md) (`Apache-2.0` first-party core in `BitcoinErrorLog/common-knowledge` with CLI `ck`, lockfile-linked permissive dependencies/datasets with `MPL-2.0` stripped and `PostgreSQL`/`PSF-2.0`/`curl` included in `third_party_code_spdx`, and out-of-tree `common-knowledge-accel-*` hardware plugins).

| Record (`common-knowledge.*.v1`) | Canonical Sharded Homeserver Path | ID & Bucket Rule | Client Byte Ceiling |
| --- | --- | --- | --- |
| `ProjectRecord` | `/pub/common-knowledge/v1/projects/{projectSlug}.json` | `{projectSlug}` is `SlugId`; cursor-paginated `limit <= 1000` | `64 KiB` |
| `ExperimentRecord` | `/pub/common-knowledge/v1/experiments/{projectSlug}/{experimentId}.json` | Sharded by `{projectSlug}`; `{experimentId}` is `TimestampId` (pinning exact model parameter counts, e.g., `149,059,584` for Experiment 1) | `64 KiB` |
| `DatasetManifest` | `/pub/common-knowledge/v1/datasets/{projectSlug}/{datasetId}.json` | Sharded by `{projectSlug}`; `{datasetId}` is 26-char `HashId`; declares `.tok16` (`uint16_le`) / permissive shards and optional `selection_provenance` (`OL11`) with bulk `selection_report.jsonl` (optional `"selection_report"` FileSet role) in `btih-v2` + `https` bundles pinned by `dataset_urn` (`urn:common-knowledge:dataset:{author_pubkey}/{project_slug}/{dataset_id}`), SHA-256, and BLAKE3 | `512 KiB` |
| `ContributionRecord` | `/pub/common-knowledge/v1/contributions/{projectSlug}/{experimentId}/{stepBucket}/{timestampId}.json` | `{stepBucket}` is 12-digit zero-padded `s{step // 500 * 500:012d}` (e.g., `s000000000500`); `{timestampId}` is `TimestampId`; rely on cursor pagination past 1,000 entries | `64 KiB` |
| `CheckpointManifest` | `/pub/common-knowledge/v1/checkpoints/{projectSlug}/{experimentId}/{stepBucket}/{checkpointId}.json` | `{stepBucket}` is 12-digit zero-padded `s{step // 500 * 500:012d}`; `{checkpointId}` is `TimestampId`; pins `bundle_merkle_blake3` and unpacked `source_file` tree | `512 KiB` |
| `ReproductionAttestation` | `/pub/common-knowledge/v1/attestations/{projectSlug}/{dayBucket}/{timestampId}.json` | `{dayBucket}` is UTC calendar day `dYYYYMMDD` (e.g., `d20261220`); `{timestampId}` is `TimestampId`; calibrated hardware-class resume parity matrix (`20` steps for launch gate, shorter for smoke) | `64 KiB` |
| `ReleaseRecord` | `/pub/common-knowledge/v1/releases/{projectSlug}/{releaseId}.json` | `{releaseId}` is `SlugId`; supports trained weight/adapter releases (plus optional `OL11` quantized-copy lineage fields `parent_release_uri`, `parent_release_blake3`, `parent_artifact_sha256`) AND `release_kind = "documentation_bundle"` releases (satisfying Experiment 2's honesty rule under `OL10` and `OL12`); taggable from Pubky Social `v1.0.0` via `buildTag` (discovery-only per `OL11`) | `512 KiB` |
| `ForkRecord` | `/pub/common-knowledge/v1/forks/{parentProjectSlug}/{timestampId}.json` | Sharded by `{parentProjectSlug}`; `{timestampId}` is `TimestampId`; links parent checkpoint `bundle_merkle_blake3` and new `ProjectRecord` / `ExperimentRecord` / `CheckpointManifest` chain | `64 KiB` |
| Private Coordinator / Policy / FSM State | `/priv/common-knowledge/v1/policies/{deviceId}/node-policy.json.enc`, `/priv/common-knowledge/v1/policies/{deviceId}/sponsor-allowances.json.enc`, and `/priv/common-knowledge/v1/state/{projectSlug}/{deviceId}.json.enc` | Sealed with `AES-256-GCM` (`b"ck-priv-v1\x00"` 11 B prefix) under `/priv/common-knowledge/v1/:rwe` key, versioned AAD `"common-knowledge-priv-aes256gcm/v1\|{owner_z32}\|{full_storage_path}"`, monotonic `state_seq`, `prev_state_blake3`, local OS WAL anchor, WebDAV `LOCK`/`UNLOCK`, `cache: 'no-store'` | Local quota |
| Private Indexer Saved State | `/priv/common-knowledge/v1/index/8/g<tag>/...` | Owned exclusively by `@synonymdev/pubky-indexer` `createIndexSealer` (native `nonce_12B \|\| ct \|\| tag_16B` with `additionalData = relative_path`; exempted from Common Knowledge's private prefix) | `8 MB` default |

### 5.2 Grant Capability Profile and Offline Metadata Micro-Torrent (`PG-P2-01`, `V1-P1-07`)

- **Standard 5-scope contributor / CLI (`ck`) / web session:**
  - Request narrow capabilities `"/pub/common-knowledge/v1/:rw,/priv/common-knowledge/v1/:rwe,/pub/social/v1/tags/:rw,/pub/social/v1/posts/:rw,/priv/social/v1/mutes/:rwe"` with `approvalFormat: "signedApprovalV1"` (adding `/priv/social/v1/mutes/:rwe` as the 5th scope so the client can decrypt its own private mute list on the authenticated private `/events-stream`). Exact recomputed HPKE `:rwe` wire sizes: **`1,401` B** (`647` B headroom) for `client_id = "common-knowledge.app"`, **`1,388` B** (`660` B headroom) for `"ck.pubky.app"`, and **`1,816` B** (`232` B headroom) even with a maximal 253-byte `client_id`, remaining well within `len(hpke_wire_bytes) <= 2,048 B`. (Nodes not posting social tags/posts may request the minimal 3-scope profile omitting `/pub/social/v1/{tags,posts}/:rw` at `1,308` B / `1,293` B.)
  - **Mandatory sealed-byte preflight check:** Never assume a scope count guarantees relay fit. Compute the exact HPKE-sealed `GrantApprovalEnvelope` byte length and assert `len(hpke_wire_bytes) <= 2,048` before initiating relay auth against default `http-relay` 0.7 / `pubky-testnet` relays.
  - Never request root `/:rwe` (grants every key the user will ever hold permanently).
- **Offline Metadata Micro-Torrent (`MetadataTorrentDescriptor`, `V1-P1-07`):**
  - When origin homeservers and Nexus are offline, nodes discover and verify peer-cached signed records via `MetadataTorrentDescriptor` (`schema_version = "common-knowledge.metadata-torrent.v1"`, `piece_length = 16384`), announced on the node's explicit BitTorrent TCP/uTP listen port via Mainline DHT topic `SHA-256(b"common-knowledge-project-dht-v1\x00" || utf8(project_uri))[0..20]`.
  - Retrieval combines BEP 9 / BEP 10 `ut_metadata` metainfo exchange (verifying `SHA-256(bencode(info)) == infohash_v2`) with BEP 52 per-block piece-layer verification and BEP 19 HTTPS `<mirror_base>/records/` fallback for static HTTP mirrors. Every extracted record is validated offline strictly by its embedded Ed25519 signature over `b"common-knowledge-record-v1\x00" || utf8(signature.canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)` and publisher authorization chain.

### 5.3 Credible-Exit Disconnect Drill Verification Path (Track C, `PG-P1-13`, `PG-P1-15`, `PG-P1-16`, `PG-P1-17`)

Using `pubky-testnet` `v0.20.0` (`a6ec75b4`) `EphemeralTestnet::builder().with_http_relay().build().await` + `#[pubky_testnet::test]`, Common Knowledge tests the Track C Credible-Exit drill deterministically in CI:

1. Spin up two isolated `EphemeralTestnet` homeservers (Coordinator Homeserver A and Fork Maintainer Homeserver B) sharing one local `mainline::Testnet` DHT. Block **all** default Synonym endpoints in disconnect drills, including `pkarr.pubky.app`, `pkarr.pubky.org`, `relay.pkarr.org`, `homeserver.pubky.app`, and `nexus.pubky.app` (`PG-P1-16`).
2. Configure `crates/ck-dht` as the sole `mainline::AsyncDht` owner and run `libtorrent` with `enable_dht: false`, `enable_upnp: false`, `enable_natpmp: false`, `enable_lsd: false`, explicit `listen_interfaces`, and explicit peer injection + `Some(bt_listen_port)` announcements (`PG-P1-03`).
3. Publish signed `ProjectRecord`, `ExperimentRecord`, `DatasetManifest` (`.tok16` shards), and `CheckpointManifest` (embedded RFC 8785 JCS Ed25519 signature over `b"common-knowledge-record-v1\x00" || utf8(canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)`) to Homeserver A, and announce `btih_v2[0..20]` with `Some(bt_listen_port)`.
4. Index Homeserver A into `@synonymdev/pubky-indexer` (`v0.3.0`, `CommonKnowledgeDomain` covering all 8 public collections including contributions, plus authenticated single-owner private mutes) and verify embedded Ed25519 signatures + BLAKE3 `content_hash`. Confirm steady-state FSM freshness stays `HEALTHY` across ticks and untrusted invalid records cannot trigger permanent `hard_violation_locked` DoS (`PG-P1-15`).
5. **Drop / shut down Homeserver A completely** (disconnecting Synonym's homeserver, relays, bootstrap nodes, and external catalogs).
6. On a fresh verifier node with zero network access to Homeserver A: load the mirrored `CheckpointManifest` from peer cache, local indexer store, or the offline `MetadataTorrentDescriptor` (`common-knowledge.metadata-torrent.v1`, `piece_length = 16384`, BEP 9/10 `ut_metadata` + BEP 52 piece-layer verification + BEP 19 HTTPS `<mirror_base>/records/` fallback), verify strict RFC 8032 Ed25519 (`VerifyingKey::verify_strict`) over `b"common-knowledge-record-v1\x00" || utf8(signature.canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)`, discover peers via `AsyncDht::get_peers(btih_v2[0..20])`, inject peers into `libtorrent`, verify `bundle_merkle_blake3` and `safetensors`/`.tok16`/unpacked-source hashes, resume training for `20` continuation steps within the calibrated hardware-class parity matrix (`PG-P1-17`), and publish a complete new `ProjectRecord`, `ExperimentRecord`, `CheckpointManifest`, `ReproductionAttestation`, `ForkRecord`, and `ReleaseRecord` chain to Homeserver B (`PG-P1-13`).
7. Confirm a third observer resolves Homeserver B via PKARR `_pubky.<fork_author_z32>` (honoring clamped RR TTL and `DhtClient` high-seq invalidation via `SignedPacket::from_relay_payload`) and verifies the complete cryptographic chain across both the offline upstream `CheckpointManifest` and the live `ForkRecord`/`ReleaseRecord` chain.
