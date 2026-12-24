# ck-dht

`ck-dht` is the sole Mainline DHT owner for Common Knowledge, bridging BitTorrent
v2 peer discovery (BEP 5 / BEP 52 `btih_v2[0..20]`) and PKARR mutable DNS records
(BEP 44) over a single local UDP socket.

## Hybrid Architecture

`ck-dht` combines upstream PKARR DNS/packet handling with a dedicated,
memory-safe (`#![forbid(unsafe_code)]`) IPv4/IPv6 KRPC UDP transport:

1. **Upstream `pubky/pkarr` (`3.10.0`) for RFC 1035 DNS and PKARR packets.**
   All DNS reply construction, label compression, compression-pointer resolution,
   `HTTPS`/`SVCB` record parsing, and `SignedPacket` wire serialization in
   `src/pkarr.rs` delegate to upstream `pkarr` (`default-features = false`,
   `features = ["signed_packet"]`) with additional defence-in-depth checks on top:
   strict RFC 8032 Ed25519 verification, `QR == 1` response enforcement, bounded
   header section counts before DNS parsing, a 1,000-byte BEP 44 value cap, and
   rejection of trailing unparsed bytes.
2. **Continuous live UDP interoperability testing against upstream `pubky/mainline` (`5.4.0`).**
   `tests/upstream_wire_interop.rs` runs live UDP sockets pairing `CkDhtNode`
   with real upstream `mainline::Dht` (`5.4.0`) and `pkarr::SignedPacket` in both
   directions for BEP 5 `announce_peer`/`get_peers`, BEP 44 PKARR publishing and
   resolution, rollback and signature rejection, and strict BEP 42 routing.
3. **Hardened IPv4/IPv6 KRPC UDP transport retained in `src/lib.rs`.**
   Rather than embedding `mainline` `5.4.0`'s runtime socket actor directly,
   `ck-dht` retains its own KRPC/UDP transport so every node enforces:
   - Panic immunity against malformed inbound UDP `put` packets (such as missing
     `seq` or `sig` fields when `k` is present), even when `serve_dht` is false.
   - Mandatory BEP 44 `target == SHA1(k)` binding (and rejection of mismatched
     targets or unsupported salts) so an attacker cannot overwrite or lock out
     another public key's mutable slot.
   - Exact `bind_addr` binding and outbound private/loopback/link-local IP
     referral filtering when `allow_private_addrs` is false.
   - Permanent BEP 43 read-only (`ro=1`) client mode when `serve_dht` is false,
     with no automatic escalation into server mode.
   - Strict BEP 42 node-ID enforcement on responders, bounded iterative lookups,
     post-write signed readback confirmation, and dual-stack IPv4/IPv6 BEP 32
     support.
