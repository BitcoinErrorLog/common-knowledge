// SPDX-License-Identifier: Apache-2.0

//! CLI entrypoint for `ck p2p` and `ck seed` subcommands.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::net::{SocketAddr, SocketAddrV4};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;
use std::{env, fs, thread};

use ck_core::jcs::{parse_strict_ijson_safe, JsonValue};
use ck_core::paths::is_valid_pubky_id;
use ck_p2p::{
    anchor::*, bep52::*, descriptor::verify_metadata_descriptor_bytes, https_range::*, seeding::*,
};
use sha2::{Digest as _, Sha256};

fn main() -> ExitCode {
    let a: Vec<String> = env::args().skip(1).collect();
    if a.is_empty() || matches!(a[0].as_str(), "--help" | "-h") {
        println!("Usage: ck-p2p <p2p|seed> <subcommand> [ARGS]\np2p: pack, verify-torrent, verify-descriptor, fetch\nseed: add, remove, list, run, serve (loopback-only test HTTP Range server; not for production)");
        return ExitCode::SUCCESS;
    }
    if let Err((c, m)) = run(&a) {
        eprintln!("ERROR: {m}");
        return ExitCode::from(c);
    }
    ExitCode::SUCCESS
}

fn is_rfc2606_placeholder_host(host: &str) -> bool {
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if h.is_empty() {
        return false;
    }
    matches!(
        h.as_str(),
        "example.com"
            | "example.net"
            | "example.org"
            | "example.edu"
            | "example"
            | "invalid"
            | "localhost"
            | "test"
    ) || h.ends_with(".example.com")
        || h.ends_with(".example.net")
        || h.ends_with(".example.org")
        || h.ends_with(".example.edu")
        || h.ends_with(".example")
        || h.ends_with(".invalid")
        || h.ends_with(".localhost")
        || h.ends_with(".test")
}

fn validate_locator_url(raw: &str, allow_placeholder: bool) -> Result<(), (u8, String)> {
    let parsed = parse_and_validate_url(raw, true).map_err(|e| (e.exit_code(), e.to_string()))?;
    if !allow_placeholder && is_rfc2606_placeholder_host(&parsed.host) {
        return Err((
            2,
            format!(
                "refusing RFC 2606 placeholder locator host '{}' in '{raw}'; pass a real mirror URL or --allow-placeholder-locators for synthetic tests",
                parsed.host
            ),
        ));
    }
    Ok(())
}

fn parse_csv_addrs<T: std::str::FromStr>(raw: Option<&str>) -> Result<Vec<T>, (u8, String)>
where
    T::Err: std::fmt::Display,
{
    let Some(s) = raw else {
        return Ok(Vec::new());
    };
    s.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse::<T>()
                .map_err(|e| (2, format!("invalid addr '{x}': {e}")))
        })
        .collect()
}

fn validate_fetch_args(r: &[String]) -> Result<(), (u8, String)> {
    const VALUES: &[&str] = &[
        "--expect-bundle",
        "--expect-torrent-sha256",
        "--release",
        "--authorized-publisher",
        "--delegation",
        "--store",
        "--torrent",
        "--transport",
        "--ca-cert",
        "--bt-timeout-secs",
        "--dht-bootstrap",
        "--peers",
        "--worker-script",
        "--key-rotation",
        "--key-revocation",
    ];
    let mut seen = HashSet::new();
    let mut key_file_count = 0usize;
    if !r.first().is_some_and(|a| !a.starts_with("--")) {
        return Err((2, "missing descriptor path".into()));
    }
    let mut i = 1;
    while i < r.len() {
        let flag = r[i].as_str();
        if VALUES.contains(&flag) {
            let repeatable = matches!(flag, "--key-rotation" | "--key-revocation");
            if !repeatable && !seen.insert(flag) {
                return Err((2, format!("duplicate {flag}")));
            }
            if repeatable {
                key_file_count += 1;
                if key_file_count > 256 {
                    return Err((2, "too many key lifecycle files".into()));
                }
            }
            let value = r
                .get(i + 1)
                .ok_or_else(|| (2, format!("missing value after {flag}")))?;
            if value.starts_with("--") {
                return Err((2, format!("missing value after {flag}")));
            }
            i += 2;
        } else if matches!(flag, "--untrusted-descriptor" | "--allow-private-mirror") {
            if !seen.insert(flag) {
                return Err((2, format!("duplicate {flag}")));
            }
            i += 1;
        } else {
            return Err((2, format!("unrecognized p2p fetch argument '{flag}'")));
        }
    }
    Ok(())
}

fn parse_safe(raw: &[u8]) -> Result<JsonValue, (u8, String)> {
    parse_strict_ijson_safe(raw).map_err(|e| (2, e.0))
}

fn run(a: &[String]) -> Result<(), (u8, String)> {
    let norm: Vec<String> = match a.first().map(String::as_str) {
        Some("fetch") => {
            let mut v = vec!["p2p".to_string()];
            v.extend(a.iter().cloned());
            v
        }
        _ => a.to_vec(),
    };
    let a = norm.as_slice();
    let r = a.get(2..).unwrap_or(&[]);
    let fv = |k: &str| r.windows(2).find(|w| w[0] == k).map(|w| w[1].as_str());
    let rf = |k: &str| fv(k).ok_or_else(|| (2, format!("missing {k}")));
    let arg = || a.get(2).map(String::as_str).ok_or((2, "arg".into()));
    let has = |k: &str| r.iter().any(|x| x == k);
    let e2 = |e: &dyn std::fmt::Display| (2, e.to_string());
    let ep = |e: ck_p2p::P2pError| (e.exit_code(), e.to_string());
    let rd_bounded = |p: &str, max_bytes: u64, label: &str| {
        read_regular_nofollow_bounded(&PathBuf::from(p), max_bytes, label).map_err(ep)
    };
    let ld = |p: &str| -> Result<TorrentBundleDescriptor, (u8, String)> {
        let raw = rd_bounded(p, MAX_DESCRIPTOR_BYTES, "descriptor.json")?;
        parse_safe(&raw)?;
        serde_json::from_slice(&raw).map_err(|e| e2(&e))
    };
    match (a.first().map(String::as_str), a.get(1).map(String::as_str)) {
        (Some("p2p" | "seed"), None | Some("--help" | "-h")) => println!(
            "Usage: ck-p2p <p2p|seed> <subcommand> [ARGS]\np2p: pack, verify-torrent, verify-descriptor, fetch\nseed: add, remove, list, run, serve (loopback-only test HTTP Range server; not for production)"
        ),
        (Some("p2p"), Some("pack")) => {
            let pl = fv("--piece-length")
                .map(|s| s.parse().map_err(|e| e2(&e)))
                .transpose()?;
            let allow_placeholder = has("--allow-placeholder-locators");
            let mut ms = Vec::new();
            let mirror = fv("--mirror");
            if let Some(u) = mirror {
                validate_locator_url(u, allow_placeholder)?;
                ms.push(HttpsMirrorDescriptor {
                    base_url: u.into(),
                    bep19_webseed: true,
                    supports_range: true,
                });
            }
            let uri_owned = match fv("--torrent-manifest-uri") {
                Some(u) => {
                    validate_locator_url(u, allow_placeholder)?;
                    u.to_string()
                }
                None => match mirror {
                    Some(u) => format!("{}/bundle.torrent", u.trim_end_matches('/')),
                    None => String::new(),
                },
            };
            let p = pack_directory(&PathBuf::from(arg()?), pl, &uri_owned, ms).map_err(ep)?;
            fs::write(
                rf("--out")?,
                serde_json::to_string_pretty(&p.descriptor).unwrap(),
            )
            .map_err(|e| e2(&e))?;
            if let Some(t) = fv("--torrent-out") {
                fs::write(t, &p.torrent_bytes).map_err(|e| e2(&e))?;
            }
            println!("PACKED: {}", p.descriptor.bundle_merkle_blake3);
        }
        (Some("p2p"), Some("verify-torrent")) => {
            let raw = rd_bounded(arg()?, MAX_TORRENT_BYTES, "torrent")?;
            let p = parse_and_verify_v2_torrent(&raw, fv("--btih"), None).map_err(ep)?;
            println!("OK: btih_v2={} files={}", p.btih_v2, p.files.len());
        }
        (Some("p2p"), Some("verify-descriptor")) => {
            let auth = HashSet::from([rf("--authorized-publisher")?]);
            let ap = has("--allow-private-mirror");
            let raw = rd_bounded(arg()?, MAX_SIGNED_RECORD_BYTES, "metadata descriptor")?;
            let v = verify_metadata_descriptor_bytes(&raw, &auth, ap).map_err(ep)?;
            println!("OK: {} records={}", v.project_slug, v.records.len());
        }
        (Some("p2p"), Some("fetch")) => {
            validate_fetch_args(r)?;
            let (expected, expected_torrent, release, publisher, delegation, untrusted) = (
                fv("--expect-bundle"),
                fv("--expect-torrent-sha256"),
                fv("--release"),
                fv("--authorized-publisher"),
                fv("--delegation"),
                has("--untrusted-descriptor"),
            );
            let keyed = has("--key-rotation") || has("--key-revocation");
            if expected.is_none() && release.is_none() && !untrusted {
                return Err((2, "p2p fetch requires a trust anchor: --expect-bundle <blake3>, --release <record.json> --authorized-publisher <pubkey>, or --untrusted-descriptor".into()));
            }
            if expected.is_some_and(|_| release.is_some() || publisher.is_some() || delegation.is_some() || untrusted)
                || untrusted && (expected.is_some() || release.is_some() || publisher.is_some() || delegation.is_some())
            {
                return Err((2, "trust anchor flags cannot be mixed".into()));
            }
            if release.is_some() != publisher.is_some() {
                return Err((2, "--release and --authorized-publisher are required together".into()));
            }
            if delegation.is_some() && release.is_none() {
                return Err((2, "--delegation requires --release".into()));
            }
            if keyed && release.is_none() {
                return Err((2, "--key-rotation and --key-revocation require --release".into()));
            }
            if let Some(expected) = expected_torrent {
                if untrusted
                    || expected.len() != 64
                    || !expected.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                {
                    return Err((2, "--expect-torrent-sha256 requires 64-character lowercase hex and a signed or bundle anchor".into()));
                }
                if fv("--torrent").is_none() {
                    return Err((2, "--expect-torrent-sha256 requires --torrent".into()));
                }
            }
            if let Some(bid) = expected {
                if bid.len() != 64
                    || !bid.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                {
                    return Err((2, "--expect-bundle requires 64-character lowercase hex".into()));
                }
            }
            if let Some(pk) = publisher {
                if !is_valid_pubky_id(pk) {
                    return Err((2, "invalid --authorized-publisher pubky id".into()));
                }
            }
            let desc_path = arg()?;
            let desc_raw = read_regular_nofollow_bounded(
                &PathBuf::from(desc_path),
                MAX_DESCRIPTOR_BYTES,
                "descriptor.json",
            )
            .map_err(ep)?;
            parse_safe(&desc_raw)?;
            let mut desc: TorrentBundleDescriptor = serde_json::from_slice(&desc_raw).map_err(|e| e2(&e))?;
            if let Some(bid) = expected {
                if desc.bundle_merkle_blake3 != bid {
                    return Err((2, "descriptor bundle_merkle_blake3 does not match --expect-bundle".into()));
                }
            }
            let tb = fv("--torrent")
                .map(|p| read_regular_nofollow_bounded(&PathBuf::from(p), MAX_TORRENT_BYTES, "torrent"))
                .transpose()
                .map_err(ep)?;
            if let Some(expected) = expected_torrent {
                let raw = tb.as_deref().unwrap();
                if hex::encode(Sha256::digest(raw)) != expected
                    || desc.transports.bittorrent_v2.as_ref().is_some_and(|bt| bt.torrent_sha256 != expected)
                {
                    return Err((2, "torrent sha256 does not match --expect-torrent-sha256".into()));
                }
            }
            let mut key_records = Vec::new();
            for (flag, revoke) in [("--key-rotation", false), ("--key-revocation", true)] {
                for pair in r.windows(2).filter(|w| w[0] == flag) {
                    let raw = rd_bounded(&pair[1], MAX_SIGNED_RECORD_BYTES, "key lifecycle record")?;
                    let record = parse_safe(&raw)?;
                    let mode = record.get("mode").and_then(JsonValue::as_str);
                    if mode != Some(if revoke { "revoke" } else { "rotate" })
                        && !(revoke && mode == Some("revoke_delegation"))
                    {
                        return Err((2, format!("invalid mode for {flag}")));
                    }
                    key_records.push(record);
                }
            }
            let mut bt_anchored = expected_torrent.is_some();
            if let Some(record_path) = release {
                let record_raw = read_regular_nofollow_bounded(
                    &PathBuf::from(record_path),
                    MAX_SIGNED_RECORD_BYTES,
                    "release record",
                )
                .map_err(ep)?;
                let record = parse_safe(&record_raw)?;
                let del = delegation
                    .map(|p| {
                        read_regular_nofollow_bounded(
                            &PathBuf::from(p),
                            MAX_SIGNED_RECORD_BYTES,
                            "publisher delegation",
                        )
                        .map_err(ep)
                        .and_then(|raw| parse_safe(&raw))
                    })
                    .transpose()?;
                bt_anchored = verify_signed_bundle_anchor_with_keys(
                    &desc,
                    &record,
                    publisher.unwrap(),
                    del.as_ref(),
                    tb.as_deref(),
                    &key_records,
                )
                .map_err(ep)?
                .bittorrent_v2_anchored;
            }
            if !untrusted && !bt_anchored {
                desc.transports.bittorrent_v2 = None;
            }
            let store = PathBuf::from(rf("--store")?);
            let transport = fv("--transport")
                .map(|s| s.parse::<FetchTransport>().map_err(ep))
                .transpose()?
                .unwrap_or(FetchTransport::Auto);
            let cfg = MirrorFetchConfig {
                allow_private_mirror: has("--allow-private-mirror"),
                ca_cert_path: fv("--ca-cert").map(PathBuf::from),
                write_verified_marker: !untrusted,
                persist_bittorrent_v2_marker: bt_anchored,
                ..Default::default()
            };
            let bt_timeout = fv("--bt-timeout-secs")
                .map(|s| {
                    s.parse::<u64>()
                        .map(Duration::from_secs)
                        .map_err(|e| e2(&e))
                })
                .transpose()?
                .unwrap_or_else(|| Duration::from_secs(DEFAULT_BT_DOWNLOAD_TIMEOUT_SECS));
            let bt_opts = BtFetchOptions {
                dht_bootstrap: parse_csv_addrs::<SocketAddr>(fv("--dht-bootstrap"))?,
                explicit_peers: parse_csv_addrs::<SocketAddrV4>(fv("--peers"))?,
                worker_script: fv("--worker-script").map(PathBuf::from),
                bt_download_timeout: bt_timeout,
                node_policy: NodePrivacyPolicy {
                    allow_private_ip_mirrors: has("--allow-private-mirror"),
                    ..Default::default()
                },
                ..Default::default()
            };
            let cli = HttpMirrorClient::new();
            let d = fetch_verified_bundle_with_transport(
                &desc,
                tb.as_deref(),
                &store,
                transport,
                &cfg,
                &bt_opts,
                &cli,
            )
            .map_err(ep)?;
            if untrusted {
                println!("FETCHED_UNANCHORED: {}", d.display());
            } else {
                println!("VERIFIED: {}", d.display());
            }
        }
        (Some("seed"), Some("run")) => {
            let rp = PathBuf::from(rf("--registry")?);
            let reg = SeedingRegistry::load(&rp).map_err(ep)?;
            let np = NodePrivacyPolicy {
                allow_seeding: has("--allow-seeding"),
                allow_private_ip_mirrors: has("--allow-private-mirror"),
                ..Default::default()
            };
            let sp = SeedingPolicy {
                enabled: has("--allow-seeding"),
                acknowledged_ip_exposure: has("--ack-ip-exposure"),
                announce_peer: true,
                serve_dht: has("--serve-dht"),
                publish_pkarr: has("--publish-pkarr"),
                ..Default::default()
            };
            let bind_addr: SocketAddr = fv("--bind")
                .unwrap_or("0.0.0.0:0")
                .parse()
                .map_err(|e| e2(&e))?;
            let interval_secs: u64 = fv("--announce-interval-secs")
                .map(|s| s.parse().map_err(|e| e2(&e)))
                .transpose()?
                .unwrap_or(900);
            let max_cycles: Option<usize> = fv("--max-cycles")
                .map(|s| s.parse().map_err(|e| e2(&e)))
                .transpose()?;
            let max_duration = fv("--duration-secs")
                .map(|s| {
                    s.parse::<u64>()
                        .map(Duration::from_secs)
                        .map_err(|e| e2(&e))
                })
                .transpose()?;
            let loop_cfg = SeedLoopConfig {
                dht_bind_addr: bind_addr,
                dht_bootstrap: parse_csv_addrs::<SocketAddr>(fv("--dht-bootstrap"))?,
                node_policy: np,
                seeding_policy: sp,
                announce_interval: Duration::from_secs(interval_secs),
                max_cycles,
                max_duration,
                worker_script: fv("--worker-script").map(PathBuf::from),
                torrent_dir: fv("--torrent-dir").map(PathBuf::from),
                ..Default::default()
            };
            let reps = run_seeding_loop(&reg, &loop_cfg).map_err(ep)?;
            println!("{}", serde_json::to_string_pretty(&reps).unwrap());
        }
        (Some("seed"), Some("add")) => {
            let (desc, vd) = (ld(arg()?)?, PathBuf::from(rf("--verified-dir")?));
            let rp = PathBuf::from(rf("--registry")?);
            let port = rf("--port")?.parse().map_err(|e| e2(&e))?;
            let np = NodePrivacyPolicy {
                allow_seeding: has("--allow-seeding"),
                ..Default::default()
            };
            let mut reg = SeedingRegistry::load(&rp).map_err(ep)?;
            let ack = has("--ack-ip-exposure");
            let en = reg.add_bundle(&desc, &vd, port, ack, &np).map_err(ep)?;
            reg.save(&rp).map_err(ep)?;
            let (b, pt) = (&en.bundle_merkle_blake3, en.bt_listen_port);
            println!("SEEDING: {b} port={pt}");
        }
        (Some("seed"), Some("remove")) => {
            let (id, rp) = (arg()?, PathBuf::from(rf("--registry")?));
            let sr = fv("--store-root").map(PathBuf::from);
            let mut reg = SeedingRegistry::load(&rp).map_err(ep)?;
            let pg = has("--purge");
            reg.remove_bundle(id, pg, sr.as_deref()).map_err(ep)?;
            reg.save(&rp).map_err(ep)?;
            println!("REMOVED: {id}");
        }
        (Some("seed"), Some("list")) => {
            let reg = SeedingRegistry::load(&PathBuf::from(rf("--registry")?)).map_err(ep)?;
            println!("{}", serde_json::to_string_pretty(&reg).unwrap());
        }
        (Some("seed"), Some("serve")) => {
            eprintln!("ck-p2p seed serve: loopback-only test HTTP Range server (127.0.0.1); do not use as a production mirror");
            let (d, nm) = (PathBuf::from(arg()?), rf("--info-name")?);
            let s =
                LocalRangeMirrorServer::start_bundle_dir(&d, nm, MirrorFault::Ok).map_err(ep)?;
            println!("SERVING: {}", s.base_url());
            match fv("--duration-secs") {
                Some(v) => thread::sleep(Duration::from_secs(v.parse().map_err(|e| e2(&e))?)),
                None => loop {
                    thread::sleep(Duration::from_secs(3600));
                },
            }
        }
        _ => return Err((2, "unrecognized subcommand".into())),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_locator_rejects_rfc2606_and_rfc6761_hosts() {
        for bad in [
            "example.com",
            "example.net",
            "example.org",
            "example.edu",
            "example",
            "invalid",
            "localhost",
            "test",
            "mirror.example.org",
            "cdn.example.edu",
            "mirror.example",
            "node.invalid",
            "sub.localhost",
            "unit.test",
        ] {
            assert!(
                is_rfc2606_placeholder_host(bad),
                "expected placeholder rejection for {bad}"
            );
            let url = format!("https://{bad}/ck/");
            assert!(
                validate_locator_url(&url, false).is_err(),
                "expected validate_locator_url to reject {url}"
            );
            assert!(
                validate_locator_url(&url, true).is_ok(),
                "expected allow_placeholder=true to accept {url}"
            );
        }
        assert!(!is_rfc2606_placeholder_host("mirror-a.interop-nodes.org"));
        assert!(validate_locator_url("https://mirror-a.interop-nodes.org/ck/", false).is_ok());
    }
}
