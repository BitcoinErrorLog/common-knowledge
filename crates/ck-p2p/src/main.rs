// SPDX-License-Identifier: Apache-2.0

//! CLI entrypoint for `ck p2p` and `ck seed` subcommands.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;
use std::{env, fs, thread};

use ck_p2p::{bep52::*, descriptor::verify_metadata_descriptor_bytes, https_range::*, seeding::*};

fn main() -> ExitCode {
    let a: Vec<String> = env::args().skip(1).collect();
    if a.is_empty() || matches!(a[0].as_str(), "--help" | "-h") {
        println!("Usage: ck-p2p <p2p|seed> <subcommand> [ARGS]");
        return ExitCode::SUCCESS;
    }
    if let Err((c, m)) = run(&a) {
        eprintln!("ERROR: {m}");
        return ExitCode::from(c);
    }
    ExitCode::SUCCESS
}

fn run(a: &[String]) -> Result<(), (u8, String)> {
    let r = a.get(2..).unwrap_or(&[]);
    let fv = |k: &str| r.windows(2).find(|w| w[0] == k).map(|w| w[1].as_str());
    let rf = |k: &str| fv(k).ok_or_else(|| (2, format!("missing {k}")));
    let arg = || a.get(2).map(String::as_str).ok_or((2, "arg".into()));
    let has = |k: &str| r.iter().any(|x| x == k);
    let e2 = |e: &dyn std::fmt::Display| (2, e.to_string());
    let ep = |e: ck_p2p::P2pError| (e.exit_code(), e.to_string());
    let rd = |p: &str| fs::read(p).map_err(|e| e2(&e));
    let ld = |p: &str| -> Result<TorrentBundleDescriptor, (u8, String)> {
        serde_json::from_slice(&rd(p)?).map_err(|e| e2(&e))
    };
    match (a.first().map(String::as_str), a.get(1).map(String::as_str)) {
        (Some("p2p" | "seed"), None | Some("--help" | "-h")) => println!("Usage: ck-p2p"),
        (Some("p2p"), Some("pack")) => {
            let pl = fv("--piece-length")
                .map(|s| s.parse().map_err(|e| e2(&e)))
                .transpose()?;
            let mut ms = Vec::new();
            if let Some(u) = fv("--mirror") {
                ms.push(HttpsMirrorDescriptor {
                    base_url: u.into(),
                    bep19_webseed: true,
                    supports_range: true,
                });
            }
            let u = "https://mirror.example.org/ck/b.torrent";
            let p = pack_directory(&PathBuf::from(arg()?), pl, u, ms).map_err(ep)?;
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
            let p = parse_and_verify_v2_torrent(&rd(arg()?)?, fv("--btih"), None).map_err(ep)?;
            println!("OK: btih_v2={} files={}", p.btih_v2, p.files.len());
        }
        (Some("p2p"), Some("verify-descriptor")) => {
            let auth = HashSet::from([rf("--authorized-publisher")?]);
            let ap = has("--allow-private-mirror");
            let v = verify_metadata_descriptor_bytes(&rd(arg()?)?, &auth, ap).map_err(ep)?;
            println!("OK: {} records={}", v.project_slug, v.records.len());
        }
        (Some("p2p"), Some("fetch")) => {
            let (desc, store) = (ld(arg()?)?, PathBuf::from(rf("--store")?));
            let tb = fv("--torrent").map(rd).transpose()?;
            let cfg = MirrorFetchConfig {
                allow_private_mirror: has("--allow-private-mirror"),
                ..Default::default()
            };
            let cli = HttpMirrorClient::new();
            let d = fetch_verified_bundle(&desc, tb.as_deref(), &store, &cfg, &cli).map_err(ep)?;
            println!("VERIFIED: {}", d.display());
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
