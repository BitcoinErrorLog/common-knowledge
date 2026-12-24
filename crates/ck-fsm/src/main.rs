// SPDX-License-Identifier: Apache-2.0

//! CLI entrypoint for `ck fsm`.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::{env, fs, io, process::ExitCode};

use ck_fsm::rwe::*;

fn main() -> ExitCode {
    let a: Vec<String> = env::args().skip(1).collect();
    if a.is_empty() || matches!(a[0].as_str(), "--help" | "-h") {
        println!("Usage: ck-fsm fsm <validate-state|seal|open|check-grant|init-grant-state|revoke-grant|authorize-req>");
        return ExitCode::SUCCESS;
    }
    if let Err(m) = run(&a) {
        eprintln!("ERROR: {m}");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

fn es(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn rf<'a>(r: &'a [String], k: &str) -> Result<&'a str, String> {
    let h = r.windows(2).find(|w| w[0] == k).map(|w| w[1].as_str());
    h.ok_or_else(|| format!("missing {k}"))
}
fn vf(r: &[String], k: &str, fk: &str) -> Result<String, String> {
    match rf(r, fk) {
        Ok(p) => Ok(fs::read_to_string(p).map_err(es)?.trim().into()),
        Err(_) => rf(r, k).map(str::to_owned),
    }
}
fn load_key(r: &[String], path: &str) -> Result<zeroize::Zeroizing<[u8; 32]>, String> {
    if r.iter().any(|x| x == "--secret-hex") {
        return Err("--secret-hex forbidden".into());
    }
    let raw = zeroize::Zeroizing::new(match rf(r, "--secret-file").ok() {
        Some("-") => io::read_to_string(io::stdin()).map_err(es)?,
        Some(p) => fs::read_to_string(p).map_err(es)?,
        None => env::var("CK_IDENTITY_SECRET_HEX").map_err(|_| "secret")?,
    });
    let dec = zeroize::Zeroizing::new(hex::decode(raw.trim()).map_err(es)?);
    let sec = zeroize::Zeroizing::new(<[u8; 32]>::try_from(dec.as_slice()).map_err(|_| "32B")?);
    let sc = ["/priv/common-knowledge/v1/"];
    let b = ScopedEncryptionKeyBundle::from_identity_secret(&sec, &sc).map_err(es)?;
    Ok(zeroize::Zeroizing::new(
        b.derive_for_path(path).map_err(es)?,
    ))
}
fn run(a: &[String]) -> Result<(), String> {
    let r = if a.len() >= 2 { &a[2..] } else { &[] };
    let sf = || rf(r, "--state-file").map(Path::new);
    match (a.first().map(String::as_str), a.get(1).map(String::as_str)) {
        (Some("fsm"), None | Some("--help" | "-h")) => println!("ck-fsm fsm"),
        (Some("fsm"), Some("validate-state")) => {
            let raw = fs::read(a.get(2).ok_or("file")?).map_err(es)?;
            match rf(r, "--kind").unwrap_or("fsm_state") {
                "fsm_state" => {
                    let s: PrivateFsmState = serde_json::from_slice(&raw).map_err(es)?;
                    s.validate().map_err(es)?;
                }
                k @ ("node_policy" | "sponsor_allowances") => {
                    validate_private_record_json(k, &raw).map_err(es)?;
                }
                o => return Err(format!("kind '{o}'")),
            }
            println!("OK");
        }
        (Some("fsm"), Some("seal")) => {
            if r.iter().any(|x| x == "--counter") {
                return Err("--counter forbidden".into());
            }
            let inp = fs::read(a.get(2).ok_or("input")?).map_err(es)?;
            let (out, ow, path) = (rf(r, "--out")?, rf(r, "--owner")?, rf(r, "--path")?);
            let st_c = NonceCounterStore(PathBuf::from(rf(r, "--counter-file")?));
            let (key, out_p) = (load_key(r, path)?, Path::new(out));
            let (dir, name) =
                ck_dirfd::VerifiedDir::open_parent_and_name(out_p, true).map_err(es)?;
            let _lk = acquire_dir_lock(&dir, &name).map_err(es)?;
            let old = match dir
                .read_file_bounded_nofollow_optional(&name, MAX_STATE_FILE_BYTES)
                .map_err(es)?
            {
                Some(raw) => {
                    let pt = open_private_binary(&key, ow, path, &raw).map_err(es)?;
                    serde_json::from_slice::<PrivateFsmState>(&pt).ok()
                }
                None => None,
            };
            let is_st = old.is_some() || path.starts_with("/priv/common-knowledge/v1/state/");
            let parsed = serde_json::from_slice::<PrivateFsmState>(&inp);
            let (wire, next) = if is_st || parsed.is_ok() {
                let mut st = parsed.map_err(es)?;
                st.validate().map_err(es)?;
                if let Some(o) = old {
                    o.validate().map_err(es)?;
                    let fk = o.fsm_state != "FORKED"
                        || (st.fsm_state == "FORKED" && st.fork_target_uri == o.fork_target_uri);
                    let m1 =
                        st.project_uri == o.project_uri && st.experiment_uri == o.experiment_uri;
                    let m2 = st.state_seq > o.state_seq
                        && (!o.hard_violation_locked || st.hard_violation_locked);
                    if !(m1 && m2 && fk) {
                        return Err("sealed rollback".into());
                    }
                    st.nonce_write_counter = st.nonce_write_counter.max(o.nonce_write_counter);
                }
                let w = seal_fsm_state_persisted(&key, ow, path, &mut st, &st_c).map_err(es)?;
                (w, st.nonce_write_counter)
            } else {
                let n = st_c.advance(ow, path, 0).map_err(es)?;
                let (w, _) = seal_private_binary(&key, ow, path, &inp, n - 1).map_err(es)?;
                (w, n)
            };
            atomic_write_in_dir(&dir, &name, &wire).map_err(es)?;
            println!("SEALED: {} next={next}", wire.len());
        }
        (Some("fsm"), Some("open")) => {
            let (ow, path) = (rf(r, "--owner")?, rf(r, "--path")?);
            let wire = fs::read(a.get(2).ok_or("file")?).map_err(es)?;
            let k = load_key(r, path)?;
            let pt = open_private_binary(&k, ow, path, &wire).map_err(es)?;
            println!("{}", String::from_utf8_lossy(&pt));
        }
        (Some("fsm"), Some("check-grant")) => {
            let caps = rf(r, "--caps").unwrap_or(STANDARD_5_SCOPE_GRANT);
            let cid = rf(r, "--client-id").unwrap_or("common-knowledge.app");
            let s5 = r.iter().any(|x| x == "--strict-5-scope");
            let rep = validate_rwe_grant_profile(caps, cid, s5).map_err(es)?;
            println!("OK: {} {}", rep.hpke_wire_bytes, rep.headroom_bytes);
        }
        (Some("fsm"), Some("init-grant-state")) => {
            GrantAuthRuntime::with_state_file(sf()?, true, |_| Ok(())).map_err(es)?;
            println!("OK");
        }
        (Some("fsm"), Some("revoke-grant")) => {
            let jti = rf(r, "--jti")?;
            if jti.is_empty() {
                return Err("empty jti".into());
            }
            let rv = |rt: &mut GrantAuthRuntime| rt.revoke_grant(jti);
            GrantAuthRuntime::with_state_file(sf()?, true, rv).map_err(es)?;
            println!("REVOKED: {jti}");
        }
        (Some("fsm"), Some("authorize-req")) => {
            let now: u64 = rf(r, "--now")?.parse().map_err(|_| "now")?;
            let (m, ow, p) = (rf(r, "--method")?, rf(r, "--owner")?, rf(r, "--path")?);
            if let Ok(br) = vf(r, "--bearer", "--bearer-file") {
                let f = |rt: &mut GrantAuthRuntime| rt.authorize_request(&br, m, ow, p, now);
                GrantAuthRuntime::with_state_file(sf()?, false, f).map_err(es)?;
                println!("OK: {ow}");
            } else {
                let gr = vf(r, "--grant", "--grant-file")?;
                let (pop, aud) = (vf(r, "--pop", "--pop-file")?, rf(r, "--aud")?);
                let f = |rt: &mut GrantAuthRuntime| {
                    let s = rt.exchange_session(&gr, &pop, aud, now)?;
                    Ok((
                        s.owner_z32.clone(),
                        rt.authorize_request(&s.bearer_token, m, ow, p, now),
                    ))
                };
                let (who, auth) = GrantAuthRuntime::with_state_file(sf()?, false, f).map_err(es)?;
                auth.map_err(es)?;
                println!("OK: {who}");
            }
        }
        _ => return Err("unknown subcommand".into()),
    }
    Ok(())
}
