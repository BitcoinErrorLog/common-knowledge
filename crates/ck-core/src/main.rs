// SPDX-License-Identifier: Apache-2.0
//! Ring 1 Rust CLI entrypoint for `ck-core` (`spdx-check`, `p2p`, `seed`, `fsm`) with `--json`.
#![forbid(unsafe_code)]
use ck_core::jcs::{canonicalize_jcs, parse_strict_ijson, JsonValue as JV};
use ck_core::spdx::{evaluate_spdx, LicenseCategory};
use std::process::{Command, ExitCode};
use std::{env, path::PathBuf};

fn kv(k: &str, v: &str) -> (String, JV) {
    (k.into(), JV::String(v.into()))
}
fn err(cmd: &str, rc: u8, msg: &str, j: bool) -> ExitCode {
    emit(cmd, rc, None, msg, j)
}
fn emit(cmd: &str, rc: u8, res: Option<JV>, msg: &str, j: bool) -> ExitCode {
    if j {
        let c = match rc {
            2 => "validation_error",
            3 => "usage_error",
            4 => "runtime_error",
            _ => "error",
        };
        let r_val = if rc == 0 {
            res.unwrap_or_else(|| JV::Object(vec![]))
        } else {
            JV::Null
        };
        let e_val = if rc == 0 {
            JV::Null
        } else {
            JV::Object(vec![kv("code", c), kv("message", msg)])
        };
        let ev = JV::Object(vec![
            kv("schema_version", "ck-cli-output-v1"),
            ("ok".into(), JV::Bool(rc == 0)),
            kv("command", cmd),
            ("exit_code".into(), JV::Uint(u64::from(rc))),
            ("result".into(), r_val),
            ("error".into(), e_val),
        ]);
        if let Ok(b) = canonicalize_jcs(&ev) {
            if let Ok(s) = String::from_utf8(b) {
                println!("{s}");
            }
        }
    } else if rc == 0 {
        println!("{msg}");
    } else {
        eprintln!("{msg}");
    }
    ExitCode::from(rc)
}
fn main() -> ExitCode {
    let (mut j, mut args, mut pass, mut skip) = (false, Vec::new(), false, false);
    for a in env::args().skip(1) {
        if skip {
            skip = false;
            args.push(a);
        } else if !pass && a == "--json" {
            j = true;
        } else {
            if !pass && a == "--" {
                pass = true;
            }
            if !pass && a == "--eval-cmd" {
                skip = true;
            }
            args.push(a);
        }
    }
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h") {
        let u = "ck-core [--json] <spdx-check|p2p|seed|fsm> [ARGS...]";
        let rv = Some(JV::Object(vec![kv("usage", u)]));
        return emit("help", 0, rv, &format!("Usage: {u}"), j);
    }
    match args[0].as_str() {
        "spdx-check" => run_spdx(&args[1..], j),
        "p2p" | "seed" => dispatch("ck-p2p", &args, j),
        "fsm" => dispatch("ck-fsm", &args, j),
        o => err(o, 3, &format!("ERROR: unrecognized subcommand '{o}'"), j),
    }
}
fn dispatch(bin: &str, args: &[String], j: bool) -> ExitCode {
    let nm = format!("{bin}{}", if cfg!(windows) { ".exe" } else { "" });
    let dir = env::current_exe()
        .ok()
        .and_then(|x| x.parent().map(|d| d.join(&nm)));
    let cand = dir
        .filter(|x| x.is_file())
        .unwrap_or_else(|| PathBuf::from(&nm));
    let ex_err = |e| format!("ERROR: exec '{}' ({e})", cand.display());
    if !j {
        return match Command::new(&cand).args(args).status() {
            Ok(st) => ExitCode::from(u8::try_from(st.code().unwrap_or(1)).unwrap_or(1)),
            Err(e) => err(&args[0], 4, &ex_err(e), false),
        };
    }
    let out = match Command::new(&cand).args(args).output() {
        Ok(o) => o,
        Err(e) => return err(&args[0], 4, &ex_err(e), true),
    };
    let raw = out.status.code().unwrap_or(4);
    let rc = match raw {
        0 | 2 | 3 | 4 => u8::try_from(raw).unwrap_or(4),
        127 => 4,
        _ => 2,
    };
    let so = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    let se = String::from_utf8_lossy(&out.stderr).trim().to_owned();
    if rc == 0 {
        let pj = parse_strict_ijson(so.as_bytes())
            .ok()
            .filter(|v| v.as_object().is_some());
        let rv = Some(pj.unwrap_or_else(|| JV::Object(vec![kv("output", &so)])));
        return emit(&args[0], 0, rv, &so, true);
    }
    let msg = if !se.is_empty() {
        se
    } else if !so.is_empty() {
        so
    } else {
        format!("{bin} exit {raw}")
    };
    err(&args[0], rc, &msg, true)
}
fn run_spdx(args: &[String], j: bool) -> ExitCode {
    if args.is_empty() {
        return err(
            "spdx-check",
            3,
            "ERROR: expected 'spdx-check <EXPRESSION>'",
            j,
        );
    }
    let (expr, mut cat, mut prov, mut i) = (&args[0], "third_party_code", None, 1);
    while i < args.len() {
        match args[i].as_str() {
            "--category" if i + 1 < args.len() => {
                cat = &args[i + 1];
                i += 2;
            }
            "--provenance" | "--pd-provenance" if i + 1 < args.len() => {
                prov = Some(args[i + 1].as_str());
                i += 2;
            }
            o => return err("spdx-check", 3, &format!("ERROR: bad argument '{o}'"), j),
        }
    }
    let c = match LicenseCategory::from_name(cat) {
        Ok(c) => c,
        Err(e) => return err("spdx-check", 3, &format!("REJECTED: {e}"), j),
    };
    match evaluate_spdx(expr, c, prov) {
        Ok(ch) => {
            let mut fs = vec![
                kv("status", "OK"),
                kv("category", cat),
                kv("expression", expr),
                kv("chosen_branch", &ch),
            ];
            if let Some(p) = prov {
                fs.push(kv("public_domain_provenance", p));
            }
            emit(
                "spdx-check",
                0,
                Some(JV::Object(fs)),
                &format!("OK: {ch}"),
                j,
            )
        }
        Err(e) => err("spdx-check", 2, &format!("REJECTED: {e}"), j),
    }
}
