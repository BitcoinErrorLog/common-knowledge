// SPDX-License-Identifier: Apache-2.0

//! Ring 1 Rust CLI entrypoint for `ck-core` (`spdx-check`, `p2p`, `seed`, `fsm`).

#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

use ck_core::spdx::{evaluate_spdx, LicenseCategory};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h") {
        println!("Usage: ck-core <spdx-check|p2p|seed|fsm> [ARGS...]");
        return ExitCode::SUCCESS;
    }
    match args[0].as_str() {
        "spdx-check" => run_spdx_check(&args[1..]),
        "p2p" | "seed" => dispatch_sibling_binary("ck-p2p", &args),
        "fsm" => dispatch_sibling_binary("ck-fsm", &args),
        other => {
            eprintln!("ERROR: unrecognized subcommand '{other}'");
            ExitCode::from(2)
        }
    }
}

fn dispatch_sibling_binary(bin: &str, args: &[String]) -> ExitCode {
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let name = format!("{bin}{ext}");
    let exe = env::current_exe().ok();
    let p = exe.and_then(|x| x.parent().map(|d| d.join(&name)));
    let cand = p
        .filter(|x| x.is_file())
        .unwrap_or_else(|| PathBuf::from(&name));
    match Command::new(&cand).args(args).status() {
        Ok(st) => ExitCode::from(u8::try_from(st.code().unwrap_or(1)).unwrap_or(1)),
        Err(err) => {
            eprintln!("ERROR: failed to execute '{}' ({err})", cand.display());
            ExitCode::from(2)
        }
    }
}

fn run_spdx_check(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("ERROR: expected 'spdx-check <EXPRESSION>'");
        return ExitCode::from(2);
    }

    let expr = &args[0];
    let mut category_name = "third_party_code";
    let mut provenance: Option<&str> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--category" if i + 1 < args.len() => {
                category_name = args[i + 1].as_str();
                i += 2;
            }
            "--provenance" | "--pd-provenance" if i + 1 < args.len() => {
                provenance = Some(args[i + 1].as_str());
                i += 2;
            }
            other => {
                eprintln!("ERROR: unrecognized or incomplete argument '{other}'");
                return ExitCode::from(2);
            }
        }
    }

    let category = match LicenseCategory::from_name(category_name) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("REJECTED: {err}");
            return ExitCode::from(2);
        }
    };

    match evaluate_spdx(expr, category, provenance) {
        Ok(chosen) => {
            println!("OK: {chosen}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("REJECTED: {err}");
            ExitCode::from(2)
        }
    }
}
