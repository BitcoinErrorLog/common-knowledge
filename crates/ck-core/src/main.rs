// SPDX-License-Identifier: Apache-2.0

//! Minimal Ring 1 Rust CLI for OL9 SPDX expression validation (`ck-core spdx-check`).

use std::env;
use std::process::ExitCode;

use ck_core::spdx::{evaluate_spdx, LicenseCategory};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        println!("Usage: ck-core spdx-check <EXPRESSION> [--category <first_party|third_party_code|dataset_and_base_weights>] [--provenance <CODE>]");
        return ExitCode::SUCCESS;
    }
    if args[0] != "spdx-check" || args.len() < 2 {
        eprintln!("ERROR: expected 'spdx-check <EXPRESSION>'");
        return ExitCode::from(2);
    }

    let expr = &args[1];
    let mut category_name = "third_party_code";
    let mut provenance: Option<&str> = None;
    let mut i = 2;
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
