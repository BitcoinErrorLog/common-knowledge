// SPDX-License-Identifier: Apache-2.0

//! Adversarial descriptor-anchored symlink, parent-swap, and byte-cap tests for `crates/ck-dirfd`.

#[cfg(unix)]
#[test]
fn dirfd_rejects_leaf_and_parent_symlinks_and_isolates_parent_swap() {
    use std::ffi::CString;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::Path;

    use ck_dirfd::{append_cstr_suffix, VerifiedDir};

    let base = std::env::temp_dir().join(format!("ck-dirfd-sec-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let real_dir = base.join("active");
    let moved_dir = base.join("moved_orig");
    let attacker_dir = base.join("attacker");
    fs::create_dir_all(&real_dir).unwrap();
    fs::create_dir_all(&attacker_dir).unwrap();
    fs::write(attacker_dir.join("state.json"), b"attacker-decoy").unwrap();

    // 1. Acquire VerifiedDir pinned to `real_dir` inode, then swap pathname `active` to a symlink pointing at `attacker`.
    let target = real_dir.join("state.json");
    let (vdir, name) = VerifiedDir::open_parent_and_name(&target, false).unwrap();
    let orig_id = vdir.dev_ino().unwrap();
    fs::rename(&real_dir, &moved_dir).unwrap();
    symlink(&attacker_dir, &real_dir).unwrap();

    // Writing through `vdir` lands ONLY in `moved_dir` (original verified inode), NEVER inside `attacker_dir`!
    let tmp = append_cstr_suffix(&name, ".t1.tmp").unwrap();
    vdir.atomic_write_synced(&name, &tmp, b"trusted-payload")
        .unwrap();
    assert_eq!(vdir.dev_ino().unwrap(), orig_id);
    assert_eq!(
        fs::read(moved_dir.join("state.json")).unwrap(),
        b"trusted-payload"
    );
    assert_eq!(
        fs::read(attacker_dir.join("state.json")).unwrap(),
        b"attacker-decoy"
    );

    // 2. Fresh path traversal through symlinked parent `active/state.json` MUST fail closed!
    assert!(VerifiedDir::open_parent_and_name(&target, false).is_err());
    assert!(VerifiedDir::open_parent_and_name(&target, true).is_err());

    // 3. Leaf symlink at target MUST be rejected on read, lock, and atomic_write_synced.
    let leaf_sym = moved_dir.join("leaf.json");
    symlink(attacker_dir.join("state.json"), &leaf_sym).unwrap();
    let leaf_name = CString::new("leaf.json").unwrap();
    let leaf_tmp = CString::new("leaf.json.t2.tmp").unwrap();
    assert!(vdir.open_read_nofollow(&leaf_name).is_err());
    assert!(vdir
        .read_file_bounded_nofollow_optional(&leaf_name, 1024)
        .is_err());
    assert!(vdir.open_lock_nofollow(&leaf_name).is_err());
    assert!(vdir
        .atomic_write_synced(&leaf_name, &leaf_tmp, b"x")
        .is_err());
    assert_eq!(
        fs::read(attacker_dir.join("state.json")).unwrap(),
        b"attacker-decoy"
    );

    // 4. Relative subdirectory read enforces byte cap and rejects symlinks + parent traversal.
    let sub = moved_dir.join("model");
    fs::create_dir_all(&sub).unwrap();
    fs::write(sub.join("w.bin"), b"0123456789").unwrap();
    assert_eq!(
        vdir.read_relative_file_bounded(Path::new("model/w.bin"), 10)
            .unwrap(),
        b"0123456789"
    );
    assert!(vdir
        .read_relative_file_bounded(Path::new("model/w.bin"), 9)
        .is_err());
    assert!(vdir
        .read_relative_file_bounded(Path::new("../attacker/state.json"), 1024)
        .is_err());
    symlink(&attacker_dir, moved_dir.join("sym_sub")).unwrap();
    assert!(vdir
        .read_relative_file_bounded(Path::new("sym_sub/state.json"), 1024)
        .is_err());

    let _ = fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn dirfd_rejects_non_single_component_names_and_bad_suffixes() {
    use std::ffi::CString;
    use std::fs;
    use std::io::ErrorKind;

    use ck_dirfd::{append_cstr_suffix, is_policy_error, VerifiedDir};

    let base = std::env::temp_dir().join(format!("ck-dirfd-comp-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let inner = base.join("inner");
    let sub = inner.join("sub");
    fs::create_dir_all(&sub).unwrap();
    fs::write(base.join("escape"), b"outside").unwrap();
    fs::write(sub.join("file"), b"nested").unwrap();

    let vdir = VerifiedDir::open_ancestors_nofollow(&inner, false).unwrap();
    let valid_tmp = CString::new("valid.tmp").unwrap();
    let valid_target = CString::new("valid.json").unwrap();

    for bad in [
        "/etc/passwd",
        "../escape",
        "..",
        ".",
        "",
        "sub/file",
        "a/b",
        "/abs",
    ] {
        let cname = CString::new(bad).unwrap();
        let e1 = vdir.open_read_nofollow(&cname).unwrap_err();
        let e2 = vdir.read_file_bounded_nofollow(&cname, 1024).unwrap_err();
        let e3 = vdir
            .read_file_bounded_nofollow_optional(&cname, 1024)
            .unwrap_err();
        let e4 = vdir.open_lock_nofollow(&cname).unwrap_err();
        let e5 = vdir
            .atomic_write_synced(&cname, &valid_tmp, b"x")
            .unwrap_err();
        let e6 = vdir
            .atomic_write_synced(&valid_target, &cname, b"x")
            .unwrap_err();
        let e7 = append_cstr_suffix(&cname, ".lock").unwrap_err();
        for e in [&e1, &e2, &e3, &e4, &e5, &e6, &e7] {
            assert_eq!(e.kind(), ErrorKind::InvalidInput, "bad name {bad:?}: {e:?}");
            assert!(is_policy_error(e), "expected policy error for {bad:?}");
        }
    }

    // Target == tmp is rejected to avoid self-rename / self-unlink hazards.
    let eq_err = vdir
        .atomic_write_synced(&valid_target, &valid_target, b"x")
        .unwrap_err();
    assert_eq!(eq_err.kind(), ErrorKind::InvalidInput);
    assert!(is_policy_error(&eq_err));

    // Slash, NUL, or empty suffix in append_cstr_suffix must fail closed.
    for bad_suffix in ["", "/", "/evil", ".tmp/x", "a/b", "\0.tmp"] {
        let err = append_cstr_suffix(&valid_target, bad_suffix).unwrap_err();
        assert_eq!(
            err.kind(),
            ErrorKind::InvalidInput,
            "bad suffix {bad_suffix:?}: {err:?}"
        );
        assert!(is_policy_error(&err));
    }

    // Outside file and nested file were never overwritten or opened.
    assert_eq!(fs::read(base.join("escape")).unwrap(), b"outside");
    assert_eq!(fs::read(sub.join("file")).unwrap(), b"nested");

    let _ = fs::remove_dir_all(&base);
}
