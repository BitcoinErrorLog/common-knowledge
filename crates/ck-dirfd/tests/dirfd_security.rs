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
