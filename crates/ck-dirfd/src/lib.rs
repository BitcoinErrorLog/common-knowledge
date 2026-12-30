// SPDX-License-Identifier: Apache-2.0

//! Descriptor-anchored POSIX filesystem operations (`openat`, `mkdirat`, `renameat`, `unlinkat`,
//! `fstat`, `fstatat`, `fsync`) isolating all unsafe `libc` FFI so downstream crates remain
//! `#![forbid(unsafe_code)]` while eliminating parent-directory and leaf symlink TOCTOU races.

#![deny(unsafe_code)]

use std::ffi::{CStr, CString};
use std::fs::File;
use std::io;
use std::path::Path;

fn invalid_component_err() -> io::Error {
    #[cfg(unix)]
    {
        io::Error::from_raw_os_error(libc::EINVAL)
    }
    #[cfg(not(unix))]
    {
        io::Error::new(io::ErrorKind::InvalidInput, "invalid single path component")
    }
}

fn validate_single_component_bytes(bytes: &[u8]) -> io::Result<()> {
    if bytes.is_empty()
        || bytes == b"."
        || bytes == b".."
        || bytes.contains(&b'/')
        || bytes.contains(&0)
    {
        return Err(invalid_component_err());
    }
    Ok(())
}

pub fn append_cstr_suffix(base: &CStr, suffix: &str) -> io::Result<CString> {
    validate_single_component_bytes(base.to_bytes())?;
    let sbytes = suffix.as_bytes();
    if sbytes.is_empty() || sbytes.contains(&b'/') || sbytes.contains(&0) {
        return Err(invalid_component_err());
    }
    let mut bytes = Vec::with_capacity(base.to_bytes().len() + sbytes.len());
    bytes.extend_from_slice(base.to_bytes());
    bytes.extend_from_slice(sbytes);
    validate_single_component_bytes(&bytes)?;
    CString::new(bytes).map_err(|_| invalid_component_err())
}

#[cfg(unix)]
#[allow(unsafe_code)]
mod unix_impl {
    use std::ffi::{CStr, CString, OsStr};
    use std::fs::File;
    use std::io::{self, Read as _, Write as _};
    use std::mem::MaybeUninit;
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::fs::PermissionsExt as _;
    use std::path::{Component, Path};

    use super::{invalid_component_err, validate_single_component_bytes};

    pub struct VerifiedDir {
        fd: OwnedFd,
    }

    fn cstr_from_os(os: &OsStr) -> io::Result<CString> {
        let bytes = os.as_bytes();
        validate_single_component_bytes(bytes)?;
        CString::new(bytes).map_err(|_| invalid_component_err())
    }

    fn open_dir_path(path: &CStr) -> io::Result<OwnedFd> {
        // SAFETY: `path` is a valid NUL-terminated C string; flags do not require a mode arg.
        let fd = unsafe {
            libc::open(
                path.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a freshly opened valid descriptor owned exclusively by this call.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn open_dir_at(dir: &OwnedFd, seg: &CStr) -> io::Result<OwnedFd> {
        // SAFETY: `dir` is an open directory fd and `seg` is a NUL-terminated single segment.
        let fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                seg.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOTDIR) {
                if let Ok(Some(st)) = fstatat_nofollow(dir, seg) {
                    if (st.st_mode & libc::S_IFMT) == libc::S_IFLNK {
                        return Err(io::Error::from_raw_os_error(libc::ELOOP));
                    }
                }
            }
            return Err(err);
        }
        // SAFETY: `fd` is a freshly opened valid descriptor owned exclusively by this call.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn fstat_fd(fd: libc::c_int) -> io::Result<libc::stat> {
        let mut st = MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `st` points to writable `libc::stat` storage and `fd` is an open descriptor.
        let rc = unsafe { libc::fstat(fd, st.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fstat` succeeded and initialized `st`.
        Ok(unsafe { st.assume_init() })
    }

    fn fstatat_nofollow(dir: &OwnedFd, name: &CStr) -> io::Result<Option<libc::stat>> {
        let mut st = MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `dir` is open, `name` is NUL-terminated, and `st` is writable.
        let rc = unsafe {
            libc::fstatat(
                dir.as_raw_fd(),
                name.as_ptr(),
                st.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::NotFound {
                return Ok(None);
            }
            return Err(err);
        }
        // SAFETY: `fstatat` succeeded and initialized `st`.
        Ok(Some(unsafe { st.assume_init() }))
    }

    fn check_regular_mode(mode: libc::mode_t) -> io::Result<()> {
        if (mode & libc::S_IFMT) == libc::S_IFLNK {
            return Err(io::Error::from_raw_os_error(libc::ELOOP));
        }
        if (mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "target is not a regular file",
            ));
        }
        Ok(())
    }

    fn clear_nonblock(fd: libc::c_int) -> io::Result<()> {
        // SAFETY: `fd` is a valid open descriptor owned by the caller.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        if (flags & libc::O_NONBLOCK) != 0 {
            // SAFETY: clearing `O_NONBLOCK` on an open regular file descriptor is safe.
            let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK) };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    fn parse_rel_segs(rel: &Path) -> io::Result<Vec<CString>> {
        let raw = rel.as_os_str().as_bytes();
        if raw.contains(&0) || raw.starts_with(b"/") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid relative directory path",
            ));
        }
        let mut segs = Vec::new();
        for comp in rel.components() {
            match comp {
                Component::CurDir => {}
                Component::Normal(s) => segs.push(cstr_from_os(s)?),
                Component::RootDir | Component::ParentDir | Component::Prefix(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "non-normal component in relative path",
                    ));
                }
            }
        }
        Ok(segs)
    }

    fn walk_from(mut cur: OwnedFd, segs: &[CString], create_missing: bool) -> io::Result<OwnedFd> {
        for seg in segs {
            match open_dir_at(&cur, seg) {
                Ok(next) => cur = next,
                Err(e) if create_missing && e.kind() == io::ErrorKind::NotFound => {
                    // SAFETY: `cur` is open and `seg` is a NUL-terminated single segment.
                    let rc = unsafe { libc::mkdirat(cur.as_raw_fd(), seg.as_ptr(), 0o700) };
                    if rc != 0 {
                        let me = io::Error::last_os_error();
                        if me.raw_os_error() != Some(libc::EEXIST) {
                            return Err(me);
                        }
                    }
                    cur = open_dir_at(&cur, seg)?;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(cur)
    }

    impl VerifiedDir {
        pub fn open_ancestors_nofollow(dir: &Path, create_missing: bool) -> io::Result<Self> {
            let raw = dir.as_os_str().as_bytes();
            if raw.is_empty() || raw.contains(&0) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "empty or NUL path",
                ));
            }
            let mut is_abs = false;
            let mut segs: Vec<CString> = Vec::new();
            for comp in dir.components() {
                match comp {
                    Component::RootDir => is_abs = true,
                    Component::CurDir => {}
                    Component::ParentDir | Component::Prefix(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "parent traversal disallowed",
                        ));
                    }
                    Component::Normal(s) => segs.push(cstr_from_os(s)?),
                }
            }
            #[cfg(target_os = "macos")]
            if is_abs {
                if let Some(first) = segs.first() {
                    if matches!(first.as_bytes(), b"tmp" | b"var" | b"etc") {
                        segs.insert(0, CString::new("private").unwrap());
                    }
                }
            }
            let anchor = if is_abs {
                open_dir_path(c"/")?
            } else {
                open_dir_path(c".")?
            };
            let fd = walk_from(anchor, &segs, create_missing)?;
            Ok(Self { fd })
        }

        pub fn open_parent_and_name(
            path: &Path,
            create_missing: bool,
        ) -> io::Result<(Self, CString)> {
            let raw = path.as_os_str().as_bytes();
            if raw.is_empty() || raw.contains(&0) || raw.ends_with(b"/") {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid file path",
                ));
            }
            let mut comps = path.components();
            let Some(Component::Normal(leaf)) = comps.next_back() else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "missing regular leaf filename",
                ));
            };
            let name = cstr_from_os(leaf)?;
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let dir = Self::open_ancestors_nofollow(parent, create_missing)?;
            Ok((dir, name))
        }

        pub fn dev_ino(&self) -> io::Result<(u64, u64)> {
            let st = fstat_fd(self.fd.as_raw_fd())?;
            if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "descriptor is not a directory",
                ));
            }
            Ok((st.st_dev as u64, st.st_ino as u64))
        }

        pub fn open_read_nofollow(&self, name: &CStr) -> io::Result<File> {
            validate_single_component_bytes(name.to_bytes())?;
            // SAFETY: `self.fd` is an open directory fd and `name` is a validated single segment.
            let fd = unsafe {
                libc::openat(
                    self.fd.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `fd` is a freshly opened valid descriptor owned exclusively by `file`.
            let file = unsafe { File::from_raw_fd(fd) };
            let st = fstat_fd(file.as_raw_fd())?;
            check_regular_mode(st.st_mode)?;
            clear_nonblock(file.as_raw_fd())?;
            Ok(file)
        }

        pub fn ensure_subdir_nofollow(&self, rel: &Path) -> io::Result<Self> {
            let segs = parse_rel_segs(rel)?;
            let dup = self.fd.try_clone()?;
            let fd = walk_from(dup, &segs, true)?;
            Ok(Self { fd })
        }

        pub fn open_subdir_nofollow(&self, rel: &Path) -> io::Result<Self> {
            let segs = parse_rel_segs(rel)?;
            let dup = self.fd.try_clone()?;
            let fd = walk_from(dup, &segs, false)?;
            Ok(Self { fd })
        }

        pub fn open_or_create_file_rw_nofollow(&self, name: &CStr) -> io::Result<File> {
            validate_single_component_bytes(name.to_bytes())?;
            // SAFETY: `self.fd` is open, `name` is a validated single segment, mode promoted to `c_uint`.
            let fd = unsafe {
                libc::openat(
                    self.fd.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDWR
                        | libc::O_CREAT
                        | libc::O_NOFOLLOW
                        | libc::O_NONBLOCK
                        | libc::O_CLOEXEC,
                    0o600 as libc::c_uint,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `fd` is a freshly opened valid descriptor owned exclusively by `file`.
            let file = unsafe { File::from_raw_fd(fd) };
            let st = fstat_fd(file.as_raw_fd())?;
            check_regular_mode(st.st_mode)?;
            clear_nonblock(file.as_raw_fd())?;
            Ok(file)
        }

        pub fn create_new_file_write_nofollow(&self, name: &CStr) -> io::Result<File> {
            validate_single_component_bytes(name.to_bytes())?;
            // SAFETY: `self.fd` is open, `name` is a validated single segment, mode promoted to `c_uint`.
            let fd = unsafe {
                libc::openat(
                    self.fd.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_NOFOLLOW
                        | libc::O_NONBLOCK
                        | libc::O_CLOEXEC,
                    0o600 as libc::c_uint,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `fd` is a freshly opened valid descriptor owned exclusively by `file`.
            let file = unsafe { File::from_raw_fd(fd) };
            let st = fstat_fd(file.as_raw_fd())?;
            check_regular_mode(st.st_mode)?;
            clear_nonblock(file.as_raw_fd())?;
            Ok(file)
        }

        pub fn rename_at(
            &self,
            from_name: &CStr,
            target_dir: &Self,
            to_name: &CStr,
        ) -> io::Result<()> {
            validate_single_component_bytes(from_name.to_bytes())?;
            validate_single_component_bytes(to_name.to_bytes())?;
            // SAFETY: both directory descriptors are open and both names are validated NUL-terminated single segments.
            let rc = unsafe {
                libc::renameat(
                    self.fd.as_raw_fd(),
                    from_name.as_ptr(),
                    target_dir.fd.as_raw_fd(),
                    to_name.as_ptr(),
                )
            };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn unlink_file_at(&self, name: &CStr) -> io::Result<()> {
            validate_single_component_bytes(name.to_bytes())?;
            // SAFETY: `self.fd` is open and `name` is a validated NUL-terminated single segment.
            let rc = unsafe { libc::unlinkat(self.fd.as_raw_fd(), name.as_ptr(), 0) };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn is_dir_nofollow(&self, name: &CStr) -> io::Result<bool> {
            validate_single_component_bytes(name.to_bytes())?;
            let Some(st) = fstatat_nofollow(&self.fd, name)? else {
                return Ok(false);
            };
            match st.st_mode & libc::S_IFMT {
                libc::S_IFDIR => Ok(true),
                libc::S_IFLNK => Err(io::Error::from_raw_os_error(libc::ELOOP)),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "target is not a directory",
                )),
            }
        }

        pub fn is_regular_nofollow(&self, name: &CStr) -> io::Result<bool> {
            validate_single_component_bytes(name.to_bytes())?;
            let Some(st) = fstatat_nofollow(&self.fd, name)? else {
                return Ok(false);
            };
            check_regular_mode(st.st_mode)?;
            Ok(true)
        }

        pub fn read_file_bounded_nofollow(
            &self,
            name: &CStr,
            max_bytes: u64,
        ) -> io::Result<Vec<u8>> {
            validate_single_component_bytes(name.to_bytes())?;
            let file = self.open_read_nofollow(name)?;
            let md = file.metadata()?;
            if md.len() > max_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "file exceeds byte cap",
                ));
            }
            let mut buf = Vec::with_capacity((md.len() as usize).min(65_536));
            file.take(max_bytes.saturating_add(1))
                .read_to_end(&mut buf)?;
            if buf.len() as u64 > max_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "file exceeds byte cap",
                ));
            }
            Ok(buf)
        }

        pub fn read_file_bounded_nofollow_optional(
            &self,
            name: &CStr,
            max_bytes: u64,
        ) -> io::Result<Option<Vec<u8>>> {
            validate_single_component_bytes(name.to_bytes())?;
            match self.read_file_bounded_nofollow(name, max_bytes) {
                Ok(b) => Ok(Some(b)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e),
            }
        }

        pub fn read_relative_file_bounded(
            &self,
            rel: &Path,
            max_bytes: u64,
        ) -> io::Result<Vec<u8>> {
            let raw = rel.as_os_str().as_bytes();
            if raw.is_empty() || raw.contains(&0) || raw.starts_with(b"/") || raw.ends_with(b"/") {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid relative file path",
                ));
            }
            let mut segs: Vec<CString> = Vec::new();
            for comp in rel.components() {
                match comp {
                    Component::Normal(s) => segs.push(cstr_from_os(s)?),
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "non-normal component in relative path",
                        ));
                    }
                }
            }
            let leaf = segs.pop().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "missing relative leaf")
            })?;
            if segs.is_empty() {
                return self.read_file_bounded_nofollow(&leaf, max_bytes);
            }
            let mut cur = open_dir_at(&self.fd, &segs[0])?;
            for seg in &segs[1..] {
                cur = open_dir_at(&cur, seg)?;
            }
            let sub = Self { fd: cur };
            sub.read_file_bounded_nofollow(&leaf, max_bytes)
        }

        pub fn open_lock_nofollow(&self, name: &CStr) -> io::Result<File> {
            validate_single_component_bytes(name.to_bytes())?;
            // SAFETY: `self.fd` is open, `name` is a validated single segment, mode promoted to `c_uint`.
            let fd = unsafe {
                libc::openat(
                    self.fd.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    0o600 as libc::c_uint,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `fd` is a freshly opened valid descriptor owned exclusively by `file`.
            let file = unsafe { File::from_raw_fd(fd) };
            let st = fstat_fd(file.as_raw_fd())?;
            check_regular_mode(st.st_mode)?;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
            Ok(file)
        }

        pub fn sync_dir(&self) -> io::Result<()> {
            // SAFETY: `self.fd` is a valid open directory descriptor.
            let rc = unsafe { libc::fsync(self.fd.as_raw_fd()) };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn atomic_write_synced(
            &self,
            target_name: &CStr,
            tmp_name: &CStr,
            bytes: &[u8],
        ) -> io::Result<()> {
            validate_single_component_bytes(target_name.to_bytes())?;
            validate_single_component_bytes(tmp_name.to_bytes())?;
            if target_name == tmp_name {
                return Err(invalid_component_err());
            }
            if let Some(st) = fstatat_nofollow(&self.fd, target_name)? {
                check_regular_mode(st.st_mode)?;
            }
            // SAFETY: `self.fd` is open, `tmp_name` is NUL-terminated, mode promoted to `c_uint`.
            let fd = unsafe {
                libc::openat(
                    self.fd.as_raw_fd(),
                    tmp_name.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_NOFOLLOW
                        | libc::O_CLOEXEC,
                    0o600 as libc::c_uint,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `fd` is a freshly opened valid descriptor owned exclusively by `file`.
            let mut file = unsafe { File::from_raw_fd(fd) };
            let res = (|| -> io::Result<()> {
                file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
                file.write_all(bytes)?;
                file.sync_all()?;
                drop(file);
                if let Some(st) = fstatat_nofollow(&self.fd, target_name)? {
                    check_regular_mode(st.st_mode)?;
                }
                // SAFETY: `self.fd` is open and both names are valid NUL-terminated C strings.
                let rc = unsafe {
                    libc::renameat(
                        self.fd.as_raw_fd(),
                        tmp_name.as_ptr(),
                        self.fd.as_raw_fd(),
                        target_name.as_ptr(),
                    )
                };
                if rc != 0 {
                    return Err(io::Error::last_os_error());
                }
                self.sync_dir()
            })();
            if res.is_err() {
                // SAFETY: best-effort cleanup of temp entry relative to verified `self.fd`.
                unsafe {
                    libc::unlinkat(self.fd.as_raw_fd(), tmp_name.as_ptr(), 0);
                }
            }
            res
        }
    }
}

#[cfg(not(unix))]
mod non_unix_impl {
    use std::ffi::{CStr, CString};
    use std::fs::File;
    use std::io;
    use std::path::Path;

    pub struct VerifiedDir(());

    fn unsupported<T>() -> io::Result<T> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "descriptor-anchored safe fs requires Unix openat/renameat",
        ))
    }

    impl VerifiedDir {
        pub fn open_ancestors_nofollow(_dir: &Path, _create_missing: bool) -> io::Result<Self> {
            unsupported()
        }
        pub fn open_parent_and_name(
            _path: &Path,
            _create_missing: bool,
        ) -> io::Result<(Self, CString)> {
            unsupported()
        }
        pub fn dev_ino(&self) -> io::Result<(u64, u64)> {
            unsupported()
        }
        pub fn open_read_nofollow(&self, _name: &CStr) -> io::Result<File> {
            unsupported()
        }
        pub fn ensure_subdir_nofollow(&self, _rel: &Path) -> io::Result<Self> {
            unsupported()
        }
        pub fn open_subdir_nofollow(&self, _rel: &Path) -> io::Result<Self> {
            unsupported()
        }
        pub fn open_or_create_file_rw_nofollow(&self, _name: &CStr) -> io::Result<File> {
            unsupported()
        }
        pub fn create_new_file_write_nofollow(&self, _name: &CStr) -> io::Result<File> {
            unsupported()
        }
        pub fn rename_at(
            &self,
            _from_name: &CStr,
            _target_dir: &Self,
            _to_name: &CStr,
        ) -> io::Result<()> {
            unsupported()
        }
        pub fn unlink_file_at(&self, _name: &CStr) -> io::Result<()> {
            unsupported()
        }
        pub fn is_dir_nofollow(&self, _name: &CStr) -> io::Result<bool> {
            unsupported()
        }
        pub fn is_regular_nofollow(&self, _name: &CStr) -> io::Result<bool> {
            unsupported()
        }
        pub fn read_file_bounded_nofollow(
            &self,
            _name: &CStr,
            _max_bytes: u64,
        ) -> io::Result<Vec<u8>> {
            unsupported()
        }
        pub fn read_file_bounded_nofollow_optional(
            &self,
            _name: &CStr,
            _max_bytes: u64,
        ) -> io::Result<Option<Vec<u8>>> {
            unsupported()
        }
        pub fn read_relative_file_bounded(
            &self,
            _rel: &Path,
            _max_bytes: u64,
        ) -> io::Result<Vec<u8>> {
            unsupported()
        }
        pub fn open_lock_nofollow(&self, _name: &CStr) -> io::Result<File> {
            unsupported()
        }
        pub fn sync_dir(&self) -> io::Result<()> {
            unsupported()
        }
        pub fn atomic_write_synced(
            &self,
            _target_name: &CStr,
            _tmp_name: &CStr,
            _bytes: &[u8],
        ) -> io::Result<()> {
            unsupported()
        }
    }
}

#[cfg(not(unix))]
pub use non_unix_impl::VerifiedDir;
#[cfg(unix)]
pub use unix_impl::VerifiedDir;

pub fn open_parent_and_name(
    path: &Path,
    create_missing: bool,
) -> io::Result<(VerifiedDir, CString)> {
    VerifiedDir::open_parent_and_name(path, create_missing)
}
pub fn open_read_nofollow(path: &Path) -> io::Result<File> {
    let (dir, name) = VerifiedDir::open_parent_and_name(path, false)?;
    dir.open_read_nofollow(&name)
}
pub fn open_regular_nofollow(path: &Path) -> io::Result<(File, u64)> {
    let file = open_read_nofollow(path)?;
    let len = file.metadata()?.len();
    Ok((file, len))
}
pub fn cstr_single_component(name: &str) -> io::Result<CString> {
    validate_single_component_bytes(name.as_bytes())?;
    CString::new(name).map_err(|_| invalid_component_err())
}
pub fn is_policy_error(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::InvalidData | io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
    ) {
        return true;
    }
    #[cfg(unix)]
    if matches!(
        err.raw_os_error(),
        Some(libc::ELOOP | libc::ENOTDIR | libc::EINVAL)
    ) {
        return true;
    }
    false
}
