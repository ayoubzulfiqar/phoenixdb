//! Small filesystem primitives shared by the storage files.
//!
//! Positional I/O (never moves a shared cursor, so it works through `&File`),
//! exclusive advisory locks, and directory `fsync` for durable renames.

use crate::error::{Error, Result};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Reads exactly `buf.len()` bytes at `offset`.
pub(crate) fn read_at(file: &File, buf: &mut [u8], offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)?;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(Error::Io(std::io::ErrorKind::UnexpectedEof.into()));
            }
            done += n;
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)?;
    }
    Ok(())
}

/// Writes all of `buf` at `offset`.
pub(crate) fn write_at(file: &File, buf: &[u8], offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)?;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_write(&buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(Error::Io(std::io::ErrorKind::WriteZero.into()));
            }
            done += n;
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = file;
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(buf)?;
    }
    Ok(())
}

/// Takes an exclusive advisory lock on `file` for as long as it stays open;
/// the OS releases it when the file is closed.
///
/// Two independent engines over one file each keep their own view of it and
/// overwrite each other's data, so a second opener must get a clean
/// [`Error::Busy`] instead. The lock covers other processes as well as a
/// second handle in this process. Filesystems that cannot lock at all (some
/// network mounts) are allowed through rather than made unusable.
pub(crate) fn lock_exclusive(file: &File, path: &Path) -> Result<()> {
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(std::fs::TryLockError::WouldBlock) => Err(Error::Busy(format!(
            "{} is already open by another handle or process",
            path.display()
        ))),
        Err(std::fs::TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Unsupported => {
            Ok(())
        }
        Err(std::fs::TryLockError::Error(e)) => Err(Error::Io(e)),
    }
}

/// Creates each missing directory and makes its name durable before use.
pub(crate) fn create_dir_all_durable(path: &Path) -> std::io::Result<()> {
    if path.as_os_str().is_empty() || path.is_dir() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        create_dir_all_durable(parent)?;
    }
    match std::fs::create_dir(path) {
        Ok(()) => try_sync_parent_dir(path),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && path.is_dir() => {
            try_sync_parent_dir(path)
        }
        Err(error) => Err(error),
    }
}

/// Makes a rename or file creation in `path`'s directory durable.
///
/// POSIX only guarantees that a directory entry survives power loss once the
/// directory itself is `fsync`ed. Best effort: some platforms (Windows, a few
/// Android filesystems) cannot open a directory for syncing, and the rename
/// is still atomic there.
pub(crate) fn sync_parent_dir(path: &Path) {
    let _ = try_sync_parent_dir(path);
}

/// Syncs the parent when directory syncing is supported by the platform.
pub(crate) fn try_sync_parent_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    if let Some(dir) = path.parent() {
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        File::open(dir)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// An exclusive lock on a name which does not change when data is replaced.
pub(crate) fn lock_path(path: &Path) -> Result<File> {
    let mut name = path.as_os_str().to_os_string();
    name.push(".lock");
    let lease = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(PathBuf::from(name))?;
    match lease.try_lock() {
        Ok(()) => Ok(lease),
        Err(std::fs::TryLockError::WouldBlock) => {
            Err(Error::Busy(format!("{} is already open", path.display())))
        }
        Err(std::fs::TryLockError::Error(error)) => Err(error.into()),
    }
}

/// A private staging directory on the same filesystem as the published path.
pub(crate) struct StagingDir(PathBuf);

impl StagingDir {
    pub(crate) fn beside(path: &Path) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        create_dir_all_durable(parent)?;
        loop {
            let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
            let private = parent.join(format!(
                ".phoenixdb-stage-{}-{sequence}",
                std::process::id()
            ));
            match std::fs::create_dir(&private) {
                Ok(()) => return Ok(Self(private)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
