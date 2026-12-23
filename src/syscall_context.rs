use std::{
    fs::{File, OpenOptions},
    io::{ErrorKind, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MAX_FILES: usize = 1024;

pub type Fd = i32;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ErrNo(u64);

impl ErrNo {
    // https://www.chromium.org/chromium-os/developer-library/reference/linux-constants/errnos/
    pub const ENOENT: Self = Self(2);
    pub const EINTR: Self = Self(4);
    pub const EIO: Self = Self(5);
    pub const EBADF: Self = Self(9);
    pub const EAGAIN: Self = Self(11);
    pub const ENOMEM: Self = Self(12);
    pub const EACCES: Self = Self(13);
    pub const EFAULT: Self = Self(14);
    pub const EEXIST: Self = Self(17);
    pub const ENOTDIR: Self = Self(20);
    pub const EISDIR: Self = Self(21);
    pub const EINVAL: Self = Self(22);
    pub const EMFILE: Self = Self(24);
    pub const ENOTTY: Self = Self(25);
    pub const ESPIPE: Self = Self(29);
    pub const EPIPE: Self = Self(32);
    pub const ENAMETOOLONG: Self = Self(36);
    pub const ENOSYS: Self = Self(38);
    pub const EOPNOTSUPP: Self = Self(95);

    pub const fn to_syscall_ret(self) -> u64 {
        self.0.wrapping_neg()
    }
}

impl From<ErrorKind> for ErrNo {
    fn from(value: ErrorKind) -> Self {
        match value {
            ErrorKind::NotFound => Self::ENOENT,
            ErrorKind::Interrupted => Self::EINTR,
            ErrorKind::WouldBlock => Self::EAGAIN,
            ErrorKind::PermissionDenied => Self::EACCES,
            ErrorKind::AlreadyExists => Self::EEXIST,
            ErrorKind::NotADirectory => Self::ENOTDIR,
            ErrorKind::IsADirectory => Self::EISDIR,
            ErrorKind::InvalidInput => Self::EINVAL,
            ErrorKind::NotSeekable => Self::ESPIPE,
            ErrorKind::BrokenPipe => Self::EPIPE,
            ErrorKind::InvalidFilename => Self::ENAMETOOLONG,
            ErrorKind::Unsupported => Self::ENOSYS,
            _ => Self::EIO,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FileMode {
    ReadOnly,
    WriteOnly,
    ReadWrite,
}

impl FileMode {
    pub const fn can_read(self) -> bool {
        matches!(self, Self::ReadOnly | Self::ReadWrite)
    }

    pub const fn can_write(self) -> bool {
        matches!(self, Self::WriteOnly | Self::ReadWrite)
    }
}

#[derive(Debug)]
enum GuestFile {
    StdIn,
    StdOut,
    StdErr,
    File {
        file: File,
        mode: FileMode,
        path: PathBuf,
    },
}

#[derive(Debug)]
pub struct SyscallContext {
    files: Box<[Option<GuestFile>]>,
}

impl Default for SyscallContext {
    fn default() -> Self {
        const {
            assert!(MAX_FILES >= 3);
        }

        let mut files = (0..MAX_FILES).map(|_| None).collect::<Box<_>>();
        files[0] = Some(GuestFile::StdIn);
        files[1] = Some(GuestFile::StdOut);
        files[2] = Some(GuestFile::StdErr);

        Self { files }
    }
}

impl SyscallContext {
    pub fn new() -> Self {
        Self::default()
    }

    fn get_file(&self, fd: Fd) -> Result<&GuestFile, ErrNo> {
        let idx = usize::try_from(fd).map_err(|_| ErrNo::EBADF)?;

        self.files
            .get(idx)
            .and_then(Option::as_ref)
            .ok_or(ErrNo::EBADF)
    }

    fn get_file_mut(&mut self, fd: Fd) -> Result<&mut GuestFile, ErrNo> {
        let idx = usize::try_from(fd).map_err(|_| ErrNo::EBADF)?;

        self.files
            .get_mut(idx)
            .and_then(Option::as_mut)
            .ok_or(ErrNo::EBADF)
    }

    pub fn open(
        &mut self,
        path: impl AsRef<Path>,
        options: OpenOptions,
        mode: FileMode,
    ) -> Result<Fd, ErrNo> {
        let idx = self
            .files
            .iter()
            .position(Option::is_none)
            .ok_or(ErrNo::EMFILE)?;
        let fd = Fd::try_from(idx).map_err(|_| ErrNo::EMFILE)?;
        let path = path.as_ref();

        let file = options.open(path).map_err(|e| e.kind())?;
        let path = std::path::absolute(path).map_err(|e| e.kind())?;
        self.files[idx] = Some(GuestFile::File { file, mode, path });

        Ok(fd)
    }

    pub fn close(&mut self, fd: Fd) -> Result<(), ErrNo> {
        let idx = usize::try_from(fd).map_err(|_| ErrNo::EBADF)?;
        self.files
            .get_mut(idx)
            .and_then(Option::take)
            .ok_or(ErrNo::EBADF)?;

        Ok(())
    }

    pub fn read(&mut self, fd: Fd, buffer: &mut [u8]) -> Result<u64, ErrNo> {
        match self.get_file_mut(fd)? {
            GuestFile::StdIn => {
                if buffer.is_empty() {
                    Ok(0)
                } else {
                    let mut stdin = std::io::stdin();
                    let res = stdin.read(buffer).map_err(|e| e.kind())?;

                    Ok(res as _)
                }
            }
            GuestFile::StdOut => Err(ErrNo::EBADF),
            GuestFile::StdErr => Err(ErrNo::EBADF),
            GuestFile::File { file, mode, .. } if mode.can_read() => {
                let res = file.read(buffer).map_err(|e| e.kind())?;

                Ok(res as _)
            }
            _ => Err(ErrNo::EBADF),
        }
    }

    pub fn write(&mut self, fd: Fd, buffer: &[u8]) -> Result<u64, ErrNo> {
        match self.get_file_mut(fd)? {
            GuestFile::StdIn => Err(ErrNo::EBADF),
            GuestFile::StdOut => {
                let mut stdout = std::io::stdout().lock();
                let res = stdout.write(buffer).map_err(|e| e.kind())?;
                stdout.flush().map_err(|e| e.kind())?;

                Ok(res as _)
            }
            GuestFile::StdErr => {
                let mut stderr = std::io::stderr();
                let res = stderr.write(buffer).map_err(|e| e.kind())?;

                Ok(res as _)
            }
            GuestFile::File { file, mode, .. } if mode.can_write() => {
                let res = file.write(buffer).map_err(|e| e.kind())?;

                Ok(res as _)
            }
            _ => Err(ErrNo::EBADF),
        }
    }

    pub fn seek(&mut self, fd: Fd, pos: SeekFrom) -> Result<u64, ErrNo> {
        match self.get_file_mut(fd)? {
            GuestFile::StdIn | GuestFile::StdOut | GuestFile::StdErr => Err(ErrNo::ESPIPE),
            GuestFile::File { file, .. } => {
                let res = file.seek(pos).map_err(|e| e.kind())?;

                Ok(res)
            }
        }
    }

    pub fn is_readable(&self, fd: Fd) -> bool {
        match self.get_file(fd) {
            Ok(GuestFile::StdIn) => true,
            Ok(GuestFile::StdOut) | Ok(GuestFile::StdErr) => false,
            Ok(GuestFile::File { mode, .. }) => mode.can_read(),
            Err(_) => false,
        }
    }

    pub fn is_writable(&self, fd: Fd) -> bool {
        match self.get_file(fd) {
            Ok(GuestFile::StdIn) => false,
            Ok(GuestFile::StdOut) | Ok(GuestFile::StdErr) => true,
            Ok(GuestFile::File { mode, .. }) => mode.can_write(),
            Err(_) => false,
        }
    }

    pub fn is_open(&self, fd: Fd) -> bool {
        self.get_file(fd).is_ok()
    }

    pub fn dir_path(&self, fd: Fd) -> Result<&Path, ErrNo> {
        match self.get_file(fd)? {
            GuestFile::StdIn | GuestFile::StdOut | GuestFile::StdErr => Err(ErrNo::ENOTDIR),
            GuestFile::File { file, path, .. } => {
                let is_dir = file.metadata().map(|m| m.is_dir()).map_err(|e| e.kind())?;

                if is_dir {
                    Ok(path)
                } else {
                    Err(ErrNo::ENOTDIR)
                }
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use tempfile::tempdir;

    fn ro_opts() -> OpenOptions {
        let mut o = OpenOptions::new();
        o.read(true);

        o
    }

    fn wo_opts() -> OpenOptions {
        let mut o = OpenOptions::new();
        o.write(true);

        o
    }

    fn rw_create_opts() -> OpenOptions {
        let mut o = OpenOptions::new();
        o.read(true).write(true).create(true);

        o
    }

    #[test]
    fn errno_syscall_ret_and_error_kind_mapping() {
        assert_eq!(ErrNo::ENOENT.to_syscall_ret(), (-2i64).cast_unsigned());
        assert_eq!(ErrNo::EBADF.to_syscall_ret(), (-9i64).cast_unsigned());
        assert_eq!(ErrNo::EINVAL.to_syscall_ret(), (-22i64).cast_unsigned());
        assert_eq!(ErrNo::ENOSYS.to_syscall_ret(), (-38i64).cast_unsigned());

        assert_eq!(ErrNo::from(ErrorKind::NotFound), ErrNo::ENOENT);
        assert_eq!(ErrNo::from(ErrorKind::Interrupted), ErrNo::EINTR);
        assert_eq!(ErrNo::from(ErrorKind::WouldBlock), ErrNo::EAGAIN);
        assert_eq!(ErrNo::from(ErrorKind::PermissionDenied), ErrNo::EACCES);
        assert_eq!(ErrNo::from(ErrorKind::AlreadyExists), ErrNo::EEXIST);
        assert_eq!(ErrNo::from(ErrorKind::NotADirectory), ErrNo::ENOTDIR);
        assert_eq!(ErrNo::from(ErrorKind::IsADirectory), ErrNo::EISDIR);
        assert_eq!(ErrNo::from(ErrorKind::InvalidInput), ErrNo::EINVAL);
        assert_eq!(ErrNo::from(ErrorKind::NotSeekable), ErrNo::ESPIPE);
        assert_eq!(ErrNo::from(ErrorKind::BrokenPipe), ErrNo::EPIPE);
        assert_eq!(ErrNo::from(ErrorKind::Unsupported), ErrNo::ENOSYS);
        assert_eq!(ErrNo::from(ErrorKind::Other), ErrNo::EIO);
    }

    #[test]
    fn file_mode_permissions() {
        assert!(FileMode::ReadOnly.can_read());
        assert!(!FileMode::ReadOnly.can_write());

        assert!(!FileMode::WriteOnly.can_read());
        assert!(FileMode::WriteOnly.can_write());

        assert!(FileMode::ReadWrite.can_read());
        assert!(FileMode::ReadWrite.can_write());
    }

    #[test]
    fn default_stdio_descriptors() {
        let mut ctx = SyscallContext::new();

        for fd in 0..=2 {
            assert!(ctx.is_open(fd));
            assert_eq!(ctx.seek(fd, SeekFrom::Start(0)), Err(ErrNo::ESPIPE));
            assert_eq!(ctx.dir_path(fd), Err(ErrNo::ENOTDIR));
        }

        assert!(ctx.is_readable(0));
        assert!(!ctx.is_writable(0));
        assert!(!ctx.is_readable(1));
        assert!(ctx.is_writable(1));
        assert!(!ctx.is_readable(2));
        assert!(ctx.is_writable(2));

        // Wrong direction on stdio -> EBADF
        let mut buf = [0u8; 4];
        assert_eq!(ctx.read(1, &mut buf), Err(ErrNo::EBADF));
        assert_eq!(ctx.read(2, &mut buf), Err(ErrNo::EBADF));
        assert_eq!(ctx.write(0, b"nope"), Err(ErrNo::EBADF));

        // Zero-length writes to stdout/stderr succeed without emitting output
        assert_eq!(ctx.write(1, &[]), Ok(0));
        assert_eq!(ctx.write(2, &[]), Ok(0));

        // Unopened, negative, and out-of-range FDs
        for bad in [-1, 3, MAX_FILES as Fd, Fd::MAX] {
            assert!(!ctx.is_open(bad));
            assert!(!ctx.is_readable(bad));
            assert!(!ctx.is_writable(bad));
        }
    }

    #[test]
    fn open_flags_creat_excl_trunc_append() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("flags.txt");
        let mut ctx = SyscallContext::new();

        // Missing file without create -> ENOENT, and must not leak FD slot 3
        assert_eq!(
            ctx.open(&path, ro_opts(), FileMode::ReadOnly),
            Err(ErrNo::ENOENT)
        );
        assert!(!ctx.is_open(3));

        // create_new succeeds and allocates FD 3
        let mut excl = OpenOptions::new();
        excl.read(true).write(true).create_new(true);
        let fd = ctx.open(&path, excl, FileMode::ReadWrite).unwrap();
        assert_eq!(fd, 3);
        assert_eq!(ctx.write(fd, b"hello"), Ok(5));
        ctx.close(fd).unwrap();

        // Second create_new on existing file -> EEXIST
        let mut excl2 = OpenOptions::new();
        excl2.write(true).create_new(true);
        assert_eq!(
            ctx.open(&path, excl2, FileMode::WriteOnly),
            Err(ErrNo::EEXIST)
        );

        // Append always writes at EOF even after seeking to 0
        let mut append = OpenOptions::new();
        append.write(true).append(true);
        let fd = ctx.open(&path, append, FileMode::WriteOnly).unwrap();
        assert_eq!(ctx.seek(fd, SeekFrom::Start(0)), Ok(0));
        assert_eq!(ctx.write(fd, b" world"), Ok(6));
        ctx.close(fd).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"hello world");

        // Truncate empties existing content
        let mut trunc = OpenOptions::new();
        trunc.write(true).truncate(true);
        let fd = ctx.open(&path, trunc, FileMode::WriteOnly).unwrap();
        ctx.close(fd).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"");
    }

    #[test]
    fn file_mode_enforces_ebadf() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("mode.txt");
        std::fs::write(&path, b"seed").unwrap();
        let mut ctx = SyscallContext::new();

        let ro = ctx.open(&path, ro_opts(), FileMode::ReadOnly).unwrap();
        assert!(ctx.is_readable(ro));
        assert!(!ctx.is_writable(ro));
        assert_eq!(ctx.write(ro, b"x"), Err(ErrNo::EBADF));
        let mut buf = [0u8; 4];
        assert_eq!(ctx.read(ro, &mut buf), Ok(4));
        assert_eq!(&buf, b"seed");

        let wo = ctx.open(&path, wo_opts(), FileMode::WriteOnly).unwrap();
        assert!(!ctx.is_readable(wo));
        assert!(ctx.is_writable(wo));
        assert_eq!(ctx.read(wo, &mut buf), Err(ErrNo::EBADF));
        assert_eq!(ctx.write(wo, b"ABCD"), Ok(4));

        // ReadWrite allows both
        let rw = ctx
            .open(&path, rw_create_opts(), FileMode::ReadWrite)
            .unwrap();
        assert!(ctx.is_readable(rw));
        assert!(ctx.is_writable(rw));
        assert_eq!(ctx.read(rw, &mut buf), Ok(4));
        assert_eq!(&buf, b"ABCD");
        assert_eq!(ctx.seek(rw, SeekFrom::Start(0)), Ok(0));
        assert_eq!(ctx.write(rw, b"WXYZ"), Ok(4));
        assert_eq!(ctx.seek(rw, SeekFrom::Start(0)), Ok(0));
        assert_eq!(ctx.read(rw, &mut buf), Ok(4));
        assert_eq!(&buf, b"WXYZ");
    }

    #[test]
    fn close_reuses_lowest_fd_and_rejects_invalid() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("reuse.txt");
        let mut ctx = SyscallContext::new();

        let f3 = ctx
            .open(&path, rw_create_opts(), FileMode::ReadWrite)
            .unwrap();
        let f4 = ctx.open(&path, ro_opts(), FileMode::ReadOnly).unwrap();
        let f5 = ctx.open(&path, ro_opts(), FileMode::ReadOnly).unwrap();
        assert_eq!((f3, f4, f5), (3, 4, 5));

        assert_eq!(ctx.close(f4), Ok(()));
        assert!(!ctx.is_open(f4));
        assert!(!ctx.is_readable(f4));
        assert!(!ctx.is_writable(f4));

        // Double close, negative, unopened, and out-of-range -> EBADF
        for bad in [f4, -1, 999, MAX_FILES as Fd] {
            assert_eq!(ctx.close(bad), Err(ErrNo::EBADF));
            assert_eq!(ctx.read(bad, &mut [0u8; 1]), Err(ErrNo::EBADF));
            assert_eq!(ctx.write(bad, b"x"), Err(ErrNo::EBADF));
            assert_eq!(ctx.seek(bad, SeekFrom::Start(0)), Err(ErrNo::EBADF));
        }

        // Reuses lowest freed slot (4, not 6)
        let reused = ctx.open(&path, ro_opts(), FileMode::ReadOnly).unwrap();
        assert_eq!(reused, 4);

        // Closing stdio FD 0 lets the next open reclaim slot 0
        assert_eq!(ctx.close(0), Ok(()));
        let reclaimed_zero = ctx.open(&path, ro_opts(), FileMode::ReadOnly).unwrap();
        assert_eq!(reclaimed_zero, 0);
    }

    #[test]
    fn fd_table_exhaustion_returns_emfile() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("full.txt");
        std::fs::write(&path, b"x").unwrap();

        let mut ctx = SyscallContext::new();
        // Fill remaining slots without opening 1021 real host FDs (avoids host RLIMIT_NOFILE)
        ctx.files[3..].fill_with(|| Some(GuestFile::StdOut));

        assert_eq!(
            ctx.open(&path, ro_opts(), FileMode::ReadOnly),
            Err(ErrNo::EMFILE)
        );

        ctx.close(500).unwrap();
        let fd = ctx.open(&path, ro_opts(), FileMode::ReadOnly).unwrap();
        assert_eq!(fd, 500);
    }

    #[test]
    fn seek_modes_and_negative_offset_rejection() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("seek.bin");
        std::fs::write(&path, b"0123456789").unwrap();
        let mut ctx = SyscallContext::new();

        let fd = ctx
            .open(&path, rw_create_opts(), FileMode::ReadWrite)
            .unwrap();

        assert_eq!(ctx.seek(fd, SeekFrom::Start(4)), Ok(4));
        assert_eq!(ctx.seek(fd, SeekFrom::Current(3)), Ok(7));
        assert_eq!(ctx.seek(fd, SeekFrom::Current(-2)), Ok(5));
        assert_eq!(ctx.seek(fd, SeekFrom::End(-3)), Ok(7));
        assert_eq!(ctx.seek(fd, SeekFrom::End(5)), Ok(15)); // past EOF is valid

        // Negative resulting offset -> EINVAL, cursor stays unchanged at 15
        assert_eq!(ctx.seek(fd, SeekFrom::Current(-100)), Err(ErrNo::EINVAL));
        assert_eq!(ctx.seek(fd, SeekFrom::End(-100)), Err(ErrNo::EINVAL));
        assert_eq!(ctx.seek(fd, SeekFrom::Current(0)), Ok(15));
    }

    #[test]
    fn dir_path_resolution_and_errors() {
        let dir = tempdir().unwrap();
        let sub_dir = dir.path().join("sub");
        std::fs::create_dir(&sub_dir).unwrap();
        let reg_file = dir.path().join("regular.txt");
        std::fs::write(&reg_file, b"data").unwrap();

        let mut ctx = SyscallContext::new();

        // Directory FD returns its absolute path
        let dir_fd = ctx.open(&sub_dir, ro_opts(), FileMode::ReadOnly).unwrap();
        let expected_dir = std::path::absolute(&sub_dir).unwrap();
        assert_eq!(ctx.dir_path(dir_fd), Ok(expected_dir.as_path()));

        // Relative directory path is stored as an absolute path
        let dot_fd = ctx.open(".", ro_opts(), FileMode::ReadOnly).unwrap();
        assert!(ctx.dir_path(dot_fd).unwrap().is_absolute());

        // Regular file FD -> ENOTDIR
        let file_fd = ctx.open(&reg_file, ro_opts(), FileMode::ReadOnly).unwrap();
        assert_eq!(ctx.dir_path(file_fd), Err(ErrNo::ENOTDIR));

        // Closed, negative, unopened, and out-of-range FDs -> EBADF
        ctx.close(dir_fd).unwrap();
        for bad in [dir_fd, -1, 999, MAX_FILES as Fd] {
            assert_eq!(ctx.dir_path(bad), Err(ErrNo::EBADF));
        }
    }

    #[test]
    fn errno_enametoolong_and_zero_len_stdin() {
        assert_eq!(
            ErrNo::ENAMETOOLONG.to_syscall_ret(),
            (-36i64).cast_unsigned()
        );
        assert_eq!(ErrNo::from(ErrorKind::InvalidFilename), ErrNo::ENAMETOOLONG);

        let mut ctx = SyscallContext::new();
        // Zero-length read on stdin must return Ok(0) immediately without blocking
        assert_eq!(ctx.read(0, &mut []), Ok(0));
        // Still rejects invalid / non-readable FDs even for length 0
        assert_eq!(ctx.read(1, &mut []), Err(ErrNo::EBADF));
        assert_eq!(ctx.read(-1, &mut []), Err(ErrNo::EBADF));
    }

    #[test]
    fn directory_read_empty_path_and_seek_overflow() {
        let dir = tempdir().unwrap();
        let reg = dir.path().join("f.txt");
        std::fs::write(&reg, b"abc").unwrap();
        let mut ctx = SyscallContext::new();

        // Empty path -> ENOENT (matches Linux open(2))
        assert_eq!(
            ctx.open("", ro_opts(), FileMode::ReadOnly),
            Err(ErrNo::ENOENT)
        );

        // Reading from a directory FD -> EISDIR
        let dir_fd = ctx.open(dir.path(), ro_opts(), FileMode::ReadOnly).unwrap();
        assert_eq!(ctx.read(dir_fd, &mut [0u8; 8]), Err(ErrNo::EISDIR));

        // Seeking past i64::MAX (off_t range) -> EINVAL
        let fd = ctx.open(&reg, ro_opts(), FileMode::ReadOnly).unwrap();
        assert_eq!(ctx.seek(fd, SeekFrom::Start(u64::MAX)), Err(ErrNo::EINVAL));
    }
}
