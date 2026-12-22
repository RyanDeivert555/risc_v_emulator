use std::{io::SeekFrom, path::PathBuf};

use crate::{
    data_memory::{AddrError, DataMemory, DataSize, Permissions, SignExtend},
    fpu::{FloatSize, Fpu},
    instruction_memory::{
        AluOp, AmoOp, CodeSegment, Condition, CsrOp, CsrSource, FetchError, Instruction,
        InstructionLoadError, InstructionMemory, InvalidCodeSegmentError, WordSize,
    },
    register_file::RegisterFile,
    syscall_context::{ErrNo, Fd, FileMode, SyscallContext},
};

const SYS_SCRATCH_SIZE: usize = 4096;
const PAGE_SIZE: u64 = 1 << 12;
const STACK_GUARD: u64 = PAGE_SIZE;
const MAX_FILENAME_LEN: usize = 4096;
const THREAD_ID: u64 = 1;
const ID: u64 = 1000;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct ReservationSet {
    addr: u64,
    size: DataSize,
}

#[derive(Debug)]
struct ProgramBreak {
    start: u64,
    current: u64,
    limit: u64,
}

#[derive(Debug)]
pub struct Cpu {
    instruction_memory: InstructionMemory,
    register_file: RegisterFile,
    fpu: Fpu,
    data_memory: DataMemory,
    reservation_set: Option<ReservationSet>,
    syscall_context: SyscallContext,
    brk: Option<ProgramBreak>,
    pc: u64,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CpuStepError {
    IllegalInstruction { pc: u64, instruction: Instruction },
    InstructionMemory(FetchError),
    DataMemory(AddrError),
    UnsupportedSyscall(u64),
}

impl std::fmt::Display for CpuStepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IllegalInstruction { pc, instruction } => {
                write!(f, "invalid instruction {:?} at pc 0x{:x}", instruction, pc)
            }
            Self::InstructionMemory(FetchError::OutOfRange { pc }) => {
                write!(f, "instruction out of range at pc 0x{:x}", pc)
            }
            Self::InstructionMemory(FetchError::Misaligned { pc }) => {
                write!(f, "misaligned instruction access at pc 0x{:x}", pc)
            }
            Self::DataMemory(AddrError::OutOfRange { addr }) => {
                write!(f, "memory out of range at address 0x{:x}", addr)
            }
            Self::DataMemory(AddrError::Misaligned { addr, proper_align }) => write!(
                f,
                "misaligned memory access at address 0x{:x} needs an alignment of {}",
                addr, proper_align
            ),
            Self::DataMemory(AddrError::PermissionDenied { addr }) => {
                write!(f, "access permission denied at address 0x{:x}", addr,)
            }
            Self::UnsupportedSyscall(sys) => write!(f, "unsupported or invalid syscall: {}", sys),
        }
    }
}

impl std::error::Error for CpuStepError {}

impl From<FetchError> for CpuStepError {
    fn from(value: FetchError) -> Self {
        Self::InstructionMemory(value)
    }
}

impl From<AddrError> for CpuStepError {
    fn from(value: AddrError) -> Self {
        Self::DataMemory(value)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ExecutionResult {
    Continue,
    Breakpoint,
    Exit(i32),
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum InvalidElfError {
    Truncated,
    InvalidMagic,
    UnsupportedClass(u8),
    UnsupportedEndianness(u8),
    UnsupportedVersion,
    UnsupportedAbi(u8),
    UnsupportedType(u16),
    UnsupportedArchitecture(u16),
    UnsupportedFlags(u32),
    DynamicInterpreterUnsupported,
    InvalidProgramHeaderTable,
    InvalidSegment,
    NoExecutableSegment,
    InvalidEntryPoint { pc: u64 },
    CodeSegment(InstructionLoadError),
}

impl From<InstructionLoadError> for InvalidElfError {
    fn from(err: InstructionLoadError) -> Self {
        Self::CodeSegment(err)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CpuCreationError {
    InteriorNullArg,
    RamMisalign,
    InvalidElf(InvalidElfError),
    InvalidFlatBinary(InstructionLoadError),
    OutOfRam { current: u64, required: u64 },
}

impl From<InvalidElfError> for CpuCreationError {
    fn from(value: InvalidElfError) -> Self {
        Self::InvalidElf(value)
    }
}

impl From<InvalidCodeSegmentError> for CpuCreationError {
    fn from(_: InvalidCodeSegmentError) -> Self {
        Self::InvalidElf(InvalidElfError::InvalidSegment)
    }
}

impl std::fmt::Display for CpuCreationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InteriorNullArg => write!(f, "command line args have an interior null"),
            Self::RamMisalign => write!(f, "ram size is not a multiple of 16"),
            Self::InvalidElf(reason) => write!(f, "invalid ELF file: {:?}", reason),
            Self::InvalidFlatBinary(reason) => write!(f, "invalid flat binary: {:?}", reason),
            Self::OutOfRam { current, required } => write!(
                f,
                "not enough ram, need {} bytes, have {}",
                required, current
            ),
        }
    }
}

impl std::error::Error for CpuCreationError {}

struct ProgramHeaderInfo {
    vaddr: u64,
    entry_size: u64,
    count: u64,
}

struct LoadedElf {
    im: InstructionMemory,
    dm: DataMemory,
    entry_pc: u64,
    max_vaddr: u64,
    phdr: Option<ProgramHeaderInfo>,
}

fn alu(lhs: u64, rhs: u64, op: AluOp, width: WordSize) -> u64 {
    use AluOp as Op;

    match (op, width) {
        (Op::Add, WordSize::Double) => lhs.wrapping_add(rhs),
        (Op::Add, WordSize::Single) => lhs.wrapping_add(rhs) as i32 as i64 as u64,
        (Op::Sub, WordSize::Double) => lhs.wrapping_sub(rhs),
        (Op::Sub, WordSize::Single) => lhs.wrapping_sub(rhs) as i32 as i64 as u64,
        (Op::Mul, WordSize::Double) => lhs.wrapping_mul(rhs),
        (Op::MulHigh, _) => {
            ((lhs.cast_signed() as i128).wrapping_mul(rhs.cast_signed() as i128) >> 64) as u64
        }
        (Op::MulHighSignedU, _) => {
            ((lhs.cast_signed() as i128).wrapping_mul(rhs as u128 as i128) >> 64) as u64
        }
        (Op::MulHighU, _) => ((lhs as u128).wrapping_mul(rhs as u128) >> 64) as u64,
        (Op::Div, WordSize::Double) => {
            if rhs == 0 {
                u64::MAX
            } else {
                lhs.cast_signed()
                    .wrapping_div(rhs.cast_signed())
                    .cast_unsigned()
            }
        }
        (Op::DivU, WordSize::Double) => lhs.checked_div(rhs).unwrap_or(u64::MAX),
        (Op::Rem, WordSize::Double) => {
            if rhs == 0 {
                lhs
            } else {
                lhs.cast_signed()
                    .wrapping_rem(rhs.cast_signed())
                    .cast_unsigned()
            }
        }
        (Op::RemU, WordSize::Double) => lhs.checked_rem(rhs).unwrap_or(lhs),
        (Op::Mul, WordSize::Single) => (lhs as u32).wrapping_mul(rhs as _) as i32 as i64 as u64,
        (Op::Div, WordSize::Single) => {
            let rhs = rhs as i32;

            if rhs == 0 {
                u64::MAX
            } else {
                (lhs as i32).wrapping_div(rhs) as i64 as u64
            }
        }
        (Op::DivU, WordSize::Single) => {
            let rhs = rhs as u32;

            if rhs == 0 {
                u64::MAX
            } else {
                (lhs as u32).wrapping_div(rhs) as i32 as i64 as u64
            }
        }
        (Op::Rem, WordSize::Single) => {
            let lhs = lhs as i32;
            let rhs = rhs as i32;

            if rhs == 0 {
                lhs as i64 as u64
            } else {
                lhs.wrapping_rem(rhs) as i64 as u64
            }
        }
        (Op::RemU, WordSize::Single) => {
            let lhs = lhs as u32;
            let rhs = rhs as u32;

            if rhs == 0 {
                lhs as i32 as i64 as u64
            } else {
                lhs.wrapping_rem(rhs) as i32 as i64 as u64
            }
        }
        (Op::Xor, _) => lhs ^ rhs,
        (Op::Or, _) => lhs | rhs,
        (Op::And, _) => lhs & rhs,
        (Op::Sll, WordSize::Double) => lhs.wrapping_shl(rhs as _),
        (Op::Sll, WordSize::Single) => (lhs as u32).wrapping_shl(rhs as _) as i32 as i64 as u64,
        (Op::Srl, WordSize::Double) => lhs.wrapping_shr(rhs as _),
        (Op::Srl, WordSize::Single) => (lhs as u32).wrapping_shr(rhs as _) as i32 as i64 as u64,
        (Op::Sra, WordSize::Double) => lhs.cast_signed().wrapping_shr(rhs as _).cast_unsigned(),
        (Op::Sra, WordSize::Single) => (lhs as i32).wrapping_shr(rhs as _) as i64 as u64,
        (Op::Slt, _) => u64::from(lhs.cast_signed() < rhs.cast_signed()),
        (Op::Sltu, _) => u64::from(lhs < rhs),
    }
}

fn read_c_string(dm: &DataMemory, addr: u64, max_len: usize) -> Result<String, ErrNo> {
    let mut bytes = Vec::new();

    for offset in 0..max_len {
        let ptr = addr.checked_add(offset as u64).ok_or(ErrNo::EFAULT)?;
        let byte = dm
            .read(ptr, DataSize::Byte, SignExtend::Zero)
            .map_err(|_| ErrNo::EFAULT)? as u8;

        if byte == 0 {
            return String::from_utf8(bytes).map_err(|_| ErrNo::EINVAL);
        }

        bytes.push(byte);
    }

    Err(ErrNo::ENAMETOOLONG)
}

fn read_iovecs(dm: &DataMemory, addr: u64, count: i32) -> Result<Vec<(u64, u64)>, ErrNo> {
    const UIO_MAXIOV: i32 = 1024;
    if !(0..=UIO_MAXIOV).contains(&count) {
        return Err(ErrNo::EINVAL);
    }
    let count = count as u64;

    let mut io_vecs = Vec::with_capacity(count as usize);
    let mut total_len = 0u64;

    for i in 0..count {
        let entry_addr = addr.checked_add(i * 16).ok_or(ErrNo::EFAULT)?;
        let io_base = dm
            .read(entry_addr, DataSize::DoubleWord, SignExtend::Zero)
            .map_err(|_| ErrNo::EFAULT)?;
        let len_addr = entry_addr.checked_add(8).ok_or(ErrNo::EFAULT)?;
        let io_len = dm
            .read(len_addr, DataSize::DoubleWord, SignExtend::Zero)
            .map_err(|_| ErrNo::EFAULT)?;

        total_len = total_len.checked_add(io_len).ok_or(ErrNo::EINVAL)?;
        if total_len > i64::MAX as u64 {
            return Err(ErrNo::EINVAL);
        }

        io_vecs.push((io_base, io_len));
    }

    Ok(io_vecs)
}

impl Cpu {
    fn build(
        code: InstructionMemory,
        pc: u64,
        data_memory: DataMemory,
        initial_sp: u64,
        brk: Option<ProgramBreak>,
    ) -> Self {
        let mut register_file = RegisterFile::new();
        register_file.write(RegisterFile::STACK_PTR, initial_sp);

        let fpu = Fpu::new();

        Self {
            instruction_memory: code,
            register_file,
            fpu,
            data_memory,
            reservation_set: None,
            syscall_context: SyscallContext::new(),
            brk,
            pc,
        }
    }

    #[allow(unused, reason = "only used for testing")]
    pub fn new(
        instructions: &[u32],
        pc: u64,
        virtual_address: u64,
        ram_size: u64,
    ) -> Result<Self, CpuCreationError> {
        let bytes = {
            let ptr = instructions.as_ptr().cast();
            let len = std::mem::size_of_val(instructions);

            // SAFETY: pointer is properly aligned with a correct length
            unsafe { std::slice::from_raw_parts(ptr, len) }
        };

        Self::from_bytes(bytes, pc, virtual_address, ram_size)
    }

    pub fn from_bytes(
        bytes: &[u8],
        pc: u64,
        virtual_address: u64,
        ram_size: u64,
    ) -> Result<Self, CpuCreationError> {
        if !ram_size.is_multiple_of(16) {
            return Err(CpuCreationError::RamMisalign);
        }

        let instruction_memory = InstructionMemory::from_bytes(bytes, virtual_address)
            .map_err(CpuCreationError::InvalidFlatBinary)?;
        let data_memory = DataMemory::new(ram_size);

        Ok(Self::build(
            instruction_memory,
            pc,
            data_memory,
            ram_size,
            None,
        ))
    }

    pub fn from_flat_binary(bytes: &[u8], ram_size: u64) -> Result<Self, CpuCreationError> {
        Self::from_bytes(bytes, 0, 0, ram_size)
    }

    fn load_elf(elf: &[u8], ram_size: u64) -> Result<LoadedElf, CpuCreationError> {
        if !ram_size.is_multiple_of(16) {
            return Err(CpuCreationError::RamMisalign);
        }

        const ET_EXEC: u16 = 2;
        const ET_DYN: u16 = 3;

        const PT_LOAD: u32 = 1;
        const PT_INTERP: u32 = 3;
        const PF_X: u32 = 0x1;

        const EF_RISCV_FLOAT_ABI_MASK: u32 = 0x0006;
        const EF_RISCV_FLOAT_ABI_QUAD: u32 = 0x0006;
        const EF_RISCV_RVE: u32 = 0x0008;
        const EF_RISCV_KNOWN_MASK: u32 = 0x001f;

        fn read_u16(bytes: &[u8], off: usize) -> Result<u16, InvalidElfError> {
            let end = off.checked_add(2).ok_or(InvalidElfError::Truncated)?;
            let s = bytes.get(off..end).ok_or(InvalidElfError::Truncated)?;

            Ok(u16::from_le_bytes([s[0], s[1]]))
        }

        fn read_u32(bytes: &[u8], off: usize) -> Result<u32, InvalidElfError> {
            let end = off.checked_add(4).ok_or(InvalidElfError::Truncated)?;
            let s = bytes.get(off..end).ok_or(InvalidElfError::Truncated)?;

            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }

        fn read_u64(bytes: &[u8], off: usize) -> Result<u64, InvalidElfError> {
            let end = off.checked_add(8).ok_or(InvalidElfError::Truncated)?;
            let s = bytes.get(off..end).ok_or(InvalidElfError::Truncated)?;

            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        }

        // ELF64 header is 64 bytes
        if elf.len() < 64 {
            return Err(InvalidElfError::Truncated.into());
        }

        let magic = &elf[0..4];
        if magic != b"\x7fELF" {
            return Err(InvalidElfError::InvalidMagic.into());
        }

        let byte_class = elf[4];
        if byte_class != 2 {
            return Err(InvalidElfError::UnsupportedClass(byte_class).into());
        }

        let endianness = elf[5];
        if endianness != 1 {
            return Err(InvalidElfError::UnsupportedEndianness(endianness).into());
        }

        let version = elf[6];
        if version != 1 {
            return Err(InvalidElfError::UnsupportedVersion.into());
        }

        let abi = elf[7];
        if abi != 0 && abi != 3 {
            return Err(InvalidElfError::UnsupportedAbi(abi).into());
        }

        let e_type = read_u16(elf, 0x10)?;
        if e_type != ET_EXEC && e_type != ET_DYN {
            return Err(InvalidElfError::UnsupportedType(e_type).into());
        }

        let e_machine = read_u16(elf, 0x12)?;
        if e_machine != 0xf3 {
            return Err(InvalidElfError::UnsupportedArchitecture(e_machine).into());
        }

        let e_version = read_u32(elf, 0x14)?;
        if e_version != 1 {
            return Err(InvalidElfError::UnsupportedVersion.into());
        }

        let e_flags = read_u32(elf, 0x30)?;
        if (e_flags & !EF_RISCV_KNOWN_MASK) != 0
            || (e_flags & EF_RISCV_RVE) != 0
            || (e_flags & EF_RISCV_FLOAT_ABI_MASK) == EF_RISCV_FLOAT_ABI_QUAD
        {
            return Err(InvalidElfError::UnsupportedFlags(e_flags).into());
        }

        let raw_entry = read_u64(elf, 0x18)?;

        let ph_offset =
            usize::try_from(read_u64(elf, 0x20)?).map_err(|_| InvalidElfError::Truncated)?;
        let ph_size = usize::from(read_u16(elf, 0x36)?);
        let ph_count = usize::from(read_u16(elf, 0x38)?);

        if ph_count == 0 || ph_size != 56 {
            return Err(InvalidElfError::InvalidProgramHeaderTable.into());
        }

        let ph_table_size = ph_size
            .checked_mul(ph_count)
            .ok_or(InvalidElfError::InvalidProgramHeaderTable)?;
        let ph_table_end = ph_offset
            .checked_add(ph_table_size)
            .ok_or(InvalidElfError::InvalidProgramHeaderTable)?;
        let ph_table = elf
            .get(ph_offset..ph_table_end)
            .ok_or(InvalidElfError::Truncated)?;

        // reject dynamic binaries and find required PIE alignment
        let mut max_align = PAGE_SIZE;
        for ph in ph_table.chunks_exact(ph_size) {
            match read_u32(ph, 0x00)? {
                PT_INTERP => return Err(InvalidElfError::DynamicInterpreterUnsupported.into()),
                PT_LOAD => {
                    let align = read_u64(ph, 0x30)?;
                    if align > 1 && !align.is_power_of_two() {
                        return Err(InvalidElfError::InvalidSegment.into());
                    }

                    max_align = max_align.max(align);
                }
                _ => {}
            }
        }

        let load_bias = match e_type {
            ET_EXEC => 0,
            ET_DYN => max_align,
            _ => unreachable!(),
        };

        let pc = raw_entry
            .checked_add(load_bias)
            .ok_or(InvalidElfError::InvalidEntryPoint { pc: raw_entry })?;
        if !pc.is_multiple_of(2) {
            return Err(InvalidElfError::InvalidEntryPoint { pc }.into());
        }

        let data_memory = DataMemory::new(ram_size);
        let mut code_segments = Vec::new();
        let mut valid_pc = false;
        let mut max_vaddr = 0u64;
        let mut phdr_vaddr = None;

        for ph in ph_table.chunks_exact(ph_size) {
            // skip non-loadable segments
            if read_u32(ph, 0x00)? != PT_LOAD {
                continue;
            }

            let flags = read_u32(ph, 0x04)?;
            let file_offset =
                usize::try_from(read_u64(ph, 0x08)?).map_err(|_| InvalidElfError::Truncated)?;
            let vaddr = read_u64(ph, 0x10)?
                .checked_add(load_bias)
                .ok_or(InvalidElfError::InvalidSegment)?;
            let file_size_u64 = read_u64(ph, 0x20)?;
            let mem_size = read_u64(ph, 0x28)?;

            if file_size_u64 > mem_size {
                return Err(InvalidElfError::InvalidSegment.into());
            }

            let file_size =
                usize::try_from(file_size_u64).map_err(|_| InvalidElfError::Truncated)?;
            let file_end = file_offset
                .checked_add(file_size)
                .ok_or(InvalidElfError::Truncated)?;
            let segment_data = elf
                .get(file_offset..file_end)
                .ok_or(InvalidElfError::Truncated)?;

            if flags & PF_X != 0 {
                let aligned_len = segment_data.len() & !1;
                if aligned_len > 0 {
                    let segment = CodeSegment::from_bytes(&segment_data[..aligned_len], vaddr)?;
                    if vaddr <= pc && pc < segment.end_address() {
                        valid_pc = true;
                    }

                    code_segments.push(segment);
                }
            }

            if mem_size > 0 {
                let end_addr = vaddr
                    .checked_add(mem_size)
                    .ok_or(InvalidElfError::InvalidSegment)?;
                if end_addr > ram_size {
                    return Err(CpuCreationError::OutOfRam {
                        current: ram_size,
                        required: end_addr,
                    });
                }

                max_vaddr = max_vaddr.max(end_addr);

                if !segment_data.is_empty() {
                    data_memory.write_bytes(vaddr, segment_data).map_err(|_| {
                        CpuCreationError::OutOfRam {
                            current: ram_size,
                            required: end_addr,
                        }
                    })?;

                    if phdr_vaddr.is_none() && file_offset <= ph_offset && file_end >= ph_table_end
                    {
                        let offset_in_segment = (ph_offset - file_offset) as u64;
                        phdr_vaddr = Some(
                            vaddr
                                .checked_add(offset_in_segment)
                                .ok_or(InvalidElfError::InvalidProgramHeaderTable)?,
                        );
                    }
                }

                let bss_size = mem_size - file_size_u64;
                if bss_size > 0 {
                    let bss_addr = vaddr
                        .checked_add(file_size_u64)
                        .ok_or(InvalidElfError::InvalidSegment)?;
                    let bss_len =
                        usize::try_from(bss_size).map_err(|_| InvalidElfError::InvalidSegment)?;
                    data_memory
                        .zero_bytes(bss_addr, bss_len as _)
                        .map_err(|_| InvalidElfError::InvalidSegment)?;
                }
            }
        }

        if code_segments.is_empty() {
            return Err(InvalidElfError::NoExecutableSegment.into());
        }

        if !valid_pc {
            return Err(InvalidElfError::InvalidEntryPoint { pc }.into());
        }

        if e_type == ET_DYN && phdr_vaddr.is_none() {
            return Err(InvalidElfError::InvalidProgramHeaderTable.into());
        }

        let instruction_memory =
            InstructionMemory::from_segments(code_segments).map_err(|err| match err {
                InstructionLoadError::OverlappingSegments => InvalidElfError::InvalidSegment,
                InstructionLoadError::CodeSegment(sub_err) => match sub_err {
                    InvalidCodeSegmentError::Empty => unreachable!(),
                    _ => InvalidElfError::CodeSegment(err),
                },
            })?;

        let phdr = phdr_vaddr.map(|vaddr| ProgramHeaderInfo {
            vaddr,
            entry_size: ph_size as u64,
            count: ph_count as u64,
        });

        Ok(LoadedElf {
            im: instruction_memory,
            dm: data_memory,
            entry_pc: pc,
            max_vaddr,
            phdr,
        })
    }

    fn linux_stack(
        data_memory: &DataMemory,
        ram_size: u64,
        entry_pc: u64,
        stack_floor: u64,
        phdr: Option<ProgramHeaderInfo>,
        args: &[&str],
    ) -> Result<u64, CpuCreationError> {
        debug_assert!(ram_size.is_multiple_of(16));

        fn align_up_16(n: u64) -> u64 {
            n.checked_next_multiple_of(16).unwrap_or(!15)
        }

        const fn ext_bit(letter: u8) -> u64 {
            1 << (letter - b'a')
        }

        // TODO: make these global later for syscalls if needed?
        // comptime known
        const AT_NULL: u64 = 0;
        const AT_PAGESZ: u64 = 6;
        const AT_PHENT: u64 = 4;
        const AT_BASE: u64 = 7;
        const BASE_LOAD_ADDRESS: u64 = 0;
        const AT_HWCAP: u64 = 16;
        const EXTENSION_MASK: u64 = ext_bit(b'i')
            | ext_bit(b'm')
            | ext_bit(b'f')
            | ext_bit(b'd')
            | ext_bit(b'a')
            | ext_bit(b'c');
        const AT_CLKTCK: u64 = 17;
        const TICK: u64 = 100;
        const AT_SECURE: u64 = 23;
        const SECURE: u64 = 0;
        const AT_FLAGS: u64 = 8;
        const FLAGS: u64 = 0;
        const AT_UID: u64 = 11;
        const AT_EUID: u64 = 12;
        const AT_GID: u64 = 13;
        const AT_EGID: u64 = 14;
        // runtime-known
        const AT_PHDR: u64 = 3;
        const AT_PHNUM: u64 = 5;
        const AT_ENTRY: u64 = 9;
        const AT_RANDOM: u64 = 25;
        const AT_EXECFN: u64 = 31;

        // all known values and 2 unknown values
        const AUXV_LEN: usize = 15 + 2;

        let (phdr_vaddr, ph_count, ph_entry_size) =
            phdr.map_or_default(|p| (p.vaddr, p.count, p.entry_size));

        let random_bytes: [u8; 16] = std::array::from_fn(|i| i as u8 + 1);

        let mut total_string_bytes = 0u64;
        for &arg in args {
            let raw = arg.as_bytes();
            if raw.contains(&0) {
                return Err(CpuCreationError::InteriorNullArg);
            }

            let len = (raw.len() as u64).saturating_add(1);
            total_string_bytes = total_string_bytes.saturating_add(len);
        }

        let table_size = (8 + 8 * (args.len() + 1) + 8 + 16 * AUXV_LEN) as u64;
        let aligned_payload_bytes = total_string_bytes
            .saturating_add(random_bytes.len() as _)
            .checked_next_multiple_of(8)
            .unwrap_or(!7);
        let stack_footprint = align_up_16(aligned_payload_bytes.saturating_add(table_size));
        let min_sp = align_up_16(stack_floor);
        let required = align_up_16(min_sp.saturating_add(stack_footprint));

        if ram_size < required {
            return Err(CpuCreationError::OutOfRam {
                current: ram_size,
                required,
            });
        }

        let mut cursor = ram_size;
        cursor -= random_bytes.len() as u64;
        let random_ptr = cursor;
        data_memory
            .write_bytes(random_ptr, &random_bytes)
            .expect("stack bounds and alignment verified");
        let mut arg_ptrs = Vec::with_capacity(args.len() + 1);

        for &arg in args {
            let raw = arg.as_bytes();
            cursor -= (raw.len() as u64) + 1;

            data_memory
                .write_bytes(cursor, raw)
                .expect("stack bounds and alignment verified");
            data_memory
                .write(cursor + raw.len() as u64, 0, DataSize::Byte)
                .expect("stack bounds and alignment verified");

            arg_ptrs.push(cursor);
        }
        arg_ptrs.push(0);

        let execfn_ptr = arg_ptrs[0];

        let auxv: [(u64, u64); AUXV_LEN] = [
            (AT_UID, ID),
            (AT_EUID, ID),
            (AT_GID, ID),
            (AT_EGID, ID),
            (AT_FLAGS, FLAGS),
            (AT_SECURE, SECURE),
            (AT_CLKTCK, TICK),
            (AT_HWCAP, EXTENSION_MASK),
            (AT_BASE, BASE_LOAD_ADDRESS),
            (AT_PHENT, ph_entry_size),
            (AT_PAGESZ, PAGE_SIZE),
            (AT_PHDR, phdr_vaddr),
            (AT_PHNUM, ph_count),
            (AT_ENTRY, entry_pc),
            (AT_RANDOM, random_ptr),
            (AT_EXECFN, execfn_ptr),
            (AT_NULL, 0),
        ];

        let aligned_cursor = cursor & !7;
        let final_sp = (aligned_cursor - table_size) & !15;
        debug_assert!(final_sp >= min_sp);
        debug_assert_eq!(ram_size - final_sp, stack_footprint);

        let mut write_ptr = final_sp;
        let mut write_u64 = |val: u64| {
            data_memory
                .write(write_ptr, val, DataSize::DoubleWord)
                .expect("stack bounds and alignment verified");
            write_ptr += 8;
        };

        let argc = args.len() as u64;
        write_u64(argc);

        for arg_ptr in arg_ptrs {
            write_u64(arg_ptr);
        }
        write_u64(0);

        for (key, value) in auxv {
            write_u64(key);
            write_u64(value);
        }

        debug_assert_eq!(write_ptr, final_sp + table_size);

        Ok(final_sp)
    }

    pub fn from_elf(elf: &[u8], ram_size: u64) -> Result<Self, CpuCreationError> {
        Self::from_elf_with_args(elf, ram_size, &["program"])
    }

    pub fn from_elf_with_args(
        elf: &[u8],
        ram_size: u64,
        args: &[&str],
    ) -> Result<Self, CpuCreationError> {
        let LoadedElf {
            im,
            dm,
            entry_pc,
            max_vaddr,
            phdr,
        } = Self::load_elf(elf, ram_size)?;

        let start_brk = max_vaddr
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or(InvalidElfError::InvalidSegment)?;

        let initial_sp = Self::linux_stack(&dm, ram_size, entry_pc, start_brk, phdr, args)?;

        let brk = ProgramBreak {
            start: start_brk,
            current: start_brk,
            limit: ram_size,
        };

        Ok(Self::build(im, entry_pc, dm, initial_sp, Some(brk)))
    }

    fn read_csr(&self, csr: u16) -> Option<u64> {
        match csr {
            0x001..=0x003 => self.fpu.read_csr(csr),
            _ => None,
        }
    }

    fn write_csr(&mut self, csr: u16, value: u64) -> bool {
        match csr {
            0x001..=0x003 => self.fpu.write_csr(csr, value),
            _ => false,
        }
    }

    fn sys_openat(&mut self) -> Result<u64, ErrNo> {
        let dir_fd = self.register_file.read(RegisterFile::A0) as Fd;
        let addr = self.register_file.read(RegisterFile::A1);
        let flags = self.register_file.read(RegisterFile::A2) as u32;

        const AT_FDCWD: Fd = -100;
        let filename = read_c_string(&self.data_memory, addr, MAX_FILENAME_LEN)?;
        if filename.is_empty() {
            return Err(ErrNo::ENOENT);
        }

        let path = if filename.starts_with('/') || dir_fd == AT_FDCWD {
            PathBuf::from(&filename)
        } else {
            self.syscall_context.dir_path(dir_fd)?.join(&filename)
        };

        const O_ACCMODE: u32 = 0x3;

        let file_mode = match flags & O_ACCMODE {
            0 => FileMode::ReadOnly,
            1 => FileMode::WriteOnly,
            2 => FileMode::ReadWrite,
            _ => return Err(ErrNo::EINVAL),
        };

        const O_CREAT: u32 = 0x0040;
        const O_EXCL: u32 = 0x0080;
        const O_TRUNC: u32 = 0x0200;
        const O_APPEND: u32 = 0x0400;

        let create = (flags & O_CREAT) != 0;
        let excl = (flags & O_EXCL) != 0;
        let trunc = (flags & O_TRUNC) != 0;
        let append = (flags & O_APPEND) != 0;

        let mut opts = std::fs::OpenOptions::new();
        opts.read(file_mode.can_read());
        if file_mode.can_write() {
            opts.write(true).append(append).truncate(trunc);
        }

        if create && excl {
            opts.create_new(true);
        } else if create {
            opts.create(true);
        }

        #[cfg(unix)]
        if create {
            use std::os::unix::fs::OpenOptionsExt;

            let mode = self.register_file.read(RegisterFile::A3) as u32;
            opts.mode(mode & 0o777);
        }

        self.syscall_context
            .open(&path, opts, file_mode)
            .map(|fd| fd as u64)
    }

    fn sys_close(&mut self) -> Result<u64, ErrNo> {
        let fd = self.register_file.read(RegisterFile::A0) as Fd;

        self.syscall_context.close(fd).map(|_| 0)
    }

    fn sys_lseek(&mut self) -> Result<u64, ErrNo> {
        let fd = self.register_file.read(RegisterFile::A0) as Fd;
        if !self.syscall_context.is_open(fd) {
            return Err(ErrNo::EBADF);
        }

        let offset = self.register_file.read(RegisterFile::A1) as i64;
        let from_where = self.register_file.read(RegisterFile::A2) as i32;

        let seek_from = match from_where {
            0 => SeekFrom::Start(u64::try_from(offset).map_err(|_| ErrNo::EINVAL)?),
            1 => SeekFrom::Current(offset),
            2 => SeekFrom::End(offset),
            _ => return Err(ErrNo::EINVAL),
        };

        self.syscall_context.seek(fd, seek_from)
    }

    fn sys_read(&mut self, scratch: &mut [u8]) -> Result<u64, ErrNo> {
        let fd = self.register_file.read(RegisterFile::A0) as Fd;
        if !self.syscall_context.is_readable(fd) {
            return Err(ErrNo::EBADF);
        }

        let addr = self.register_file.read(RegisterFile::A1);
        let count = self.register_file.read(RegisterFile::A2);
        if count == 0 {
            return Ok(0);
        }

        let clamped_len = count.min(scratch.len() as _) as usize;
        self.data_memory
            .check_range(addr, clamped_len as _, Permissions::WRITE)
            .map_err(|_| ErrNo::EFAULT)?;
        let bytes_read = self.syscall_context.read(fd, &mut scratch[..clamped_len])?;
        self.data_memory
            .write_bytes(addr, &scratch[..bytes_read as usize])
            .map_err(|_| ErrNo::EFAULT)?;

        Ok(bytes_read)
    }

    fn sys_write(&mut self, scratch: &mut [u8]) -> Result<u64, ErrNo> {
        let fd = self.register_file.read(RegisterFile::A0) as Fd;
        if !self.syscall_context.is_writable(fd) {
            return Err(ErrNo::EBADF);
        }

        let addr = self.register_file.read(RegisterFile::A1);
        let count = self.register_file.read(RegisterFile::A2);
        if count == 0 {
            return Ok(0);
        }

        let clamped_len = count.min(scratch.len() as _) as usize;
        self.data_memory
            .read_into(addr, &mut scratch[..clamped_len])
            .map_err(|_| ErrNo::EFAULT)?;

        self.syscall_context.write(fd, &scratch[..clamped_len])
    }

    fn sys_readv(&mut self, scratch: &mut [u8]) -> Result<u64, ErrNo> {
        let fd = self.register_file.read(RegisterFile::A0) as Fd;
        if !self.syscall_context.is_readable(fd) {
            return Err(ErrNo::EBADF);
        }

        let addr = self.register_file.read(RegisterFile::A1);
        let count = self.register_file.read(RegisterFile::A2) as i32;
        if count == 0 {
            return Ok(0);
        }

        let io_vecs = read_iovecs(&self.data_memory, addr, count)?;
        let mut total = 0u64;

        let cb = || {
            for (base, len) in io_vecs {
                let mut offset = 0u64;
                while offset < len {
                    let chunk_len = (len - offset).min(scratch.len() as u64) as usize;
                    let dest = base.checked_add(offset).ok_or(ErrNo::EFAULT)?;

                    self.data_memory
                        .check_range(dest, chunk_len as _, Permissions::WRITE)
                        .map_err(|_| ErrNo::EFAULT)?;

                    let n = self.syscall_context.read(fd, &mut scratch[..chunk_len])?;
                    if n == 0 {
                        return Ok(());
                    }

                    self.data_memory
                        .write_bytes(dest, &scratch[..n as usize])
                        .map_err(|_| ErrNo::EFAULT)?;

                    offset += n;
                    total += n;
                    if (n as usize) < chunk_len {
                        return Ok(());
                    }
                }
            }

            Ok(())
        };

        match cb() {
            Err(e) if total == 0 => Err(e),
            _ => Ok(total),
        }
    }

    fn sys_writev(&mut self, scratch: &mut [u8]) -> Result<u64, ErrNo> {
        let fd = self.register_file.read(RegisterFile::A0) as Fd;
        if !self.syscall_context.is_writable(fd) {
            return Err(ErrNo::EBADF);
        }

        let addr = self.register_file.read(RegisterFile::A1);
        let count = self.register_file.read(RegisterFile::A2) as i32;
        if count == 0 {
            return Ok(0);
        }

        let io_vecs = read_iovecs(&self.data_memory, addr, count)?;
        let mut total = 0u64;

        let cb = || {
            for (base, len) in io_vecs {
                let mut offset = 0u64;
                while offset < len {
                    let chunk_len = (len - offset).min(scratch.len() as u64) as usize;
                    let src = base.checked_add(offset).ok_or(ErrNo::EFAULT)?;

                    self.data_memory
                        .read_into(src, &mut scratch[..chunk_len])
                        .map_err(|_| ErrNo::EFAULT)?;

                    let n = self.syscall_context.write(fd, &scratch[..chunk_len])?;
                    if n == 0 {
                        return Ok(());
                    }

                    offset += n;
                    total += n;
                    if (n as usize) < chunk_len {
                        return Ok(());
                    }
                }
            }

            Ok(())
        };

        match cb() {
            Err(e) if total == 0 => Err(e),
            _ => Ok(total),
        }
    }

    fn sys_set_tid_address(&mut self) -> Result<u64, ErrNo> {
        // TODO: stub for now
        Ok(THREAD_ID)
    }

    fn sys_brk(&mut self) -> Result<u64, ErrNo> {
        let Some(brk) = self.brk.as_mut() else {
            return Err(ErrNo::ENOSYS);
        };

        let new_brk = self.register_file.read(RegisterFile::A0);
        let old_brk = brk.current;

        if new_brk == 0 || new_brk == old_brk || new_brk < brk.start {
            return Ok(old_brk);
        }

        if new_brk > old_brk {
            let sp = self.register_file.read(RegisterFile::STACK_PTR);
            let limit = sp.saturating_sub(STACK_GUARD).min(brk.limit);

            if new_brk > limit {
                return Ok(old_brk);
            }

            self.data_memory
                .zero_bytes(old_brk, new_brk - old_brk)
                .expect("brk growth bounds verified against brk.limit");
        }

        brk.current = new_brk;
        Ok(new_brk)
    }

    fn sys_ioctl(&mut self) -> Result<u64, ErrNo> {
        let fd = self.register_file.read(RegisterFile::A0) as Fd;

        if self.syscall_context.is_open(fd) {
            Err(ErrNo::ENOTTY)
        } else {
            Err(ErrNo::EBADF)
        }
    }

    fn syscall(&mut self) -> Result<ExecutionResult, CpuStepError> {
        let sys = self.register_file.read(RegisterFile::A7);

        // TODO: make buffers local to functions?
        let mut scratch = [0u8; SYS_SCRATCH_SIZE];

        // https://syscall.sh/riscv64/
        // https://www.chromium.org/chromium-os/developer-library/reference/linux-constants/errnos/
        let result = match sys {
            29 => self.sys_ioctl(),
            56 => self.sys_openat(),
            57 => self.sys_close(),
            62 => self.sys_lseek(),
            63 => self.sys_read(&mut scratch),
            64 => self.sys_write(&mut scratch),
            65 => self.sys_readv(&mut scratch),
            66 => self.sys_writev(&mut scratch),
            93 | 94 => {
                let status_code = self.register_file.read(RegisterFile::A0);

                return Ok(ExecutionResult::Exit(status_code as _));
            }
            96 => self.sys_set_tid_address(),
            214 => self.sys_brk(),

            other => return Err(CpuStepError::UnsupportedSyscall(other)),
        };

        self.register_file.write(
            RegisterFile::A0,
            result.unwrap_or_else(ErrNo::to_syscall_ret),
        );

        Ok(ExecutionResult::Continue)
    }

    fn step(&mut self) -> Result<ExecutionResult, CpuStepError> {
        let (instruction, offset) = self.instruction_memory.fetch(self.pc)?;
        let mut next_pc = self.pc.wrapping_add(offset);

        match instruction {
            Instruction::Illegal(_) => {
                return Err(CpuStepError::IllegalInstruction {
                    instruction,
                    pc: self.pc,
                });
            }
            Instruction::AluRType {
                rd,
                rs1,
                rs2,
                op,
                width,
            } => {
                let lhs = self.register_file.read(rs1);
                let rhs = self.register_file.read(rs2);
                let result = alu(lhs, rhs, op, width);

                self.register_file.write(rd, result);
            }
            Instruction::AluIType {
                rd,
                rs1,
                imm,
                op,
                width,
            } => {
                let lhs = self.register_file.read(rs1);
                let result = alu(lhs, imm.cast_unsigned(), op, width);

                self.register_file.write(rd, result);
            }
            Instruction::Load {
                rd,
                rs1,
                imm,
                size,
                extend,
            } => {
                let base = self.register_file.read(rs1);
                let addr = base.wrapping_add(imm.cast_unsigned());
                let data = self.data_memory.read(addr, size, extend)?;

                self.register_file.write(rd, data);
            }
            Instruction::Store {
                rs1,
                rs2,
                imm,
                size,
            } => {
                let base = self.register_file.read(rs1);
                let value = self.register_file.read(rs2);
                let addr = base.wrapping_add(imm.cast_unsigned());

                self.data_memory.write(addr, value, size)?;
                self.reservation_set = None;
            }
            Instruction::Branch {
                rs1,
                rs2,
                imm,
                cond,
            } => {
                let lhs = self.register_file.read(rs1);
                let rhs = self.register_file.read(rs2);

                let branch = match cond {
                    Condition::Eq => lhs == rhs,
                    Condition::Ne => lhs != rhs,
                    Condition::Lt => lhs.cast_signed() < rhs.cast_signed(),
                    Condition::Ge => lhs.cast_signed() >= rhs.cast_signed(),
                    Condition::Ltu => lhs < rhs,
                    Condition::Geu => lhs >= rhs,
                };

                if branch {
                    let target = self.pc.wrapping_add(imm.cast_unsigned());
                    if !target.is_multiple_of(2) {
                        return Err(FetchError::Misaligned { pc: target }.into());
                    }

                    next_pc = target;
                }
            }
            Instruction::Jal { rd, imm } => {
                let target = self.pc.wrapping_add(imm.cast_unsigned());
                if !target.is_multiple_of(2) {
                    return Err(FetchError::Misaligned { pc: target }.into());
                }

                self.register_file.write(rd, next_pc);
                next_pc = target;
            }
            Instruction::Jalr { rd, rs1, imm } => {
                let target = self
                    .register_file
                    .read(rs1)
                    .wrapping_add(imm.cast_unsigned())
                    & !1;
                if !target.is_multiple_of(2) {
                    return Err(FetchError::Misaligned { pc: target }.into());
                }

                self.register_file.write(rd, next_pc);
                next_pc = target;
            }
            Instruction::Lui { rd, imm } => {
                self.register_file.write(rd, imm.cast_unsigned());
            }
            Instruction::Auipc { rd, imm } => {
                self.register_file
                    .write(rd, self.pc.wrapping_add(imm.cast_unsigned()));
            }
            Instruction::Fence => std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst),
            Instruction::ECall => {
                let result = self.syscall()?;
                self.pc = next_pc;

                return Ok(result);
            }
            Instruction::EBreak => {
                self.pc = next_pc;

                return Ok(ExecutionResult::Breakpoint);
            }
            Instruction::FpuLoad {
                rd,
                rs1,
                imm,
                width,
            } => {
                let base = self.register_file.read(rs1);
                let addr = base.wrapping_add(imm.cast_unsigned());
                let data = self
                    .data_memory
                    .read(addr, width.into(), SignExtend::Zero)?;

                self.fpu.write(rd, data, width);
            }
            Instruction::FpuStore {
                rs1,
                rs2,
                imm,
                width,
            } => {
                let base = self.register_file.read(rs1);
                let value = self.fpu.read_raw(rs2);
                let addr = base.wrapping_add(imm.cast_unsigned());

                self.data_memory.write(addr, value, width.into())?;
                self.reservation_set = None;
            }
            Instruction::FpuArithmetic {
                rd,
                rs1,
                rs2,
                rm,
                op,
                width,
            } => {
                let lhs = self.fpu.read(rs1, width);
                let rhs = self.fpu.read(rs2, width);

                let result = self.fpu.arithmetic(lhs, rhs, rm, op, width).ok_or(
                    CpuStepError::IllegalInstruction {
                        instruction,
                        pc: self.pc,
                    },
                )?;

                self.fpu.write(rd, result, width);
            }
            Instruction::FpuFused {
                rd,
                rs1,
                rs2,
                rs3,
                rm,
                op,
                width,
            } => {
                let a = self.fpu.read(rs1, width);
                let b = self.fpu.read(rs2, width);
                let c = self.fpu.read(rs3, width);

                let result = self.fpu.fused(a, b, c, rm, op, width).ok_or(
                    CpuStepError::IllegalInstruction {
                        instruction,
                        pc: self.pc,
                    },
                )?;

                self.fpu.write(rd, result, width);
            }
            Instruction::Sqrt { rd, rs1, rm, width } => {
                let operand = self.fpu.read(rs1, width);

                let result =
                    self.fpu
                        .sqrt(operand, rm, width)
                        .ok_or(CpuStepError::IllegalInstruction {
                            instruction,
                            pc: self.pc,
                        })?;

                self.fpu.write(rd, result, width);
            }
            Instruction::Min {
                rd,
                rs1,
                rs2,
                width,
            } => {
                let lhs = self.fpu.read(rs1, width);
                let rhs = self.fpu.read(rs2, width);

                let result = self.fpu.min(lhs, rhs, width);

                self.fpu.write(rd, result, width);
            }
            Instruction::Max {
                rd,
                rs1,
                rs2,
                width,
            } => {
                let lhs = self.fpu.read(rs1, width);
                let rhs = self.fpu.read(rs2, width);

                let result = self.fpu.max(lhs, rhs, width);

                self.fpu.write(rd, result, width);
            }
            Instruction::SignInjection {
                rd,
                rs1,
                rs2,
                op,
                width,
            } => {
                let lhs = self.fpu.read(rs1, width);
                let rhs = self.fpu.read(rs2, width);

                let result = self.fpu.sign_injection(lhs, rhs, op, width);

                self.fpu.write(rd, result, width);
            }
            Instruction::IntToFloat {
                rd,
                rs1,
                rm,
                op,
                width,
            } => {
                let operand = self.register_file.read(rs1);

                let result = self.fpu.float_from_int(operand, rm, op, width).ok_or(
                    CpuStepError::IllegalInstruction {
                        instruction,
                        pc: self.pc,
                    },
                )?;

                self.fpu.write(rd, result, width);
            }
            Instruction::FloatToInt {
                rd,
                rs1,
                rm,
                op,
                width,
            } => {
                let operand = self.fpu.read(rs1, width);

                let result = self.fpu.float_to_int(operand, rm, op, width).ok_or(
                    CpuStepError::IllegalInstruction {
                        instruction,
                        pc: self.pc,
                    },
                )?;

                self.register_file.write(rd, result);
            }
            Instruction::MoveFloatToInt { rd, rs1, width } => {
                let operand = self.fpu.read_raw(rs1);

                let result = self.fpu.move_float_to_int(operand, width);

                self.register_file.write(rd, result);
            }
            Instruction::MoveIntToFloat { rd, rs1, width } => {
                let operand = self.register_file.read(rs1);

                let result = self.fpu.move_int_to_float(operand, width);

                self.fpu.write(rd, result, width);
            }
            Instruction::DoubleToSingle { rd, rs1, rm } => {
                let operand = self.fpu.read(rs1, FloatSize::Double);

                let result = self.fpu.double_to_single(operand, rm).ok_or(
                    CpuStepError::IllegalInstruction {
                        instruction,
                        pc: self.pc,
                    },
                )?;

                self.fpu.write(rd, result, FloatSize::Single);
            }
            Instruction::SingleToDouble { rd, rs1, rm } => {
                let operand = self.fpu.read(rs1, FloatSize::Single);

                let result = self.fpu.single_to_double(operand, rm).ok_or(
                    CpuStepError::IllegalInstruction {
                        instruction,
                        pc: self.pc,
                    },
                )?;

                self.fpu.write(rd, result, FloatSize::Double);
            }
            Instruction::FloatCompare {
                rd,
                rs1,
                rs2,
                op,
                width,
            } => {
                let lhs = self.fpu.read(rs1, width);
                let rhs = self.fpu.read(rs2, width);

                let result = self.fpu.compare(lhs, rhs, op, width);

                self.register_file.write(rd, result);
            }
            Instruction::Class { rd, rs1, width } => {
                let operand = self.fpu.read(rs1, width);

                let result = self.fpu.class(operand, width);

                self.register_file.write(rd, result);
            }
            Instruction::LoadReserved {
                rd,
                rs1,
                size,
                ordering,
            } => {
                let addr = self.register_file.read(rs1);
                let data = self.data_memory.atomic_read(addr, size, ordering)?;
                let data = match size {
                    DataSize::Word => data as u32 as i32 as i64 as _,
                    _ => data,
                };

                self.reservation_set = Some(ReservationSet { addr, size });

                self.register_file.write(rd, data);
            }
            Instruction::StoreConditional {
                rd,
                rs1,
                rs2,
                size,
                ordering,
            } => {
                let addr = self.register_file.read(rs1);
                let value = self.register_file.read(rs2);

                self.data_memory
                    .check_aligned_access(addr, size, Permissions::WRITE)?;

                let new_reservation = ReservationSet { addr, size };

                if self.reservation_set.take() == Some(new_reservation) {
                    self.data_memory.atomic_write(addr, value, size, ordering)?;
                    self.register_file.write(rd, 0);
                } else {
                    self.register_file.write(rd, 1);
                }
            }
            Instruction::Atomic {
                rd,
                rs1,
                rs2,
                width,
                ordering,
                op,
            } => {
                let addr = self.register_file.read(rs1);
                let rhs = self.register_file.read(rs2);
                let size = match width {
                    WordSize::Single => DataSize::Word,
                    WordSize::Double => DataSize::DoubleWord,
                };

                let old = self
                    .data_memory
                    .atomic_rmw(addr, size, ordering, |old| match op {
                        AmoOp::Swap => rhs,
                        AmoOp::Add => old.wrapping_add(rhs),
                        AmoOp::Xor => old ^ rhs,
                        AmoOp::And => old & rhs,
                        AmoOp::Or => old | rhs,
                        AmoOp::Min => match width {
                            WordSize::Single => (old as i32).min(rhs as i32) as u64,
                            WordSize::Double => {
                                old.cast_signed().min(rhs.cast_signed()).cast_unsigned()
                            }
                        },
                        AmoOp::Max => match width {
                            WordSize::Single => (old as i32).max(rhs as i32) as u64,
                            WordSize::Double => {
                                old.cast_signed().max(rhs.cast_signed()).cast_unsigned()
                            }
                        },
                        AmoOp::MinU => match width {
                            WordSize::Single => (old as u32).min(rhs as u32) as u64,
                            WordSize::Double => old.min(rhs),
                        },
                        AmoOp::MaxU => match width {
                            WordSize::Single => (old as u32).max(rhs as u32) as u64,
                            WordSize::Double => old.max(rhs),
                        },
                    })?;

                let old = match width {
                    WordSize::Single => old as u32 as i32 as i64 as _,
                    WordSize::Double => old,
                };

                self.reservation_set = None;
                self.register_file.write(rd, old);
            }
            Instruction::Csr {
                rd,
                source,
                csr,
                op,
            } => {
                let illegal = CpuStepError::IllegalInstruction {
                    instruction,
                    pc: self.pc,
                };

                let value = match source {
                    CsrSource::Register(rs1) => self.register_file.read(rs1),
                    CsrSource::Imm(imm) => imm as _,
                };

                match op {
                    CsrOp::Write => {
                        let old_csr = if rd != RegisterFile::ZERO {
                            Some(self.read_csr(csr).ok_or(illegal)?)
                        } else {
                            None
                        };

                        if !self.write_csr(csr, value) {
                            return Err(illegal);
                        }

                        if let Some(old_csr) = old_csr {
                            self.register_file.write(rd, old_csr);
                        }
                    }
                    CsrOp::Set | CsrOp::Clear => {
                        let old_csr = self.read_csr(csr).ok_or(illegal)?;

                        let should_write = match source {
                            CsrSource::Register(reg) => reg != RegisterFile::ZERO,
                            CsrSource::Imm(imm) => imm != 0,
                        };

                        if should_write {
                            let new_val = match op {
                                CsrOp::Set => value | old_csr,
                                CsrOp::Clear => !value & old_csr,
                                CsrOp::Write => unreachable!(),
                            };

                            if !self.write_csr(csr, new_val) {
                                return Err(illegal);
                            }
                        }

                        self.register_file.write(rd, old_csr);
                    }
                }
            }
        }

        self.pc = next_pc;

        Ok(ExecutionResult::Continue)
    }

    pub fn run(&mut self) -> Result<ExecutionResult, CpuStepError> {
        loop {
            match self.step()? {
                ExecutionResult::Continue => (),
                stopping_point => return Ok(stopping_point),
            }
        }
    }

    #[cfg(test)]
    pub fn run_test(&mut self, count: usize) -> Result<ExecutionResult, CpuStepError> {
        for _ in 0..count {
            match self.step()? {
                ExecutionResult::Continue => (),
                stopping_point => return Ok(stopping_point),
            }
        }

        Ok(ExecutionResult::Exit(0))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::data_memory::*;
    // https://luplab.gitlab.io/rvcodecjs/#q=ld&abi=false&isa=AUTO

    #[test]
    #[should_panic]
    fn invalid_program() {
        let program = [0xdeadbeef, 0xeefeff, 0xf00];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        cpu.run().unwrap();
    }

    #[test]
    fn arithmetic() {
        let program = [
            0x00500093, // addi x1, x0, 5
            0x00a00113, // addi x2, x0, 10
            0x002080b3, // add x1, x1, x2
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        // For testing
        cpu.register_file.write(RegisterFile::STACK_PTR, 0);
        cpu.run_test(program.len()).unwrap();

        let value = cpu.register_file.read(1);
        assert_eq!(value, 15);

        let program = [
            0x00500093, // addi x1, x0, 5
            0x00a00113, // addi x2, x0, 10
            0x402080b3, // sub x1, x1, x2
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        // For testing
        cpu.register_file.write(RegisterFile::STACK_PTR, 0);
        cpu.run_test(program.len()).unwrap();

        let value = cpu.register_file.read(1);
        assert_eq!(value, (5i64 - 10).cast_unsigned());

        let program = [
            0x00a00093, // addi x1, x0, 10
            0x00a00113, // addi x2, x0, 10
            0x0020f0b3, // and x1, x1, x2
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        // For testing
        cpu.register_file.write(RegisterFile::STACK_PTR, 0);
        cpu.run_test(program.len()).unwrap();

        let value = cpu.register_file.read(1);
        assert_eq!(value, 10);
    }

    #[test]
    fn load_and_store() {
        // misaligned load, which is ok for non-atomic loads
        let program = [
            0x00a00093, // addi x1, x0, 10
            0x0000a103, // lw x2, 0(x1)
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        // For testing
        cpu.register_file.write(RegisterFile::STACK_PTR, 0);
        assert!(cpu.run_test(program.len()).is_ok());

        let program = [
            0x00c00093, // addi x1, x0, 12
            0x06400113, // addi x2, x0, 100
            0x0020a023, // sw x2, 0(x1)
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        // For testing
        cpu.register_file.write(RegisterFile::STACK_PTR, 0);
        cpu.run_test(program.len()).unwrap();

        // Mimic lw
        let value = cpu
            .data_memory
            .read(12, DataSize::Word, SignExtend::Msb)
            .unwrap();
        assert_eq!(value, 100);

        // out of bounds load
        let program = [
            0x01400093, // addi x1, x0, 20
            0x0000a103, // lw x2, 0(x1)
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 16).unwrap();
        // For testing
        cpu.register_file.write(RegisterFile::STACK_PTR, 0);
        assert!(
            cpu.run_test(program.len()).unwrap_err()
                == CpuStepError::DataMemory(AddrError::OutOfRange { addr: 20 })
        );
    }

    #[test]
    fn exit() {
        let program = [
            0x05d00893, // addi a7, x0, 93
            0x00900513, // addi a0, x0, 9
            0x00000073, // ecall
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        let result = cpu.run_test(program.len()).unwrap();

        assert_eq!(result, ExecutionResult::Exit(9));
    }

    #[test]
    fn cpu_creation_and_stack_init() {
        // ram_size must be a multiple of 16
        assert!(matches!(
            Cpu::from_flat_binary(&[], 18),
            Err(CpuCreationError::RamMisalign)
        ));

        let ram_size = 1 << 12;
        // Pad instructions for a valid code segment
        let cpu = Cpu::from_flat_binary(&[0x0000, 0x0000], ram_size).unwrap();
        assert_eq!(cpu.register_file.read(RegisterFile::STACK_PTR), ram_size);
        assert_eq!(cpu.pc, 0);
    }

    #[test]
    fn rv64_word_and_shift_operations() {
        let program = [
            0xfff00093, // addi x1, x0, -1
            0x0010811b, // addiw x2, x1, 1 -> 0
            0x800001b7, // lui x3, 0x80000 -> 0xffffffff_80000000
            0xfff1821b, // addiw x4, x3, -1 -> 0x00000000_7fffffff (32-bit wrap + sign-ext)
            0xff000293, // addi x5, x0, -16
            0x00200313, // addi x6, x0, 2
            0x0062d3bb, // srlw x7, x5, x6 -> 0x3ffffffc
            0x4062d43b, // sraw x8, x5, x6 -> -4 (0xffffffff_fffffffc)
            0x0062a4b3, // slt x9, x5, x6 -> 1 (signed: -16 < 2)
            0x0062b533, // sltu x10, x5, x6 -> 0 (unsigned: 0xfff..f0 > 2)
        ];

        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        cpu.run_test(program.len()).unwrap();

        assert_eq!(cpu.register_file.read(2), 0);
        assert_eq!(cpu.register_file.read(4), 0x7fffffff);
        assert_eq!(cpu.register_file.read(7), 0x3ffffffc);
        assert_eq!(cpu.register_file.read(8), (-4i64).cast_unsigned());
        assert_eq!(cpu.register_file.read(9), 1);
        assert_eq!(cpu.register_file.read(10), 0);
    }

    #[test]
    fn upper_immediates() {
        let program = [
            0x123450b7, // lui x1, 0x12345 -> 0x12345000
            0x80000137, // lui x2, 0x80000 -> 0xffffffff_80000000
            0x00001197, // auipc x3, 0x1 -> pc (8) + 0x1000 = 0x1008
        ];

        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        cpu.run_test(program.len()).unwrap();

        assert_eq!(cpu.register_file.read(1), 0x12345000);
        assert_eq!(cpu.register_file.read(2), 0xffffffff_80000000);
        assert_eq!(cpu.register_file.read(3), 0x1008);
    }

    #[test]
    fn branches() {
        let program = [
            0xfff00093, // 0x00: addi x1, x0, -1
            0x00100113, // 0x04: addi x2, x0, 1
            0x0020e663, // 0x08: bltu x1, x2, +12 (not taken: -1u > 1u)
            0x0020c463, // 0x0c: blt x1, x2, +8 (taken: -1 < 1 -> jumps to 0x14)
            0x06300193, // 0x10: addi x3, x0, 99 (skipped)
            0x02a00213, // 0x14: addi x4, x0, 42 (executed)
        ];

        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        cpu.run_test(5).unwrap();

        assert_eq!(cpu.register_file.read(3), 0);
        assert_eq!(cpu.register_file.read(4), 42);
    }

    #[test]
    fn jumps_jal_and_jalr() {
        let program = [
            0x008000ef, // 0x00: jal x1, +8 (x1 = 0x04, jumps to 0x08)
            0x06300113, // 0x04: addi x2, x0, 99 (skipped)
            0x01400193, // 0x08: addi x3, x0, 20 (x3 = 20)
            0x001181e7, // 0x0c: jalr x3, 1(x3) (target = (20+1) & !1 = 0x14, x3 = 0x10)
            0x06300213, // 0x10: addi x4, x0, 99 (skipped)
            0x00700293, // 0x14: addi x5, x0, 7 (executed)
        ];

        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        cpu.run_test(4).unwrap();

        assert_eq!(cpu.register_file.read(1), 0x04);
        assert_eq!(cpu.register_file.read(3), 0x10);
        assert_eq!(cpu.register_file.read(4), 0);
        assert_eq!(cpu.register_file.read(5), 7);
    }

    #[test]
    fn subword_loads_and_stores() {
        let program = [
            0x08000093, // addi x1, x0, 0x80
            0x00100023, // sb x1, 0(x0)
            0x00000103, // lb x2, 0(x0) -> sign-extended (-128)
            0x00004183, // lbu x3, 0(x0) -> zero-extended (128)
        ];

        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        cpu.run_test(program.len()).unwrap();

        assert_eq!(cpu.register_file.read(2), (-128i64).cast_unsigned());
        assert_eq!(cpu.register_file.read(3), 0x80);
    }

    #[test]
    fn non_zero_virtual_address_and_elf() {
        // Non-zero base virtual address
        let program = [
            0x00000097, // 0x1000: auipc x1, 0 -> 0x1000
            0x05d00893, // 0x1004: addi a7, x0, 93
            0x00700513, // 0x1008: addi a0, x0, 7
            0x00000073, // 0x100c: ecall
        ];
        let mut cpu = Cpu::new(&program, 0x1000, 0x1000, 1 << 12).unwrap();
        assert_eq!(cpu.run().unwrap(), ExecutionResult::Exit(7));
        assert_eq!(cpu.register_file.read(1), 0x1000);

        // Reject invalid ELF header
        assert!(matches!(
            Cpu::from_elf(b"not an elf", 1 << 12),
            Err(CpuCreationError::InvalidElf(InvalidElfError::Truncated))
        ));

        // Minimal valid 64-bit RISC-V ELF executable loaded at 0x1000
        let code: Vec<u8> = [
            0x02a00513u32, // addi a0, x0, 42
            0x05d00893,    // addi a7, x0, 93
            0x00000073,    // ecall
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

        // Header + program header + code
        let mut elf = vec![0u8; 64 + 56 + code.len()];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EI_VERSION (EV_CURRENT)
        elf[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[0x12..0x14].copy_from_slice(&0xf3u16.to_le_bytes()); // EM_RISCV
        elf[0x14..0x18].copy_from_slice(&1u32.to_le_bytes()); // e_version (EV_CURRENT)
        elf[0x18..0x20].copy_from_slice(&0x1000u64.to_le_bytes()); // e_entry
        elf[0x20..0x28].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[0x36..0x38].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

        // Program header (PT_LOAD, PF_R | PF_X)
        let ph = &mut elf[64..120];
        ph[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        ph[0x04..0x08].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
        ph[0x08..0x10].copy_from_slice(&120u64.to_le_bytes()); // p_offset
        ph[0x10..0x18].copy_from_slice(&0x1000u64.to_le_bytes()); // p_vaddr
        ph[0x20..0x28].copy_from_slice(&(code.len() as u64).to_le_bytes()); // p_filesz
        ph[0x28..0x30].copy_from_slice(&(code.len() as u64).to_le_bytes()); // p_memsz

        elf[120..].copy_from_slice(&code);

        let mut cpu = Cpu::from_elf(&elf, 1 << 16).unwrap();
        assert_eq!(cpu.run().unwrap(), ExecutionResult::Exit(42));
    }

    const CSR_FFLAGS: u16 = 0x001;
    const CSR_FRM: u16 = 0x002;
    const CSR_FCSR: u16 = 0x003;
    const CSR_INVALID: u16 = 0x999;

    fn encode_csr(csr: u16, src: u8, funct3: u8, rd: u8) -> u32 {
        ((u32::from(csr) & 0xfff) << 20)
            | ((u32::from(src) & 0x1f) << 15)
            | ((u32::from(funct3) & 0x7) << 12)
            | ((u32::from(rd) & 0x1f) << 7)
            | 0x73
    }

    fn csrrw(rd: u8, csr: u16, rs1: u8) -> u32 {
        encode_csr(csr, rs1, 0b001, rd)
    }
    fn csrrs(rd: u8, csr: u16, rs1: u8) -> u32 {
        encode_csr(csr, rs1, 0b010, rd)
    }
    fn csrrc(rd: u8, csr: u16, rs1: u8) -> u32 {
        encode_csr(csr, rs1, 0b011, rd)
    }
    fn csrrwi(rd: u8, csr: u16, uimm: u8) -> u32 {
        encode_csr(csr, uimm, 0b101, rd)
    }
    fn csrrsi(rd: u8, csr: u16, uimm: u8) -> u32 {
        encode_csr(csr, uimm, 0b110, rd)
    }
    fn csrrci(rd: u8, csr: u16, uimm: u8) -> u32 {
        encode_csr(csr, uimm, 0b111, rd)
    }

    #[test]
    fn csr_fcsr_aliasing_and_upper_bit_masking() {
        let program = [
            csrrw(2, CSR_FCSR, 1), // fcsr = x1 & 0xff (0x6a -> frm=3, fflags=0x0a), x2 = old (0)
            csrrs(3, CSR_FRM, 0),  // x3 = frm (3)
            csrrs(4, CSR_FFLAGS, 0), // x4 = fflags (0x0a)
            csrrwi(5, CSR_FRM, 0b11101), // frm = 0b101 (5), fflags unchanged, x5 = 3
            csrrwi(6, CSR_FFLAGS, 0x1f), // fflags = 0x1f, frm unchanged, x6 = 0x0a
            csrrs(7, CSR_FCSR, 0), // x7 = (5 << 5) | 0x1f = 0xbf
            // With frm == 5, writing 0xFFFF to fflags must mask to 0x1f and leave frm == 5
            csrrw(0, CSR_FFLAGS, 8), // x8 = 0xFFFF
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1024).unwrap();
        // Upper 56 bits must be masked off on write
        cpu.register_file.write(1, 0xFFFF_FFFF_FFFF_FF6A);

        for _ in 0..program.len() {
            cpu.step().unwrap();
        }

        assert_eq!(cpu.register_file.read(2), 0x00);
        assert_eq!(cpu.register_file.read(3), 0b011);
        assert_eq!(cpu.register_file.read(4), 0x0a);
        assert_eq!(cpu.register_file.read(5), 0b011);
        assert_eq!(cpu.register_file.read(6), 0x0a);
        assert_eq!(cpu.register_file.read(7), 0xbf);
    }

    #[test]
    fn csrrw_atomic_swap_when_rd_equals_rs1() {
        let program = [
            csrrwi(0, CSR_FCSR, 0x15), // seed fcsr = 0x15
            csrrw(1, CSR_FCSR, 1),     // swap x1 (0x42) and fcsr (0x15)
            csrrs(2, CSR_FCSR, 0),     // verify fcsr == 0x42
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1024).unwrap();
        cpu.register_file.write(1, 0x42);

        for _ in 0..program.len() {
            cpu.step().unwrap();
        }

        assert_eq!(cpu.register_file.read(1), 0x15);
        assert_eq!(cpu.register_file.read(2), 0x42);
    }

    #[test]
    fn csrrw_with_rd_zero_still_writes_and_validates() {
        let program = [
            csrrw(0, CSR_FCSR, 1),    // csrw fcsr, x1 -> must write even though rd == x0
            csrrs(2, CSR_FCSR, 0),    // verify write took effect
            csrrw(0, CSR_INVALID, 1), // invalid CSR must still trap when rd == x0
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1024).unwrap();
        cpu.register_file.write(1, 0x33);

        cpu.step().unwrap();
        cpu.step().unwrap();
        assert_eq!(cpu.register_file.read(0), 0);
        assert_eq!(cpu.register_file.read(2), 0x33);

        assert!(matches!(
            cpu.step(),
            Err(CpuStepError::IllegalInstruction { .. })
        ));
    }

    #[test]
    fn csrrs_and_csrrc_bit_operations() {
        let program = [
            csrrsi(1, CSR_FFLAGS, 0b10101), // x1 = 0x00, fflags = 0x15
            csrrci(2, CSR_FFLAGS, 0b00110), // x2 = 0x15, fflags = 0x11
            csrrs(4, CSR_FCSR, 3),          // x4 = 0x11, fcsr = 0x11 | 0x68 = 0x79
            csrrc(6, CSR_FCSR, 5),          // x6 = 0x79, fcsr = 0x79 & !0x50 = 0x29
            csrrs(7, CSR_FCSR, 0),          // x7 = 0x29
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1024).unwrap();
        cpu.register_file.write(3, 0x68);
        cpu.register_file.write(5, 0x50);

        for _ in 0..program.len() {
            cpu.step().unwrap();
        }

        assert_eq!(cpu.register_file.read(1), 0x00);
        assert_eq!(cpu.register_file.read(2), 0x15);
        assert_eq!(cpu.register_file.read(4), 0x11);
        assert_eq!(cpu.register_file.read(6), 0x79);
        assert_eq!(cpu.register_file.read(7), 0x29);
    }

    #[test]
    fn csrrs_and_csrrc_always_read_even_with_rd_and_source_zero() {
        // Even with rd == x0 and rs1 == x0 (or imm == 0), ReadSet/ReadClear must
        // still perform the CSR read and trap on unimplemented CSRs.
        let cases = [
            csrrs(0, CSR_INVALID, 0),
            csrrc(0, CSR_INVALID, 0),
            csrrsi(0, CSR_INVALID, 0),
            csrrci(0, CSR_INVALID, 0),
        ];

        for instr in cases {
            let mut cpu = Cpu::new(&[instr], 0, 0, 1024).unwrap();
            assert!(matches!(
                cpu.step(),
                Err(CpuStepError::IllegalInstruction { .. })
            ));
        }
    }

    #[test]
    fn invalid_csr_trap_does_not_clobber_rd_or_advance_pc() {
        let program = [csrrw(1, CSR_INVALID, 2)];
        let mut cpu = Cpu::new(&program, 0, 0, 1024).unwrap();
        cpu.register_file.write(1, 0xDEAD_BEEF);
        cpu.register_file.write(2, 0x1234);

        assert!(matches!(
            cpu.step(),
            Err(CpuStepError::IllegalInstruction { pc: 0, .. })
        ));
        assert_eq!(cpu.register_file.read(1), 0xDEAD_BEEF);
        assert_eq!(cpu.pc, 0);
    }

    #[test]
    fn writing_reserved_frm_succeeds_then_traps_on_dyn_fp_op() {
        // fadd.s f0, f1, f2 with rm = DYN (0b111)
        let fadd_s_dyn = (2 << 20) | (1 << 15) | (0b111 << 12) | 0x53;
        let program = [
            csrrwi(0, CSR_FRM, 0b101), // reserved frm is legal to write via CSR
            csrrs(1, CSR_FRM, 0),      // reads back as 5
            fadd_s_dyn,                // traps when DYN consumes reserved frm
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1024).unwrap();

        cpu.step().unwrap();
        cpu.step().unwrap();
        assert_eq!(cpu.register_file.read(1), 0b101);

        assert!(matches!(
            cpu.step(),
            Err(CpuStepError::IllegalInstruction { .. })
        ));
    }
}

#[cfg(test)]
mod rv64gc_elf_test {
    use super::*;

    fn write_phdr(buf: &mut [u8], flags: u32, offset: u64, vaddr: u64, size: u64) {
        buf[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        buf[4..8].copy_from_slice(&flags.to_le_bytes());
        buf[8..16].copy_from_slice(&offset.to_le_bytes());
        buf[16..24].copy_from_slice(&vaddr.to_le_bytes());
        buf[24..32].copy_from_slice(&vaddr.to_le_bytes()); // p_paddr
        buf[32..40].copy_from_slice(&size.to_le_bytes()); // p_filesz
        buf[40..48].copy_from_slice(&size.to_le_bytes()); // p_memsz
        buf[48..56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align
    }

    fn build_rv64_elf(text_vaddr: u64, data_vaddr: u64, text: &[u8], data_size: usize) -> Vec<u8> {
        let mut elf = vec![0u8; 0x2000 + data_size];

        // 64-byte ELF64 header (little-endian, ET_EXEC, EM_RISCV)
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&243u16.to_le_bytes()); // EM_RISCV
        elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        elf[24..32].copy_from_slice(&text_vaddr.to_le_bytes()); // e_entry
        elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[48..52].copy_from_slice(&0x5u32.to_le_bytes()); // e_flags (RVC | D-ABI)
        elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

        write_phdr(&mut elf[64..120], 5, 0x1000, text_vaddr, text.len() as u64); // PF_R | PF_X
        write_phdr(&mut elf[120..176], 6, 0x2000, data_vaddr, data_size as u64); // PF_R | PF_W

        elf[0x1000..0x1000 + text.len()].copy_from_slice(text);

        elf
    }

    #[test]
    fn elf_rv64gc_all_extensions_end_to_end() {
        let mut code = Vec::new();
        let emit32 = |buf: &mut Vec<u8>, w: u32| buf.extend_from_slice(&w.to_le_bytes());
        let emit16 = |buf: &mut Vec<u8>, h: u16| buf.extend_from_slice(&h.to_le_bytes());

        // --- RV64I + RV64C (mixed 16/32-bit, straddling 2-byte boundaries) ---
        emit32(&mut code, 0x0000_2a37); // 0x1000: lui    x20, 2             -> x20 = 0x2000 (.data)
        emit16(&mut code, 0x42a9); // 0x1004: c.li   x5, 10             -> x5  = 10
        emit32(&mut code, 0xffd2_8313); // 0x1006: addi   x6, x5, -3         -> x6  = 7 (2-byte aligned!)
        emit16(&mut code, 0x929a); // 0x100a: c.add  x5, x6             -> x5  = 17
        emit32(&mut code, 0x0022_9393); // 0x100c: slli   x7, x5, 2          -> x7  = 68
        emit32(&mut code, 0x4053_043b); // 0x1010: subw   x8, x6, x5         -> x8  = -10

        // --- RV64M ---
        emit32(&mut code, 0x0262_84b3); // 0x1014: mul    x9, x5, x6         -> x9  = 119
        emit32(&mut code, 0x0264_c5b3); // 0x1018: div    x11, x9, x6        -> x11 = 17
        emit32(&mut code, 0x0263_e633); // 0x101c: rem    x12, x7, x6        -> x12 = 5

        // --- RV64I Loads/Stores + RV64A (AMO, LR, SC) ---
        emit32(&mut code, 0x009a_3023); // 0x1020: sd       x9, 0(x20)       -> mem[0x2000] = 119
        emit32(&mut code, 0x000a_3683); // 0x1024: ld       x13, 0(x20)      -> x13 = 119
        emit32(&mut code, 0x006a_372f); // 0x1028: amoadd.d x14, x6, (x20)   -> x14 = 119, mem[0x2000] = 126
        emit32(&mut code, 0x100a_37af); // 0x102c: lr.d     x15, (x20)       -> x15 = 126
        emit32(&mut code, 0x185a_382f); // 0x1030: sc.d     x16, x5, (x20)   -> x16 = 0, mem[0x2000] = 17

        // --- RV64F + RV64D + Zicsr ---
        emit32(&mut code, 0xd222_80d3); // 0x1034: fcvt.d.l f1, x5, rne      -> f1 = 17.0
        emit32(&mut code, 0xd223_0153); // 0x1038: fcvt.d.l f2, x6, rne      -> f2 = 7.0
        emit32(&mut code, 0x0a20_f1c3); // 0x103c: fmadd.d  f3, f1, f2, f1, dyn -> f3 = 136.0
        emit32(&mut code, 0x4011_8253); // 0x1040: fcvt.s.d f4, f3, rne      -> f4 = 136.0_f32
        emit32(&mut code, 0x1a20_82d3); // 0x1044: fdiv.d   f5, f1, f2, rne  -> inexact (sets fflags.NX)
        emit32(&mut code, 0x0010_2973); // 0x1048: csrrs    x18, fflags, x0  -> x18 = 1 (NX)
        emit32(&mut code, 0x003a_3427); // 0x104c: fsd      f3, 8(x20)       -> mem[0x2008] = 136.0
        emit32(&mut code, 0x008a_3307); // 0x1050: fld      f6, 8(x20)       -> f6 = 136.0
        emit32(&mut code, 0xc223_09d3); // 0x1054: fcvt.l.d x19, f6, rne     -> x19 = 136
        emit32(&mut code, 0xc002_0ad3); // 0x1058: fcvt.w.s x21, f4, rne     -> x21 = 136

        // --- Compressed branch + 2-byte-aligned JAL target ---
        emit16(&mut code, 0xe011); // 0x105c: c.bnez x8, +4             -> taken to 0x1060
        emit16(&mut code, 0x4981); // 0x105e: c.li   x19, 0             (skipped)
        emit32(&mut code, 0x0060_00ef); // 0x1060: jal    x1, +6             -> x1 = 0x1064, jump to 0x1066
        emit16(&mut code, 0x4a81); // 0x1064: c.li   x21, 0             (skipped)

        // --- Exit (SYS_exit = 93, status = 0) ---
        emit32(&mut code, 0x05d0_0893); // 0x1066: addi   x17, x0, 93        -> a7 = 93 (2-byte aligned!)
        emit16(&mut code, 0x4501); // 0x106a: c.li   x10, 0             -> a0 = 0
        emit32(&mut code, 0x0000_0073); // 0x106c: ecall

        let elf_bytes = build_rv64_elf(0x1000, 0x2000, &code, 64);

        let mut cpu = Cpu::from_elf(&elf_bytes, 1 << 20).unwrap();
        cpu.run().unwrap();

        // Verify integer, M, A, F, D, Zicsr, and C results
        assert_eq!(cpu.register_file.read(1), 0x1064); // jal link address
        assert_eq!(cpu.register_file.read(5), 17); // c.li + c.add
        assert_eq!(cpu.register_file.read(6), 7); // 2-byte-aligned addi
        assert_eq!(cpu.register_file.read(7), 68); // slli
        assert_eq!(cpu.register_file.read(8), (-10i64).cast_unsigned()); // subw sign-extension
        assert_eq!(cpu.register_file.read(9), 119); // mul
        assert_eq!(cpu.register_file.read(10), 0); // exit code (c.li)
        assert_eq!(cpu.register_file.read(11), 17); // div
        assert_eq!(cpu.register_file.read(12), 5); // rem
        assert_eq!(cpu.register_file.read(13), 119); // sd + ld
        assert_eq!(cpu.register_file.read(14), 119); // amoadd.d old value
        assert_eq!(cpu.register_file.read(15), 126); // lr.d saw updated value
        assert_eq!(cpu.register_file.read(16), 0); // sc.d succeeded
        assert_eq!(cpu.register_file.read(18), 1); // csrrs fflags (NX set by fdiv.d)
        assert_eq!(cpu.register_file.read(19), 136); // fmadd.d + fsd + fld + fcvt.l.d + c.bnez taken
        assert_eq!(cpu.register_file.read(21), 136); // fcvt.s.d + fcvt.w.s + jal taken

        assert_eq!(
            cpu.data_memory
                .read(0x2000, DataSize::DoubleWord, SignExtend::Zero)
                .unwrap(),
            17
        );
        assert_eq!(
            cpu.data_memory
                .read(0x2008, DataSize::DoubleWord, SignExtend::Zero)
                .unwrap(),
            136.0f64.to_bits()
        );
    }

    fn read_u64(dm: &DataMemory, addr: u64) -> u64 {
        dm.read(addr, DataSize::DoubleWord, SignExtend::Zero)
            .expect("valid doubleword read")
    }

    fn read_cstr(dm: &DataMemory, mut addr: u64) -> String {
        let mut bytes = Vec::new();
        loop {
            let byte = dm
                .read(addr, DataSize::Byte, SignExtend::Zero)
                .expect("valid byte read") as u8;
            if byte == 0 {
                break;
            }
            bytes.push(byte);
            addr += 1;
        }
        String::from_utf8(bytes).expect("valid UTF-8 argument string")
    }

    /// Builds a minimal valid RV64 ELF64 executable with a single PT_LOAD (PF_R | PF_X) segment.
    fn build_test_elf64(vaddr: u64, entry: u64, code: &[u8], mem_size: u64) -> Vec<u8> {
        let ehsize = 64u16;
        let phentsize = 56u16;
        let phoff = u64::from(ehsize);
        let p_offset = phoff + u64::from(phentsize);

        let mut elf = vec![0u8; p_offset as usize + code.len()];

        // ELF64 header
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[7] = 0; // ELFOSABI_SYSV
        elf[8] = 0; // EI_ABIVERSION
        elf[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[0x12..0x14].copy_from_slice(&0xf3u16.to_le_bytes()); // EM_RISCV
        elf[0x14..0x18].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        elf[0x18..0x20].copy_from_slice(&entry.to_le_bytes());
        elf[0x20..0x28].copy_from_slice(&phoff.to_le_bytes());
        elf[0x30..0x34].copy_from_slice(&0u32.to_le_bytes()); // e_flags
        elf[0x34..0x36].copy_from_slice(&ehsize.to_le_bytes());
        elf[0x36..0x38].copy_from_slice(&phentsize.to_le_bytes());
        elf[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

        // Program header (PT_LOAD, PF_R | PF_X)
        let ph = &mut elf[64..120];
        ph[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        ph[0x04..0x08].copy_from_slice(&0x5u32.to_le_bytes()); // PF_R | PF_X
        ph[0x08..0x10].copy_from_slice(&p_offset.to_le_bytes());
        ph[0x10..0x18].copy_from_slice(&vaddr.to_le_bytes());
        ph[0x18..0x20].copy_from_slice(&vaddr.to_le_bytes());
        ph[0x20..0x28].copy_from_slice(&(code.len() as u64).to_le_bytes());
        ph[0x28..0x30].copy_from_slice(&mem_size.to_le_bytes());
        ph[0x30..0x38].copy_from_slice(&0x1000u64.to_le_bytes());

        elf[p_offset as usize..].copy_from_slice(code);

        elf
    }

    fn read_auxv(dm: &DataMemory, mut addr: u64) -> Vec<(u64, u64)> {
        let mut entries = Vec::new();
        loop {
            let key = read_u64(dm, addr);
            let val = read_u64(dm, addr + 8);
            if key == 0 && val == 0 {
                break;
            }
            entries.push((key, val));
            addr += 16;
        }
        entries
    }

    #[test]
    fn linux_stack_lays_out_argc_argv_terminators_and_strings() {
        let ram_size = 0x1000;
        let max_vaddr = 0x100;
        let args = ["./emu", "hello", "world"];
        let dm = DataMemory::new(ram_size);

        let sp = Cpu::linux_stack(&dm, ram_size, 0, max_vaddr, None, &args).expect("stack fits");

        assert_eq!(sp % 16, 0);
        assert!(sp >= max_vaddr);

        // argc
        assert_eq!(read_u64(&dm, sp), 3);

        // argv pointers and NUL-terminated string payloads
        for (i, expected_arg) in args.iter().enumerate() {
            let ptr = read_u64(&dm, sp + 8 * (i as u64 + 1));
            assert!(ptr > sp && ptr < ram_size);
            assert_eq!(read_cstr(&dm, ptr), *expected_arg);
        }

        let auxv = read_auxv(&dm, sp + 0x30);
        assert!(auxv.contains(&(6, 4096))); // AT_PAGESZ
        assert!(auxv.contains(&(16, 0x112D))); // AT_HWCAP (RV64GC)
        assert!(auxv.contains(&(17, 100))); // AT_CLKTCK
    }

    #[test]
    fn linux_stack_handles_empty_args() {
        let ram_size = 0x1000;
        let dm = DataMemory::new(ram_size);

        let sp = Cpu::linux_stack(&dm, ram_size, 0, 0, None, &[]).expect("empty args fit");

        assert_eq!(sp % 16, 0);
        assert_eq!(read_u64(&dm, sp + 0x00), 0); // argc = 0
        assert_eq!(read_u64(&dm, sp + 0x08), 0); // argv[0] = NULL
        assert_eq!(read_u64(&dm, sp + 0x10), 0); // envp[0] = NULL
        let auxv = read_auxv(&dm, sp + 0x18);
        assert!(auxv.contains(&(6, 4096))); // AT_PAGESZ
        assert!(!auxv.is_empty());
    }

    #[test]
    fn linux_stack_maintains_16_byte_alignment_for_varied_arg_lengths() {
        let cases: &[&[&str]] = &[
            &[],
            &[""],
            &["a"],
            &["ab"],
            &["abc"],
            &["a", "bc"],
            &["a", "bc", "def"],
            &["", "x", "yz", "wxyz"],
        ];

        for args in cases {
            let ram_size = 0x1000;
            let dm = DataMemory::new(ram_size);
            let sp = Cpu::linux_stack(&dm, ram_size, 0, 0, None, args).expect("valid args");

            assert_eq!(sp % 16, 0, "sp not 16-byte aligned for {:?}", args);
            assert_eq!(read_u64(&dm, sp), args.len() as u64);

            for (i, expected) in args.iter().enumerate() {
                let ptr = read_u64(&dm, sp + 8 * (i as u64 + 1));
                assert_eq!(read_cstr(&dm, ptr), *expected);
            }
        }
    }

    #[test]
    fn rejects_interior_nul_bytes() {
        let dm = DataMemory::new(0x1000);
        assert_eq!(
            Cpu::linux_stack(&dm, 0x1000, 0, 0, None, &["ok", "bad\0arg"]),
            Err(CpuCreationError::InteriorNullArg)
        );

        let elf = build_test_elf64(0x100, 0x100, &[0x01, 0x00], 2);
        assert!(matches!(
            Cpu::from_elf_with_args(&elf, 0x1000, &["bad\0arg"]),
            Err(CpuCreationError::InteriorNullArg)
        ));
    }

    #[test]
    fn linux_stack_exact_oom_reports_exact_required_ram() {
        let args = ["hello_world"];
        let max_vaddr = 0x0F8;
        let dm = DataMemory::new(0x100);

        // 1. Capture the reported required size from an undersized RAM
        let required = match Cpu::linux_stack(&dm, 0x100, 0, max_vaddr, None, &args) {
            Err(CpuCreationError::OutOfRam {
                current: 0x100,
                required,
            }) => required,
            other => panic!("expected OutOfRam, got {:?}", other),
        };
        assert_eq!(required % 16, 0);

        // 2. One 16-byte step below `required` must still fail with the exact same `required`
        let dm_short = DataMemory::new(required - 16);
        assert_eq!(
            Cpu::linux_stack(&dm_short, required - 16, 0, max_vaddr, None, &args),
            Err(CpuCreationError::OutOfRam {
                current: required - 16,
                required,
            })
        );

        // 3. Exact `required` must succeed and land right on `min_sp` (0x100)
        let dm_exact = DataMemory::new(required);
        let sp = Cpu::linux_stack(&dm_exact, required, 0, max_vaddr, None, &args)
            .expect("exact required ram succeeds");
        assert_eq!(sp, 0x100);
        let ptr = read_u64(&dm_exact, sp + 8);
        assert_eq!(read_cstr(&dm_exact, ptr), "hello_world");
    }

    #[test]
    fn from_elf_with_args_sets_up_stack_and_protects_bss() {
        // Code: 2-byte c.nop at 0x1000, mem_size = 0x100 -> .bss covers 0x1002..0x1100
        let elf = build_test_elf64(0x1000, 0x1000, &[0x01, 0x00], 0x100);
        let args = ["guest", "--count", "42"];

        // 0x1110 leaves only 16 bytes above max_vaddr (0x1100), forcing OutOfRam
        let required = match Cpu::from_elf_with_args(&elf, 0x1110, &args) {
            Err(CpuCreationError::OutOfRam { current, required }) => {
                assert_eq!(current, 0x1110);
                assert!(required > current);
                required
            }
            other => panic!("expected OutOfRam, got {:?}", other),
        };

        // Retrying with the reported `required` size succeeds without touching .bss
        let cpu =
            Cpu::from_elf_with_args(&elf, required, &args).expect("exact required ram succeeds");

        let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
        assert_eq!(cpu.pc, 0x1000);
        assert_eq!(sp % 16, 0);
        assert!(sp >= 0x1100);

        // Verify .bss remained untouched (all zeroes)
        for addr in 0x1002..0x1100 {
            assert_eq!(
                cpu.data_memory.read(addr, DataSize::Byte, SignExtend::Zero),
                Ok(0)
            );
        }

        // Verify argc and argv round-trip
        assert_eq!(read_u64(&cpu.data_memory, sp), 3);
        for (i, expected) in args.iter().enumerate() {
            let ptr = read_u64(&cpu.data_memory, sp + 8 * (i as u64 + 1));
            assert_eq!(read_cstr(&cpu.data_memory, ptr), *expected);
        }
        assert_eq!(read_u64(&cpu.data_memory, sp + 32), 0); // argv terminator
        assert_eq!(read_u64(&cpu.data_memory, sp + 40), 0); // envp terminator
    }

    fn read_bytes(dm: &DataMemory, addr: u64, len: usize) -> Vec<u8> {
        (0..len as u64)
            .map(|off| {
                dm.read(addr + off, DataSize::Byte, SignExtend::Zero)
                    .expect("valid byte read") as u8
            })
            .collect()
    }

    fn auxv_from_stack(dm: &DataMemory, sp: u64) -> Vec<(u64, u64)> {
        let argc = read_u64(dm, sp);
        assert_eq!(read_u64(dm, sp + 8 * (argc + 1)), 0, "missing argv NULL");
        assert_eq!(read_u64(dm, sp + 8 * (argc + 2)), 0, "missing envp NULL");
        read_auxv(dm, sp + 8 * (argc + 3))
    }

    fn auxv_get(auxv: &[(u64, u64)], key: u64) -> u64 {
        auxv.iter()
            .find_map(|&(k, v)| (k == key).then_some(v))
            .unwrap_or_else(|| panic!("missing auxv key {key}"))
    }

    fn assert_auxv_well_formed(auxv: &[(u64, u64)]) {
        use std::collections::HashSet;

        assert_eq!(auxv.len(), 16, "expected 16 non-NULL auxv entries");
        let unique_keys: HashSet<u64> = auxv.iter().map(|&(k, _)| k).collect();
        assert_eq!(unique_keys.len(), auxv.len(), "duplicate auxv keys found");
    }

    fn write_phdr_full(
        buf: &mut [u8],
        flags: u32,
        offset: u64,
        vaddr: u64,
        file_size: u64,
        mem_size: u64,
    ) {
        buf[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        buf[4..8].copy_from_slice(&flags.to_le_bytes());
        buf[8..16].copy_from_slice(&offset.to_le_bytes());
        buf[16..24].copy_from_slice(&vaddr.to_le_bytes());
        buf[24..32].copy_from_slice(&vaddr.to_le_bytes());
        buf[32..40].copy_from_slice(&file_size.to_le_bytes());
        buf[40..48].copy_from_slice(&mem_size.to_le_bytes());
        buf[48..56].copy_from_slice(&0x1000u64.to_le_bytes());
    }

    /// Builds a 2-header RV64 ELF64 with:
    /// - PHDR 0 (PF_R): starts at file offset 0 -> `hdr_vaddr`, sized by `(hdr_filesz, hdr_memsz)`
    /// - PHDR 1 (PF_R | PF_X): starts at file offset 0x100 -> `text_vaddr`, holding `code`
    /// Program headers sit at file bytes `0x40..0xB0` (2 * 56 = 112 bytes).
    fn build_two_segment_elf64(
        hdr_vaddr: u64,
        hdr_filesz: u64,
        hdr_memsz: u64,
        text_vaddr: u64,
        code: &[u8],
    ) -> Vec<u8> {
        const TEXT_OFFSET: usize = 0x100;
        let mut elf = vec![0u8; TEXT_OFFSET + code.len()];

        // ELF64 header
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[0x12..0x14].copy_from_slice(&0xf3u16.to_le_bytes()); // EM_RISCV
        elf[0x14..0x18].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        elf[0x18..0x20].copy_from_slice(&text_vaddr.to_le_bytes()); // e_entry
        elf[0x20..0x28].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[0x34..0x36].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf[0x36..0x38].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

        write_phdr_full(&mut elf[64..120], 4, 0, hdr_vaddr, hdr_filesz, hdr_memsz); // PF_R
        write_phdr_full(
            &mut elf[120..176],
            5,
            TEXT_OFFSET as u64,
            text_vaddr,
            code.len() as u64,
            code.len() as u64,
        ); // PF_R | PF_X

        elf[TEXT_OFFSET..].copy_from_slice(code);
        elf
    }

    #[test]
    fn auxv_phdr_mapped_headers_point_to_live_program_header_table() {
        let elf = build_two_segment_elf64(0x1000, 0x100, 0x100, 0x2000, &[0x01, 0x00]);
        let cpu = Cpu::from_elf(&elf, 0x4000).expect("valid mapped-header ELF");

        let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
        let auxv = auxv_from_stack(&cpu.data_memory, sp);
        assert_auxv_well_formed(&auxv);

        let phdr = auxv_get(&auxv, 3); // AT_PHDR
        assert_eq!(phdr, 0x1040); // hdr_vaddr (0x1000) + e_phoff (0x40)
        assert_eq!(auxv_get(&auxv, 4), 56); // AT_PHENT
        assert_eq!(auxv_get(&auxv, 5), 2); // AT_PHNUM
        assert_eq!(auxv_get(&auxv, 9), 0x2000); // AT_ENTRY

        // Live guest memory at AT_PHDR must match the ELF's program header table byte-for-byte
        assert_eq!(read_bytes(&cpu.data_memory, phdr, 112), &elf[0x40..0xB0]);
    }

    #[test]
    fn auxv_phdr_zeroed_when_unmapped_partial_or_bss_only() {
        // 1. Headers not covered by any PT_LOAD (p_offset = 120)
        let unmapped = build_test_elf64(0x1000, 0x1000, &[0x01, 0x00], 0x100);
        // 2. Partial overlap: maps bytes 0..120 (only PHDR #0, truncates PHDR #1 at 120..176)
        let partial = build_two_segment_elf64(0x1000, 120, 120, 0x2000, &[0x01, 0x00]);
        // 3. Covered only by .bss: file_size stops at 64, mem_size extends to 0x100
        let bss_only = build_two_segment_elf64(0x1000, 64, 0x100, 0x2000, &[0x01, 0x00]);

        for (name, elf, expected_entry) in [
            ("unmapped", unmapped, 0x1000),
            ("partial", partial, 0x2000),
            ("bss_only", bss_only, 0x2000),
        ] {
            let cpu = Cpu::from_elf(&elf, 0x4000).expect(name);
            let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
            let auxv = auxv_from_stack(&cpu.data_memory, sp);
            assert_auxv_well_formed(&auxv);

            assert_eq!(auxv_get(&auxv, 3), 0, "{name}: AT_PHDR");
            assert_eq!(auxv_get(&auxv, 4), 0, "{name}: AT_PHENT");
            assert_eq!(auxv_get(&auxv, 5), 0, "{name}: AT_PHNUM");
            assert_eq!(auxv_get(&auxv, 9), expected_entry, "{name}: AT_ENTRY");
        }
    }

    #[test]
    fn auxv_random_places_16_nonzero_bytes_at_top_of_ram_without_overlap() {
        let expected_random: Vec<u8> = (1u8..=16).collect();

        for args in [&["a", "hello"][..], &[][..]] {
            let ram_size = 0x1000;
            let dm = DataMemory::new(ram_size);
            let sp =
                Cpu::linux_stack(&dm, ram_size, 0x1000, 0x100, None, args).expect("stack fits");
            let auxv = auxv_from_stack(&dm, sp);
            assert_auxv_well_formed(&auxv);

            let random_ptr = auxv_get(&auxv, 25); // AT_RANDOM
            assert_eq!(random_ptr, ram_size - 16);
            assert_eq!(random_ptr % 16, 0);

            let random_bytes = read_bytes(&dm, random_ptr, 16);
            assert_eq!(random_bytes, expected_random);
            assert!(random_bytes.iter().all(|&b| b != 0));

            // Every argv string + NUL must sit strictly below the random buffer
            for (i, arg) in args.iter().enumerate() {
                let arg_ptr = read_u64(&dm, sp + 8 * (i as u64 + 1));
                assert!(arg_ptr + arg.len() as u64 + 1 <= random_ptr);
                assert_eq!(read_cstr(&dm, arg_ptr), *arg);
            }
        }
    }

    #[test]
    fn auxv_execfn_tracks_argv0_and_empty_edge_cases() {
        // 1. Multiple arguments -> AT_EXECFN matches argv[0]
        let ram_size = 0x1000;
        let dm = DataMemory::new(ram_size);
        let sp = Cpu::linux_stack(
            &dm,
            ram_size,
            0x1000,
            0,
            None,
            &["/bin/hello", "--flag", "42"],
        )
        .unwrap();
        let auxv = auxv_from_stack(&dm, sp);
        let execfn = auxv_get(&auxv, 31); // AT_EXECFN
        assert_eq!(execfn, read_u64(&dm, sp + 8));
        assert_eq!(read_cstr(&dm, execfn), "/bin/hello");

        // 2. Empty args -> AT_EXECFN is 0
        let dm = DataMemory::new(ram_size);
        let sp = Cpu::linux_stack(&dm, ram_size, 0x1000, 0, None, &[]).unwrap();
        let auxv = auxv_from_stack(&dm, sp);
        assert_eq!(auxv_get(&auxv, 31), 0);

        // 3. Empty first string -> AT_EXECFN is non-zero and points at a real NUL byte
        let dm = DataMemory::new(ram_size);
        let sp = Cpu::linux_stack(&dm, ram_size, 0x1000, 0, None, &["", "second"]).unwrap();
        let auxv = auxv_from_stack(&dm, sp);
        let execfn = auxv_get(&auxv, 31);
        assert_ne!(execfn, 0);
        assert_eq!(execfn, read_u64(&dm, sp + 8));
        assert_eq!(read_cstr(&dm, execfn), "");

        // 4. Cpu::from_elf default argv[0] ("program")
        let elf = build_test_elf64(0x1000, 0x1000, &[0x01, 0x00], 2);
        let cpu = Cpu::from_elf(&elf, 0x4000).unwrap();
        let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
        let auxv = auxv_from_stack(&cpu.data_memory, sp);
        assert_eq!(read_cstr(&cpu.data_memory, auxv_get(&auxv, 31)), "program");
    }

    #[test]
    fn mapped_header_elf_exact_oom_preserves_phdr_and_footprint_is_phdr_invariant() {
        let elf = build_two_segment_elf64(0x1000, 0x100, 0x100, 0x2000, &[0x01, 0x00]);
        let args = ["guest", "--verbose"];

        // 0x2010 leaves 14 bytes above max_vaddr (0x2002), forcing OutOfRam
        let required = match Cpu::from_elf_with_args(&elf, 0x2010, &args) {
            Err(CpuCreationError::OutOfRam {
                current: 0x2010,
                required,
            }) => required,
            other => panic!("expected OutOfRam, got {:?}", other),
        };
        assert_eq!(required % 16, 0);

        // One 16-byte step below `required` must still fail with the exact same `required`
        assert!(matches!(
            Cpu::from_elf_with_args(&elf, required - 16, &args),
            Err(CpuCreationError::OutOfRam {
                current,
                required: r,
            }) if current == required - 16 && r == required
        ));

        // Exact `required` succeeds and keeps the mapped program headers intact
        let cpu =
            Cpu::from_elf_with_args(&elf, required, &args).expect("exact required ram succeeds");
        let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
        assert_eq!(sp, 0x3000); // min_sp = align_up_16(0x2002)
        let auxv = auxv_from_stack(&cpu.data_memory, sp);
        assert_auxv_well_formed(&auxv);
        assert_eq!(auxv_get(&auxv, 3), 0x1040);
        assert_eq!(read_bytes(&cpu.data_memory, 0x1040, 112), &elf[0x40..0xB0]);

        // Stack footprint is identical whether phdr is Some or None
        let dm_none = DataMemory::new(required);
        let dm_some = DataMemory::new(required);
        let sp_none = Cpu::linux_stack(&dm_none, required, 0x2000, 0x2002, None, &args).unwrap();
        let sp_some = Cpu::linux_stack(
            &dm_some,
            required,
            0x2000,
            0x2002,
            Some(ProgramHeaderInfo {
                vaddr: 0x1040,
                entry_size: 56,
                count: 2,
            }),
            &args,
        )
        .unwrap();
        assert_eq!(sp_none, sp_some);
    }
}

#[cfg(test)]
mod syscall_tests {
    use super::*;
    use crate::data_memory::{DataMemory, DataSize};
    use crate::register_file::RegisterFile;
    use tempfile::tempdir;

    const ECALL_INSN: u32 = 0x0000_0073;
    const ECALL_PC: u64 = 0x1000;

    const SYS_OPENAT: u64 = 56;
    const SYS_CLOSE: u64 = 57;
    const SYS_LSEEK: u64 = 62;
    const SYS_READ: u64 = 63;
    const SYS_WRITE: u64 = 64;
    const SYS_READV: u64 = 65;
    const SYS_WRITEV: u64 = 66;
    const SYS_EXIT_GROUP: u64 = 94;

    const AT_FDCWD: u64 = (-100i64).cast_unsigned();
    const UIO_MAXIOV: u64 = 1024;

    const O_RDWR: u64 = 2;
    const O_RDONLY: u64 = 0;
    const O_CREAT: u64 = 0o100;
    const O_TRUNC: u64 = 0o1000;

    const ARG_REGS: [u8; 6] = [
        RegisterFile::A0,
        RegisterFile::A1,
        RegisterFile::A2,
        RegisterFile::A3,
        RegisterFile::A4,
        RegisterFile::A5,
    ];

    fn make_ecall_cpu(ram_size: u64) -> Cpu {
        Cpu::new(&[ECALL_INSN], ECALL_PC, ECALL_PC, ram_size).unwrap()
    }

    /// Reset `pc` to the single `ecall` in `instruction_memory`, load a0..a5 and a7,
    /// step once, and return raw `a0`.
    fn run_ecall(cpu: &mut Cpu, num: u64, args: [u64; 6]) -> u64 {
        cpu.pc = ECALL_PC;

        for (reg, val) in ARG_REGS.into_iter().zip(args) {
            cpu.register_file.write(reg, val);
        }
        cpu.register_file.write(RegisterFile::A7, num);

        cpu.step().unwrap();
        cpu.register_file.read(RegisterFile::A0)
    }

    fn write_cstr(mem: &DataMemory, addr: u64, s: &str) {
        mem.write_bytes(addr, s.as_bytes()).unwrap();
        mem.write(addr + s.len() as u64, 0, DataSize::Byte).unwrap();
    }

    #[test]
    fn ecall_preserves_all_registers_except_a0_and_pc() {
        const SENTINEL: u64 = 0xDEAD_0000;
        let mut cpu = make_ecall_cpu(64 * 1024);

        for r in 1u8..32 {
            cpu.register_file.write(r, SENTINEL + r as u64);
        }

        let args = [
            999,
            cpu.register_file.read(RegisterFile::A1),
            cpu.register_file.read(RegisterFile::A2),
            cpu.register_file.read(RegisterFile::A3),
            cpu.register_file.read(RegisterFile::A4),
            cpu.register_file.read(RegisterFile::A5),
        ];

        let ret = run_ecall(&mut cpu, SYS_CLOSE, args);
        assert_eq!(ret, ErrNo::EBADF.to_syscall_ret());
        assert_eq!(cpu.pc, ECALL_PC + 4);
        assert_eq!(cpu.register_file.read(RegisterFile::ZERO), 0);
        assert_eq!(cpu.register_file.read(RegisterFile::A7), SYS_CLOSE);

        for r in 1u8..32 {
            if r == RegisterFile::A0 || r == RegisterFile::A7 {
                continue;
            }
            assert_eq!(
                cpu.register_file.read(r),
                SENTINEL + r as u64,
                "register x{r} was clobbered by ecall"
            );
        }
    }

    #[test]
    fn ecall_openat_write_lseek_read_roundtrip_and_efault() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("guest.txt");
        let ram_size = 64 * 1024;
        let mut cpu = make_ecall_cpu(ram_size);

        let path_addr = 0x2000;
        let wr_addr = 0x2400;
        let rd_addr = 0x2800;
        write_cstr(&cpu.data_memory, path_addr, file_path.to_str().unwrap());

        let payload = b"riscv64 ecall works";
        cpu.data_memory.write_bytes(wr_addr, payload).unwrap();

        let fd = run_ecall(
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD, path_addr, O_RDWR | O_CREAT | O_TRUNC, 0o644, 0, 0],
        );
        assert_eq!(fd, 3);

        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_WRITE,
                [fd, wr_addr, payload.len() as u64, 0, 0, 0]
            ),
            payload.len() as u64
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 0, 0, 0, 0]), 0);
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_READ,
                [fd, rd_addr, payload.len() as u64, 0, 0, 0]
            ),
            payload.len() as u64
        );

        let mut got = vec![0u8; payload.len()];
        cpu.data_memory.read_into(rd_addr, &mut got).unwrap();
        assert_eq!(got, payload);

        // Out-of-bounds pointers -> EFAULT
        let oob = 0xFFFF_FFFF;
        assert_eq!(
            run_ecall(&mut cpu, SYS_READ, [fd, oob, 16, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );
        assert_eq!(
            run_ecall(&mut cpu, SYS_OPENAT, [AT_FDCWD, oob, 0, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );

        // Unterminated C-string running off the end of RAM -> EFAULT
        let tail = ram_size - 16;
        cpu.data_memory.write_bytes(tail, &[b'a'; 16]).unwrap();
        assert_eq!(
            run_ecall(&mut cpu, SYS_OPENAT, [AT_FDCWD, tail, 0, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );

        assert_eq!(run_ecall(&mut cpu, SYS_CLOSE, [fd, 0, 0, 0, 0, 0]), 0);
    }

    #[test]
    fn ecall_writev_readv_iovcnt_boundaries_and_overflow() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("iov_bounds.bin");
        let mut cpu = make_ecall_cpu(128 * 1024);

        let path_addr = 0x2000;
        let data_addr = 0x3000;
        let rd_addr = 0x3400;
        let iov_addr = 0x4000;

        write_cstr(&cpu.data_memory, path_addr, file_path.to_str().unwrap());
        cpu.data_memory
            .write(data_addr, b'A' as u64, DataSize::Byte)
            .unwrap();

        let fd = run_ecall(
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD, path_addr, O_RDWR | O_CREAT | O_TRUNC, 0o644, 0, 0],
        );
        assert_eq!(fd, 3);

        // 1024 valid 1-byte iovecs (16 bytes each = 16 KiB)
        for i in 0..UIO_MAXIOV {
            let entry = iov_addr + i * 16;
            cpu.data_memory
                .write(entry, data_addr, DataSize::DoubleWord)
                .unwrap();
            cpu.data_memory
                .write(entry + 8, 1, DataSize::DoubleWord)
                .unwrap();
        }

        // iovcnt == 0 -> 0 bytes
        assert_eq!(
            run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, 0, 0, 0, 0]),
            0
        );

        // iovcnt == UIO_MAXIOV (1024, inclusive) -> succeeds with 1024 bytes
        assert_eq!(
            run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, UIO_MAXIOV, 0, 0, 0]),
            1024
        );

        // Seek back and verify scatter read via readv into two buffers
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 0, 0, 0, 0]), 0);
        cpu.data_memory
            .write(iov_addr, rd_addr, DataSize::DoubleWord)
            .unwrap();
        cpu.data_memory
            .write(iov_addr + 8, 4, DataSize::DoubleWord)
            .unwrap();
        cpu.data_memory
            .write(iov_addr + 16, rd_addr + 8, DataSize::DoubleWord)
            .unwrap();
        cpu.data_memory
            .write(iov_addr + 24, 4, DataSize::DoubleWord)
            .unwrap();
        assert_eq!(
            run_ecall(&mut cpu, SYS_READV, [fd, iov_addr, 2, 0, 0, 0]),
            8
        );

        let mut chunk = [0u8; 4];
        cpu.data_memory.read_into(rd_addr, &mut chunk).unwrap();
        assert_eq!(&chunk, b"AAAA");
        cpu.data_memory.read_into(rd_addr + 8, &mut chunk).unwrap();
        assert_eq!(&chunk, b"AAAA");

        // iovcnt == 1025, 64-bit -1, and 32-bit zero-extended -1 -> EINVAL
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_WRITEV,
                [fd, iov_addr, UIO_MAXIOV + 1, 0, 0, 0]
            ),
            ErrNo::EINVAL.to_syscall_ret()
        );
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_WRITEV,
                [fd, iov_addr, (-1i64).cast_unsigned(), 0, 0, 0]
            ),
            ErrNo::EINVAL.to_syscall_ret()
        );
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_WRITEV,
                [fd, iov_addr, u32::MAX as u64, 0, 0, 0]
            ),
            ErrNo::EINVAL.to_syscall_ret()
        );

        // Sum of iov_len overflowing isize::MAX -> EINVAL
        cpu.data_memory
            .write(iov_addr, data_addr, DataSize::DoubleWord)
            .unwrap();
        cpu.data_memory
            .write(iov_addr + 8, i64::MAX.cast_unsigned(), DataSize::DoubleWord)
            .unwrap();
        cpu.data_memory
            .write(iov_addr + 16, data_addr, DataSize::DoubleWord)
            .unwrap();
        cpu.data_memory
            .write(iov_addr + 24, 1, DataSize::DoubleWord)
            .unwrap();
        assert_eq!(
            run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, 2, 0, 0, 0]),
            ErrNo::EINVAL.to_syscall_ret()
        );
    }

    #[test]
    fn ecall_exit_group_returns_status() {
        let mut cpu = make_ecall_cpu(64 * 1024);
        cpu.register_file.write(RegisterFile::A0, 42);
        cpu.register_file.write(RegisterFile::A7, SYS_EXIT_GROUP);

        let outcome = cpu.step();

        assert_eq!(outcome, Ok(ExecutionResult::Exit(42)));
    }

    #[test]
    fn ecall_openat_dir_fd_relative_and_absolute() {
        let dir = tempdir().unwrap();
        let sub_dir = dir.path().join("sub");
        std::fs::create_dir(&sub_dir).unwrap();

        let mut cpu = make_ecall_cpu(64 * 1024);

        let dir_path_addr = 0x2000;
        let rel_path_addr = 0x2400;
        let abs_path_addr = 0x2800;
        let payload_addr = 0x2c00;

        write_cstr(&cpu.data_memory, dir_path_addr, sub_dir.to_str().unwrap());
        write_cstr(&cpu.data_memory, rel_path_addr, "nested.txt");

        let abs_file = dir.path().join("abs.txt");
        write_cstr(&cpu.data_memory, abs_path_addr, abs_file.to_str().unwrap());

        let payload = b"opened via dir_fd";
        cpu.data_memory.write_bytes(payload_addr, payload).unwrap();

        // Open directory FD (slot 3)
        let dir_fd = run_ecall(
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD, dir_path_addr, O_RDONLY, 0, 0, 0],
        );
        assert_eq!(dir_fd, 3);

        // Relative path resolved against dir_fd creates sub/nested.txt
        let rel_fd = run_ecall(
            &mut cpu,
            SYS_OPENAT,
            [
                dir_fd,
                rel_path_addr,
                O_RDWR | O_CREAT | O_TRUNC,
                0o644,
                0,
                0,
            ],
        );
        assert_eq!(rel_fd, 4);
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_WRITE,
                [rel_fd, payload_addr, payload.len() as u64, 0, 0, 0]
            ),
            payload.len() as u64
        );
        assert_eq!(run_ecall(&mut cpu, SYS_CLOSE, [rel_fd, 0, 0, 0, 0, 0]), 0);
        assert_eq!(std::fs::read(sub_dir.join("nested.txt")).unwrap(), payload);

        // Absolute path must ignore dir_fd completely — even an invalid FD (999)
        let abs_fd = run_ecall(
            &mut cpu,
            SYS_OPENAT,
            [999, abs_path_addr, O_RDWR | O_CREAT | O_TRUNC, 0o644, 0, 0],
        );
        assert_eq!(abs_fd, 4);
        assert_eq!(run_ecall(&mut cpu, SYS_CLOSE, [abs_fd, 0, 0, 0, 0, 0]), 0);
        assert!(abs_file.exists());

        assert_eq!(run_ecall(&mut cpu, SYS_CLOSE, [dir_fd, 0, 0, 0, 0, 0]), 0);
    }

    #[test]
    fn ecall_openat_dir_fd_errors() {
        let dir = tempdir().unwrap();
        let regular_file = dir.path().join("regular.txt");
        std::fs::write(&regular_file, b"not a dir").unwrap();

        let sub_dir = dir.path().join("closed_dir");
        std::fs::create_dir(&sub_dir).unwrap();

        let mut cpu = make_ecall_cpu(64 * 1024);

        let reg_path_addr = 0x2000;
        let dir_path_addr = 0x2400;
        let rel_path_addr = 0x2800;

        write_cstr(
            &cpu.data_memory,
            reg_path_addr,
            regular_file.to_str().unwrap(),
        );
        write_cstr(&cpu.data_memory, dir_path_addr, sub_dir.to_str().unwrap());
        write_cstr(&cpu.data_memory, rel_path_addr, "child.txt");

        // Unopened dir_fd with relative path -> EBADF
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_OPENAT,
                [999, rel_path_addr, O_RDONLY, 0, 0, 0]
            ),
            ErrNo::EBADF.to_syscall_ret()
        );

        // Negative dir_fd other than AT_FDCWD (-100) -> EBADF
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_OPENAT,
                [(-1i64).cast_unsigned(), rel_path_addr, O_RDONLY, 0, 0, 0]
            ),
            ErrNo::EBADF.to_syscall_ret()
        );

        // Closed dir_fd -> EBADF
        let closed_fd = run_ecall(
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD, dir_path_addr, O_RDONLY, 0, 0, 0],
        );
        assert_eq!(closed_fd, 3);
        assert_eq!(
            run_ecall(&mut cpu, SYS_CLOSE, [closed_fd, 0, 0, 0, 0, 0]),
            0
        );
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_OPENAT,
                [closed_fd, rel_path_addr, O_RDONLY, 0, 0, 0]
            ),
            ErrNo::EBADF.to_syscall_ret()
        );

        // Regular file FD used as dir_fd with relative path -> ENOTDIR
        let reg_fd = run_ecall(
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD, reg_path_addr, O_RDONLY, 0, 0, 0],
        );
        assert_eq!(reg_fd, 3);
        assert_eq!(
            run_ecall(
                &mut cpu,
                SYS_OPENAT,
                [reg_fd, rel_path_addr, O_RDONLY, 0, 0, 0]
            ),
            ErrNo::ENOTDIR.to_syscall_ret()
        );
        assert_eq!(run_ecall(&mut cpu, SYS_CLOSE, [reg_fd, 0, 0, 0, 0, 0]), 0);
    }

    const SYS_BRK: u64 = 214;

    /// Builds a minimal RV64 ET_EXEC ELF with a single `ecall` at `ECALL_PC` (`0x1000`).
    fn make_elf_ecall_cpu(ram_size: u64, mem_size: u64) -> Cpu {
        let code = ECALL_INSN.to_le_bytes();
        let p_offset = 120u64; // 64-byte header + 56-byte program header
        let mut elf = vec![0u8; p_offset as usize + code.len()];

        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[0x12..0x14].copy_from_slice(&0xf3u16.to_le_bytes()); // EM_RISCV
        elf[0x14..0x18].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        elf[0x18..0x20].copy_from_slice(&ECALL_PC.to_le_bytes()); // e_entry
        elf[0x20..0x28].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[0x34..0x36].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        elf[0x36..0x38].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

        let ph = &mut elf[64..120];
        ph[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        ph[0x04..0x08].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
        ph[0x08..0x10].copy_from_slice(&p_offset.to_le_bytes());
        ph[0x10..0x18].copy_from_slice(&ECALL_PC.to_le_bytes());
        ph[0x18..0x20].copy_from_slice(&ECALL_PC.to_le_bytes());
        ph[0x20..0x28].copy_from_slice(&(code.len() as u64).to_le_bytes());
        ph[0x28..0x30].copy_from_slice(&mem_size.to_le_bytes());
        ph[0x30..0x38].copy_from_slice(&PAGE_SIZE.to_le_bytes());

        elf[p_offset as usize..].copy_from_slice(&code);
        Cpu::from_elf(&elf, ram_size).unwrap()
    }

    fn assert_filled(dm: &DataMemory, addr: u64, len: usize, expected: u8) {
        let mut buf = vec![0u8; len];
        dm.read_into(addr, &mut buf).unwrap();
        assert!(
            buf.iter().all(|&b| b == expected),
            "expected 0x{expected:02x} across 0x{addr:x}..0x{:x}",
            addr + len as u64
        );
    }

    #[test]
    fn brk_flat_binary_returns_enosys() {
        let mut cpu = make_ecall_cpu(64 * 1024);

        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [0, 0, 0, 0, 0, 0]),
            ErrNo::ENOSYS.to_syscall_ret()
        );
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [0x4000, 0, 0, 0, 0, 0]),
            ErrNo::ENOSYS.to_syscall_ret()
        );
    }

    #[test]
    fn brk_page_aligns_start_and_enforces_floor() {
        // Unaligned max_vaddr (0x1004) rounds up to 0x2000
        let mut cpu = make_elf_ecall_cpu(0x8000, 4);
        let expected_start = 0x2000;
        assert!(cpu.register_file.read(RegisterFile::STACK_PTR) >= expected_start);

        // Query (0), values below start_brk, and equal to current all return start_brk
        for req in [0, 1, ECALL_PC, expected_start - 1, expected_start] {
            assert_eq!(
                run_ecall(&mut cpu, SYS_BRK, [req, 0, 0, 0, 0, 0]),
                expected_start,
                "unexpected result for brk(0x{req:x})"
            );
        }

        // Already page-aligned max_vaddr (0x1000 + 0x1000 = 0x2000) stays at 0x2000
        let mut aligned_cpu = make_elf_ecall_cpu(0x8000, PAGE_SIZE);
        assert_eq!(
            run_ecall(&mut aligned_cpu, SYS_BRK, [0, 0, 0, 0, 0, 0]),
            0x2000
        );
    }

    #[test]
    fn brk_grow_zeroes_only_new_range_including_unaligned() {
        let mut cpu = make_elf_ecall_cpu(0x8000, 4);
        let start_brk = 0x2000;
        let total_scratch = 0x400;

        // Fill heap area and memory above new_brk with sentinel 0xAA
        cpu.data_memory
            .write_bytes(start_brk, &vec![0xAA; total_scratch])
            .unwrap();

        // First growth (unaligned): only [start_brk, first) may be zeroed
        let first = start_brk + 17;
        assert_eq!(run_ecall(&mut cpu, SYS_BRK, [first, 0, 0, 0, 0, 0]), first);
        assert_filled(&cpu.data_memory, start_brk, 17, 0x00);
        assert_filled(&cpu.data_memory, first, total_scratch - 17, 0xAA);

        // Populate active heap, then grow again (unaligned across 8-byte slots)
        cpu.data_memory
            .write_bytes(start_brk, &vec![0x55; 17])
            .unwrap();
        let second = first + 23;
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [second, 0, 0, 0, 0, 0]),
            second
        );
        assert_filled(&cpu.data_memory, start_brk, 17, 0x55);
        assert_filled(&cpu.data_memory, first, 23, 0x00);
        assert_filled(&cpu.data_memory, second, total_scratch - 40, 0xAA);
    }

    #[test]
    fn brk_shrink_rezeroes_on_regrow_and_ignores_low_sp() {
        let mut cpu = make_elf_ecall_cpu(0x8000, 4);
        let start_brk = 0x2000;
        let high = start_brk + 0x200;
        let mid = start_brk + 0x80;

        assert_eq!(run_ecall(&mut cpu, SYS_BRK, [high, 0, 0, 0, 0, 0]), high);
        cpu.data_memory
            .write_bytes(start_brk, &vec![0xCC; 0x200])
            .unwrap();

        // Shrink to mid: keeps [start_brk, mid) intact
        assert_eq!(run_ecall(&mut cpu, SYS_BRK, [mid, 0, 0, 0, 0, 0]), mid);
        assert_filled(&cpu.data_memory, start_brk, 0x80, 0xCC);

        // Below-floor request leaves break at mid
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [start_brk - 1, 0, 0, 0, 0, 0]),
            mid
        );

        // Regrow to high: preserves [start_brk, mid) and re-zeroes [mid, high)
        assert_eq!(run_ecall(&mut cpu, SYS_BRK, [high, 0, 0, 0, 0, 0]), high);
        assert_filled(&cpu.data_memory, start_brk, 0x80, 0xCC);
        assert_filled(&cpu.data_memory, mid, 0x180, 0x00);

        // sp < STACK_GUARD: saturating_sub yields limit = 0 so growth fails without wrapping,
        // while shrinking still succeeds
        cpu.register_file
            .write(RegisterFile::STACK_PTR, STACK_GUARD - 16);
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [high + 0x100, 0, 0, 0, 0, 0]),
            high
        );
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [start_brk, 0, 0, 0, 0, 0]),
            start_brk
        );
    }

    #[test]
    fn brk_enforces_stack_guard_and_ram_ceiling() {
        let ram_size = 0x8000;
        let mut cpu = make_elf_ecall_cpu(ram_size, 4);
        let start_brk = 0x2000;
        let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
        let limit = sp - STACK_GUARD;
        let guard_len = STACK_GUARD as usize;

        // Protect guard zone [limit, sp) with a sentinel
        cpu.data_memory
            .write_bytes(limit, &vec![0xDD; guard_len])
            .unwrap();

        // Past guard limit fails and leaves break unchanged
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [limit + 1, 0, 0, 0, 0, 0]),
            start_brk
        );
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [u64::MAX, 0, 0, 0, 0, 0]),
            start_brk
        );

        // Exact guard limit succeeds; one byte past it still fails; guard bytes stay intact
        assert_eq!(run_ecall(&mut cpu, SYS_BRK, [limit, 0, 0, 0, 0, 0]), limit);
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [limit + 1, 0, 0, 0, 0, 0]),
            limit
        );
        assert_filled(&cpu.data_memory, limit, guard_len, 0xDD);

        // Push sp past RAM so end_addr() (bytes, not u64 slots) is the active ceiling
        cpu.register_file
            .write(RegisterFile::STACK_PTR, ram_size + 2 * STACK_GUARD);
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [ram_size + 1, 0, 0, 0, 0, 0]),
            limit
        );
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [ram_size, 0, 0, 0, 0, 0]),
            ram_size
        );
        assert_eq!(
            run_ecall(&mut cpu, SYS_BRK, [ram_size + 1, 0, 0, 0, 0, 0]),
            ram_size
        );
    }

    #[test]
    fn sc_permission_and_oob_preserve_reservation() {
        let program = [
            0x100a_37af, // lr.d x15, (x20)
            0x185a_382f, // sc.d x16, x5, (x20)
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        cpu.data_memory.set_test_regions(vec![
            (0x2000, 0x1000, Permissions::READ | Permissions::WRITE),
            // Gap at [0x3000, 0x4000)
            (0x4000, 0x1000, Permissions::READ | Permissions::WRITE),
        ]);
        cpu.register_file.write(20, 0x2000);
        cpu.register_file.write(5, 0x42);
        cpu.register_file.write(16, 0xdead);

        let expected_res = Some(ReservationSet {
            addr: 0x2000,
            size: DataSize::DoubleWord,
        });

        // Establish reservation, then make target read-only
        cpu.step().unwrap();
        assert_eq!(cpu.reservation_set, expected_res);
        cpu.data_memory.set_permissions(0x2000, Permissions::READ);

        // sc.d traps without advancing pc, clobbering rd, or consuming reservation
        assert_eq!(
            cpu.step(),
            Err(CpuStepError::DataMemory(AddrError::PermissionDenied {
                addr: 0x2000
            }))
        );
        assert_eq!(cpu.pc, 4);
        assert_eq!(cpu.register_file.read(16), 0xdead);
        assert_eq!(cpu.reservation_set, expected_res);

        // Alignment error takes precedence over permission error on a read-only region
        cpu.register_file.write(20, 0x2004);
        assert_eq!(
            cpu.step(),
            Err(CpuStepError::DataMemory(AddrError::Misaligned {
                addr: 0x2004,
                proper_align: 8
            }))
        );
        assert_eq!(cpu.pc, 4);
        assert_eq!(cpu.reservation_set, expected_res);

        // Restoring WRITE lets the preserved reservation succeed
        cpu.register_file.write(20, 0x2000);
        cpu.data_memory
            .set_permissions(0x2000, Permissions::READ | Permissions::WRITE);
        assert_eq!(cpu.step(), Ok(ExecutionResult::Continue));
        assert_eq!(cpu.register_file.read(16), 0);
        assert_eq!(
            cpu.data_memory
                .read(0x2000, DataSize::DoubleWord, SignExtend::Zero)
                .unwrap(),
            0x42
        );
        assert_eq!(cpu.reservation_set, None);

        // Out-of-range sc.d also leaves pc, rd, and reservation untouched
        cpu.pc = 0;
        cpu.step().unwrap();
        cpu.register_file.write(20, 0x3000);
        cpu.register_file.write(16, 0xbeef);
        assert_eq!(
            cpu.step(),
            Err(CpuStepError::DataMemory(AddrError::OutOfRange {
                addr: 0x3000
            }))
        );
        assert_eq!(cpu.pc, 4);
        assert_eq!(cpu.register_file.read(16), 0xbeef);
        assert_eq!(cpu.reservation_set, expected_res);
    }

    fn write_iovecs(mem: &DataMemory, addr: u64, vecs: &[(u64, u64)]) {
        for (i, &(base, len)) in vecs.iter().enumerate() {
            let entry = addr + (i as u64) * 16;
            mem.write(entry, base, DataSize::DoubleWord).unwrap();
            mem.write(entry + 8, len, DataSize::DoubleWord).unwrap();
        }
    }

    #[test]
    fn ecall_io_permissions_and_fd_cursor() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("perms.bin");
        let mut cpu = make_ecall_cpu(0x6000);
        cpu.data_memory.set_test_regions(vec![
            (0x1000, 0x1000, Permissions::READ | Permissions::WRITE), // path + iovecs
            (0x2000, 0x1000, Permissions::READ | Permissions::WRITE), // rw buffer
            (0x3000, 0x1000, Permissions::READ | Permissions::WRITE), // seeded, then R
            (0x4000, 0x1000, Permissions::WRITE),                     // wo buffer
                                                                      // Gap at [0x5000, 0x6000)
        ]);

        let path_addr = 0x1000;
        let iov_addr = 0x1800;
        let rw_addr = 0x2000;
        let ro_addr = 0x3000;
        let wo_addr = 0x4000;
        let gap_addr = 0x5000;

        write_cstr(&cpu.data_memory, path_addr, file_path.to_str().unwrap());
        cpu.data_memory.write_bytes(rw_addr, b"abcdefgh").unwrap();
        cpu.data_memory.write_bytes(ro_addr, b"readonly").unwrap();
        cpu.data_memory.set_permissions(ro_addr, Permissions::READ);

        let fd = run_ecall(
            &mut cpu,
            SYS_OPENAT,
            [AT_FDCWD, path_addr, O_RDWR | O_CREAT | O_TRUNC, 0o644, 0, 0],
        );

        // sys_write / sys_writev: READ-only succeeds; WRITE-only fails without advancing fd
        assert_eq!(run_ecall(&mut cpu, SYS_WRITE, [fd, ro_addr, 8, 0, 0, 0]), 8);
        assert_eq!(
            run_ecall(&mut cpu, SYS_WRITE, [fd, wo_addr, 4, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 8);

        write_iovecs(&cpu.data_memory, iov_addr, &[(ro_addr, 4), (wo_addr, 4)]);
        assert_eq!(
            run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, 2, 0, 0, 0]),
            4
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 12);

        write_iovecs(&cpu.data_memory, iov_addr, &[(wo_addr, 4)]);
        assert_eq!(
            run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, 1, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 12);

        // Crossing R -> W fails without advancing fd
        assert_eq!(
            run_ecall(&mut cpu, SYS_WRITE, [fd, 0x3ffe, 4, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 12);

        // sys_read: READ-only, gap, and RW->R fail before consuming bytes from fd
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 0, 0, 0, 0]), 0);
        assert_eq!(
            run_ecall(&mut cpu, SYS_READ, [fd, ro_addr, 4, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 0);

        assert_eq!(
            run_ecall(&mut cpu, SYS_READ, [fd, gap_addr, 4, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 0);

        cpu.data_memory.write_bytes(0x2ffe, &[0xaa, 0xaa]).unwrap();
        assert_eq!(
            run_ecall(&mut cpu, SYS_READ, [fd, 0x2ffe, 4, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 0);
        let mut edge = [0u8; 2];
        cpu.data_memory.read_into(0x2ffe, &mut edge).unwrap();
        assert_eq!(edge, [0xaa, 0xaa]);

        // sys_read into WRITE-only buffer succeeds
        assert_eq!(run_ecall(&mut cpu, SYS_READ, [fd, wo_addr, 4, 0, 0, 0]), 4);
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 4);
        cpu.data_memory.set_permissions(wo_addr, Permissions::READ);
        let mut got = [0u8; 4];
        cpu.data_memory.read_into(wo_addr, &mut got).unwrap();
        assert_eq!(&got, b"read");
        cpu.data_memory.set_permissions(wo_addr, Permissions::WRITE);

        // sys_readv: unwritable first iovec returns EFAULT without consuming fd
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 0, 0, 0, 0]), 0);
        write_iovecs(&cpu.data_memory, iov_addr, &[(ro_addr, 4), (rw_addr, 4)]);
        assert_eq!(
            run_ecall(&mut cpu, SYS_READV, [fd, iov_addr, 2, 0, 0, 0]),
            ErrNo::EFAULT.to_syscall_ret()
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 0);

        // sys_readv: unwritable second iovec keeps the first read and stops before advancing further
        write_iovecs(&cpu.data_memory, iov_addr, &[(rw_addr, 4), (ro_addr, 4)]);
        assert_eq!(
            run_ecall(&mut cpu, SYS_READV, [fd, iov_addr, 2, 0, 0, 0]),
            4
        );
        assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 4);
        let mut rw_buf = [0u8; 8];
        cpu.data_memory.read_into(rw_addr, &mut rw_buf).unwrap();
        assert_eq!(&rw_buf, b"readefgh");

        assert_eq!(run_ecall(&mut cpu, SYS_CLOSE, [fd, 0, 0, 0, 0, 0]), 0);
    }
}
