use std::{io::SeekFrom, path::PathBuf};

use crate::{
    data_memory::{DataMemory, DataSize, MemoryError, Permissions, SignExtend},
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
// RV64 Sv39 user-space bounds
const USER_MIN_ADDR: u64 = 0x0000_0001_0000; // 64 KiB null guard
const TASK_SIZE: u64 = 0x0040_0000_0000; // 256 GiB Sv39 ceiling
const MMAP_ALLOC_MIN: u64 = 0x0020_0000_0000; // above PIE + brk heap
const MMAP_ALLOC_MAX: u64 = 0x003f_0000_0000; // below stack guard + stack
const THREAD_ID: u64 = 1;
const ID: u64 = 1000;

const MAP_TYPE_MASK: u64 = 0x0f;
const MAP_SHARED: u64 = 0x01;
const MAP_PRIVATE: u64 = 0x02;
const MAP_SHARED_VALIDATE: u64 = 0x03;

bitflags::bitflags! {
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    struct MMapFlags: u64 {
        // Behavioral flags
        const FIXED           = 0x0000_0010;
        const ANONYMOUS       = 0x0000_0020;
        const FIXED_NOREPLACE = 0x0010_0000;

        // Hint / no-op flags commonly passed by libc and allocators
        const DENYWRITE       = 0x0000_0800;
        const EXECUTABLE      = 0x0000_1000;
        const LOCKED          = 0x0000_2000;
        const NORESERVE       = 0x0000_4000;
        const POPULATE        = 0x0000_8000;
        const NONBLOCK        = 0x0001_0000;
        const STACK           = 0x0002_0000;
    }
}

fn parse_mmap_flags(raw_flags: u64) -> Result<MMapFlags, ErrNo> {
    let map_type = raw_flags & MAP_TYPE_MASK;
    let modifiers = raw_flags & !MAP_TYPE_MASK;

    match map_type {
        MAP_SHARED | MAP_PRIVATE => Ok(MMapFlags::from_bits_truncate(modifiers)),
        MAP_SHARED_VALIDATE => MMapFlags::from_bits(modifiers).ok_or(ErrNo::EOPNOTSUPP),
        _ => Err(ErrNo::EINVAL),
    }
}

fn check_fixed_bounds(addr: u64, aligned_len: u64) -> Result<(), ErrNo> {
    if !addr.is_multiple_of(PAGE_SIZE) || addr < USER_MIN_ADDR {
        return Err(ErrNo::EINVAL);
    }

    match addr.checked_add(aligned_len) {
        Some(end) if end <= TASK_SIZE => Ok(()),
        _ => Err(ErrNo::ENOMEM),
    }
}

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
    DataMemory(MemoryError),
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
            Self::DataMemory(MemoryError::OutOfRange { addr }) => {
                write!(f, "memory out of range at address 0x{:x}", addr)
            }
            Self::DataMemory(MemoryError::Misaligned {
                value,
                proper_align,
            }) => write!(f, "value {} needs an alignment of {}", value, proper_align),
            Self::DataMemory(MemoryError::OutOfMemory {
                requested,
                available,
            }) => {
                write!(
                    f,
                    "oom: {} bytes requested when only {} available",
                    requested, available
                )
            }
            Self::DataMemory(MemoryError::InvalidRegionBounds { start, end }) => {
                write!(f, "invalid memory region from 0x{:x} to 0x{:x}", start, end)
            }
            Self::DataMemory(MemoryError::PermissionDenied { addr }) => {
                write!(f, "access permission denied at address 0x{:x}", addr,)
            }
            Self::DataMemory(MemoryError::Overlapping { addr }) => {
                write!(f, "overlapping memory region at 0x{:x}", addr)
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

impl From<MemoryError> for CpuStepError {
    fn from(value: MemoryError) -> Self {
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
    Memory(MemoryError),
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

impl From<MemoryError> for CpuCreationError {
    fn from(value: MemoryError) -> Self {
        Self::Memory(value)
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
            Self::Memory(reason) => write!(f, "invalid memory setup: {:?}", reason,),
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

fn read_iovecs(dm: &DataMemory, addr: u64, count: u64) -> Result<Vec<(u64, u64)>, ErrNo> {
    const UIO_MAXIOV: u64 = 1024;
    if count > UIO_MAXIOV {
        return Err(ErrNo::EINVAL);
    }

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

    #[cfg(test)]
    pub fn new(
        instructions: &[u32],
        pc: u64,
        virtual_address: u64,
        ram_size: u64,
    ) -> Result<Self, CpuCreationError> {
        let bytes: Vec<u8> = instructions.iter().flat_map(|w| w.to_le_bytes()).collect();

        Self::from_bytes(&bytes, pc, virtual_address, ram_size)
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
        let data_memory = DataMemory::single_region(ram_size)?;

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

        // TODO: use DataMemory::empty for dynamic loading
        let data_memory = DataMemory::single_region(ram_size)?;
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
        let oom_overflow = || CpuCreationError::OutOfRam {
            current: ram_size,
            required: u64::MAX,
        };

        let align_up_16 = |n: u64| n.checked_next_multiple_of(16).ok_or_else(oom_overflow);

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

            let len = (raw.len() as u64).checked_add(1).ok_or_else(oom_overflow)?;
            total_string_bytes = total_string_bytes
                .checked_add(len)
                .ok_or_else(oom_overflow)?;
        }

        let table_size = (8 + 8 * (args.len() + 1) + 8 + 16 * AUXV_LEN) as u64;
        let aligned_payload_bytes = total_string_bytes
            .checked_add(random_bytes.len() as _)
            .and_then(|n| n.checked_next_multiple_of(8))
            .ok_or_else(oom_overflow)?;
        let stack_footprint = align_up_16(
            aligned_payload_bytes
                .checked_add(table_size)
                .ok_or_else(oom_overflow)?,
        )?;
        let min_sp = align_up_16(stack_floor)?;
        let required = align_up_16(
            min_sp
                .checked_add(stack_footprint)
                .ok_or_else(oom_overflow)?,
        )?;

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
        const O_DIRECTORY: u32 = 0x10000;

        let create = (flags & O_CREAT) != 0;
        let excl = (flags & O_EXCL) != 0;
        let trunc = (flags & O_TRUNC) != 0;
        let append = (flags & O_APPEND) != 0;
        let directory = (flags & O_DIRECTORY) != 0;

        if directory && create {
            return Err(ErrNo::EISDIR);
        }

        #[cfg(unix)]
        let mode = self.register_file.read(RegisterFile::A3) as u32;

        let apply_mode = |opts: &mut std::fs::OpenOptions| {
            #[cfg(unix)]
            if create {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(mode & 0o777);
            }
        };

        let fd = if create && !file_mode.can_write() {
            if excl {
                let mut opts = std::fs::OpenOptions::new();
                opts.read(true).write(true).create_new(true);
                apply_mode(&mut opts);

                self.syscall_context.open(&path, opts, file_mode)?
            } else {
                let mut ro = std::fs::OpenOptions::new();
                ro.read(true);

                match self.syscall_context.open(&path, ro, file_mode) {
                    Ok(fd) => fd,
                    Err(ErrNo::ENOENT) => {
                        let mut opts = std::fs::OpenOptions::new();
                        opts.read(true).write(true).create_new(true);
                        apply_mode(&mut opts);

                        self.syscall_context.open(&path, opts, file_mode)?
                    }
                    Err(e) => return Err(e),
                }
            }
        } else {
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
            apply_mode(&mut opts);

            self.syscall_context.open(&path, opts, file_mode)?
        };

        if directory && self.syscall_context.dir_path(fd).is_err() {
            let _ = self.syscall_context.close(fd);

            return Err(ErrNo::ENOTDIR);
        }

        Ok(fd as _)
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

    fn sys_read(&mut self) -> Result<u64, ErrNo> {
        let mut scratch = [0u8; SYS_SCRATCH_SIZE];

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

    fn sys_write(&mut self) -> Result<u64, ErrNo> {
        let mut scratch = [0u8; SYS_SCRATCH_SIZE];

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

    fn sys_readv(&mut self) -> Result<u64, ErrNo> {
        let mut scratch = [0u8; SYS_SCRATCH_SIZE];

        let fd = self.register_file.read(RegisterFile::A0) as Fd;
        if !self.syscall_context.is_readable(fd) {
            return Err(ErrNo::EBADF);
        }

        let addr = self.register_file.read(RegisterFile::A1);
        let count = self.register_file.read(RegisterFile::A2);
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

    fn sys_writev(&mut self) -> Result<u64, ErrNo> {
        let mut scratch = [0u8; SYS_SCRATCH_SIZE];

        let fd = self.register_file.read(RegisterFile::A0) as Fd;
        if !self.syscall_context.is_writable(fd) {
            return Err(ErrNo::EBADF);
        }

        let addr = self.register_file.read(RegisterFile::A1);
        let count = self.register_file.read(RegisterFile::A2);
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

    fn sys_munmap(&mut self) -> Result<u64, ErrNo> {
        let addr = self.register_file.read(RegisterFile::A0);
        if !addr.is_multiple_of(PAGE_SIZE) {
            return Err(ErrNo::EINVAL);
        }

        let len = self.register_file.read(RegisterFile::A1);
        if len == 0 {
            return Err(ErrNo::EINVAL);
        }

        let aligned_len = len
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or(ErrNo::EINVAL)?;
        self.data_memory
            .unmap(addr, aligned_len)
            .map_err(|_| ErrNo::EINVAL)?;

        Ok(0)
    }

    fn sys_mmap(&mut self) -> Result<u64, ErrNo> {
        let offset = self.register_file.read(RegisterFile::A5);
        if !offset.is_multiple_of(PAGE_SIZE) {
            return Err(ErrNo::EINVAL);
        }

        let len = self.register_file.read(RegisterFile::A1);
        if len == 0 {
            return Err(ErrNo::EINVAL);
        }
        let aligned_len = len
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or(ErrNo::ENOMEM)?;

        let prot = self.register_file.read(RegisterFile::A2);
        let prot_bits = u8::try_from(prot).map_err(|_| ErrNo::EINVAL)?;
        let permissions = Permissions::from_bits(prot_bits).ok_or(ErrNo::EINVAL)?;

        let flags = self.register_file.read(RegisterFile::A3);
        let flags = parse_mmap_flags(flags)?;
        if !flags.contains(MMapFlags::ANONYMOUS) {
            // TODO: for dyanmic linking
            return Err(ErrNo::ENOSYS);
        }

        let addr = self.register_file.read(RegisterFile::A0);

        if flags.contains(MMapFlags::FIXED_NOREPLACE) {
            check_fixed_bounds(addr, aligned_len)?;

            return match self.data_memory.map(addr, aligned_len, permissions) {
                Ok(()) => Ok(addr),
                Err(MemoryError::Overlapping { .. }) => Err(ErrNo::EEXIST),
                Err(_) => Err(ErrNo::ENOMEM),
            };
        }

        if flags.contains(MMapFlags::FIXED) {
            check_fixed_bounds(addr, aligned_len)?;

            return self
                .data_memory
                .map_fixed(addr, aligned_len, permissions)
                .map(|()| addr)
                .map_err(|_| ErrNo::ENOMEM);
        }

        if addr != 0 {
            let hint = addr & !(PAGE_SIZE - 1);
            let in_user_space = hint >= USER_MIN_ADDR
                && hint
                    .checked_add(aligned_len)
                    .is_some_and(|end| end <= TASK_SIZE);

            if in_user_space {
                match self.data_memory.map(hint, aligned_len, permissions) {
                    Ok(()) => return Ok(hint),
                    Err(MemoryError::Overlapping { .. }) => {}
                    Err(_) => return Err(ErrNo::ENOMEM),
                }
            }
        }

        self.data_memory
            .map_anywhere(
                aligned_len,
                permissions,
                MMAP_ALLOC_MIN,
                MMAP_ALLOC_MAX,
                PAGE_SIZE,
            )
            .map_err(|_| ErrNo::ENOMEM)
    }

    fn sys_mprotect(&mut self) -> Result<u64, ErrNo> {
        let addr = self.register_file.read(RegisterFile::A0);
        if !addr.is_multiple_of(PAGE_SIZE) {
            return Err(ErrNo::EINVAL);
        }

        let prot = self.register_file.read(RegisterFile::A2);
        let prot_bits = u8::try_from(prot).map_err(|_| ErrNo::EINVAL)?;
        let permissions = Permissions::from_bits(prot_bits).ok_or(ErrNo::EINVAL)?;

        let len = self.register_file.read(RegisterFile::A1);
        if len == 0 {
            return Ok(0);
        }

        let aligned_len = len
            .checked_next_multiple_of(PAGE_SIZE)
            .ok_or(ErrNo::ENOMEM)?;

        match self.data_memory.protect(addr, aligned_len, permissions) {
            Err(_) => Err(ErrNo::ENOMEM),
            Ok(()) => Ok(0),
        }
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

        // https://syscall.sh/riscv64/
        // https://www.chromium.org/chromium-os/developer-library/reference/linux-constants/errnos/
        let result = match sys {
            29 => self.sys_ioctl(),
            56 => self.sys_openat(),
            57 => self.sys_close(),
            62 => self.sys_lseek(),
            63 => self.sys_read(),
            64 => self.sys_write(),
            65 => self.sys_readv(),
            66 => self.sys_writev(),
            93 | 94 => {
                let status_code = self.register_file.read(RegisterFile::A0);

                return Ok(ExecutionResult::Exit(status_code as _));
            }
            96 => self.sys_set_tid_address(),
            214 => self.sys_brk(),
            215 => self.sys_munmap(),
            222 => self.sys_mmap(),
            226 => self.sys_mprotect(),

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
                self.reservation_set = None;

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
    use std::collections::HashSet;
    use tempfile::tempdir;

    /// Shared encoders, memory helpers, and a single reusable ELF64 builder.
    mod helpers {
        use super::*;

        pub const ECALL: u32 = 0x0000_0073;
        pub const EBREAK: u32 = 0x0010_0073;
        pub const ECALL_PC: u64 = 0x1000;

        pub const CSR_FFLAGS: u16 = 0x001;
        pub const CSR_FRM: u16 = 0x002;
        pub const CSR_FCSR: u16 = 0x003;
        pub const CSR_INVALID: u16 = 0x999;

        pub const SYS_IOCTL: u64 = 29;
        pub const SYS_OPENAT: u64 = 56;
        pub const SYS_CLOSE: u64 = 57;
        pub const SYS_LSEEK: u64 = 62;
        pub const SYS_READ: u64 = 63;
        pub const SYS_WRITE: u64 = 64;
        pub const SYS_READV: u64 = 65;
        pub const SYS_WRITEV: u64 = 66;
        pub const SYS_EXIT: u64 = 93;
        pub const SYS_EXIT_GROUP: u64 = 94;
        pub const SYS_SET_TID_ADDRESS: u64 = 96;
        pub const SYS_BRK: u64 = 214;
        pub const SYS_MUNMAP: u64 = 215;
        pub const SYS_MMAP: u64 = 222;
        pub const SYS_MPROTECT: u64 = 226;

        pub const AT_FDCWD: u64 = (-100i64).cast_unsigned();
        pub const UIO_MAXIOV: u64 = 1024;
        pub const O_RDONLY: u64 = 0;
        pub const O_RDWR: u64 = 2;
        pub const O_CREAT: u64 = 0o100;
        pub const O_EXCL: u64 = 0o200;
        pub const O_TRUNC: u64 = 0o1000;
        pub const O_DIRECTORY: u64 = 0x10000;
        pub const PROT_NONE: u64 = 0x0;
        pub const PROT_READ: u64 = 0x1;
        pub const PROT_WRITE: u64 = 0x2;
        pub const PROT_EXEC: u64 = 0x4;

        const ARG_REGS: [u8; 6] = [
            RegisterFile::A0,
            RegisterFile::A1,
            RegisterFile::A2,
            RegisterFile::A3,
            RegisterFile::A4,
            RegisterFile::A5,
        ];

        // --- RISC-V 32-bit instruction encoders ---

        pub const fn r_type(
            opcode: u32,
            rd: u8,
            funct3: u32,
            rs1: u8,
            rs2: u8,
            funct7: u32,
        ) -> u32 {
            (funct7 << 25)
                | ((rs2 as u32) << 20)
                | ((rs1 as u32) << 15)
                | (funct3 << 12)
                | ((rd as u32) << 7)
                | opcode
        }

        pub const fn i_type(opcode: u32, rd: u8, funct3: u32, rs1: u8, imm: i32) -> u32 {
            (((imm as u32) & 0xfff) << 20)
                | ((rs1 as u32) << 15)
                | (funct3 << 12)
                | ((rd as u32) << 7)
                | opcode
        }

        pub const fn s_type(opcode: u32, funct3: u32, rs1: u8, rs2: u8, imm: i32) -> u32 {
            let u = imm as u32;
            (((u >> 5) & 0x7f) << 25)
                | ((rs2 as u32) << 20)
                | ((rs1 as u32) << 15)
                | (funct3 << 12)
                | ((u & 0x1f) << 7)
                | opcode
        }

        pub const fn b_type(funct3: u32, rs1: u8, rs2: u8, imm: i32) -> u32 {
            let u = imm as u32;
            (((u >> 12) & 1) << 31)
                | (((u >> 5) & 0x3f) << 25)
                | ((rs2 as u32) << 20)
                | ((rs1 as u32) << 15)
                | (funct3 << 12)
                | (((u >> 1) & 0xf) << 8)
                | (((u >> 11) & 1) << 7)
                | 0x63
        }

        pub const fn csr_insn(csr: u16, src: u8, funct3: u32, rd: u8) -> u32 {
            (((csr as u32) & 0xfff) << 20)
                | (((src as u32) & 0x1f) << 15)
                | ((funct3 & 0x7) << 12)
                | (((rd as u32) & 0x1f) << 7)
                | 0x73
        }

        pub const fn csrrw(rd: u8, csr: u16, rs1: u8) -> u32 {
            csr_insn(csr, rs1, 0b001, rd)
        }
        pub const fn csrrs(rd: u8, csr: u16, rs1: u8) -> u32 {
            csr_insn(csr, rs1, 0b010, rd)
        }
        pub const fn csrrc(rd: u8, csr: u16, rs1: u8) -> u32 {
            csr_insn(csr, rs1, 0b011, rd)
        }
        pub const fn csrrwi(rd: u8, csr: u16, uimm: u8) -> u32 {
            csr_insn(csr, uimm, 0b101, rd)
        }
        pub const fn csrrsi(rd: u8, csr: u16, uimm: u8) -> u32 {
            csr_insn(csr, uimm, 0b110, rd)
        }
        pub const fn csrrci(rd: u8, csr: u16, uimm: u8) -> u32 {
            csr_insn(csr, uimm, 0b111, rd)
        }

        pub const fn amo_insn(funct5: u32, width_f3: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
            r_type(0x2f, rd, width_f3, rs1, rs2, funct5 << 2)
        }

        // --- DataMemory & syscall helpers ---

        pub fn read_u64(dm: &DataMemory, addr: u64) -> u64 {
            dm.read(addr, DataSize::DoubleWord, SignExtend::Zero)
                .expect("valid doubleword read")
        }

        pub fn read_bytes(dm: &DataMemory, addr: u64, len: usize) -> Vec<u8> {
            let mut buf = vec![0u8; len];
            dm.read_into(addr, &mut buf).expect("valid byte read");
            buf
        }

        pub fn read_cstr(dm: &DataMemory, mut addr: u64) -> String {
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
            String::from_utf8(bytes).expect("valid UTF-8 string")
        }

        pub fn write_cstr(dm: &DataMemory, addr: u64, s: &str) {
            dm.write_bytes(addr, s.as_bytes()).unwrap();
            dm.write(addr + s.len() as u64, 0, DataSize::Byte).unwrap();
        }

        pub fn write_iovecs(dm: &DataMemory, addr: u64, vecs: &[(u64, u64)]) {
            for (i, &(base, len)) in vecs.iter().enumerate() {
                let entry = addr + (i as u64) * 16;
                dm.write(entry, base, DataSize::DoubleWord).unwrap();
                dm.write(entry + 8, len, DataSize::DoubleWord).unwrap();
            }
        }

        pub fn assert_filled(dm: &DataMemory, addr: u64, len: usize, expected: u8) {
            let buf = read_bytes(dm, addr, len);
            assert!(
                buf.iter().all(|&b| b == expected),
                "expected 0x{expected:02x} across 0x{addr:x}..0x{:x}",
                addr + len as u64
            );
        }

        pub fn auxv_from_stack(dm: &DataMemory, sp: u64) -> Vec<(u64, u64)> {
            let argc = read_u64(dm, sp);
            assert_eq!(read_u64(dm, sp + 8 * (argc + 1)), 0, "missing argv NULL");
            assert_eq!(read_u64(dm, sp + 8 * (argc + 2)), 0, "missing envp NULL");

            let mut addr = sp + 8 * (argc + 3);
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

        pub fn auxv_get(auxv: &[(u64, u64)], key: u64) -> u64 {
            auxv.iter()
                .find_map(|&(k, v)| (k == key).then_some(v))
                .unwrap_or_else(|| panic!("missing auxv key {key}"))
        }

        pub fn assert_auxv_well_formed(auxv: &[(u64, u64)]) {
            assert_eq!(auxv.len(), 16, "expected 16 non-NULL auxv entries");
            let unique_keys: HashSet<u64> = auxv.iter().map(|&(k, _)| k).collect();
            assert_eq!(unique_keys.len(), auxv.len(), "duplicate auxv keys found");
        }

        pub fn make_ecall_cpu(ram_size: u64) -> Cpu {
            Cpu::new(&[ECALL], ECALL_PC, ECALL_PC, ram_size).unwrap()
        }

        pub fn make_mmap_cpu(max_bytes: u64) -> Cpu {
            let mut cpu = make_ecall_cpu(0);
            cpu.data_memory = DataMemory::empty(max_bytes);

            cpu
        }

        pub fn make_elf_ecall_cpu(ram_size: u64, mem_size: u64) -> Cpu {
            let elf = ElfBuilder::new(ECALL_PC)
                .add_load(5, ECALL_PC, &ECALL.to_le_bytes(), mem_size, PAGE_SIZE)
                .build();
            Cpu::from_elf(&elf, ram_size).unwrap()
        }

        pub fn run_ecall(cpu: &mut Cpu, num: u64, args: [u64; 6]) -> u64 {
            cpu.pc = ECALL_PC;
            for (reg, val) in ARG_REGS.into_iter().zip(args) {
                cpu.register_file.write(reg, val);
            }
            cpu.register_file.write(RegisterFile::A7, num);
            cpu.step().unwrap();
            cpu.register_file.read(RegisterFile::A0)
        }

        // --- Unified ELF64 builder ---

        struct PhdrSpec {
            p_type: u32,
            flags: u32,
            vaddr: u64,
            data: Option<Vec<u8>>, // None => explicit file offset/size (e.g. mapped-header PHDR)
            explicit_offset: u64,
            file_size: u64,
            mem_size: u64,
            align: u64,
        }

        pub struct ElfBuilder {
            e_type: u16,
            e_flags: u32,
            entry: u64,
            phdrs: Vec<PhdrSpec>,
        }

        impl ElfBuilder {
            pub fn new(entry: u64) -> Self {
                Self {
                    e_type: 2, // ET_EXEC
                    e_flags: 0,
                    entry,
                    phdrs: Vec::new(),
                }
            }

            pub fn e_type(mut self, e_type: u16) -> Self {
                self.e_type = e_type;
                self
            }

            pub fn e_flags(mut self, e_flags: u32) -> Self {
                self.e_flags = e_flags;
                self
            }

            /// Appends a PT_LOAD segment whose bytes are placed sequentially after the PHDR table.
            pub fn add_load(
                mut self,
                flags: u32,
                vaddr: u64,
                data: &[u8],
                mem_size: u64,
                align: u64,
            ) -> Self {
                self.phdrs.push(PhdrSpec {
                    p_type: 1,
                    flags,
                    vaddr,
                    data: Some(data.to_vec()),
                    explicit_offset: 0,
                    file_size: data.len() as u64,
                    mem_size,
                    align,
                });
                self
            }

            /// Appends a PT_LOAD segment referencing an explicit file offset (e.g. offset 0 to map ELF headers).
            pub fn add_raw_load(
                mut self,
                flags: u32,
                file_offset: u64,
                vaddr: u64,
                file_size: u64,
                mem_size: u64,
                align: u64,
            ) -> Self {
                self.phdrs.push(PhdrSpec {
                    p_type: 1,
                    flags,
                    vaddr,
                    data: None,
                    explicit_offset: file_offset,
                    file_size,
                    mem_size,
                    align,
                });
                self
            }

            /// Appends a non-PT_LOAD program header (e.g. PT_INTERP = 3).
            pub fn add_phdr_type(mut self, p_type: u32) -> Self {
                self.phdrs.push(PhdrSpec {
                    p_type,
                    flags: 0,
                    vaddr: 0,
                    data: None,
                    explicit_offset: 0,
                    file_size: 0,
                    mem_size: 0,
                    align: 0,
                });
                self
            }

            pub fn build(&self) -> Vec<u8> {
                const EHSIZE: usize = 64;
                const PHENTSIZE: usize = 56;

                let ph_table_end = EHSIZE + self.phdrs.len() * PHENTSIZE;
                // Place payloads at least past all raw-mapped header ranges
                let mut payload_cursor = ph_table_end.max(
                    self.phdrs
                        .iter()
                        .filter(|p| p.data.is_none())
                        .map(|p| (p.explicit_offset + p.file_size) as usize)
                        .max()
                        .unwrap_or(0),
                );
                // Align payload start to 0x100 for readable offsets
                payload_cursor = payload_cursor.next_multiple_of(0x100);

                let mut offsets = Vec::with_capacity(self.phdrs.len());
                for ph in &self.phdrs {
                    if let Some(ref data) = ph.data {
                        offsets.push(payload_cursor as u64);
                        payload_cursor += data.len();
                    } else {
                        offsets.push(ph.explicit_offset);
                    }
                }

                let mut elf = vec![0u8; payload_cursor];
                elf[0..4].copy_from_slice(b"\x7fELF");
                elf[4] = 2; // ELFCLASS64
                elf[5] = 1; // ELFDATA2LSB
                elf[6] = 1; // EV_CURRENT
                elf[0x10..0x12].copy_from_slice(&self.e_type.to_le_bytes());
                elf[0x12..0x14].copy_from_slice(&0xf3u16.to_le_bytes()); // EM_RISCV
                elf[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
                elf[0x18..0x20].copy_from_slice(&self.entry.to_le_bytes());
                elf[0x20..0x28].copy_from_slice(&(EHSIZE as u64).to_le_bytes());
                elf[0x30..0x34].copy_from_slice(&self.e_flags.to_le_bytes());
                elf[0x34..0x36].copy_from_slice(&(EHSIZE as u16).to_le_bytes());
                elf[0x36..0x38].copy_from_slice(&(PHENTSIZE as u16).to_le_bytes());
                elf[0x38..0x3a].copy_from_slice(&(self.phdrs.len() as u16).to_le_bytes());

                for (i, (ph, &off)) in self.phdrs.iter().zip(&offsets).enumerate() {
                    let base = EHSIZE + i * PHENTSIZE;
                    let entry = &mut elf[base..base + PHENTSIZE];
                    entry[0..4].copy_from_slice(&ph.p_type.to_le_bytes());
                    entry[4..8].copy_from_slice(&ph.flags.to_le_bytes());
                    entry[8..16].copy_from_slice(&off.to_le_bytes());
                    entry[16..24].copy_from_slice(&ph.vaddr.to_le_bytes());
                    entry[24..32].copy_from_slice(&ph.vaddr.to_le_bytes());
                    entry[32..40].copy_from_slice(&ph.file_size.to_le_bytes());
                    entry[40..48].copy_from_slice(&ph.mem_size.to_le_bytes());
                    entry[48..56].copy_from_slice(&ph.align.to_le_bytes());

                    if let Some(ref data) = ph.data {
                        let start = off as usize;
                        elf[start..start + data.len()].copy_from_slice(data);
                    }
                }

                elf
            }
        }
    }

    mod isa {
        use super::helpers::*;
        use super::*;

        #[test]
        fn creation_and_stack_init() {
            assert_eq!(
                Cpu::from_flat_binary(&[], 18).unwrap_err(),
                CpuCreationError::RamMisalign
            );

            let cpu = Cpu::from_flat_binary(&[0x01, 0x00], 0x1000).unwrap();
            assert_eq!(cpu.register_file.read(RegisterFile::STACK_PTR), 0x1000);
            assert_eq!(cpu.pc, 0);
        }

        #[test]
        fn illegal_compressed_returns_error() {
            let mut cpu = Cpu::new(&[0x0000_0000], 0, 0, 0x1000).unwrap();
            assert!(matches!(
                cpu.step(),
                Err(CpuStepError::IllegalInstruction { pc: 0, .. })
            ));
            assert_eq!(cpu.pc, 0);
        }

        #[test]
        #[should_panic]
        fn unsupported_32bit_instruction_panics() {
            let mut cpu = Cpu::new(&[0x0000_7003], 0, 0, 0x1000).unwrap();
            let _ = cpu.step();
        }

        #[test]
        fn rv64i_alu_word_shifts_and_upper_immediates() {
            let program = [
                0xfff0_0093, // addi x1, x0, -1
                0x0010_811b, // addiw x2, x1, 1 -> 0
                0x8000_01b7, // lui x3, 0x80000 -> 0xffffffff_80000000
                0xfff1_821b, // addiw x4, x3, -1 -> 0x00000000_7fffffff
                0xff00_0293, // addi x5, x0, -16
                0x0020_0313, // addi x6, x0, 2
                0x0062_d3bb, // srlw x7, x5, x6 -> 0x3ffffffc
                0x4062_d43b, // sraw x8, x5, x6 -> -4
                0x0062_a4b3, // slt x9, x5, x6 -> 1
                0x0062_b533, // sltu x10, x5, x6 -> 0
                0x0000_1597, // auipc x11, 0x1 -> pc (40) + 0x1000 = 0x1028
            ];
            let mut cpu = Cpu::new(&program, 0, 0, 0x1000).unwrap();
            cpu.run_test(program.len()).unwrap();

            assert_eq!(cpu.register_file.read(2), 0);
            assert_eq!(cpu.register_file.read(4), 0x7fff_ffff);
            assert_eq!(cpu.register_file.read(7), 0x3fff_fffc);
            assert_eq!(cpu.register_file.read(8), (-4i64).cast_unsigned());
            assert_eq!(cpu.register_file.read(9), 1);
            assert_eq!(cpu.register_file.read(10), 0);
            assert_eq!(cpu.register_file.read(11), 0x1028);
        }

        #[test]
        fn rv64m_mul_high_div_rem_edge_cases() {
            // x1 = i64::MIN, x2 = -1, x3 = 0, x4 = i32::MIN (sign-extended), x5 = 0x8000_0003
            let program = [
                r_type(0x33, 10, 1, 1, 2, 1), // mulh   x10, i64::MIN, -1 -> 0 (high 64 of +2^63)
                r_type(0x33, 11, 2, 2, 2, 1), // mulhsu x11, -1 (signed), u64::MAX (unsigned) -> -1
                r_type(0x33, 12, 3, 2, 2, 1), // mulhu  x12, u64::MAX, u64::MAX -> u64::MAX - 1
                r_type(0x33, 13, 4, 1, 3, 1), // div    x13, x1, 0 -> -1
                r_type(0x33, 14, 4, 1, 2, 1), // div    x14, i64::MIN, -1 -> i64::MIN
                r_type(0x33, 15, 5, 1, 3, 1), // divu   x15, x1, 0 -> u64::MAX
                r_type(0x33, 16, 6, 1, 3, 1), // rem    x16, x1, 0 -> x1
                r_type(0x33, 17, 6, 1, 2, 1), // rem    x17, i64::MIN, -1 -> 0
                r_type(0x33, 18, 7, 1, 3, 1), // remu   x18, x1, 0 -> x1
                r_type(0x3b, 19, 4, 4, 2, 1), // divw   x19, i32::MIN, -1 -> signext(i32::MIN)
                r_type(0x3b, 20, 6, 4, 2, 1), // remw   x20, i32::MIN, -1 -> 0
                r_type(0x3b, 21, 5, 5, 3, 1), // divuw  x21, x5, 0 -> u64::MAX
                r_type(0x3b, 22, 7, 5, 3, 1), // remuw  x22, x5, 0 -> signext(0x8000_0003)
            ];
            let mut cpu = Cpu::new(&program, 0, 0, 0x1000).unwrap();
            cpu.register_file.write(1, i64::MIN.cast_unsigned());
            cpu.register_file.write(2, u64::MAX);
            cpu.register_file.write(3, 0);
            cpu.register_file.write(4, 0x1234_5678_8000_0000);
            cpu.register_file.write(5, 0x1234_5678_8000_0003);

            cpu.run_test(program.len()).unwrap();

            assert_eq!(cpu.register_file.read(10), 0);
            assert_eq!(cpu.register_file.read(11), u64::MAX);
            assert_eq!(cpu.register_file.read(12), u64::MAX - 1);
            assert_eq!(cpu.register_file.read(13), u64::MAX);
            assert_eq!(cpu.register_file.read(14), i64::MIN.cast_unsigned());
            assert_eq!(cpu.register_file.read(15), u64::MAX);
            assert_eq!(cpu.register_file.read(16), i64::MIN.cast_unsigned());
            assert_eq!(cpu.register_file.read(17), 0);
            assert_eq!(cpu.register_file.read(18), i64::MIN.cast_unsigned());
            assert_eq!(cpu.register_file.read(19), 0xffff_ffff_8000_0000);
            assert_eq!(cpu.register_file.read(20), 0);
            assert_eq!(cpu.register_file.read(21), u64::MAX);
            assert_eq!(cpu.register_file.read(22), 0xffff_ffff_8000_0003);
        }

        #[test]
        fn branches_jumps_and_ebreak() {
            let program = [
                i_type(0x13, 1, 0, 0, -1), // 0x00: addi x1, x0, -1
                i_type(0x13, 2, 0, 0, 1),  // 0x04: addi x2, x0, 1
                b_type(0b110, 1, 2, 12),   // 0x08: bltu x1, x2, +12 (not taken)
                b_type(0b101, 1, 2, 12),   // 0x0c: bge  x1, x2, +12 (not taken: -1 < 1)
                b_type(0b111, 1, 2, 8),    // 0x10: bgeu x1, x2, +8  (taken -> 0x18)
                i_type(0x13, 3, 0, 0, 99), // 0x14: skipped
                b_type(0b000, 1, 1, 8),    // 0x18: beq  x1, x1, +8  (taken -> 0x20)
                i_type(0x13, 3, 0, 0, 99), // 0x1c: skipped
                i_type(0x13, 4, 0, 0, 44), // 0x20: addi x4, x0, 0x2c
                i_type(0x67, 4, 0, 4, 1),  // 0x24: jalr x4, 1(x4) (rd==rs1: target=0x2c, x4=0x28)
                i_type(0x13, 3, 0, 0, 99), // 0x28: skipped
                EBREAK,                    // 0x2c: breakpoint (advances pc -> 0x30)
                i_type(0x13, 5, 0, 0, 7),  // 0x30: addi x5, x0, 7
            ];
            let mut cpu = Cpu::new(&program, 0, 0, 0x1000).unwrap();

            assert_eq!(cpu.run(), Ok(ExecutionResult::Breakpoint));
            assert_eq!(cpu.pc, 0x30);
            assert_eq!(cpu.register_file.read(3), 0);
            assert_eq!(cpu.register_file.read(4), 0x28);

            // Stepping after breakpoint resumes cleanly
            assert_eq!(cpu.step(), Ok(ExecutionResult::Continue));
            assert_eq!(cpu.register_file.read(5), 7);
        }

        #[test]
        fn loads_stores_unaligned_and_oob() {
            let program = [
                i_type(0x13, 1, 0, 0, 0x80), // addi x1, x0, 0x80
                s_type(0x23, 0, 0, 1, 5),    // sb x1, 5(x0) (unaligned ok)
                i_type(0x03, 2, 0, 0, 5),    // lb x2, 5(x0) -> -128
                i_type(0x03, 3, 4, 0, 5),    // lbu x3, 5(x0) -> 128
                s_type(0x23, 2, 0, 1, 5),    // sw x1, 5(x0) (unaligned word ok)
                i_type(0x03, 4, 2, 0, 5),    // lw x4, 5(x0) -> 0x80
                i_type(0x03, 5, 2, 0, 16),   // lw x5, 16(x0) -> OOB
            ];
            let mut cpu = Cpu::new(&program, 0, 0, 16).unwrap();
            for _ in 0..6 {
                cpu.step().unwrap();
            }
            assert_eq!(cpu.register_file.read(2), (-128i64).cast_unsigned());
            assert_eq!(cpu.register_file.read(3), 0x80);
            assert_eq!(cpu.register_file.read(4), 0x80);

            assert_eq!(
                cpu.step(),
                Err(CpuStepError::DataMemory(MemoryError::OutOfRange {
                    addr: 16
                }))
            );
        }

        #[test]
        fn amo_all_ops_word_sign_ext_and_reservation_invalidation() {
            // Seed mem[0x100] (word) = 0x8000_0005 (-2147483643_i32), x1 = 0x100, x2 = 10
            let program = [
                amo_insn(0x10, 0b010, 10, 1, 2), // amomin.w  x10, x2, (x1) -> keeps 0x8000_0005 (signed min)
                amo_insn(0x18, 0b010, 11, 1, 2), // amominu.w x11, x2, (x1) -> writes 10 (unsigned min)
                amo_insn(0x14, 0b010, 12, 1, 3), // amomax.w  x12, x3 (-5), (x1) -> keeps 10
                amo_insn(0x1c, 0b010, 13, 1, 3), // amomaxu.w x13, x3 (0xffff_fffb), (x1) -> writes -5
                amo_insn(0x01, 0b010, 14, 1, 2), // amoswap.w x14, x2 (10), (x1) -> writes 10
                amo_insn(0x04, 0b010, 15, 1, 2), // amoxor.w  x15, x2 (10), (x1) -> writes 0
                amo_insn(0x08, 0b010, 16, 1, 2), // amoor.w   x16, x2 (10), (x1) -> writes 10
                amo_insn(0x0c, 0b010, 17, 1, 4), // amoand.w  x17, x4 (6),  (x1) -> writes 2
            ];
            let mut cpu = Cpu::new(&program, 0, 0, 0x1000).unwrap();
            cpu.data_memory
                .write(0x100, 0x8000_0005, DataSize::Word)
                .unwrap();
            cpu.register_file.write(1, 0x100);
            cpu.register_file.write(2, 10);
            cpu.register_file.write(3, (-5i64).cast_unsigned());
            cpu.register_file.write(4, 6);

            cpu.run_test(program.len()).unwrap();

            assert_eq!(cpu.register_file.read(10), 0xffff_ffff_8000_0005);
            assert_eq!(cpu.register_file.read(11), 0xffff_ffff_8000_0005);
            assert_eq!(cpu.register_file.read(12), 10);
            assert_eq!(cpu.register_file.read(13), 10);
            assert_eq!(cpu.register_file.read(14), (-5i64).cast_unsigned());
            assert_eq!(cpu.register_file.read(15), 10);
            assert_eq!(cpu.register_file.read(16), 0);
            assert_eq!(cpu.register_file.read(17), 10);
            assert_eq!(
                cpu.data_memory
                    .read(0x100, DataSize::Word, SignExtend::Zero)
                    .unwrap(),
                2
            );

            // Reservation invalidation: mismatched size, intervening store, and ecall
            let res_prog = [
                amo_insn(0x02, 0b011, 5, 1, 0), // 0x00: lr.d x5, (x1)
                amo_insn(0x03, 0b010, 6, 1, 2), // 0x04: sc.w x6, x2, (x1) -> fails (width mismatch) & clears
                amo_insn(0x03, 0b011, 7, 1, 2), // 0x08: sc.d x7, x2, (x1) -> fails (cleared by failed sc.w)
                amo_insn(0x02, 0b011, 5, 1, 0), // 0x0c: lr.d x5, (x1)
                s_type(0x23, 2, 1, 2, 8),       // 0x10: sw   x2, 8(x1) -> clears reservation
                amo_insn(0x03, 0b011, 8, 1, 2), // 0x14: sc.d x8, x2, (x1) -> fails
                amo_insn(0x02, 0b011, 5, 1, 0), // 0x18: lr.d x5, (x1)
                ECALL,                          // 0x1c: SYS_set_tid_address -> clears reservation
                amo_insn(0x03, 0b011, 9, 1, 2), // 0x20: sc.d x9, x2, (x1) -> fails
            ];
            let mut cpu = Cpu::new(&res_prog, 0, 0, 0x1000).unwrap();
            cpu.register_file.write(1, 0x100);
            cpu.register_file.write(2, 0x42);
            cpu.register_file
                .write(RegisterFile::A7, SYS_SET_TID_ADDRESS);

            cpu.run_test(res_prog.len()).unwrap();
            assert_eq!(cpu.register_file.read(6), 1);
            assert_eq!(cpu.register_file.read(7), 1);
            assert_eq!(cpu.register_file.read(8), 1);
            assert_eq!(cpu.register_file.read(9), 1);
        }

        #[test]
        fn sc_permission_and_oob_preserve_reservation() {
            let program = [
                amo_insn(0x02, 0b011, 15, 20, 0), // lr.d x15, (x20)
                amo_insn(0x03, 0b011, 16, 20, 5), // sc.d x16, x5, (x20)
            ];
            let mut cpu = Cpu::new(&program, 0, 0, 0x1000).unwrap();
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

            cpu.step().unwrap();
            assert_eq!(cpu.reservation_set, expected_res);
            cpu.data_memory.set_permissions(0x2000, Permissions::READ);

            // Permission fault leaves pc, rd, and reservation untouched
            assert_eq!(
                cpu.step(),
                Err(CpuStepError::DataMemory(MemoryError::PermissionDenied {
                    addr: 0x2000
                }))
            );
            assert_eq!(cpu.pc, 4);
            assert_eq!(cpu.register_file.read(16), 0xdead);
            assert_eq!(cpu.reservation_set, expected_res);

            // Misalignment takes precedence over permission
            cpu.register_file.write(20, 0x2004);
            assert_eq!(
                cpu.step(),
                Err(CpuStepError::DataMemory(MemoryError::Misaligned {
                    value: 0x2004,
                    proper_align: 8
                }))
            );
            assert_eq!(cpu.reservation_set, expected_res);

            // Restoring WRITE lets preserved reservation succeed
            cpu.register_file.write(20, 0x2000);
            cpu.data_memory
                .set_permissions(0x2000, Permissions::READ | Permissions::WRITE);
            assert_eq!(cpu.step(), Ok(ExecutionResult::Continue));
            assert_eq!(cpu.register_file.read(16), 0);
            assert_eq!(read_u64(&cpu.data_memory, 0x2000), 0x42);
            assert_eq!(cpu.reservation_set, None);

            // OOB fault also preserves reservation
            cpu.pc = 0;
            cpu.step().unwrap();
            cpu.register_file.write(20, 0x3000);
            cpu.register_file.write(16, 0xbeef);
            assert_eq!(
                cpu.step(),
                Err(CpuStepError::DataMemory(MemoryError::OutOfRange {
                    addr: 0x3000
                }))
            );
            assert_eq!(cpu.pc, 4);
            assert_eq!(cpu.register_file.read(16), 0xbeef);
            assert_eq!(cpu.reservation_set, expected_res);
        }
    }

    mod fpu_and_csr {
        use super::helpers::*;
        use super::*;

        #[test]
        fn fpu_raw_transfer_vs_nan_unboxing_on_compute() {
            // f2 holds an improperly NaN-boxed single (upper 32 bits = 0x1234_5678, low = -1.0f32)
            let bad_box = 0x1234_5678_bf80_0000u64;
            let program = [
                s_type(0x27, 0b010, 1, 2, 0), // fsw      f2, 0(x1)    (raw low 32 bits)
                r_type(0x53, 3, 0b000, 2, 0, 0x70), // fmv.x.w  x3, f2       (raw sign-extended)
                r_type(0x53, 4, 0b001, 2, 0, 0x70), // fclass.s x4, f2       (unboxes -> qNaN = 1<<9)
                r_type(0x53, 5, 0b000, 2, 2, 0x10), // fsgnj.s  f5, f2, f2   (unboxes -> canonical qNaN)
            ];
            let mut cpu = Cpu::new(&program, 0, 0, 0x1000).unwrap();
            cpu.register_file.write(1, 0x100);
            cpu.fpu.write_raw(2, bad_box);

            cpu.run_test(program.len()).unwrap();

            assert_eq!(
                cpu.data_memory
                    .read(0x100, DataSize::Word, SignExtend::Zero)
                    .unwrap(),
                0xbf80_0000
            );
            assert_eq!(cpu.register_file.read(3), 0xffff_ffff_bf80_0000);
            assert_eq!(cpu.register_file.read(4), 1 << 9);
            assert_eq!(cpu.fpu.read_raw(5), 0xffff_ffff_7fc0_0000);
        }

        #[test]
        fn csr_fcsr_aliasing_bit_ops_and_atomicity() {
            let program = [
                csrrw(2, CSR_FCSR, 1),   // fcsr = x1 & 0xff = 0x6a (frm=3, fflags=0x0a), x2 = 0
                csrrs(3, CSR_FRM, 0),    // x3 = 3
                csrrs(4, CSR_FFLAGS, 0), // x4 = 0x0a
                csrrwi(5, CSR_FRM, 0b11101), // frm = 5, fflags unchanged, x5 = 3
                csrrwi(6, CSR_FFLAGS, 0x1f), // fflags = 0x1f, frm unchanged, x6 = 0x0a
                csrrs(7, CSR_FCSR, 0),   // x7 = 0xbf
                csrrw(8, CSR_FCSR, 8),   // atomic swap when rd == rs1 (x8: 0x42 <-> 0xbf)
                csrrsi(9, CSR_FFLAGS, 0x05), // set bits in fflags (0x02 -> 0x07), x9 = 0x02
                csrrci(10, CSR_FFLAGS, 0x03), // clear bits in fflags (0x07 -> 0x04), x10 = 0x07
                csrrs(11, CSR_FCSR, 0),  // x11 = (2 << 5) | 0x04 = 0x44
            ];
            let mut cpu = Cpu::new(&program, 0, 0, 0x1000).unwrap();
            cpu.register_file.write(1, 0xffff_ffff_ffff_ff6a);
            cpu.register_file.write(8, 0x42);

            cpu.run_test(program.len()).unwrap();

            assert_eq!(cpu.register_file.read(2), 0x00);
            assert_eq!(cpu.register_file.read(3), 0b011);
            assert_eq!(cpu.register_file.read(4), 0x0a);
            assert_eq!(cpu.register_file.read(5), 0b011);
            assert_eq!(cpu.register_file.read(6), 0x0a);
            assert_eq!(cpu.register_file.read(7), 0xbf);
            assert_eq!(cpu.register_file.read(8), 0xbf);
            assert_eq!(cpu.register_file.read(9), 0x02);
            assert_eq!(cpu.register_file.read(10), 0x07);
            assert_eq!(cpu.register_file.read(11), 0x44);
        }

        #[test]
        fn csr_traps_preserve_state_and_reserved_frm_traps_on_dyn() {
            // Invalid CSR must trap across all ops (including rd == x0 and rs1/uimm == 0)
            for instr in [
                csrrw(0, CSR_INVALID, 1),
                csrrw(1, CSR_INVALID, 2),
                csrrs(0, CSR_INVALID, 0),
                csrrc(0, CSR_INVALID, 0),
                csrrsi(0, CSR_INVALID, 0),
                csrrci(0, CSR_INVALID, 0),
            ] {
                let mut cpu = Cpu::new(&[instr], 0, 0, 0x1000).unwrap();
                cpu.register_file.write(1, 0xdead_beef);
                assert!(matches!(
                    cpu.step(),
                    Err(CpuStepError::IllegalInstruction { pc: 0, .. })
                ));
                assert_eq!(cpu.register_file.read(1), 0xdead_beef);
                assert_eq!(cpu.pc, 0);
            }

            // Reserved frm is legal to write via CSR, then traps when consumed by DYN FP op
            let fadd_s_dyn = r_type(0x53, 0, 0b111, 1, 2, 0x00);
            let mut cpu = Cpu::new(&[csrrwi(0, CSR_FRM, 0b101), fadd_s_dyn], 0, 0, 0x1000).unwrap();
            cpu.fpu.write_raw(0, 0x1111_2222_3333_4444);
            cpu.step().unwrap();
            assert!(matches!(
                cpu.step(),
                Err(CpuStepError::IllegalInstruction { pc: 4, .. })
            ));
            assert_eq!(cpu.fpu.read_raw(0), 0x1111_2222_3333_4444);
            assert_eq!(cpu.pc, 4);
        }
    }

    mod elf_and_stack {
        use super::helpers::*;
        use super::*;

        #[test]
        fn elf_rv64gc_all_extensions_end_to_end() {
            let mut code = Vec::new();
            let emit32 = |buf: &mut Vec<u8>, w: u32| buf.extend_from_slice(&w.to_le_bytes());
            let emit16 = |buf: &mut Vec<u8>, h: u16| buf.extend_from_slice(&h.to_le_bytes());

            // RV64I + RV64C (mixed 16/32-bit straddling 2-byte boundaries)
            emit32(&mut code, 0x0000_2a37); // 0x1000: lui    x20, 2          -> 0x2000
            emit16(&mut code, 0x42a9); // 0x1004: c.li   x5, 10
            emit32(&mut code, 0xffd2_8313); // 0x1006: addi   x6, x5, -3        -> 7 (2-byte aligned)
            emit16(&mut code, 0x929a); // 0x100a: c.add  x5, x6            -> 17
            emit32(&mut code, 0x0022_9393); // 0x100c: slli   x7, x5, 2         -> 68
            emit32(&mut code, 0x4053_043b); // 0x1010: subw   x8, x6, x5        -> -10
            // RV64M
            emit32(&mut code, 0x0262_84b3); // 0x1014: mul    x9, x5, x6        -> 119
            emit32(&mut code, 0x0264_c5b3); // 0x1018: div    x11, x9, x6       -> 17
            emit32(&mut code, 0x0263_e633); // 0x101c: rem    x12, x7, x6       -> 5
            // RV64I + RV64A
            emit32(&mut code, 0x009a_3023); // 0x1020: sd       x9, 0(x20)
            emit32(&mut code, 0x000a_3683); // 0x1024: ld       x13, 0(x20)     -> 119
            emit32(&mut code, 0x006a_372f); // 0x1028: amoadd.d x14, x6, (x20)  -> 119, mem=126
            emit32(&mut code, 0x100a_37af); // 0x102c: lr.d     x15, (x20)      -> 126
            emit32(&mut code, 0x185a_382f); // 0x1030: sc.d     x16, x5, (x20)  -> 0, mem=17
            // RV64F + RV64D + Zicsr
            emit32(&mut code, 0xd222_80d3); // 0x1034: fcvt.d.l f1, x5, rne     -> 17.0
            emit32(&mut code, 0xd223_0153); // 0x1038: fcvt.d.l f2, x6, rne     -> 7.0
            emit32(&mut code, 0x0a20_f1c3); // 0x103c: fmadd.d  f3, f1, f2, f1  -> 136.0
            emit32(&mut code, 0x4011_8253); // 0x1040: fcvt.s.d f4, f3, rne     -> 136.0f32
            emit32(&mut code, 0x1a20_82d3); // 0x1044: fdiv.d   f5, f1, f2, rne -> NX
            emit32(&mut code, 0x0010_2973); // 0x1048: csrrs    x18, fflags, x0 -> 1
            emit32(&mut code, 0x003a_3427); // 0x104c: fsd      f3, 8(x20)
            emit32(&mut code, 0x008a_3307); // 0x1050: fld      f6, 8(x20)
            emit32(&mut code, 0xc223_09d3); // 0x1054: fcvt.l.d x19, f6, rne    -> 136
            emit32(&mut code, 0xc002_0ad3); // 0x1058: fcvt.w.s x21, f4, rne    -> 136
            // Compressed branch + 2-byte-aligned JAL + Exit
            emit16(&mut code, 0xe011); // 0x105c: c.bnez x8, +4 -> 0x1060
            emit16(&mut code, 0x4981); // 0x105e: skipped
            emit32(&mut code, 0x0060_00ef); // 0x1060: jal x1, +6 -> x1=0x1064, pc=0x1066
            emit16(&mut code, 0x4a81); // 0x1064: skipped
            emit32(&mut code, 0x05d0_0893); // 0x1066: addi a7, x0, 93
            emit16(&mut code, 0x4501); // 0x106a: c.li a0, 0
            emit32(&mut code, ECALL); // 0x106c: ecall

            let elf = ElfBuilder::new(0x1000)
                .e_flags(0x5) // RVC | D-ABI
                .add_load(5, 0x1000, &code, code.len() as u64, PAGE_SIZE)
                .add_load(6, 0x2000, &[], 64, PAGE_SIZE)
                .build();

            let mut cpu = Cpu::from_elf(&elf, 1 << 20).unwrap();
            assert_eq!(cpu.run(), Ok(ExecutionResult::Exit(0)));

            assert_eq!(cpu.register_file.read(1), 0x1064);
            assert_eq!(cpu.register_file.read(5), 17);
            assert_eq!(cpu.register_file.read(6), 7);
            assert_eq!(cpu.register_file.read(7), 68);
            assert_eq!(cpu.register_file.read(8), (-10i64).cast_unsigned());
            assert_eq!(cpu.register_file.read(9), 119);
            assert_eq!(cpu.register_file.read(11), 17);
            assert_eq!(cpu.register_file.read(12), 5);
            assert_eq!(cpu.register_file.read(13), 119);
            assert_eq!(cpu.register_file.read(14), 119);
            assert_eq!(cpu.register_file.read(15), 126);
            assert_eq!(cpu.register_file.read(16), 0);
            assert_eq!(cpu.register_file.read(18), 1);
            assert_eq!(cpu.register_file.read(19), 136);
            assert_eq!(cpu.register_file.read(21), 136);
            assert_eq!(read_u64(&cpu.data_memory, 0x2000), 17);
            assert_eq!(read_u64(&cpu.data_memory, 0x2008), 136.0f64.to_bits());
        }

        #[test]
        fn elf_validation_rejects_malformed_headers_and_segments() {
            let base = ElfBuilder::new(0x1000)
                .add_load(5, 0x1000, &[0x01, 0x00], 2, PAGE_SIZE)
                .build();

            let mutate = |edit: fn(&mut Vec<u8>)| {
                let mut e = base.clone();
                edit(&mut e);
                Cpu::from_elf(&e, 0x4000).unwrap_err()
            };

            assert_eq!(
                Cpu::from_elf(b"short", 0x4000).unwrap_err(),
                CpuCreationError::InvalidElf(InvalidElfError::Truncated)
            );
            assert_eq!(
                mutate(|e| e[0] = 0),
                CpuCreationError::InvalidElf(InvalidElfError::InvalidMagic)
            );
            assert_eq!(
                mutate(|e| e[4] = 1),
                CpuCreationError::InvalidElf(InvalidElfError::UnsupportedClass(1))
            );
            assert_eq!(
                mutate(|e| e[5] = 2),
                CpuCreationError::InvalidElf(InvalidElfError::UnsupportedEndianness(2))
            );
            assert_eq!(
                mutate(|e| e[6] = 2),
                CpuCreationError::InvalidElf(InvalidElfError::UnsupportedVersion)
            );
            assert_eq!(
                mutate(|e| e[7] = 9),
                CpuCreationError::InvalidElf(InvalidElfError::UnsupportedAbi(9))
            );
            assert_eq!(
                mutate(|e| e[0x10..0x12].copy_from_slice(&1u16.to_le_bytes())),
                CpuCreationError::InvalidElf(InvalidElfError::UnsupportedType(1))
            );
            assert_eq!(
                mutate(|e| e[0x12..0x14].copy_from_slice(&0x3eu16.to_le_bytes())),
                CpuCreationError::InvalidElf(InvalidElfError::UnsupportedArchitecture(0x3e))
            );
            assert_eq!(
                mutate(|e| e[0x30..0x34].copy_from_slice(&0x0008u32.to_le_bytes())), // RVE
                CpuCreationError::InvalidElf(InvalidElfError::UnsupportedFlags(0x0008))
            );
            assert_eq!(
                mutate(|e| e[0x30..0x34].copy_from_slice(&0x0006u32.to_le_bytes())), // QUAD
                CpuCreationError::InvalidElf(InvalidElfError::UnsupportedFlags(0x0006))
            );
            assert_eq!(
                mutate(|e| e[0x36..0x38].copy_from_slice(&32u16.to_le_bytes())),
                CpuCreationError::InvalidElf(InvalidElfError::InvalidProgramHeaderTable)
            );

            // PT_INTERP rejected
            let interp = ElfBuilder::new(0x1000)
                .add_phdr_type(3)
                .add_load(5, 0x1000, &[0x01, 0x00], 2, PAGE_SIZE)
                .build();
            assert_eq!(
                Cpu::from_elf(&interp, 0x4000).unwrap_err(),
                CpuCreationError::InvalidElf(InvalidElfError::DynamicInterpreterUnsupported)
            );

            // No PF_X segment
            let no_exec = ElfBuilder::new(0x1000)
                .add_load(4, 0x1000, &[0x01, 0x00], 2, PAGE_SIZE)
                .build();
            assert_eq!(
                Cpu::from_elf(&no_exec, 0x4000).unwrap_err(),
                CpuCreationError::InvalidElf(InvalidElfError::NoExecutableSegment)
            );

            // filesz > memsz and non-power-of-two p_align
            let bad_sz = ElfBuilder::new(0x1000)
                .add_load(5, 0x1000, &[0x01, 0x00, 0x01, 0x00], 2, PAGE_SIZE)
                .build();
            assert_eq!(
                Cpu::from_elf(&bad_sz, 0x4000).unwrap_err(),
                CpuCreationError::InvalidElf(InvalidElfError::InvalidSegment)
            );
            let bad_align = ElfBuilder::new(0x1000)
                .add_load(5, 0x1000, &[0x01, 0x00], 2, 3)
                .build();
            assert_eq!(
                Cpu::from_elf(&bad_align, 0x4000).unwrap_err(),
                CpuCreationError::InvalidElf(InvalidElfError::InvalidSegment)
            );

            // Entry outside executable segment or odd
            let bad_entry = ElfBuilder::new(0x1001)
                .add_load(5, 0x1000, &[0x01, 0x00], 2, PAGE_SIZE)
                .build();
            assert_eq!(
                Cpu::from_elf(&bad_entry, 0x4000).unwrap_err(),
                CpuCreationError::InvalidElf(InvalidElfError::InvalidEntryPoint { pc: 0x1001 })
            );
        }

        #[test]
        fn elf_static_pie_applies_load_bias_and_requires_mapped_phdr() {
            let code: Vec<u8> = [
                i_type(0x13, RegisterFile::A0, 0, 0, 77),
                i_type(0x13, RegisterFile::A7, 0, 0, SYS_EXIT as i32),
                ECALL,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();

            // Static-PIE (ET_DYN, no PT_INTERP) with mapped headers and 0x2000 alignment
            let pie = ElfBuilder::new(0x1000)
                .e_type(3)
                .add_raw_load(4, 0, 0, 0x100, 0x100, 0x2000)
                .add_load(5, 0x1000, &code, code.len() as u64, PAGE_SIZE)
                .build();

            let mut cpu = Cpu::from_elf(&pie, 0x8000).unwrap();
            // load_bias = max_align = 0x2000 -> entry = 0x3000, AT_PHDR = 0x2040
            assert_eq!(cpu.pc, 0x3000);
            let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
            let auxv = auxv_from_stack(&cpu.data_memory, sp);
            assert_auxv_well_formed(&auxv);
            assert_eq!(auxv_get(&auxv, 3), 0x2040); // AT_PHDR
            assert_eq!(auxv_get(&auxv, 7), 0); // AT_BASE (no interpreter)
            assert_eq!(auxv_get(&auxv, 9), 0x3000); // AT_ENTRY
            assert_eq!(cpu.run(), Ok(ExecutionResult::Exit(77)));

            // ET_DYN without mapped program headers is rejected
            let unmapped_pie = ElfBuilder::new(0x1000)
                .e_type(3)
                .add_load(5, 0x1000, &code, code.len() as u64, PAGE_SIZE)
                .build();
            assert_eq!(
                Cpu::from_elf(&unmapped_pie, 0x8000).unwrap_err(),
                CpuCreationError::InvalidElf(InvalidElfError::InvalidProgramHeaderTable)
            );
        }

        #[test]
        fn linux_stack_alignment_args_auxv_and_exact_oom() {
            // Varied arg counts/lengths always preserve 16-byte sp alignment and NUL strings
            let cases: &[&[&str]] = &[
                &[],
                &[""],
                &["a"],
                &["", "x", "yz", "wxyz"],
                &["/bin/hello", "--flag", "42"],
            ];
            for args in cases {
                let ram_size = 0x1000;
                let dm = DataMemory::single_region(ram_size).unwrap();
                let sp = Cpu::linux_stack(&dm, ram_size, 0x1000, 0x100, None, args).unwrap();
                assert_eq!(sp % 16, 0);
                assert_eq!(read_u64(&dm, sp), args.len() as u64);

                let auxv = auxv_from_stack(&dm, sp);
                assert_auxv_well_formed(&auxv);
                assert_eq!(auxv_get(&auxv, 6), PAGE_SIZE);
                assert_eq!(auxv_get(&auxv, 16), 0x112d);
                assert_eq!(auxv_get(&auxv, 17), 100);

                let random_ptr = auxv_get(&auxv, 25);
                assert_eq!(random_ptr, ram_size - 16);
                assert_eq!(
                    read_bytes(&dm, random_ptr, 16),
                    (1u8..=16).collect::<Vec<_>>()
                );

                let execfn = auxv_get(&auxv, 31);
                if args.is_empty() {
                    assert_eq!(execfn, 0);
                } else {
                    assert_eq!(execfn, read_u64(&dm, sp + 8));
                    assert_eq!(read_cstr(&dm, execfn), args[0]);
                }

                for (i, expected) in args.iter().enumerate() {
                    let ptr = read_u64(&dm, sp + 8 * (i as u64 + 1));
                    assert!(ptr + expected.len() as u64 + 1 <= random_ptr);
                    assert_eq!(read_cstr(&dm, ptr), *expected);
                }
            }

            // Interior NUL rejected
            let dm = DataMemory::single_region(0x1000).unwrap();
            assert_eq!(
                Cpu::linux_stack(&dm, 0x1000, 0, 0, None, &["ok", "bad\0arg"]),
                Err(CpuCreationError::InteriorNullArg)
            );

            // Exact OOM reports exact required RAM and preserves mapped PHDRs + .bss
            let elf = ElfBuilder::new(0x2000)
                .add_raw_load(4, 0, 0x1000, 0x100, 0x100, PAGE_SIZE)
                .add_load(5, 0x2000, &[0x01, 0x00], 0x100, PAGE_SIZE)
                .build();
            let args = ["guest", "--verbose"];

            let required = match Cpu::from_elf_with_args(&elf, 0x2200, &args) {
                Err(CpuCreationError::OutOfRam {
                    current: 0x2200,
                    required,
                }) => required,
                other => panic!("expected OutOfRam, got {other:?}"),
            };
            assert_eq!(required % 16, 0);
            assert!(matches!(
                Cpu::from_elf_with_args(&elf, required - 16, &args),
                Err(CpuCreationError::OutOfRam { required: r, .. }) if r == required
            ));

            let cpu = Cpu::from_elf_with_args(&elf, required, &args).unwrap();
            let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
            assert_eq!(sp, 0x3000); // start_brk = align_up(0x2100, PAGE_SIZE)
            assert_filled(&cpu.data_memory, 0x2002, 0xfe, 0x00); // .bss untouched
            let auxv = auxv_from_stack(&cpu.data_memory, sp);
            assert_eq!(auxv_get(&auxv, 3), 0x1040);
            assert_eq!(read_bytes(&cpu.data_memory, 0x1040, 112), &elf[0x40..0xb0]);
        }

        #[test]
        fn auxv_phdr_zeroed_when_unmapped_partial_or_bss_only() {
            let unmapped = ElfBuilder::new(0x1000)
                .add_load(5, 0x1000, &[0x01, 0x00], 2, PAGE_SIZE)
                .build();
            let partial = ElfBuilder::new(0x2000)
                .add_raw_load(4, 0, 0x1000, 120, 120, PAGE_SIZE) // truncates 2nd PHDR
                .add_load(5, 0x2000, &[0x01, 0x00], 2, PAGE_SIZE)
                .build();
            let bss_only = ElfBuilder::new(0x2000)
                .add_raw_load(4, 0, 0x1000, 64, 0x100, PAGE_SIZE) // PHDRs in .bss
                .add_load(5, 0x2000, &[0x01, 0x00], 2, PAGE_SIZE)
                .build();

            for (name, elf) in [
                ("unmapped", unmapped),
                ("partial", partial),
                ("bss_only", bss_only),
            ] {
                let cpu = Cpu::from_elf(&elf, 0x4000).expect(name);
                let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
                let auxv = auxv_from_stack(&cpu.data_memory, sp);
                assert_auxv_well_formed(&auxv);
                assert_eq!(auxv_get(&auxv, 3), 0, "{name}: AT_PHDR");
                assert_eq!(auxv_get(&auxv, 4), 0, "{name}: AT_PHENT");
                assert_eq!(auxv_get(&auxv, 5), 0, "{name}: AT_PHNUM");
            }
        }
    }

    mod syscalls {
        use super::helpers::*;
        use super::*;

        #[test]
        fn ecall_register_preservation_misc_and_unsupported() {
            const SENTINEL: u64 = 0xdead_0000;
            let mut cpu = make_ecall_cpu(0x4000);
            for r in 1u8..32 {
                cpu.register_file.write(r, SENTINEL + r as u64);
            }

            let args = [
                999,
                SENTINEL + RegisterFile::A1 as u64,
                SENTINEL + RegisterFile::A2 as u64,
                SENTINEL + RegisterFile::A3 as u64,
                SENTINEL + RegisterFile::A4 as u64,
                SENTINEL + RegisterFile::A5 as u64,
            ];
            assert_eq!(
                run_ecall(&mut cpu, SYS_CLOSE, args),
                ErrNo::EBADF.to_syscall_ret()
            );
            assert_eq!(cpu.pc, ECALL_PC + 4);
            for r in 1u8..32 {
                if r != RegisterFile::A0 && r != RegisterFile::A7 {
                    assert_eq!(cpu.register_file.read(r), SENTINEL + r as u64);
                }
            }

            // ioctl: open FD -> ENOTTY, bad FD -> EBADF
            assert_eq!(
                run_ecall(&mut cpu, SYS_IOCTL, [1, 0x5401, 0, 0, 0, 0]),
                ErrNo::ENOTTY.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_IOCTL, [99, 0x5401, 0, 0, 0, 0]),
                ErrNo::EBADF.to_syscall_ret()
            );

            // set_tid_address
            assert_eq!(
                run_ecall(&mut cpu, SYS_SET_TID_ADDRESS, [0x2000, 0, 0, 0, 0, 0]),
                THREAD_ID
            );

            // exit_group & unsupported syscall (leaves pc unchanged)
            cpu.pc = ECALL_PC;
            cpu.register_file.write(RegisterFile::A0, 42);
            cpu.register_file.write(RegisterFile::A7, SYS_EXIT_GROUP);
            assert_eq!(cpu.step(), Ok(ExecutionResult::Exit(42)));

            cpu.pc = ECALL_PC;
            cpu.register_file.write(RegisterFile::A7, 9999);
            assert_eq!(cpu.step(), Err(CpuStepError::UnsupportedSyscall(9999)));
            assert_eq!(cpu.pc, ECALL_PC);
        }

        #[test]
        fn openat_dirfd_flags_read_write_lseek_and_efault() {
            let dir = tempdir().unwrap();
            let sub = dir.path().join("sub");
            std::fs::create_dir(&sub).unwrap();
            let ram_size = 0x1_0000;
            let mut cpu = make_ecall_cpu(ram_size);

            let (dir_p, rel_p, abs_p, wr_buf, rd_buf) = (0x2000, 0x2400, 0x2800, 0x2c00, 0x3000);
            let abs_file = dir.path().join("ro_created.txt");
            write_cstr(&cpu.data_memory, dir_p, sub.to_str().unwrap());
            write_cstr(&cpu.data_memory, rel_p, "nested.txt");
            write_cstr(&cpu.data_memory, abs_p, abs_file.to_str().unwrap());
            cpu.data_memory.write_bytes(wr_buf, b"hello rv64").unwrap();

            // Open directory FD with O_DIRECTORY, create child via dir_fd
            let dir_fd = run_ecall(
                &mut cpu,
                SYS_OPENAT,
                [AT_FDCWD, dir_p, O_RDONLY | O_DIRECTORY, 0, 0, 0],
            );
            assert_eq!(dir_fd, 3);
            let fd = run_ecall(
                &mut cpu,
                SYS_OPENAT,
                [dir_fd, rel_p, O_RDWR | O_CREAT | O_TRUNC, 0o644, 0, 0],
            );
            assert_eq!(fd, 4);

            // write, lseek (SET/CUR/END + invalid whence), read
            assert_eq!(
                run_ecall(&mut cpu, SYS_WRITE, [fd, wr_buf, 10, 0, 0, 0]),
                10
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_LSEEK,
                    [fd, (-4i64).cast_unsigned(), 2, 0, 0, 0]
                ),
                6
            );
            assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 0, 0, 0, 0]), 0);
            assert_eq!(
                run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 99, 0, 0, 0]),
                ErrNo::EINVAL.to_syscall_ret()
            );
            assert_eq!(run_ecall(&mut cpu, SYS_READ, [fd, rd_buf, 10, 0, 0, 0]), 10);
            assert_eq!(read_bytes(&cpu.data_memory, rd_buf, 10), b"hello rv64");

            // O_RDONLY | O_CREAT works on missing file and re-opening existing file; O_EXCL fails
            let ro_fd = run_ecall(
                &mut cpu,
                SYS_OPENAT,
                [999, abs_p, O_RDONLY | O_CREAT, 0o644, 0, 0], // abs path ignores invalid dir_fd
            );
            assert_eq!(ro_fd, 5);
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_OPENAT,
                    [AT_FDCWD, abs_p, O_RDONLY | O_CREAT | O_EXCL, 0o644, 0, 0]
                ),
                ErrNo::EEXIST.to_syscall_ret()
            );
            // O_DIRECTORY on regular file -> ENOTDIR; using regular file as dir_fd -> ENOTDIR
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_OPENAT,
                    [AT_FDCWD, abs_p, O_RDONLY | O_DIRECTORY, 0, 0, 0]
                ),
                ErrNo::ENOTDIR.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_OPENAT, [ro_fd, rel_p, O_RDONLY, 0, 0, 0]),
                ErrNo::ENOTDIR.to_syscall_ret()
            );

            // EFAULT on OOB pointer & unterminated C-string at end of RAM
            assert_eq!(
                run_ecall(&mut cpu, SYS_READ, [fd, 0xffff_ffff, 4, 0, 0, 0]),
                ErrNo::EFAULT.to_syscall_ret()
            );
            cpu.data_memory
                .write_bytes(ram_size - 8, &[b'a'; 8])
                .unwrap();
            assert_eq!(
                run_ecall(&mut cpu, SYS_OPENAT, [AT_FDCWD, ram_size - 8, 0, 0, 0, 0]),
                ErrNo::EFAULT.to_syscall_ret()
            );

            // ENAMETOOLONG when path >= MAX_FILENAME_LEN
            cpu.data_memory
                .write_bytes(0x4000, &[b'x'; MAX_FILENAME_LEN])
                .unwrap();
            assert_eq!(
                run_ecall(&mut cpu, SYS_OPENAT, [AT_FDCWD, 0x4000, O_RDONLY, 0, 0, 0]),
                ErrNo::ENAMETOOLONG.to_syscall_ret()
            );

            // Invalid dir_fd -> EBADF
            assert_eq!(
                run_ecall(&mut cpu, SYS_OPENAT, [999, rel_p, O_RDONLY, 0, 0, 0]),
                ErrNo::EBADF.to_syscall_ret()
            );

            for open_fd in [ro_fd, fd, dir_fd] {
                assert_eq!(run_ecall(&mut cpu, SYS_CLOSE, [open_fd, 0, 0, 0, 0, 0]), 0);
            }
            assert_eq!(
                run_ecall(&mut cpu, SYS_OPENAT, [dir_fd, rel_p, O_RDONLY, 0, 0, 0]),
                ErrNo::EBADF.to_syscall_ret()
            );
        }

        #[test]
        fn readv_writev_boundaries_truncation_and_permissions() {
            let dir = tempdir().unwrap();
            let file_path = dir.path().join("iov.bin");
            let mut cpu = make_ecall_cpu(128 * 1024);

            let (path_addr, data_addr, rd_addr, iov_addr) = (0x2000, 0x3000, 0x3400, 0x4000);
            write_cstr(&cpu.data_memory, path_addr, file_path.to_str().unwrap());
            cpu.data_memory
                .write(data_addr, b'A' as u64, DataSize::Byte)
                .unwrap();

            let fd = run_ecall(
                &mut cpu,
                SYS_OPENAT,
                [AT_FDCWD, path_addr, O_RDWR | O_CREAT | O_TRUNC, 0o644, 0, 0],
            );

            // 1024 valid 1-byte iovecs
            let max_vecs: Vec<(u64, u64)> = (0..UIO_MAXIOV).map(|_| (data_addr, 1)).collect();
            write_iovecs(&cpu.data_memory, iov_addr, &max_vecs);

            assert_eq!(
                run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, 0, 0, 0, 0]),
                0
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, UIO_MAXIOV, 0, 0, 0]),
                1024
            );

            // Invalid iovcnt: 1025, -1, u32::MAX, and (1 << 32) must all return EINVAL
            for bad_cnt in [UIO_MAXIOV + 1, u64::MAX, u32::MAX as u64, 1u64 << 32] {
                assert_eq!(
                    run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, bad_cnt, 0, 0, 0]),
                    ErrNo::EINVAL.to_syscall_ret(),
                    "expected EINVAL for iovcnt={bad_cnt:#x}"
                );
            }

            // Sum of iov_len overflowing i64::MAX -> EINVAL
            write_iovecs(
                &cpu.data_memory,
                iov_addr,
                &[(data_addr, i64::MAX.cast_unsigned()), (data_addr, 1)],
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_WRITEV, [fd, iov_addr, 2, 0, 0, 0]),
                ErrNo::EINVAL.to_syscall_ret()
            );

            // Scatter readv
            assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 0, 0, 0, 0]), 0);
            write_iovecs(
                &cpu.data_memory,
                iov_addr,
                &[(rd_addr, 4), (rd_addr + 8, 4)],
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_READV, [fd, iov_addr, 2, 0, 0, 0]),
                8
            );
            assert_eq!(read_bytes(&cpu.data_memory, rd_addr, 4), b"AAAA");
            assert_eq!(read_bytes(&cpu.data_memory, rd_addr + 8, 4), b"AAAA");

            // Permission enforcement & partial-transfer cursor preservation
            cpu.data_memory.set_test_regions(vec![
                (0x1000, 0x1000, Permissions::READ | Permissions::WRITE),
                (0x2000, 0x1000, Permissions::READ | Permissions::WRITE),
                (0x3000, 0x1000, Permissions::READ | Permissions::WRITE),
                (0x4000, 0x1000, Permissions::WRITE),
            ]);
            cpu.data_memory.write_bytes(0x3000, b"readonly").unwrap();
            cpu.data_memory.set_permissions(0x3000, Permissions::READ);

            assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 0, 0, 0, 0]), 0);
            // Unwritable buffer fails without advancing fd cursor
            assert_eq!(
                run_ecall(&mut cpu, SYS_READ, [fd, 0x3000, 4, 0, 0, 0]),
                ErrNo::EFAULT.to_syscall_ret()
            );
            assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 0);

            // Partial readv/writev stops at faulting 2nd iovec and returns bytes transferred
            write_iovecs(&cpu.data_memory, 0x1800, &[(0x2000, 4), (0x3000, 4)]);
            assert_eq!(run_ecall(&mut cpu, SYS_READV, [fd, 0x1800, 2, 0, 0, 0]), 4);
            assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 4);

            write_iovecs(&cpu.data_memory, 0x1800, &[(0x3000, 4), (0x4000, 4)]);
            assert_eq!(run_ecall(&mut cpu, SYS_WRITEV, [fd, 0x1800, 2, 0, 0, 0]), 4);
            assert_eq!(run_ecall(&mut cpu, SYS_LSEEK, [fd, 0, 1, 0, 0, 0]), 8);
        }

        #[test]
        fn brk_alignment_growth_shrink_guard_and_flat_enosys() {
            let mut flat = make_ecall_cpu(0x4000);
            assert_eq!(
                run_ecall(&mut flat, SYS_BRK, [0, 0, 0, 0, 0, 0]),
                ErrNo::ENOSYS.to_syscall_ret()
            );

            let ram_size = 0x8000;
            let mut cpu = make_elf_ecall_cpu(ram_size, 4);
            let start_brk = 0x2000;
            let sp = cpu.register_file.read(RegisterFile::STACK_PTR);
            let limit = sp - STACK_GUARD;

            // Floor & query checks
            for req in [0, ECALL_PC, start_brk - 1, start_brk] {
                assert_eq!(
                    run_ecall(&mut cpu, SYS_BRK, [req, 0, 0, 0, 0, 0]),
                    start_brk
                );
            }

            // Unaligned growth zeroes only newly added bytes
            cpu.data_memory
                .write_bytes(start_brk, &vec![0xaa; 0x200])
                .unwrap();
            let first = start_brk + 17;
            assert_eq!(run_ecall(&mut cpu, SYS_BRK, [first, 0, 0, 0, 0, 0]), first);
            assert_filled(&cpu.data_memory, start_brk, 17, 0x00);
            assert_filled(&cpu.data_memory, first, 0x200 - 17, 0xaa);

            // Shrink preserves lower heap and re-zeroes on regrow
            cpu.data_memory.write_bytes(start_brk, &[0x55; 17]).unwrap();
            let mid = start_brk + 8;
            assert_eq!(run_ecall(&mut cpu, SYS_BRK, [mid, 0, 0, 0, 0, 0]), mid);
            assert_eq!(run_ecall(&mut cpu, SYS_BRK, [first, 0, 0, 0, 0, 0]), first);
            assert_filled(&cpu.data_memory, start_brk, 8, 0x55);
            assert_filled(&cpu.data_memory, mid, 9, 0x00);

            // Stack guard and RAM ceiling enforcement
            cpu.data_memory
                .write_bytes(limit, &vec![0xdd; STACK_GUARD as usize])
                .unwrap();
            assert_eq!(
                run_ecall(&mut cpu, SYS_BRK, [limit + 1, 0, 0, 0, 0, 0]),
                first
            );
            assert_eq!(run_ecall(&mut cpu, SYS_BRK, [limit, 0, 0, 0, 0, 0]), limit);
            assert_filled(&cpu.data_memory, limit, STACK_GUARD as usize, 0xdd);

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

            // sp < STACK_GUARD blocks growth without underflow, still allows shrink
            cpu.register_file
                .write(RegisterFile::STACK_PTR, STACK_GUARD - 16);
            assert_eq!(
                run_ecall(&mut cpu, SYS_BRK, [start_brk, 0, 0, 0, 0, 0]),
                start_brk
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_BRK, [start_brk + 16, 0, 0, 0, 0, 0]),
                start_brk
            );
        }

        #[test]
        fn mmap_validation_flags_and_page_rounding() {
            let mut cpu = make_mmap_cpu(4 * PAGE_SIZE);
            let rw = PROT_READ | PROT_WRITE;
            let anon = MAP_PRIVATE | MMapFlags::ANONYMOUS.bits();

            // Misaligned offset and zero length -> EINVAL
            assert_eq!(
                run_ecall(&mut cpu, SYS_MMAP, [0, PAGE_SIZE, rw, anon, u64::MAX, 1]),
                ErrNo::EINVAL.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_MMAP, [0, 0, rw, anon, u64::MAX, 0]),
                ErrNo::EINVAL.to_syscall_ret()
            );

            // Length page-rounding overflow -> ENOMEM
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [0, u64::MAX - PAGE_SIZE + 2, rw, anon, u64::MAX, 0]
                ),
                ErrNo::ENOMEM.to_syscall_ret()
            );

            // Invalid prot bits (including upper bits that would truncate to u8) -> EINVAL
            for bad_prot in [0x8, 0x100, 0x101, u64::MAX] {
                assert_eq!(
                    run_ecall(
                        &mut cpu,
                        SYS_MMAP,
                        [0, PAGE_SIZE, bad_prot, anon, u64::MAX, 0]
                    ),
                    ErrNo::EINVAL.to_syscall_ret()
                );
            }

            // Missing or invalid MAP_TYPE -> EINVAL
            for bad_type in [0u64, 0x04, 0x0f] {
                let flags = bad_type | MMapFlags::ANONYMOUS.bits();
                assert_eq!(
                    run_ecall(&mut cpu, SYS_MMAP, [0, PAGE_SIZE, rw, flags, u64::MAX, 0]),
                    ErrNo::EINVAL.to_syscall_ret()
                );
            }

            // MAP_SHARED_VALIDATE rejects unknown modifier bits with EOPNOTSUPP, accepts known hints
            let validate_bad = MAP_SHARED_VALIDATE | MMapFlags::ANONYMOUS.bits() | (1u64 << 40);
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [0, PAGE_SIZE, rw, validate_bad, u64::MAX, 0]
                ),
                ErrNo::EOPNOTSUPP.to_syscall_ret()
            );

            let validate_ok = MAP_SHARED_VALIDATE
                | (MMapFlags::ANONYMOUS
                    | MMapFlags::NORESERVE
                    | MMapFlags::STACK
                    | MMapFlags::DENYWRITE)
                    .bits();
            let a1 = run_ecall(&mut cpu, SYS_MMAP, [0, 1, rw, validate_ok, u64::MAX, 0]);
            assert_eq!(a1, MMAP_ALLOC_MIN);

            // len = 1 rounds up to a full zeroed page; byte past page end is OOB
            assert_filled(&cpu.data_memory, a1, PAGE_SIZE as usize, 0x00);
            cpu.data_memory
                .write(a1 + PAGE_SIZE - 1, 0xab, DataSize::Byte)
                .unwrap();
            assert_eq!(
                cpu.data_memory
                    .read(a1 + PAGE_SIZE, DataSize::Byte, SignExtend::Zero),
                Err(MemoryError::OutOfRange {
                    addr: a1 + PAGE_SIZE
                })
            );

            // MAP_PRIVATE and MAP_SHARED ignore unknown modifier bits; MAP_ANONYMOUS ignores fd
            let a2 = run_ecall(
                &mut cpu,
                SYS_MMAP,
                [0, PAGE_SIZE, rw, anon | (1u64 << 40), 999, 0],
            );
            assert_eq!(a2, MMAP_ALLOC_MIN + PAGE_SIZE);

            let shared_anon = MAP_SHARED | MMapFlags::ANONYMOUS.bits() | (1u64 << 35);
            let a3 = run_ecall(
                &mut cpu,
                SYS_MMAP,
                [0, PAGE_SIZE, PROT_READ, shared_anon, u64::MAX, 0],
            );
            assert_eq!(a3, MMAP_ALLOC_MIN + 2 * PAGE_SIZE);

            // File-backed mapping (without MAP_ANONYMOUS) currently returns ENOSYS
            assert_eq!(
                run_ecall(&mut cpu, SYS_MMAP, [0, PAGE_SIZE, rw, MAP_PRIVATE, 3, 0]),
                ErrNo::ENOSYS.to_syscall_ret()
            );
        }

        #[test]
        fn mmap_placement_hints_fixed_noreplace_and_budget() {
            let mut cpu = make_mmap_cpu(3 * PAGE_SIZE);
            let rw = PROT_READ | PROT_WRITE;
            let anon = MAP_PRIVATE | MMapFlags::ANONYMOUS.bits();
            let fixed = anon | MMapFlags::FIXED.bits();
            let noreplace = anon | MMapFlags::FIXED_NOREPLACE.bits();

            // 1. Auto-placement starts at MMAP_ALLOC_MIN (budget: 1/3)
            let p0 = run_ecall(&mut cpu, SYS_MMAP, [0, PAGE_SIZE, rw, anon, u64::MAX, 0]);
            assert_eq!(p0, MMAP_ALLOC_MIN);

            // 2. Unaligned non-fixed hint below MMAP_ALLOC_MIN rounds down and is honored (2/3)
            let hinted = run_ecall(
                &mut cpu,
                SYS_MMAP,
                [USER_MIN_ADDR + 0x123, PAGE_SIZE, rw, anon, u64::MAX, 0],
            );
            assert_eq!(hinted, USER_MIN_ADDR);
            cpu.data_memory
                .write(USER_MIN_ADDR, 0xdead_beef, DataSize::Word)
                .unwrap();

            // 3. Overlapping non-fixed hint falls back to MMAP_ALLOC window (3/3 - budget full)
            let fallback = run_ecall(
                &mut cpu,
                SYS_MMAP,
                [USER_MIN_ADDR, PAGE_SIZE, rw, anon, u64::MAX, 0],
            );
            assert_eq!(fallback, MMAP_ALLOC_MIN + PAGE_SIZE);

            // 4. Exhausted budget fails immediately even for a free hint
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [USER_MIN_ADDR + PAGE_SIZE, PAGE_SIZE, rw, anon, u64::MAX, 0]
                ),
                ErrNo::ENOMEM.to_syscall_ret()
            );

            // 5. PROT_NONE costs 0 budget and succeeds at 100% RAM utilization
            let guard = run_ecall(
                &mut cpu,
                SYS_MMAP,
                [0, 2 * PAGE_SIZE, PROT_NONE, anon, u64::MAX, 0],
            );
            assert_eq!(guard, MMAP_ALLOC_MIN + 2 * PAGE_SIZE);

            // 6. MAP_FIXED_NOREPLACE bounds, overlap -> EEXIST, and precedence over MAP_FIXED
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [USER_MIN_ADDR + 8, PAGE_SIZE, rw, noreplace, u64::MAX, 0]
                ),
                ErrNo::EINVAL.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [PAGE_SIZE, PAGE_SIZE, rw, noreplace, u64::MAX, 0]
                ),
                ErrNo::EINVAL.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [TASK_SIZE, PAGE_SIZE, rw, noreplace, u64::MAX, 0]
                ),
                ErrNo::ENOMEM.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [USER_MIN_ADDR, PAGE_SIZE, rw, noreplace, u64::MAX, 0]
                ),
                ErrNo::EEXIST.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [USER_MIN_ADDR, PAGE_SIZE, rw, fixed | noreplace, u64::MAX, 0]
                ),
                ErrNo::EEXIST.to_syscall_ret()
            );
            assert_eq!(
                cpu.data_memory
                    .read(USER_MIN_ADDR, DataSize::Word, SignExtend::Zero)
                    .unwrap(),
                0xdead_beef
            );

            // 7. MAP_FIXED bounds and in-place overwrite at 100% full budget (net delta 0)
            assert_eq!(
                run_ecall(&mut cpu, SYS_MMAP, [0, PAGE_SIZE, rw, fixed, u64::MAX, 0]),
                ErrNo::EINVAL.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [TASK_SIZE - PAGE_SIZE, 2 * PAGE_SIZE, rw, fixed, u64::MAX, 0]
                ),
                ErrNo::ENOMEM.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [USER_MIN_ADDR, PAGE_SIZE, PROT_READ, fixed, u64::MAX, 0]
                ),
                USER_MIN_ADDR
            );
            assert_filled(&cpu.data_memory, USER_MIN_ADDR, PAGE_SIZE as usize, 0x00);
            assert_eq!(
                cpu.data_memory.write(USER_MIN_ADDR, 1, DataSize::Byte),
                Err(MemoryError::PermissionDenied {
                    addr: USER_MIN_ADDR
                })
            );

            // 8. Free one page -> MAP_FIXED_NOREPLACE succeeds; out-of-window hints fall back
            assert_eq!(
                run_ecall(&mut cpu, SYS_MUNMAP, [p0, PAGE_SIZE, 0, 0, 0, 0]),
                0
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [
                        USER_MIN_ADDR + PAGE_SIZE,
                        PAGE_SIZE,
                        rw,
                        noreplace,
                        u64::MAX,
                        0
                    ]
                ),
                USER_MIN_ADDR + PAGE_SIZE
            );

            // Hint below USER_MIN_ADDR and hint past TASK_SIZE both fall back to map_anywhere
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [PAGE_SIZE, PAGE_SIZE, PROT_NONE, anon, u64::MAX, 0]
                ),
                MMAP_ALLOC_MIN
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MMAP,
                    [TASK_SIZE, PAGE_SIZE, PROT_NONE, anon, u64::MAX, 0]
                ),
                MMAP_ALLOC_MIN + 4 * PAGE_SIZE
            );
        }

        #[test]
        fn munmap_validation_splitting_and_budget_reclaim() {
            let mut cpu = make_mmap_cpu(3 * PAGE_SIZE);
            let rw = PROT_READ | PROT_WRITE;
            let anon = MAP_PRIVATE | MMapFlags::ANONYMOUS.bits();

            // Misaligned addr, zero len, rounding overflow, and addr+len overflow -> EINVAL
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MUNMAP,
                    [USER_MIN_ADDR + 1, PAGE_SIZE, 0, 0, 0, 0]
                ),
                ErrNo::EINVAL.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_MUNMAP, [USER_MIN_ADDR, 0, 0, 0, 0, 0]),
                ErrNo::EINVAL.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(&mut cpu, SYS_MUNMAP, [USER_MIN_ADDR, u64::MAX, 0, 0, 0, 0]),
                ErrNo::EINVAL.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MUNMAP,
                    [u64::MAX - PAGE_SIZE + 1, PAGE_SIZE, 0, 0, 0, 0]
                ),
                ErrNo::EINVAL.to_syscall_ret()
            );

            // Unmapping an unmapped range is a valid no-op
            assert_eq!(
                run_ecall(&mut cpu, SYS_MUNMAP, [USER_MIN_ADDR, PAGE_SIZE, 0, 0, 0, 0]),
                0
            );

            // Map 3 pages (100% budget), paint each page distinctly, punch a 1-page hole
            let base = run_ecall(
                &mut cpu,
                SYS_MMAP,
                [0, 3 * PAGE_SIZE, rw, anon, u64::MAX, 0],
            );
            cpu.data_memory
                .write_bytes(base, &vec![0x11; PAGE_SIZE as usize])
                .unwrap();
            cpu.data_memory
                .write_bytes(base + PAGE_SIZE, &vec![0x22; PAGE_SIZE as usize])
                .unwrap();
            cpu.data_memory
                .write_bytes(base + 2 * PAGE_SIZE, &vec![0x33; PAGE_SIZE as usize])
                .unwrap();

            assert_eq!(
                run_ecall(&mut cpu, SYS_MMAP, [0, PAGE_SIZE, rw, anon, u64::MAX, 0]),
                ErrNo::ENOMEM.to_syscall_ret()
            );

            // Unaligned len = 1 rounds up to full PAGE_SIZE
            assert_eq!(
                run_ecall(&mut cpu, SYS_MUNMAP, [base + PAGE_SIZE, 1, 0, 0, 0, 0]),
                0
            );
            assert_filled(&cpu.data_memory, base, PAGE_SIZE as usize, 0x11);
            assert_filled(
                &cpu.data_memory,
                base + 2 * PAGE_SIZE,
                PAGE_SIZE as usize,
                0x33,
            );
            assert_eq!(
                cpu.data_memory
                    .read(base + PAGE_SIZE, DataSize::Byte, SignExtend::Zero),
                Err(MemoryError::OutOfRange {
                    addr: base + PAGE_SIZE
                })
            );
            assert_eq!(
                cpu.data_memory
                    .read(base + 2 * PAGE_SIZE - 1, DataSize::Byte, SignExtend::Zero),
                Err(MemoryError::OutOfRange {
                    addr: base + 2 * PAGE_SIZE - 1
                })
            );

            // Reclaimed budget and VA hole can be re-mapped immediately
            let reused = run_ecall(&mut cpu, SYS_MMAP, [0, PAGE_SIZE, rw, anon, u64::MAX, 0]);
            assert_eq!(reused, base + PAGE_SIZE);
            assert_filled(&cpu.data_memory, reused, PAGE_SIZE as usize, 0x00);
        }

        #[test]
        fn mprotect_validation_lazy_alloc_and_atomicity() {
            let mut cpu = make_mmap_cpu(2 * PAGE_SIZE);
            let rw = PROT_READ | PROT_WRITE;
            let anon = MAP_PRIVATE | MMapFlags::ANONYMOUS.bits();

            // Misaligned addr and bad prot -> EINVAL (bad prot checked even when len == 0)
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MPROTECT,
                    [USER_MIN_ADDR + 0x100, PAGE_SIZE, PROT_READ, 0, 0, 0]
                ),
                ErrNo::EINVAL.to_syscall_ret()
            );
            for bad_prot in [0x8, 0x100, u64::MAX] {
                assert_eq!(
                    run_ecall(
                        &mut cpu,
                        SYS_MPROTECT,
                        [USER_MIN_ADDR, PAGE_SIZE, bad_prot, 0, 0, 0]
                    ),
                    ErrNo::EINVAL.to_syscall_ret()
                );
                assert_eq!(
                    run_ecall(
                        &mut cpu,
                        SYS_MPROTECT,
                        [USER_MIN_ADDR, 0, bad_prot, 0, 0, 0]
                    ),
                    ErrNo::EINVAL.to_syscall_ret()
                );
            }

            // len == 0 with valid addr + prot succeeds even when unmapped
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MPROTECT,
                    [USER_MIN_ADDR, 0, PROT_NONE, 0, 0, 0]
                ),
                0
            );

            // Length rounding overflow and unmapped target -> ENOMEM
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MPROTECT,
                    [USER_MIN_ADDR, u64::MAX, PROT_READ, 0, 0, 0]
                ),
                ErrNo::ENOMEM.to_syscall_ret()
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MPROTECT,
                    [USER_MIN_ADDR, PAGE_SIZE, PROT_READ, 0, 0, 0]
                ),
                ErrNo::ENOMEM.to_syscall_ret()
            );

            // Reserve 3 pages PROT_NONE (0 budget), promote middle page with unaligned len = 1
            let base = run_ecall(
                &mut cpu,
                SYS_MMAP,
                [0, 3 * PAGE_SIZE, PROT_NONE, anon, u64::MAX, 0],
            );
            let mid = base + PAGE_SIZE;
            assert_eq!(run_ecall(&mut cpu, SYS_MPROTECT, [mid, 1, rw, 0, 0, 0]), 0);
            assert_filled(&cpu.data_memory, mid, PAGE_SIZE as usize, 0x00);
            cpu.data_memory
                .write(mid, 0x1234_5678_9abc_def0, DataSize::DoubleWord)
                .unwrap();
            assert_eq!(
                cpu.data_memory.read(base, DataSize::Byte, SignExtend::Zero),
                Err(MemoryError::PermissionDenied { addr: base })
            );
            assert_eq!(
                cpu.data_memory
                    .read(base + 2 * PAGE_SIZE, DataSize::Byte, SignExtend::Zero),
                Err(MemoryError::PermissionDenied {
                    addr: base + 2 * PAGE_SIZE
                })
            );

            // Downgrade to PROT_NONE then upgrade to RX preserves data without double-charging
            assert_eq!(
                run_ecall(&mut cpu, SYS_MPROTECT, [mid, PAGE_SIZE, PROT_NONE, 0, 0, 0]),
                0
            );
            assert_eq!(
                cpu.data_memory
                    .read(mid, DataSize::DoubleWord, SignExtend::Zero),
                Err(MemoryError::PermissionDenied { addr: mid })
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MPROTECT,
                    [mid, PAGE_SIZE, PROT_READ | PROT_EXEC, 0, 0, 0]
                ),
                0
            );
            assert_eq!(read_u64(&cpu.data_memory, mid), 0x1234_5678_9abc_def0);
            assert_eq!(
                cpu.data_memory
                    .check_range(mid, PAGE_SIZE, Permissions::EXECUTE),
                Ok(())
            );
            assert_eq!(
                cpu.data_memory.write(mid, 0, DataSize::Byte),
                Err(MemoryError::PermissionDenied { addr: mid })
            );

            // Budget exhaustion fails atomically (needs 2 more pages, only 1 left)
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MPROTECT,
                    [base, 3 * PAGE_SIZE, PROT_READ, 0, 0, 0]
                ),
                ErrNo::ENOMEM.to_syscall_ret()
            );
            assert_eq!(
                cpu.data_memory.read(base, DataSize::Byte, SignExtend::Zero),
                Err(MemoryError::PermissionDenied { addr: base })
            );
            assert_eq!(read_u64(&cpu.data_memory, mid), 0x1234_5678_9abc_def0);

            // Unmapped hole fails atomically without mutating mapped prefix
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MUNMAP,
                    [base + 2 * PAGE_SIZE, PAGE_SIZE, 0, 0, 0, 0]
                ),
                0
            );
            assert_eq!(
                run_ecall(
                    &mut cpu,
                    SYS_MPROTECT,
                    [mid, 2 * PAGE_SIZE, PROT_WRITE, 0, 0, 0]
                ),
                ErrNo::ENOMEM.to_syscall_ret()
            );
            assert_eq!(read_u64(&cpu.data_memory, mid), 0x1234_5678_9abc_def0);
            assert_eq!(
                cpu.data_memory.write(mid, 0, DataSize::Byte),
                Err(MemoryError::PermissionDenied { addr: mid })
            );
        }
    }
}
