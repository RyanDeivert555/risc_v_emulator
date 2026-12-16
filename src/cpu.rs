use crate::{
    data_memory::{AddrError, DataMemory, DataSize, SignExtend},
    fpu::{FloatSize, Fpu},
    instruction_memory::{
        AluOp, AmoOp, CodeSegment, Condition, CsrOp, CsrSource, FetchError, Instruction,
        InstructionLoadError, InstructionMemory, InvalidCodeSegmentError, WordSize,
    },
    register_file::RegisterFile,
};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct ReservationSet {
    addr: u64,
    size: DataSize,
}

#[derive(Debug)]
pub struct Cpu {
    instruction_memory: InstructionMemory,
    register_file: RegisterFile,
    fpu: Fpu,
    data_memory: DataMemory,
    reservation_set: Option<ReservationSet>,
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
                "misaligned memory access at address {:x} needs an alignment of {}",
                addr, proper_align
            ),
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
    UnsupportedType(u16),
    UnsupportedArchitecture(u16),
    UnsupportedFlags(u32),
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

struct LoadedElf {
    im: InstructionMemory,
    dm: DataMemory,
    entry_pc: u64,
    max_vaddr: u64,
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

impl Cpu {
    fn build(code: InstructionMemory, pc: u64, data_memory: DataMemory, initial_sp: u64) -> Self {
        let mut register_file = RegisterFile::new();
        register_file.write(RegisterFile::STACK_PTR, initial_sp);

        let fpu = Fpu::new();

        Self {
            instruction_memory: code,
            register_file,
            fpu,
            data_memory,
            reservation_set: None,
            pc,
        }
    }

    #[allow(unused)]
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

        Ok(Self::build(instruction_memory, pc, data_memory, ram_size))
    }

    pub fn from_flat_binary(bytes: &[u8], ram_size: u64) -> Result<Self, CpuCreationError> {
        Self::from_bytes(bytes, 0, 0, ram_size)
    }

    fn load_elf(elf: &[u8], ram_size: u64) -> Result<LoadedElf, CpuCreationError> {
        if !ram_size.is_multiple_of(16) {
            return Err(CpuCreationError::RamMisalign);
        }

        const PT_LOAD: u32 = 1;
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

        // TODO: check abi?

        let et_exec = read_u16(elf, 0x10)?;
        if et_exec != 2 {
            return Err(InvalidElfError::UnsupportedType(et_exec).into());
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

        let pc = read_u64(elf, 0x18)?;
        if !pc.is_multiple_of(2) {
            return Err(InvalidElfError::InvalidEntryPoint { pc }.into());
        }

        let ph_offset =
            usize::try_from(read_u64(elf, 0x20)?).map_err(|_| InvalidElfError::Truncated)?;
        let ph_size = usize::from(read_u16(elf, 0x36)?);
        let ph_count = usize::from(read_u16(elf, 0x38)?);

        if ph_count == 0 || ph_size < 56 {
            return Err(InvalidElfError::InvalidProgramHeaderTable.into());
        }

        let data_memory = DataMemory::new(ram_size);
        let mut code_segments = Vec::new();
        let mut valid_pc = false;
        let mut max_vaddr = 0u64;

        for i in 0..ph_count {
            let header_start = i
                .checked_mul(ph_size)
                .and_then(|off| ph_offset.checked_add(off))
                .ok_or(InvalidElfError::InvalidProgramHeaderTable)?;
            let header_end = header_start
                .checked_add(ph_size)
                .ok_or(InvalidElfError::InvalidProgramHeaderTable)?;
            let ph = elf
                .get(header_start..header_end)
                .ok_or(InvalidElfError::Truncated)?;

            // skip non-loadable segments
            if read_u32(ph, 0x00)? != PT_LOAD {
                continue;
            }

            let flags = read_u32(ph, 0x04)?;
            let file_offset =
                usize::try_from(read_u64(ph, 0x08)?).map_err(|_| InvalidElfError::Truncated)?;
            let vaddr = read_u64(ph, 0x10)?;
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

        let instruction_memory =
            InstructionMemory::from_segments(code_segments).map_err(|err| match err {
                InstructionLoadError::OverlappingSegments => InvalidElfError::InvalidSegment,
                InstructionLoadError::CodeSegment(sub_err) => match sub_err {
                    InvalidCodeSegmentError::Empty => unreachable!(),
                    _ => InvalidElfError::CodeSegment(err),
                },
            })?;

        Ok(LoadedElf {
            im: instruction_memory,
            dm: data_memory,
            entry_pc: pc,
            max_vaddr,
        })
    }

    fn linux_stack(
        data_memory: &DataMemory,
        ram_size: u64,
        max_vaddr: u64,
        args: &[&str],
    ) -> Result<u64, CpuCreationError> {
        debug_assert!(ram_size.is_multiple_of(16));

        fn align_up_16(n: u64) -> u64 {
            n.checked_next_multiple_of(16).unwrap_or(!15)
        }

        let auxv = [(0u64, 0u64)];

        let mut total_string_bytes = 0u64;
        for &arg in args {
            let raw = arg.as_bytes();
            if raw.contains(&0) {
                return Err(CpuCreationError::InteriorNullArg);
            }

            let len = (raw.len() as u64).saturating_add(1);
            total_string_bytes = total_string_bytes.saturating_add(len);
        }

        let table_size = (8 + 8 * (args.len() + 1) + 8 + 16 * auxv.len()) as u64;
        let aligned_string_bytes = total_string_bytes.checked_next_multiple_of(8).unwrap_or(!7);
        let stack_footprint = align_up_16(aligned_string_bytes.saturating_add(table_size));
        let min_sp = align_up_16(max_vaddr);
        let required = align_up_16(min_sp.saturating_add(stack_footprint));

        if ram_size < required {
            return Err(CpuCreationError::OutOfRam {
                current: ram_size,
                required,
            });
        }

        let mut cursor = ram_size;
        let mut arg_ptrs = Vec::with_capacity(args.len() + 1);

        for &arg in args {
            let raw = arg.as_bytes();
            cursor -= (raw.len() as u64) + 1;

            // TODO: is this check needed?
            if !raw.is_empty() {
                data_memory
                    .write_bytes(cursor, raw)
                    .expect("stack bounds and alignment verified");
            }

            data_memory
                .write(cursor + raw.len() as u64, 0, DataSize::Byte)
                .expect("stack bounds and alignment verified");

            arg_ptrs.push(cursor);
        }
        arg_ptrs.push(0);

        let aligned_cursor = cursor & !7;
        let final_sp = (aligned_cursor - table_size) & !15;
        debug_assert!(final_sp >= min_sp);
        debug_assert_eq!(ram_size - final_sp, stack_footprint);

        let mut write_ptr = final_sp;

        let argc = args.len() as u64;
        data_memory
            .write(write_ptr, argc, DataSize::DoubleWord)
            .expect("stack bounds and alignment verified");
        write_ptr += 8;

        for arg_ptr in arg_ptrs {
            data_memory
                .write(write_ptr, arg_ptr, DataSize::DoubleWord)
                .expect("stack bounds and alignment verified");
            write_ptr += 8;
        }

        data_memory
            .write(write_ptr, 0, DataSize::DoubleWord)
            .expect("stack bounds and alignment verified");
        write_ptr += 8;

        for (key, value) in auxv {
            data_memory
                .write(write_ptr, key, DataSize::DoubleWord)
                .expect("stack bounds and alignment verified");
            write_ptr += 8;

            data_memory
                .write(write_ptr, value, DataSize::DoubleWord)
                .expect("stack bounds and alignment verified");
            write_ptr += 8;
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
        } = Self::load_elf(elf, ram_size)?;

        let initial_sp = Self::linux_stack(&dm, ram_size, max_vaddr, args)?;

        Ok(Self::build(im, entry_pc, dm, initial_sp))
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

    fn syscall(&mut self) -> Result<ExecutionResult, CpuStepError> {
        let sys = self.register_file.read(RegisterFile::A7);

        // https://jborza.com/post/2021-05-11-riscv-linux-syscalls
        match sys {
            93 => {
                let status_code = self.register_file.read(RegisterFile::A0) as i32;

                Ok(ExecutionResult::Exit(status_code))
            }

            sys => Err(CpuStepError::UnsupportedSyscall(sys)),
        }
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

                self.data_memory.check_access(addr, size)?;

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
        // misaligned load
        let program = [
            0x00a00093, // addi x1, x0, 10
            0x0000a103, // lw x2, 0(x1)
        ];
        let mut cpu = Cpu::new(&program, 0, 0, 1 << 12).unwrap();
        // For testing
        cpu.register_file.write(RegisterFile::STACK_PTR, 0);
        assert!(
            cpu.run_test(program.len()).unwrap_err()
                == CpuStepError::DataMemory(AddrError::Misaligned {
                    addr: 10,
                    proper_align: 4
                })
        );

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
            csrrs(9, CSR_FCSR, 0),   // assert x9 == 0xbf (not 0xff)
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

    #[test]
    fn linux_stack_lays_out_argc_argv_terminators_and_strings() {
        let ram_size = 0x1000;
        let max_vaddr = 0x100;
        let args = ["./emu", "hello", "world"];
        let dm = DataMemory::new(ram_size);

        let sp = Cpu::linux_stack(&dm, ram_size, max_vaddr, &args).expect("stack fits");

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

        // argv NULL terminator, empty envp NULL terminator, and AT_NULL (0, 0)
        assert_eq!(read_u64(&dm, sp + 0x20), 0);
        assert_eq!(read_u64(&dm, sp + 0x28), 0);
        assert_eq!(read_u64(&dm, sp + 0x30), 0);
        assert_eq!(read_u64(&dm, sp + 0x38), 0);
    }

    #[test]
    fn linux_stack_handles_empty_args() {
        let ram_size = 0x1000;
        let dm = DataMemory::new(ram_size);

        let sp = Cpu::linux_stack(&dm, ram_size, 0, &[]).expect("empty args fit");

        assert_eq!(sp % 16, 0);
        assert_eq!(read_u64(&dm, sp + 0x00), 0); // argc = 0
        assert_eq!(read_u64(&dm, sp + 0x08), 0); // argv[0] = NULL
        assert_eq!(read_u64(&dm, sp + 0x10), 0); // envp[0] = NULL
        assert_eq!(read_u64(&dm, sp + 0x18), 0); // AT_NULL key
        assert_eq!(read_u64(&dm, sp + 0x20), 0); // AT_NULL value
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
            let sp = Cpu::linux_stack(&dm, ram_size, 0, args).expect("valid args");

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
            Cpu::linux_stack(&dm, 0x1000, 0, &["ok", "bad\0arg"]),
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
        // "hello_world\0" = 12B -> aligned 16B + 48B table = 0x40 footprint; min_sp = 0x100
        let args = ["hello_world"];

        for ram_size in [0x100, 0x110, 0x130] {
            let dm = DataMemory::new(ram_size);
            assert_eq!(
                Cpu::linux_stack(&dm, ram_size, 0x0F8, &args),
                Err(CpuCreationError::OutOfRam {
                    current: ram_size,
                    required: 0x140,
                })
            );
        }

        // Retrying with the exact reported `required` succeeds on the first try
        let dm_exact = DataMemory::new(0x140);
        let sp =
            Cpu::linux_stack(&dm_exact, 0x140, 0x0F8, &args).expect("exact required ram succeeds");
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
}
