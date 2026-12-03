use crate::{
    data_memory::{DataSize, SignExtend},
    fpu::{FpuWidth, RoundingMode},
};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Condition {
    Eq,
    Ne,
    Lt,
    Ge,
    Ltu,
    Geu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AluOp {
    Add,
    Sub,
    Mul,
    MulHigh,
    MulHighSignedU,
    MulHighU,
    Div,
    DivU,
    Rem,
    RemU,
    Xor,
    Or,
    And,
    Sll,
    Srl,
    Sra,
    Slt,
    Sltu,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum AluWidth {
    Word,
    DoubleWord,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FpuArithmeticOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FusedOp {
    Add,
    Sub,
    NegateSub,
    NegateAdd,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum SignInjectionOp {
    Standard,
    Negate,
    Xor,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ToIntOp {
    Signed,
    Unsigned,
    SignedDouble,
    UnsignedDouble,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FromIntOp {
    Signed,
    Unsigned,
    SignedDouble,
    UnsignedDouble,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FpuCompare {
    Equal,
    LessThan,
    LessThanOrEqual,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Instruction {
    AluRType {
        rd: u8,
        rs1: u8,
        rs2: u8,
        alu_op: AluOp,
        alu_width: AluWidth,
    },
    AluIType {
        rd: u8,
        rs1: u8,
        imm: i64,
        alu_op: AluOp,
        alu_width: AluWidth,
    },
    Load {
        rd: u8,
        rs1: u8,
        imm: i64,
        size: DataSize,
        extend: SignExtend,
    },
    Store {
        rs1: u8,
        rs2: u8,
        imm: i64,
        size: DataSize,
    },
    Branch {
        rs1: u8,
        rs2: u8,
        imm: i64,
        cond: Condition,
    },
    Jal {
        rd: u8,
        imm: i64,
    },
    Jalr {
        rd: u8,
        rs1: u8,
        imm: i64,
    },
    Lui {
        rd: u8,
        imm: i64,
    },
    Auipc {
        rd: u8,
        imm: i64,
    },
    Fence,
    ECall,
    EBreak,
    FpuLoad {
        rd: u8,
        rs1: u8,
        imm: i64,
        width: FpuWidth,
    },
    FpuStore {
        rs1: u8,
        rs2: u8,
        imm: i64,
        width: FpuWidth,
    },
    FpuFused {
        rd: u8,
        rs1: u8,
        rs2: u8,
        rs3: u8,
        rm: RoundingMode,
        op: FusedOp,
        width: FpuWidth,
    },
    FpuArithmetic {
        rd: u8,
        rs1: u8,
        rs2: u8,
        rm: RoundingMode,
        op: FpuArithmeticOp,
        width: FpuWidth,
    },
    Sqrt {
        rd: u8,
        rs1: u8,
        rm: RoundingMode,
        width: FpuWidth,
    },
    SignInjection {
        rd: u8,
        rs1: u8,
        rs2: u8,
        op: SignInjectionOp,
        width: FpuWidth,
    },
    Min {
        rd: u8,
        rs1: u8,
        rs2: u8,
        width: FpuWidth,
    },
    Max {
        rd: u8,
        rs1: u8,
        rs2: u8,
        width: FpuWidth,
    },
    FloatToInt {
        rd: u8,
        rs1: u8,
        rm: RoundingMode,
        op: ToIntOp,
        width: FpuWidth,
    },
    IntToFloat {
        rd: u8,
        rs1: u8,
        rm: RoundingMode,
        op: FromIntOp,
        width: FpuWidth,
    },
    DoubleToSingle {
        rd: u8,
        rs1: u8,
        rm: RoundingMode,
    },
    SingleToDouble {
        rd: u8,
        rs1: u8,
        rm: RoundingMode,
    },
    MoveFloatToInt {
        rd: u8,
        rs1: u8,
        width: FpuWidth,
    },
    MoveIntToFloat {
        rd: u8,
        rs1: u8,
        width: FpuWidth,
    },
    FloatCompare {
        rd: u8,
        rs1: u8,
        rs2: u8,
        op: FpuCompare,
        width: FpuWidth,
    },
    Class {
        rd: u8,
        rs1: u8,
        width: FpuWidth,
    },
}

fn bits(value: u32, start: u32, end: u32) -> u32 {
    let mask = ((1 << (end - start)) - 1) as u32;

    (value >> start) & mask
}

fn sign_extend(value: u32, width: u32) -> i64 {
    let shift = u32::BITS - width;

    ((value << shift).cast_signed() >> shift) as _
}

const F7_START: u32 = 25;
const F7_END: u32 = 32;

const RS3_START: u32 = 27;
const RS3_END: u32 = 32;

const RS2_START: u32 = 20;
const RS2_END: u32 = 25;

const RS1_START: u32 = 15;
const RS1_END: u32 = 20;

const F3_START: u32 = 12;
const F3_END: u32 = 15;

const RD_START: u32 = 7;
const RD_END: u32 = 12;

const OP_START: u32 = 0;
const OP_END: u32 = 7;

fn f7(value: u32) -> u8 {
    bits(value, F7_START, F7_END) as _
}

fn rs3(value: u32) -> u8 {
    bits(value, RS3_START, RS3_END) as _
}

fn rs2(value: u32) -> u8 {
    bits(value, RS2_START, RS2_END) as _
}

fn rs1(value: u32) -> u8 {
    bits(value, RS1_START, RS1_END) as _
}

fn f3(value: u32) -> u8 {
    bits(value, F3_START, F3_END) as _
}

fn rd(value: u32) -> u8 {
    bits(value, RD_START, RD_END) as _
}

fn op(value: u32) -> u8 {
    bits(value, OP_START, OP_END) as _
}

fn i_type_imm(value: u32) -> i64 {
    let imm11_to_0 = bits(value, 20, 32);

    sign_extend(imm11_to_0, 12)
}

fn s_type_imm(value: u32) -> i64 {
    let imm11_to_5 = bits(value, 25, 32);
    let imm4_to_0 = bits(value, 7, 12);

    sign_extend((imm11_to_5 << 5) | imm4_to_0, 12)
}

fn b_type_imm(value: u32) -> i64 {
    let imm12 = bits(value, 31, 32);
    let imm10_to_5 = bits(value, 25, 31);
    let imm4_to_1 = bits(value, 8, 12);
    let imm11 = bits(value, 7, 8);

    let imm = (imm12 << 12) | (imm11 << 11) | (imm10_to_5 << 5) | (imm4_to_1 << 1);

    sign_extend(imm, 13)
}

fn u_type_imm(value: u32) -> i64 {
    // Sign extend with casting
    (value & 0xFFFF_F000) as i32 as i64
}

fn j_type_imm(value: u32) -> i64 {
    let imm20 = bits(value, 31, 32);
    let imm10_to_1 = bits(value, 21, 31);
    let imm11 = bits(value, 20, 21);
    let imm19_to_12 = bits(value, 12, 20);

    let imm = (imm20 << 20) | (imm19_to_12 << 12) | (imm11 << 11) | (imm10_to_1 << 1);

    sign_extend(imm, 21)
}

impl Instruction {
    pub fn new(instr: u32) -> Self {
        let f7 = f7(instr);
        let f3 = f3(instr);
        let op = op(instr);

        // https://book.rvemu.app/instruction-set/01-rv64i.html
        // https://docs.riscv.org/reference/isa/v20260120/unpriv/intro.html
        match (f7, f3, op) {
            // 32I
            (0x00, 0x0, 0b0110011) => Instruction::r_type(instr, AluOp::Add, AluWidth::DoubleWord),
            (0x20, 0x0, 0b0110011) => Instruction::r_type(instr, AluOp::Sub, AluWidth::DoubleWord),
            (0x00, 0x4, 0b0110011) => Instruction::r_type(instr, AluOp::Xor, AluWidth::DoubleWord),
            (0x00, 0x6, 0b0110011) => Instruction::r_type(instr, AluOp::Or, AluWidth::DoubleWord),
            (0x00, 0x7, 0b0110011) => Instruction::r_type(instr, AluOp::And, AluWidth::DoubleWord),
            (0x00, 0x1, 0b0110011) => Instruction::r_type(instr, AluOp::Sll, AluWidth::DoubleWord),
            (0x00, 0x5, 0b0110011) => Instruction::r_type(instr, AluOp::Srl, AluWidth::DoubleWord),
            (0x20, 0x5, 0b0110011) => Instruction::r_type(instr, AluOp::Sra, AluWidth::DoubleWord),
            (0x00, 0x2, 0b0110011) => Instruction::r_type(instr, AluOp::Slt, AluWidth::DoubleWord),
            (0x00, 0x3, 0b0110011) => Instruction::r_type(instr, AluOp::Sltu, AluWidth::DoubleWord),
            // 64I
            (0x00, 0x0, 0b0111011) => Instruction::r_type(instr, AluOp::Add, AluWidth::Word),
            (0x20, 0x0, 0b0111011) => Instruction::r_type(instr, AluOp::Sub, AluWidth::Word),
            (0x00, 0x1, 0b0111011) => Instruction::r_type(instr, AluOp::Sll, AluWidth::Word),
            (0x00, 0x5, 0b0111011) => Instruction::r_type(instr, AluOp::Srl, AluWidth::Word),
            (0x20, 0x5, 0b0111011) => Instruction::r_type(instr, AluOp::Sra, AluWidth::Word),
            // I-Type
            (_, 0x0, 0b0010011) => Instruction::i_type(instr, AluOp::Add, AluWidth::DoubleWord),
            (_, 0x4, 0b0010011) => Instruction::i_type(instr, AluOp::Xor, AluWidth::DoubleWord),
            (_, 0x6, 0b0010011) => Instruction::i_type(instr, AluOp::Or, AluWidth::DoubleWord),
            (_, 0x7, 0b0010011) => Instruction::i_type(instr, AluOp::And, AluWidth::DoubleWord),
            (f7, 0x1, 0b0010011) if f7 >> 1 == 0x00 => {
                Instruction::i_type(instr, AluOp::Sll, AluWidth::DoubleWord)
            }
            (f7, 0x5, 0b0010011) if f7 >> 1 == 0x00 => {
                Instruction::i_type(instr, AluOp::Srl, AluWidth::DoubleWord)
            }
            (f7, 0x5, 0b0010011) if f7 >> 1 == 0x10 => {
                Instruction::i_type(instr, AluOp::Sra, AluWidth::DoubleWord)
            }
            (_, 0x2, 0b0010011) => Instruction::i_type(instr, AluOp::Slt, AluWidth::DoubleWord),
            (_, 0x3, 0b0010011) => Instruction::i_type(instr, AluOp::Sltu, AluWidth::DoubleWord),
            // Word
            (_, 0x0, 0b0011011) => Instruction::i_type(instr, AluOp::Add, AluWidth::Word),
            (0x00, 0x1, 0b0011011) => Instruction::i_type(instr, AluOp::Sll, AluWidth::Word),
            (0x00, 0x5, 0b0011011) => Instruction::i_type(instr, AluOp::Srl, AluWidth::Word),
            (0x20, 0x5, 0b0011011) => Instruction::i_type(instr, AluOp::Sra, AluWidth::Word),
            // Load
            (_, 0x0, 0b0000011) => Instruction::load(instr, DataSize::Byte, SignExtend::Msb),
            (_, 0x1, 0b0000011) => Instruction::load(instr, DataSize::HalfWord, SignExtend::Msb),
            (_, 0x2, 0b0000011) => Instruction::load(instr, DataSize::Word, SignExtend::Msb),
            (_, 0x3, 0b0000011) => Instruction::load(instr, DataSize::DoubleWord, SignExtend::Zero),
            (_, 0x4, 0b0000011) => Instruction::load(instr, DataSize::Byte, SignExtend::Zero),
            (_, 0x5, 0b0000011) => Instruction::load(instr, DataSize::HalfWord, SignExtend::Zero),
            (_, 0x6, 0b0000011) => Instruction::load(instr, DataSize::Word, SignExtend::Zero),
            // Store
            (_, 0x0, 0b0100011) => Instruction::store(instr, DataSize::Byte),
            (_, 0x1, 0b0100011) => Instruction::store(instr, DataSize::HalfWord),
            (_, 0x2, 0b0100011) => Instruction::store(instr, DataSize::Word),
            (_, 0x3, 0b0100011) => Instruction::store(instr, DataSize::DoubleWord),
            // Branch
            (_, 0x0, 0b1100011) => Instruction::branch(instr, Condition::Eq),
            (_, 0x1, 0b1100011) => Instruction::branch(instr, Condition::Ne),
            (_, 0x4, 0b1100011) => Instruction::branch(instr, Condition::Lt),
            (_, 0x5, 0b1100011) => Instruction::branch(instr, Condition::Ge),
            (_, 0x6, 0b1100011) => Instruction::branch(instr, Condition::Ltu),
            (_, 0x7, 0b1100011) => Instruction::branch(instr, Condition::Geu),
            // jal
            (_, _, 0b1101111) => Instruction::jal(instr),
            // jalr
            (_, 0x0, 0b1100111) => Instruction::jalr(instr),
            // lui
            (_, _, 0b0110111) => Instruction::lui(instr),
            (_, _, 0b0010111) => Instruction::auipc(instr),
            // fence (with Zifencei extension)
            (_, 0x0, 0b0001111) | (_, 0x1, 0b0001111) => Instruction::fence(),
            // ecall
            _ if instr == 0x00000073 => Instruction::ecall(),
            // ebreak
            _ if instr == 0x00100073 => Instruction::ebreak(),
            // M extension
            (0x01, 0x0, 0b0110011) => Instruction::r_type(instr, AluOp::Mul, AluWidth::DoubleWord),
            (0x01, 0x1, 0b0110011) => {
                Instruction::r_type(instr, AluOp::MulHigh, AluWidth::DoubleWord)
            }
            (0x01, 0x2, 0b0110011) => {
                Instruction::r_type(instr, AluOp::MulHighSignedU, AluWidth::DoubleWord)
            }
            (0x01, 0x3, 0b0110011) => {
                Instruction::r_type(instr, AluOp::MulHighU, AluWidth::DoubleWord)
            }
            (0x01, 0x4, 0b0110011) => Instruction::r_type(instr, AluOp::Div, AluWidth::DoubleWord),
            (0x01, 0x5, 0b0110011) => Instruction::r_type(instr, AluOp::DivU, AluWidth::DoubleWord),
            (0x01, 0x6, 0b0110011) => Instruction::r_type(instr, AluOp::Rem, AluWidth::DoubleWord),
            (0x01, 0x7, 0b0110011) => Instruction::r_type(instr, AluOp::RemU, AluWidth::DoubleWord),
            (0x01, 0x0, 0b0111011) => Instruction::r_type(instr, AluOp::Mul, AluWidth::Word),
            (0x01, 0x4, 0b0111011) => Instruction::r_type(instr, AluOp::Div, AluWidth::Word),
            (0x01, 0x5, 0b0111011) => Instruction::r_type(instr, AluOp::DivU, AluWidth::Word),
            (0x01, 0x6, 0b0111011) => Instruction::r_type(instr, AluOp::Rem, AluWidth::Word),
            (0x01, 0x7, 0b0111011) => Instruction::r_type(instr, AluOp::RemU, AluWidth::Word),
            // F + D extension
            (_, 0x2, 0b0000111) => Instruction::float_load(instr, FpuWidth::Single),
            (_, 0x3, 0b0000111) => Instruction::float_load(instr, FpuWidth::Double),
            (_, 0x2, 0b0100111) => Instruction::float_store(instr, FpuWidth::Single),
            (_, 0x3, 0b0100111) => Instruction::float_store(instr, FpuWidth::Double),
            (f7, rm, 0b1000011) if f7 & 0b11 == 0 => Instruction::float_fused(
                instr,
                RoundingMode::from_bits(rm),
                FusedOp::Add,
                FpuWidth::Single,
            ),
            (f7, rm, 0b1000011) if f7 & 0b11 == 1 => Instruction::float_fused(
                instr,
                RoundingMode::from_bits(rm),
                FusedOp::Add,
                FpuWidth::Double,
            ),
            (f7, rm, 0b1000111) if f7 & 0b11 == 0 => Instruction::float_fused(
                instr,
                RoundingMode::from_bits(rm),
                FusedOp::Sub,
                FpuWidth::Single,
            ),
            (f7, rm, 0b1000111) if f7 & 0b11 == 1 => Instruction::float_fused(
                instr,
                RoundingMode::from_bits(rm),
                FusedOp::Sub,
                FpuWidth::Double,
            ),
            (f7, rm, 0b1001011) if f7 & 0b11 == 0 => Instruction::float_fused(
                instr,
                RoundingMode::from_bits(rm),
                FusedOp::NegateSub,
                FpuWidth::Single,
            ),
            (f7, rm, 0b1001011) if f7 & 0b11 == 1 => Instruction::float_fused(
                instr,
                RoundingMode::from_bits(rm),
                FusedOp::NegateSub,
                FpuWidth::Double,
            ),
            (f7, rm, 0b1001111) if f7 & 0b11 == 0 => Instruction::float_fused(
                instr,
                RoundingMode::from_bits(rm),
                FusedOp::NegateAdd,
                FpuWidth::Single,
            ),
            (f7, rm, 0b1001111) if f7 & 0b11 == 1 => Instruction::float_fused(
                instr,
                RoundingMode::from_bits(rm),
                FusedOp::NegateAdd,
                FpuWidth::Double,
            ),
            (0x00, rm, 0b1010011) => Instruction::float_arithmetic(
                instr,
                RoundingMode::from_bits(rm),
                FpuArithmeticOp::Add,
                FpuWidth::Single,
            ),
            (0x01, rm, 0b1010011) => Instruction::float_arithmetic(
                instr,
                RoundingMode::from_bits(rm),
                FpuArithmeticOp::Add,
                FpuWidth::Double,
            ),
            (0x04, rm, 0b1010011) => Instruction::float_arithmetic(
                instr,
                RoundingMode::from_bits(rm),
                FpuArithmeticOp::Sub,
                FpuWidth::Single,
            ),
            (0x05, rm, 0b1010011) => Instruction::float_arithmetic(
                instr,
                RoundingMode::from_bits(rm),
                FpuArithmeticOp::Sub,
                FpuWidth::Double,
            ),
            (0x08, rm, 0b1010011) => Instruction::float_arithmetic(
                instr,
                RoundingMode::from_bits(rm),
                FpuArithmeticOp::Mul,
                FpuWidth::Single,
            ),
            (0x09, rm, 0b1010011) => Instruction::float_arithmetic(
                instr,
                RoundingMode::from_bits(rm),
                FpuArithmeticOp::Mul,
                FpuWidth::Double,
            ),
            (0x0c, rm, 0b1010011) => Instruction::float_arithmetic(
                instr,
                RoundingMode::from_bits(rm),
                FpuArithmeticOp::Div,
                FpuWidth::Single,
            ),
            (0x0d, rm, 0b1010011) => Instruction::float_arithmetic(
                instr,
                RoundingMode::from_bits(rm),
                FpuArithmeticOp::Div,
                FpuWidth::Double,
            ),
            (0x2c, rm, 0b1010011) if rs2(instr) == 0 => {
                Instruction::float_sqrt(instr, RoundingMode::from_bits(rm), FpuWidth::Single)
            }
            (0x2d, rm, 0b1010011) if rs2(instr) == 0 => {
                Instruction::float_sqrt(instr, RoundingMode::from_bits(rm), FpuWidth::Double)
            }
            (0x10, 0x0, 0b1010011) => Instruction::float_sign_injection(
                instr,
                SignInjectionOp::Standard,
                FpuWidth::Single,
            ),
            (0x11, 0x0, 0b1010011) => Instruction::float_sign_injection(
                instr,
                SignInjectionOp::Standard,
                FpuWidth::Double,
            ),
            (0x10, 0x1, 0b1010011) => {
                Instruction::float_sign_injection(instr, SignInjectionOp::Negate, FpuWidth::Single)
            }
            (0x11, 0x1, 0b1010011) => {
                Instruction::float_sign_injection(instr, SignInjectionOp::Negate, FpuWidth::Double)
            }
            (0x10, 0x2, 0b1010011) => {
                Instruction::float_sign_injection(instr, SignInjectionOp::Xor, FpuWidth::Single)
            }
            (0x11, 0x2, 0b1010011) => {
                Instruction::float_sign_injection(instr, SignInjectionOp::Xor, FpuWidth::Double)
            }
            (0x14, 0x0, 0b1010011) => Instruction::float_min(instr, FpuWidth::Single),
            (0x15, 0x0, 0b1010011) => Instruction::float_min(instr, FpuWidth::Double),
            (0x14, 0x1, 0b1010011) => Instruction::float_max(instr, FpuWidth::Single),
            (0x15, 0x1, 0b1010011) => Instruction::float_max(instr, FpuWidth::Double),
            (0x60, rm, 0b1010011) if rs2(instr) == 0 => Instruction::float_to_int(
                instr,
                RoundingMode::from_bits(rm),
                ToIntOp::Signed,
                FpuWidth::Single,
            ),
            (0x61, rm, 0b1010011) if rs2(instr) == 0 => Instruction::float_to_int(
                instr,
                RoundingMode::from_bits(rm),
                ToIntOp::Signed,
                FpuWidth::Double,
            ),
            (0x60, rm, 0b1010011) if rs2(instr) == 1 => Instruction::float_to_int(
                instr,
                RoundingMode::from_bits(rm),
                ToIntOp::Unsigned,
                FpuWidth::Single,
            ),
            (0x61, rm, 0b1010011) if rs2(instr) == 1 => Instruction::float_to_int(
                instr,
                RoundingMode::from_bits(rm),
                ToIntOp::Unsigned,
                FpuWidth::Double,
            ),
            (0x78, 0x0, 0b1010011) if rs2(instr) == 0 => {
                Instruction::move_int_to_float(instr, FpuWidth::Single)
            }
            (0x79, 0x0, 0b1010011) if rs2(instr) == 0 => {
                Instruction::move_int_to_float(instr, FpuWidth::Double)
            }
            (0x50, 0x2, 0b1010011) => Instruction::float_equal(instr, FpuWidth::Single),
            (0x51, 0x2, 0b1010011) => Instruction::float_equal(instr, FpuWidth::Double),
            (0x50, 0x1, 0b1010011) => Instruction::float_less_than(instr, FpuWidth::Single),
            (0x51, 0x1, 0b1010011) => Instruction::float_less_than(instr, FpuWidth::Double),
            (0x50, 0x0, 0b1010011) => {
                Instruction::float_less_than_or_equal(instr, FpuWidth::Single)
            }
            (0x51, 0x0, 0b1010011) => {
                Instruction::float_less_than_or_equal(instr, FpuWidth::Double)
            }
            (0x70, 0x1, 0b1010011) if rs2(instr) == 0 => {
                Instruction::float_class(instr, FpuWidth::Single)
            }
            (0x71, 0x1, 0b1010011) if rs2(instr) == 0 => {
                Instruction::float_class(instr, FpuWidth::Double)
            }
            (0x68, rm, 0b1010011) if rs2(instr) == 0 => Instruction::float_from_int(
                instr,
                RoundingMode::from_bits(rm),
                FromIntOp::Signed,
                FpuWidth::Single,
            ),
            (0x69, rm, 0b1010011) if rs2(instr) == 0 => Instruction::float_from_int(
                instr,
                RoundingMode::from_bits(rm),
                FromIntOp::Signed,
                FpuWidth::Double,
            ),
            (0x68, rm, 0b1010011) if rs2(instr) == 1 => Instruction::float_from_int(
                instr,
                RoundingMode::from_bits(rm),
                FromIntOp::Unsigned,
                FpuWidth::Single,
            ),
            (0x69, rm, 0b1010011) if rs2(instr) == 1 => Instruction::float_from_int(
                instr,
                RoundingMode::from_bits(rm),
                FromIntOp::Unsigned,
                FpuWidth::Double,
            ),
            (0x70, 0x0, 0b1010011) if rs2(instr) == 0 => {
                Instruction::move_float_to_int(instr, FpuWidth::Single)
            }
            (0x71, 0x0, 0b1010011) if rs2(instr) == 0 => {
                Instruction::move_float_to_int(instr, FpuWidth::Double)
            }
            (0x60, rm, 0b1010011) if rs2(instr) == 0b10 => Instruction::float_to_int(
                instr,
                RoundingMode::from_bits(rm),
                ToIntOp::SignedDouble,
                FpuWidth::Single,
            ),
            (0x61, rm, 0b1010011) if rs2(instr) == 0b10 => Instruction::float_to_int(
                instr,
                RoundingMode::from_bits(rm),
                ToIntOp::SignedDouble,
                FpuWidth::Double,
            ),
            (0x60, rm, 0b1010011) if rs2(instr) == 0b11 => Instruction::float_to_int(
                instr,
                RoundingMode::from_bits(rm),
                ToIntOp::UnsignedDouble,
                FpuWidth::Single,
            ),
            (0x61, rm, 0b1010011) if rs2(instr) == 0b11 => Instruction::float_to_int(
                instr,
                RoundingMode::from_bits(rm),
                ToIntOp::UnsignedDouble,
                FpuWidth::Double,
            ),
            (0x68, rm, 0b1010011) if rs2(instr) == 0b10 => Instruction::float_from_int(
                instr,
                RoundingMode::from_bits(rm),
                FromIntOp::SignedDouble,
                FpuWidth::Single,
            ),
            (0x69, rm, 0b1010011) if rs2(instr) == 0b10 => Instruction::float_from_int(
                instr,
                RoundingMode::from_bits(rm),
                FromIntOp::SignedDouble,
                FpuWidth::Double,
            ),
            (0x68, rm, 0b1010011) if rs2(instr) == 0b11 => Instruction::float_from_int(
                instr,
                RoundingMode::from_bits(rm),
                FromIntOp::UnsignedDouble,
                FpuWidth::Single,
            ),
            (0x69, rm, 0b1010011) if rs2(instr) == 0b11 => Instruction::float_from_int(
                instr,
                RoundingMode::from_bits(rm),
                FromIntOp::UnsignedDouble,
                FpuWidth::Double,
            ),
            (0x20, rm, 0b1010011) if rs2(instr) == 1 => {
                Instruction::float_to_single(instr, RoundingMode::from_bits(rm))
            }
            (0x21, rm, 0b1010011) if rs2(instr) == 0 => {
                Instruction::float_to_double(instr, RoundingMode::from_bits(rm))
            }

            (f7, f3, op) => unimplemented!("0x{:x} 0x{:x} 0b{:b}", f7, f3, op),
        }
    }

    #[allow(unused)]
    pub fn from_bytes(bytes: [u8; 4]) -> Self {
        Self::new(u32::from_le_bytes(bytes))
    }

    fn r_type(instruction: u32, alu_op: AluOp, alu_width: AluWidth) -> Self {
        Self::AluRType {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            alu_op,
            alu_width,
        }
    }

    fn i_type(instruction: u32, alu_op: AluOp, alu_width: AluWidth) -> Self {
        Self::AluIType {
            rd: rd(instruction),
            rs1: rs1(instruction),
            imm: i_type_imm(instruction),
            alu_op,
            alu_width,
        }
    }

    fn load(instruction: u32, size: DataSize, extend: SignExtend) -> Self {
        Self::Load {
            rd: rd(instruction),
            rs1: rs1(instruction),
            imm: i_type_imm(instruction),
            size,
            extend,
        }
    }

    fn store(instruction: u32, size: DataSize) -> Self {
        Self::Store {
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            imm: s_type_imm(instruction),
            size,
        }
    }

    fn branch(instruction: u32, cond: Condition) -> Self {
        Self::Branch {
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            imm: b_type_imm(instruction),
            cond,
        }
    }

    fn jal(instruction: u32) -> Self {
        Self::Jal {
            rd: rd(instruction),
            imm: j_type_imm(instruction),
        }
    }

    fn jalr(instruction: u32) -> Self {
        Self::Jalr {
            rd: rd(instruction),
            rs1: rs1(instruction),
            imm: i_type_imm(instruction),
        }
    }

    fn lui(instruction: u32) -> Self {
        Self::Lui {
            rd: rd(instruction),
            imm: u_type_imm(instruction),
        }
    }

    fn auipc(instruction: u32) -> Self {
        Self::Auipc {
            rd: rd(instruction),
            imm: u_type_imm(instruction),
        }
    }

    fn fence() -> Self {
        Self::Fence
    }

    fn ecall() -> Self {
        Self::ECall
    }

    fn ebreak() -> Self {
        Self::EBreak
    }

    fn float_arithmetic(
        instruction: u32,
        rm: RoundingMode,
        op: FpuArithmeticOp,
        width: FpuWidth,
    ) -> Self {
        Self::FpuArithmetic {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            rm,
            op,
            width,
        }
    }

    fn float_fused(instruction: u32, rm: RoundingMode, op: FusedOp, width: FpuWidth) -> Self {
        Self::FpuFused {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            rs3: rs3(instruction),
            rm,
            op,
            width,
        }
    }

    fn float_sqrt(instruction: u32, rm: RoundingMode, width: FpuWidth) -> Self {
        Self::Sqrt {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rm,
            width,
        }
    }

    fn float_sign_injection(instruction: u32, op: SignInjectionOp, width: FpuWidth) -> Self {
        Self::SignInjection {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            op,
            width,
        }
    }

    fn float_min(instruction: u32, width: FpuWidth) -> Self {
        Self::Min {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            width,
        }
    }

    fn float_max(instruction: u32, width: FpuWidth) -> Self {
        Self::Max {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            width,
        }
    }

    fn float_to_int(instruction: u32, rm: RoundingMode, op: ToIntOp, width: FpuWidth) -> Self {
        Self::FloatToInt {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rm,
            op,
            width,
        }
    }

    fn float_from_int(instruction: u32, rm: RoundingMode, op: FromIntOp, width: FpuWidth) -> Self {
        Self::IntToFloat {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rm,
            op,
            width,
        }
    }

    fn move_float_to_int(instruction: u32, width: FpuWidth) -> Self {
        Self::MoveFloatToInt {
            rd: rd(instruction),
            rs1: rs1(instruction),
            width,
        }
    }

    fn move_int_to_float(instruction: u32, width: FpuWidth) -> Self {
        Self::MoveIntToFloat {
            rd: rd(instruction),
            rs1: rs1(instruction),
            width,
        }
    }

    fn float_equal(instruction: u32, width: FpuWidth) -> Self {
        Self::FloatCompare {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            op: FpuCompare::Equal,
            width,
        }
    }

    fn float_less_than(instruction: u32, width: FpuWidth) -> Self {
        Self::FloatCompare {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            op: FpuCompare::LessThan,
            width,
        }
    }

    fn float_less_than_or_equal(instruction: u32, width: FpuWidth) -> Self {
        Self::FloatCompare {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            op: FpuCompare::LessThanOrEqual,
            width,
        }
    }

    fn float_class(instruction: u32, width: FpuWidth) -> Self {
        Self::Class {
            rd: rd(instruction),
            rs1: rs1(instruction),
            width,
        }
    }

    fn float_to_single(instruction: u32, rm: RoundingMode) -> Self {
        Self::DoubleToSingle {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rm,
        }
    }

    fn float_to_double(instruction: u32, rm: RoundingMode) -> Self {
        Self::SingleToDouble {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rm,
        }
    }

    fn float_load(instruction: u32, width: FpuWidth) -> Self {
        Self::FpuLoad {
            rd: rd(instruction),
            rs1: rs1(instruction),
            imm: i_type_imm(instruction),
            width,
        }
    }

    fn float_store(instruction: u32, width: FpuWidth) -> Self {
        Self::FpuStore {
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            imm: s_type_imm(instruction),
            width,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FetchError {
    Misaligned { pc: u64 },
    OutOfRange { pc: u64 },
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct InstructionLoadError;

pub struct InstructionMemory {
    instructions: Box<[u32]>,
    base_address: u64,
}

impl InstructionMemory {
    #[allow(unused)]
    pub fn new(instructions: &[u32], base_address: u64) -> Self {
        Self {
            instructions: Box::from(instructions),
            base_address,
        }
    }

    pub fn from_bytes(bytes: &[u8], base_address: u64) -> Result<Self, InstructionLoadError> {
        let (instructions, leftover) = bytes.as_chunks::<4>();
        if leftover.is_empty() {
            let instructions = instructions
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();

            Ok(Self {
                instructions,
                base_address,
            })
        } else {
            Err(InstructionLoadError)
        }
    }

    pub fn fetch(&self, pc: u64) -> Result<Instruction, FetchError> {
        if !pc.is_multiple_of(4) {
            return Err(FetchError::Misaligned { pc });
        }

        let offset = pc
            .checked_sub(self.base_address)
            .ok_or(FetchError::OutOfRange { pc })?;
        let idx = usize::try_from(offset / 4).map_err(|_| FetchError::OutOfRange { pc })?;

        self.instructions
            .get(idx)
            .map(|&instr| Instruction::new(instr))
            .ok_or(FetchError::OutOfRange { pc })
    }
}

#[cfg(test)]
mod test {
    use super::*;

    // https://luplab.gitlab.io/rvcodecjs/#q=ld&abi=false&isa=AUTO

    #[test]
    fn decode_r_type_all() {
        let cases = [
            (0x007302b3, AluOp::Add, AluWidth::DoubleWord),
            (0x407302b3, AluOp::Sub, AluWidth::DoubleWord),
            (0x007342b3, AluOp::Xor, AluWidth::DoubleWord),
            (0x007362b3, AluOp::Or, AluWidth::DoubleWord),
            (0x007372b3, AluOp::And, AluWidth::DoubleWord),
            (0x007312b3, AluOp::Sll, AluWidth::DoubleWord),
            (0x007352b3, AluOp::Srl, AluWidth::DoubleWord),
            (0x407352b3, AluOp::Sra, AluWidth::DoubleWord),
            (0x007322b3, AluOp::Slt, AluWidth::DoubleWord),
            (0x007332b3, AluOp::Sltu, AluWidth::DoubleWord),
            (0x007302bb, AluOp::Add, AluWidth::Word),
            (0x407302bb, AluOp::Sub, AluWidth::Word),
            (0x007312bb, AluOp::Sll, AluWidth::Word),
            (0x007352bb, AluOp::Srl, AluWidth::Word),
            (0x407352bb, AluOp::Sra, AluWidth::Word),
        ];

        for (raw, alu_op, alu_width) in cases {
            assert_eq!(
                Instruction::new(raw),
                Instruction::AluRType {
                    rd: 5,
                    rs1: 6,
                    rs2: 7,
                    alu_op,
                    alu_width,
                }
            );
        }
    }

    #[test]
    fn decode_i_type_and_shifts() {
        // Negative 12-bit immediate (-2048)
        assert_eq!(
            Instruction::new(0x80010093), // addi x1, x2, -2048
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: -2048,
                alu_op: AluOp::Add,
                alu_width: AluWidth::DoubleWord,
            }
        );

        // RV64 6-bit shamt (shamt = 63 sets bit 25, making f7 = 0x01 / 0x21)
        assert_eq!(
            Instruction::new(0x03f11093), // slli x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 63,
                alu_op: AluOp::Sll,
                alu_width: AluWidth::DoubleWord,
            }
        );
        assert_eq!(
            Instruction::new(0x03f15093), // srli x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 63,
                alu_op: AluOp::Srl,
                alu_width: AluWidth::DoubleWord,
            }
        );
        assert_eq!(
            Instruction::new(0x43f15093), // srai x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 0x43f, // upper bits encode SRA; ALU masks shamt
                alu_op: AluOp::Sra,
                alu_width: AluWidth::DoubleWord,
            }
        );

        // RV64I 32-bit word shifts (5-bit shamt = 31)
        assert_eq!(
            Instruction::new(0x01f1109b), // slliw x1, x2, 31
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 31,
                alu_op: AluOp::Sll,
                alu_width: AluWidth::Word,
            }
        );
        assert_eq!(
            Instruction::new(0x01f1509b), // srliw x1, x2, 31
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 31,
                alu_op: AluOp::Srl,
                alu_width: AluWidth::Word,
            }
        );
        assert_eq!(
            Instruction::new(0x41f1509b), // sraiw x1, x2, 31
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 0x41f,
                alu_op: AluOp::Sra,
                alu_width: AluWidth::Word,
            }
        );
    }

    #[test]
    fn decode_loads_and_stores() {
        let loads = [
            (0xffc10083, DataSize::Byte, SignExtend::Msb), // lb x1, -4(x2)
            (0xffc11083, DataSize::HalfWord, SignExtend::Msb), // lh x1, -4(x2)
            (0xffc12083, DataSize::Word, SignExtend::Msb), // lw x1, -4(x2)
            (0xffc13083, DataSize::DoubleWord, SignExtend::Zero), // ld x1, -4(x2)
            (0xffc14083, DataSize::Byte, SignExtend::Zero), // lbu x1, -4(x2)
            (0xffc15083, DataSize::HalfWord, SignExtend::Zero), // lhu x1, -4(x2)
            (0xffc16083, DataSize::Word, SignExtend::Zero), // lwu x1, -4(x2)
        ];

        for (raw, size, extend) in loads {
            assert_eq!(
                Instruction::new(raw),
                Instruction::Load {
                    rd: 1,
                    rs1: 2,
                    imm: -4,
                    size,
                    extend,
                }
            );
        }

        let stores = [
            (0xfe220823, DataSize::Byte),       // sb x2, -16(x4)
            (0xfe221823, DataSize::HalfWord),   // sh x2, -16(x4)
            (0xfe223823, DataSize::DoubleWord), // sd x2, -16(x4)
        ];

        for (raw, size) in stores {
            assert_eq!(
                Instruction::new(raw),
                Instruction::Store {
                    rs1: 4,
                    rs2: 2,
                    imm: -16,
                    size,
                }
            );
        }
    }

    #[test]
    fn decode_branches_and_jumps() {
        let branches = [
            (0xfe208ce3, -8, Condition::Eq),    // beq x1, x2, -8
            (0x00209863, 16, Condition::Ne),    // bne x1, x2, 16
            (0x8020c063, -4096, Condition::Lt), // blt x1, x2, -4096 (min B-imm)
            (0x7e20dfe3, 4094, Condition::Ge),  // bge x1, x2, 4094  (max B-imm)
            (0xfe20ece3, -8, Condition::Ltu),   // bltu x1, x2, -8
            (0x0020f463, 8, Condition::Geu),    // bgeu x1, x2, 8
        ];

        for (raw, imm, cond) in branches {
            assert_eq!(
                Instruction::new(raw),
                Instruction::Branch {
                    rs1: 1,
                    rs2: 2,
                    imm,
                    cond,
                }
            );
        }

        // JAL min (-1 MiB) and max (+1 MiB - 2) offsets
        assert_eq!(
            Instruction::new(0x800000ef), // jal x1, -1048576
            Instruction::Jal {
                rd: 1,
                imm: -1_048_576,
            }
        );
        assert_eq!(
            Instruction::new(0x7ffff0ef), // jal x1, 1048574
            Instruction::Jal {
                rd: 1,
                imm: 1_048_574,
            }
        );

        assert_eq!(
            Instruction::new(0xff4100e7), // jalr x1, -12(x2)
            Instruction::Jalr {
                rd: 1,
                rs1: 2,
                imm: -12,
            }
        );
    }

    #[test]
    fn decode_upper_and_system() {
        // Sign-extension of bit 31 in U-type immediates
        assert_eq!(
            Instruction::new(0x800000b7), // lui x1, 0x80000
            Instruction::Lui {
                rd: 1,
                imm: -0x8000_0000,
            }
        );
        assert_eq!(
            Instruction::new(0x12345097), // auipc x1, 0x12345
            Instruction::Auipc {
                rd: 1,
                imm: 0x1234_5000,
            }
        );

        assert_eq!(Instruction::new(0x0000000f), Instruction::Fence);
        assert_eq!(Instruction::new(0x0000100f), Instruction::Fence);
        assert_eq!(Instruction::new(0x00000073), Instruction::ECall);
        assert_eq!(Instruction::new(0x00100073), Instruction::EBreak);
        assert_eq!(
            Instruction::from_bytes(0x00100073u32.to_le_bytes()),
            Instruction::EBreak
        );
    }

    #[test]
    fn decode_m_extension() {
        let cases = [
            (0x023100b3, AluOp::Mul, AluWidth::DoubleWord),
            (0x023110b3, AluOp::MulHigh, AluWidth::DoubleWord),
            (0x023120b3, AluOp::MulHighSignedU, AluWidth::DoubleWord),
            (0x023130b3, AluOp::MulHighU, AluWidth::DoubleWord),
            (0x023140b3, AluOp::Div, AluWidth::DoubleWord),
            (0x023150b3, AluOp::DivU, AluWidth::DoubleWord),
            (0x023160b3, AluOp::Rem, AluWidth::DoubleWord),
            (0x023170b3, AluOp::RemU, AluWidth::DoubleWord),
            (0x023100bb, AluOp::Mul, AluWidth::Word),
            (0x023140bb, AluOp::Div, AluWidth::Word),
            (0x023150bb, AluOp::DivU, AluWidth::Word),
            (0x023160bb, AluOp::Rem, AluWidth::Word),
            (0x023170bb, AluOp::RemU, AluWidth::Word),
        ];

        for (raw, alu_op, alu_width) in cases {
            assert_eq!(
                Instruction::r_type(raw, alu_op, alu_width),
                Instruction::AluRType {
                    rd: 1,
                    rs1: 2,
                    rs2: 3,
                    alu_op,
                    alu_width,
                }
            )
        }
    }

    #[test]
    fn decode_fpu_loads_and_stores() {
        let loads = [
            (0x20032287, FpuWidth::Single),
            (0x20033287, FpuWidth::Double),
        ];

        for (raw, width) in loads {
            assert_eq!(
                Instruction::float_load(raw, width),
                Instruction::FpuLoad {
                    rd: 5,
                    rs1: 6,
                    imm: 512,
                    width,
                }
            );
        }

        let stores = [
            (0x20532027, FpuWidth::Single),
            (0x20533027, FpuWidth::Double),
        ];

        for (raw, width) in stores {
            assert_eq!(
                Instruction::float_store(raw, width),
                Instruction::FpuStore {
                    rs1: 6,
                    rs2: 5,
                    imm: 512,
                    width,
                }
            );
        }
    }

    #[test]
    fn test_float_type_r4_fused_instructions() {
        // fmadd.s f1, f2, f3, f4  (rm = RNE = 0b000) -> 0x203100c3
        assert_eq!(
            Instruction::float_fused(
                0x2031_00c3,
                RoundingMode::Near,
                FusedOp::Add,
                FpuWidth::Single
            ),
            Instruction::FpuFused {
                rd: 1,
                rs1: 2,
                rs2: 3,
                rs3: 4,
                rm: RoundingMode::Near,
                op: FusedOp::Add,
                width: FpuWidth::Single,
            }
        );

        // fmsub.d f10, f11, f12, f13  (rm = RTZ = 0b001) -> 0x6ac59547
        assert_eq!(
            Instruction::float_fused(
                0x6ac5_9547,
                RoundingMode::Zero,
                FusedOp::Sub,
                FpuWidth::Double
            ),
            Instruction::FpuFused {
                rd: 10,
                rs1: 11,
                rs2: 12,
                rs3: 13,
                rm: RoundingMode::Zero,
                op: FusedOp::Sub,
                width: FpuWidth::Double,
            }
        );

        // fnmsub.s f5, f6, f7, f8  (rm = DYN = 0b111) -> 0x407372cb
        assert_eq!(
            Instruction::float_fused(
                0x4073_72cb,
                RoundingMode::Dyn,
                FusedOp::NegateAdd,
                FpuWidth::Single
            ),
            Instruction::FpuFused {
                rd: 5,
                rs1: 6,
                rs2: 7,
                rs3: 8,
                rm: RoundingMode::Dyn,
                op: FusedOp::NegateAdd,
                width: FpuWidth::Single,
            }
        );

        // fnmadd.d f20, f21, f22, f23  (rm = RDN = 0b010) -> 0xbb6aaa4f
        assert_eq!(
            Instruction::float_fused(
                0xbb6a_aa4f,
                RoundingMode::Down,
                FusedOp::NegateSub,
                FpuWidth::Double
            ),
            Instruction::FpuFused {
                rd: 20,
                rs1: 21,
                rs2: 22,
                rs3: 23,
                rm: RoundingMode::Down,
                op: FusedOp::NegateSub,
                width: FpuWidth::Double,
            }
        );
    }

    #[test]
    fn float_type_non_fused_has_none_rs3() {
        // fadd.s f3, f4, f5  (rm = RNE = 0b000) -> 0x005201d3
        assert_eq!(
            Instruction::float_arithmetic(
                0x0052_01d3,
                RoundingMode::Near,
                FpuArithmeticOp::Add,
                FpuWidth::Single
            ),
            Instruction::FpuArithmetic {
                rd: 3,
                rs1: 4,
                rs2: 5,
                rm: RoundingMode::Near,
                op: FpuArithmeticOp::Add,
                width: FpuWidth::Single,
            }
        );

        // fsqrt.d f9, f10  (rm = RUP = 0b011) -> 0x5a0534d3
        assert_eq!(
            Instruction::float_sqrt(0x5a05_34d3, RoundingMode::Up, FpuWidth::Double),
            Instruction::Sqrt {
                rd: 9,
                rs1: 10,
                rm: RoundingMode::Up,
                width: FpuWidth::Double,
            }
        );
    }

    #[test]
    fn float_load_positive_and_negative_immediates() {
        // flw f2, 16(x10) -> 0x01052107
        assert_eq!(
            Instruction::float_load(0x0105_2107, FpuWidth::Single),
            Instruction::FpuLoad {
                rd: 2,
                rs1: 10,
                imm: 16,
                width: FpuWidth::Single,
            }
        );

        // fld f31, -64(x1) -> 0xfc00bf87
        assert_eq!(
            Instruction::float_load(0xfc00_bf87, FpuWidth::Double),
            Instruction::FpuLoad {
                rd: 31,
                rs1: 1,
                imm: -64,
                width: FpuWidth::Double,
            }
        );
    }

    #[test]
    fn float_store_positive_and_negative_immediates() {
        // fsw f5, 24(x8) -> 0x00542c27
        assert_eq!(
            Instruction::float_store(0x0054_2c27, FpuWidth::Single),
            Instruction::FpuStore {
                rs1: 8,
                rs2: 5,
                imm: 24,
                width: FpuWidth::Single,
            }
        );

        // fsd f14, -128(x2) -> 0xf8e13027
        assert_eq!(
            Instruction::float_store(0xf8e1_3027, FpuWidth::Double),
            Instruction::FpuStore {
                rs1: 2,
                rs2: 14,
                imm: -128,
                width: FpuWidth::Double,
            }
        );
    }
}
