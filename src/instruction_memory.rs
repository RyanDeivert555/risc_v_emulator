use std::sync::atomic::Ordering;

use crate::{
    data_memory::{DataSize, SignExtend},
    fpu::{FloatSize, RoundingMode},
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmoOp {
    Swap,
    Add,
    Xor,
    And,
    Or,
    Min,
    Max,
    MinU,
    MaxU,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum WordSize {
    Single,
    Double,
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
pub enum CsrOp {
    Write,
    Set,
    Clear,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CsrSource {
    Register(u8),
    Imm(u8),
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub struct IllegalEncoding {
    instruction: u32,
}

impl std::fmt::Debug for IllegalEncoding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "illegal encoding 0x{:x}", self.instruction)
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Instruction {
    Illegal(IllegalEncoding),
    AluRType {
        rd: u8,
        rs1: u8,
        rs2: u8,
        op: AluOp,
        width: WordSize,
    },
    AluIType {
        rd: u8,
        rs1: u8,
        imm: i64,
        op: AluOp,
        width: WordSize,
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
        width: FloatSize,
    },
    FpuStore {
        rs1: u8,
        rs2: u8,
        imm: i64,
        width: FloatSize,
    },
    FpuFused {
        rd: u8,
        rs1: u8,
        rs2: u8,
        rs3: u8,
        rm: RoundingMode,
        op: FusedOp,
        width: FloatSize,
    },
    FpuArithmetic {
        rd: u8,
        rs1: u8,
        rs2: u8,
        rm: RoundingMode,
        op: FpuArithmeticOp,
        width: FloatSize,
    },
    Sqrt {
        rd: u8,
        rs1: u8,
        rm: RoundingMode,
        width: FloatSize,
    },
    SignInjection {
        rd: u8,
        rs1: u8,
        rs2: u8,
        op: SignInjectionOp,
        width: FloatSize,
    },
    Min {
        rd: u8,
        rs1: u8,
        rs2: u8,
        width: FloatSize,
    },
    Max {
        rd: u8,
        rs1: u8,
        rs2: u8,
        width: FloatSize,
    },
    FloatToInt {
        rd: u8,
        rs1: u8,
        rm: RoundingMode,
        op: ToIntOp,
        width: FloatSize,
    },
    IntToFloat {
        rd: u8,
        rs1: u8,
        rm: RoundingMode,
        op: FromIntOp,
        width: FloatSize,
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
        width: FloatSize,
    },
    MoveIntToFloat {
        rd: u8,
        rs1: u8,
        width: FloatSize,
    },
    FloatCompare {
        rd: u8,
        rs1: u8,
        rs2: u8,
        op: FpuCompare,
        width: FloatSize,
    },
    Class {
        rd: u8,
        rs1: u8,
        width: FloatSize,
    },
    LoadReserved {
        rd: u8,
        rs1: u8,
        size: DataSize,
        ordering: Ordering,
    },
    StoreConditional {
        rd: u8,
        rs1: u8,
        rs2: u8,
        size: DataSize,
        ordering: Ordering,
    },
    Atomic {
        rd: u8,
        rs1: u8,
        rs2: u8,
        width: WordSize,
        ordering: Ordering,
        op: AmoOp,
    },
    Csr {
        rd: u8,
        source: CsrSource,
        csr: u16,
        op: CsrOp,
    },
}

fn bits(value: u32, start: u32, end: u32) -> u32 {
    let mask = (1u32 << (end - start)) - 1;

    (value >> start) & mask
}

fn sign_extend(value: u32, width: u32) -> i64 {
    let shift = u32::BITS - width;

    ((value << shift).cast_signed() >> shift) as i64
}

fn f7(value: u32) -> u8 {
    bits(value, 25, 32) as _
}

fn rs3(value: u32) -> u8 {
    bits(value, 27, 32) as _
}

fn f5(value: u32) -> u8 {
    rs3(value)
}

fn rs2(value: u32) -> u8 {
    bits(value, 20, 25) as _
}

fn rs1(value: u32) -> u8 {
    bits(value, 15, 20) as _
}

fn f3(value: u32) -> u8 {
    bits(value, 12, 15) as _
}

fn rd(value: u32) -> u8 {
    bits(value, 7, 12) as _
}

fn op(value: u32) -> u8 {
    bits(value, 0, 7) as _
}

fn ordering(value: u32) -> Ordering {
    match f7(value) & 0b11 {
        0b00 => Ordering::Relaxed,
        0b10 => Ordering::Acquire,
        0b01 => Ordering::Release,
        0b11 => Ordering::SeqCst,
        _ => unreachable!(),
    }
}

fn csr(value: u32) -> u16 {
    (value >> 20) as _
}

fn i_type_imm(value: u32) -> i64 {
    sign_extend(bits(value, 20, 32), 12)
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

fn compressed_f3(value: u16) -> u8 {
    bits(value as _, 13, 16) as _
}

fn compressed_rs2(value: u16) -> u8 {
    bits(value as _, 2, 7) as _
}

fn compressed_rd_rs2_prime(value: u16) -> u8 {
    (bits(value as _, 2, 5) + 8) as _
}

fn compressed_rd_rs1_prime(value: u16) -> u8 {
    (bits(value as _, 7, 10) + 8) as _
}

fn compressed_f2_high(value: u16) -> u8 {
    bits(value as _, 10, 12) as _
}

fn compressed_f2_low(value: u16) -> u8 {
    bits(value as _, 5, 7) as _
}

fn compressed_bit12(value: u16) -> bool {
    bits(value as _, 12, 13) == 1
}

fn compressed_op(value: u16) -> u8 {
    (value & 0b11) as _
}

fn clwsp_imm(value: u16) -> i64 {
    let offset5 = bits(value as _, 12, 13);
    let offset4_to_2 = bits(value as _, 4, 7);
    let offset7_to_6 = bits(value as _, 2, 4);

    ((offset7_to_6 << 6) | (offset5 << 5) | (offset4_to_2 << 2)) as _
}

fn cldsp_imm(value: u16) -> i64 {
    let offset5 = bits(value as _, 12, 13);
    let offset4_to_3 = bits(value as _, 5, 7);
    let offset8_to_6 = bits(value as _, 2, 5);

    ((offset8_to_6 << 6) | (offset5 << 5) | (offset4_to_3 << 3)) as _
}

fn cswsp_imm(value: u16) -> i64 {
    let offset5_to_2 = bits(value as _, 9, 13);
    let offset7_to_6 = bits(value as _, 7, 9);

    ((offset5_to_2 << 2) | (offset7_to_6 << 6)) as _
}

fn csdsp_imm(value: u16) -> i64 {
    let offset5_to_3 = bits(value as _, 10, 13);
    let offset8_to_6 = bits(value as _, 7, 10);

    ((offset5_to_3 << 3) | (offset8_to_6 << 6)) as _
}

fn clw_sw_imm(value: u16) -> i64 {
    let offset5_to_3 = bits(value as _, 10, 13);
    let offset2 = bits(value as _, 6, 7);
    let offset6 = bits(value as _, 5, 6);

    ((offset6 << 6) | (offset5_to_3 << 3) | (offset2 << 2)) as _
}

fn cld_sd_imm(value: u16) -> i64 {
    let offset5_to_3 = bits(value as _, 10, 13);
    let offset7_to_6 = bits(value as _, 5, 7);

    ((offset7_to_6 << 6) | (offset5_to_3 << 3)) as _
}

fn cj_imm(value: u16) -> i64 {
    let offset11 = bits(value as _, 12, 13);
    let offset4 = bits(value as _, 11, 12);
    let offset9_to_8 = bits(value as _, 9, 11);
    let offset10 = bits(value as _, 8, 9);
    let offset6 = bits(value as _, 7, 8);
    let offset7 = bits(value as _, 6, 7);
    let offset3_to_1 = bits(value as _, 3, 6);
    let offset5 = bits(value as _, 2, 3);

    sign_extend(
        (offset11 << 11)
            | (offset10 << 10)
            | (offset9_to_8 << 8)
            | (offset7 << 7)
            | (offset6 << 6)
            | (offset5 << 5)
            | (offset4 << 4)
            | (offset3_to_1 << 1),
        12,
    )
}

fn cb_imm(value: u16) -> i64 {
    let offset8 = bits(value as _, 12, 13);
    let offset4_to_3 = bits(value as _, 10, 12);
    let offset7_to_6 = bits(value as _, 5, 7);
    let offset2_to_1 = bits(value as _, 3, 5);
    let offset5 = bits(value as _, 2, 3);

    sign_extend(
        (offset8 << 8)
            | (offset7_to_6 << 6)
            | (offset5 << 5)
            | (offset4_to_3 << 3)
            | (offset2_to_1 << 1),
        9,
    )
}

fn cli_addi_addiw_imm(value: u16) -> i64 {
    let imm5 = bits(value as _, 12, 13);
    let imm4_to_0 = bits(value as _, 2, 7);

    sign_extend((imm5 << 5) | (imm4_to_0), 6)
}

fn clui_imm(value: u16) -> i64 {
    let nzimm17 = bits(value as _, 12, 13);
    let nzimm16_to_12 = bits(value as _, 2, 7);

    sign_extend((nzimm17 << 17) | (nzimm16_to_12 << 12), 18)
}

fn caddi16sp_imm(value: u16) -> i64 {
    let nzimm9 = bits(value as _, 12, 13);
    let nzimm4 = bits(value as _, 6, 7);
    let nzimm6 = bits(value as _, 5, 6);
    let nzimm8_to_7 = bits(value as _, 3, 5);
    let nzimm5 = bits(value as _, 2, 3);

    sign_extend(
        (nzimm9 << 9) | (nzimm8_to_7 << 7) | (nzimm6 << 6) | (nzimm5 << 5) | (nzimm4 << 4),
        10,
    )
}

fn caddi4sp_imm(value: u16) -> i64 {
    let nzimm5_to_4 = bits(value as _, 11, 13);
    let nzimm9_to_6 = bits(value as _, 7, 11);
    let nzimm2 = bits(value as _, 6, 7);
    let nzimm3 = bits(value as _, 5, 6);

    ((nzimm9_to_6 << 6) | (nzimm5_to_4 << 4) | (nzimm3 << 3) | (nzimm2 << 2)) as _
}

fn c_shamt(value: u16) -> i64 {
    let shamt5 = bits(value as _, 12, 13);
    let shamt4_to_0 = bits(value as _, 2, 7);

    ((shamt5 << 5) | shamt4_to_0) as _
}

#[cold]
fn unsupported(instr: u32) -> ! {
    unimplemented!(
        "unsupported instruction 0x{:08x} (f7=0x{:02x}, f3=0x{:x}, op=0b{:07b})",
        instr,
        f7(instr),
        f3(instr),
        op(instr),
    )
}

#[cold]
fn unsupported_compressed(instr: u16) -> ! {
    unimplemented!(
        "unsupported compressed instruction 0x{:04x} (f3=0x{:x}, op=0b{:02b})",
        instr,
        compressed_f3(instr),
        compressed_op(instr),
    )
}

fn float_size(instr: u32, f7: u8) -> FloatSize {
    match f7 & 0b11 {
        0 => FloatSize::Single,
        1 => FloatSize::Double,
        _ => unsupported(instr),
    }
}

fn fp_mem_size(instr: u32, f3: u8) -> FloatSize {
    match f3 {
        0x2 => FloatSize::Single,
        0x3 => FloatSize::Double,
        _ => unsupported(instr),
    }
}

impl Instruction {
    pub fn from_u32(instr: u32) -> Self {
        let f7 = f7(instr);
        let f3 = f3(instr);

        match op(instr) {
            // R-type
            0b0110011 => Self::decode_alu_r(instr, f7, f3, WordSize::Double),
            0b0111011 => Self::decode_alu_r(instr, f7, f3, WordSize::Single),

            // I-type
            0b0010011 => {
                let alu_op = match (f7 >> 1, f3) {
                    (_, 0x0) => AluOp::Add,
                    (_, 0x2) => AluOp::Slt,
                    (_, 0x3) => AluOp::Sltu,
                    (_, 0x4) => AluOp::Xor,
                    (_, 0x6) => AluOp::Or,
                    (_, 0x7) => AluOp::And,
                    (0x00, 0x1) => AluOp::Sll,
                    (0x00, 0x5) => AluOp::Srl,
                    (0x10, 0x5) => AluOp::Sra,
                    _ => unsupported(instr),
                };

                Self::i_type(instr, alu_op, WordSize::Double)
            }

            // 32-bit I-type
            0b0011011 => {
                let alu_op = match (f7, f3) {
                    (_, 0x0) => AluOp::Add,
                    (0x00, 0x1) => AluOp::Sll,
                    (0x00, 0x5) => AluOp::Srl,
                    (0x20, 0x5) => AluOp::Sra,
                    _ => unsupported(instr),
                };

                Self::i_type(instr, alu_op, WordSize::Single)
            }

            // Load
            0b0000011 => match f3 {
                0x0 => Self::load(instr, DataSize::Byte, SignExtend::Msb),
                0x1 => Self::load(instr, DataSize::HalfWord, SignExtend::Msb),
                0x2 => Self::load(instr, DataSize::Word, SignExtend::Msb),
                0x3 => Self::load(instr, DataSize::DoubleWord, SignExtend::Zero),
                0x4 => Self::load(instr, DataSize::Byte, SignExtend::Zero),
                0x5 => Self::load(instr, DataSize::HalfWord, SignExtend::Zero),
                0x6 => Self::load(instr, DataSize::Word, SignExtend::Zero),
                _ => unsupported(instr),
            },

            // Store
            0b0100011 => {
                let size = match f3 {
                    0x0 => DataSize::Byte,
                    0x1 => DataSize::HalfWord,
                    0x2 => DataSize::Word,
                    0x3 => DataSize::DoubleWord,
                    _ => unsupported(instr),
                };

                Self::store(instr, size)
            }

            // Branch
            0b1100011 => {
                let cond = match f3 {
                    0x0 => Condition::Eq,
                    0x1 => Condition::Ne,
                    0x4 => Condition::Lt,
                    0x5 => Condition::Ge,
                    0x6 => Condition::Ltu,
                    0x7 => Condition::Geu,
                    _ => unsupported(instr),
                };

                Self::branch(instr, cond)
            }

            // Jumps, upper immediates, fences, system
            0b1101111 => Self::Jal {
                rd: rd(instr),
                imm: j_type_imm(instr),
            },
            0b1100111 if f3 == 0x0 => Self::Jalr {
                rd: rd(instr),
                rs1: rs1(instr),
                imm: i_type_imm(instr),
            },
            0b0110111 => Self::Lui {
                rd: rd(instr),
                imm: u_type_imm(instr),
            },
            0b0010111 => Self::Auipc {
                rd: rd(instr),
                imm: u_type_imm(instr),
            },
            0b0001111 if f3 == 0x0 || f3 == 0x1 => Self::Fence,
            0b1110011 => match instr {
                0x0000_0073 => Self::ECall,
                0x0010_0073 => Self::EBreak,
                // Zicsr
                _ => Self::decode_csr(instr, f3),
            },

            // Load-FP / Store-FP
            0b0000111 => Self::float_load(instr, fp_mem_size(instr, f3)),
            0b0100111 => Self::float_store(instr, fp_mem_size(instr, f3)),

            // Fused multiply-add (FMADD / FMSUB / FNMSUB / FNMADD)
            op @ (0b1000011 | 0b1000111 | 0b1001011 | 0b1001111) => {
                let fused_op = match op {
                    0b1000011 => FusedOp::Add,
                    0b1000111 => FusedOp::Sub,
                    0b1001011 => FusedOp::NegateSub,
                    0b1001111 => FusedOp::NegateAdd,
                    _ => unreachable!(),
                };

                Self::float_fused(
                    instr,
                    RoundingMode::from_bits(f3),
                    fused_op,
                    float_size(instr, f7),
                )
            }

            // (F + D)
            0b1010011 => Self::decode_op_fp(instr, f7, f3),

            // A extension
            0b0101111 => Self::decode_amo(instr, f3),

            _ => unsupported(instr),
        }
    }

    fn decode_alu_r(instr: u32, f7: u8, f3: u8, width: WordSize) -> Self {
        let alu_op = match (f7, f3) {
            (0x00, 0x0) => AluOp::Add,
            (0x20, 0x0) => AluOp::Sub,
            (0x00, 0x1) => AluOp::Sll,
            (0x00, 0x5) => AluOp::Srl,
            (0x20, 0x5) => AluOp::Sra,
            (0x01, 0x0) => AluOp::Mul,
            (0x01, 0x4) => AluOp::Div,
            (0x01, 0x5) => AluOp::DivU,
            (0x01, 0x6) => AluOp::Rem,
            (0x01, 0x7) => AluOp::RemU,
            (0x00, 0x2) if width == WordSize::Double => AluOp::Slt,
            (0x00, 0x3) if width == WordSize::Double => AluOp::Sltu,
            (0x00, 0x4) if width == WordSize::Double => AluOp::Xor,
            (0x00, 0x6) if width == WordSize::Double => AluOp::Or,
            (0x00, 0x7) if width == WordSize::Double => AluOp::And,
            (0x01, 0x1) if width == WordSize::Double => AluOp::MulHigh,
            (0x01, 0x2) if width == WordSize::Double => AluOp::MulHighSignedU,
            (0x01, 0x3) if width == WordSize::Double => AluOp::MulHighU,
            _ => unsupported(instr),
        };

        Self::r_type(instr, alu_op, width)
    }

    fn decode_op_fp(instr: u32, f7: u8, f3: u8) -> Self {
        let width = float_size(instr, f7);
        let rs2 = rs2(instr);

        match f5(instr) {
            0x00 => Self::float_arithmetic(
                instr,
                RoundingMode::from_bits(f3),
                FpuArithmeticOp::Add,
                width,
            ),
            0x01 => Self::float_arithmetic(
                instr,
                RoundingMode::from_bits(f3),
                FpuArithmeticOp::Sub,
                width,
            ),
            0x02 => Self::float_arithmetic(
                instr,
                RoundingMode::from_bits(f3),
                FpuArithmeticOp::Mul,
                width,
            ),
            0x03 => Self::float_arithmetic(
                instr,
                RoundingMode::from_bits(f3),
                FpuArithmeticOp::Div,
                width,
            ),
            0x04 => {
                let op = match f3 {
                    0x0 => SignInjectionOp::Standard,
                    0x1 => SignInjectionOp::Negate,
                    0x2 => SignInjectionOp::Xor,
                    _ => unsupported(instr),
                };

                Self::float_sign_injection(instr, op, width)
            }
            0x05 => match f3 {
                0x0 => Self::Min {
                    rd: rd(instr),
                    rs1: rs1(instr),
                    rs2,
                    width,
                },
                0x1 => Self::Max {
                    rd: rd(instr),
                    rs1: rs1(instr),
                    rs2,
                    width,
                },
                _ => unsupported(instr),
            },
            0x08 => match (width, rs2) {
                (FloatSize::Single, 1) => Self::DoubleToSingle {
                    rd: rd(instr),
                    rs1: rs1(instr),
                    rm: RoundingMode::from_bits(f3),
                },
                (FloatSize::Double, 0) => Self::SingleToDouble {
                    rd: rd(instr),
                    rs1: rs1(instr),
                    rm: RoundingMode::from_bits(f3),
                },
                _ => unsupported(instr),
            },
            0x0b if rs2 == 0 => Self::Sqrt {
                rd: rd(instr),
                rs1: rs1(instr),
                rm: RoundingMode::from_bits(f3),
                width,
            },
            0x14 => {
                let op = match f3 {
                    0x0 => FpuCompare::LessThanOrEqual,
                    0x1 => FpuCompare::LessThan,
                    0x2 => FpuCompare::Equal,
                    _ => unsupported(instr),
                };
                Self::float_compare(instr, op, width)
            }
            0x18 => {
                let op = match rs2 {
                    0b00 => ToIntOp::Signed,
                    0b01 => ToIntOp::Unsigned,
                    0b10 => ToIntOp::SignedDouble,
                    0b11 => ToIntOp::UnsignedDouble,
                    _ => unsupported(instr),
                };
                Self::FloatToInt {
                    rd: rd(instr),
                    rs1: rs1(instr),
                    rm: RoundingMode::from_bits(f3),
                    op,
                    width,
                }
            }
            0x1a => {
                let op = match rs2 {
                    0b00 => FromIntOp::Signed,
                    0b01 => FromIntOp::Unsigned,
                    0b10 => FromIntOp::SignedDouble,
                    0b11 => FromIntOp::UnsignedDouble,
                    _ => unsupported(instr),
                };
                Self::IntToFloat {
                    rd: rd(instr),
                    rs1: rs1(instr),
                    rm: RoundingMode::from_bits(f3),
                    op,
                    width,
                }
            }
            0x1c if rs2 == 0 => match f3 {
                0x0 => Self::MoveFloatToInt {
                    rd: rd(instr),
                    rs1: rs1(instr),
                    width,
                },
                0x1 => Self::Class {
                    rd: rd(instr),
                    rs1: rs1(instr),
                    width,
                },
                _ => unsupported(instr),
            },
            0x1e if f3 == 0 && rs2 == 0 => Self::MoveIntToFloat {
                rd: rd(instr),
                rs1: rs1(instr),
                width,
            },
            _ => unsupported(instr),
        }
    }

    fn decode_amo(instr: u32, f3: u8) -> Self {
        let (data_size, word_size) = match f3 {
            0x2 => (DataSize::Word, WordSize::Single),
            0x3 => (DataSize::DoubleWord, WordSize::Double),
            _ => unsupported(instr),
        };

        match f5(instr) {
            0x02 if rs2(instr) == 0 => Self::LoadReserved {
                rd: rd(instr),
                rs1: rs1(instr),
                size: data_size,
                ordering: ordering(instr),
            },
            0x03 => Self::StoreConditional {
                rd: rd(instr),
                rs1: rs1(instr),
                rs2: rs2(instr),
                size: data_size,
                ordering: ordering(instr),
            },
            0x00 => Self::atomic(instr, word_size, AmoOp::Add),
            0x01 => Self::atomic(instr, word_size, AmoOp::Swap),
            0x04 => Self::atomic(instr, word_size, AmoOp::Xor),
            0x08 => Self::atomic(instr, word_size, AmoOp::Or),
            0x0c => Self::atomic(instr, word_size, AmoOp::And),
            0x10 => Self::atomic(instr, word_size, AmoOp::Min),
            0x14 => Self::atomic(instr, word_size, AmoOp::Max),
            0x18 => Self::atomic(instr, word_size, AmoOp::MinU),
            0x1c => Self::atomic(instr, word_size, AmoOp::MaxU),
            _ => unsupported(instr),
        }
    }

    fn decode_csr(instr: u32, f3: u8) -> Self {
        let rs1 = rs1(instr);

        match f3 {
            0x1 => Self::csr(instr, CsrSource::Register(rs1), CsrOp::Write),
            0x2 => Self::csr(instr, CsrSource::Register(rs1), CsrOp::Set),
            0x3 => Self::csr(instr, CsrSource::Register(rs1), CsrOp::Clear),
            0x5 => Self::csr(instr, CsrSource::Imm(rs1), CsrOp::Write),
            0x6 => Self::csr(instr, CsrSource::Imm(rs1), CsrOp::Set),
            0x7 => Self::csr(instr, CsrSource::Imm(rs1), CsrOp::Clear),
            _ => unsupported(instr),
        }
    }

    fn r_type(instruction: u32, op: AluOp, width: WordSize) -> Self {
        Self::AluRType {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            op,
            width,
        }
    }

    fn i_type(instruction: u32, op: AluOp, width: WordSize) -> Self {
        let imm = match (op, width) {
            (AluOp::Sll | AluOp::Srl | AluOp::Sra, WordSize::Double) => {
                bits(instruction, 20, 26) as i64
            }
            (AluOp::Sll | AluOp::Srl | AluOp::Sra, WordSize::Single) => {
                bits(instruction, 20, 25) as i64
            }
            _ => i_type_imm(instruction),
        };

        Self::AluIType {
            rd: rd(instruction),
            rs1: rs1(instruction),
            imm,
            op,
            width,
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

    fn float_arithmetic(
        instruction: u32,
        rm: RoundingMode,
        op: FpuArithmeticOp,
        width: FloatSize,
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

    fn float_fused(instruction: u32, rm: RoundingMode, op: FusedOp, width: FloatSize) -> Self {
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

    fn float_sign_injection(instruction: u32, op: SignInjectionOp, width: FloatSize) -> Self {
        Self::SignInjection {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            op,
            width,
        }
    }

    fn float_compare(instruction: u32, op: FpuCompare, width: FloatSize) -> Self {
        Self::FloatCompare {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            op,
            width,
        }
    }

    fn float_load(instruction: u32, width: FloatSize) -> Self {
        Self::FpuLoad {
            rd: rd(instruction),
            rs1: rs1(instruction),
            imm: i_type_imm(instruction),
            width,
        }
    }

    fn float_store(instruction: u32, width: FloatSize) -> Self {
        Self::FpuStore {
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            imm: s_type_imm(instruction),
            width,
        }
    }

    fn atomic(instruction: u32, width: WordSize, op: AmoOp) -> Self {
        Self::Atomic {
            rd: rd(instruction),
            rs1: rs1(instruction),
            rs2: rs2(instruction),
            width,
            ordering: ordering(instruction),
            op,
        }
    }

    fn csr(instruction: u32, source: CsrSource, op: CsrOp) -> Self {
        Self::Csr {
            rd: rd(instruction),
            source,
            csr: csr(instruction),
            op,
        }
    }

    pub fn from_u16(instr: u16) -> Self {
        let quadrant = compressed_op(instr);

        match quadrant {
            0 => Self::compressed_quadrant0(instr),
            1 => Self::compressed_quadrant1(instr),
            2 => Self::compressed_quadrant2(instr),
            _ => unsupported_compressed(instr),
        }
    }

    fn compressed_quadrant0(instr: u16) -> Self {
        let f3 = compressed_f3(instr);
        let illegal = IllegalEncoding {
            instruction: instr as _,
        };

        match f3 {
            0x0 => {
                let imm = caddi4sp_imm(instr);
                if imm == 0 {
                    Self::Illegal(illegal)
                } else {
                    Self::AluIType {
                        rd: compressed_rd_rs2_prime(instr),
                        rs1: 2,
                        imm,
                        op: AluOp::Add,
                        width: WordSize::Double,
                    }
                }
            }
            0x1 => {
                let imm = cld_sd_imm(instr);

                Self::FpuLoad {
                    rd: compressed_rd_rs2_prime(instr),
                    rs1: compressed_rd_rs1_prime(instr),
                    imm,
                    width: FloatSize::Double,
                }
            }
            0x2 => {
                let imm = clw_sw_imm(instr);

                Self::Load {
                    rd: compressed_rd_rs2_prime(instr),
                    rs1: compressed_rd_rs1_prime(instr),
                    imm,
                    size: DataSize::Word,
                    extend: SignExtend::Msb,
                }
            }
            0x3 => {
                let imm = cld_sd_imm(instr);

                Self::Load {
                    rd: compressed_rd_rs2_prime(instr),
                    rs1: compressed_rd_rs1_prime(instr),
                    imm,
                    size: DataSize::DoubleWord,
                    extend: SignExtend::Zero,
                }
            }
            0x4 => unsupported_compressed(instr),
            0x5 => {
                let imm = cld_sd_imm(instr);

                Self::FpuStore {
                    rs1: compressed_rd_rs1_prime(instr),
                    rs2: compressed_rd_rs2_prime(instr),
                    imm,
                    width: FloatSize::Double,
                }
            }
            0x6 => {
                let imm = clw_sw_imm(instr);

                Self::Store {
                    rs1: compressed_rd_rs1_prime(instr),
                    rs2: compressed_rd_rs2_prime(instr),
                    imm,
                    size: DataSize::Word,
                }
            }
            0x7 => {
                let imm = cld_sd_imm(instr);

                Self::Store {
                    rs1: compressed_rd_rs1_prime(instr),
                    rs2: compressed_rd_rs2_prime(instr),
                    imm,
                    size: DataSize::DoubleWord,
                }
            }
            _ => unreachable!(),
        }
    }

    fn compressed_quadrant1(instr: u16) -> Self {
        let f3 = compressed_f3(instr);
        let illegal = IllegalEncoding {
            instruction: instr as _,
        };

        match f3 {
            0x0 => {
                let imm = cli_addi_addiw_imm(instr);
                let rd = rd(instr as _);

                Self::AluIType {
                    rd,
                    rs1: rd,
                    imm,
                    op: AluOp::Add,
                    width: WordSize::Double,
                }
            }
            0x1 => {
                let imm = cli_addi_addiw_imm(instr);
                let rd = rd(instr as _);

                if rd == 0 {
                    Self::Illegal(illegal)
                } else {
                    Self::AluIType {
                        rd,
                        rs1: rd,
                        imm,
                        op: AluOp::Add,
                        width: WordSize::Single,
                    }
                }
            }
            0x2 => {
                let imm = cli_addi_addiw_imm(instr);

                Self::AluIType {
                    rd: rd(instr as _),
                    rs1: 0,
                    imm,
                    op: AluOp::Add,
                    width: WordSize::Double,
                }
            }
            0x3 => {
                let rd = rd(instr as _);

                if rd == 2 {
                    let imm = caddi16sp_imm(instr);

                    if imm == 0 {
                        Self::Illegal(illegal)
                    } else {
                        Self::AluIType {
                            rd: 2,
                            rs1: 2,
                            imm,
                            op: AluOp::Add,
                            width: WordSize::Double,
                        }
                    }
                } else {
                    let imm = clui_imm(instr);

                    if imm == 0 {
                        Self::Illegal(illegal)
                    } else {
                        Self::Lui { rd, imm }
                    }
                }
            }
            0x4 => {
                let rd = compressed_rd_rs1_prime(instr);
                let rs2 = compressed_rd_rs2_prime(instr);
                let f2_high = compressed_f2_high(instr);
                let f2_low = compressed_f2_low(instr);

                match f2_high {
                    0b00 => {
                        let imm = c_shamt(instr);

                        Self::AluIType {
                            rd,
                            rs1: rd,
                            imm,
                            op: AluOp::Srl,
                            width: WordSize::Double,
                        }
                    }
                    0b01 => {
                        let imm = c_shamt(instr);

                        Self::AluIType {
                            rd,
                            rs1: rd,
                            imm,
                            op: AluOp::Sra,
                            width: WordSize::Double,
                        }
                    }
                    0b10 => {
                        let imm = cli_addi_addiw_imm(instr);

                        Self::AluIType {
                            rd,
                            rs1: rd,
                            imm,
                            op: AluOp::And,
                            width: WordSize::Double,
                        }
                    }
                    0b11 => match (compressed_bit12(instr), f2_low) {
                        (false, 0b00) => Self::AluRType {
                            rd,
                            rs1: rd,
                            rs2,
                            op: AluOp::Sub,
                            width: WordSize::Double,
                        },
                        (false, 0b01) => Self::AluRType {
                            rd,
                            rs1: rd,
                            rs2,
                            op: AluOp::Xor,
                            width: WordSize::Double,
                        },
                        (false, 0b10) => Self::AluRType {
                            rd,
                            rs1: rd,
                            rs2,
                            op: AluOp::Or,
                            width: WordSize::Double,
                        },
                        (false, 0b11) => Self::AluRType {
                            rd,
                            rs1: rd,
                            rs2,
                            op: AluOp::And,
                            width: WordSize::Double,
                        },
                        (true, 0b00) => Self::AluRType {
                            rd,
                            rs1: rd,
                            rs2,
                            op: AluOp::Sub,
                            width: WordSize::Single,
                        },
                        (true, 0b01) => Self::AluRType {
                            rd,
                            rs1: rd,
                            rs2,
                            op: AluOp::Add,
                            width: WordSize::Single,
                        },
                        _ => unsupported_compressed(instr),
                    },
                    _ => unreachable!(),
                }
            }
            0x5 => {
                let imm = cj_imm(instr);

                Self::Jal { rd: 0, imm }
            }
            0x6 => {
                let imm = cb_imm(instr);

                Self::Branch {
                    rs1: compressed_rd_rs1_prime(instr),
                    rs2: 0,
                    imm,
                    cond: Condition::Eq,
                }
            }
            0x7 => {
                let imm = cb_imm(instr);

                Self::Branch {
                    rs1: compressed_rd_rs1_prime(instr),
                    rs2: 0,
                    imm,
                    cond: Condition::Ne,
                }
            }
            _ => unreachable!(),
        }
    }

    fn compressed_quadrant2(instr: u16) -> Self {
        let f3 = compressed_f3(instr);
        let rd = rd(instr as _);
        let rs2 = compressed_rs2(instr);
        let illegal = IllegalEncoding {
            instruction: instr as _,
        };

        match f3 {
            0x0 => Self::AluIType {
                rd,
                rs1: rd,
                imm: c_shamt(instr),
                op: AluOp::Sll,
                width: WordSize::Double,
            },
            0x1 => Self::FpuLoad {
                rd,
                rs1: 2,
                imm: cldsp_imm(instr),
                width: FloatSize::Double,
            },
            0x2 => {
                if rd == 0 {
                    Self::Illegal(illegal)
                } else {
                    Self::Load {
                        rd,
                        rs1: 2,
                        imm: clwsp_imm(instr),
                        size: DataSize::Word,
                        extend: SignExtend::Msb,
                    }
                }
            }
            0x3 => {
                if rd == 0 {
                    Self::Illegal(illegal)
                } else {
                    Self::Load {
                        rd,
                        rs1: 2,
                        imm: cldsp_imm(instr),
                        size: DataSize::DoubleWord,
                        extend: SignExtend::Zero,
                    }
                }
            }
            0x4 => match (compressed_bit12(instr), rd, rs2) {
                (false, 0, 0) => Self::Illegal(illegal),
                (false, rs1, 0) => Self::Jalr { rd: 0, rs1, imm: 0 },
                (false, rd, rs2) => Self::AluRType {
                    rd,
                    rs1: 0,
                    rs2,
                    op: AluOp::Add,
                    width: WordSize::Double,
                },
                (true, 0, 0) => Self::EBreak,
                (true, rs1, 0) => Self::Jalr { rd: 1, rs1, imm: 0 },
                (true, rd, rs2) => Self::AluRType {
                    rd,
                    rs1: rd,
                    rs2,
                    op: AluOp::Add,
                    width: WordSize::Double,
                },
            },
            0x5 => Self::FpuStore {
                rs1: 2,
                rs2,
                imm: csdsp_imm(instr),
                width: FloatSize::Double,
            },
            0x6 => Self::Store {
                rs1: 2,
                rs2,
                imm: cswsp_imm(instr),
                size: DataSize::Word,
            },
            0x7 => Self::Store {
                rs1: 2,
                rs2,
                imm: csdsp_imm(instr),
                size: DataSize::DoubleWord,
            },
            _ => unreachable!(),
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FetchError {
    Misaligned { pc: u64 },
    OutOfRange { pc: u64 },
}

#[derive(Debug)]
pub struct CodeSegment {
    instructions: Box<[u16]>,
    base_address: u64,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum InvalidCodeSegmentError {
    Empty,
    LeftoverBytes,
    AddressOverflow,
    Misaligned { base_address: u64 },
}

impl CodeSegment {
    pub fn from_bytes(bytes: &[u8], base_address: u64) -> Result<Self, InvalidCodeSegmentError> {
        if base_address.checked_add(bytes.len() as _).is_none() {
            return Err(InvalidCodeSegmentError::AddressOverflow);
        }
        if !base_address.is_multiple_of(2) {
            return Err(InvalidCodeSegmentError::Misaligned { base_address });
        }
        if bytes.is_empty() {
            return Err(InvalidCodeSegmentError::Empty);
        }

        let (instructions, leftover) = bytes.as_chunks::<2>();

        if leftover.is_empty() {
            let instructions = instructions
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect();

            Ok(Self {
                instructions,
                base_address,
            })
        } else {
            Err(InvalidCodeSegmentError::LeftoverBytes)
        }
    }

    pub fn end_address(&self) -> u64 {
        self.base_address + (self.instructions.len() as u64) * 2
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum InstructionLoadError {
    OverlappingSegments,
    CodeSegment(InvalidCodeSegmentError),
}

impl From<InvalidCodeSegmentError> for InstructionLoadError {
    fn from(err: InvalidCodeSegmentError) -> Self {
        Self::CodeSegment(err)
    }
}

#[derive(Debug)]
pub struct InstructionMemory {
    segments: Box<[CodeSegment]>,
}

impl InstructionMemory {
    pub fn from_bytes(bytes: &[u8], base_address: u64) -> Result<Self, InstructionLoadError> {
        let segment = CodeSegment::from_bytes(bytes, base_address)?;

        Ok(Self {
            segments: Box::new([segment]),
        })
    }

    pub fn from_segments(mut segments: Vec<CodeSegment>) -> Result<Self, InstructionLoadError> {
        if segments.is_empty() {
            return Err(InstructionLoadError::CodeSegment(
                InvalidCodeSegmentError::Empty,
            ));
        }

        segments.sort_unstable_by_key(|seg| seg.base_address);

        if segments
            .windows(2)
            .any(|w| w[0].end_address() > w[1].base_address)
        {
            Err(InstructionLoadError::OverlappingSegments)
        } else {
            Ok(Self {
                segments: segments.into_boxed_slice(),
            })
        }
    }

    pub fn fetch(&self, pc: u64) -> Result<(Instruction, u64), FetchError> {
        if !pc.is_multiple_of(2) {
            return Err(FetchError::Misaligned { pc });
        }

        let segment_idx = self
            .segments
            .partition_point(|s| s.base_address <= pc)
            .checked_sub(1)
            .ok_or(FetchError::OutOfRange { pc })?;
        let segment = &self.segments[segment_idx];

        let offset = pc
            .checked_sub(segment.base_address)
            .ok_or(FetchError::OutOfRange { pc })?;
        let idx = usize::try_from(offset / 2).map_err(|_| FetchError::OutOfRange { pc })?;

        let low = *segment
            .instructions
            .get(idx)
            .ok_or(FetchError::OutOfRange { pc })?;

        if low & 0b11 != 0b11 {
            return Ok((Instruction::from_u16(low), 2));
        }

        let high = *idx
            .checked_add(1)
            .and_then(|i| segment.instructions.get(i))
            .ok_or(FetchError::OutOfRange { pc })?;

        let raw = u32::from(low) | (u32::from(high) << 16);

        Ok((Instruction::from_u32(raw), 4))
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn decode32(raw: u32) -> Instruction {
        Instruction::from_u32(raw)
    }

    fn decode16(raw: u16) -> Instruction {
        Instruction::from_u16(raw)
    }

    fn halfwords_to_bytes(halfwords: &[u16]) -> Vec<u8> {
        halfwords.iter().flat_map(|h| h.to_le_bytes()).collect()
    }

    fn make_segment(base: u64, halfwords: &[u16]) -> CodeSegment {
        CodeSegment::from_bytes(&halfwords_to_bytes(halfwords), base)
            .expect("valid test code segment")
    }

    fn make_mem(base: u64, halfwords: &[u16]) -> InstructionMemory {
        InstructionMemory::from_bytes(&halfwords_to_bytes(halfwords), base)
            .expect("valid test instruction memory")
    }

    // --- RV64IM ---

    #[test]
    fn decode_r_type_base_and_m_extension() {
        // RV64I (rd=5, rs1=6, rs2=7)
        let base_cases = [
            (0x0073_02b3, AluOp::Add, WordSize::Double),
            (0x4073_02b3, AluOp::Sub, WordSize::Double),
            (0x0073_42b3, AluOp::Xor, WordSize::Double),
            (0x0073_62b3, AluOp::Or, WordSize::Double),
            (0x0073_72b3, AluOp::And, WordSize::Double),
            (0x0073_12b3, AluOp::Sll, WordSize::Double),
            (0x0073_52b3, AluOp::Srl, WordSize::Double),
            (0x4073_52b3, AluOp::Sra, WordSize::Double),
            (0x0073_22b3, AluOp::Slt, WordSize::Double),
            (0x0073_32b3, AluOp::Sltu, WordSize::Double),
            (0x0073_02bb, AluOp::Add, WordSize::Single),
            (0x4073_02bb, AluOp::Sub, WordSize::Single),
            (0x0073_12bb, AluOp::Sll, WordSize::Single),
            (0x0073_52bb, AluOp::Srl, WordSize::Single),
            (0x4073_52bb, AluOp::Sra, WordSize::Single),
        ];

        for (raw, op, width) in base_cases {
            assert_eq!(
                decode32(raw),
                Instruction::AluRType {
                    rd: 5,
                    rs1: 6,
                    rs2: 7,
                    op,
                    width,
                }
            );
        }

        // RV64M (rd=1, rs1=2, rs2=3)
        let m_cases = [
            (0x0231_00b3, AluOp::Mul, WordSize::Double),
            (0x0231_10b3, AluOp::MulHigh, WordSize::Double),
            (0x0231_20b3, AluOp::MulHighSignedU, WordSize::Double),
            (0x0231_30b3, AluOp::MulHighU, WordSize::Double),
            (0x0231_40b3, AluOp::Div, WordSize::Double),
            (0x0231_50b3, AluOp::DivU, WordSize::Double),
            (0x0231_60b3, AluOp::Rem, WordSize::Double),
            (0x0231_70b3, AluOp::RemU, WordSize::Double),
            (0x0231_00bb, AluOp::Mul, WordSize::Single),
            (0x0231_40bb, AluOp::Div, WordSize::Single),
            (0x0231_50bb, AluOp::DivU, WordSize::Single),
            (0x0231_60bb, AluOp::Rem, WordSize::Single),
            (0x0231_70bb, AluOp::RemU, WordSize::Single),
        ];

        for (raw, op, width) in m_cases {
            assert_eq!(
                decode32(raw),
                Instruction::AluRType {
                    rd: 1,
                    rs1: 2,
                    rs2: 3,
                    op,
                    width,
                }
            );
        }
    }

    #[test]
    fn decode_i_type_all_and_shifts() {
        let cases = [
            (0x8001_0093, -2048, AluOp::Add, WordSize::Double), // addi  x1, x2, -2048
            (0xfff1_2093, -1, AluOp::Slt, WordSize::Double),    // slti  x1, x2, -1
            (0xfff1_3093, -1, AluOp::Sltu, WordSize::Double),   // sltiu x1, x2, -1
            (0xfff1_4093, -1, AluOp::Xor, WordSize::Double),    // xori  x1, x2, -1
            (0xfff1_6093, -1, AluOp::Or, WordSize::Double),     // ori   x1, x2, -1
            (0xfff1_7093, -1, AluOp::And, WordSize::Double),    // andi  x1, x2, -1
            (0x03f1_1093, 63, AluOp::Sll, WordSize::Double),    // slli  x1, x2, 63
            (0x03f1_5093, 63, AluOp::Srl, WordSize::Double),    // srli  x1, x2, 63
            (0x43f1_5093, 63, AluOp::Sra, WordSize::Double),    // srai  x1, x2, 63
            (0x8001_009b, -2048, AluOp::Add, WordSize::Single), // addiw x1, x2, -2048
            (0x01f1_109b, 31, AluOp::Sll, WordSize::Single),    // slliw x1, x2, 31
            (0x01f1_509b, 31, AluOp::Srl, WordSize::Single),    // srliw x1, x2, 31
            (0x41f1_509b, 31, AluOp::Sra, WordSize::Single),    // sraiw x1, x2, 31
        ];

        for (raw, imm, op, width) in cases {
            assert_eq!(
                decode32(raw),
                Instruction::AluIType {
                    rd: 1,
                    rs1: 2,
                    imm,
                    op,
                    width,
                }
            );
        }
    }

    #[test]
    fn decode_loads_and_stores() {
        let loads = [
            (0xffc1_0083, DataSize::Byte, SignExtend::Msb),
            (0xffc1_1083, DataSize::HalfWord, SignExtend::Msb),
            (0xffc1_2083, DataSize::Word, SignExtend::Msb),
            (0xffc1_3083, DataSize::DoubleWord, SignExtend::Zero),
            (0xffc1_4083, DataSize::Byte, SignExtend::Zero),
            (0xffc1_5083, DataSize::HalfWord, SignExtend::Zero),
            (0xffc1_6083, DataSize::Word, SignExtend::Zero),
        ];

        for (raw, size, extend) in loads {
            assert_eq!(
                decode32(raw),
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
            (0xfe22_0823, DataSize::Byte),
            (0xfe22_1823, DataSize::HalfWord),
            (0xfe22_2823, DataSize::Word),
            (0xfe22_3823, DataSize::DoubleWord),
        ];

        for (raw, size) in stores {
            assert_eq!(
                decode32(raw),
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
            (0xfe20_8ce3, -8, Condition::Eq),
            (0x0020_9863, 16, Condition::Ne),
            (0x8020_c063, -4096, Condition::Lt),
            (0x7e20_dfe3, 4094, Condition::Ge),
            (0xfe20_ece3, -8, Condition::Ltu),
            (0x0020_f463, 8, Condition::Geu),
        ];

        for (raw, imm, cond) in branches {
            assert_eq!(
                decode32(raw),
                Instruction::Branch {
                    rs1: 1,
                    rs2: 2,
                    imm,
                    cond,
                }
            );
        }

        assert_eq!(
            decode32(0x8000_00ef),
            Instruction::Jal {
                rd: 1,
                imm: -1_048_576,
            }
        );
        assert_eq!(
            decode32(0x7fff_f0ef),
            Instruction::Jal {
                rd: 1,
                imm: 1_048_574,
            }
        );
        assert_eq!(
            decode32(0xff41_00e7),
            Instruction::Jalr {
                rd: 1,
                rs1: 2,
                imm: -12,
            }
        );
    }

    #[test]
    fn decode_upper_system_and_csr() {
        assert_eq!(
            decode32(0x8000_00b7),
            Instruction::Lui {
                rd: 1,
                imm: -0x8000_0000,
            }
        );
        assert_eq!(
            decode32(0x1234_5097),
            Instruction::Auipc {
                rd: 1,
                imm: 0x1234_5000,
            }
        );
        assert_eq!(decode32(0x0000_000f), Instruction::Fence);
        assert_eq!(decode32(0x0000_100f), Instruction::Fence);
        assert_eq!(decode32(0x0000_0073), Instruction::ECall);
        assert_eq!(decode32(0x0010_0073), Instruction::EBreak);

        // CSR 0xc01 (bit 11 set) and uimm = 31 (bit 4 set) verify zero-extension of both fields
        let csr_cases = [
            (0xc014_9273, CsrSource::Register(9), CsrOp::Write), // csrrw  x4, time, x9
            (0xc014_a273, CsrSource::Register(9), CsrOp::Set),   // csrrs  x4, time, x9
            (0xc014_b273, CsrSource::Register(9), CsrOp::Clear), // csrrc  x4, time, x9
            (0xc01f_d273, CsrSource::Imm(31), CsrOp::Write),     // csrrwi x4, time, 31
            (0xc01f_e273, CsrSource::Imm(31), CsrOp::Set),       // csrrsi x4, time, 31
            (0xc01f_f273, CsrSource::Imm(31), CsrOp::Clear),     // csrrci x4, time, 31
        ];

        for (raw, source, op) in csr_cases {
            assert_eq!(
                decode32(raw),
                Instruction::Csr {
                    rd: 4,
                    source,
                    csr: 0xc01,
                    op,
                }
            );
        }
    }

    // --- RV64FD ---

    #[test]
    fn decode_fpu_loads_and_stores() {
        let loads = [
            (0x2003_2287, 5, 6, 512, FloatSize::Single), // flw f5, 512(x6)
            (0x2003_3287, 5, 6, 512, FloatSize::Double), // fld f5, 512(x6)
            (0x0105_2107, 2, 10, 16, FloatSize::Single), // flw f2, 16(x10)
            (0xfc00_bf87, 31, 1, -64, FloatSize::Double), // fld f31, -64(x1)
        ];

        for (raw, rd, rs1, imm, width) in loads {
            assert_eq!(
                decode32(raw),
                Instruction::FpuLoad {
                    rd,
                    rs1,
                    imm,
                    width,
                }
            );
        }

        let stores = [
            (0x2053_2027, 6, 5, 512, FloatSize::Single), // fsw f5, 512(x6)
            (0x2053_3027, 6, 5, 512, FloatSize::Double), // fsd f5, 512(x6)
            (0x0054_2c27, 8, 5, 24, FloatSize::Single),  // fsw f5, 24(x8)
            (0xf8e1_3027, 2, 14, -128, FloatSize::Double), // fsd f14, -128(x2)
        ];

        for (raw, rs1, rs2, imm, width) in stores {
            assert_eq!(
                decode32(raw),
                Instruction::FpuStore {
                    rs1,
                    rs2,
                    imm,
                    width,
                }
            );
        }
    }

    #[test]
    fn decode_fpu_fused_all() {
        let cases = [
            (
                0x2031_00c3, // fmadd.s f1, f2, f3, f4, rne
                1,
                2,
                3,
                4,
                RoundingMode::Near,
                FusedOp::Add,
                FloatSize::Single,
            ),
            (
                0x6ac5_9547, // fmsub.d f10, f11, f12, f13, rtz
                10,
                11,
                12,
                13,
                RoundingMode::Zero,
                FusedOp::Sub,
                FloatSize::Double,
            ),
            (
                0x4073_72cb, // fnmsub.s f5, f6, f7, f8, dyn
                5,
                6,
                7,
                8,
                RoundingMode::Dyn,
                FusedOp::NegateSub,
                FloatSize::Single,
            ),
            (
                0xbb6a_aa4f, // fnmadd.d f20, f21, f22, f23, rdn
                20,
                21,
                22,
                23,
                RoundingMode::Down,
                FusedOp::NegateAdd,
                FloatSize::Double,
            ),
        ];

        for (raw, rd, rs1, rs2, rs3, rm, op, width) in cases {
            assert_eq!(
                decode32(raw),
                Instruction::FpuFused {
                    rd,
                    rs1,
                    rs2,
                    rs3,
                    rm,
                    op,
                    width,
                }
            );
        }
    }

    #[test]
    fn decode_op_fp_all() {
        // Arithmetic
        for (raw, rm, op, width) in [
            (
                0x0052_01d3,
                RoundingMode::Near,
                FpuArithmeticOp::Add,
                FloatSize::Single,
            ), // fadd.s f3, f4, f5, rne
            (
                0x0a52_11d3,
                RoundingMode::Zero,
                FpuArithmeticOp::Sub,
                FloatSize::Double,
            ), // fsub.d f3, f4, f5, rtz
            (
                0x1052_21d3,
                RoundingMode::Down,
                FpuArithmeticOp::Mul,
                FloatSize::Single,
            ), // fmul.s f3, f4, f5, rdn
            (
                0x1a52_31d3,
                RoundingMode::Up,
                FpuArithmeticOp::Div,
                FloatSize::Double,
            ), // fdiv.d f3, f4, f5, rup
        ] {
            assert_eq!(
                decode32(raw),
                Instruction::FpuArithmetic {
                    rd: 3,
                    rs1: 4,
                    rs2: 5,
                    rm,
                    op,
                    width,
                }
            );
        }

        // Sqrt
        assert_eq!(
            decode32(0x5805_34d3), // fsqrt.s f9, f10, rup
            Instruction::Sqrt {
                rd: 9,
                rs1: 10,
                rm: RoundingMode::Up,
                width: FloatSize::Single,
            }
        );
        assert_eq!(
            decode32(0x5a05_34d3), // fsqrt.d f9, f10, rup
            Instruction::Sqrt {
                rd: 9,
                rs1: 10,
                rm: RoundingMode::Up,
                width: FloatSize::Double,
            }
        );

        // Sign injection
        for (raw, op, width) in [
            (0x2052_01d3, SignInjectionOp::Standard, FloatSize::Single), // fsgnj.s  f3, f4, f5
            (0x2052_11d3, SignInjectionOp::Negate, FloatSize::Single),   // fsgnjn.s f3, f4, f5
            (0x2252_21d3, SignInjectionOp::Xor, FloatSize::Double),      // fsgnjx.d f3, f4, f5
        ] {
            assert_eq!(
                decode32(raw),
                Instruction::SignInjection {
                    rd: 3,
                    rs1: 4,
                    rs2: 5,
                    op,
                    width,
                }
            );
        }

        // Min / Max
        assert_eq!(
            decode32(0x2852_01d3), // fmin.s f3, f4, f5
            Instruction::Min {
                rd: 3,
                rs1: 4,
                rs2: 5,
                width: FloatSize::Single,
            }
        );
        assert_eq!(
            decode32(0x2a52_11d3), // fmax.d f3, f4, f5
            Instruction::Max {
                rd: 3,
                rs1: 4,
                rs2: 5,
                width: FloatSize::Double,
            }
        );

        // Cross-precision conversions
        assert_eq!(
            decode32(0x4012_01d3), // fcvt.s.d f3, f4, rne
            Instruction::DoubleToSingle {
                rd: 3,
                rs1: 4,
                rm: RoundingMode::Near,
            }
        );
        assert_eq!(
            decode32(0x4202_21d3), // fcvt.d.s f3, f4, rdn
            Instruction::SingleToDouble {
                rd: 3,
                rs1: 4,
                rm: RoundingMode::Down,
            }
        );

        // Comparisons
        for (raw, op, width) in [
            (0xa052_01d3, FpuCompare::LessThanOrEqual, FloatSize::Single), // fle.s x3, f4, f5
            (0xa252_11d3, FpuCompare::LessThan, FloatSize::Double),        // flt.d x3, f4, f5
            (0xa252_21d3, FpuCompare::Equal, FloatSize::Double),           // feq.d x3, f4, f5
        ] {
            assert_eq!(
                decode32(raw),
                Instruction::FloatCompare {
                    rd: 3,
                    rs1: 4,
                    rs2: 5,
                    op,
                    width,
                }
            );
        }

        // Float -> Int conversions
        for (raw, rm, op, width) in [
            (
                0xc002_11d3,
                RoundingMode::Zero,
                ToIntOp::Signed,
                FloatSize::Single,
            ), // fcvt.w.s  x3, f4, rtz
            (
                0xc012_11d3,
                RoundingMode::Zero,
                ToIntOp::Unsigned,
                FloatSize::Single,
            ), // fcvt.wu.s x3, f4, rtz
            (
                0xc222_01d3,
                RoundingMode::Near,
                ToIntOp::SignedDouble,
                FloatSize::Double,
            ), // fcvt.l.d  x3, f4, rne
            (
                0xc232_71d3,
                RoundingMode::Dyn,
                ToIntOp::UnsignedDouble,
                FloatSize::Double,
            ), // fcvt.lu.d x3, f4, dyn
        ] {
            assert_eq!(
                decode32(raw),
                Instruction::FloatToInt {
                    rd: 3,
                    rs1: 4,
                    rm,
                    op,
                    width,
                }
            );
        }

        // Int -> Float conversions
        for (raw, rm, op, width) in [
            (
                0xd002_01d3,
                RoundingMode::Near,
                FromIntOp::Signed,
                FloatSize::Single,
            ), // fcvt.s.w  f3, x4, rne
            (
                0xd012_11d3,
                RoundingMode::Zero,
                FromIntOp::Unsigned,
                FloatSize::Single,
            ), // fcvt.s.wu f3, x4, rtz
            (
                0xd222_71d3,
                RoundingMode::Dyn,
                FromIntOp::SignedDouble,
                FloatSize::Double,
            ), // fcvt.d.l  f3, x4, dyn
            (
                0xd232_31d3,
                RoundingMode::Up,
                FromIntOp::UnsignedDouble,
                FloatSize::Double,
            ), // fcvt.d.lu f3, x4, rup
        ] {
            assert_eq!(
                decode32(raw),
                Instruction::IntToFloat {
                    rd: 3,
                    rs1: 4,
                    rm,
                    op,
                    width,
                }
            );
        }

        // Moves & Classify
        assert_eq!(
            decode32(0xe002_01d3), // fmv.x.w x3, f4
            Instruction::MoveFloatToInt {
                rd: 3,
                rs1: 4,
                width: FloatSize::Single,
            }
        );
        assert_eq!(
            decode32(0xe202_01d3), // fmv.x.d x3, f4
            Instruction::MoveFloatToInt {
                rd: 3,
                rs1: 4,
                width: FloatSize::Double,
            }
        );
        assert_eq!(
            decode32(0xe002_11d3), // fclass.s x3, f4
            Instruction::Class {
                rd: 3,
                rs1: 4,
                width: FloatSize::Single,
            }
        );
        assert_eq!(
            decode32(0xe202_11d3), // fclass.d x3, f4
            Instruction::Class {
                rd: 3,
                rs1: 4,
                width: FloatSize::Double,
            }
        );
        assert_eq!(
            decode32(0xf002_01d3), // fmv.w.x f3, x4
            Instruction::MoveIntToFloat {
                rd: 3,
                rs1: 4,
                width: FloatSize::Single,
            }
        );
        assert_eq!(
            decode32(0xf202_01d3), // fmv.d.x f3, x4
            Instruction::MoveIntToFloat {
                rd: 3,
                rs1: 4,
                width: FloatSize::Double,
            }
        );
    }

    // --- RV64A ---

    #[test]
    fn decode_atomic_lr_sc_and_amo() {
        let lr_cases = [
            (0x1003_22af, DataSize::Word, Ordering::Relaxed),
            (0x1403_22af, DataSize::Word, Ordering::Acquire),
            (0x1203_22af, DataSize::Word, Ordering::Release),
            (0x1603_22af, DataSize::Word, Ordering::SeqCst),
            (0x1003_32af, DataSize::DoubleWord, Ordering::Relaxed),
            (0x1403_32af, DataSize::DoubleWord, Ordering::Acquire),
            (0x1203_32af, DataSize::DoubleWord, Ordering::Release),
            (0x1603_32af, DataSize::DoubleWord, Ordering::SeqCst),
        ];

        for (raw, size, ordering) in lr_cases {
            assert_eq!(
                decode32(raw),
                Instruction::LoadReserved {
                    rd: 5,
                    rs1: 6,
                    size,
                    ordering,
                }
            );
        }

        let sc_cases = [
            (0x1873_22af, DataSize::Word, Ordering::Relaxed),
            (0x1c73_22af, DataSize::Word, Ordering::Acquire),
            (0x1a73_22af, DataSize::Word, Ordering::Release),
            (0x1e73_22af, DataSize::Word, Ordering::SeqCst),
            (0x1873_32af, DataSize::DoubleWord, Ordering::Relaxed),
            (0x1c73_32af, DataSize::DoubleWord, Ordering::Acquire),
            (0x1a73_32af, DataSize::DoubleWord, Ordering::Release),
            (0x1e73_32af, DataSize::DoubleWord, Ordering::SeqCst),
        ];

        for (raw, size, ordering) in sc_cases {
            assert_eq!(
                decode32(raw),
                Instruction::StoreConditional {
                    rd: 5,
                    rs1: 6,
                    rs2: 7,
                    size,
                    ordering,
                }
            );
        }

        let amo_cases = [
            (0x0073_22af, WordSize::Single, Ordering::Relaxed, AmoOp::Add),
            (0x0073_32af, WordSize::Double, Ordering::Relaxed, AmoOp::Add),
            (
                0x0873_22af,
                WordSize::Single,
                Ordering::Relaxed,
                AmoOp::Swap,
            ),
            (
                0x0873_32af,
                WordSize::Double,
                Ordering::Relaxed,
                AmoOp::Swap,
            ),
            (0x2073_22af, WordSize::Single, Ordering::Relaxed, AmoOp::Xor),
            (0x2073_32af, WordSize::Double, Ordering::Relaxed, AmoOp::Xor),
            (0x4073_22af, WordSize::Single, Ordering::Relaxed, AmoOp::Or),
            (0x4073_32af, WordSize::Double, Ordering::Relaxed, AmoOp::Or),
            (0x6073_22af, WordSize::Single, Ordering::Relaxed, AmoOp::And),
            (0x6073_32af, WordSize::Double, Ordering::Relaxed, AmoOp::And),
            (0x8073_22af, WordSize::Single, Ordering::Relaxed, AmoOp::Min),
            (0x8073_32af, WordSize::Double, Ordering::Relaxed, AmoOp::Min),
            (0xa073_22af, WordSize::Single, Ordering::Relaxed, AmoOp::Max),
            (0xa073_32af, WordSize::Double, Ordering::Relaxed, AmoOp::Max),
            (
                0xc073_22af,
                WordSize::Single,
                Ordering::Relaxed,
                AmoOp::MinU,
            ),
            (
                0xc073_32af,
                WordSize::Double,
                Ordering::Relaxed,
                AmoOp::MinU,
            ),
            (
                0xe073_22af,
                WordSize::Single,
                Ordering::Relaxed,
                AmoOp::MaxU,
            ),
            (
                0xe073_32af,
                WordSize::Double,
                Ordering::Relaxed,
                AmoOp::MaxU,
            ),
            (0x0473_22af, WordSize::Single, Ordering::Acquire, AmoOp::Add),
            (0x0273_22af, WordSize::Single, Ordering::Release, AmoOp::Add),
            (0x0673_22af, WordSize::Single, Ordering::SeqCst, AmoOp::Add),
            (0x0e73_32af, WordSize::Double, Ordering::SeqCst, AmoOp::Swap),
        ];

        for (raw, width, ordering, op) in amo_cases {
            assert_eq!(
                decode32(raw),
                Instruction::Atomic {
                    rd: 5,
                    rs1: 6,
                    rs2: 7,
                    width,
                    ordering,
                    op,
                }
            );
        }
    }

    // --- RV64DC Compressed Instructions ---

    #[test]
    fn decode_compressed_quadrant0() {
        for (raw, rd, imm) in [(0x0040, 8, 4), (0x1468, 10, 556), (0x1ffc, 15, 1020)] {
            assert_eq!(
                decode16(raw),
                Instruction::AluIType {
                    rd,
                    rs1: 2,
                    imm,
                    op: AluOp::Add,
                    width: WordSize::Double,
                }
            );
        }

        assert_eq!(
            decode16(0x34cc), // c.fld f11, 168(x9)
            Instruction::FpuLoad {
                rd: 11,
                rs1: 9,
                imm: 168,
                width: FloatSize::Double,
            }
        );
        assert_eq!(
            decode16(0x4d34), // c.lw x13, 88(x10)
            Instruction::Load {
                rd: 13,
                rs1: 10,
                imm: 88,
                size: DataSize::Word,
                extend: SignExtend::Msb,
            }
        );
        assert_eq!(
            decode16(0x74cc), // c.ld x11, 168(x9)
            Instruction::Load {
                rd: 11,
                rs1: 9,
                imm: 168,
                size: DataSize::DoubleWord,
                extend: SignExtend::Zero,
            }
        );
        assert_eq!(
            decode16(0xb4cc), // c.fsd f11, 168(x9)
            Instruction::FpuStore {
                rs1: 9,
                rs2: 11,
                imm: 168,
                width: FloatSize::Double,
            }
        );
        assert_eq!(
            decode16(0xd554), // c.sw x13, 44(x10)
            Instruction::Store {
                rs1: 10,
                rs2: 13,
                imm: 44,
                size: DataSize::Word,
            }
        );
        assert_eq!(
            decode16(0xf4cc), // c.sd x11, 168(x9)
            Instruction::Store {
                rs1: 9,
                rs2: 11,
                imm: 168,
                size: DataSize::DoubleWord,
            }
        );
    }

    #[test]
    fn decode_compressed_quadrant1() {
        let addi_cases = [
            (0x0001, 0, 0, 0, WordSize::Double),     // c.nop
            (0x0005, 0, 0, 1, WordSize::Double),     // c.nop HINT
            (0x0281, 5, 5, 0, WordSize::Double),     // c.addi HINT
            (0x00fd, 1, 1, 31, WordSize::Double),    // c.addi x1, 31
            (0x1501, 10, 10, -32, WordSize::Double), // c.addi x10, -32
            (0x12fd, 5, 5, -1, WordSize::Double),    // c.addi x5, -1
            (0x32fd, 5, 5, -1, WordSize::Single),    // c.addiw x5, -1
            (0x2281, 5, 5, 0, WordSize::Single),     // c.addiw x5, 0 (sext.w)
            (0x52c5, 5, 0, -15, WordSize::Double),   // c.li x5, -15
            (0x4029, 0, 0, 10, WordSize::Double),    // c.li x0, 10 (HINT)
            (0x6171, 2, 2, 336, WordSize::Double),   // c.addi16sp sp, 336
            (0x7101, 2, 2, -512, WordSize::Double),  // c.addi16sp sp, -512
            (0x717d, 2, 2, -16, WordSize::Double),   // c.addi16sp sp, -16
        ];

        for (raw, rd, rs1, imm, width) in addi_cases {
            assert_eq!(
                decode16(raw),
                Instruction::AluIType {
                    rd,
                    rs1,
                    imm,
                    op: AluOp::Add,
                    width,
                }
            );
        }

        for (raw, rd, imm) in [
            (0x61fd, 3, 0x1f000),
            (0x7181, 3, -0x20000),
            (0x70fd, 1, -0x1000),
            (0x6005, 0, 0x1000), // rd == 0 HINT
        ] {
            assert_eq!(decode16(raw), Instruction::Lui { rd, imm });
        }

        for (raw, rd, imm, op) in [
            (0x9095, 9, 37, AluOp::Srl),  // c.srli x9, 37
            (0x8081, 9, 0, AluOp::Srl),   // c.srli HINT
            (0x977d, 14, 63, AluOp::Sra), // c.srai x14, 63
            (0x9a7d, 12, -1, AluOp::And), // c.andi x12, -1
            (0x8a3d, 12, 15, AluOp::And), // c.andi x12, 15
        ] {
            assert_eq!(
                decode16(raw),
                Instruction::AluIType {
                    rd,
                    rs1: rd,
                    imm,
                    op,
                    width: WordSize::Double,
                }
            );
        }

        for (raw, op, width) in [
            (0x8d15, AluOp::Sub, WordSize::Double), // c.sub
            (0x8d35, AluOp::Xor, WordSize::Double), // c.xor
            (0x8d55, AluOp::Or, WordSize::Double),  // c.or
            (0x8d75, AluOp::And, WordSize::Double), // c.and
            (0x9d15, AluOp::Sub, WordSize::Single), // c.subw
            (0x9d35, AluOp::Add, WordSize::Single), // c.addw
        ] {
            assert_eq!(
                decode16(raw),
                Instruction::AluRType {
                    rd: 10,
                    rs1: 10,
                    rs2: 13,
                    op,
                    width,
                }
            );
        }

        for (raw, imm) in [
            (0xab99, 1366),
            (0xbffd, -2),
            (0xb001, -2048),
            (0xb045, -1888),
        ] {
            assert_eq!(decode16(raw), Instruction::Jal { rd: 0, imm });
        }

        assert_eq!(
            decode16(0xc455), // c.beqz x8, +172
            Instruction::Branch {
                rs1: 8,
                rs2: 0,
                imm: 172,
                cond: Condition::Eq,
            }
        );
        assert_eq!(
            decode16(0xfba9), // c.bnez x15, -174
            Instruction::Branch {
                rs1: 15,
                rs2: 0,
                imm: -174,
                cond: Condition::Ne,
            }
        );
    }

    #[test]
    fn decode_compressed_quadrant2() {
        for (raw, rd, imm) in [(0x1596, 11, 37), (0x0006, 0, 1), (0x0282, 5, 0)] {
            assert_eq!(
                decode16(raw),
                Instruction::AluIType {
                    rd,
                    rs1: rd,
                    imm,
                    op: AluOp::Sll,
                    width: WordSize::Double,
                }
            );
        }

        assert_eq!(
            decode16(0x3036), // c.fldsp f0, 360(sp) (rd == 0 valid for FP)
            Instruction::FpuLoad {
                rd: 0,
                rs1: 2,
                imm: 360,
                width: FloatSize::Double,
            }
        );
        assert_eq!(
            decode16(0x595a), // c.lwsp x18, 180(sp)
            Instruction::Load {
                rd: 18,
                rs1: 2,
                imm: 180,
                size: DataSize::Word,
                extend: SignExtend::Msb,
            }
        );
        assert_eq!(
            decode16(0x78b6), // c.ldsp x17, 360(sp)
            Instruction::Load {
                rd: 17,
                rs1: 2,
                imm: 360,
                size: DataSize::DoubleWord,
                extend: SignExtend::Zero,
            }
        );

        assert_eq!(
            decode16(0x8082), // c.jr x1
            Instruction::Jalr {
                rd: 0,
                rs1: 1,
                imm: 0,
            }
        );
        assert_eq!(decode16(0x9002), Instruction::EBreak);
        assert_eq!(
            decode16(0x9302), // c.jalr x6
            Instruction::Jalr {
                rd: 1,
                rs1: 6,
                imm: 0,
            }
        );
        for (raw, rd, rs1, rs2) in [
            (0x82ce, 5, 0, 19), // c.mv x5, x19
            (0x804e, 0, 0, 19), // c.mv x0, x19 (HINT)
            (0x92ce, 5, 5, 19), // c.add x5, x5, x19
            (0x904e, 0, 0, 19), // c.add x0, x0, x19 (HINT)
        ] {
            assert_eq!(
                decode16(raw),
                Instruction::AluRType {
                    rd,
                    rs1,
                    rs2,
                    op: AluOp::Add,
                    width: WordSize::Double,
                }
            );
        }

        assert_eq!(
            decode16(0xae02), // c.fsdsp f0, 280(sp)
            Instruction::FpuStore {
                rs1: 2,
                rs2: 0,
                imm: 280,
                width: FloatSize::Double,
            }
        );
        assert_eq!(
            decode16(0xcb5a), // c.swsp x22, 148(sp)
            Instruction::Store {
                rs1: 2,
                rs2: 22,
                imm: 148,
                size: DataSize::Word,
            }
        );
        assert_eq!(
            decode16(0xee56), // c.sdsp x21, 280(sp)
            Instruction::Store {
                rs1: 2,
                rs2: 21,
                imm: 280,
                size: DataSize::DoubleWord,
            }
        );
    }

    #[test]
    fn decode_compressed_illegal() {
        for raw in [
            0x0000u16, // all-zero illegal instruction
            0x001c,    // c.addi4spn with imm == 0
            0x2001,    // c.addiw with rd == 0, imm == 0
            0x2005,    // c.addiw with rd == 0, imm != 0
            0x6101,    // c.addi16sp with imm == 0
            0x6181,    // c.lui with imm == 0, rd != 0
            0x6001,    // c.lui with imm == 0, rd == 0
            0x4012,    // c.lwsp with rd == 0
            0x6006,    // c.ldsp with rd == 0
            0x8002,    // c.jr with rs1 == 0
        ] {
            assert_eq!(
                decode16(raw),
                Instruction::Illegal(IllegalEncoding {
                    instruction: raw as _,
                }),
                "expected illegal for 0x{raw:04x}"
            );
        }
    }

    #[test]
    fn decode_unsupported_encodings_panic() {
        let unsupported_32: [u32; 17] = [
            0x0000_0000, // all-zeros / invalid opcode
            0xffff_ffff, // all-ones / invalid opcode
            0x0201_109b, // slliw with bit 25 == 1
            0x0201_509b, // srliw with bit 25 == 1
            0x4201_509b, // sraiw with bit 25 == 1
            0x0001_10e7, // jalr with f3 != 0
            0x0000_00f3, // ecall with rd != 0
            0x0010_8073, // ebreak with rs1 != 0
            0xc014_c273, // SYSTEM with f3 == 4
            0x1013_22af, // lr.w with rs2 != 0
            0x2873_22af, // invalid AMO funct5 (0x05)
            0x0073_12af, // invalid AMO width (f3 == 1)
            0x5a15_34d3, // fsqrt.d with rs2 != 0
            0x4002_01d3, // fcvt.s.s
            0x4212_01d3, // fcvt.d.d
            0xe012_01d3, // fmv.x.w with rs2 != 0
            0xf002_11d3, // fmv.w.x with f3 != 0
        ];

        for raw in unsupported_32 {
            assert!(
                std::panic::catch_unwind(|| decode32(raw)).is_err(),
                "expected panic for unsupported 32-bit instruction 0x{raw:08x}"
            );
        }

        let unsupported_16: [u16; 4] = [
            0x8000, // Q0 f3 == 0x4 (reserved)
            0x9c41, // Q1 f3 == 0x4, bit12 == 1, f2_low == 0b10 (reserved)
            0x9c61, // Q1 f3 == 0x4, bit12 == 1, f2_low == 0b11 (reserved)
            0x0003, // quadrant 0b11 (not a 16-bit instruction)
        ];

        for raw in unsupported_16 {
            assert!(
                std::panic::catch_unwind(|| decode16(raw)).is_err(),
                "expected panic for unsupported 16-bit instruction 0x{raw:04x}"
            );
        }
    }

    // --- CodeSegment & InstructionMemory ---

    #[test]
    fn code_segment_and_memory_validation() {
        assert_eq!(
            CodeSegment::from_bytes(&[], 0x1000).unwrap_err(),
            InvalidCodeSegmentError::Empty
        );
        assert_eq!(
            CodeSegment::from_bytes(&[0x01, 0x00, 0x02], 0x1000).unwrap_err(),
            InvalidCodeSegmentError::LeftoverBytes
        );
        assert_eq!(
            CodeSegment::from_bytes(&[0x01, 0x00], 0x1001).unwrap_err(),
            InvalidCodeSegmentError::Misaligned {
                base_address: 0x1001
            }
        );
        assert_eq!(
            CodeSegment::from_bytes(&[0x01, 0x00], u64::MAX - 1).unwrap_err(),
            InvalidCodeSegmentError::AddressOverflow
        );

        let high = CodeSegment::from_bytes(&[0x01, 0x00], u64::MAX - 3).unwrap();
        assert_eq!(high.end_address(), u64::MAX - 1);

        assert_eq!(
            InstructionMemory::from_segments(vec![]).unwrap_err(),
            InstructionLoadError::CodeSegment(InvalidCodeSegmentError::Empty)
        );
        assert_eq!(
            InstructionMemory::from_segments(vec![
                make_segment(0x1000, &[0x0001, 0x0001]),
                make_segment(0x1002, &[0x0001]),
            ])
            .unwrap_err(),
            InstructionLoadError::OverlappingSegments
        );
    }

    #[test]
    fn fetch_mixed_16_and_32_bit_stream() {
        let base = 0x1000;
        let mem = make_mem(
            base,
            &[
                0x00fd, // 0x1000 (2B): c.addi x1, 31
                0x0093, 0x8001, // 0x1002 (4B): addi x1, x2, -2048 (straddles 0x1004)
                0x9002, // 0x1006 (2B): c.ebreak
                0x0073, 0x0000, // 0x1008 (4B): ecall (4-byte aligned)
                0x0001, // 0x100c (2B): c.nop (final 2 bytes of segment)
            ],
        );

        let expected = [
            (
                Instruction::AluIType {
                    rd: 1,
                    rs1: 1,
                    imm: 31,
                    op: AluOp::Add,
                    width: WordSize::Double,
                },
                2,
            ),
            (
                Instruction::AluIType {
                    rd: 1,
                    rs1: 2,
                    imm: -2048,
                    op: AluOp::Add,
                    width: WordSize::Double,
                },
                4,
            ),
            (Instruction::EBreak, 2),
            (Instruction::ECall, 4),
            (
                Instruction::AluIType {
                    rd: 0,
                    rs1: 0,
                    imm: 0,
                    op: AluOp::Add,
                    width: WordSize::Double,
                },
                2,
            ),
        ];

        let mut pc = base;
        for (expected_instr, expected_len) in expected {
            assert_eq!(mem.fetch(pc), Ok((expected_instr, expected_len)));
            pc += expected_len;
        }

        assert_eq!(pc, base + 14);
        assert_eq!(mem.fetch(pc), Err(FetchError::OutOfRange { pc }));
    }

    #[test]
    fn fetch_boundary_alignment_and_truncation_errors() {
        let single = make_mem(0x2000, &[0x9002]);
        assert_eq!(
            single.fetch(0x1ffe),
            Err(FetchError::OutOfRange { pc: 0x1ffe })
        );
        assert_eq!(single.fetch(0x2000), Ok((Instruction::EBreak, 2)));
        assert_eq!(
            single.fetch(0x2002),
            Err(FetchError::OutOfRange { pc: 0x2002 })
        );

        // 0x0000 is a valid 2-byte fetch returning Instruction::Illegal
        let illegal = make_mem(0x1000, &[0x0000]);
        assert_eq!(
            illegal.fetch(0x1000),
            Ok((Instruction::Illegal(IllegalEncoding { instruction: 0 }), 2))
        );

        // Truncated 32-bit prefix at segment end
        let only_low = make_mem(0x1000, &[0x02b3]);
        assert_eq!(
            only_low.fetch(0x1000),
            Err(FetchError::OutOfRange { pc: 0x1000 })
        );

        let trailing_low = make_mem(0x1000, &[0x0001, 0x0073]);
        assert_eq!(
            trailing_low.fetch(0x1002),
            Err(FetchError::OutOfRange { pc: 0x1002 })
        );

        // Odd PCs fail with Misaligned before range check
        for pc in [0x0fff, 0x1001, 0x1003, 0x1005, u64::MAX] {
            assert_eq!(trailing_low.fetch(pc), Err(FetchError::Misaligned { pc }));
        }
    }

    #[test]
    fn fetch_across_disjoint_and_contiguous_segments() {
        let mem = InstructionMemory::from_segments(vec![
            make_segment(0x4000, &[0x0073, 0x0000]), // ecall
            make_segment(0x1004, &[0x9002]),         // contiguous c.ebreak
            make_segment(0x1000, &[0x9002, 0x02b3]), // c.ebreak + trailing 32-bit low halfword
        ])
        .expect("non-overlapping segments");

        assert_eq!(mem.fetch(0x1000), Ok((Instruction::EBreak, 2)));
        assert_eq!(
            mem.fetch(0x1002),
            Err(FetchError::OutOfRange { pc: 0x1002 })
        );
        assert_eq!(mem.fetch(0x1004), Ok((Instruction::EBreak, 2)));
        assert_eq!(
            mem.fetch(0x1006),
            Err(FetchError::OutOfRange { pc: 0x1006 })
        );
        assert_eq!(
            mem.fetch(0x2000),
            Err(FetchError::OutOfRange { pc: 0x2000 })
        );
        assert_eq!(mem.fetch(0x4000), Ok((Instruction::ECall, 4)));
        assert_eq!(
            mem.fetch(0x4004),
            Err(FetchError::OutOfRange { pc: 0x4004 })
        );
    }
}
