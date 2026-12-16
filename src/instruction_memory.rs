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
        let imm = rs1 & 0x1f;

        match f3 {
            0x1 => Self::csr(instr, CsrSource::Register(rs1), CsrOp::Write),
            0x2 => Self::csr(instr, CsrSource::Register(rs1), CsrOp::Set),
            0x3 => Self::csr(instr, CsrSource::Register(rs1), CsrOp::Clear),
            0x5 => Self::csr(instr, CsrSource::Imm(imm), CsrOp::Write),
            0x6 => Self::csr(instr, CsrSource::Imm(imm), CsrOp::Set),
            0x7 => Self::csr(instr, CsrSource::Imm(imm), CsrOp::Clear),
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
        Self::AluIType {
            rd: rd(instruction),
            rs1: rs1(instruction),
            imm: i_type_imm(instruction),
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
            _ => unreachable!(),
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
                    extend: SignExtend::Msb,
                }
            }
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
            _ => unsupported(instr as _),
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
                        _ => unsupported(instr as _),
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
                        extend: SignExtend::Msb,
                    }
                }
            }
            0x4 => {
                let rs2 = compressed_rs2(instr);

                match (compressed_bit12(instr), rd, rs2) {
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
                }
            }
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

    // https://luplab.gitlab.io/rvcodecjs/#q=ld&abi=false&isa=AUTO

    fn decode32(raw: u32) -> Instruction {
        Instruction::from_u32(raw)
    }

    fn decode16(raw: u16) -> Instruction {
        Instruction::from_u16(raw)
    }

    #[test]
    fn decode_r_type_all() {
        let cases = [
            (0x007302b3, AluOp::Add, WordSize::Double),
            (0x407302b3, AluOp::Sub, WordSize::Double),
            (0x007342b3, AluOp::Xor, WordSize::Double),
            (0x007362b3, AluOp::Or, WordSize::Double),
            (0x007372b3, AluOp::And, WordSize::Double),
            (0x007312b3, AluOp::Sll, WordSize::Double),
            (0x007352b3, AluOp::Srl, WordSize::Double),
            (0x407352b3, AluOp::Sra, WordSize::Double),
            (0x007322b3, AluOp::Slt, WordSize::Double),
            (0x007332b3, AluOp::Sltu, WordSize::Double),
            (0x007302bb, AluOp::Add, WordSize::Single),
            (0x407302bb, AluOp::Sub, WordSize::Single),
            (0x007312bb, AluOp::Sll, WordSize::Single),
            (0x007352bb, AluOp::Srl, WordSize::Single),
            (0x407352bb, AluOp::Sra, WordSize::Single),
        ];

        for (raw, op, width) in cases {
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
    }

    #[test]
    fn decode_i_type_and_shifts() {
        assert_eq!(
            decode32(0x80010093), // addi x1, x2, -2048
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: -2048,
                op: AluOp::Add,
                width: WordSize::Double,
            }
        );

        assert_eq!(
            decode32(0x03f11093), // slli x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 63,
                op: AluOp::Sll,
                width: WordSize::Double,
            }
        );
        assert_eq!(
            decode32(0x03f15093), // srli x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 63,
                op: AluOp::Srl,
                width: WordSize::Double,
            }
        );
        assert_eq!(
            decode32(0x43f15093), // srai x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 0x43f,
                op: AluOp::Sra,
                width: WordSize::Double,
            }
        );

        assert_eq!(
            decode32(0x01f1109b), // slliw x1, x2, 31
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 31,
                op: AluOp::Sll,
                width: WordSize::Single,
            }
        );
        assert_eq!(
            decode32(0x01f1509b), // srliw x1, x2, 31
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 31,
                op: AluOp::Srl,
                width: WordSize::Single,
            }
        );
        assert_eq!(
            decode32(0x41f1509b), // sraiw x1, x2, 31
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 0x41f,
                op: AluOp::Sra,
                width: WordSize::Single,
            }
        );
    }

    #[test]
    fn decode_loads_and_stores() {
        let loads = [
            (0xffc10083, DataSize::Byte, SignExtend::Msb),
            (0xffc11083, DataSize::HalfWord, SignExtend::Msb),
            (0xffc12083, DataSize::Word, SignExtend::Msb),
            (0xffc13083, DataSize::DoubleWord, SignExtend::Zero),
            (0xffc14083, DataSize::Byte, SignExtend::Zero),
            (0xffc15083, DataSize::HalfWord, SignExtend::Zero),
            (0xffc16083, DataSize::Word, SignExtend::Zero),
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
            (0xfe220823, DataSize::Byte),
            (0xfe221823, DataSize::HalfWord),
            (0xfe223823, DataSize::DoubleWord),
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
            (0xfe208ce3, -8, Condition::Eq),
            (0x00209863, 16, Condition::Ne),
            (0x8020c063, -4096, Condition::Lt),
            (0x7e20dfe3, 4094, Condition::Ge),
            (0xfe20ece3, -8, Condition::Ltu),
            (0x0020f463, 8, Condition::Geu),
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
            decode32(0x800000ef),
            Instruction::Jal {
                rd: 1,
                imm: -1_048_576,
            }
        );
        assert_eq!(
            decode32(0x7ffff0ef),
            Instruction::Jal {
                rd: 1,
                imm: 1_048_574,
            }
        );

        assert_eq!(
            decode32(0xff4100e7),
            Instruction::Jalr {
                rd: 1,
                rs1: 2,
                imm: -12,
            }
        );
    }

    #[test]
    fn decode_upper_and_system() {
        assert_eq!(
            decode32(0x800000b7),
            Instruction::Lui {
                rd: 1,
                imm: -0x8000_0000,
            }
        );
        assert_eq!(
            decode32(0x12345097),
            Instruction::Auipc {
                rd: 1,
                imm: 0x1234_5000,
            }
        );

        assert_eq!(decode32(0x0000000f), Instruction::Fence);
        assert_eq!(decode32(0x0000100f), Instruction::Fence);
        assert_eq!(decode32(0x00000073), Instruction::ECall);
        assert_eq!(decode32(0x00100073), Instruction::EBreak);
    }

    #[test]
    fn decode_m_extension() {
        let cases = [
            (0x023100b3, AluOp::Mul, WordSize::Double),
            (0x023110b3, AluOp::MulHigh, WordSize::Double),
            (0x023120b3, AluOp::MulHighSignedU, WordSize::Double),
            (0x023130b3, AluOp::MulHighU, WordSize::Double),
            (0x023140b3, AluOp::Div, WordSize::Double),
            (0x023150b3, AluOp::DivU, WordSize::Double),
            (0x023160b3, AluOp::Rem, WordSize::Double),
            (0x023170b3, AluOp::RemU, WordSize::Double),
            (0x023100bb, AluOp::Mul, WordSize::Single),
            (0x023140bb, AluOp::Div, WordSize::Single),
            (0x023150bb, AluOp::DivU, WordSize::Single),
            (0x023160bb, AluOp::Rem, WordSize::Single),
            (0x023170bb, AluOp::RemU, WordSize::Single),
        ];

        for (raw, op, width) in cases {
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
    fn decode_fpu_loads_and_stores() {
        let loads = [
            (0x20032287, FloatSize::Single),
            (0x20033287, FloatSize::Double),
        ];

        for (raw, width) in loads {
            assert_eq!(
                decode32(raw),
                Instruction::FpuLoad {
                    rd: 5,
                    rs1: 6,
                    imm: 512,
                    width,
                }
            );
        }

        let stores = [
            (0x20532027, FloatSize::Single),
            (0x20533027, FloatSize::Double),
        ];

        for (raw, width) in stores {
            assert_eq!(
                decode32(raw),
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
        // fmadd.s f1, f2, f3, f4 (rm = RNE = 0b000)
        assert_eq!(
            decode32(0x2031_00c3),
            Instruction::FpuFused {
                rd: 1,
                rs1: 2,
                rs2: 3,
                rs3: 4,
                rm: RoundingMode::Near,
                op: FusedOp::Add,
                width: FloatSize::Single,
            }
        );

        // fmsub.d f10, f11, f12, f13 (rm = RTZ = 0b001)
        assert_eq!(
            decode32(0x6ac5_9547),
            Instruction::FpuFused {
                rd: 10,
                rs1: 11,
                rs2: 12,
                rs3: 13,
                rm: RoundingMode::Zero,
                op: FusedOp::Sub,
                width: FloatSize::Double,
            }
        );

        // fnmsub.s f5, f6, f7, f8 (rm = DYN = 0b111)
        assert_eq!(
            decode32(0x4073_72cb),
            Instruction::FpuFused {
                rd: 5,
                rs1: 6,
                rs2: 7,
                rs3: 8,
                rm: RoundingMode::Dyn,
                op: FusedOp::NegateSub,
                width: FloatSize::Single,
            }
        );

        // fnmadd.d f20, f21, f22, f23 (rm = RDN = 0b010)
        assert_eq!(
            decode32(0xbb6a_aa4f),
            Instruction::FpuFused {
                rd: 20,
                rs1: 21,
                rs2: 22,
                rs3: 23,
                rm: RoundingMode::Down,
                op: FusedOp::NegateAdd,
                width: FloatSize::Double,
            }
        );
    }

    #[test]
    fn float_type_non_fused_has_none_rs3() {
        // fadd.s f3, f4, f5 (rm = RNE = 0b000)
        assert_eq!(
            decode32(0x0052_01d3),
            Instruction::FpuArithmetic {
                rd: 3,
                rs1: 4,
                rs2: 5,
                rm: RoundingMode::Near,
                op: FpuArithmeticOp::Add,
                width: FloatSize::Single,
            }
        );

        // fsqrt.d f9, f10 (rm = RUP = 0b011)
        assert_eq!(
            decode32(0x5a05_34d3),
            Instruction::Sqrt {
                rd: 9,
                rs1: 10,
                rm: RoundingMode::Up,
                width: FloatSize::Double,
            }
        );
    }

    #[test]
    fn float_load_positive_and_negative_immediates() {
        assert_eq!(
            decode32(0x0105_2107),
            Instruction::FpuLoad {
                rd: 2,
                rs1: 10,
                imm: 16,
                width: FloatSize::Single,
            }
        );

        assert_eq!(
            decode32(0xfc00_bf87),
            Instruction::FpuLoad {
                rd: 31,
                rs1: 1,
                imm: -64,
                width: FloatSize::Double,
            }
        );
    }

    #[test]
    fn float_store_positive_and_negative_immediates() {
        assert_eq!(
            decode32(0x0054_2c27),
            Instruction::FpuStore {
                rs1: 8,
                rs2: 5,
                imm: 24,
                width: FloatSize::Single,
            }
        );

        assert_eq!(
            decode32(0xf8e1_3027),
            Instruction::FpuStore {
                rs1: 2,
                rs2: 14,
                imm: -128,
                width: FloatSize::Double,
            }
        );
    }

    #[test]
    fn decode_load_reserved_all() {
        let cases = [
            (0x100322af, DataSize::Word, Ordering::Relaxed), // lr.w      x5, (x6)
            (0x140322af, DataSize::Word, Ordering::Acquire), // lr.w.aq   x5, (x6)
            (0x120322af, DataSize::Word, Ordering::Release), // lr.w.rl   x5, (x6)
            (0x160322af, DataSize::Word, Ordering::SeqCst),  // lr.w.aqrl x5, (x6)
            (0x100332af, DataSize::DoubleWord, Ordering::Relaxed), // lr.d      x5, (x6)
            (0x140332af, DataSize::DoubleWord, Ordering::Acquire), // lr.d.aq   x5, (x6)
            (0x120332af, DataSize::DoubleWord, Ordering::Release), // lr.d.rl   x5, (x6)
            (0x160332af, DataSize::DoubleWord, Ordering::SeqCst), // lr.d.aqrl x5, (x6)
        ];

        for (raw, size, ordering) in cases {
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
    }

    #[test]
    fn decode_store_conditional_all() {
        let cases = [
            (0x187322af, DataSize::Word, Ordering::Relaxed), // sc.w      x5, x7, (x6)
            (0x1c7322af, DataSize::Word, Ordering::Acquire), // sc.w.aq   x5, x7, (x6)
            (0x1a7322af, DataSize::Word, Ordering::Release), // sc.w.rl   x5, x7, (x6)
            (0x1e7322af, DataSize::Word, Ordering::SeqCst),  // sc.w.aqrl x5, x7, (x6)
            (0x187332af, DataSize::DoubleWord, Ordering::Relaxed), // sc.d      x5, x7, (x6)
            (0x1c7332af, DataSize::DoubleWord, Ordering::Acquire), // sc.d.aq   x5, x7, (x6)
            (0x1a7332af, DataSize::DoubleWord, Ordering::Release), // sc.d.rl   x5, x7, (x6)
            (0x1e7332af, DataSize::DoubleWord, Ordering::SeqCst), // sc.d.aqrl x5, x7, (x6)
        ];

        for (raw, size, ordering) in cases {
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
    }

    #[test]
    fn decode_amo_all() {
        let cases = [
            (0x007322af, WordSize::Single, Ordering::Relaxed, AmoOp::Add), // amoadd.w
            (0x007332af, WordSize::Double, Ordering::Relaxed, AmoOp::Add), // amoadd.d
            (0x087322af, WordSize::Single, Ordering::Relaxed, AmoOp::Swap), // amoswap.w
            (0x087332af, WordSize::Double, Ordering::Relaxed, AmoOp::Swap), // amoswap.d
            (0x207322af, WordSize::Single, Ordering::Relaxed, AmoOp::Xor), // amoxor.w
            (0x207332af, WordSize::Double, Ordering::Relaxed, AmoOp::Xor), // amoxor.d
            (0x407322af, WordSize::Single, Ordering::Relaxed, AmoOp::Or),  // amoor.w
            (0x407332af, WordSize::Double, Ordering::Relaxed, AmoOp::Or),  // amoor.d
            (0x607322af, WordSize::Single, Ordering::Relaxed, AmoOp::And), // amoand.w
            (0x607332af, WordSize::Double, Ordering::Relaxed, AmoOp::And), // amoand.d
            (0x807322af, WordSize::Single, Ordering::Relaxed, AmoOp::Min), // amomin.w
            (0x807332af, WordSize::Double, Ordering::Relaxed, AmoOp::Min), // amomin.d
            (0xa07322af, WordSize::Single, Ordering::Relaxed, AmoOp::Max), // amomax.w
            (0xa07332af, WordSize::Double, Ordering::Relaxed, AmoOp::Max), // amomax.d
            (0xc07322af, WordSize::Single, Ordering::Relaxed, AmoOp::MinU), // amominu.w
            (0xc07332af, WordSize::Double, Ordering::Relaxed, AmoOp::MinU), // amominu.d
            (0xe07322af, WordSize::Single, Ordering::Relaxed, AmoOp::MaxU), // amomaxu.w
            (0xe07332af, WordSize::Double, Ordering::Relaxed, AmoOp::MaxU), // amomaxu.d
            // Ordering combinations on AMO instructions
            (0x047322af, WordSize::Single, Ordering::Acquire, AmoOp::Add), // amoadd.w.aq
            (0x027322af, WordSize::Single, Ordering::Release, AmoOp::Add), // amoadd.w.rl
            (0x067322af, WordSize::Single, Ordering::SeqCst, AmoOp::Add),  // amoadd.w.aqrl
            (0x0e7332af, WordSize::Double, Ordering::SeqCst, AmoOp::Swap), // amoswap.d.aqrl
        ];

        for (raw, width, ordering, op) in cases {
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

    #[test]
    #[should_panic(expected = "unsupported instruction")]
    fn decode_lr_with_nonzero_rs2_panics() {
        // lr.w requires rs2 == 0; encoding rs2 = x1 must be rejected
        decode32(0x101322af);
    }

    #[test]
    #[should_panic(expected = "unsupported instruction")]
    fn decode_invalid_amo_funct5_panics() {
        // funct5 = 0x05 is not a valid A-extension instruction
        decode32(0x287322af);
    }

    #[test]
    #[should_panic(expected = "unsupported instruction")]
    fn decode_invalid_amo_width_panics() {
        // funct3 = 0x1 (16-bit) is invalid on opcode 0b0101111
        decode32(0x007312af);
    }

    // --- RV64DC Compressed Instructions ---

    #[test]
    fn decode_compressed_quadrant0() {
        // c.addi4spn x8, sp, 4 / x10, sp, 556 / x15, sp, 1020 (max unsigned)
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

        // c.fld f11, 168(x9)
        assert_eq!(
            decode16(0x34cc),
            Instruction::FpuLoad {
                rd: 11,
                rs1: 9,
                imm: 168,
                width: FloatSize::Double,
            }
        );

        // c.lw x13, 88(x10)
        assert_eq!(
            decode16(0x4d34),
            Instruction::Load {
                rd: 13,
                rs1: 10,
                imm: 88,
                size: DataSize::Word,
                extend: SignExtend::Msb,
            }
        );

        // c.ld x11, 168(x9)
        assert_eq!(
            decode16(0x74cc),
            Instruction::Load {
                rd: 11,
                rs1: 9,
                imm: 168,
                size: DataSize::DoubleWord,
                extend: SignExtend::Msb,
            }
        );

        // c.fsd f11, 168(x9)
        assert_eq!(
            decode16(0xb4cc),
            Instruction::FpuStore {
                rs1: 9,
                rs2: 11,
                imm: 168,
                width: FloatSize::Double,
            }
        );

        // c.sw x13, 44(x10)
        assert_eq!(
            decode16(0xd554),
            Instruction::Store {
                rs1: 10,
                rs2: 13,
                imm: 44,
                size: DataSize::Word,
            }
        );

        // c.sd x11, 168(x9)
        assert_eq!(
            decode16(0xf4cc),
            Instruction::Store {
                rs1: 9,
                rs2: 11,
                imm: 168,
                size: DataSize::DoubleWord,
            }
        );
    }

    #[test]
    fn decode_compressed_quadrant1_immediates_and_alu() {
        // c.nop, c.nop HINT (imm != 0), c.addi HINT (imm == 0), c.addi positive/negative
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

        // c.lui positive, negative, and rd == 0 HINT
        for (raw, rd, imm) in [
            (0x61fd, 3, 0x1f000),
            (0x7181, 3, -0x20000),
            (0x70fd, 1, -0x1000),
            (0x6005, 0, 0x1000),
        ] {
            assert_eq!(decode16(raw), Instruction::Lui { rd, imm });
        }

        // c.srli, c.srai (including 6-bit RV64 shamt >= 32 and shamt == 0 HINT), c.andi
        let cb_alu_cases = [
            (0x9095, 9, 37, AluOp::Srl),  // c.srli x9, 37
            (0x8081, 9, 0, AluOp::Srl),   // c.srli x9, 0 (HINT)
            (0x977d, 14, 63, AluOp::Sra), // c.srai x14, 63
            (0x9a7d, 12, -1, AluOp::And), // c.andi x12, -1
            (0x8a3d, 12, 15, AluOp::And), // c.andi x12, 15
        ];

        for (raw, rd, imm, op) in cb_alu_cases {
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

        // CA register-register ops: rd' = x10, rs2' = x13
        let ca_cases = [
            (0x8d15, AluOp::Sub, WordSize::Double), // c.sub
            (0x8d35, AluOp::Xor, WordSize::Double), // c.xor
            (0x8d55, AluOp::Or, WordSize::Double),  // c.or
            (0x8d75, AluOp::And, WordSize::Double), // c.and
            (0x9d15, AluOp::Sub, WordSize::Single), // c.subw
            (0x9d35, AluOp::Add, WordSize::Single), // c.addw
        ];

        for (raw, op, width) in ca_cases {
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
    }

    #[test]
    fn decode_compressed_quadrant1_jumps_and_branches() {
        // c.j positive and negative scrambled offsets
        for (raw, imm) in [
            (0xab99, 1366),
            (0xbffd, -2),
            (0xb001, -2048),
            (0xb045, -1888),
        ] {
            assert_eq!(decode16(raw), Instruction::Jal { rd: 0, imm });
        }

        // c.beqz x8, +172
        assert_eq!(
            decode16(0xc455),
            Instruction::Branch {
                rs1: 8,
                rs2: 0,
                imm: 172,
                cond: Condition::Eq,
            }
        );

        // c.bnez x15, -174
        assert_eq!(
            decode16(0xfba9),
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
        // c.slli x11, 37 + HINTs (rd == 0, shamt == 0)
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

        // c.fldsp f0, 360(sp) — rd == 0 is valid for floating-point loads
        assert_eq!(
            decode16(0x3036),
            Instruction::FpuLoad {
                rd: 0,
                rs1: 2,
                imm: 360,
                width: FloatSize::Double,
            }
        );

        // c.lwsp x18, 180(sp)
        assert_eq!(
            decode16(0x595a),
            Instruction::Load {
                rd: 18,
                rs1: 2,
                imm: 180,
                size: DataSize::Word,
                extend: SignExtend::Msb,
            }
        );

        // c.ldsp x17, 360(sp)
        assert_eq!(
            decode16(0x78b6),
            Instruction::Load {
                rd: 17,
                rs1: 2,
                imm: 360,
                size: DataSize::DoubleWord,
                extend: SignExtend::Msb,
            }
        );

        // CR format: c.jr, c.mv (+ HINT), c.ebreak, c.jalr, c.add (+ HINT)
        assert_eq!(
            decode16(0x8082), // c.jr x1
            Instruction::Jalr {
                rd: 0,
                rs1: 1,
                imm: 0,
            }
        );
        assert_eq!(
            decode16(0x82ce), // c.mv x5, x19
            Instruction::AluRType {
                rd: 5,
                rs1: 0,
                rs2: 19,
                op: AluOp::Add,
                width: WordSize::Double,
            }
        );
        assert_eq!(
            decode16(0x804e), // c.mv x0, x19 (HINT)
            Instruction::AluRType {
                rd: 0,
                rs1: 0,
                rs2: 19,
                op: AluOp::Add,
                width: WordSize::Double,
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
        assert_eq!(
            decode16(0x92ce), // c.add x5, x5, x19
            Instruction::AluRType {
                rd: 5,
                rs1: 5,
                rs2: 19,
                op: AluOp::Add,
                width: WordSize::Double,
            }
        );
        assert_eq!(
            decode16(0x904e), // c.add x0, x0, x19 (HINT)
            Instruction::AluRType {
                rd: 0,
                rs1: 0,
                rs2: 19,
                op: AluOp::Add,
                width: WordSize::Double,
            }
        );

        // c.fsdsp f0, 280(sp)
        assert_eq!(
            decode16(0xae02),
            Instruction::FpuStore {
                rs1: 2,
                rs2: 0,
                imm: 280,
                width: FloatSize::Double,
            }
        );

        // c.swsp x22, 148(sp)
        assert_eq!(
            decode16(0xcb5a),
            Instruction::Store {
                rs1: 2,
                rs2: 22,
                imm: 148,
                size: DataSize::Word,
            }
        );

        // c.sdsp x21, 280(sp)
        assert_eq!(
            decode16(0xee56),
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
        let illegal_cases: [u16; 9] = [
            0x0000, // all-zero illegal instruction
            0x001c, // c.addi4spn with imm == 0
            0x2005, // c.addiw with rd == 0
            0x6101, // c.addi16sp with imm == 0
            0x6181, // c.lui with imm == 0, rd != 0
            0x6001, // c.lui with imm == 0, rd == 0
            0x4012, // c.lwsp with rd == 0
            0x6006, // c.ldsp with rd == 0
            0x8002, // c.jr with rs1 == 0
        ];

        for raw in illegal_cases {
            assert_eq!(
                decode16(raw),
                Instruction::Illegal(IllegalEncoding {
                    instruction: raw as _,
                })
            );
        }
    }

    fn make_segment(base: u64, halfwords: &[u16]) -> CodeSegment {
        let bytes: Vec<u8> = halfwords.iter().flat_map(|h| h.to_le_bytes()).collect();

        CodeSegment::from_bytes(&bytes, base).expect("valid test code segment")
    }

    fn make_mem(base: u64, halfwords: &[u16]) -> InstructionMemory {
        let bytes: Vec<u8> = halfwords.iter().flat_map(|h| h.to_le_bytes()).collect();

        InstructionMemory::from_bytes(&bytes, base).expect("valid test instruction memory")
    }

    #[test]
    fn fetch_mixed_16_and_32_bit_stream() {
        let base = 0x1000;
        let mem = make_mem(
            base,
            &[
                0x00fd, // 0x1000 (2B): c.addi x1, 31
                0x02b3, 0x0073, // 0x1002 (4B): add x5, x6, x7 (straddles 0x1004)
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
                Instruction::AluRType {
                    rd: 5,
                    rs1: 6,
                    rs2: 7,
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
            let (instr, len) = mem.fetch(pc).expect("valid instruction");
            assert_eq!(instr, expected_instr);
            assert_eq!(len, expected_len);
            pc += len;
        }

        assert_eq!(pc, base + 14);
        assert_eq!(mem.fetch(pc), Err(FetchError::OutOfRange { pc }));
    }

    #[test]
    fn fetch_32bit_starting_at_2byte_aligned_address() {
        let base = 0x1000;
        // 0x8001_0093 = addi x1, x2, -2048 -> low halfword 0x0093, high halfword 0x8001
        let mem = make_mem(base, &[0x0001, 0x0093, 0x8001]);

        assert_eq!(
            mem.fetch(base + 2),
            Ok((
                Instruction::AluIType {
                    rd: 1,
                    rs1: 2,
                    imm: -2048,
                    op: AluOp::Add,
                    width: WordSize::Double,
                },
                4,
            ))
        );
    }

    #[test]
    fn fetch_compressed_in_final_two_bytes_does_not_overread() {
        // Segment is only 2 bytes total — eager 4-byte fetch would falsely return OutOfRange
        let single = make_mem(0x2000, &[0x9002]);
        assert_eq!(single.fetch(0x2000), Ok((Instruction::EBreak, 2)));
        assert_eq!(
            single.fetch(0x2002),
            Err(FetchError::OutOfRange { pc: 0x2002 })
        );

        // Odd multiple of 2 bytes (6 bytes): 32-bit instruction followed by trailing 16-bit
        let trailing = make_mem(0x2000, &[0x0073, 0x0000, 0x9002]);
        assert_eq!(trailing.fetch(0x2000), Ok((Instruction::ECall, 4)));
        assert_eq!(trailing.fetch(0x2004), Ok((Instruction::EBreak, 2)));
        assert_eq!(
            trailing.fetch(0x2006),
            Err(FetchError::OutOfRange { pc: 0x2006 })
        );
    }

    #[test]
    fn fetch_truncated_32bit_at_segment_end_is_out_of_range() {
        // Low halfword ends in 0b11 (indicates 32-bit instruction), but high halfword is missing
        let mem = make_mem(0x1000, &[0x0001, 0x0073]);

        assert_eq!(
            mem.fetch(0x1000),
            Ok((
                Instruction::AluIType {
                    rd: 0,
                    rs1: 0,
                    imm: 0,
                    op: AluOp::Add,
                    width: WordSize::Double,
                },
                2,
            ))
        );
        assert_eq!(
            mem.fetch(0x1002),
            Err(FetchError::OutOfRange { pc: 0x1002 })
        );

        // Single-halfword segment starting with a 32-bit prefix
        let only_low = make_mem(0x1000, &[0x02b3]);
        assert_eq!(
            only_low.fetch(0x1000),
            Err(FetchError::OutOfRange { pc: 0x1000 })
        );
    }

    #[test]
    fn fetch_odd_addresses_are_misaligned() {
        let mem = make_mem(0x1000, &[0x0001, 0x0073, 0x0000]);

        for pc in [0x0fff, 0x1001, 0x1003, 0x1005, u64::MAX] {
            assert_eq!(mem.fetch(pc), Err(FetchError::Misaligned { pc }));
        }
    }

    #[test]
    fn fetch_out_of_range_and_illegal_compressed() {
        // 0x0000 is a valid 2-byte fetch that decodes to Instruction::Illegal
        let mem = make_mem(0x1000, &[0x0000]);

        assert_eq!(
            mem.fetch(0x0ffe),
            Err(FetchError::OutOfRange { pc: 0x0ffe })
        );
        assert_eq!(
            mem.fetch(0x1000),
            Ok((Instruction::Illegal(IllegalEncoding { instruction: 0 }), 2))
        );
        assert_eq!(
            mem.fetch(0x1002),
            Err(FetchError::OutOfRange { pc: 0x1002 })
        );
    }

    #[test]
    fn fetch_across_disjoint_segments_and_gaps() {
        // Deliberately passed out of address order to verify sorting on construction
        let high_seg = make_segment(0x4000, &[0x0073, 0x0000]); // ecall
        let low_seg = make_segment(0x1000, &[0x9002, 0x02b3]); // c.ebreak + trailing 32-bit low halfword

        let mem = InstructionMemory::from_segments(vec![high_seg, low_seg])
            .expect("non-overlapping segments");

        assert_eq!(mem.fetch(0x1000), Ok((Instruction::EBreak, 2)));
        // Must not read across the unmapped gap into 0x4000
        assert_eq!(
            mem.fetch(0x1002),
            Err(FetchError::OutOfRange { pc: 0x1002 })
        );
        // Unmapped gap
        assert_eq!(
            mem.fetch(0x2000),
            Err(FetchError::OutOfRange { pc: 0x2000 })
        );
        // Second segment
        assert_eq!(mem.fetch(0x4000), Ok((Instruction::ECall, 4)));
        assert_eq!(
            mem.fetch(0x4004),
            Err(FetchError::OutOfRange { pc: 0x4004 })
        );
    }
}
