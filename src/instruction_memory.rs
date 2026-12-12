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

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Instruction {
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
    pub fn new(instr: u32) -> Self {
        let f7 = f7(instr);
        let f3 = f3(instr);

        // https://book.rvemu.app/instruction-set/01-rv64i.html
        // https://docs.riscv.org/reference/isa/v20260120/unpriv/intro.html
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

    #[allow(unused)]
    pub fn from_bytes(bytes: [u8; 4]) -> Self {
        Self::new(u32::from_le_bytes(bytes))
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
                .map(|&b| u32::from_le_bytes(b))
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
                Instruction::new(raw),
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
            Instruction::new(0x80010093), // addi x1, x2, -2048
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: -2048,
                op: AluOp::Add,
                width: WordSize::Double,
            }
        );

        assert_eq!(
            Instruction::new(0x03f11093), // slli x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 63,
                op: AluOp::Sll,
                width: WordSize::Double,
            }
        );
        assert_eq!(
            Instruction::new(0x03f15093), // srli x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 63,
                op: AluOp::Srl,
                width: WordSize::Double,
            }
        );
        assert_eq!(
            Instruction::new(0x43f15093), // srai x1, x2, 63
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 0x43f,
                op: AluOp::Sra,
                width: WordSize::Double,
            }
        );

        assert_eq!(
            Instruction::new(0x01f1109b), // slliw x1, x2, 31
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 31,
                op: AluOp::Sll,
                width: WordSize::Single,
            }
        );
        assert_eq!(
            Instruction::new(0x01f1509b), // srliw x1, x2, 31
            Instruction::AluIType {
                rd: 1,
                rs1: 2,
                imm: 31,
                op: AluOp::Srl,
                width: WordSize::Single,
            }
        );
        assert_eq!(
            Instruction::new(0x41f1509b), // sraiw x1, x2, 31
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
            (0xfe220823, DataSize::Byte),
            (0xfe221823, DataSize::HalfWord),
            (0xfe223823, DataSize::DoubleWord),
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
            (0xfe208ce3, -8, Condition::Eq),
            (0x00209863, 16, Condition::Ne),
            (0x8020c063, -4096, Condition::Lt),
            (0x7e20dfe3, 4094, Condition::Ge),
            (0xfe20ece3, -8, Condition::Ltu),
            (0x0020f463, 8, Condition::Geu),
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

        assert_eq!(
            Instruction::new(0x800000ef),
            Instruction::Jal {
                rd: 1,
                imm: -1_048_576,
            }
        );
        assert_eq!(
            Instruction::new(0x7ffff0ef),
            Instruction::Jal {
                rd: 1,
                imm: 1_048_574,
            }
        );

        assert_eq!(
            Instruction::new(0xff4100e7),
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
            Instruction::new(0x800000b7),
            Instruction::Lui {
                rd: 1,
                imm: -0x8000_0000,
            }
        );
        assert_eq!(
            Instruction::new(0x12345097),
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
                Instruction::new(raw),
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
                Instruction::new(raw),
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
                Instruction::new(raw),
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
            Instruction::new(0x2031_00c3),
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
            Instruction::new(0x6ac5_9547),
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
            Instruction::new(0x4073_72cb),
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
            Instruction::new(0xbb6a_aa4f),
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
            Instruction::new(0x0052_01d3),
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
            Instruction::new(0x5a05_34d3),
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
            Instruction::new(0x0105_2107),
            Instruction::FpuLoad {
                rd: 2,
                rs1: 10,
                imm: 16,
                width: FloatSize::Single,
            }
        );

        assert_eq!(
            Instruction::new(0xfc00_bf87),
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
            Instruction::new(0x0054_2c27),
            Instruction::FpuStore {
                rs1: 8,
                rs2: 5,
                imm: 24,
                width: FloatSize::Single,
            }
        );

        assert_eq!(
            Instruction::new(0xf8e1_3027),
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
                Instruction::new(raw),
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
                Instruction::new(raw),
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
                Instruction::new(raw),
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
        Instruction::new(0x101322af);
    }

    #[test]
    #[should_panic(expected = "unsupported instruction")]
    fn decode_invalid_amo_funct5_panics() {
        // funct5 = 0x05 is not a valid A-extension instruction
        Instruction::new(0x287322af);
    }

    #[test]
    #[should_panic(expected = "unsupported instruction")]
    fn decode_invalid_amo_width_panics() {
        // funct3 = 0x1 (16-bit) is invalid on opcode 0b0101111
        Instruction::new(0x007312af);
    }
}
