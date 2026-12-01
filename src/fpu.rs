use std::cmp::Ordering;

use crate::{data_memory::DataSize, instruction_memory::FpuOp};

use rustc_apfloat::{
    Float, FloatConvert, Round, Status, StatusAnd,
    ieee::{Double, Single},
};

#[derive(Debug, Default)]
pub struct Fpu {
    registers: [u64; 32],
    fcsr: u32,
}

// TODO: remove, use Round::*
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RoundingMode {
    None,
    Near,
    Zero,
    Down,
    Up,
    Max,
    Dyn,
}

impl RoundingMode {
    pub fn from_bits(bits: u8) -> Self {
        match bits {
            0b000 => Self::Near,
            0b001 => Self::Zero,
            0b010 => Self::Down,
            0b011 => Self::Up,
            0b100 => Self::Max,
            0b111 => Self::Dyn,
            _ => unreachable!("invalid rounding mode: 0b{:b}", bits),
        }
    }

    pub fn to_ulp(self) -> Round {
        match self {
            Self::None | Self::Near => Round::NearestTiesToEven,
            Self::Zero => Round::TowardZero,
            Self::Down => Round::TowardNegative,
            Self::Up => Round::TowardPositive,
            Self::Max => Round::NearestTiesToAway,
            _ => panic!("dynamic rounding mode cannot turn into ULP rounding mode"),
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FpuWidth {
    Single,
    Double,
}

impl From<FpuWidth> for DataSize {
    fn from(value: FpuWidth) -> Self {
        match value {
            FpuWidth::Single => DataSize::Word,
            FpuWidth::Double => DataSize::DoubleWord,
        }
    }
}

fn box_f32(f: f32) -> u64 {
    0xffff_ffff_0000_0000 | (f.to_bits() as u64)
}

fn unbox_f32(raw: u64) -> f32 {
    if raw >> 32 == 0xffff_ffff {
        f32::from_bits(raw as u32)
    } else {
        f32::from_bits(0x7fc0_0000) // quiet NAN pattern
    }
}

fn fpu_min<F>(lhs: u64, rhs: u64) -> (F, Status)
where
    F: Float,
{
    let lhs = F::from_bits(lhs as _);
    let rhs = F::from_bits(rhs as _);

    let status = if lhs.is_signaling() || rhs.is_signaling() {
        Status::INVALID_OP
    } else {
        Status::empty()
    };

    let res = match (lhs.is_nan(), rhs.is_nan()) {
        (true, true) => F::NAN,
        (true, false) => rhs,
        (false, true) => lhs,
        (false, false) => lhs.minimum(rhs),
    };

    (res, status)
}

fn fpu_max<F>(lhs: u64, rhs: u64) -> (F, Status)
where
    F: Float,
{
    let lhs = F::from_bits(lhs as _);
    let rhs = F::from_bits(rhs as _);

    let status = if lhs.is_signaling() || rhs.is_signaling() {
        Status::INVALID_OP
    } else {
        Status::empty()
    };

    let res = match (lhs.is_nan(), rhs.is_nan()) {
        (true, true) => F::NAN,
        (true, false) => rhs,
        (false, true) => lhs,
        (false, false) => lhs.maximum(rhs),
    };

    (res, status)
}

fn fpu_class<F>(operand: u64) -> u64
where
    F: Float,
{
    let operand = F::from_bits(operand as _);

    // Order matters
    if operand.is_nan() {
        if operand.is_signaling() {
            1 << 8 // signaling NaN
        } else {
            1 << 9 // quiet NaN
        }
    } else if operand.is_infinite() {
        if operand.is_negative() {
            1 << 0 // -infinity
        } else {
            1 << 7 // +infinity
        }
    } else if operand.is_zero() {
        if operand.is_negative() {
            1 << 3 // -0.0
        } else {
            1 << 4 // +0.0
        }
    } else if operand.is_negative() {
        if operand.is_normal() {
            1 << 1 // negative normal
        } else {
            1 << 2 // negative subnormal
        }
    } else if operand.is_denormal() {
        1 << 5 // positive subnormal
    } else {
        1 << 6 // positive normal
    }
}

impl Fpu {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn read_raw(&self, reg: u8) -> u64 {
        self.registers[reg as usize]
    }

    #[allow(unused, reason = "might be useful later?")]
    pub fn write_raw(&mut self, reg: u8, value: u64) {
        self.registers[reg as usize] = value;
    }

    fn read_single(&self, reg: u8) -> f32 {
        unbox_f32(self.registers[reg as usize])
    }

    fn write_single(&mut self, reg: u8, value: f32) {
        self.registers[reg as usize] = box_f32(value);
    }

    fn read_double(&self, reg: u8) -> f64 {
        f64::from_bits(self.registers[reg as usize])
    }

    fn write_double(&mut self, reg: u8, value: f64) {
        self.registers[reg as usize] = value.to_bits();
    }

    pub fn read(&self, reg: u8, size: FpuWidth) -> u64 {
        match size {
            FpuWidth::Single => self.read_single(reg).to_bits() as _,
            FpuWidth::Double => self.read_double(reg).to_bits(),
        }
    }

    pub fn write(&mut self, reg: u8, value: u64, size: FpuWidth) {
        match size {
            FpuWidth::Single => self.write_single(reg, f32::from_bits(value as _)),
            FpuWidth::Double => self.write_double(reg, f64::from_bits(value)),
        }
    }

    pub fn resolve_rounding(&self, mode: RoundingMode) -> RoundingMode {
        match mode {
            RoundingMode::Dyn => RoundingMode::from_bits(((self.fcsr >> 5) & 0b111) as _),
            concrete => concrete,
        }
    }

    pub fn read_csr(&self, csr: u16) -> Option<u64> {
        match csr {
            0x001 => Some(u64::from(self.fcsr & 0b11111)), // flags
            0x002 => Some(u64::from((self.fcsr >> 5) & 0b111)), // rounding mode
            0x003 => Some(u64::from(self.fcsr & 0b1111_1111)), // round mode + flags

            _ => None,
        }
    }

    pub fn write_csr(&mut self, csr: u16, value: u64) -> bool {
        let value = value as u32;

        match csr {
            0x001 => {
                self.fcsr &= !0b1111_1;
                self.fcsr |= value & 0b1111_1;

                true
            }
            0x002 => {
                self.fcsr &= !0b1110_0000;
                self.fcsr |= (value & 0b111) << 5;

                true
            }
            0x003 => {
                self.fcsr = value & 0b1111_1111;

                true
            }
            _ => false,
        }
    }

    pub fn accumulate_flags(&mut self, status: Status) {
        let mut flags = 0u32;
        if status.contains(Status::INVALID_OP) {
            flags |= 1 << 4;
        }
        if status.contains(Status::DIV_BY_ZERO) {
            flags |= 1 << 3;
        }
        if status.contains(Status::OVERFLOW) {
            flags |= 1 << 2;
        }
        if status.contains(Status::UNDERFLOW) {
            flags |= 1 << 1;
        }
        if status.contains(Status::INEXACT) {
            flags |= 1 << 0;
        }

        self.fcsr |= flags;
    }

    pub fn fpu(
        &mut self,
        lhs: u64,
        rhs: u64,
        fuse: Option<u64>,
        rounding_mode: RoundingMode,
        op: FpuOp,
        width: FpuWidth,
    ) -> u64 {
        use FpuOp as Op;

        let rounding = self.resolve_rounding(rounding_mode).to_ulp();

        match (op, width) {
            (Op::FusedAdd, FpuWidth::Single) => {
                let a = Single::from_bits(lhs as _);
                let b = Single::from_bits(rhs as _);
                let c = Single::from_bits(fuse.unwrap() as _);

                let StatusAnd { status, value } = a.mul_add_r(b, c, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FusedAdd, FpuWidth::Double) => {
                let a = Double::from_bits(lhs as _);
                let b = Double::from_bits(rhs as _);
                let c = Double::from_bits(fuse.unwrap() as _);

                let StatusAnd { status, value } = a.mul_add_r(b, c, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FusedSub, FpuWidth::Single) => {
                let a = Single::from_bits(lhs as _);
                let b = Single::from_bits(rhs as _);
                let c = Single::from_bits(fuse.unwrap() as _);

                let StatusAnd { status, value } = a.mul_add_r(b, -c, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FusedSub, FpuWidth::Double) => {
                let a = Double::from_bits(lhs as _);
                let b = Double::from_bits(rhs as _);
                let c = Double::from_bits(fuse.unwrap() as _);

                let StatusAnd { status, value } = a.mul_add_r(b, -c, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FusedNegateSub, FpuWidth::Single) => {
                let a = Single::from_bits(lhs as _);
                let b = Single::from_bits(rhs as _);
                let c = Single::from_bits(fuse.unwrap() as _);

                let StatusAnd { status, value } = (-a).mul_add_r(b, -c, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FusedNegateSub, FpuWidth::Double) => {
                let a = Double::from_bits(lhs as _);
                let b = Double::from_bits(rhs as _);
                let c = Double::from_bits(fuse.unwrap() as _);

                let StatusAnd { status, value } = (-a).mul_add_r(b, -c, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FusedNegateAdd, FpuWidth::Single) => {
                let a = Single::from_bits(lhs as _);
                let b = Single::from_bits(rhs as _);
                let c = Single::from_bits(fuse.unwrap() as _);

                let StatusAnd { status, value } = (-a).mul_add_r(b, c, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FusedNegateAdd, FpuWidth::Double) => {
                let a = Double::from_bits(lhs as _);
                let b = Double::from_bits(rhs as _);
                let c = Double::from_bits(fuse.unwrap() as _);

                let StatusAnd { status, value } = (-a).mul_add_r(b, c, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Add, FpuWidth::Single) => {
                let lhs = Single::from_bits(lhs as _);
                let rhs = Single::from_bits(rhs as _);

                let StatusAnd { status, value } = lhs.add_r(rhs, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Add, FpuWidth::Double) => {
                let lhs = Double::from_bits(lhs as _);
                let rhs = Double::from_bits(rhs as _);

                let StatusAnd { status, value } = lhs.add_r(rhs, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Sub, FpuWidth::Single) => {
                let lhs = Single::from_bits(lhs as _);
                let rhs = Single::from_bits(rhs as _);

                let StatusAnd { status, value } = lhs.sub_r(rhs, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Sub, FpuWidth::Double) => {
                let lhs = Double::from_bits(lhs as _);
                let rhs = Double::from_bits(rhs as _);

                let StatusAnd { status, value } = lhs.sub_r(rhs, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Mul, FpuWidth::Single) => {
                let lhs = Single::from_bits(lhs as _);
                let rhs = Single::from_bits(rhs as _);

                let StatusAnd { status, value } = lhs.mul_r(rhs, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Mul, FpuWidth::Double) => {
                let lhs = Double::from_bits(lhs as _);
                let rhs = Double::from_bits(rhs as _);

                let StatusAnd { status, value } = lhs.mul_r(rhs, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Div, FpuWidth::Single) => {
                let lhs = Single::from_bits(lhs as _);
                let rhs = Single::from_bits(rhs as _);

                let StatusAnd { status, value } = lhs.div_r(rhs, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Div, FpuWidth::Double) => {
                let lhs = Double::from_bits(lhs as _);
                let rhs = Double::from_bits(rhs as _);

                let StatusAnd { status, value } = lhs.div_r(rhs, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Sqrt, FpuWidth::Single) => {
                let (StatusAnd { status, value }, _) =
                    ieee_apsqrt::sqrt_accurate(lhs as u32, rounding);
                self.accumulate_flags(status);

                value as _
            }
            (Op::Sqrt, FpuWidth::Double) => {
                let (StatusAnd { status, value }, _) = ieee_apsqrt::sqrt_accurate(lhs, rounding);
                self.accumulate_flags(status);

                value
            }
            (Op::SignInjection, FpuWidth::Single) => {
                let lhs = lhs & 0x7fff_ffff;
                let rhs = rhs & 0x8000_0000;

                lhs | rhs
            }
            (Op::SignInjection, FpuWidth::Double) => {
                let lhs = lhs & 0x7fff_ffff_ffff_ffff;
                let rhs = rhs & 0x8000_0000_0000_0000;

                lhs | rhs
            }
            (Op::NegateSignInjection, FpuWidth::Single) => {
                let lhs = lhs & 0x7fff_ffff;
                let rhs = !rhs & 0x8000_0000;

                lhs | rhs
            }
            (Op::NegateSignInjection, FpuWidth::Double) => {
                let lhs = lhs & 0x7fff_ffff_ffff_ffff;
                let rhs = !rhs & 0x8000_0000_0000_0000;

                lhs | rhs
            }
            (Op::XorSignInjection, FpuWidth::Single) => {
                let sign = lhs & 0x7fff_ffff;
                let rest = (lhs ^ rhs) & 0x8000_0000;

                sign | rest
            }
            (Op::XorSignInjection, FpuWidth::Double) => {
                let sign = lhs & 0x7fff_ffff_ffff_ffff;
                let rest = (lhs ^ rhs) & 0x8000_0000_0000_0000;

                sign | rest
            }
            (Op::Min, FpuWidth::Single) => {
                let (value, status) = fpu_min::<Single>(lhs, rhs);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Min, FpuWidth::Double) => {
                let (value, status) = fpu_min::<Double>(lhs, rhs);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Max, FpuWidth::Single) => {
                let (value, status) = fpu_max::<Single>(lhs, rhs);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::Max, FpuWidth::Double) => {
                let (value, status) = fpu_max::<Double>(lhs, rhs);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::ConvertFloat, FpuWidth::Single) => {
                let operand = Double::from_bits(lhs as _);

                let StatusAnd { status, value }: StatusAnd<Single> =
                    operand.convert_r(rounding, &mut false);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::ConvertFloat, FpuWidth::Double) => {
                let operand = Single::from_bits(lhs as _);

                let StatusAnd { status, value }: StatusAnd<Double> =
                    operand.convert_r(rounding, &mut false);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FromSignedWord, FpuWidth::Single) => {
                let StatusAnd { status, value } = Single::from_i128_r(lhs as i32 as _, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FromSignedWord, FpuWidth::Double) => {
                let StatusAnd { status, value } = Double::from_i128_r(lhs as i32 as _, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FromUnsignedWord, FpuWidth::Single) => {
                let StatusAnd { status, value } = Single::from_u128_r(lhs as u32 as _, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FromUnsignedWord, FpuWidth::Double) => {
                let StatusAnd { status, value } = Double::from_u128_r(lhs as u32 as _, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FromSignedDoubleWord, FpuWidth::Single) => {
                let StatusAnd { status, value } = Single::from_i128_r(lhs as i64 as _, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FromSignedDoubleWord, FpuWidth::Double) => {
                let StatusAnd { status, value } = Double::from_i128_r(lhs as i64 as _, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FromUnsignedDoubleWord, FpuWidth::Single) => {
                let StatusAnd { status, value } = Single::from_u128_r(lhs as _, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::FromUnsignedDoubleWord, FpuWidth::Double) => {
                let StatusAnd { status, value } = Double::from_i128_r(lhs as _, rounding);
                self.accumulate_flags(status);

                value.to_bits() as _
            }
            (Op::ToSignedWord, FpuWidth::Single) => {
                let operand = Single::from_bits(lhs as _);

                if operand.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    i32::MAX as i64 as _
                } else {
                    let StatusAnd { status, value } = operand.to_i128_r(32, rounding, &mut false);
                    self.accumulate_flags(status);

                    value as u32 as i32 as i64 as _
                }
            }
            (Op::ToSignedWord, FpuWidth::Double) => {
                let operand = Double::from_bits(lhs as _);

                if operand.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    i32::MAX as i64 as _
                } else {
                    let StatusAnd { status, value } = operand.to_i128_r(32, rounding, &mut false);
                    self.accumulate_flags(status);

                    value as u32 as i32 as i64 as _
                }
            }
            (Op::ToUnsignedWord, FpuWidth::Single) => {
                let operand = Single::from_bits(lhs as _);

                if operand.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    u64::MAX
                } else {
                    let StatusAnd { status, value } = operand.to_u128_r(32, rounding, &mut false);
                    self.accumulate_flags(status);

                    value as u32 as i32 as i64 as _
                }
            }
            (Op::ToUnsignedWord, FpuWidth::Double) => {
                let operand = Double::from_bits(lhs as _);

                if operand.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    u64::MAX
                } else {
                    let StatusAnd { status, value } = operand.to_u128_r(32, rounding, &mut false);
                    self.accumulate_flags(status);

                    value as u32 as i32 as i64 as _
                }
            }
            (Op::ToSignedDoubleWord, FpuWidth::Single) => {
                let operand = Single::from_bits(lhs as _);

                if operand.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    i64::MAX.cast_unsigned()
                } else {
                    let StatusAnd { status, value } = operand.to_i128_r(64, rounding, &mut false);
                    self.accumulate_flags(status);

                    value as i64 as _
                }
            }
            (Op::ToSignedDoubleWord, FpuWidth::Double) => {
                let operand = Double::from_bits(lhs as _);

                if operand.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    i64::MAX.cast_unsigned()
                } else {
                    let StatusAnd { status, value } = operand.to_i128_r(64, rounding, &mut false);
                    self.accumulate_flags(status);

                    value as i64 as _
                }
            }
            (Op::ToUnsignedDoubleWord, FpuWidth::Single) => {
                let operand = Single::from_bits(lhs as _);

                if operand.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    u64::MAX
                } else {
                    let StatusAnd { status, value } = operand.to_u128_r(64, rounding, &mut false);
                    self.accumulate_flags(status);

                    value as _
                }
            }
            (Op::ToUnsignedDoubleWord, FpuWidth::Double) => {
                let operand = Double::from_bits(lhs as _);

                if operand.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    u64::MAX
                } else {
                    let StatusAnd { status, value } = operand.to_u128_r(64, rounding, &mut false);
                    self.accumulate_flags(status);

                    value as _
                }
            }
            (Op::Equal, FpuWidth::Single) => {
                let lhs = Single::from_bits(lhs as _);
                let rhs = Single::from_bits(rhs as _);

                if lhs.is_nan() || rhs.is_nan() {
                    if lhs.is_signaling() || rhs.is_signaling() {
                        self.accumulate_flags(Status::INVALID_OP);
                    }

                    0
                } else {
                    match lhs.partial_cmp(&rhs) {
                        Some(Ordering::Equal) => 1,
                        _ => 0,
                    }
                }
            }
            (Op::Equal, FpuWidth::Double) => {
                let lhs = Double::from_bits(lhs as _);
                let rhs = Double::from_bits(rhs as _);

                if lhs.is_nan() || rhs.is_nan() {
                    if lhs.is_signaling() || rhs.is_signaling() {
                        self.accumulate_flags(Status::INVALID_OP);
                    }

                    0
                } else {
                    match lhs.partial_cmp(&rhs) {
                        Some(Ordering::Equal) => 1,
                        _ => 0,
                    }
                }
            }
            (Op::LessThan, FpuWidth::Single) => {
                let lhs = Single::from_bits(lhs as _);
                let rhs = Single::from_bits(rhs as _);

                if lhs.is_nan() || rhs.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    0
                } else {
                    match lhs.partial_cmp(&rhs) {
                        Some(Ordering::Less) => 1,
                        _ => 0,
                    }
                }
            }
            (Op::LessThan, FpuWidth::Double) => {
                let lhs = Double::from_bits(lhs as _);
                let rhs = Double::from_bits(rhs as _);

                if lhs.is_nan() || rhs.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    0
                } else {
                    match lhs.partial_cmp(&rhs) {
                        Some(Ordering::Less) => 1,
                        _ => 0,
                    }
                }
            }
            (Op::LessThanEqual, FpuWidth::Single) => {
                let lhs = Single::from_bits(lhs as _);
                let rhs = Single::from_bits(rhs as _);

                if lhs.is_nan() || rhs.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    0
                } else {
                    match lhs.partial_cmp(&rhs) {
                        Some(Ordering::Less | Ordering::Equal) => 1,
                        _ => 0,
                    }
                }
            }
            (Op::LessThanEqual, FpuWidth::Double) => {
                let lhs = Double::from_bits(lhs as _);
                let rhs = Double::from_bits(rhs as _);

                if lhs.is_nan() || rhs.is_nan() {
                    self.accumulate_flags(Status::INVALID_OP);

                    0
                } else {
                    match lhs.partial_cmp(&rhs) {
                        Some(Ordering::Less | Ordering::Equal) => 1,
                        _ => 0,
                    }
                }
            }
            (Op::MoveFloatToInt, FpuWidth::Single) => lhs as u32 as i32 as i64 as _,
            (Op::MoveFloatToInt, FpuWidth::Double) => lhs,
            (Op::MoveIntToFloat, FpuWidth::Single) => 0xffff_ffff_0000_0000 | (lhs & 0xffff_ffff),
            (Op::MoveIntToFloat, FpuWidth::Double) => lhs,
            (Op::Class, FpuWidth::Single) => fpu_class::<Single>(lhs),
            (Op::Class, FpuWidth::Double) => fpu_class::<Double>(lhs),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    const FFLAGS_CSR: u16 = 0x001;
    const FRM_CSR: u16 = 0x002;
    const FCSR_CSR: u16 = 0x003;

    const NV: u64 = 1 << 4;
    const DZ: u64 = 1 << 3;
    const NX: u64 = 1 << 0;

    fn clear_flags(fpu: &mut Fpu) {
        fpu.write_csr(FFLAGS_CSR, 0);
    }

    #[test]
    fn nan_boxing_and_unboxing() {
        let mut fpu = Fpu::new();

        // Writing a single-precision float NaN-boxes the upper 32 bits
        let one_bits = 1.0f32.to_bits() as u64;
        fpu.write(1, one_bits, FpuWidth::Single);
        assert_eq!(fpu.read_raw(1), 0xffff_ffff_3f80_0000);
        assert_eq!(fpu.read(1, FpuWidth::Single), one_bits);

        // Improperly boxed upper bits must unbox to canonical qNaN (0x7fc0_0000)
        fpu.write_raw(2, 0x0000_0000_3f80_0000);
        assert_eq!(fpu.read(2, FpuWidth::Single), 0x7fc0_0000);

        // read_raw bypasses unboxing (used by FSW and FMV.X.W)
        assert_eq!(fpu.read_raw(2), 0x0000_0000_3f80_0000);
    }

    #[test]
    fn csr_fflags_frm_fcsr_aliasing() {
        let mut fpu = Fpu::new();

        // Write fcsr = frm (0b010 = Down) << 5 | fflags (0b10101 = NV | OF | NX)
        assert!(fpu.write_csr(FCSR_CSR, (0b010 << 5) | 0b10101));
        assert_eq!(fpu.read_csr(FRM_CSR), Some(0b010));
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0b10101));
        assert_eq!(fpu.read_csr(FCSR_CSR), Some((0b010 << 5) | 0b10101));

        // Updating fflags preserves frm
        assert!(fpu.write_csr(FFLAGS_CSR, 0b00011));
        assert_eq!(fpu.read_csr(FRM_CSR), Some(0b010));
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0b00011));

        // Updating frm preserves fflags
        assert!(fpu.write_csr(FRM_CSR, 0b100));
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0b00011));
        assert_eq!(fpu.read_csr(FCSR_CSR), Some((0b100 << 5) | 0b00011));
    }

    #[test]
    fn basic_arithmetic_and_flags() {
        let mut fpu = Fpu::new();

        // 1.0 + 2.0 = 3.0 (exact)
        let res = fpu.fpu(
            1.0f64.to_bits(),
            2.0f64.to_bits(),
            None,
            RoundingMode::Near,
            FpuOp::Add,
            FpuWidth::Double,
        );
        assert_eq!(f64::from_bits(res), 3.0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // 1.0 / 0.0 = +inf, sets DZ
        let res = fpu.fpu(
            1.0f32.to_bits() as u64,
            0.0f32.to_bits() as u64,
            None,
            RoundingMode::Near,
            FpuOp::Div,
            FpuWidth::Single,
        );
        assert_eq!(f32::from_bits(res as u32), f32::INFINITY);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(DZ));
        clear_flags(&mut fpu);

        // 0.0 / 0.0 = qNaN, sets NV
        let res = fpu.fpu(
            0.0f64.to_bits(),
            0.0f64.to_bits(),
            None,
            RoundingMode::Near,
            FpuOp::Div,
            FpuWidth::Double,
        );
        assert_eq!(res, 0x7ff8_0000_0000_0000);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // 1.0 / 3.0 sets NX
        let _ = fpu.fpu(
            1.0f32.to_bits() as u64,
            3.0f32.to_bits() as u64,
            None,
            RoundingMode::Near,
            FpuOp::Div,
            FpuWidth::Single,
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NX));
    }

    #[test]
    fn fma_variants() {
        let mut fpu = Fpu::new();
        let a = 2.0f64.to_bits();
        let b = 3.0f64.to_bits();
        let c = 5.0f64.to_bits();

        // FMADD: (a * b) + c = 11.0
        let res = fpu.fpu(
            a,
            b,
            Some(c),
            RoundingMode::Near,
            FpuOp::FusedAdd,
            FpuWidth::Double,
        );
        assert_eq!(f64::from_bits(res), 11.0);

        // FMSUB: (a * b) - c = 1.0
        let res = fpu.fpu(
            a,
            b,
            Some(c),
            RoundingMode::Near,
            FpuOp::FusedSub,
            FpuWidth::Double,
        );
        assert_eq!(f64::from_bits(res), 1.0);

        // FNMSUB: -(a * b) + c = -1.0 (FusedNegateAdd)
        let res = fpu.fpu(
            a,
            b,
            Some(c),
            RoundingMode::Near,
            FpuOp::FusedNegateAdd,
            FpuWidth::Double,
        );
        assert_eq!(f64::from_bits(res), -1.0);

        // FNMADD: -(a * b) - c = -11.0 (FusedNegateSub)
        let res = fpu.fpu(
            a,
            b,
            Some(c),
            RoundingMode::Near,
            FpuOp::FusedNegateSub,
            FpuWidth::Double,
        );
        assert_eq!(f64::from_bits(res), -11.0);
    }

    #[test]
    fn sqrt() {
        let mut fpu = Fpu::new();

        // sqrt(9.0) = 3.0 (exact)
        let res = fpu.fpu(
            9.0f64.to_bits(),
            0,
            None,
            RoundingMode::Near,
            FpuOp::Sqrt,
            FpuWidth::Double,
        );
        assert_eq!(f64::from_bits(res), 3.0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // sqrt(-0.0) = -0.0 (no flags)
        let res = fpu.fpu(
            (-0.0f32).to_bits() as u64,
            0,
            None,
            RoundingMode::Near,
            FpuOp::Sqrt,
            FpuWidth::Single,
        );
        assert_eq!(res as u32, (-0.0f32).to_bits());
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // sqrt(-1.0) = qNaN + NV
        let res = fpu.fpu(
            (-1.0f32).to_bits() as u64,
            0,
            None,
            RoundingMode::Near,
            FpuOp::Sqrt,
            FpuWidth::Single,
        );
        assert_eq!(res as u32, 0x7fc0_0000);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
    }

    #[test]
    fn sign_injection() {
        let mut fpu = Fpu::new();
        let pos = 4.5f32.to_bits() as u64;
        let neg = (-2.0f32).to_bits() as u64;

        // FSGNJ.S: magnitude of pos, sign of neg -> -4.5
        let res = fpu.fpu(
            pos,
            neg,
            None,
            RoundingMode::None,
            FpuOp::SignInjection,
            FpuWidth::Single,
        );
        assert_eq!(f32::from_bits(res as u32), -4.5);

        // FSGNJN.S: magnitude of pos, negated sign of neg -> +4.5
        let res = fpu.fpu(
            pos,
            neg,
            None,
            RoundingMode::None,
            FpuOp::NegateSignInjection,
            FpuWidth::Single,
        );
        assert_eq!(f32::from_bits(res as u32), 4.5);

        // FSGNJX.S: sign = sign(neg) ^ sign(neg) = + -> +2.0
        let res = fpu.fpu(
            neg,
            neg,
            None,
            RoundingMode::None,
            FpuOp::XorSignInjection,
            FpuWidth::Single,
        );
        assert_eq!(f32::from_bits(res as u32), 2.0);
    }

    #[test]
    fn min_max_signed_zeros_and_nans() {
        let mut fpu = Fpu::new();
        let pos_zero = 0.0f64.to_bits();
        let neg_zero = (-0.0f64).to_bits();
        let qnan = 0x7ff8_0000_0000_0000u64;
        let snan = 0x7ff0_0000_0000_0001u64;

        // FMIN(-0.0, +0.0) = -0.0
        let res = fpu.fpu(
            neg_zero,
            pos_zero,
            None,
            RoundingMode::None,
            FpuOp::Min,
            FpuWidth::Double,
        );
        assert_eq!(res, neg_zero);

        // FMAX(-0.0, +0.0) = +0.0
        let res = fpu.fpu(
            neg_zero,
            pos_zero,
            None,
            RoundingMode::None,
            FpuOp::Max,
            FpuWidth::Double,
        );
        assert_eq!(res, pos_zero);

        // FMIN(2.0, qNaN) = 2.0 (no NV flag)
        let two = 2.0f64.to_bits();
        let res = fpu.fpu(
            two,
            qnan,
            None,
            RoundingMode::None,
            FpuOp::Min,
            FpuWidth::Double,
        );
        assert_eq!(res, two);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // FMIN(2.0, sNaN) = 2.0 (sets NV flag)
        let res = fpu.fpu(
            two,
            snan,
            None,
            RoundingMode::None,
            FpuOp::Min,
            FpuWidth::Double,
        );
        assert_eq!(res, two);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
    }

    #[test]
    fn comparisons_quiet_vs_signaling_nan() {
        let mut fpu = Fpu::new();
        let one = 1.0f32.to_bits() as u64;
        let qnan = 0x7fc0_0000u64;
        let snan = 0x7f80_0001u64;

        // FEQ with qNaN -> 0, NO NV flag
        let res = fpu.fpu(
            one,
            qnan,
            None,
            RoundingMode::None,
            FpuOp::Equal,
            FpuWidth::Single,
        );
        assert_eq!(res, 0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // FEQ with sNaN -> 0, SETS NV flag
        let res = fpu.fpu(
            one,
            snan,
            None,
            RoundingMode::None,
            FpuOp::Equal,
            FpuWidth::Single,
        );
        assert_eq!(res, 0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // FLT with qNaN -> 0, SETS NV flag
        let res = fpu.fpu(
            one,
            qnan,
            None,
            RoundingMode::None,
            FpuOp::LessThan,
            FpuWidth::Single,
        );
        assert_eq!(res, 0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // FLE(-0.0, +0.0) -> 1, no flags
        let res = fpu.fpu(
            (-0.0f32).to_bits() as u64,
            0.0f32.to_bits() as u64,
            None,
            RoundingMode::None,
            FpuOp::LessThanEqual,
            FpuWidth::Single,
        );
        assert_eq!(res, 1);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));
    }

    #[test]
    fn conversions_and_rv64_sign_extension() {
        let mut fpu = Fpu::new();

        // FCVT.S.D: f64(1.5) -> f32(1.5)
        let res = fpu.fpu(
            1.5f64.to_bits(),
            0,
            None,
            RoundingMode::Near,
            FpuOp::ConvertFloat,
            FpuWidth::Single,
        );
        assert_eq!(f32::from_bits(res as u32), 1.5);

        // FCVT.D.S: f32(-2.25) -> f64(-2.25)
        let res = fpu.fpu(
            (-2.25f32).to_bits() as u64,
            0,
            None,
            RoundingMode::Near,
            FpuOp::ConvertFloat,
            FpuWidth::Double,
        );
        assert_eq!(f64::from_bits(res), -2.25);

        // FCVT.WU.D: 3_000_000_000.0 -> 0xffff_ffff_b2d0_5e00 (bit 31 sign-extended!)
        let res = fpu.fpu(
            3_000_000_000.0f64.to_bits(),
            0,
            None,
            RoundingMode::Zero,
            FpuOp::ToUnsignedWord,
            FpuWidth::Double,
        );
        assert_eq!(res, 0xffff_ffff_b2d0_5e00);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // FCVT.W.S(NaN) -> i32::MAX (0x0000_0000_7fff_ffff) + NV
        let res = fpu.fpu(
            0x7fc0_0000,
            0,
            None,
            RoundingMode::Zero,
            FpuOp::ToSignedWord,
            FpuWidth::Single,
        );
        assert_eq!(res, 0x0000_0000_7fff_ffff);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // FCVT.L.D(NaN) -> i64::MAX + NV
        let res = fpu.fpu(
            0x7ff8_0000_0000_0000,
            0,
            None,
            RoundingMode::Zero,
            FpuOp::ToSignedDoubleWord,
            FpuWidth::Double,
        );
        assert_eq!(res, i64::MAX as u64);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
    }

    #[test]
    fn moves() {
        let mut fpu = Fpu::new();

        // FMV.X.W sign-extends bit 31 and ignores upper 32 bits
        let neg_one_f32 = (-1.0f32).to_bits() as u64; // 0xbf80_0000 (bit 31 = 1)
        let res = fpu.fpu(
            neg_one_f32,
            0,
            None,
            RoundingMode::None,
            FpuOp::MoveFloatToInt,
            FpuWidth::Single,
        );
        assert_eq!(res, 0xffff_ffff_bf80_0000);

        // FMV.W.X NaN-boxes lower 32 bits
        let res = fpu.fpu(
            0x1234_5678_3f80_0000,
            0,
            None,
            RoundingMode::None,
            FpuOp::MoveIntToFloat,
            FpuWidth::Single,
        );
        assert_eq!(res, 0xffff_ffff_3f80_0000);
    }

    #[test]
    fn fclass_all_10_categories() {
        let mut fpu = Fpu::new();

        let cases = [
            (f32::NEG_INFINITY.to_bits(), 1 << 0), // -inf
            ((-1.0f32).to_bits(), 1 << 1),         // -normal
            (0x8000_0001, 1 << 2),                 // -subnormal
            ((-0.0f32).to_bits(), 1 << 3),         // -0.0
            (0.0f32.to_bits(), 1 << 4),            // +0.0
            (0x0000_0001, 1 << 5),                 // +subnormal
            (1.0f32.to_bits(), 1 << 6),            // +normal
            (f32::INFINITY.to_bits(), 1 << 7),     // +inf
            (0x7f80_0001, 1 << 8),                 // sNaN
            (0x7fc0_0000, 1 << 9),                 // qNaN
        ];

        for (bits, expected) in cases {
            let res = fpu.fpu(
                bits as u64,
                0,
                None,
                RoundingMode::None,
                FpuOp::Class,
                FpuWidth::Single,
            );
            assert_eq!(res, expected, "failed for bits 0x{bits:08x}");
        }
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));
    }
}
