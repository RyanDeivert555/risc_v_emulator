use crate::{
    data_memory::DataSize,
    instruction_memory::{
        FpuArithmeticOp, FpuCompare, FromIntOp, FusedOp, SignInjectionOp, ToIntOp,
    },
};

use std::cmp::Ordering;

use rustc_apfloat::{
    Float, FloatConvert, Round, Status, StatusAnd,
    ieee::{Double, Single},
};

#[derive(Debug, Default)]
pub struct Fpu {
    registers: [u64; 32],
    fcsr: u32,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RoundingMode {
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
            _ => panic!("invalid rounding mode: 0b{:b}", bits),
        }
    }

    pub fn from_csr_bits(bits: u8) -> Option<Self> {
        match bits {
            0b000 => Some(Self::Near),
            0b001 => Some(Self::Zero),
            0b010 => Some(Self::Down),
            0b011 => Some(Self::Up),
            0b100 => Some(Self::Max),
            _ => None,
        }
    }

    pub fn to_ulp(self) -> Round {
        match self {
            Self::Near => Round::NearestTiesToEven,
            Self::Zero => Round::TowardZero,
            Self::Down => Round::TowardNegative,
            Self::Up => Round::TowardPositive,
            Self::Max => Round::NearestTiesToAway,
            Self::Dyn => panic!("dynamic rounding mode cannot turn into ULP rounding mode"),
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FloatSize {
    Single,
    Double,
}

impl From<FloatSize> for DataSize {
    fn from(value: FloatSize) -> Self {
        match value {
            FloatSize::Single => DataSize::Word,
            FloatSize::Double => DataSize::DoubleWord,
        }
    }
}

fn box_f32(bits: u32) -> u64 {
    0xffff_ffff_0000_0000 | u64::from(bits)
}

fn unbox_f32(raw: u64) -> u64 {
    if raw >> 32 == 0xffff_ffff {
        raw & 0xffff_ffff
    } else {
        0x7fc0_0000 // canonical single-precision qNaN
    }
}

fn canonical_bits<F>(value: F) -> u64
where
    F: Float,
{
    let value = if value.is_nan() { F::NAN } else { value };

    value.to_bits() as _
}

fn fpu_fused<F>(a: u64, b: u64, c: u64, rm: Round, op: FusedOp) -> (u64, Status)
where
    F: Float,
{
    let a = F::from_bits(a as _);
    let b = F::from_bits(b as _);
    let c = F::from_bits(c as _);

    let StatusAnd { mut status, value } = match op {
        FusedOp::Add => a.mul_add_r(b, c, rm),
        FusedOp::Sub => a.mul_add_r(b, -c, rm),
        FusedOp::NegateSub => (-a).mul_add_r(b, c, rm),
        FusedOp::NegateAdd => (-a).mul_add_r(b, -c, rm),
    };

    if (a.is_infinite() && b.is_zero()) || (a.is_zero() && b.is_infinite()) {
        status |= Status::INVALID_OP;
    }

    (canonical_bits(value), status)
}

fn fpu_arithmetic<F>(lhs: u64, rhs: u64, rm: Round, op: FpuArithmeticOp) -> (u64, Status)
where
    F: Float,
{
    let lhs = F::from_bits(lhs as _);
    let rhs = F::from_bits(rhs as _);

    let StatusAnd { status, value } = match op {
        FpuArithmeticOp::Add => lhs.add_r(rhs, rm),
        FpuArithmeticOp::Sub => lhs.sub_r(rhs, rm),
        FpuArithmeticOp::Mul => lhs.mul_r(rhs, rm),
        FpuArithmeticOp::Div => lhs.div_r(rhs, rm),
    };

    (canonical_bits(value), status)
}

fn fpu_minmax<F>(lhs: u64, rhs: u64, select: impl FnOnce(F, F) -> F) -> (u64, Status)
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
        (false, false) => select(lhs, rhs),
    };

    (res.to_bits() as _, status)
}

fn fpu_convert<Src, Dst>(operand: u64, rm: Round) -> (u64, Status)
where
    Src: Float + FloatConvert<Dst>,
    Dst: Float,
{
    let operand = Src::from_bits(operand as _);
    let StatusAnd { status, value }: StatusAnd<Dst> = operand.convert_r(rm, &mut false);

    (canonical_bits(value), status)
}

fn fpu_float_from_int<F>(operand: u64, rm: Round, op: FromIntOp) -> (u64, Status)
where
    F: Float,
{
    let StatusAnd { status, value } = match op {
        FromIntOp::Signed => F::from_i128_r(i128::from(operand as i32), rm),
        FromIntOp::Unsigned => F::from_u128_r(u128::from(operand as u32), rm),
        FromIntOp::SignedDouble => F::from_i128_r(i128::from(operand as i64), rm),
        FromIntOp::UnsignedDouble => F::from_u128_r(u128::from(operand), rm),
    };

    (value.to_bits() as u64, status)
}

fn fpu_float_to_int<F>(operand: u64, rm: Round, op: ToIntOp) -> (u64, Status)
where
    F: Float,
{
    let operand = F::from_bits(operand as _);

    if operand.is_nan() {
        let out = match op {
            ToIntOp::Signed => i32::MAX as i64 as u64,
            ToIntOp::SignedDouble => i64::MAX.cast_unsigned(),
            ToIntOp::Unsigned | ToIntOp::UnsignedDouble => u64::MAX,
        };

        return (out, Status::INVALID_OP);
    }

    let (out, status) = match op {
        ToIntOp::Signed => {
            let StatusAnd { status, value } = operand.to_i128_r(32, rm, &mut false);

            (value as u32 as i32 as i64 as u64, status)
        }
        ToIntOp::Unsigned => {
            // 33-bit signed range [-2^32, 2^32 - 1] so negative fractions rounding to 0 raise NX rather than NV
            let StatusAnd { status, value } = operand.to_i128_r(33, rm, &mut false);

            if value < 0 {
                (0, Status::INVALID_OP)
            } else {
                (value as u32 as i32 as i64 as u64, status)
            }
        }
        ToIntOp::SignedDouble => {
            let StatusAnd { status, value } = operand.to_i128_r(64, rm, &mut false);

            (value as i64 as u64, status)
        }
        ToIntOp::UnsignedDouble => {
            // 65-bit signed range [-2^64, 2^64 - 1]
            let StatusAnd { status, value } = operand.to_i128_r(65, rm, &mut false);

            if value < 0 {
                (0, Status::INVALID_OP)
            } else {
                (value as u64, status)
            }
        }
    };

    // Out-of-range conversions raise only NV, never NX
    let status = if status.contains(Status::INVALID_OP) {
        Status::INVALID_OP
    } else {
        status
    };

    (out, status)
}

fn fpu_compare<F>(lhs: u64, rhs: u64, op: FpuCompare) -> (u64, Status)
where
    F: Float,
{
    let lhs = F::from_bits(lhs as _);
    let rhs = F::from_bits(rhs as _);

    if lhs.is_nan() || rhs.is_nan() {
        let signaling = match op {
            FpuCompare::Equal => lhs.is_signaling() || rhs.is_signaling(),
            FpuCompare::LessThan | FpuCompare::LessThanOrEqual => true,
        };
        let status = if signaling {
            Status::INVALID_OP
        } else {
            Status::empty()
        };

        return (0, status);
    }

    let matched = matches!(
        (op, lhs.partial_cmp(&rhs)),
        (FpuCompare::Equal, Some(Ordering::Equal))
            | (FpuCompare::LessThan, Some(Ordering::Less))
            | (
                FpuCompare::LessThanOrEqual,
                Some(Ordering::Less | Ordering::Equal)
            )
    );

    (u64::from(matched), Status::empty())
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

    pub fn read(&self, reg: u8, size: FloatSize) -> u64 {
        let raw = self.registers[reg as usize];

        match size {
            FloatSize::Single => unbox_f32(raw),
            FloatSize::Double => raw,
        }
    }

    pub fn write(&mut self, reg: u8, value: u64, size: FloatSize) {
        self.registers[reg as usize] = match size {
            FloatSize::Single => box_f32(value as u32),
            FloatSize::Double => value,
        }
    }

    pub fn resolve_rounding(&self, mode: RoundingMode) -> Option<RoundingMode> {
        match mode {
            RoundingMode::Dyn => RoundingMode::from_csr_bits(((self.fcsr >> 5) & 0b111) as _),
            concrete => Some(concrete),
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

    pub fn fused(
        &mut self,
        a: u64,
        b: u64,
        c: u64,
        rm: RoundingMode,
        op: FusedOp,
        width: FloatSize,
    ) -> Option<u64> {
        let rm = self.resolve_rounding(rm)?.to_ulp();
        let (value, status) = match width {
            FloatSize::Single => fpu_fused::<Single>(a, b, c, rm, op),
            FloatSize::Double => fpu_fused::<Double>(a, b, c, rm, op),
        };
        self.accumulate_flags(status);

        Some(value)
    }

    pub fn arithmetic(
        &mut self,
        lhs: u64,
        rhs: u64,
        rm: RoundingMode,
        op: FpuArithmeticOp,
        width: FloatSize,
    ) -> Option<u64> {
        let rm = self.resolve_rounding(rm)?.to_ulp();
        let (value, status) = match width {
            FloatSize::Single => fpu_arithmetic::<Single>(lhs, rhs, rm, op),
            FloatSize::Double => fpu_arithmetic::<Double>(lhs, rhs, rm, op),
        };
        self.accumulate_flags(status);

        Some(value)
    }

    pub fn sqrt(&mut self, operand: u64, rm: RoundingMode, width: FloatSize) -> Option<u64> {
        let rm = self.resolve_rounding(rm)?.to_ulp();

        Some(match width {
            FloatSize::Single => {
                let (StatusAnd { status, value }, _) =
                    ieee_apsqrt::sqrt_accurate(operand as u32, rm);
                self.accumulate_flags(status);

                canonical_bits(Single::from_bits(u128::from(value)))
            }
            FloatSize::Double => {
                let (StatusAnd { status, value }, _) = ieee_apsqrt::sqrt_accurate(operand, rm);
                self.accumulate_flags(status);

                canonical_bits(Double::from_bits(u128::from(value)))
            }
        })
    }

    pub fn sign_injection(&self, lhs: u64, rhs: u64, op: SignInjectionOp, width: FloatSize) -> u64 {
        let sign_bit = match width {
            FloatSize::Single => 1u64 << 31,
            FloatSize::Double => 1u64 << 63,
        };
        let mag_mask = sign_bit - 1;

        let sign = match op {
            SignInjectionOp::Standard => rhs & sign_bit,
            SignInjectionOp::Negate => !rhs & sign_bit,
            SignInjectionOp::Xor => (lhs ^ rhs) & sign_bit,
        };

        (lhs & mag_mask) | sign
    }

    pub fn min(&mut self, lhs: u64, rhs: u64, width: FloatSize) -> u64 {
        let (value, status) = match width {
            FloatSize::Single => fpu_minmax::<Single>(lhs, rhs, Float::minimum),
            FloatSize::Double => fpu_minmax::<Double>(lhs, rhs, Float::minimum),
        };
        self.accumulate_flags(status);

        value
    }

    pub fn max(&mut self, lhs: u64, rhs: u64, width: FloatSize) -> u64 {
        let (value, status) = match width {
            FloatSize::Single => fpu_minmax::<Single>(lhs, rhs, Float::maximum),
            FloatSize::Double => fpu_minmax::<Double>(lhs, rhs, Float::maximum),
        };
        self.accumulate_flags(status);

        value
    }

    pub fn double_to_single(&mut self, operand: u64, rm: RoundingMode) -> Option<u64> {
        let rm = self.resolve_rounding(rm)?.to_ulp();
        let (value, status) = fpu_convert::<Double, Single>(operand, rm);
        self.accumulate_flags(status);

        Some(value)
    }

    pub fn single_to_double(&mut self, operand: u64, rm: RoundingMode) -> Option<u64> {
        let rm = self.resolve_rounding(rm)?.to_ulp();
        let (value, status) = fpu_convert::<Single, Double>(operand, rm);
        self.accumulate_flags(status);

        Some(value)
    }

    pub fn float_from_int(
        &mut self,
        operand: u64,
        rm: RoundingMode,
        op: FromIntOp,
        width: FloatSize,
    ) -> Option<u64> {
        let rm = self.resolve_rounding(rm)?.to_ulp();
        let (value, status) = match width {
            FloatSize::Single => fpu_float_from_int::<Single>(operand, rm, op),
            FloatSize::Double => fpu_float_from_int::<Double>(operand, rm, op),
        };
        self.accumulate_flags(status);

        Some(value)
    }

    pub fn float_to_int(
        &mut self,
        operand: u64,
        rm: RoundingMode,
        op: ToIntOp,
        width: FloatSize,
    ) -> Option<u64> {
        let rm = self.resolve_rounding(rm)?.to_ulp();
        let (value, status) = match width {
            FloatSize::Single => fpu_float_to_int::<Single>(operand, rm, op),
            FloatSize::Double => fpu_float_to_int::<Double>(operand, rm, op),
        };
        self.accumulate_flags(status);

        Some(value)
    }

    pub fn compare(&mut self, lhs: u64, rhs: u64, op: FpuCompare, width: FloatSize) -> u64 {
        let (value, status) = match width {
            FloatSize::Single => fpu_compare::<Single>(lhs, rhs, op),
            FloatSize::Double => fpu_compare::<Double>(lhs, rhs, op),
        };
        self.accumulate_flags(status);

        value
    }

    pub fn move_float_to_int(&self, operand: u64, width: FloatSize) -> u64 {
        match width {
            FloatSize::Single => operand as u32 as i32 as i64 as _,
            FloatSize::Double => operand,
        }
    }

    pub fn move_int_to_float(&self, operand: u64, width: FloatSize) -> u64 {
        match width {
            FloatSize::Single => box_f32(operand as _),
            FloatSize::Double => operand,
        }
    }

    pub fn class(&self, operand: u64, width: FloatSize) -> u64 {
        match width {
            FloatSize::Single => fpu_class::<Single>(operand),
            FloatSize::Double => fpu_class::<Double>(operand),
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
    const OF: u64 = 1 << 2;
    const UF: u64 = 1 << 1;
    const NX: u64 = 1 << 0;

    const F32_QNAN: u64 = 0x7fc0_0000;
    const F32_SNAN: u64 = 0x7f80_0001;
    const F64_QNAN: u64 = 0x7ff8_0000_0000_0000;
    const F64_SNAN: u64 = 0x7ff0_0000_0000_0001;

    fn clear_flags(fpu: &mut Fpu) {
        fpu.write_csr(FFLAGS_CSR, 0);
    }

    #[test]
    fn nan_boxing_and_unboxing() {
        let mut fpu = Fpu::new();

        let one_bits = 1.0f32.to_bits() as u64;
        fpu.write(1, one_bits, FloatSize::Single);
        assert_eq!(fpu.read_raw(1), 0xffff_ffff_3f80_0000);
        assert_eq!(fpu.read(1, FloatSize::Single), one_bits);

        // Improperly NaN-boxed upper bits unbox to canonical single qNaN
        for bad in [
            0x0000_0000_3f80_0000u64,
            0xffff_fffe_3f80_0000,
            0x7fff_ffff_3f80_0000,
        ] {
            fpu.write_raw(2, bad);
            assert_eq!(fpu.read(2, FloatSize::Single), F32_QNAN);
            assert_eq!(fpu.read_raw(2), bad);
        }

        // Double writes preserve all 64 bits
        let pi = std::f64::consts::PI.to_bits();
        fpu.write(3, pi, FloatSize::Double);
        assert_eq!(fpu.read(3, FloatSize::Double), pi);
    }

    #[test]
    fn csr_aliasing_reserved_bits_and_dynamic_rounding() {
        let mut fpu = Fpu::new();

        // Unknown CSRs
        assert_eq!(fpu.read_csr(0x004), None);
        assert!(!fpu.write_csr(0x004, 0xff));

        // Reserved upper bits are masked off on write
        assert!(fpu.write_csr(FCSR_CSR, u64::MAX));
        assert_eq!(fpu.read_csr(FCSR_CSR), Some(0xff));
        assert_eq!(fpu.read_csr(FRM_CSR), Some(0b111));
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0b1_1111));

        // Aliasing between fcsr, frm, and fflags
        assert!(fpu.write_csr(FCSR_CSR, (0b010 << 5) | 0b10101));
        assert_eq!(fpu.read_csr(FRM_CSR), Some(0b010));
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0b10101));

        assert!(fpu.write_csr(FFLAGS_CSR, 0xffff_0003));
        assert_eq!(fpu.read_csr(FRM_CSR), Some(0b010));
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0b00011));

        assert!(fpu.write_csr(FRM_CSR, 0xffff_0004));
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0b00011));
        assert_eq!(fpu.read_csr(FCSR_CSR), Some((0b100 << 5) | 0b00011));

        // Dynamic rounding resolves valid frm modes (0..=4) and rejects reserved (5..=7)
        for (bits, expected) in [
            (0b000, Some(RoundingMode::Near)),
            (0b001, Some(RoundingMode::Zero)),
            (0b010, Some(RoundingMode::Down)),
            (0b011, Some(RoundingMode::Up)),
            (0b100, Some(RoundingMode::Max)),
            (0b101, None),
            (0b110, None),
            (0b111, None),
        ] {
            fpu.write_csr(FRM_CSR, bits);
            assert_eq!(fpu.resolve_rounding(RoundingMode::Dyn), expected);
        }

        // With reserved frm, Dyn operations return None, while static rm succeeds
        fpu.write_csr(FRM_CSR, 0b111);
        assert_eq!(
            fpu.arithmetic(
                1.0f64.to_bits(),
                2.0f64.to_bits(),
                RoundingMode::Dyn,
                FpuArithmeticOp::Add,
                FloatSize::Double,
            ),
            None
        );
        assert_eq!(
            fpu.arithmetic(
                1.0f64.to_bits(),
                2.0f64.to_bits(),
                RoundingMode::Near,
                FpuArithmeticOp::Add,
                FloatSize::Double,
            ),
            Some(3.0f64.to_bits())
        );

        // Invalid instruction rounding mode encodings panic
        for reserved in [0b101u8, 0b110, 0b1000] {
            assert!(std::panic::catch_unwind(|| RoundingMode::from_bits(reserved)).is_err());
        }
    }

    #[test]
    fn arithmetic_flags_and_sticky_accumulation() {
        let mut fpu = Fpu::new();

        // Exact add
        let res = fpu
            .arithmetic(
                1.0f64.to_bits(),
                2.0f64.to_bits(),
                RoundingMode::Near,
                FpuArithmeticOp::Add,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(f64::from_bits(res), 3.0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // Signed zero subtraction: (+0.0) - (+0.0) = +0.0 (RNE) / -0.0 (RDN)
        let res = fpu
            .arithmetic(
                0.0f32.to_bits() as u64,
                0.0f32.to_bits() as u64,
                RoundingMode::Near,
                FpuArithmeticOp::Sub,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(res as u32, 0.0f32.to_bits());
        let res = fpu
            .arithmetic(
                0.0f32.to_bits() as u64,
                0.0f32.to_bits() as u64,
                RoundingMode::Down,
                FpuArithmeticOp::Sub,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(res as u32, (-0.0f32).to_bits());

        // DZ: 1.0 / 0.0 = +inf
        let res = fpu
            .arithmetic(
                1.0f32.to_bits() as u64,
                0.0f32.to_bits() as u64,
                RoundingMode::Near,
                FpuArithmeticOp::Div,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(f32::from_bits(res as u32), f32::INFINITY);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(DZ));

        // Sticky accumulation: 0.0 / 0.0 adds NV while keeping DZ
        let res = fpu
            .arithmetic(
                0.0f64.to_bits(),
                0.0f64.to_bits(),
                RoundingMode::Near,
                FpuArithmeticOp::Div,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(res, F64_QNAN);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(DZ | NV));
        clear_flags(&mut fpu);

        // OF | NX: f32::MAX + f32::MAX = +inf
        let res = fpu
            .arithmetic(
                f32::MAX.to_bits() as u64,
                f32::MAX.to_bits() as u64,
                RoundingMode::Near,
                FpuArithmeticOp::Add,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(f32::from_bits(res as u32), f32::INFINITY);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(OF | NX));
        clear_flags(&mut fpu);

        // UF | NX: min_normal / 3.0 -> subnormal
        let res = fpu
            .arithmetic(
                0x0080_0000,
                3.0f32.to_bits() as u64,
                RoundingMode::Near,
                FpuArithmeticOp::Div,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(res >> 23, 0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(UF | NX));
        clear_flags(&mut fpu);

        // Non-canonical qNaN input canonicalizes without raising NV
        let res = fpu
            .arithmetic(
                0xfff8_1234_5678_9abc,
                1.0f64.to_bits(),
                RoundingMode::Near,
                FpuArithmeticOp::Mul,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(res, F64_QNAN);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));
    }

    #[test]
    fn fma_variants_single_rounding_and_zero_times_inf() {
        let mut fpu = Fpu::new();
        let a = 2.0f64.to_bits();
        let b = 3.0f64.to_bits();
        let c = 5.0f64.to_bits();

        for (op, expected) in [
            (FusedOp::Add, 11.0),        // FMADD:   (a * b) + c
            (FusedOp::Sub, 1.0),         // FMSUB:   (a * b) - c
            (FusedOp::NegateSub, -1.0),  // FNMSUB: -(a * b) + c
            (FusedOp::NegateAdd, -11.0), // FNMADD: -(a * b) - c
        ] {
            let res = fpu
                .fused(a, b, c, RoundingMode::Near, op, FloatSize::Double)
                .unwrap();
            assert_eq!(f64::from_bits(res), expected);
        }
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // Single-rounding exact cancellation: (1 + 2^-52)*(1 - 2^-52) - 1 = -2^-104
        let one_plus = 0x3ff0_0000_0000_0001u64;
        let one_minus = 0x3fef_ffff_ffff_fffe_u64;
        let res = fpu
            .fused(
                one_plus,
                one_minus,
                1.0f64.to_bits(),
                RoundingMode::Near,
                FusedOp::Sub,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(res, (-2.0f64.powi(-104)).to_bits());
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // RISC-V requirement: 0 * inf + qNaN must still raise NV
        let res = fpu
            .fused(
                0.0f32.to_bits() as u64,
                f32::INFINITY.to_bits() as u64,
                F32_QNAN,
                RoundingMode::Near,
                FusedOp::Add,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(res, F32_QNAN);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
    }

    #[test]
    fn sqrt_specials_and_subnormals() {
        let mut fpu = Fpu::new();

        // Exact normal
        let res = fpu
            .sqrt(9.0f64.to_bits(), RoundingMode::Near, FloatSize::Double)
            .unwrap();
        assert_eq!(f64::from_bits(res), 3.0);

        // sqrt(-0.0) = -0.0, sqrt(+inf) = +inf
        assert_eq!(
            fpu.sqrt(
                (-0.0f32).to_bits() as u64,
                RoundingMode::Near,
                FloatSize::Single,
            ),
            Some((-0.0f32).to_bits() as u64)
        );
        assert_eq!(
            fpu.sqrt(
                f64::INFINITY.to_bits(),
                RoundingMode::Near,
                FloatSize::Double,
            ),
            Some(f64::INFINITY.to_bits())
        );

        // Exact subnormal: sqrt(2^-148) = 2^-74
        assert_eq!(
            fpu.sqrt(0x0000_0002, RoundingMode::Near, FloatSize::Single),
            Some(0x1a80_0000)
        );

        // qNaN canonicalizes without NV
        assert_eq!(
            fpu.sqrt(0xffc0_1234, RoundingMode::Near, FloatSize::Single),
            Some(F32_QNAN)
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // Negative finite, -inf, and sNaN all return canonical qNaN + NV
        for input in [
            (-1.0f32).to_bits() as u64,
            f32::NEG_INFINITY.to_bits() as u64,
            F32_SNAN,
        ] {
            clear_flags(&mut fpu);
            assert_eq!(
                fpu.sqrt(input, RoundingMode::Near, FloatSize::Single),
                Some(F32_QNAN)
            );
            assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        }
    }

    #[test]
    fn sign_injection_preserves_nan_payloads() {
        let fpu = Fpu::new();
        let pos = 4.5f32.to_bits() as u64;
        let neg = (-2.0f32).to_bits() as u64;

        assert_eq!(
            f32::from_bits(fpu.sign_injection(
                pos,
                neg,
                SignInjectionOp::Standard,
                FloatSize::Single
            ) as u32),
            -4.5
        );
        assert_eq!(
            f32::from_bits(
                fpu.sign_injection(pos, neg, SignInjectionOp::Negate, FloatSize::Single) as u32
            ),
            4.5
        );
        assert_eq!(
            f32::from_bits(
                fpu.sign_injection(neg, neg, SignInjectionOp::Xor, FloatSize::Single) as u32
            ),
            2.0
        );

        // FSGNJN.D on sNaN flips sign bit without quieting payload or raising NV
        assert_eq!(
            fpu.sign_injection(
                F64_SNAN,
                1.0f64.to_bits(),
                SignInjectionOp::Negate,
                FloatSize::Double,
            ),
            0xfff0_0000_0000_0001
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));
    }

    #[test]
    fn min_max_signed_zeros_and_nans() {
        let mut fpu = Fpu::new();
        let pos_zero = 0.0f64.to_bits();
        let neg_zero = (-0.0f64).to_bits();
        let two = 2.0f64.to_bits();

        // Both argument orders for signed zeros
        assert_eq!(fpu.min(neg_zero, pos_zero, FloatSize::Double), neg_zero);
        assert_eq!(fpu.min(pos_zero, neg_zero, FloatSize::Double), neg_zero);
        assert_eq!(fpu.max(neg_zero, pos_zero, FloatSize::Double), pos_zero);
        assert_eq!(fpu.max(pos_zero, neg_zero, FloatSize::Double), pos_zero);

        // qNaN + number -> number, no NV; qNaN + qNaN -> canonical qNaN, no NV
        assert_eq!(fpu.min(two, F64_QNAN, FloatSize::Double), two);
        assert_eq!(fpu.max(F64_QNAN, two, FloatSize::Double), two);
        assert_eq!(
            fpu.min(0xfff8_0000_0000_0001, F64_QNAN, FloatSize::Double),
            F64_QNAN
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // sNaN sets NV whether paired with a number or another NaN
        assert_eq!(fpu.min(two, F64_SNAN, FloatSize::Double), two);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        assert_eq!(fpu.max(F32_SNAN, F32_QNAN, FloatSize::Single), F32_QNAN);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
    }

    #[test]
    fn comparisons_quiet_vs_signaling_nan() {
        let mut fpu = Fpu::new();
        let one = 1.0f32.to_bits() as u64;
        let pos_zero = 0.0f32.to_bits() as u64;
        let neg_zero = (-0.0f32).to_bits() as u64;

        // Signed zero ordering
        assert_eq!(
            fpu.compare(neg_zero, pos_zero, FpuCompare::Equal, FloatSize::Single),
            1
        );
        assert_eq!(
            fpu.compare(neg_zero, pos_zero, FpuCompare::LessThan, FloatSize::Single),
            0
        );
        assert_eq!(
            fpu.compare(
                neg_zero,
                pos_zero,
                FpuCompare::LessThanOrEqual,
                FloatSize::Single
            ),
            1
        );

        // FEQ with qNaN -> 0, no NV
        assert_eq!(
            fpu.compare(one, F32_QNAN, FpuCompare::Equal, FloatSize::Single),
            0
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // FEQ with sNaN -> 0, sets NV
        assert_eq!(
            fpu.compare(one, F32_SNAN, FpuCompare::Equal, FloatSize::Single),
            0
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // FLT and FLE with qNaN -> 0, sets NV
        for op in [FpuCompare::LessThan, FpuCompare::LessThanOrEqual] {
            clear_flags(&mut fpu);
            assert_eq!(fpu.compare(one, F32_QNAN, op, FloatSize::Single), 0);
            assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        }
    }

    #[test]
    fn float_to_float_and_int_to_float_conversions() {
        let mut fpu = Fpu::new();

        // Exact cross-precision
        assert_eq!(
            f32::from_bits(
                fpu.double_to_single(1.5f64.to_bits(), RoundingMode::Near)
                    .unwrap() as u32
            ),
            1.5
        );
        assert_eq!(
            f64::from_bits(
                fpu.single_to_double((-2.25f32).to_bits() as u64, RoundingMode::Near)
                    .unwrap()
            ),
            -2.25
        );

        // Cross-precision NaN canonicalization and sNaN NV
        assert_eq!(
            fpu.double_to_single(0xfff8_1234_5678_9abc, RoundingMode::Near),
            Some(F32_QNAN)
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        assert_eq!(
            fpu.single_to_double(F32_SNAN, RoundingMode::Near),
            Some(F64_QNAN)
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // FCVT.{S,D}.W / WU ignore upper 32 bits of rs1 on RV64
        let res = fpu
            .float_from_int(
                0x1234_5678_ffff_ffff,
                RoundingMode::Near,
                FromIntOp::Signed,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(f64::from_bits(res), -1.0);
        let res = fpu
            .float_from_int(
                0x1234_5678_ffff_ffff,
                RoundingMode::Near,
                FromIntOp::Unsigned,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(f64::from_bits(res), 4_294_967_295.0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // Rounding mode effect + NX on int -> float ((1 << 24) + 1 = 16_777_217)
        let res = fpu
            .float_from_int(
                16_777_217,
                RoundingMode::Near,
                FromIntOp::Signed,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(f32::from_bits(res as u32), 16_777_216.0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NX));
        clear_flags(&mut fpu);

        let res = fpu
            .float_from_int(
                16_777_217,
                RoundingMode::Up,
                FromIntOp::SignedDouble,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(f32::from_bits(res as u32), 16_777_218.0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NX));
    }

    #[test]
    fn float_to_int_rounding_saturation_and_negative_unsigned_zero() {
        let mut fpu = Fpu::new();

        // All 5 rounding modes on +2.5 and -2.5
        for (val, rm, expected) in [
            (2.5f64, RoundingMode::Near, 2u64),
            (2.5, RoundingMode::Zero, 2),
            (2.5, RoundingMode::Down, 2),
            (2.5, RoundingMode::Up, 3),
            (2.5, RoundingMode::Max, 3),
            (-2.5, RoundingMode::Near, (-2i64) as u64),
            (-2.5, RoundingMode::Zero, (-2i64) as u64),
            (-2.5, RoundingMode::Down, (-3i64) as u64),
            (-2.5, RoundingMode::Up, (-2i64) as u64),
            (-2.5, RoundingMode::Max, (-3i64) as u64),
        ] {
            clear_flags(&mut fpu);
            let res = fpu
                .float_to_int(val.to_bits(), rm, ToIntOp::SignedDouble, FloatSize::Double)
                .unwrap();
            assert_eq!(res, expected, "val={val} rm={rm:?}");
            assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NX));
        }

        // RV64 FCVT.WU.D sign-extends bit 31
        clear_flags(&mut fpu);
        assert_eq!(
            fpu.float_to_int(
                3_000_000_000.0f64.to_bits(),
                RoundingMode::Zero,
                ToIntOp::Unsigned,
                FloatSize::Double,
            ),
            Some(0xffff_ffff_b2d0_5e00)
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // Negative fractions rounding to 0 for Unsigned / UnsignedDouble must raise NX, NOT NV
        for op in [ToIntOp::Unsigned, ToIntOp::UnsignedDouble] {
            for rm in [RoundingMode::Zero, RoundingMode::Near, RoundingMode::Up] {
                clear_flags(&mut fpu);
                assert_eq!(
                    fpu.float_to_int((-0.5f64).to_bits(), rm, op, FloatSize::Double),
                    Some(0),
                    "op={op:?} rm={rm:?}"
                );
                assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NX), "op={op:?} rm={rm:?}");
            }
            for rm in [RoundingMode::Down, RoundingMode::Max] {
                clear_flags(&mut fpu);
                assert_eq!(
                    fpu.float_to_int((-0.5f64).to_bits(), rm, op, FloatSize::Double),
                    Some(0),
                    "op={op:?} rm={rm:?}"
                );
                assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV), "op={op:?} rm={rm:?}");
            }
            // -0.0 -> 0 with no flags
            clear_flags(&mut fpu);
            assert_eq!(
                fpu.float_to_int(
                    (-0.0f64).to_bits(),
                    RoundingMode::Near,
                    op,
                    FloatSize::Double
                ),
                Some(0)
            );
            assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));
        }

        // Overflow boundary: u32::MAX + 0.5 rounds in-range for RTZ (NX) and overflows for RNE (NV only)
        clear_flags(&mut fpu);
        assert_eq!(
            fpu.float_to_int(
                4_294_967_295.5f64.to_bits(),
                RoundingMode::Zero,
                ToIntOp::Unsigned,
                FloatSize::Double,
            ),
            Some(u64::MAX)
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NX));

        clear_flags(&mut fpu);
        assert_eq!(
            fpu.float_to_int(
                4_294_967_295.5f64.to_bits(),
                RoundingMode::Near,
                ToIntOp::Unsigned,
                FloatSize::Double,
            ),
            Some(u64::MAX)
        );
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));

        // Saturation for -inf, +inf, and NaN across all 4 target integer types (only NV)
        let saturation_cases = [
            (
                f64::NEG_INFINITY.to_bits(),
                ToIntOp::Signed,
                i32::MIN as i64 as u64,
            ),
            (
                f64::INFINITY.to_bits(),
                ToIntOp::Signed,
                i32::MAX as i64 as u64,
            ),
            (F64_QNAN, ToIntOp::Signed, i32::MAX as i64 as u64),
            (f64::NEG_INFINITY.to_bits(), ToIntOp::Unsigned, 0),
            (f64::INFINITY.to_bits(), ToIntOp::Unsigned, u64::MAX),
            (F64_QNAN, ToIntOp::Unsigned, u64::MAX),
            (
                f64::NEG_INFINITY.to_bits(),
                ToIntOp::SignedDouble,
                i64::MIN as u64,
            ),
            (
                f64::INFINITY.to_bits(),
                ToIntOp::SignedDouble,
                i64::MAX as u64,
            ),
            (F64_QNAN, ToIntOp::SignedDouble, i64::MAX as u64),
            (f64::NEG_INFINITY.to_bits(), ToIntOp::UnsignedDouble, 0),
            (f64::INFINITY.to_bits(), ToIntOp::UnsignedDouble, u64::MAX),
            (F64_QNAN, ToIntOp::UnsignedDouble, u64::MAX),
        ];

        for (input, op, expected) in saturation_cases {
            clear_flags(&mut fpu);
            assert_eq!(
                fpu.float_to_int(input, RoundingMode::Zero, op, FloatSize::Double),
                Some(expected)
            );
            assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        }
    }

    #[test]
    fn moves_and_fclass_single_and_double() {
        let fpu = Fpu::new();

        // FMV.X.W sign-extends bit 31 and ignores upper 32 bits
        assert_eq!(
            fpu.move_float_to_int(0x1234_5678_bf80_0000, FloatSize::Single),
            0xffff_ffff_bf80_0000
        );
        assert_eq!(
            fpu.move_float_to_int(0x1234_5678_3f80_0000, FloatSize::Single),
            0x0000_0000_3f80_0000
        );

        // FMV.W.X NaN-boxes lower 32 bits
        assert_eq!(
            fpu.move_int_to_float(0x1234_5678_3f80_0000, FloatSize::Single),
            0xffff_ffff_3f80_0000
        );

        // FCLASS.S (including negative NaNs)
        for (bits, expected) in [
            (f32::NEG_INFINITY.to_bits(), 1 << 0),
            ((-1.0f32).to_bits(), 1 << 1),
            (0x8000_0001, 1 << 2),
            ((-0.0f32).to_bits(), 1 << 3),
            (0.0f32.to_bits(), 1 << 4),
            (0x0000_0001, 1 << 5),
            (1.0f32.to_bits(), 1 << 6),
            (f32::INFINITY.to_bits(), 1 << 7),
            (0x7f80_0001, 1 << 8),
            (0xff80_0001, 1 << 8), // negative sNaN
            (0x7fc0_0000, 1 << 9),
            (0xffc0_1234, 1 << 9), // negative qNaN
        ] {
            assert_eq!(fpu.class(bits as u64, FloatSize::Single), expected);
        }

        // FCLASS.D
        for (bits, expected) in [
            (f64::NEG_INFINITY.to_bits(), 1 << 0),
            ((-1.0f64).to_bits(), 1 << 1),
            (0x8000_0000_0000_0001, 1 << 2),
            ((-0.0f64).to_bits(), 1 << 3),
            (0.0f64.to_bits(), 1 << 4),
            (0x0000_0000_0000_0001, 1 << 5),
            (1.0f64.to_bits(), 1 << 6),
            (f64::INFINITY.to_bits(), 1 << 7),
            (F64_SNAN, 1 << 8),
            (F64_QNAN, 1 << 9),
        ] {
            assert_eq!(fpu.class(bits, FloatSize::Double), expected);
        }
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));
    }
}
