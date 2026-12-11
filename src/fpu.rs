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
        FpuArithmeticOp::Sub => lhs.add_r(-rhs, rm),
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

    match op {
        ToIntOp::Signed => {
            let StatusAnd { status, value } = operand.to_i128_r(32, rm, &mut false);

            (value as u32 as i32 as i64 as u64, status)
        }
        ToIntOp::Unsigned => {
            let StatusAnd { status, value } = operand.to_u128_r(32, rm, &mut false);

            (value as u32 as i32 as i64 as u64, status)
        }
        ToIntOp::SignedDouble => {
            let StatusAnd { status, value } = operand.to_i128_r(64, rm, &mut false);

            (value as i64 as u64, status)
        }
        ToIntOp::UnsignedDouble => {
            let StatusAnd { status, value } = operand.to_u128_r(64, rm, &mut false);

            (value as u64, status)
        }
    }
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
    const NX: u64 = 1 << 0;

    fn clear_flags(fpu: &mut Fpu) {
        fpu.write_csr(FFLAGS_CSR, 0);
    }

    #[test]
    fn nan_boxing_and_unboxing() {
        let mut fpu = Fpu::new();

        // Writing a single-precision float NaN-boxes the upper 32 bits
        let one_bits = 1.0f32.to_bits() as u64;
        fpu.write(1, one_bits, FloatSize::Single);
        assert_eq!(fpu.read_raw(1), 0xffff_ffff_3f80_0000);
        assert_eq!(fpu.read(1, FloatSize::Single), one_bits);

        // Improperly boxed upper bits must unbox to canonical qNaN (0x7fc0_0000)
        fpu.write_raw(2, 0x0000_0000_3f80_0000);
        assert_eq!(fpu.read(2, FloatSize::Single), 0x7fc0_0000);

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

        // 1.0 / 0.0 = +inf, sets DZ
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
        clear_flags(&mut fpu);

        // 0.0 / 0.0 = qNaN, sets NV
        let res = fpu
            .arithmetic(
                0.0f64.to_bits(),
                0.0f64.to_bits(),
                RoundingMode::Near,
                FpuArithmeticOp::Div,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(res, 0x7ff8_0000_0000_0000);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // 1.0 / 3.0 sets NX
        let _ = fpu.arithmetic(
            1.0f32.to_bits() as u64,
            3.0f32.to_bits() as u64,
            RoundingMode::Near,
            FpuArithmeticOp::Div,
            FloatSize::Single,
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
        let res = fpu
            .fused(a, b, c, RoundingMode::Near, FusedOp::Add, FloatSize::Double)
            .unwrap();
        assert_eq!(f64::from_bits(res), 11.0);

        // FMSUB: (a * b) - c = 1.0
        let res = fpu
            .fused(a, b, c, RoundingMode::Near, FusedOp::Sub, FloatSize::Double)
            .unwrap();
        assert_eq!(f64::from_bits(res), 1.0);

        // FNMSUB: -(a * b) + c = -11.0 (FusedNegateAdd)
        let res = fpu
            .fused(
                a,
                b,
                c,
                RoundingMode::Near,
                FusedOp::NegateAdd,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(f64::from_bits(res), -11.0);

        // FNMADD: -(a * b) - c = -1.0 (FusedNegateSub)
        let res = fpu
            .fused(
                a,
                b,
                c,
                RoundingMode::Near,
                FusedOp::NegateSub,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(f64::from_bits(res), -1.0);
    }

    #[test]
    fn sqrt() {
        let mut fpu = Fpu::new();

        // sqrt(9.0) = 3.0 (exact)
        let res = fpu
            .sqrt(9.0f64.to_bits(), RoundingMode::Near, FloatSize::Double)
            .unwrap();
        assert_eq!(f64::from_bits(res), 3.0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // sqrt(-0.0) = -0.0 (no flags)
        let res = fpu
            .sqrt(
                (-0.0f32).to_bits() as u64,
                RoundingMode::Near,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(res as u32, (-0.0f32).to_bits());
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // sqrt(-1.0) = qNaN + NV
        let res = fpu
            .sqrt(
                (-1.0f32).to_bits() as u64,
                RoundingMode::Near,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(res as u32, 0x7fc0_0000);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
    }

    #[test]
    fn sign_injection() {
        let fpu = Fpu::new();
        let pos = 4.5f32.to_bits() as u64;
        let neg = (-2.0f32).to_bits() as u64;

        // FSGNJ.S: magnitude of pos, sign of neg -> -4.5
        let res = fpu.sign_injection(pos, neg, SignInjectionOp::Standard, FloatSize::Single);
        assert_eq!(f32::from_bits(res as u32), -4.5);

        // FSGNJN.S: magnitude of pos, negated sign of neg -> +4.5
        let res = fpu.sign_injection(pos, neg, SignInjectionOp::Negate, FloatSize::Single);
        assert_eq!(f32::from_bits(res as u32), 4.5);

        // FSGNJX.S: sign = sign(neg) ^ sign(neg) = + -> +2.0
        let res = fpu.sign_injection(neg, neg, SignInjectionOp::Xor, FloatSize::Single);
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
        let res = fpu.min(neg_zero, pos_zero, FloatSize::Double);
        assert_eq!(res, neg_zero);

        // FMAX(-0.0, +0.0) = +0.0
        let res = fpu.max(neg_zero, pos_zero, FloatSize::Double);
        assert_eq!(res, pos_zero);

        // FMIN(2.0, qNaN) = 2.0 (no NV flag)
        let two = 2.0f64.to_bits();
        let res = fpu.min(two, qnan, FloatSize::Double);
        assert_eq!(res, two);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // FMIN(2.0, sNaN) = 2.0 (sets NV flag)
        let res = fpu.min(two, snan, FloatSize::Double);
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
        let res = fpu.compare(one, qnan, FpuCompare::Equal, FloatSize::Single);
        assert_eq!(res, 0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // FEQ with sNaN -> 0, SETS NV flag
        let res = fpu.compare(one, snan, FpuCompare::Equal, FloatSize::Single);
        assert_eq!(res, 0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // FLT with qNaN -> 0, SETS NV flag
        let res = fpu.compare(one, qnan, FpuCompare::LessThan, FloatSize::Single);
        assert_eq!(res, 0);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // FLE(-0.0, +0.0) -> 1, no flags
        let res = fpu.compare(
            (-0.0f32).to_bits() as u64,
            0.0f32.to_bits() as u64,
            FpuCompare::LessThanOrEqual,
            FloatSize::Single,
        );
        assert_eq!(res, 1);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));
    }

    #[test]
    fn conversions_and_rv64_sign_extension() {
        let mut fpu = Fpu::new();

        // FCVT.S.D: f64(1.5) -> f32(1.5)
        let res = fpu
            .double_to_single(1.5f64.to_bits(), RoundingMode::Near)
            .unwrap();
        assert_eq!(f32::from_bits(res as u32), 1.5);

        // FCVT.D.S: f32(-2.25) -> f64(-2.25)
        let res = fpu
            .single_to_double((-2.25f32).to_bits() as u64, RoundingMode::Near)
            .unwrap();
        assert_eq!(f64::from_bits(res), -2.25);

        // FCVT.WU.D: 3_000_000_000.0 -> 0xffff_ffff_b2d0_5e00 (bit 31 sign-extended!)
        let res = fpu
            .float_to_int(
                3_000_000_000.0f64.to_bits(),
                RoundingMode::Zero,
                ToIntOp::Unsigned,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(res, 0xffff_ffff_b2d0_5e00);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));

        // FCVT.W.S(NaN) -> i32::MAX (0x0000_0000_7fff_ffff) + NV
        let res = fpu
            .float_to_int(
                0x7fc0_0000,
                RoundingMode::Zero,
                ToIntOp::Signed,
                FloatSize::Single,
            )
            .unwrap();
        assert_eq!(res, 0x0000_0000_7fff_ffff);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
        clear_flags(&mut fpu);

        // FCVT.L.D(NaN) -> i64::MAX + NV
        let res = fpu
            .float_to_int(
                0x7ff8_0000_0000_0000,
                RoundingMode::Zero,
                ToIntOp::SignedDouble,
                FloatSize::Double,
            )
            .unwrap();
        assert_eq!(res, i64::MAX as u64);
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(NV));
    }

    #[test]
    fn moves() {
        let fpu = Fpu::new();

        // FMV.X.W sign-extends bit 31 and ignores upper 32 bits
        let neg_one_f32 = (-1.0f32).to_bits() as u64; // 0xbf80_0000 (bit 31 = 1)
        let res = fpu.move_float_to_int(neg_one_f32, FloatSize::Single);
        assert_eq!(res, 0xffff_ffff_bf80_0000);

        // FMV.W.X NaN-boxes lower 32 bits
        let res = fpu.move_int_to_float(0x1234_5678_3f80_0000, FloatSize::Single);
        assert_eq!(res, 0xffff_ffff_3f80_0000);
    }

    #[test]
    fn fclass_all_10_categories() {
        let fpu = Fpu::new();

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
            let res = fpu.class(bits as u64, FloatSize::Single);
            assert_eq!(res, expected, "failed for bits 0x{bits:08x}");
        }
        assert_eq!(fpu.read_csr(FFLAGS_CSR), Some(0));
    }
}
