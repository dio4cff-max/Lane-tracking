//! `f32` / `f64` maths for `no_std` builds.
//!
//! `core` has no `sin`, `sqrt`, … so this trait supplies them as methods with the usual
//! names. They call the C maths symbols (`sinf`, `sqrtf`, …) that Rust's
//! `compiler_builtins` already provides on bare-metal targets: the same port of musl
//! `libm` that `std` falls back to, so results match the desktop build to the last bit
//! or very nearly. With `std` this module is unused.

#![allow(dead_code)]

extern "C" {
    fn sinf(x: f32) -> f32;
    fn cosf(x: f32) -> f32;
    fn tanf(x: f32) -> f32;
    fn atanf(x: f32) -> f32;
    fn atan2f(y: f32, x: f32) -> f32;
    fn asinf(x: f32) -> f32;
    fn acosf(x: f32) -> f32;
    fn sqrtf(x: f32) -> f32;
    fn expf(x: f32) -> f32;
    fn logf(x: f32) -> f32;
    fn hypotf(x: f32, y: f32) -> f32;
    fn floorf(x: f32) -> f32;
    fn ceilf(x: f32) -> f32;
    fn roundf(x: f32) -> f32;
    fn truncf(x: f32) -> f32;
    fn powf(x: f32, y: f32) -> f32;
    fn fmodf(x: f32, y: f32) -> f32;
    fn sqrt(x: f64) -> f64;
    fn floor(x: f64) -> f64;
    fn round(x: f64) -> f64;
}

pub trait F32Ext: Sized {
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn tan(self) -> Self;
    fn atan(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn hypot(self, y: Self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn trunc(self) -> Self;
    fn fract(self) -> Self;
    fn powf(self, y: Self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn rem_euclid(self, m: Self) -> Self;
}

impl F32Ext for f32 {
    #[inline] fn sin(self) -> f32 { unsafe { sinf(self) } }
    #[inline] fn cos(self) -> f32 { unsafe { cosf(self) } }
    #[inline] fn sin_cos(self) -> (f32, f32) { unsafe { (sinf(self), cosf(self)) } }
    #[inline] fn tan(self) -> f32 { unsafe { tanf(self) } }
    #[inline] fn atan(self) -> f32 { unsafe { atanf(self) } }
    #[inline] fn atan2(self, x: f32) -> f32 { unsafe { atan2f(self, x) } }
    #[inline] fn asin(self) -> f32 { unsafe { asinf(self) } }
    #[inline] fn acos(self) -> f32 { unsafe { acosf(self) } }
    #[inline] fn sqrt(self) -> f32 { unsafe { sqrtf(self) } }
    #[inline] fn exp(self) -> f32 { unsafe { expf(self) } }
    #[inline] fn ln(self) -> f32 { unsafe { logf(self) } }
    #[inline] fn hypot(self, y: f32) -> f32 { unsafe { hypotf(self, y) } }
    #[inline] fn floor(self) -> f32 { unsafe { floorf(self) } }
    #[inline] fn ceil(self) -> f32 { unsafe { ceilf(self) } }
    #[inline] fn round(self) -> f32 { unsafe { roundf(self) } }
    #[inline] fn trunc(self) -> f32 { unsafe { truncf(self) } }
    #[inline] fn fract(self) -> f32 { self - self.trunc() }
    #[inline] fn powf(self, y: f32) -> f32 { unsafe { powf(self, y) } }
    /// Same repeated-multiplication result as `std`'s `powi` for the small exponents used here.
    fn powi(self, n: i32) -> f32 {
        let (mut b, mut e, mut r) = (self, n.unsigned_abs(), 1.0f32);
        while e > 0 {
            if e & 1 == 1 {
                r *= b;
            }
            b *= b;
            e >>= 1;
        }
        if n < 0 { 1.0 / r } else { r }
    }
    #[inline]
    fn rem_euclid(self, m: f32) -> f32 {
        let r = unsafe { fmodf(self, m) };
        if r < 0.0 { r + m.abs() } else { r }
    }
}

pub trait F64Ext: Sized {
    fn sqrt(self) -> Self;
    fn floor(self) -> Self;
    fn round(self) -> Self;
}

impl F64Ext for f64 {
    #[inline] fn sqrt(self) -> f64 { unsafe { sqrt(self) } }
    #[inline] fn floor(self) -> f64 { unsafe { floor(self) } }
    #[inline] fn round(self) -> f64 { unsafe { round(self) } }
}
