//! Wall clock for [`crate::ScanOutput::proc_ms`].
//!
//! With `std` it is `std::time::Instant`. Without `std` there is no clock to ask, so the
//! firmware installs one with [`set_micros`]; until it does, `proc_ms` reads 0.

#[cfg(feature = "std")]
#[derive(Clone, Copy)]
pub struct Stamp(std::time::Instant);

#[cfg(feature = "std")]
impl Stamp {
    pub fn now() -> Self {
        Self(std::time::Instant::now())
    }
    /// Milliseconds since `now()`.
    pub fn ms(&self) -> f32 {
        self.0.elapsed().as_secs_f32() * 1e3
    }
}

#[cfg(not(feature = "std"))]
mod bare {
    use core::sync::atomic::{AtomicPtr, Ordering};

    static MICROS: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());

    /// Install a free-running microsecond counter (e.g. the chip's system timer).
    pub fn set_micros(f: fn() -> u64) {
        MICROS.store(f as *mut (), Ordering::Relaxed);
    }

    fn micros() -> u64 {
        let p = MICROS.load(Ordering::Relaxed);
        if p.is_null() {
            return 0;
        }
        // SAFETY: only ever stored from a `fn() -> u64` in `set_micros`.
        let f: fn() -> u64 = unsafe { core::mem::transmute(p) };
        f()
    }

    #[derive(Clone, Copy)]
pub struct Stamp(u64);

    impl Stamp {
        pub fn now() -> Self {
            Self(micros())
        }
        pub fn ms(&self) -> f32 {
            micros().wrapping_sub(self.0) as f32 * 1e-3
        }
    }
}

#[cfg(not(feature = "std"))]
pub use bare::{set_micros, Stamp};
