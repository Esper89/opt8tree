use std::fmt::{self, Debug};
use fearless_simd::{ExtractToken, Level as SimdLevel};
use fearless_simd_macros::simd;
use crate::utils::simd::SimdExt;

/// A zero-sized token type indicating the instruction set level available on the current CPU.
///
/// No public types implement this trait, and it is sealed. To get an instance of a type
/// implementing this trait, you will have to implement [`CpuDispatch`] and then call
/// [`dispatch_cpu`] with a [`CpuLevel`].
pub trait Cpu:
    Copy + Debug + Send + Sync + 'static + ExtractToken + seal_cpu::Sealed { }

pub(crate) use seal_cpu::Sealed as CpuSealed;
mod seal_cpu {
    use super::*;

    pub trait Sealed {
        type Simd: SimdExt;
        fn simd(self) -> Self::Simd;
        fn name(self) -> &'static str;
    }
}

#[derive(Copy, Clone)]
struct CpuImpl<S: SimdExt>(S);

impl<S: SimdExt> Cpu for CpuImpl<S> { }
impl<S: SimdExt> CpuSealed for CpuImpl<S> {
    type Simd = S;

    #[inline(always)]
    fn simd(self) -> S { self.0 }

    fn name(self) -> &'static str { S::NAME }
}

impl<S: SimdExt> Debug for CpuImpl<S> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        Debug::fmt(self.name(), f)
    }
}

impl<S: SimdExt> ExtractToken for CpuImpl<S> {
    type S = S;
    fn token(&self) -> S { self.0 }
}

/// A value indicating the instruction set level available on the current CPU.
///
/// This should ideally be created once and passed around.
#[derive(Debug, Copy, Clone)]
pub struct CpuLevel {
    simd: SimdLevel,
}

impl CpuLevel {
    /// Detect the best instruction set level available on the current CPU.
    ///
    /// This function caches its output, but you should prefer to store and pass around the output
    /// instead of calling it multiple times.
    pub fn detect() -> Self {
        CpuLevel { simd: SimdLevel::new() }
    }

    /// Get the best statically-supported instruction set level.
    ///
    /// Using this will very likely not give optimal performance on the current CPU.
    pub const fn baseline() -> Self {
        CpuLevel { simd: SimdLevel::baseline() }
    }
}

/// A function that is generic over instruction set levels.
///
/// To call this function, use [`dispatch_cpu`].
pub trait CpuDispatch {
    /// The output type returned by the function.
    type Output;

    /// The generic function that receives a [`Cpu`].
    fn dispatch(self, cpu: impl Cpu) -> Self::Output;
}

/// Dispatch a function that is generic over instruction set levels.
///
/// The provided function will be called at the specified instruction set level. In most cases,
/// using this function will require implementing [`CpuDispatch`].
#[inline(always)]
pub fn dispatch_cpu<R>(level: CpuLevel, dispatch: impl CpuDispatch<Output = R>) -> R {
    use SimdLevel::*;

    #[simd]
    #[inline(always)]
    fn simd_dispatch<S: SimdExt, R>(simd: S, dispatch: impl CpuDispatch<Output = R>) -> R {
        dispatch.dispatch(CpuImpl(simd))
    }

    match level.simd {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Sse2(simd) => simd_dispatch(simd, dispatch),

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Sse4_2(simd) => simd_dispatch(simd, dispatch),

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Avx2(simd) => simd_dispatch(simd, dispatch),

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Avx512(simd) => simd_dispatch(simd, dispatch),

        #[cfg(target_arch = "aarch64")]
        Neon(simd) => simd_dispatch(simd, dispatch),

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        WasmSimd128(simd) => simd_dispatch(simd, dispatch),

        _ => simd_dispatch(fearless_simd::Fallback::new(), dispatch),
    }
}

/// Dispatch a function that is generic over instruction set levels, on every supported instruction
/// set level of the current CPU.
///
/// This is useful for tests.
pub fn dispatch_cpu_all<F>(mut dispatch: F) where for<'f> &'f mut F: CpuDispatch<Output = ()> {
    let level = CpuLevel::detect();
    dispatch.dispatch(CpuImpl(fearless_simd::Fallback::new()));

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] {
        if let Some(simd) = level.simd.as_sse2() { dispatch.dispatch(CpuImpl(simd)); }
        if let Some(simd) = level.simd.as_sse4_2() { dispatch.dispatch(CpuImpl(simd)); }
        if let Some(simd) = level.simd.as_avx2() { dispatch.dispatch(CpuImpl(simd)); }
        if let Some(simd) = level.simd.as_avx512() { dispatch.dispatch(CpuImpl(simd)); }
    }

    #[cfg(target_arch = "aarch64")] {
        if let Some(simd) = level.simd.as_neon() { dispatch.dispatch(CpuImpl(simd)); }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))] {
        if let Some(simd) = level.simd.as_wasm_simd128() { dispatch.dispatch(CpuImpl(simd)); }
    }
}

#[cfg(test)]
macro_rules! test_all_cpu_levels {
    (|$cpu:ident| $expr:expr) => {{
        struct __TestAllCpuLevelsImpl;

        impl $crate::utils::CpuDispatch for &mut __TestAllCpuLevelsImpl {
            type Output = ();
            fn dispatch(self, $cpu: impl $crate::utils::Cpu) { $expr }
        }

        $crate::utils::dispatch_cpu_all(__TestAllCpuLevelsImpl);
    }};
}

#[cfg(test)]
pub(crate) use test_all_cpu_levels;
