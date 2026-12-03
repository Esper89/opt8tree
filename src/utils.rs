//! General-purpose tools used by this crate.
//!
//! This module is for code used by this crate that isn't specific to Subnautica terrain modding.

use std::mem::{self, ManuallyDrop};

mod cpu;
mod vector;

pub(crate) mod simd;

pub use cpu::{Cpu, CpuLevel, CpuDispatch, dispatch_cpu, dispatch_cpu_all};
pub use vector::{Aabb, Vector, Vector3, Element};

#[expect(unused)]
pub(crate) use cpu::CpuSealed;

pub(crate) use vector::VectorSealed;

#[cfg(test)]
pub(crate) use cpu::test_all_cpu_levels;

// SAFETY: See `mem::transmute`.
pub(crate) const unsafe fn generic_transmute<T, U>(input: T) -> U {
    debug_assert!(mem::size_of::<T>() == mem::size_of::<U>());

    union Transmute<T, U> {
        input: ManuallyDrop<T>,
        output: ManuallyDrop<U>,
    }

    // SAFETY: Required by contract.
    unsafe { ManuallyDrop::into_inner(Transmute { input: ManuallyDrop::new(input) }.output) }
}

#[expect(unused)]
pub(crate) mod log {
    macro_rules! import_log_levels {
        ($d:tt $($local:ident as $name:ident + $enabled:ident($variant:ident)),* $(,)?) => {$(
            cfg_select! {
                feature = "log" => {
                    macro_rules! $local { ($d ($d arg:tt)+) => { ::log::$name!($d ($d arg)+) }; }
                },
                _ => {
                    macro_rules! $local {
                        ($d ($d arg:tt)+) => { ({ let _  = ::core::format_args!($d ($d arg)+); }) };
                    }
                },
            }
            pub(crate) use $local as $name;

            cfg_select! {
                feature = "log" => {
                    macro_rules! $enabled { () => { ::log::log_enabled!(::log::Level::$variant) }; }
                },
                _ => {
                    macro_rules! $enabled { () => { false }; }
                },
            }
            pub(crate) use $enabled;
        )*};
    }

    import_log_levels!($
        error as error + error_enabled(Error),
        warn_ as warn + warn_enabled(Warn),
        info as info + info_enabled(Info),
        debug as debug + debug_enabled(Debug),
        trace as trace + trace_enabled(Trace),
    );
}
