use std::{fmt, ops};
use crate::utils::simd::*;

/// A three-dimensional vector of elements.
#[derive(Eq, PartialEq, Ord, PartialOrd, Hash, Default, bytemuck::AnyBitPattern)]
#[repr(C)]
pub struct Vector3<T: Element> {
    /// The X coordinate of this vector.
    pub x: T,

    /// The Y coordinate of this vector.
    pub y: T,

    /// The Z coordinate of this vector.
    pub z: T,
}

impl<T: Element> Vector3<T> {
    /// Create a vector from its X, Y, and Z coordinates.
    #[inline(always)]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Vector3 { x, y, z }
    }

    /// Create a vector from a single value that becomes each of its coordinates.
    #[inline(always)]
    pub const fn splat(n: T) -> Self {
        Vector3::new(n, n, n)
    }

    /// Create a vector from an array of its X, Y, and Z coordinates.
    pub const fn from_array([x, y, z]: [T; 3]) -> Self { Vector3 { x, y, z } }

    /// Convert a vector into an array of its X, Y, and Z coordinates.
    pub const fn to_array(self) -> [T; 3] { [self.x, self.y, self.z] }
}

impl<T: Element> fmt::Debug for Vector3<T> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("Vector3")
            .field("x", &self.x)
            .field("y", &self.y)
            .field("z", &self.z)
            .finish()
    }
}

impl<T: Element> fmt::Display for Vector3<T> where T: fmt::Display {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let Vector3 { x, y, z } = self;
        write!(f, "({x}, {y}, {z})")
    }
}

impl<T: Element> Copy for Vector3<T> { }
impl<T: Element> Clone for Vector3<T> { fn clone(&self) -> Self { *self } }

// SAFETY: `Vector3` contains no padding.
unsafe impl<T: Element> bytemuck::NoUninit for Vector3<T> where T: bytemuck::NoUninit { }

impl<T: Element> From<[T; 3]> for Vector3<T> {
    fn from(array: [T; 3]) -> Self { Vector3::from_array(array) }
}

impl<T: Element> From<Vector3<T>> for [T; 3] {
    fn from(vector: Vector3<T>) -> Self { vector.to_array() }
}

macro_rules! impl_ops_unary {
    ($($tr:ident::$func:ident),* $(,)?) => {$(
        impl<T: Element> ops::$tr for Vector3<T>
        where T: ops::$tr<Output: Element> {
            type Output = Vector3<T::Output>;

            #[inline(always)]
            fn $func(self) -> Self::Output {
                Vector3 {
                    x: ops::$tr::$func(self.x),
                    y: ops::$tr::$func(self.y),
                    z: ops::$tr::$func(self.z),
                }
            }
        }
    )*};
}
impl_ops_unary!(Neg::neg, Not::not);

macro_rules! impl_ops_binary {
    ($($tr:ident::$func:ident),* $(,)?) => {$(
        impl<T: Element, U: Element> ops::$tr<Vector3<U>> for Vector3<T>
        where T: ops::$tr<U, Output: Element> {
            type Output = Vector3<T::Output>;

            #[inline(always)]
            fn $func(self, rhs: Vector3<U>) -> Self::Output {
                Vector3 {
                    x: ops::$tr::$func(self.x, rhs.x),
                    y: ops::$tr::$func(self.y, rhs.y),
                    z: ops::$tr::$func(self.z, rhs.z),
                }
            }
        }

        impl<T: Element, U: Element> ops::$tr<U> for Vector3<T>
        where T: ops::$tr<U, Output: Element> {
            type Output = Vector3<<T as ops::$tr<U>>::Output>;

            #[inline(always)]
            fn $func(self, rhs: U) -> Self::Output {
                Vector3 {
                    x: ops::$tr::$func(self.x, rhs),
                    y: ops::$tr::$func(self.y, rhs),
                    z: ops::$tr::$func(self.z, rhs),
                }
            }
        }
    )*};
}
impl_ops_binary!(
    Add::add, Sub::sub, Mul::mul, Div::div, Rem::rem, BitAnd::bitand, BitOr::bitor, BitXor::bitxor,
    Shl::shl, Shr::shr,
);

macro_rules! impl_ops_assign {
    ($($tr:ident::$func:ident),* $(,)?) => {$(
        impl<T: Element, U: Element> ops::$tr<Vector3<U>> for Vector3<T>
        where T: ops::$tr<U> {
            #[inline(always)]
            fn $func(&mut self, rhs: Vector3<U>) {
                ops::$tr::$func(&mut self.x, rhs.x);
                ops::$tr::$func(&mut self.y, rhs.y);
                ops::$tr::$func(&mut self.z, rhs.z);
            }
        }

        impl<T: Element, U: Element> ops::$tr<U> for Vector3<T>
        where T: ops::$tr<U> {
            #[inline(always)]
            fn $func(&mut self, rhs: U) {
                ops::$tr::$func(&mut self.x, rhs);
                ops::$tr::$func(&mut self.y, rhs);
                ops::$tr::$func(&mut self.z, rhs);
            }
        }
    )*};
}
impl_ops_assign!(
    AddAssign::add_assign, SubAssign::sub_assign, MulAssign::mul_assign, DivAssign::div_assign,
    RemAssign::rem_assign, BitAndAssign::bitand_assign, BitOrAssign::bitor_assign,
    BitXorAssign::bitxor_assign, ShlAssign::shl_assign, ShrAssign::shr_assign,
);

/// An element of a vector.
///
/// Indicates types that are allowed as the element type of [`Vector3`].
pub trait Element: Copy + fmt::Debug + Send + Sync + 'static + seal_element::Sealed { }

use seal_element::Sealed as ElementSealed;
mod seal_element {
    pub trait Sealed { }
}

macro_rules! impl_element {
    ($($t:ident),* $(,)?) => {$(
        impl Element for $t { }
        impl ElementSealed for $t { }
    )*};
}
impl_element!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, bool, f32, f64);

macro_rules! impl_element_simd {
    ($($t:ident),* $(,)?) => {$(
        impl<S: Simd> Element for $t<S> { }
        impl<S: Simd> ElementSealed for $t<S> { }
    )*};
}

impl_element_simd!(
    u8x16, u8x32, u8x64, u16x8, u16x16, u16x32, u32x4, u32x8, u32x16, u64x2, u64x4, u64x8,
    i8x16, i8x32, i8x64, i16x8, i16x16, i16x32, i32x4, i32x8, i32x16, i64x2, i64x4, i64x8,
    mask8x16, mask8x32, mask8x64, mask16x8, mask16x16, mask16x32,
    mask32x4, mask32x8, mask32x16, mask64x2, mask64x4, mask64x8,
    f32x4, f32x8, f32x16, f64x2, f64x4, f64x8,
);
