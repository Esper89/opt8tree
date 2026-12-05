use std::{fmt, ops};
use crate::utils::simd::*;

/// An [axis-aligned bounding box][AABB] in a vector space.
///
/// Contains all points in the vector space between a particular minimum point and maximum point.
///
/// [AABB]: https://en.wikipedia.org/wiki/Minimum_bounding_box#Axis-aligned_minimum_bounding_box
#[derive(Eq, PartialEq, Ord, PartialOrd, Hash, bytemuck::AnyBitPattern)]
#[repr(C)]
pub struct Aabb<T: Vector> {
    min: T,
    max: T,
}

impl<T: Vector> Aabb<T> {
    /// Create an axis-aligned bounding box that contains a single point.
    #[inline(always)]
    pub const fn new(point: T) -> Self {
        Aabb { min: point, max: point }
    }

    /// Expand this axis-aligned bounding box to contain an additional point.
    #[inline(always)]
    pub fn expand(self, point: T) -> Self {
        Aabb {
            min: self.min.min_impl(point),
            max: self.max.max_impl(point),
        }
    }

    /// Create an axis-aligned bounding box from a minimum point and a maximum point without
    /// checking that the coordinates of the points are each in the right order.
    ///
    /// Each coordinate of `min` must not be greater than the respective coordinate of `max`, and
    /// each coordinate of `max` must not be less than the respective coordinate of `min`.
    #[inline(always)]
    pub const fn new_unchecked(min: T, max: T) -> Self {
        Aabb { min, max }
    }

    /// The minimum point of this bounding box.
    ///
    /// Guaranteed to be no greater than [`max`](Aabb::max).
    #[inline(always)]
    pub const fn min(self) -> T { self.min }

    /// The maximum point of this bounding box.
    ///
    /// Guaranteed to be no less than [`min`](Aabb::min).
    #[inline(always)]
    pub const fn max(self) -> T { self.max }
}

impl<T: Vector> fmt::Debug for Aabb<T> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("Aabb")
            .field("min", &self.min)
            .field("max", &self.max)
            .finish()
    }
}

impl<T: Vector> fmt::Display for Aabb<T> where T: fmt::Display {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let Aabb { min, max } = self;
        write!(f, "[{min}, {max}]")
    }
}

impl<T: Vector> Copy for Aabb<T> { }
impl<T: Vector> Clone for Aabb<T> { fn clone(&self) -> Self { *self } }

// SAFETY: `Aabb` contains no padding.
unsafe impl<T: Vector> bytemuck::NoUninit for Aabb<T> where T: bytemuck::NoUninit { }

impl<T: Vector + ExtractToken> ExtractToken for Aabb<T> {
    type S = T::S;
    fn token(&self) -> T::S { self.min.token() }
}

/// A fixed-length [vector] in a coordinate space.
///
/// [vector]: https://en.wikipedia.org/wiki/Euclidean_vector
pub trait Vector: Copy + fmt::Debug + Send + Sync + 'static + seal_vector::Sealed {
    /// The type of coordinates used by this vector.
    type Element: Element;
}

pub(crate) use seal_vector::Sealed as VectorSealed;
mod seal_vector {
    pub trait Sealed {
        fn min_impl(self, other: Self) -> Self;
        fn max_impl(self, other: Self) -> Self;
    }
}

/// A three-dimensional [vector] of elements.
///
/// [vector]: https://en.wikipedia.org/wiki/Euclidean_vector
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
    /// Create a vector from its coordinates.
    #[inline(always)]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Vector3 { x, y, z }
    }

    /// Create a vector from a single value that becomes each of its coordinates.
    #[inline(always)]
    pub const fn splat(n: T) -> Self {
        Vector3::new(n, n, n)
    }

    /// Create a vector from an array of its coordinates.
    #[inline(always)]
    pub const fn from_array([x, y, z]: [T; 3]) -> Self { Vector3 { x, y, z } }

    /// Convert a vector into an array of its coordinates.
    #[inline(always)]
    pub const fn to_array(self) -> [T; 3] { [self.x, self.y, self.z] }

    /// Create a vector from the minimum coordinates of two vectors.
    #[inline(always)]
    pub fn min(self, other: Self) -> Self { self.min_impl(other) }

    /// Create a vector from the maximum coordinates of two vectors.
    #[inline(always)]
    pub fn max(self, other: Self) -> Self { self.max_impl(other) }

    /// Create a vector by applying a function to each coordinate of this vector.
    #[inline(always)]
    pub fn map<U: Element>(self, mut f: impl FnMut(T) -> U) -> Vector3<U> {
        Vector3 {
            x: f(self.x),
            y: f(self.y),
            z: f(self.z),
        }
    }
}

impl<T: Element> Vector for Vector3<T> {
    type Element = T;
}

impl<T: Element> VectorSealed for Vector3<T> {
    #[inline(always)]
    fn min_impl(self, other: Self) -> Self {
        Vector3::new(
            self.x.min_impl(other.x),
            self.y.min_impl(other.y),
            self.z.min_impl(other.z),
        )
    }

    #[inline(always)]
    fn max_impl(self, other: Self) -> Self {
        Vector3::new(
            self.x.max_impl(other.x),
            self.y.max_impl(other.y),
            self.z.max_impl(other.z),
        )
    }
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
    #[inline(always)]
    fn from(array: [T; 3]) -> Self { Vector3::from_array(array) }
}

impl<T: Element> From<Vector3<T>> for [T; 3] {
    #[inline(always)]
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

macro_rules! impl_numtraits_simple_binary {
    ($($tr:ident::$func:ident),* $(,)?) => {$(
        impl<T: Element> num_traits::$tr for Vector3<T>
        where T: num_traits::$tr {
            #[inline(always)]
            fn $func(&self, v: &Self) -> Self {
                Vector3 {
                    x: num_traits::$tr::$func(&self.x, &v.x),
                    y: num_traits::$tr::$func(&self.y, &v.y),
                    z: num_traits::$tr::$func(&self.z, &v.z),
                }
            }
        }
    )*};
}
impl_numtraits_simple_binary!(
    SaturatingAdd::saturating_add, SaturatingSub::saturating_sub, SaturatingMul::saturating_mul,
    WrappingAdd::wrapping_add, WrappingSub::wrapping_sub, WrappingMul::wrapping_mul,
);

impl<T: Element + ExtractToken> ExtractToken for Vector3<T> {
    type S = T::S;
    fn token(&self) -> T::S { self.x.token() }
}

/// An element of a vector.
///
/// Indicates types that are allowed as the element type of a [`Vector`].
pub trait Element: Copy + fmt::Debug + Send + Sync + 'static + seal_element::Sealed { }

use seal_element::Sealed as ElementSealed;
mod seal_element {
    pub trait Sealed: Sized {
        fn min_impl(self, other: Self) -> Self;
        fn max_impl(self, other: Self) -> Self;
    }
}

macro_rules! impl_element_prim {
    ($($t:ident),* $(,)?) => {$(
        impl Element for $t { }
        impl ElementSealed for $t {
            fn min_impl(self, other: Self) -> Self { self.min(other) }
            fn max_impl(self, other: Self) -> Self { self.max(other) }
        }
    )*};
}
impl_element_prim!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, bool, f32, f64);

macro_rules! impl_element_simd {
    ($($t:ident),* $(,)?) => {$(
        impl<S: Simd> Element for $t<S> { }
        impl<S: Simd> ElementSealed for $t<S> {
            #[inline(always)]
            fn min_impl(self, other: Self) -> Self { self.min(other) }

            #[inline(always)]
            fn max_impl(self, other: Self) -> Self { self.max(other) }
        }
    )*};
}
impl_element_simd!(
    u8x16, u8x32, u8x64, u16x8, u16x16, u16x32, u32x4, u32x8, u32x16, u64x2, u64x4, u64x8,
    i8x16, i8x32, i8x64, i16x8, i16x16, i16x32, i32x4, i32x8, i32x16, i64x2, i64x4, i64x8,
    f32x4, f32x8, f32x16, f64x2, f64x4, f64x8,
);

macro_rules! impl_element_simd_mask {
    ($($t:ident),* $(,)?) => {$(
        impl<S: Simd> Element for $t<S> { }
        impl<S: Simd> ElementSealed for $t<S> {
            #[inline(always)]
            fn min_impl(self, other: Self) -> Self { self & other }

            #[inline(always)]
            fn max_impl(self, other: Self) -> Self { self | other }
        }
    )*};
}
impl_element_simd_mask!(
    mask8x16, mask8x32, mask8x64, mask16x8, mask16x16, mask16x32,
    mask32x4, mask32x8, mask32x16, mask64x2, mask64x4, mask64x8,
);
