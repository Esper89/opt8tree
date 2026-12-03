use std::{fmt, hint, iter::FusedIterator, mem, range::Range};
use crate::utils::{Vector3, Vector, VectorSealed};

/// The position of a batch in the world.
///
/// The unit is batches. In-game, these coordinates are relative to the terrain origin, which is at
/// (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::NoUninit, bytemuck::AnyBitPattern,
)]
#[repr(transparent)]
pub struct BatchPos {
    /// The X, Y, and Z coordinates of the batch.
    pub coords: Vector3<i32>,
}

impl BatchPos {
    /// The batch at the terrain origin.
    ///
    /// In-game, this is at (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
    pub const ORIGIN: Self = BatchPos::new(0, 0, 0);

    /// Create a batch position from its coordinates.
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        BatchPos { coords: Vector3::new(x, y, z) }
    }

    /// Apply an octree index to this batch position to get an octree position.
    ///
    /// Returns `None` if the octree would be out of range for [`OctreePos`].
    pub const fn offset_octree(self, octree: BatchOctreeIndex) -> Option<OctreePos> {
        let [bx, by, bz] = self.coords.to_array();
        let [ox, oy, oz] = octree.offset().to_array();

        let [x, y, z] = [bx.checked_mul(5), by.checked_mul(5), bz.checked_mul(5)];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return None };

        let [x, y, z] = [x.checked_add(ox), y.checked_add(oy), z.checked_add(oz)];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return None };

        Some(OctreePos::new(x, y, z))
    }
}

impl fmt::Display for BatchPos {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.coords, f)
    }
}

impl Vector for BatchPos {
    type Element = i32;
}

impl VectorSealed for BatchPos {
    fn min_impl(self, other: Self) -> Self {
        BatchPos { coords: self.coords.min_impl(other.coords) }
    }

    fn max_impl(self, other: Self) -> Self {
        BatchPos { coords: self.coords.max_impl(other.coords) }
    }
}

/// An octree's index within a batch.
///
/// This value is a [`usize`] index guaranteed to be in range 0–124, representing a spatial offset
/// of (0, 0, 0) to (4, 4, 4).
///
/// The octrees in a batch are indexed in Z-Y-X order, like so:
///
/// | `idx` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | … | 124 |
/// |-------|---|---|---|---|---|---|---|---|---|---|----|----|---|-----|
/// |  `x`  | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0  | 0  | … | 4   |
/// |  `y`  | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 1 | 2  | 2  | … | 4   |
/// |  `z`  | 0 | 1 | 2 | 3 | 4 | 0 | 1 | 2 | 3 | 4 | 0  | 1  | … | 4   |
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::NoUninit, bytemuck::CheckedBitPattern, bytemuck::Zeroable,
)]
#[repr(transparent)]
pub struct BatchOctreeIndex(ValidBatchOctreeIndex);

impl BatchOctreeIndex {
    /// The octree index with a numeric value of 0 and a spatial offset of (0, 0, 0).
    pub const MIN: Self = BatchOctreeIndex::new_const::<0>();

    /// The octree index with a numeric value of 124 and a spatial offset of (4, 4, 4).
    pub const MAX: Self = BatchOctreeIndex::new_const::<124>();

    /// Create an octree index from a numeric value.
    ///
    /// Returns `None` if the index is outside range 0–124.
    pub const fn new(idx: usize) -> Option<Self> {
        if idx < 125 {
            // SAFETY: `idx` is in range 0–124.
            unsafe { Some(BatchOctreeIndex::new_unchecked(idx)) }
        } else {
            None
        }
    }

    /// Create an octree index from a constant numeric value.
    ///
    /// Panics at compile-time if the constant numeric value is not a valid octree index in range
    /// 0–124.
    pub const fn new_const<const IDX: usize>() -> Self {
        const {
            match BatchOctreeIndex::new(IDX) {
                Some(off) => off,
                _ => panic!("invalid batch octree index"),
            }
        }
    }

    /// Create an octree index from a numeric value without checking if it's valid.
    ///
    /// # Safety
    ///
    /// `idx` must be in range 0–124.
    pub const unsafe fn new_unchecked(idx: usize) -> Self {
        // SAFETY: Guaranteed by safety contract.
        let idx = unsafe { mem::transmute::<usize, ValidBatchOctreeIndex>(idx) };
        BatchOctreeIndex(idx)
    }

    /// Create an octree index from its positional offset relative to the start of the batch.
    ///
    /// Returns `None` if the offset is not in range (0, 0, 0) to (4, 4, 4).
    pub const fn from_offset(offset: Vector3<i32>) -> Option<Self> {
        if offset.x < 5 && offset.y < 5 && offset.z < 5 {
            // SAFETY: `offset.x`, `offset.y`, and `offset.z` are all within range 0–4.
            unsafe { Some(BatchOctreeIndex::from_offset_unchecked(offset)) }
        } else {
            None
        }
    }

    /// Create an octree index from its positional offset relative to the start of the batch
    /// without checking if it's valid.
    ///
    /// # Safety
    ///
    /// The offset must be in range (0, 0, 0) to (4, 4, 4).
    pub const unsafe fn from_offset_unchecked(offset: Vector3<i32>) -> Self {
        let [x, y, z] = offset.to_array();

        debug_assert!(x < 5 && y < 5 && z < 5);
        let [x, y, z] = [x as usize, y as usize, z as usize];

        // SAFETY: `x`, `y`, and `z` are all within range 0–4 per safety contract, and 4 × 25 + 4 ×
        // 5 + 4 = 124, which is within range 0–124.
        unsafe { BatchOctreeIndex::new_unchecked(x * 25 + y * 5 + z) }
    }

    /// The index of this octree in the batch.
    ///
    /// Guaranteed to be in range 0–124.
    #[inline(always)]
    pub const fn idx(self) -> usize {
        let idx = self.0 as usize;

        // SAFETY: `idx` is always in range 0–124. This is already a strict soundness requirement
        // here; we are just helping the optimizer a little.
        unsafe { hint::assert_unchecked(idx < 125); }

        idx
    }

    /// The positional offset of this octree relative to the start of the batch.
    ///
    /// Guaranteed to be from (0, 0, 0) to (4, 4, 4).
    pub const fn offset(self) -> Vector3<i32> {
        const fn calc_offset(idx: usize) -> Vector3<u8> {
            Vector3::new((idx / 25) as u8, (idx % 25 / 5) as u8, (idx % 5) as u8)
        }

        static TABLE: [Vector3<u8>; 125] = seq_macro::seq!(N in 0..125 {
            [#(const { calc_offset(N) },)*]
        });

        let Vector3 { x, y, z } = TABLE[self.idx()];
        Vector3::new(x as i32, y as i32, z as i32)
    }

    /// Iterate over all octree indices between two values, including both the start and end index.
    pub fn iter_range_inclusive(self, last: Self) -> impl DoubleEndedIterator<Item = Self> +
        ExactSizeIterator + FusedIterator + Clone
    {
        (Range { start: self.idx(), end: last.idx() + 1 }).into_iter().map(|idx| {
            // SAFETY: All values of `idx` are in range for this type.
            unsafe { BatchOctreeIndex::new_unchecked(idx) }
        })
    }

    /// Iterate over all octree indices, 0–124.
    pub fn iter_all() -> impl DoubleEndedIterator<Item = Self> +
        ExactSizeIterator + FusedIterator + Clone
    {
        (Range { start: 0, end: 125 }).into_iter().map(|idx| {
            // SAFETY: `idx` is in range 0–124.
            unsafe { BatchOctreeIndex::new_unchecked(idx) }
        })
    }
}

impl fmt::Display for BatchOctreeIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.offset(), f)
    }
}

impl Vector for BatchOctreeIndex {
    type Element = i32;
}

impl VectorSealed for BatchOctreeIndex {
    fn min_impl(self, other: Self) -> Self {
        let offset = self.offset().min(other.offset());

        // SAFETY: Each coordinate of `offset` is within range for `BatchOctreeIndex`.
        unsafe { BatchOctreeIndex::from_offset_unchecked(offset) }
    }

    fn max_impl(self, other: Self) -> Self {
        let offset = self.offset().max(other.offset());

        // SAFETY: Each coordinate of `offset` is within range for `BatchOctreeIndex`.
        unsafe { BatchOctreeIndex::from_offset_unchecked(offset) }
    }
}

// SAFETY: `BatchOctreeIndex` is a `usize` that must be in range 0–124.
unsafe impl bytemuck::Contiguous for BatchOctreeIndex {
    type Int = usize;
    const MIN_VALUE: usize = 0;
    const MAX_VALUE: usize = 124;
}

seq_macro::seq!(N in 0..125 {
    #[derive(
        Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
        bytemuck::NoUninit, bytemuck::CheckedBitPattern, bytemuck::Contiguous, bytemuck::Zeroable,
    )]
    #[repr(usize)]
    enum ValidBatchOctreeIndex { #[default] #(_~N = N,)* }
});

impl fmt::Debug for ValidBatchOctreeIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Debug::fmt(&(*self as usize), f)
    }
}

impl fmt::Display for ValidBatchOctreeIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&(*self as usize), f)
    }
}

/// The position of an octree in the world.
///
/// The unit is octrees. In-game, these coordinates are relative to the terrain origin, which is at
/// (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::NoUninit, bytemuck::AnyBitPattern,
)]
#[repr(transparent)]
pub struct OctreePos {
    /// The X, Y, and Z coordinates of the octree.
    pub coords: Vector3<i32>,
}

impl OctreePos {
    /// The octree at the terrain origin.
    ///
    /// In-game, this is at (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
    pub const ORIGIN: Self = OctreePos::new(0, 0, 0);

    /// Create an octree position from its coordinates.
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        OctreePos { coords: Vector3::new(x, y, z) }
    }

    /// Convert this octree position into a batch position and an octree index.
    pub const fn into_batch_index(self) -> (BatchPos, BatchOctreeIndex) {
        let [x, y, z] = self.coords.to_array();
        let [bx, by, bz] = [x.div_euclid(5), y.div_euclid(5), z.div_euclid(5)];
        let [ox, oy, oz] = [x.rem_euclid(5), y.rem_euclid(5), z.rem_euclid(5)];

        let batch = BatchPos::new(bx, by, bz);

        // SAFETY: `ox`, `oy`, and `oz` are all within range 0–4.
        let octree = unsafe { BatchOctreeIndex::from_offset_unchecked(Vector3::new(ox, oy, oz)) };

        (batch, octree)
    }

    /// Apply a voxel index to this octree position to get a voxel position.
    ///
    /// Returns `None` if the voxel would be out of range for [`VoxelPos`].
    pub const fn offset_voxel(self, voxel: OctreeVoxelIndex) -> Option<VoxelPos> {
        let [ox, oy, oz] = self.coords.to_array();
        let [vx, vy, vz] = voxel.offset().to_array();

        let [x, y, z] = [ox.checked_mul(32), oy.checked_mul(32), oz.checked_mul(32)];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return None };

        let [x, y, z] = [x + vx, y + vy, z + vz];
        Some(VoxelPos::new(x, y, z))
    }
}

impl fmt::Display for OctreePos {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.coords, f)
    }
}

impl Vector for OctreePos {
    type Element = i32;
}

impl VectorSealed for OctreePos {
    fn min_impl(self, other: Self) -> Self {
        OctreePos { coords: self.coords.min_impl(other.coords) }
    }

    fn max_impl(self, other: Self) -> Self {
        OctreePos { coords: self.coords.max_impl(other.coords) }
    }
}

/// A voxel's index within an octree.
///
/// This value is a [`usize`] index guaranteed to be in range 0–32 767, representing a spatial
/// offset of (0, 0, 0) to (31, 31, 31).
///
/// The voxels in an octree are indexed along a [Z-order curve].
///
/// [Z-order curve]: https://en.wikipedia.org/wiki/Z-order_curve
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::NoUninit, bytemuck::CheckedBitPattern, bytemuck::Zeroable,
)]
#[repr(transparent)]
pub struct OctreeVoxelIndex(ValidOctreeVoxelIndex);

impl OctreeVoxelIndex {
    /// The voxel index with a numeric value of 0 and a spatial offset of (0, 0, 0).
    pub const MIN: Self = OctreeVoxelIndex::new_const::<0>();

    /// The voxel index with a numeric value of 32 767 and a spatial offset of (31, 31, 31).
    pub const MAX: Self = OctreeVoxelIndex::new_const::<32_767>();

    /// Create a voxel index from a numeric value.
    ///
    /// Returns `None` if the index is outside range 0–32 767.
    pub const fn new(idx: usize) -> Option<Self> {
        if idx < 32_768 {
            // SAFETY: `idx` is in range 0–32 767.
            unsafe { Some(OctreeVoxelIndex::new_unchecked(idx)) }
        } else {
            None
        }
    }

    /// Create a voxel index from a constant numeric value.
    ///
    /// Panics at compile-time if the constant numeric value is not a valid voxel index in range
    /// 0–32 767.
    pub const fn new_const<const IDX: usize>() -> Self {
        const {
            match OctreeVoxelIndex::new(IDX) {
                Some(off) => off,
                _ => panic!("invalid octree voxel index"),
            }
        }
    }

    /// Create a voxel index from a numeric value without checking if it's valid.
    ///
    /// # Safety
    ///
    /// `idx` must be in range 0–32 767.
    pub const unsafe fn new_unchecked(idx: usize) -> Self {
        // SAFETY: Guaranteed by safety contract.
        let idx = unsafe { mem::transmute::<usize, ValidOctreeVoxelIndex>(idx) };
        OctreeVoxelIndex(idx)
    }

    /// Create a voxel index from its positional offset relative to the start of the octree.
    ///
    /// Returns `None` if the offset is not in range (0, 0, 0) to (31, 31, 31).
    #[inline(always)]
    pub const fn from_offset(offset: Vector3<i32>) -> Option<Self> {
        if offset.x < 32 && offset.y < 32 && offset.z < 32 {
            // SAFETY: `offset.x`, `offset.y`, and `offset.z` are all within range 0–31.
            unsafe { Some(OctreeVoxelIndex::from_offset_unchecked(offset)) }
        } else {
            None
        }
    }

    /// Create a voxel index from its positional offset relative to the start of the octree without
    /// checking if it's valid.
    ///
    /// # Safety
    ///
    /// The offset must be in range (0, 0, 0) to (31, 31, 31).
    #[inline(always)]
    pub const unsafe fn from_offset_unchecked(offset: Vector3<i32>) -> Self {
        let [x, y, z] = offset.to_array();
        let [x, y, z] = [x as usize, y as usize, z as usize];

        // FIXME: use `deposit_bits` when it's stabilized
        /*
        let idx =
            x.deposit_bits(0b100_100_100_100_100) |
            y.deposit_bits(0b010_010_010_010_010) |
            z.deposit_bits(0b001_001_001_001_001);
        */

        #[expect(clippy::identity_op)]
        let idx =
            (z & 0b00001) << 0 |
            (z & 0b00010) << 2 |
            (z & 0b00100) << 4 |
            (z & 0b01000) << 6 |
            (z & 0b10000) << 8 |

            (y & 0b00001) << 1 |
            (y & 0b00010) << 3 |
            (y & 0b00100) << 5 |
            (y & 0b01000) << 7 |
            (y & 0b10000) << 9 |

            (x & 0b00001) << 2 |
            (x & 0b00010) << 4 |
            (x & 0b00100) << 6 |
            (x & 0b01000) << 8 |
            (x & 0b10000) << 10;

        // SAFETY: The maximum possible value of `idx` is 2¹⁵ − 1 = 32 767 which is within the
        // required range 0–32 767.
        unsafe { OctreeVoxelIndex::new_unchecked(idx) }
    }

    /// The index of this voxel in its octree along a [Z-order curve].
    ///
    /// Guaranteed to be in range 0–32 767.
    ///
    /// [Z-order curve]: https://en.wikipedia.org/wiki/Z-order_curve
    #[inline(always)]
    pub const fn idx(self) -> usize {
        let idx = self.0 as usize;

        // SAFETY: `idx` is always in range 0–32 767. This is already a strict soundness requirement
        // here; we are just helping the optimizer a little.
        unsafe { hint::assert_unchecked(idx < 32_768); }

        idx
    }

    /// The positional offset of this voxel relative to the start of the octree.
    ///
    /// Guaranteed to be from (0, 0, 0) to (31, 31, 31).
    #[inline(always)]
    pub const fn offset(self) -> Vector3<i32> {
        // FIXME: use `extract_bits` when it's stabilized
        /*
        let idx = self.idx() as u32;
        Vector3::new(
            idx.extract_bits(0b100_100_100_100_100) as i32,
            idx.extract_bits(0b010_010_010_010_010) as i32,
            idx.extract_bits(0b001_001_001_001_001) as i32,
        )
        */

        let idx = self.idx() as i32;

        #[expect(clippy::identity_op)]
        Vector3::new(
            (idx >> 2 & 0b00001) |
            (idx >> 4 & 0b00010) |
            (idx >> 6 & 0b00100) |
            (idx >> 8 & 0b01000) |
            (idx >> 10 & 0b10000),

            (idx >> 1 & 0b00001) |
            (idx >> 3 & 0b00010) |
            (idx >> 5 & 0b00100) |
            (idx >> 7 & 0b01000) |
            (idx >> 9 & 0b10000),

            (idx >> 0 & 0b00001) |
            (idx >> 2 & 0b00010) |
            (idx >> 4 & 0b00100) |
            (idx >> 6 & 0b01000) |
            (idx >> 8 & 0b10000),
        )
    }

    /// Iterate over all voxel indices between two values, including both the start and end index.
    pub fn iter_range_inclusive(self, last: Self) -> impl DoubleEndedIterator<Item = Self> +
        ExactSizeIterator + FusedIterator + Clone
    {
        (Range { start: self.idx(), end: last.idx() + 1 }).into_iter().map(|idx| {
            // SAFETY: All values of `idx` are in range for this type.
            unsafe { OctreeVoxelIndex::new_unchecked(idx) }
        })
    }

    /// Iterate over all voxel indices, 0–32 767.
    pub fn iter_all() -> impl DoubleEndedIterator<Item = Self> +
        ExactSizeIterator + FusedIterator + Clone
    {
        OctreeVoxelIndex::iter_range_inclusive(OctreeVoxelIndex::MIN, OctreeVoxelIndex::MAX)
    }
}

impl fmt::Display for OctreeVoxelIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.offset(), f)
    }
}

impl Vector for OctreeVoxelIndex {
    type Element = i32;
}

impl VectorSealed for OctreeVoxelIndex {
    #[inline(always)]
    fn min_impl(self, other: Self) -> Self {
        let idx =
            (self.idx() & 0b100_100_100_100_100).min(other.idx() & 0b100_100_100_100_100) |
            (self.idx() & 0b010_010_010_010_010).min(other.idx() & 0b010_010_010_010_010) |
            (self.idx() & 0b001_001_001_001_001).min(other.idx() & 0b001_001_001_001_001);

        // SAFETY: The maximum possible value of `idx` is 2¹⁵ − 1 = 32 767 which is within the
        // required range 0–32 767.
        unsafe { OctreeVoxelIndex::new_unchecked(idx) }
    }

    #[inline(always)]
    fn max_impl(self, other: Self) -> Self {
        let idx =
            (self.idx() & 0b100_100_100_100_100).max(other.idx() & 0b100_100_100_100_100) |
            (self.idx() & 0b010_010_010_010_010).max(other.idx() & 0b010_010_010_010_010) |
            (self.idx() & 0b001_001_001_001_001).max(other.idx() & 0b001_001_001_001_001);

        // SAFETY: The maximum possible value of `idx` is 2¹⁵ − 1 = 32 767 which is within the
        // required range 0–32 767.
        unsafe { OctreeVoxelIndex::new_unchecked(idx) }
    }
}

// SAFETY: `OctreeVoxelIndex` is a `usize` that must be in range 0–32 767.
unsafe impl bytemuck::Contiguous for OctreeVoxelIndex {
    type Int = usize;
    const MIN_VALUE: usize = 0;
    const MAX_VALUE: usize = 32_767;
}

seq_macro::seq!(N in 0..32_768 {
    #[derive(
        Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
        bytemuck::NoUninit, bytemuck::CheckedBitPattern, bytemuck::Contiguous, bytemuck::Zeroable,
    )]
    #[repr(usize)]
    enum ValidOctreeVoxelIndex { #[default] #(_~N = N,)* }
});

impl fmt::Debug for ValidOctreeVoxelIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Debug::fmt(&(*self as usize), f)
    }
}

impl fmt::Display for ValidOctreeVoxelIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&(*self as usize), f)
    }
}

/// The position of a voxel in the world.
///
/// The unit is voxels. In-game, these coordinates are relative to the terrain origin, which is at
/// (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::NoUninit, bytemuck::AnyBitPattern,
)]
#[repr(transparent)]
pub struct VoxelPos {
    /// The X, Y, and Z coordinates of the voxel.
    pub coords: Vector3<i32>,
}

impl VoxelPos {
    /// The voxel at the terrain origin.
    ///
    /// In-game, this is at (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
    pub const ORIGIN: Self = VoxelPos::new(0, 0, 0);

    /// Create a voxel position from its coordinates.
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        VoxelPos { coords: Vector3::new(x, y, z) }
    }

    /// Convert this voxel position into an octree position and a voxel index.
    #[inline(always)]
    pub const fn into_octree_index(self) -> (OctreePos, OctreeVoxelIndex) {
        let [x, y, z] = self.coords.to_array();
        let [ox, oy, oz] = [x.div_euclid(32), y.div_euclid(32), z.div_euclid(32)];
        let [vx, vy, vz] = [x.rem_euclid(32), y.rem_euclid(32), z.rem_euclid(32)];

        let octree = OctreePos::new(ox, oy, oz);

        // SAFETY: `vx`, `vy`, and `vz` are all within range 0–31.
        let voxel = unsafe { OctreeVoxelIndex::from_offset_unchecked(Vector3::new(vx, vy, vz)) };

        (octree, voxel)
    }
}

impl fmt::Display for VoxelPos {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.coords, f)
    }
}

impl Vector for VoxelPos {
    type Element = i32;
}

impl VectorSealed for VoxelPos {
    fn min_impl(self, other: Self) -> Self {
        VoxelPos { coords: self.coords.min_impl(other.coords) }
    }

    fn max_impl(self, other: Self) -> Self {
        VoxelPos { coords: self.coords.max_impl(other.coords) }
    }
}

/// The position of an object in the world, in the in-game Unity engine coordinate space.
///
/// The unit is meters or voxels. In-game, these coordinates are relative to the Unity coordinate
/// space origin, which is at (+2048.0, +3040.0, +2048.0) relative to the terrain origin.
///
/// Be cautious of floating-point precision issues using this type.
#[derive(
    Debug, Copy, Clone, PartialEq, PartialOrd, Default,
    bytemuck::NoUninit, bytemuck::AnyBitPattern,
)]
#[repr(transparent)]
pub struct UnityPos {
    /// The X, Y, and Z coordinates of the object in Unity coordinate space.
    pub coords: Vector3<f32>,
}

impl UnityPos {
    /// The Unity coordinate space origin.
    ///
    /// In-game, this is at (0.0, 0.0, 0.0) to the engine, which is at (+2048.0, +3040.0, +2048.0)
    /// relative to the terrain origin.
    pub const UNITY_ORIGIN: Self = UnityPos::new(0.0, 0.0, 0.0);

    /// The terrain origin.
    ///
    /// In-game, this is at (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
    pub const TERRAIN_ORIGIN: Self = UnityPos::new(2048.0, 3040.0, 2048.0);

    /// Create a Unity position from its coordinates.
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        UnityPos { coords: Vector3::new(x, y, z) }
    }

    /// Convert this Unity position into a voxel position and a fractional offset.
    ///
    /// The voxel position is `None` if it would be out of range for [`VoxelPos`]. Each coordinate
    /// of the fractional offset is in range [0.0, +1.0).
    pub const fn into_voxel_offset(self) -> (Option<VoxelPos>, Vector3<f32>) {
        let [x, y, z] = self.coords.to_array();
        let offset = Vector3::new(x - x.floor(), y - y.floor(), z - z.floor());

        let [x, y, z] = [f32_to_i32(x.floor()), f32_to_i32(y.floor()), f32_to_i32(z.floor())];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return (None, offset) };

        let [vx, vy, vz] = [x.checked_add(2048), y.checked_add(3040), z.checked_add(2048)];
        let [Some(vx), Some(vy), Some(vz)] = [vx, vy, vz] else { return (None, offset) };

        (Some(VoxelPos::new(vx, vy, vz)), offset)
    }
}

impl fmt::Display for UnityPos {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.coords, f)
    }
}

impl Vector for UnityPos {
    type Element = i32;
}

impl VectorSealed for UnityPos {
    fn min_impl(self, other: Self) -> Self {
        UnityPos { coords: self.coords.min_impl(other.coords) }
    }

    fn max_impl(self, other: Self) -> Self {
        UnityPos { coords: self.coords.max_impl(other.coords) }
    }
}

const fn f32_to_i32(value: f32) -> Option<i32> {
    if value >= i32::MIN as f32 && value < i32::MAX as f32 {
        Some(value as i32)
    } else {
        None
    }
}
