use std::{fmt, hint, iter::FusedIterator, mem, range::Range};
use crate::utils::{Vector3, Vector, VectorSealed, Aabb};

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

    /// The minimum possible batch position.
    pub const MIN: Self = BatchPos::new(i32::MIN, i32::MIN, i32::MIN);

    /// The maximum possible batch position.
    pub const MAX: Self = BatchPos::new(i32::MAX, i32::MAX, i32::MAX);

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

impl From<BatchPos> for Vector3<i32> {
    fn from(pos: BatchPos) -> Vector3<i32> { pos.coords }
}

impl From<Vector3<i32>> for BatchPos {
    fn from(coords: Vector3<i32>) -> BatchPos { BatchPos { coords } }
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

    /// The minimum possible octree position.
    pub const MIN: Self = OctreePos::new(i32::MIN, i32::MIN, i32::MIN);

    /// The maximum possible octree position.
    pub const MAX: Self = OctreePos::new(i32::MAX, i32::MAX, i32::MAX);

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
    #[inline(always)]
    pub const fn offset_voxel(self, voxel: VoxelGridIndex) -> Option<VoxelPos> {
        let [ox, oy, oz] = self.coords.to_array();
        let [vx, vy, vz] = voxel.offset().to_array();

        let [x, y, z] = [ox.checked_mul(32), oy.checked_mul(32), oz.checked_mul(32)];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return None };

        let [x, y, z] = [x + vx, y + vy, z + vz];
        Some(VoxelPos::new(x, y, z))
    }

    /// Apply a voxel index to this octree position to get a voxel position, clamping each invalid
    /// coordinate within range.
    #[inline(always)]
    pub const fn offset_voxel_saturating(self, voxel: VoxelGridIndex) -> VoxelPos {
        let [ox, oy, oz] = self.coords.to_array();
        let [vx, vy, vz] = voxel.offset().to_array();

        let [x, y, z] = [ox.saturating_mul(32), oy.saturating_mul(32), oz.saturating_mul(32)];
        let [x, y, z] = [x.saturating_add(vx), y.saturating_add(vy), z.saturating_add(vz)];
        VoxelPos::new(x, y, z)
    }

    /// Clamp an axis-aligned bounding box of voxel positions to this octree to get the voxel grid
    /// indices contained within both this octree and the input bounding box.
    ///
    /// Returns `None` if the input bounding box does not intersect with this octree.
    #[inline(always)]
    pub fn clamp_voxels(self, voxels: Aabb<VoxelPos>) -> Option<Aabb<VoxelGridIndex>> {
        let octree_min = self.offset_voxel(VoxelGridIndex::MIN)?.coords;
        let octree_max = self.offset_voxel(VoxelGridIndex::MAX)?.coords;

        let min = voxels.min().coords.max(octree_min) - octree_min;
        let max = voxels.max().coords.min(octree_max) - octree_min;

        let min = VoxelGridIndex::from_offset(min)?;
        let max = VoxelGridIndex::from_offset(max)?;

        Some(Aabb::new(min).expand(max))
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

impl From<OctreePos> for Vector3<i32> {
    #[inline(always)]
    fn from(pos: OctreePos) -> Vector3<i32> { pos.coords }
}

impl From<Vector3<i32>> for OctreePos {
    #[inline(always)]
    fn from(coords: Vector3<i32>) -> OctreePos { OctreePos { coords } }
}

impl Aabb<OctreePos> {
    /// Convert this axis-aligned bounding box of octree positions into an axis-aligned bounding box
    /// of batch positions.
    #[inline(always)]
    pub const fn into_batches(self) -> Aabb<BatchPos> {
        let (min, _) = self.min().into_batch_index();
        let (max, _) = self.max().into_batch_index();

        Aabb::new_unchecked(min, max)
    }
}

/// An node's index within its octree.
///
/// This value is a [`usize`] index guaranteed to be in a range from 0 to a maximum value that
/// depends on the node level, `LEVEL`. Valid node levels are 0–5. At level 0, there are 32 768
/// valid node indices; at level 5, there is only 1. Each index represents a three-dimensional
/// spatial offset within the octree. See [`MAX`](OctreeNodeIndex::MAX) for more information.
///
/// The nodes at a particular level within an octree are indexed along a [Z-order curve].
///
/// [Z-order curve]: https://en.wikipedia.org/wiki/Z-order_curve
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::NoUninit, bytemuck::Zeroable,
)]
#[repr(transparent)]
pub struct OctreeNodeIndex<const LEVEL: usize>(
    // INVARIANT: `0` is not greater than `MAX.0`.

    ValidLevel0OctreeNodeIndex,
);

enum NodeLevel { Level0, Level1, Level2, Level3, Level4, Level5 }

impl<const LEVEL: usize> OctreeNodeIndex<LEVEL> {
    const LEVEL: NodeLevel = match LEVEL {
        0 => NodeLevel::Level0,
        1 => NodeLevel::Level1,
        2 => NodeLevel::Level2,
        3 => NodeLevel::Level3,
        4 => NodeLevel::Level4,
        5 => NodeLevel::Level5,
        _ => panic!("invalid level constant for octree node index"),
    };

    /// The node index with a numeric value of 0 and a spatial offset of (0, 0, 0).
    pub const MIN: Self = OctreeNodeIndex::new_const::<0>();

    /// The maximum node index, with a numeric value and spatial offset that depend on the node
    /// level.
    ///
    /// | `LEVEL` |  `MAX.idx()` | `MAX.offset()` |
    /// |---------|--------------|----------------|
    /// |    0    |    32 767    |  (31, 31, 31)  |
    /// |    1    |     4 095    |  (15, 15, 15)  |
    /// |    2    |       511    |     (7, 7, 7)  |
    /// |    3    |        63    |     (3, 3, 3)  |
    /// |    4    |         7    |     (1, 1, 1)  |
    /// |    5    |         0    |     (0, 0, 0)  |
    pub const MAX: Self = {
        let max = match Self::LEVEL {
            NodeLevel::Level0 => 32_767,
            NodeLevel::Level1 => 4_095,
            NodeLevel::Level2 => 511,
            NodeLevel::Level3 => 63,
            NodeLevel::Level4 => 7,
            NodeLevel::Level5 => 0,
        };

        // SAFETY: This call defines the maximum bound it must meet, so it is always in bounds. The
        // highest value it could be, 32 767, is in bounds for the target type
        // `ValidLevel0OctreeNodeIndex`.
        unsafe { OctreeNodeIndex::new_unchecked(max) }
    };

    /// Create a node index from a numeric value.
    ///
    /// Returns `None` if the index is outside range 0–[`MAX`](OctreeNodeIndex::MAX).
    pub const fn new(idx: usize) -> Option<Self> {
        if idx <= Self::MAX.idx() {
            // SAFETY: `idx` is in range.
            unsafe { Some(OctreeNodeIndex::new_unchecked(idx)) }
        } else {
            None
        }
    }

    /// Create a node index from a constant numeric value.
    ///
    /// Panics at compile-time if the constant numeric value is not a valid node index in range
    /// 0–[`MAX`](OctreeNodeIndex::MAX).
    #[inline(always)]
    pub const fn new_const<const IDX: usize>() -> Self {
        const {
            match OctreeNodeIndex::new(IDX) {
                Some(idx) => idx,
                _ => panic!("invalid octree node index"),
            }
        }
    }

    /// Create a node index from a numeric value without checking if it's valid.
    ///
    /// # Safety
    ///
    /// `idx` must be in range 0–[`MAX`](OctreeNodeIndex::MAX).
    #[inline(always)]
    pub const unsafe fn new_unchecked(idx: usize) -> Self {
        _ = Self::LEVEL;

        // SAFETY: Guaranteed by safety contract.
        let idx = unsafe { mem::transmute::<usize, ValidLevel0OctreeNodeIndex>(idx) };
        OctreeNodeIndex(idx)
    }

    /// Create a node index from its positional offset relative to the start of the octree.
    ///
    /// Returns `None` if the offset is not in range (0, 0, 0) to [`MAX`](OctreeNodeIndex::MAX).
    #[inline(always)]
    pub const fn from_offset(offset: Vector3<i32>) -> Option<Self> {
        let max = const { Self::MAX.offset() };
        if offset.x <= max.x && offset.y <= max.y && offset.z <= max.z {
            // SAFETY: `offset.x`, `offset.y`, and `offset.z` are all within range.
            unsafe { Some(OctreeNodeIndex::from_offset_unchecked(offset)) }
        } else {
            None
        }
    }

    /// Create a node index from its positional offset relative to the start of the octree, clamping
    /// each invalid coordinate within range.
    #[inline(always)]
    pub const fn from_offset_saturating(offset: Vector3<i32>) -> Self {
        let min = const { Self::MIN.offset() };
        let max = const { Self::MAX.offset() };
        let x = if offset.x < min.x { min.x } else if offset.x > max.x { max.x } else { offset.x };
        let y = if offset.y < min.y { min.y } else if offset.y > max.y { max.y } else { offset.y };
        let z = if offset.z < min.z { min.z } else if offset.z > max.z { max.z } else { offset.z };
        let offset = Vector3::new(x, y, z);

        // SAFETY: `offset` was just clamped to be in range.
        unsafe { OctreeNodeIndex::from_offset_unchecked(offset) }
    }

    /// Create a node index from its positional offset relative to the start of the octree without
    /// checking if it's valid.
    ///
    /// # Safety
    ///
    /// The offset must be in range (0, 0, 0) to [`MAX`](OctreeNodeIndex::MAX).
    #[inline(always)]
    pub const unsafe fn from_offset_unchecked(offset: Vector3<i32>) -> Self {
        let [x, y, z] = offset.to_array();
        let max = const { Self::MAX.offset() };

        // SAFETY: `x`, `y`, and `z` are always in range per safety contract.
        unsafe { hint::assert_unchecked(x <= max.x && y <= max.y && z <= max.z); }

        let [x, y, z] = [x as usize, y as usize, z as usize];

        // FIXME: use `deposit_bits` when it's stabilized
        /*
        let idx =
            x.deposit_bits(Self::X_MASK) |
            y.deposit_bits(Self::Y_MASK) |
            z.deposit_bits(Self::Z_MASK);
        */

        #[expect(clippy::identity_op)]
        let idx = match Self::LEVEL {
            NodeLevel::Level0 =>
                (x & 0b00001) << 2 |
                (x & 0b00010) << 4 |
                (x & 0b00100) << 6 |
                (x & 0b01000) << 8 |
                (x & 0b10000) << 10 |
                (y & 0b00001) << 1 |
                (y & 0b00010) << 3 |
                (y & 0b00100) << 5 |
                (y & 0b01000) << 7 |
                (y & 0b10000) << 9 |
                (z & 0b00001) << 0 |
                (z & 0b00010) << 2 |
                (z & 0b00100) << 4 |
                (z & 0b01000) << 6 |
                (z & 0b10000) << 8,

            NodeLevel::Level1 =>
                (x & 0b0001) << 2 |
                (x & 0b0010) << 4 |
                (x & 0b0100) << 6 |
                (x & 0b1000) << 8 |
                (y & 0b0001) << 1 |
                (y & 0b0010) << 3 |
                (y & 0b0100) << 5 |
                (y & 0b1000) << 7 |
                (z & 0b0001) << 0 |
                (z & 0b0010) << 2 |
                (z & 0b0100) << 4 |
                (z & 0b1000) << 6,

            NodeLevel::Level2 =>
                (x & 0b001) << 2 |
                (x & 0b010) << 4 |
                (x & 0b100) << 6 |
                (y & 0b001) << 1 |
                (y & 0b010) << 3 |
                (y & 0b100) << 5 |
                (z & 0b001) << 0 |
                (z & 0b010) << 2 |
                (z & 0b100) << 4,

            NodeLevel::Level3 =>
                (x & 0b01) << 2 |
                (x & 0b10) << 4 |
                (y & 0b01) << 1 |
                (y & 0b10) << 3 |
                (z & 0b01) << 0 |
                (z & 0b10) << 2,

            NodeLevel::Level4 =>
                (x & 0b1) << 2 |
                (y & 0b1) << 1 |
                (z & 0b1) << 0,

            NodeLevel::Level5 => 0,
        };

        // SAFETY: The maximum possible value of `idx` is within the required range.
        unsafe { OctreeNodeIndex::new_unchecked(idx) }
    }

    pub(crate) const X_MASK: usize = match Self::LEVEL {
        NodeLevel::Level0 => 0b100_100_100_100_100,
        NodeLevel::Level1 => 0b100_100_100_100,
        NodeLevel::Level2 => 0b100_100_100,
        NodeLevel::Level3 => 0b100_100,
        NodeLevel::Level4 => 0b100,
        NodeLevel::Level5 => 0b0,
    };

    pub(crate) const Y_MASK: usize = match Self::LEVEL {
        NodeLevel::Level0 => 0b010_010_010_010_010,
        NodeLevel::Level1 => 0b010_010_010_010,
        NodeLevel::Level2 => 0b010_010_010,
        NodeLevel::Level3 => 0b010_010,
        NodeLevel::Level4 => 0b010,
        NodeLevel::Level5 => 0b0,
    };

    pub(crate) const Z_MASK: usize = match Self::LEVEL {
        NodeLevel::Level0 => 0b001_001_001_001_001,
        NodeLevel::Level1 => 0b001_001_001_001,
        NodeLevel::Level2 => 0b001_001_001,
        NodeLevel::Level3 => 0b001_001,
        NodeLevel::Level4 => 0b001,
        NodeLevel::Level5 => 0b0,
    };

    /// The index of this node in its octree along a [Z-order curve].
    ///
    /// Guaranteed to be in range 0–[`MAX`](OctreeNodeIndex::MAX).
    ///
    /// [Z-order curve]: https://en.wikipedia.org/wiki/Z-order_curve
    #[inline(always)]
    pub const fn idx(self) -> usize {
        let idx = self.0 as usize;

        // SAFETY: `idx` is always in range.
        unsafe { hint::assert_unchecked(idx <= const { Self::MAX.0 as usize }); }

        idx
    }

    /// The positional offset of this node relative to the start of the octree.
    ///
    /// Guaranteed to be from (0, 0, 0) to [`MAX`](OctreeNodeIndex::MAX).
    #[inline(always)]
    pub const fn offset(self) -> Vector3<i32> {
        // FIXME: use `extract_bits` when it's stabilized
        /*
        let idx = self.idx() as u32;
        Vector3::new(
            idx.extract_bits(Self::X_MASK) as i32,
            idx.extract_bits(Self::Y_MASK) as i32,
            idx.extract_bits(Self::Z_MASK) as i32,
        )
        */

        let idx = self.idx() as i32;

        #[expect(clippy::identity_op)]
        match Self::LEVEL {
            NodeLevel::Level0 => Vector3::new(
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
            ),

            NodeLevel::Level1 => Vector3::new(
                (idx >> 2 & 0b0001) |
                (idx >> 4 & 0b0010) |
                (idx >> 6 & 0b0100) |
                (idx >> 8 & 0b1000),
                (idx >> 1 & 0b0001) |
                (idx >> 3 & 0b0010) |
                (idx >> 5 & 0b0100) |
                (idx >> 7 & 0b1000),
                (idx >> 0 & 0b0001) |
                (idx >> 2 & 0b0010) |
                (idx >> 4 & 0b0100) |
                (idx >> 6 & 0b1000),
            ),

            NodeLevel::Level2 => Vector3::new(
                (idx >> 2 & 0b001) |
                (idx >> 4 & 0b010) |
                (idx >> 6 & 0b100),
                (idx >> 1 & 0b001) |
                (idx >> 3 & 0b010) |
                (idx >> 5 & 0b100),
                (idx >> 0 & 0b001) |
                (idx >> 2 & 0b010) |
                (idx >> 4 & 0b100),
            ),

            NodeLevel::Level3 => Vector3::new(
                (idx >> 2 & 0b01) |
                (idx >> 4 & 0b10),
                (idx >> 1 & 0b01) |
                (idx >> 3 & 0b10),
                (idx >> 0 & 0b01) |
                (idx >> 2 & 0b10),
            ),

            NodeLevel::Level4 => Vector3::new(
                idx >> 2 & 0b1,
                idx >> 1 & 0b1,
                idx >> 0 & 0b1,
            ),

            NodeLevel::Level5 => Vector3::new(0, 0, 0),
        }
    }

    /// Convert this node index into a voxel grid index.
    #[inline(always)]
    pub const fn to_voxel(self) -> VoxelGridIndex {
        let idx = self.idx() * const { 8usize.pow(LEVEL as u32) };

        // SAFETY: `idx` is always in range for a voxel grid index.
        unsafe { VoxelGridIndex::new_unchecked(idx) }
    }

    /// Convert this node index into an axis-aligned bounding box of voxel grid indices.
    #[inline(always)]
    pub const fn to_voxel_aabb(self) -> Aabb<VoxelGridIndex> {
        let min = self.idx() * const { 8usize.pow(LEVEL as u32) };
        let max = min + const { 8usize.pow(LEVEL as u32) - 1 };

        // SAFETY: `min` and `max` are always in range for a voxel grid index.
        let (min, max) = unsafe {
            (VoxelGridIndex::new_unchecked(min), VoxelGridIndex::new_unchecked(max))
        };

        Aabb::new_unchecked(min, max)
    }

    /// Iterate over all node indices between two values, including both the start and end index.
    pub fn iter_range_inclusive(self, last: Self) -> impl DoubleEndedIterator<Item = Self> +
        ExactSizeIterator + FusedIterator + Clone
    {
        (Range { start: self.idx(), end: last.idx() + 1 }).into_iter().map(|idx| {
            // SAFETY: All values of `idx` are in range for this type.
            unsafe { OctreeNodeIndex::new_unchecked(idx) }
        })
    }

    /// Iterate over all node indices, 0–[`MAX`](OctreeNodeIndex::MAX).
    pub fn iter_all() -> impl DoubleEndedIterator<Item = Self> +
        ExactSizeIterator + FusedIterator + Clone
    {
        OctreeNodeIndex::iter_range_inclusive(OctreeNodeIndex::MIN, OctreeNodeIndex::MAX)
    }
}

impl<const LEVEL: usize> fmt::Display for OctreeNodeIndex<LEVEL> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.offset(), f)
    }
}

impl<const LEVEL: usize> Vector for OctreeNodeIndex<LEVEL> {
    type Element = i32;
}

impl<const LEVEL: usize> VectorSealed for OctreeNodeIndex<LEVEL> {
    #[inline(always)]
    fn min_impl(self, other: Self) -> Self {
        let idx =
            (self.idx() & Self::X_MASK).min(other.idx() & Self::X_MASK) |
            (self.idx() & Self::Y_MASK).min(other.idx() & Self::Y_MASK) |
            (self.idx() & Self::Z_MASK).min(other.idx() & Self::Z_MASK);

        // SAFETY: The maximum possible value of `idx` is within the required range.
        unsafe { OctreeNodeIndex::new_unchecked(idx) }
    }

    #[inline(always)]
    fn max_impl(self, other: Self) -> Self {
        let idx =
            (self.idx() & Self::X_MASK).max(other.idx() & Self::X_MASK) |
            (self.idx() & Self::Y_MASK).max(other.idx() & Self::Y_MASK) |
            (self.idx() & Self::Z_MASK).max(other.idx() & Self::Z_MASK);

        // SAFETY: The maximum possible value of `idx` is within the required range.
        unsafe { OctreeNodeIndex::new_unchecked(idx) }
    }
}

// SAFETY: `OctreeNodeIndex` is a `usize` that must be in range 0–[`MAX`](OctreeNodeIndex::MAX).
unsafe impl<const LEVEL: usize> bytemuck::Contiguous for OctreeNodeIndex<LEVEL> {
    type Int = usize;
    const MIN_VALUE: usize = 0;
    const MAX_VALUE: usize = Self::MAX.idx();
}

// SAFETY: `OctreeNodeIndex` is a `usize` that must be in range 0–[`MAX`](OctreeNodeIndex::MAX).
unsafe impl<const LEVEL: usize> bytemuck::CheckedBitPattern for OctreeNodeIndex<LEVEL> {
    type Bits = usize;
    fn is_valid_bit_pattern(bits: &usize) -> bool { *bits <= Self::MAX.idx() }
}

seq_macro::seq!(N in 0..32_768 {
    #[derive(
        Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
        bytemuck::NoUninit, bytemuck::CheckedBitPattern, bytemuck::Contiguous, bytemuck::Zeroable,
    )]
    #[repr(usize)]
    enum ValidLevel0OctreeNodeIndex { #[default] #(_~N = N,)* }
});

impl fmt::Debug for ValidLevel0OctreeNodeIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Debug::fmt(&(*self as usize), f)
    }
}

impl fmt::Display for ValidLevel0OctreeNodeIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&(*self as usize), f)
    }
}

/// A voxel's index within its grid.
///
/// This value is a [`usize`] index guaranteed to be in range 0–32 767, representing a spatial
/// offset of (0, 0, 0) to (31, 31, 31).
///
/// The voxels in a grid are indexed along a [Z-order curve].
///
/// [Z-order curve]: https://en.wikipedia.org/wiki/Z-order_curve
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::NoUninit, bytemuck::CheckedBitPattern, bytemuck::Zeroable,
)]
#[repr(transparent)]
pub struct VoxelGridIndex(OctreeNodeIndex<0>);

impl VoxelGridIndex {
    /// The voxel index with a numeric value of 0 and a spatial offset of (0, 0, 0).
    pub const MIN: Self = VoxelGridIndex::new_const::<0>();

    /// The voxel index with a numeric value of 32 767 and a spatial offset of (31, 31, 31).
    pub const MAX: Self = VoxelGridIndex::new_const::<32_767>();

    /// Create a voxel index from a numeric value.
    ///
    /// Returns `None` if the index is outside range 0–32 767.
    pub const fn new(idx: usize) -> Option<Self> {
        let Some(idx) = OctreeNodeIndex::new(idx) else { return None };
        Some(VoxelGridIndex(idx))
    }

    /// Create a voxel index from a constant numeric value.
    ///
    /// Panics at compile-time if the constant numeric value is not a valid voxel index in range
    /// 0–32 767.
    #[inline(always)]
    pub const fn new_const<const IDX: usize>() -> Self {
        const {
            match VoxelGridIndex::new(IDX) {
                Some(idx) => idx,
                _ => panic!("invalid voxel grid index"),
            }
        }
    }

    /// Create a voxel index from a numeric value without checking if it's valid.
    ///
    /// # Safety
    ///
    /// `idx` must be in range 0–32 767.
    #[inline(always)]
    pub const unsafe fn new_unchecked(idx: usize) -> Self {
        // SAFETY: Guaranteed by safety contract.
        let idx = unsafe { OctreeNodeIndex::new_unchecked(idx) };
        VoxelGridIndex(idx)
    }

    /// Create a voxel index from its positional offset relative to the start of the grid.
    ///
    /// Returns `None` if the offset is not in range (0, 0, 0) to (31, 31, 31).
    #[inline(always)]
    pub const fn from_offset(offset: Vector3<i32>) -> Option<Self> {
        let Some(idx) = OctreeNodeIndex::from_offset(offset) else { return None };
        Some(VoxelGridIndex(idx))
    }

    /// Create a voxel index from its positional offset relative to the start of the grid, clamping
    /// each invalid coordinate within range.
    #[inline(always)]
    pub const fn from_offset_saturating(offset: Vector3<i32>) -> Self {
        VoxelGridIndex(OctreeNodeIndex::from_offset_saturating(offset))
    }

    /// Create a voxel index from its positional offset relative to the start of the grid without
    /// checking if it's valid.
    ///
    /// # Safety
    ///
    /// The offset must be in range (0, 0, 0) to (31, 31, 31).
    #[inline(always)]
    pub const unsafe fn from_offset_unchecked(offset: Vector3<i32>) -> Self {
        // SAFETY: Guaranteed by safety contract.
        let idx = unsafe { OctreeNodeIndex::from_offset_unchecked(offset) };
        VoxelGridIndex(idx)
    }

    /// The index of this voxel in its grid along a [Z-order curve].
    ///
    /// Guaranteed to be in range 0–32 767.
    ///
    /// [Z-order curve]: https://en.wikipedia.org/wiki/Z-order_curve
    #[inline(always)]
    pub const fn idx(self) -> usize { self.0.idx() }

    /// The positional offset of this voxel relative to the start of the grid.
    ///
    /// Guaranteed to be from (0, 0, 0) to (31, 31, 31).
    #[inline(always)]
    pub const fn offset(self) -> Vector3<i32> { self.0.offset() }

    /// Convert this voxel index into an octree node index at a specified node level.
    #[inline(always)]
    pub const fn to_node<const LEVEL: usize>(self) -> OctreeNodeIndex<LEVEL> {
        _ = OctreeNodeIndex::<LEVEL>::LEVEL;
        let idx = self.idx() / const { 8usize.pow(LEVEL as u32) };

        // SAFETY: `idx` is in range for a node index at the specified level.
        unsafe { OctreeNodeIndex::new_unchecked(idx) }
    }

    /// Iterate over all voxel indices between two values, including both the start and end index.
    pub fn iter_range_inclusive(self, last: Self) -> impl DoubleEndedIterator<Item = Self> +
        ExactSizeIterator + FusedIterator + Clone
    {
        self.0.iter_range_inclusive(last.0).map(VoxelGridIndex)
    }

    /// Iterate over all voxel indices, 0–32 767.
    pub fn iter_all() -> impl DoubleEndedIterator<Item = Self> +
        ExactSizeIterator + FusedIterator + Clone
    {
        OctreeNodeIndex::iter_all().map(VoxelGridIndex)
    }
}

impl fmt::Display for VoxelGridIndex {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self.offset(), f)
    }
}

impl Vector for VoxelGridIndex {
    type Element = i32;
}

impl VectorSealed for VoxelGridIndex {
    #[inline(always)]
    fn min_impl(self, other: Self) -> Self { VoxelGridIndex(self.0.min_impl(other.0)) }

    #[inline(always)]
    fn max_impl(self, other: Self) -> Self { VoxelGridIndex(self.0.max_impl(other.0)) }
}

// SAFETY: `VoxelGridIndex` is a `usize` that must be in range 0–32 767.
unsafe impl bytemuck::Contiguous for VoxelGridIndex {
    type Int = usize;
    const MIN_VALUE: usize = 0;
    const MAX_VALUE: usize = 32_767;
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

    /// The minimum possible voxel position.
    pub const MIN: Self = VoxelPos::new(i32::MIN, i32::MIN, i32::MIN);

    /// The maximum possible voxel position.
    pub const MAX: Self = VoxelPos::new(i32::MAX, i32::MAX, i32::MAX);

    /// Create a voxel position from its coordinates.
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        VoxelPos { coords: Vector3::new(x, y, z) }
    }

    /// Convert this voxel position into an octree position and a voxel index.
    #[inline(always)]
    pub const fn into_octree_index(self) -> (OctreePos, VoxelGridIndex) {
        let [x, y, z] = self.coords.to_array();
        let [ox, oy, oz] = [x.div_euclid(32), y.div_euclid(32), z.div_euclid(32)];
        let [vx, vy, vz] = [x.rem_euclid(32), y.rem_euclid(32), z.rem_euclid(32)];

        let octree = OctreePos::new(ox, oy, oz);

        // SAFETY: `vx`, `vy`, and `vz` are all within range 0–31.
        let voxel = unsafe { VoxelGridIndex::from_offset_unchecked(Vector3::new(vx, vy, vz)) };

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

impl From<VoxelPos> for Vector3<i32> {
    #[inline(always)]
    fn from(pos: VoxelPos) -> Vector3<i32> { pos.coords }
}

impl From<Vector3<i32>> for VoxelPos {
    #[inline(always)]
    fn from(coords: Vector3<i32>) -> VoxelPos { VoxelPos { coords } }
}

impl Aabb<VoxelPos> {
    /// Convert this axis-aligned bounding box of voxel positions into an axis-aligned bounding box
    /// of octree positions.
    #[inline(always)]
    pub const fn into_octrees(self) -> Aabb<OctreePos> {
        let (min, _) = self.min().into_octree_index();
        let (max, _) = self.max().into_octree_index();

        Aabb::new_unchecked(min, max)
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
    type Element = f32;
}

impl VectorSealed for UnityPos {
    fn min_impl(self, other: Self) -> Self {
        UnityPos { coords: self.coords.min_impl(other.coords) }
    }

    fn max_impl(self, other: Self) -> Self {
        UnityPos { coords: self.coords.max_impl(other.coords) }
    }
}

impl From<UnityPos> for Vector3<f32> {
    fn from(pos: UnityPos) -> Vector3<f32> { pos.coords }
}

impl From<Vector3<f32>> for UnityPos {
    fn from(coords: Vector3<f32>) -> UnityPos { UnityPos { coords } }
}

impl Aabb<UnityPos> {
    /// Convert this axis-aligned bounding box of Unity positions into an axis-aligned bounding box
    /// of voxel positions.
    ///
    /// Returns `None` if the bounding box would be out of range for [`VoxelPos`].
    pub const fn into_voxels(self) -> Option<Aabb<VoxelPos>> {
        let (Some(min), _) = self.min().into_voxel_offset() else { return None };
        let (Some(max), _) = self.max().into_voxel_offset() else { return None };

        Some(Aabb::new_unchecked(min, max))
    }
}

const fn f32_to_i32(value: f32) -> Option<i32> {
    if value >= i32::MIN as f32 && value < i32::MAX as f32 {
        Some(value as i32)
    } else {
        None
    }
}
