use std::{fmt, hint, iter::FusedIterator, mem, range::Range};

/// The X, Y, and Z position of a batch in the world.
///
/// The unit is batches. In-game, these coordinates are relative to the terrain origin, which is at
/// (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::Pod, bytemuck::Zeroable,
)]
#[repr(C)]
pub struct BatchPos {
    /// The X coordinate of a batch in the world.
    pub x: i32,

    /// The Y coordinate of a batch in the world.
    pub y: i32,

    /// The Z coordinate of a batch in the world.
    pub z: i32,
}

impl BatchPos {
    /// The batch at the terrain origin.
    ///
    /// In-game, this is at (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
    pub const ORIGIN: Self = BatchPos::new(0, 0, 0);

    /// Create a batch position from its coordinates.
    pub const fn new(x: i32, y: i32, z: i32) -> Self { BatchPos { x, y, z } }

    /// Apply an octree index to this batch position to get an octree position.
    ///
    /// Returns `None` if the octree would be out of range for [`OctreePos`].
    pub const fn offset_octree(self, octree: BatchOctreeIndex) -> Option<OctreePos> {
        let BatchPos { x: bx, y: by, z: bz } = self;
        let [ox, oy, oz] = octree.offset();

        let [x, y, z] = [bx.checked_mul(5), by.checked_mul(5), bz.checked_mul(5)];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return None };

        let [x, y, z] = [x.checked_add(ox), y.checked_add(oy), z.checked_add(oz)];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return None };

        Some(OctreePos { x, y, z })
    }
}

impl fmt::Display for BatchPos {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let BatchPos { x, y, z } = self;
        write!(f, "({x}, {y}, {z})")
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
    /// Returns `None` if the coordinates are not in range (0, 0, 0) to (4, 4, 4).
    pub const fn from_offset([x, y, z]: [i32; 3]) -> Option<Self> {
        if x < 5 && y < 5 && z < 5 {
            // SAFETY: `x`, `y`, and `z` are all within range 0–4.
            unsafe { Some(BatchOctreeIndex::from_offset_unchecked([x, y, z])) }
        } else {
            None
        }
    }

    /// Create an octree index from its positional offset relative to the start of the batch
    /// without checking if it's valid.
    ///
    /// # Safety
    ///
    /// The coordinates must be in range (0, 0, 0) to (4, 4, 4).
    pub const unsafe fn from_offset_unchecked([x, y, z]: [i32; 3]) -> Self {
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
    pub const fn offset(self) -> [i32; 3] {
        const fn calc_offset(idx: usize) -> [i32; 3] {
            let idx = idx as i32;
            [idx / 25, idx % 25 / 5, idx % 5]
        }

        const TABLE: [[i32; 3]; 125] = seq_macro::seq!(N in 0..125 {
            [#(const { calc_offset(N) },)*]
        });

        TABLE[self.idx()]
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
        let [x, y, z] = self.offset();
        write!(f, "({x}, {y}, {z})")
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

/// The X, Y, and Z position of an octree in the world.
///
/// The unit is octrees. In-game, these coordinates are relative to the terrain origin, which is at
/// (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::Pod, bytemuck::Zeroable,
)]
#[repr(C)]
pub struct OctreePos {
    /// The X coordinate of an octree in the world.
    pub x: i32,

    /// The Y coordinate of an octree in the world.
    pub y: i32,

    /// The Z coordinate of an octree in the world.
    pub z: i32,
}

impl OctreePos {
    /// The octree at the terrain origin.
    ///
    /// In-game, this is at (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
    pub const ORIGIN: Self = OctreePos::new(0, 0, 0);

    /// Create an octree position from its coordinates.
    pub const fn new(x: i32, y: i32, z: i32) -> Self { OctreePos { x, y, z } }

    /// Convert this octree position into a batch position and an octree index.
    pub const fn into_batch_index(self) -> (BatchPos, BatchOctreeIndex) {
        let OctreePos { x, y, z } = self;
        let [bx, by, bz] = [x.div_euclid(5), y.div_euclid(5), z.div_euclid(5)];
        let [ox, oy, oz] = [x.rem_euclid(5), y.rem_euclid(5), z.rem_euclid(5)];

        let batch = BatchPos::new(bx, by, bz);

        // SAFETY: `ox`, `oy`, and `oz` are all within range 0–4.
        let octree = unsafe { BatchOctreeIndex::from_offset_unchecked([ox, oy, oz]) };

        (batch, octree)
    }

    /// Apply a voxel index to this octree position to get a voxel position.
    ///
    /// Returns `None` if the voxel would be out of range for [`VoxelPos`].
    pub const fn offset_voxel(self, voxel: OctreeVoxelIndex) -> Option<VoxelPos> {
        let OctreePos { x: ox, y: oy, z: oz } = self;
        let [vx, vy, vz] = voxel.offset();

        let [x, y, z] = [ox.checked_mul(32), oy.checked_mul(32), oz.checked_mul(32)];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return None };

        let [x, y, z] = [x + vx, y + vy, z + vz];
        Some(VoxelPos { x, y, z })
    }
}

impl fmt::Display for OctreePos {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let OctreePos { x, y, z } = self;
        write!(f, "({x}, {y}, {z})")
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
    /// Returns `None` if the coordinates are not in range (0, 0, 0) to (31, 31, 31).
    pub const fn from_offset([x, y, z]: [i32; 3]) -> Option<Self> {
        if x < 32 && y < 32 && z < 32 {
            // SAFETY: `x`, `y`, and `z` are all within range 0–31.
            unsafe { Some(OctreeVoxelIndex::from_offset_unchecked([x, y, z])) }
        } else {
            None
        }
    }

    /// Create a voxel index from its positional offset relative to the start of the octree without
    /// checking if it's valid.
    ///
    /// # Safety
    ///
    /// The coordinates must be in range (0, 0, 0) to (31, 31, 31).
    pub const unsafe fn from_offset_unchecked([x, y, z]: [i32; 3]) -> Self {
        let [x, y, z] = [x as usize, y as usize, z as usize];

        // FIXME: use `deposit_bits` when it's stabilized
        /*
        let idx =
            z.deposit_bits(0b001_001_001_001_001) |
            y.deposit_bits(0b010_010_010_010_010) |
            x.deposit_bits(0b100_100_100_100_100);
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
    pub const fn offset(self) -> [i32; 3] {
        // FIXME: use `extract_bits` when it's stabilized
        /*
        let idx = self.idx() as u32;

        [
            idx.extract_bits(0b100_100_100_100_100) as i32,
            idx.extract_bits(0b010_010_010_010_010) as i32,
            idx.extract_bits(0b001_001_001_001_001) as i32,
        ]
        */

        let idx = self.idx() as i32;

        #[expect(clippy::identity_op)]
        [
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
        ]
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
        let [x, y, z] = self.offset();
        write!(f, "({x}, {y}, {z})")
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

/// The X, Y, and Z position of a voxel in the world.
///
/// The unit is voxels. In-game, these coordinates are relative to the terrain origin, which is at
/// (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default,
    bytemuck::Pod, bytemuck::Zeroable,
)]
#[repr(C)]
pub struct VoxelPos {
    /// The X coordinate of a voxel in the world.
    pub x: i32,

    /// The Y coordinate of a voxel in the world.
    pub y: i32,

    /// The Z coordinate of a voxel in the world.
    pub z: i32,
}

impl VoxelPos {
    /// The voxel at the terrain origin.
    ///
    /// In-game, this is at (−2048.0, −3040.0, −2048.0) in Unity engine coordinates.
    pub const ORIGIN: Self = VoxelPos::new(0, 0, 0);

    /// Create a voxel position from its coordinates.
    pub const fn new(x: i32, y: i32, z: i32) -> Self { VoxelPos { x, y, z } }

    /// Convert this voxel position into an octree position and a voxel index.
    pub const fn into_octree_index(self) -> (OctreePos, OctreeVoxelIndex) {
        let VoxelPos { x, y, z } = self;
        let [ox, oy, oz] = [x.div_euclid(32), y.div_euclid(32), z.div_euclid(32)];
        let [vx, vy, vz] = [x.rem_euclid(32), y.rem_euclid(32), z.rem_euclid(32)];

        let octree = OctreePos::new(ox, oy, oz);

        // SAFETY: `vx`, `vy`, and `vz` are all within range 0–31.
        let voxel = unsafe { OctreeVoxelIndex::from_offset_unchecked([vx, vy, vz]) };

        (octree, voxel)
    }
}

impl fmt::Display for VoxelPos {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let VoxelPos { x, y, z } = self;
        write!(f, "({x}, {y}, {z})")
    }
}

/// The X, Y, and Z position of an object in the world, in the in-game Unity engine coordinate
/// space.
///
/// The unit is meters or blocks. In-game, these coordinates are relative to the Unity coordinate
/// space origin, which is at (+2048.0, +3040.0, +2048.0) relative to the terrain origin.
///
/// Be cautious of floating-point precision issues using this type.
#[derive(
    Debug, Copy, Clone, PartialEq, PartialOrd, Default,
    bytemuck::Pod, bytemuck::Zeroable,
)]
#[repr(C)]
pub struct UnityPos {
    /// The X coordinate of an object in Unity coordinate space.
    pub x: f32,

    /// The Y coordinate of an object in Unity coordinate space.
    pub y: f32,

    /// The Z coordinate of an object in Unity coordinate space.
    pub z: f32,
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
    pub const fn new(x: f32, y: f32, z: f32) -> Self { UnityPos { x, y, z } }

    /// Convert this Unity position into a voxel position and a fractional offset.
    ///
    /// The voxel position is `None` if it would be out of range for [`VoxelPos`]. Each coordinate
    /// of the fractional offset is in range [0.0, +1.0).
    pub const fn into_voxel_offset(self) -> (Option<VoxelPos>, [f32; 3]) {
        let UnityPos { x, y, z } = self;
        let [ox, oy, oz] = [x - x.floor(), y - y.floor(), z - z.floor()];

        let [x, y, z] = [f32_to_i32(x.floor()), f32_to_i32(y.floor()), f32_to_i32(z.floor())];
        let [Some(x), Some(y), Some(z)] = [x, y, z] else { return (None, [ox, oy, oz]) };

        let [vx, vy, vz] = [x.checked_add(2048), y.checked_add(3040), z.checked_add(2048)];
        let [Some(vx), Some(vy), Some(vz)] = [vx, vy, vz] else { return (None, [ox, oy, oz]) };

        (Some(VoxelPos { x: vx, y: vy, z: vz }), [ox, oy, oz])
    }
}

impl fmt::Display for UnityPos {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let UnityPos { x, y, z } = self;
        write!(f, "({x}, {y}, {z})")
    }
}

const fn f32_to_i32(value: f32) -> Option<i32> {
    if value >= i32::MIN as f32 && value < i32::MAX as f32 {
        Some(value as i32)
    } else {
        None
    }
}
