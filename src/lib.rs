#![warn(
    missing_docs, clippy::undocumented_unsafe_blocks, clippy::ptr_as_ptr, clippy::manual_assert,
)]
#![allow(
    clippy::missing_safety_doc, clippy::type_complexity, clippy::multiple_bound_locations,
)]
//! Subnautica modding tools for terrain editing and patching.
//!
//! For information on the binary formats used by this crate, see the [Subnautica terrain data
//! format][data-fmt] specification and the [Subnautica terrain patch format][patch-fmt]
//! specification.
//!
//! # Flags
//!
//! This crate has the following feature flags:
//!
#![cfg_attr(feature = "log", doc = "- `log` enables logging via the [`log`] crate and provides")]
#![cfg_attr(not(feature = "log"), doc = "- `log` enables logging via the `log` crate and provides")]
#![cfg_attr(feature = "ffi", doc = "  a logging backend in the [`ffi`] module.")]
#![cfg_attr(not(feature = "ffi"), doc = "  a logging backend in the `ffi` module.")]
#![cfg_attr(feature = "ffi", doc = "- `ffi` enables the [`ffi`] module.")]
#![cfg_attr(not(feature = "ffi"), doc = "- `ffi` enables the `ffi` module.")]
#![cfg_attr(feature = "editor", doc = "- `editor` enables the [`editor`] module.")]
#![cfg_attr(not(feature = "editor"), doc = "- `editor` enables the `editor` module.")]
//!
//! [data-fmt]: https://esper89.github.io/Subnautica-TerrainPatcher/docs/terrain-data-format.html
//! [patch-fmt]: https://esper89.github.io/Subnautica-TerrainPatcher/docs/terrain-patch-format.html

#[cfg(not(target_endian = "little"))]
compile_error!("big-endian targets are not supported");

mod game;
mod octree;
mod valid;
mod voxels;
mod rasterize;
mod derasterize;
mod pos;
mod world;

pub mod utils;

#[cfg(feature = "ffi")] pub mod ffi;
#[cfg(feature = "editor")] pub mod editor;

pub use game::{GameDir, Game};
pub use octree::{Octree, SharedOctree, Octnode};
pub use valid::{MaterialIndex, SignedDistance};
pub use voxels::{VoxelGrid, Voxel, ValidVoxelGrid, ValidVoxel};
pub use rasterize::rasterize;
pub use derasterize::{OctreeBuffer, DerasterScratch, derasterize};
pub use pos::{
    BatchPos, BatchOctreeIndex, OctreePos, VoxelGridIndex, OctreeNodeIndex, VoxelPos, UnityPos,
};
pub use world::{World, BatchOctrees, WorldCache};

pub mod error {
    //! Error types produced in this crate.

    #[cfg(feature = "ffi")] pub use super::ffi::error::*;
    pub use super::game::error::*;
    pub use super::valid::error::*;
    pub use super::voxels::error::*;
}

#[cfg(test)]
mod test {
    use std::alloc;
    use super::*;
    use crate::{utils::test_all_cpu_levels, case::OctreeCase};

    #[test]
    fn raster_deraster_roundtrip() {
        test_all_cpu_levels!(|cpu| {
            let mut voxels = VoxelGrid::EMPTY;
            let mut scratch = DerasterScratch::new(cpu);

            for OctreeCase { name, octree, grid, .. } in OctreeCase::test() {
                rasterize(cpu, octree, &mut voxels);
                let deraster = derasterize::<Box<Octree>>(&mut scratch, &voxels, alloc::Global);
                assert_eq!(deraster.nodes(), octree.nodes(), "{name} ({cpu:?}) raster -> deraster");

                let deraster = derasterize::<Box<Octree>>(&mut scratch, &grid, alloc::Global);
                rasterize(cpu, &deraster, &mut voxels);
                assert_eq!(&voxels, grid, "{name} ({cpu:?}) deraster -> raster");
            }
        });
    }
}

#[doc(hidden)]
#[cfg(feature = "__private_bench")]
pub mod __private_bench {
    //! This module is a private API for use only by this crate's own benchmarks.

    use crate::utils::Cpu;

    pub use crate::case::OctreeCase;

    pub fn cpu_name(cpu: impl Cpu) -> &'static str { cpu.name() }
}

#[expect(missing_docs)]
#[cfg(any(test, feature = "__private_bench"))]
mod case {
    use super::*;

    pub struct OctreeCase {
        pub name: &'static str,
        pub octree: &'static Octree,
        pub grid: VoxelGrid,
        pub vanilla: Option<&'static Octree>,
        pub rng: Option<VoxelGrid>,
    }

    impl OctreeCase {
        #[cfg(test)]
        pub const fn test() -> &'static [OctreeCase] {
            &octree_cases![
                solid("solid", 1),
                custom("sphere"),
                vanilla("big1"), vanilla("big2"), vanilla("big3"), vanilla("big4"),
                rng("random1"), rng("random2"), rng("random3"), rng("random4"),
                vanilla("terrain1"), vanilla("terrain2"), vanilla("terrain3"), vanilla("terrain4"),
                vanilla("terrain5"), vanilla("terrain6"), vanilla("terrain7"), vanilla("terrain8"),
                empty("empty"),
            ]
        }

        #[cfg(feature = "__private_bench")]
        pub const fn bench() -> &'static [OctreeCase] {
            &octree_cases![
                vanilla("terrain3"), solid("solid3", 126), vanilla("terrain6"), vanilla("terrain4"),
                solid("solid8", 66), empty("empty5"), vanilla("big3"), empty("empty6"),
                empty("empty8"), vanilla("terrain5"), empty("empty1"), empty("empty7"),
                solid("solid6", 183), vanilla("terrain1"), solid("solid1", 1), empty("empty4"),
                rng("random4"), vanilla("big1"), rng("random1"), vanilla("terrain7"),
                solid("solid7", 93), vanilla("big2"), vanilla("terrain8"), solid("solid4", 15),
                empty("empty2"), solid("solid5", 161), custom("sphere"), rng("random3"),
                vanilla("big4"), vanilla("terrain2"), empty("empty3"), rng("random2"),
                solid("solid2", 224),
            ]
        }
    }

    macro_rules! octree_cases {
        [$($ty:ident($($t:tt)*)),* $(,)?] => { const { [$(octree_cases!(@impl $ty($($t)*))),*] } };

        (@impl custom($name:literal $(,)?)) => {
            OctreeCase {
                name: $name,
                octree: include_octree!(concat!("../tests/cases/octree/", $name, ".bin")),
                grid: include_voxel_grid!(concat!("../tests/cases/grid/", $name, ".bin")),
                vanilla: None, rng: None,
            }
        };

        (@impl vanilla($name:literal $(,)?)) => {
            OctreeCase {
                name: $name,
                octree: include_octree!(concat!("../tests/cases/octree/", $name, ".bin")),
                grid: include_voxel_grid!(concat!("../tests/cases/grid/", $name, ".bin")),
                vanilla: Some({
                    include_octree!(concat!("../tests/cases/vanilla/", $name, ".bin"))
                }),
                rng: None,
            }
        };

        (@impl rng($name:literal $(,)?)) => {
            OctreeCase {
                name: $name,
                octree: include_octree!(concat!("../tests/cases/octree/", $name, ".bin")),
                grid: include_voxel_grid!(concat!("../tests/cases/grid/", $name, ".bin")),
                vanilla: None,
                rng: Some(include_voxel_grid!(concat!("../tests/cases/rng/", $name, ".bin"))),
            }
        };

        (@impl solid($name:literal, $mat:literal $(,)?)) => {
            OctreeCase {
                name: $name,
                octree: Octree::from_root_const::<$mat, 0>(),
                grid: VoxelGrid::all(Voxel::new($mat, 0)),
                vanilla: None,
                rng: None,
            }
        };

        (@impl empty($name:literal $(,)?)) => {
            OctreeCase {
                name: $name,
                octree: Octree::EMPTY, grid: VoxelGrid::EMPTY,
                vanilla: None, rng: None,
            }
        };
    }
    use octree_cases;
}
