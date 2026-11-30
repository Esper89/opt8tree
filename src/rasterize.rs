use crate::{
    utils::{simd::*, Cpu, CpuLevel, CpuDispatch, dispatch_cpu},
    Octree, Octnode, VoxelGrid, Voxel,
};
use gnat::array::CopyArr as Arr;

#[inline(always)]
pub(crate) fn rasterize_method_impl(octree: &Octree) -> VoxelGrid {
    struct Rasterize<'r>(&'r Octree, &'r mut VoxelGrid);
    impl CpuDispatch for Rasterize<'_> {
        type Output = ();

        #[inline(always)]
        fn dispatch(self, cpu: impl Cpu) {
            let Rasterize(octree, grid) = self;
            rasterize(cpu, octree, grid);
        }
    }

    let mut grid = VoxelGrid::EMPTY;
    dispatch_cpu(const { CpuLevel::baseline() }, Rasterize(octree, &mut grid));
    grid
}

// TODO: relax initialization requirement for voxel grid

/// Draw an octree to a voxel grid.
///
/// If the signed distance values of the nodes in the octree are invalid, they are clamped to valid
/// ones. This includes removing the signed distance entirely from any node with no material index.
///
/// Nodes are descended as specified in [`node_children`](Octree::node_children); in particular, a
/// node without a material index or without a signed distance is always considered to be a leaf
/// node. The octree is not descended more than five levels, and nodes that have one of their
/// ancestors as their child will still be descended as though the tree structure were valid.
///
/// This function is fastest when used on octrees that are in depth-first order.
///
/// The voxel grid can be built back into an octree with [`derasterize`](crate::derasterize).
///
/// This function is for advanced users and users with performance concerns. For an easy-to-use
/// method, see [`Octree::rasterize`].
pub fn rasterize(cpu: impl Cpu, octree: &Octree, grid: &mut VoxelGrid) {
    grid.0.rasterize_node(cpu.simd(), octree, octree.root());
}

trait RasterizeNode {
    fn rasterize_node<S: SimdExt>(&mut self, simd: S, octree: &Octree, node: &Octnode);
}

macro_rules! impl_rasterize_node {
    ($vol:literal => $next:literal $(=> $subseq:literal)*) => {
        impl RasterizeNode for [Voxel; $vol] {
            #[simd]
            #[inline(always)]
            fn rasterize_node<S: SimdExt>(&mut self, simd: S, octree: &Octree, node: &Octnode) {
                match octree.node_children(node) {
                    Some(children) => {
                        let voxels: &mut [[Voxel; $next]; 8] = bytemuck::must_cast_mut(self);
                        for (voxels, child) in voxels.iter_mut().zip(children) {
                            voxels.rasterize_node(simd, octree, child);
                        }
                    },

                    None => {
                        type Chunks<S> = Arr<
                            <<S as Simd>::u16s as SimdBase<S>>::Array,
                            gnat::eval!($vol / (<S as SimdExt>::Width / 2)),
                        >;
                        let chunks = cast_mut_as_simd_arr_arr::<S, [u16; $vol], S::u16s, Chunks<S>>(
                            simd, bytemuck::must_cast_mut(self),
                        );

                        let voxel = S::u16s::splat(simd, bytemuck::must_cast(calc_voxel(node)));
                        for chunk in chunks.as_mut_slice() {
                            voxel.store_array(chunk);
                        }
                    },
                }
            }
        }

        impl_rasterize_node!($next $(=> $subseq)*);
    };

    ($done:literal) => { };
}
impl_rasterize_node!(32768 => 4096 => 512 => 64 => 8);

impl RasterizeNode for [Voxel; 8] {
    #[simd]
    #[inline(always)]
    fn rasterize_node<S: SimdExt>(&mut self, simd: S, octree: &Octree, node: &Octnode) {
        *self = match octree.node_children(node) {
            Some(children) => calc_voxel_siblings(simd, children),
            None => {
                let voxels = u16x8::splat(simd, bytemuck::must_cast(calc_voxel(node)));
                bytemuck::must_cast(voxels.to_array())
            },
        };
    }
}

#[inline(always)]
fn calc_voxel(node: &Octnode) -> Voxel {
    let mat = node.mat;
    let dist = if mat == 0 { 0 } else { node.dist.min(252) };
    Voxel { mat, dist }
}

#[simd]
#[inline(always)]
fn calc_voxel_siblings<S: SimdExt>(simd: S, nodes: &[Octnode; 8]) -> [Voxel; 8] {
    let [lo, hi]: [[u16; 8]; 2] = bytemuck::must_cast(*nodes);
    let (lo, hi) = (u16x8::simd_from(simd, lo), u16x8::simd_from(simd, hi));
    let voxels = lo.unzip_low(hi);

    let max = u16x8::splat(simd, u16::from_le_bytes([255, 252])).bitcast::<u8x16<S>>();
    let voxels = voxels.bitcast::<u8x16<S>>().min(max).bitcast::<u16x8<S>>();

    let empty = (voxels & 0x00FF).simd_eq(0);
    let voxels = empty.select(u16x8::splat(simd, 0), voxels);

    bytemuck::must_cast(voxels.to_array())
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{utils::test_all_cpu_levels, case::OctreeCase};

    #[test]
    fn rasterize() {
        test_all_cpu_levels!(|cpu| {
            let mut grid = VoxelGrid::EMPTY;
            for OctreeCase { name, octree, grid: expect, .. } in OctreeCase::test() {
                super::rasterize(cpu, octree, &mut grid);
                assert_eq!(&grid, expect, "{name} ({cpu:?})");
            }
        });
    }

    #[test]
    fn rasterize_vanilla() {
        test_all_cpu_levels!(|cpu| {
            let mut grid = VoxelGrid::EMPTY;
            for OctreeCase { name, vanilla, grid: expect, .. } in OctreeCase::test() {
                let Some(octree) = vanilla else { continue };
                super::rasterize(cpu, octree, &mut grid);
                assert_eq!(&grid, expect, "{name} ({cpu:?})");
            }
        });
    }
}
