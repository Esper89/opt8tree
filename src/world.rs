use std::{fs, hash, io, mem, path::Path, sync::Arc};
use crate::{utils::log, Game, GameDir, Octree, SharedOctree, BatchPos, BatchOctreeIndex, OctreePos};

/// A terrain directory of batch files.
#[derive(Debug, Clone)]
pub struct World {
    game: GameDir,
}

impl World {
    /// Create a world from a game directory.
    pub fn new(game: GameDir) -> Self {
        World { game }
    }

    /// Load a batch from the game directory by its position.
    ///
    /// Blocks the thread to read from the filesystem.
    pub fn load_batch_blocking(&self, batch: BatchPos) -> BatchOctrees {
        let mut octrees = [SharedOctree::EMPTY; 125];
        self.load_octrees_blocking(batch, |at, octree| {
            octrees[at.idx()] = SharedOctree::new(octree);
        });
        BatchOctrees { octrees }
    }

    /// Load the octrees of a batch from the game directory by its position, receiving each octree.
    ///
    /// Blocks the thread to read from the filesystem.
    pub fn load_octrees_blocking(
        &self,
        batch: BatchPos,
        mut octrees: impl FnMut(BatchOctreeIndex, &Octree),
    ) {
        let [x, y, z] = batch.coords.to_array();
        let rearrange_north_edge = z == 25;
        let path = self.game.terrain_dir().join(format!("compiled-batch-{x}-{y}-{z}.optoctrees"));
        let bytes = match read_batch(&path) {
            Ok(bytes) => bytes,
            Err(e) => {
                log::error!("failed to read batch file for batch {batch} with: {e}");
                vec![]
            },
        };

        let mut bytes = &bytes[..];
        let mut idx = 0;
        while let Some(at) = BatchOctreeIndex::new(idx) && !bytes.is_empty() {
            let (octree, rem) = Octree::parse(bytes);
            bytes = rem;

            if let Some(octree) = octree {
                octrees(at, octree);
                idx += 1;
            }

            if rearrange_north_edge && (idx + 2).is_multiple_of(5) {
                for _ in 0..2 {
                    let Some(at) = BatchOctreeIndex::new(idx) else { break };
                    octrees(at, Octree::EMPTY);
                    idx += 1;
                }
            }
        }

        while let Some(at) = BatchOctreeIndex::new(idx) {
            octrees(at, Octree::EMPTY);
            idx += 1;
        }
    }
}

fn read_batch(path: &Path) -> io::Result<Vec<u8>> {
    use io::Read;

    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(e),
    };

    let mut buf = [0; 4];
    file.read_exact(&mut buf)?;
    let version = u32::from_le_bytes(buf);

    if version != 4 {
        log::warn!("batch file has unknown version {version}, skipping: {}", path.display());
        return Ok(vec![])
    }

    let len = file.metadata().map(|meta| meta.len().saturating_sub(4) as usize).unwrap_or(0);
    let mut buf = Vec::with_capacity(len);
    file.read_to_end(&mut buf)?;
    Ok(buf)
}

/// A batch of terrain octrees.
///
/// Batches are 5 × 5 × 5 grids of octrees. This type is implemented as an array of
/// [`SharedOctree`]s.
///
/// This type is somewhat large, so be careful with moving it by value.
#[derive(Debug, Clone)]
pub struct BatchOctrees {
    octrees: [SharedOctree; 125],
}

impl BatchOctrees {
    /// Access an octree by its index in the batch.
    pub fn get(&self, at: BatchOctreeIndex) -> &SharedOctree {
        &self.octrees[at.idx()]
    }

    /// Iterate the octrees in this batch by index.
    ///
    /// Octrees are iterated by their [`BatchOctreeIndex`] index ordering.
    pub fn octrees(&self) -> impl Iterator<Item = &SharedOctree> { self.octrees.iter() }
}


/// A terrain directory of batch files that caches octree loading.
#[derive(Debug)]
pub struct WorldCache {
    capacity: usize,
    world: World,
    cache: BatchCache,
}

#[derive(Debug, Clone)]
struct CachedBatch {
    bytes: usize,
    octrees: Option<Arc<BatchOctrees>>,
}

impl WorldCache {
    /// Create a world cache for the terrain in the specified game directory.
    ///
    /// The maximum capacity is 256 MiB.
    pub fn new(game: GameDir) -> Self {
        WorldCache::with_capacity(game, 1 << 28)
    }

    /// Create a world cache for the terrain in the specified game directory with the specified
    /// maximum capacity in bytes.
    pub fn with_capacity(game: GameDir, capacity: usize) -> Self {
        let cache = new_batch_cache(game.game(), capacity);
        let world = World::new(game);
        WorldCache { capacity, world, cache }
    }

    /// Get an octree by its position, loading it from the game directory if it isn't cached.
    ///
    /// May block the thread to read from the filesystem.
    pub fn get_octree_blocking(&self, octree: OctreePos) -> SharedOctree {
        let (batch, octree) = octree.into_batch_index();
        let batch = self.cache
            .get_or_insert_with(&batch, || Ok(new_cached_batch(&self.world, batch)))
            .unwrap_or_else(|e| e);

        if let Some(octrees) = batch.octrees {
            octrees.get(octree).clone()
        } else {
            SharedOctree::EMPTY
        }
    }
}

impl Clone for WorldCache {
    fn clone(&self) -> Self {
        WorldCache {
            capacity: self.capacity,
            world: self.world.clone(),
            cache: new_batch_cache(self.world.game.game(), self.capacity),
        }
    }
}

fn new_cached_batch(world: &World, batch: BatchPos) -> CachedBatch {
    let octrees = world.load_batch_blocking(batch);
    let octrees = if octrees.octrees().all(|o| o.is_empty()) { None } else {
        Some(Arc::new(octrees))
    };

    let mut bytes = const { mem::size_of::<BatchPos>() + mem::size_of::<CachedBatch>() };
    if let Some(octrees) = &octrees {
        bytes += const { mem::size_of::<usize>() * 2 + mem::size_of::<BatchOctrees>() };
        for octree in octrees.octrees() {
            bytes += octree.heap_space();
        }
    }

    CachedBatch { bytes, octrees }
}

type BatchCache = quick_cache::sync::Cache<
    BatchPos, CachedBatch,
    BatchWeighter, hash::BuildHasherDefault<ahash::AHasher>,
>;

fn new_batch_cache(game: Game, capacity: usize) -> BatchCache {
    let mean_batch_size = match game {
        Game::Subnautica => 222135,
        Game::BelowZero => 104919,
    };

    let options = quick_cache::OptionsBuilder::new()
        .estimated_items_capacity(capacity.div_ceil(mean_batch_size))
        .weight_capacity(capacity as u64)
        .hot_allocation(0.9)
        .build()
        .expect("cache options should build");

    quick_cache::sync::Cache::with_options(
        options,
        BatchWeighter,
        hash::BuildHasherDefault::<ahash::AHasher>::new(),
        quick_cache::sync::DefaultLifecycle::default(),
    )
}

#[derive(Debug, Copy, Clone)]
struct BatchWeighter;

impl quick_cache::Weighter<BatchPos, CachedBatch> for BatchWeighter {
    fn weight(&self, _: &BatchPos, v: &CachedBatch) -> u64 { v.bytes as u64 }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() { }
    assert_send_sync::<WorldCache>();
};

#[cfg(test)]
mod test {
    use super::*;
    use crate::Octnode;

    #[test]
    fn load_batch() {
        let world = World::new(GameDir::new("tests/cases/game/sn").expect("should load sn game"));
        let solid = Octree::from_root_const::<1, 0>();
        let empty = Octree::EMPTY;
        let complex = Octree::from_array(const {
            &[
                Octnode::new(1, 0, 1),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
            ]
        });

        let batch = world.load_batch_blocking(BatchPos::new(0, 0, 0));
        for idx in BatchOctreeIndex::iter_all() {
            assert_eq!(batch.get(idx).nodes(), solid.nodes());
        }

        let batch = world.load_batch_blocking(BatchPos::new(0, 0, 1));
        assert_eq!(batch.get(BatchOctreeIndex::MIN).nodes(), complex.nodes());
        for idx in BatchOctreeIndex::iter_all().skip(1) {
            assert_eq!(batch.get(idx).nodes(), empty.nodes());
        }

        let batch = world.load_batch_blocking(BatchPos::new(0, 0, 25));
        for idx in BatchOctreeIndex::iter_all() {
            let expect = if idx.idx() % 5 > 2 { empty } else { solid };
            assert_eq!(batch.get(idx).nodes(), expect.nodes());
        }
    }

    #[test]
    fn get_octree() {
        let game = GameDir::new("tests/cases/game/sn").expect("should load sn game");
        let world = WorldCache::new(game);
        let solid = Octree::from_root_const::<1, 0>();
        let empty = Octree::EMPTY;
        let complex = Octree::from_array(const {
            &[
                Octnode::new(1, 0, 1),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
                Octnode::leaf(1, 0),
            ]
        });

        let cases = [
            ([0, 0, 0], solid),
            ([0, 0, 0], solid),
            ([-100, 100, -100], empty),
            ([1, 1, 1], solid),
            ([4, 0, 0], solid),
            ([5, 0, 0], empty),
            ([5, 0, 0], empty),
            ([0, 0, 5], complex),
            ([0, 0, 5], complex),
            ([0, 0, 6], empty),
            ([0, 0, 127], solid),
            ([0, 0, 128], empty),
        ];

        for ([x, y, z], expect) in cases {
            let octree = world.get_octree_blocking(OctreePos::new(x, y, z));
            assert_eq!(octree.nodes(), expect.nodes(), "octree [{x}, {y}, {z}]");
        }
    }
}
