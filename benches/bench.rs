use std::{alloc, hint::black_box, time::Duration};
use criterion::{Criterion, criterion_main, criterion_group};
use sn_terrain::{VoxelGrid, SharedOctree, DerasterScratch};

type Group<'c> = criterion::BenchmarkGroup<'c, criterion::measurement::WallTime>;

criterion_main!(benches);
criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(5))
        .measurement_time(Duration::from_secs(10))
        .sample_size(1000)
        .noise_threshold(0.05)
        .significance_level(0.01);
    targets = rasterize, derasterize
}

fn rasterize(c: &mut Criterion) {
    bench_all_cpu_levels!(c.benchmark_group("rasterize"), |g, name, cpu| {
        let cases = sn_terrain::__private_bench::OctreeCase::bench()
            .iter().map(|case| case.octree).collect::<Vec<_>>();
        let mut iter = cases.iter().copied();
        let mut next_case = || loop {
            if let Some(case) = iter.next() { return case }
            else { iter = cases.iter().copied(); }
        };

        let mut voxels = VoxelGrid::EMPTY;
        g.bench_function(name, |b| b.iter(|| {
            let octree = next_case();
            sn_terrain::rasterize(cpu, black_box(octree), &mut voxels);
        }));
    });
}

fn derasterize(c: &mut Criterion) {
    bench_all_cpu_levels!(c.benchmark_group("derasterize"), |g, name, cpu| {
        let cases = sn_terrain::__private_bench::OctreeCase::bench()
            .iter().map(|case| case.grid).collect::<Vec<_>>();
        let mut iter = cases.iter();
        let mut next_case = || loop {
            if let Some(case) = iter.next() { return case }
            else { iter = cases.iter(); }
        };

        let mut scratch = DerasterScratch::new(cpu);
        g.bench_function(name, |b| b.iter(|| {
            let grid = next_case();
            sn_terrain::derasterize::<SharedOctree>(&mut scratch, black_box(grid), alloc::Global);
        }));
    });
}

macro_rules! bench_all_cpu_levels {
    ($group:expr, |$g:ident, $name:ident, $cpu:ident| $expr:expr) => {{
        struct __BenchAllCpuLevelsImpl<'g, 'c>(&'g mut Group<'c>);

        impl sn_terrain::utils::CpuDispatch for &mut __BenchAllCpuLevelsImpl<'_, '_> {
            type Output = ();
            fn dispatch(self, cpu: impl sn_terrain::utils::Cpu) {
                let ($g, $name, $cpu) = (
                    &mut self.0,
                    sn_terrain::__private_bench::cpu_name(cpu),
                    cpu,
                );
                { $expr }
            }
        }

        let mut group = $group;
        sn_terrain::utils::dispatch_cpu_all(__BenchAllCpuLevelsImpl(&mut group));
    }};
}
use bench_all_cpu_levels;

