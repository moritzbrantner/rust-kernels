use collection_kernels::{BitSet, GenerationalArena, SparseSet, UnionFind};
use divan::{Bencher, black_box};

fn main() {
    divan::main();
}

const SIZES: &[usize] = &[256, 4096, 65536];

#[divan::bench(args = SIZES)]
fn bit_set_toggle(bencher: Bencher, n: usize) {
    let mut bits = BitSet::new(n);
    bencher.bench_local(|| {
        for i in 0..n {
            black_box(bits.insert(i));
        }
        for i in 0..n {
            black_box(bits.remove(i));
        }
    });
}

#[divan::bench(args = SIZES)]
fn sparse_set_churn(bencher: Bencher, n: usize) {
    let mut set = SparseSet::with_capacity(n);
    for i in 0..n {
        set.insert(i * 4);
    }
    bencher.bench_local(|| {
        for i in 0..n {
            black_box(set.remove(i * 4));
            black_box(set.insert(i * 4));
        }
    });
}

#[divan::bench(args = SIZES)]
fn arena_reuse(bencher: Bencher, n: usize) {
    let mut arena = GenerationalArena::with_capacity(n);
    let mut keys: Vec<_> = (0..n).map(|i| arena.insert(i)).collect();
    bencher.bench_local(|| {
        for (i, key) in keys.iter_mut().enumerate() {
            black_box(arena.remove(*key));
            *key = arena.insert(i);
        }
    });
}

#[divan::bench(args = SIZES)]
fn union_find_balanced_merges(bencher: Bencher, n: usize) {
    bencher
        .with_inputs(|| UnionFind::new(n))
        .bench_local_refs(|sets| {
            for level in 0..n.ilog2() {
                let width = 1 << level;
                for i in (0..n).step_by(width * 2) {
                    black_box(sets.union(i, i + width));
                }
            }
            for i in 0..n {
                black_box(sets.find(i));
            }
        });
}
