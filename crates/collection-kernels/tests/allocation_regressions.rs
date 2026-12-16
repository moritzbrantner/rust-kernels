//! Count heap requests on this test thread only. Construction and growth are outside the budget.
use collection_kernels::{BitSet, GenerationalArena, LruCache, RingBuffer, SparseSet, UnionFind};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;
thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

// SAFETY: System owns every allocation and receives the original layout on deallocation.
// GlobalAlloc's default realloc and alloc_zeroed also pass through alloc.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn assert_no_allocations(operation: impl FnOnce()) {
    let before = ALLOCATIONS.get();
    operation();
    assert_eq!(ALLOCATIONS.get(), before);
}

#[test]
fn fixed_and_warmed_operations_reuse_storage() {
    for n in [8, 128, 2048] {
        let mut ring = RingBuffer::new(n);
        let mut bits = BitSet::new(n);
        let mut sets = UnionFind::new(n);
        let mut sparse = SparseSet::new();
        let mut arena = GenerationalArena::new();
        let mut cache = LruCache::new(n);
        let mut keys = Vec::new();
        for i in 0..n {
            assert!(sparse.insert(i));
            keys.push(arena.insert(i));
            cache.insert(i, i);
        }
        assert_no_allocations(|| {
            for i in 0..n {
                assert_eq!(ring.push(i), Ok(()));
            }
            for i in n..3 * n {
                assert_eq!(ring.pop(), Some(i - n));
                assert_eq!(ring.push(i), Ok(()));
            }
        });
        assert_no_allocations(|| {
            for i in 0..n {
                assert!(bits.insert(i));
                assert!(bits.remove(i));
                assert!(sparse.remove(i));
                assert!(sparse.insert(i));
            }
        });
        assert_no_allocations(|| {
            for (i, key) in keys.into_iter().enumerate() {
                assert_eq!(arena.remove(key), Some(i));
                assert_ne!(arena.insert(i), key);
                assert_eq!(cache.get(&i), Some(&i));
            }
        });
        assert_no_allocations(|| {
            for i in 1..n {
                assert!(sets.union(i - 1, i));
                assert!(sets.connected(0, i));
            }
        });
    }
}
