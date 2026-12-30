//! A shard whose frame table points at the same bytes over and over, as a damaged or hostile one can, takes no more
//! memory to check than any other. A test binary of its own, because it counts every allocation.

mod common;

use common::world::{train_splits, write_discrete_world_manifest, write_fep_ep};
use folo_data::world::{
    DoneFlag, FepShard, FepWriter, FrameCodec, WorldCheckOptions, WorldStorage, check_world,
};
use folo_test_support::TestDir;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static USED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to the system allocator; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let used = USED.fetch_add(layout.size(), Relaxed) + layout.size();
        PEAK.fetch_max(used, Relaxed);
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        // SAFETY: the caller upholds `GlobalAlloc::dealloc`'s contract.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

#[test]
fn checking_many_overlapping_frames_takes_little_memory() {
    const FRAMES: usize = 8000;
    const LEN: usize = 120_000;
    let root = TestDir::new("world-aliased-frames");
    std::fs::create_dir_all(root.join("shards")).unwrap();
    let path = root.join("shards/train-0000.fep");
    let mut frames = vec![vec![7u8]; FRAMES];
    frames[0] = (0..LEN + 1000).map(|i| (i * 31 + i / 977) as u8).collect();
    let header = common::fep_header(FrameCodec::Png, false, 2, 16, 16);
    let mut writer = FepWriter::create(&path, header).unwrap();
    let (actions, n) = ((0..FRAMES as u32 - 1).map(|i| i % 2).collect::<Vec<_>>(), FRAMES - 1);
    let (rewards, dones) = (vec![0.5; n], vec![DoneFlag::Running; n]);
    write_fep_ep(&mut writer, "ep_0", [16, 16], &frames, &actions, Some(&rewards), Some(&dones));
    writer.finish().unwrap();

    // Every frame becomes `LEN` bytes of the first one: 1 GB in all.
    let mut bytes = std::fs::read(&path).unwrap();
    let offsets = 64 + 16 + "ep_0".len();
    for i in 0..FRAMES {
        bytes[offsets + i * 8..][..8].copy_from_slice(&(i as u64 % 1000).to_le_bytes());
        bytes[offsets + FRAMES * 8 + i * 4..][..4].copy_from_slice(&(LEN as u32).to_le_bytes());
    }
    let digest = fnv1a(&bytes[64..]);
    bytes[48..56].copy_from_slice(&digest.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let shard = FepShard::open(&path).unwrap();
    assert!(shard.frame_bytes(0, 4321).unwrap() == &frames[0][321..][..LEN]);
    drop(shard);
    write_discrete_world_manifest(
        root.path(),
        WorldStorage::Packed,
        FrameCodec::Png,
        [16, 16],
        &["a", "b"],
        true,
        train_splits(&["shards/train-0000.fep"]),
    );

    // On several threads, whatever the machine has.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let opts = WorldCheckOptions { verify_frames: false, ..Default::default() };
    let before = USED.load(Relaxed);
    PEAK.store(before, Relaxed);
    let report = pool.install(|| check_world(root.path(), &opts)).unwrap();
    let taken = PEAK.load(Relaxed) - before;
    assert!(!report.has_errors() && report.frames_checked == FRAMES, "{:?}", report.issues);
    assert!(taken < 8 << 20, "took {taken} bytes for a shard of {} bytes", bytes.len());
}
