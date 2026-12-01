//! Parallel precompile on a real device: recording, worker precompilation, neighbour fallback, corrupt lists.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::{cached_ctx, gpu, tensor};
use crate::kernel_list;
use crate::pipeline::Spec;
use crate::{BinaryOp, GpuContext, UnaryOp};
use folo_test_support::TestDir;

fn work(ctx: &GpuContext, extra: bool) {
    let x = tensor(ctx, &[1.0, -2.0, 3.0, -4.0], &[2, 2]);
    let y = x.unary(UnaryOp::Abs).unwrap().binary(BinaryOp::Add, &x).unwrap();
    assert_eq!(y.to_vec().unwrap(), [2.0, 0.0, 6.0, 0.0]);
    assert_eq!(y.matmul(&x).unwrap().to_vec().unwrap(), [2.0, -4.0, 6.0, -12.0]);
    if extra {
        assert_eq!(x.unary(UnaryOp::Neg).unwrap().to_vec().unwrap(), [-1.0, 2.0, -3.0, 4.0]);
    }
}

fn read(ctx: &GpuContext, path: &Path, kind: &str) -> Vec<&'static str> {
    kernel_list::read(path, &kernel_list::identity_for(&ctx.adapter().get_info(), kind))
        .iter()
        .map(|k| k.name)
        .collect()
}

fn listed(ctx: &GpuContext, kind: &str, shape: &str) -> Vec<&'static str> {
    read(ctx, &ctx.kernel_list_file(kind, shape).unwrap(), kind)
}
fn list_path(ctx: &GpuContext, dir: &Path, kind: &str, shape: &str) -> PathBuf {
    kernel_list::path_for(dir, &ctx.adapter().get_info(), kind, shape)
}
fn record(dir: &Path, shape: &str, extra: bool) -> (GpuContext, Vec<&'static str>) {
    let ctx = cached_ctx(dir);
    ctx.precompile("test", shape);
    work(&ctx, extra);
    ctx.save_kernel_lists();
    let list = listed(&ctx, "test", shape);
    (ctx, list)
}
fn set_mtime(path: &Path, secs: u64) -> SystemTime {
    let t = SystemTime::UNIX_EPOCH + Duration::from_secs(1_600_000_000 + secs);
    std::fs::File::options().write(true).open(path).unwrap().set_modified(t).unwrap();
    t
}
fn mtime(path: &Path) -> SystemTime {
    std::fs::metadata(path).unwrap().modified().unwrap()
}

#[test]
fn kernels_are_recorded_and_precompiled_next_time() {
    let (_shared, dir) = (gpu!(), TestDir::new("gpu-precompile"));
    let a = cached_ctx(&dir);
    assert_eq!((a.precompile("test", "s1"), a.precompile("test", "s1")), (0, 0));
    work(&a, false);
    a.save_kernel_lists();
    let first = listed(&a, "test", "s1");
    assert!(first.len() >= 3 && first.contains(&"gemm") && a.kernels_without_registry().is_empty());
    drop(a);
    let b = cached_ctx(&dir);
    let n = b.precompile("test", "s1");
    assert_eq!(n, first.len());
    b.precompile_wait();
    work(&b, false);
    let file = b.kernel_list_file("test", "s1").unwrap();
    let written = set_mtime(&file, 1);
    assert_eq!(b.precompiled_taken(), n as u64);
    b.save_kernel_lists();
    drop(b);
    assert_eq!(mtime(&file), written);
    let c = cached_ctx(&dir);
    c.precompile("test", "s1");
    let _ = tensor(&c, &[1.0, -2.0, 3.0, -4.0], &[2, 2]).unary(UnaryOp::Abs).unwrap().to_vec().unwrap();
    c.save_kernel_lists();
    assert_eq!(mtime(&file), written);
    work(&c, true);
    c.save_kernel_lists();
    assert!(mtime(&file) != written && listed(&c, "test", "s1").len() == first.len() + 1);
    drop(c);
    let d = cached_ctx(&dir);
    assert_eq!((d.precompile("test", "s2"), d.precompile("other", "s1")), (first.len() + 1, 0));
    d.precompile_wait();
    work(&d, false);
    d.save_kernel_lists();
    assert_eq!((listed(&d, "test", "s2").len(), d.precompile_slots()), (first.len(), 1));
    d.release_memory().unwrap();
    assert_eq!(d.precompile_slots(), 0);
}

#[test]
fn shared_kernels_join_every_recording() {
    let (_shared, dir) = (gpu!(), TestDir::new("gpu-precompile-shared"));
    let ctx = cached_ctx(&dir);
    ctx.precompile("test", "a");
    work(&ctx, false);
    let a = ctx.recorded_kernels("test", "a");
    assert!(a.len() >= 3);
    ctx.precompile("test", "b");
    assert!(ctx.recorded_kernels("test", "b").is_empty());
    work(&ctx, false);
    assert_eq!(ctx.recorded_kernels("test", "b"), a);
    work(&ctx, true);
    let both = [ctx.recorded_kernels("test", "a"), ctx.recorded_kernels("test", "b")];
    assert!(both[0].len() == a.len() + 1 && both[0] == both[1]);
    ctx.save_kernel_lists();
    assert_eq!(listed(&ctx, "test", "b"), both[1]);
}

#[test]
fn old_recordings_are_written_and_dropped() {
    let (_shared, dir) = (gpu!(), TestDir::new("gpu-precompile-cap"));
    let ctx = cached_ctx(&dir);
    ctx.precompile("test", "s0");
    work(&ctx, false);
    (1..16).for_each(|i| _ = ctx.precompile("test", &format!("s{i}")));
    assert!(ctx.kernel_list_file("test", "s0").is_some());
    ctx.precompile("test", "s1");
    ctx.precompile("test", "s16");
    assert!(ctx.kernel_list_file("test", "s0").is_none());
    ctx.precompile("test", "s17");
    assert!(ctx.kernel_list_file("test", "s1").is_some() && ctx.kernel_list_file("test", "s2").is_none());
    assert!(read(&ctx, &list_path(&ctx, &dir, "test", "s0"), "test").len() >= 3);
}

#[test]
fn the_newest_valid_neighbour_is_used() {
    let (_shared, dir) = (gpu!(), TestDir::new("gpu-precompile-neighbours"));
    let (_, short_l) = record(&dir, "short", false);
    let (ctx, long_l) = record(&dir, "long", true);
    let (short, long) = (short_l.len(), long_l.len());
    assert_eq!(long, short + 1);
    let [corrupt, p_short, p_long] = ["corrupt", "short", "long"].map(|s| list_path(&ctx, &dir, "test", s));
    std::fs::write(&corrupt, b"FOLOKLST not a list").unwrap();
    drop(ctx);
    for (newer, older, n) in [(&p_long, &p_short, long), (&p_short, &p_long, short)] {
        set_mtime(older, 1);
        set_mtime(newer, 2);
        set_mtime(&corrupt, 3);
        let ctx = cached_ctx(&dir);
        assert_eq!(ctx.precompile("test", "new"), n, "{newer:?}");
        ctx.precompile_wait();
    }
}

#[test]
fn bad_lists_only_mean_compiling_lazily() {
    let (_shared, dir) = (gpu!(), TestDir::new("gpu-precompile-bad"));
    let (a, list) = record(&dir, "s", false);
    let (file, id, n) = (
        a.kernel_list_file("test", "s").unwrap(),
        kernel_list::identity_for(&a.adapter().get_info(), "test"),
        list.len(),
    );
    drop(a);
    let good = std::fs::read(&file).unwrap();
    let mut bad = good.clone();
    bad[good.len() / 2] ^= 0x55;
    std::fs::write(&file, &bad).unwrap();
    let b = cached_ctx(&dir);
    assert_eq!(b.precompile("test", "s"), 0);
    work(&b, false);
    b.save_kernel_lists();
    assert_eq!(kernel_list::read(&file, &id).len(), n);
    drop(b);
    let mut text = String::from_utf8(kernel_list::decode_payload_for_test(&good, &id)).unwrap();
    text.push_str("no_such_kernel - X=u1\nconv_split_finish - S=u4294967295\nconv_split_finish - S=u65536\nfill - Y=u1\n");
    std::fs::write(&file, kernel_list::encode_text_for_test(&text, &id)).unwrap();
    let c = cached_ctx(&dir);
    assert_eq!(c.precompile("test", "s"), n + 1);
    c.precompile_wait();
    work(&c, false);
    assert_eq!(c.precompiled_taken(), n as u64);
    let spec = Spec::new().u32("Y", 1);
    let err = c.kernel(crate::kernels::find_def("fill", &spec).unwrap(), spec).err().unwrap();
    assert!(err.to_string().contains("compiling kernel fill") && c.precompiled_taken() == n as u64);
}
