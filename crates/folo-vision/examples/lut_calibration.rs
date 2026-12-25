//! Capture deterministic convolution input patches for the offline LUT1 fitter in `bench/lut/`.
//! Only unlabeled images and fused weights are needed. The last two arguments are
//! the image batch size and the maximum number of output sites per image per convolution.
use folo_core::{DType, Device, Tensor, f16};
use folo_data::{DataLoader, FileDataset, ImageEntry, LoaderConfig, Split};
use folo_nn::{
    ConvBnAct, Error, Forward, Result as NResult,
    io::{FloatDType, ModelFile},
};
use folo_vision::model::{
    Detector,
    quant::walk::{Exec, features, features_v2},
    v2::{
        AifiBlock, AreaAttentionBlock, WsQARepConv3x3, build_2d_sincos_pe_vec, effective_areas,
        space_to_depth_2x2,
    },
};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File, read_to_string},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
struct Capture {
    dir: PathBuf,
    fill: usize,
    count: usize,
    out: HashMap<String, BufWriter<File>>,
}

impl Capture {
    /// Sample one position from each stratum of the flattened output grid.
    /// Store im2col rows in filter order, with zero padding at the boundary.
    fn record(&mut self, name: &str, x: &Tensor, k: usize, stride: usize) -> NResult<()> {
        let (b, c, h, w) = x.dims4()?;
        let n = (h / stride) * (w / stride);
        let take = self.fill.min(n);
        let path = self.dir.join(format!("{name}.x"));
        let fail = |source| Error::Io { path: path.display().to_string(), source };
        let writer = match self.out.entry(name.to_owned()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(BufWriter::with_capacity(256 * 1024, File::create_new(&path).map_err(fail)?))
            }
        };
        let x = x.to_device(Device::Cpu)?.to_vec::<f32>()?;
        let mut data = Vec::with_capacity(take * c * k * k * 2);
        for m in 0..b {
            data.clear();
            let mut state = (self.count + m) as u64 + 7713;
            for t in 0..take {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let idx = (t * n + ((state >> 32) as usize % n)) / take;
                let y = (idx / (w / stride)) * stride;
                let z = (idx % (w / stride)) * stride;
                for ch in 0..c {
                    let map = &x[(m * c + ch) * h * w..][..h * w];
                    for j in 0..k {
                        let row = (y + j).wrapping_sub(k / 2);
                        for l in 0..k {
                            let col = (z + l).wrapping_sub(k / 2);
                            let v = if row < h && col < w { map[row * w + col] } else { 0. };
                            data.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                        }
                    }
                }
            }
            writer.write_all(&data).map_err(fail)?;
        }
        Ok(())
    }

    /// Sample one token from each stratum of `[B, N, C]` for 2-D linear projections (e.g. AIFI).
    fn record_tokens(&mut self, name: &str, x: &Tensor) -> NResult<()> {
        let [b, n, c]: [usize; 3] = x
            .dims()
            .try_into()
            .map_err(|_| Error::Invalid(format!("record_tokens: expected [B, N, C], got {:?}", x.dims())))?;
        let take = self.fill.min(n);
        let path = self.dir.join(format!("{name}.x"));
        let fail = |source| Error::Io { path: path.display().to_string(), source };
        let writer = match self.out.entry(name.to_owned()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(BufWriter::with_capacity(256 * 1024, File::create_new(&path).map_err(fail)?))
            }
        };
        let x = x.to_device(Device::Cpu)?.to_vec::<f32>()?;
        let mut data = Vec::with_capacity(take * c * 2);
        for m in 0..b {
            data.clear();
            let mut state = (self.count + m) as u64 + 7713;
            for t in 0..take {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let idx = (t * n + ((state >> 32) as usize % n)) / take;
                let row = &x[(m * n + idx) * c..][..c];
                for &v in row {
                    data.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
            writer.write_all(&data).map_err(fail)?;
        }
        Ok(())
    }
}
impl Exec for Capture {
    type A = Tensor;
    fn stem(&mut self, _: &str, c: &ConvBnAct, x: &Tensor) -> NResult<Tensor> {
        c.forward(x)
    }
    fn conv(
        &mut self,
        name: &str,
        c: &ConvBnAct,
        parts: &[&Tensor],
        res: Option<&Tensor>,
    ) -> NResult<Tensor> {
        let t = if let [x] = parts { (*x).clone() } else { Tensor::cat(parts, 1)? };
        let g = c.conv.config();
        self.record(name, &t, g.kernel, g.stride)?;
        let y = c.forward_cat(parts)?;
        if let Some(r) = res { Ok(r.add(&y)?) } else { Ok(y) }
    }
    fn rep_conv(&mut self, name: &str, r: &WsQARepConv3x3, x: &Tensor, _: bool) -> NResult<Tensor> {
        self.record(name, x, 3, 1)?;
        r.forward(x)
    }
    fn conv_f32(&mut self, name: &str, c: &ConvBnAct, x: &Tensor) -> NResult<Tensor> {
        self.conv(name, c, &[x], None)
    }
    fn area_attn_f32(&mut self, block: &AreaAttentionBlock, x: &Tensor, boundary: &str) -> NResult<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let a = effective_areas(h, w, block.areas);
        let l = (h * w) / a;
        let hd = block.head_dim();
        let scale = (hd as f64).powf(-0.5) as f32;
        self.record(&format!("{boundary}.qkv"), x, 1, 1)?;
        let qkv = block.qkv.forward(x)?;
        let v_sp = qkv.narrow(1, 2 * c, c)?;
        let prep = |sp: Tensor| -> folo_core::Result<Tensor> {
            sp.reshape([b, c, a, l])?
                .transpose(1, 2)?
                .contiguous()?
                .reshape([b * a, block.heads, hd, l])?
                .transpose(2, 3)?
                .contiguous()
        };
        let q = prep(qkv.narrow(1, 0, c)?)?;
        let k = prep(qkv.narrow(1, c, c)?)?;
        let v = prep(v_sp.clone())?;
        let attn = Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)?
            .reshape([b, a, l, c])?
            .transpose(2, 3)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape([b, c, h, w])?;
        // Depthwise 7×7 PE stays uncompressed in F16; record the dense 1×1 projections.
        let combined = attn.add(&block.pe.forward(&v_sp)?)?;
        self.record(&format!("{boundary}.proj"), &combined, 1, 1)?;
        let proj = block.proj.forward(&combined)?;
        let mid = x.add(&proj.mul(&block.gamma1.reshape([1, c, 1, 1])?)?)?;
        self.record(&format!("{boundary}.ffn1"), &mid, 1, 1)?;
        let f1 = block.ffn1.forward(&mid)?;
        self.record(&format!("{boundary}.ffn2"), &f1, 1, 1)?;
        let f2 = block.ffn2.forward(&f1)?;
        Ok(mid.add(&f2.mul(&block.gamma2.reshape([1, c, 1, 1])?)?)?)
    }
    fn aifi_f32(&mut self, blocks: &[AifiBlock], x: &Tensor, boundary: &str) -> NResult<Tensor> {
        let mut cur = x.clone();
        for (idx, blk) in blocks.iter().enumerate() {
            let (b, c, h, w) = cur.dims4()?;
            let n = h * w;
            let hd = blk.head_dim();
            let scale = (hd as f64).powf(-0.5) as f32;
            let pfx = format!("{boundary}{idx}");
            let t0 = cur.reshape([b, c, n])?.transpose(1, 2)?.contiguous()?;
            let h1 = blk.norm1.forward(&t0)?;
            self.record_tokens(&format!("{pfx}.qkv"), &h1)?;
            let qkv = blk.qkv.forward(&h1)?;
            let pe = Tensor::from_vec(build_2d_sincos_pe_vec(h, w, c), [1, n, c])?.to_device(cur.device())?;
            let q = qkv
                .narrow(2, 0, c)?
                .add(&pe)?
                .reshape([b, n, blk.heads, hd])?
                .transpose(1, 2)?
                .contiguous()?;
            let k = qkv
                .narrow(2, c, c)?
                .add(&pe)?
                .reshape([b, n, blk.heads, hd])?
                .transpose(1, 2)?
                .contiguous()?;
            let v = qkv.narrow(2, 2 * c, c)?.reshape([b, n, blk.heads, hd])?.transpose(1, 2)?.contiguous()?;
            let attn = Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)?.reshape([b, n, c])?;
            self.record_tokens(&format!("{pfx}.proj"), &attn)?;
            let o = blk.proj.forward(&attn)?;
            let t1 = t0.add(&o.mul(&blk.gamma1.reshape([1, 1, c])?)?)?;
            let h2 = blk.norm2.forward(&t1)?;
            self.record_tokens(&format!("{pfx}.ffn1"), &h2)?;
            let f1 = blk.ffn1.forward(&h2)?.silu()?;
            self.record_tokens(&format!("{pfx}.ffn2"), &f1)?;
            let f2 = blk.ffn2.forward(&f1)?;
            let t2 = t1.add(&f2.mul(&blk.gamma2.reshape([1, 1, c])?)?)?;
            cur = t2.transpose(1, 2)?.contiguous()?.reshape([b, c, h, w])?;
        }
        Ok(cur)
    }
    fn quantize(&mut self, _: &str, x: &Tensor) -> NResult<Tensor> {
        Ok(x.clone())
    }
    fn dequantize(&mut self, x: &Tensor) -> NResult<Tensor> {
        Ok(x.clone())
    }
    fn narrow(&mut self, x: &Tensor, i: usize, n: usize) -> NResult<Tensor> {
        Ok(x.narrow(1, i, n)?)
    }
    fn max_pool(&mut self, x: &Tensor, k: usize) -> NResult<Tensor> {
        Ok(x.max_pool2d(k, 1, k / 2)?)
    }
    fn upsample2(&mut self, x: &Tensor) -> NResult<Tensor> {
        Ok(x.upsample_nearest2d(2)?)
    }
    fn space_to_depth2_parts(&mut self, x: &Tensor, _: bool) -> NResult<[Tensor; 4]> {
        let s = space_to_depth_2x2(x)?;
        let c = x.dims()[1];
        Ok([s.narrow(1, 0, c)?, s.narrow(1, c, c)?, s.narrow(1, 2 * c, c)?, s.narrow(1, 3 * c, c)?])
    }
    fn dims(&self, x: &Tensor) -> [usize; 4] {
        x.dims().try_into().unwrap()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    let [weights, dir, list, dest, batch, samples] = a.as_slice() else {
        return Err("usage: lut_calibration WEIGHTS TRAIN_DIR FILE_LIST NEW_DIR BATCH SITES".into());
    };
    let batch = batch.parse::<usize>()?;
    let fill = samples.parse::<usize>()?;
    let bytes = fs::read(weights)?;
    let digest: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    let file = ModelFile::from_bytes(bytes)?;
    let meta = file.metadata();
    if !meta.fused
        || meta.dtype != FloatDType::F16
        || meta.config.has_o2o()
        || meta.config.num_classes != 80
        || !matches!(meta.config.scale.as_str(), "n" | "s" | "m" | "l" | "x")
        || meta.imgsz != 640
        || !(1..=32).contains(&batch)
        || !(1..=1024).contains(&fill)
    {
        return Err(
            "expected fused F16 COCO o2m FOLO or FOLO2 detector at 640, batch 1..32, sites 1..1024".into()
        );
    }
    let mut entries = Vec::new();
    for line in read_to_string(list)?.lines() {
        let name = line.trim();
        if name.is_empty() || Path::new(name).file_name() != Some(name.as_ref()) {
            return Err(format!("expected one training filename per line, got {name:?}").into());
        }
        let image = Path::new(dir).join(name);
        entries.push(ImageEntry { image, label: None, size: None, boxes: Vec::new(), weights: None });
    }
    entries.sort_by(|a, b| a.image.cmp(&b.image));
    if entries.is_empty() || entries.windows(2).any(|w| w[0].image == w[1].image) {
        return Err("provide at least one image with no duplicates".into());
    }
    folo_gpu::init()?;
    let device = folo_vision::train::resolve_device("gpu:0")?;
    let m = Detector::from_file_for_inference(&file, device, DType::F32)?;

    let part = FileDataset::new(Split::Train, m.classes().to_owned(), entries);
    let loader = DataLoader::new(
        Arc::new(part),
        LoaderConfig { workers: 2, u8_images: true, ..LoaderConfig::val(batch, 640) },
    )?;
    fs::create_dir(dest)?;
    let mut c = Capture { dir: dest.into(), fill, count: 0, out: HashMap::new() };
    let _g = folo_core::no_grad();
    for b in loader.epoch(0) {
        let b = b?;
        let x = Tensor::from_vec(b.images_u8, b.shape)?
            .to_device(device)?
            .to_dtype(m.dtype())?
            .div_scalar(255.)?;
        if let Some(model) = m.as_v2() {
            let feats = features_v2(model, &mut c, &x)?;
            for (i, (head, p)) in model.head.levels.iter().zip(&feats).enumerate() {
                let ib = format!("head.box.p{}", i + 3);
                let ic = format!("head.cls.p{}", i + 3);
                let z = c.rep_conv(&format!("{ib}.conv0"), &head.box_branch.conv0, p, false)?;
                let z = c.rep_conv(&format!("{ib}.conv1"), &head.box_branch.conv1, &z, false)?;
                c.record(&format!("{ib}.out"), &z, 1, 1)?;
                let x = if let Some(a) = &head.cls_branch.align {
                    c.conv_f32(&format!("{ic}.align"), a, p)?
                } else {
                    p.clone()
                };
                let z = c.rep_conv(&format!("{ic}.conv0"), &head.cls_branch.conv0, &x, false)?;
                c.record(&format!("{ic}.out"), &z, 1, 1)?;
            }
        } else if let Some(model) = m.as_v1() {
            let feats = features(model, &mut c, &x)?;
            for (i, (head, p)) in model.head.levels.iter().zip(&feats).enumerate() {
                let ib = format!("head.box.p{}", i + 3);
                let ic = format!("head.cls.p{}", i + 3);
                let z = c.conv_f32(&format!("{ib}.conv0"), &head.box_branch.conv0, p)?;
                let z = c.conv_f32(&format!("{ib}.conv1"), &head.box_branch.conv1, &z)?;
                c.record(&format!("{ib}.out"), &z, 1, 1)?;
                // Depthwise filters stay in F16. Sample the following pointwise projections.
                let cls = &head.cls_branch;
                let z = c.conv_f32(&format!("{ic}.pw0"), &cls.pw0, &cls.dw0.forward(p)?)?;
                let z = c.conv_f32(&format!("{ic}.pw1"), &cls.pw1, &cls.dw1.forward(&z)?)?;
                c.record(&format!("{ic}.out"), &z, 1, 1)?;
            }
        } else {
            return Err("unsupported detector".into());
        }
        c.count += b.meta.len();

        eprintln!("{} calibration images", c.count);
    }
    for v in c.out.values_mut() {
        v.flush()?;
    }
    // Write last so an interrupted capture cannot be mistaken for a complete dump.
    fs::write(Path::new(dest).join("source.sha256"), digest)?;
    Ok(())
}
