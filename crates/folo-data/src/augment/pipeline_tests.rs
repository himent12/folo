use super::*;
use crate::augment::mosaic_affine;
use crate::dataset::{InMemoryDataset, Split};
use crate::test_util::assert_f32_bits_eq;

#[test]
fn symmetric_bounds_keep_legacy_pixels_boxes_and_rng() {
    let mut image = Image::new(64, 64, [0; 3]);
    for (i, channel) in image.data.iter_mut().enumerate() {
        *channel = (i * 73 + i / 29) as u8;
    }
    let fetch = |i| {
        Ok(Fetched::decoded(
            i,
            Sample {
                image: image.clone(),
                boxes: vec![BBox::new(0, 0.5, 0.5, 0.4, 0.6)],
                weights: Some(vec![0.75]),
            },
        ))
    };
    let legacy = AugmentConfig { scale: 0.75, close_mosaic: 4, ..Default::default() };
    let explicit = AugmentConfig { scale_min: Some(0.25), scale_max: Some(1.75), scale: 0.0, ..legacy };
    let compare = |legacy, explicit, epoch| {
        let run = |cfg| {
            let mut rng = Rng::derive(&[42, epoch as u64]);
            let tf = TrainTransform::train(64, cfg, epoch, 20);
            let out = tf.apply(0, 1, &fetch, &mut rng).unwrap();
            (out.sample, rng.next_u64())
        };
        let (a, next_a) = run(legacy);
        let (b, next_b) = run(explicit);
        assert_eq!(next_a, next_b);
        assert_eq!(a.image.data, b.image.data);
        crate::test_util::assert_boxes_bit_exact(&a.boxes, &b.boxes, "symmetric jitter");
        assert_eq!(a.weights, b.weights);
    };
    for epoch in [0, 15, 16, 19] {
        compare(legacy, explicit, epoch);
    }

    // At 2/3 strength the rounded upper endpoint and the scaled radius differ by one ULP.
    let legacy = AugmentConfig { scale: 0.3, decay_epochs: 3, ..legacy };
    let explicit =
        AugmentConfig { scale_min: Some(1.0 - legacy.scale), scale_max: Some(1.0 + legacy.scale), ..legacy };
    assert_eq!(serde_json::to_string(&explicit).unwrap(), serde_json::to_string(&legacy).unwrap());
    assert_eq!(explicit.for_epoch(14, 20), legacy.for_epoch(14, 20));
    compare(legacy, explicit, 14);
}

fn check_planar(
    tf: TrainTransform,
    size: [u32; 2],
    ds: &dyn Dataset,
    ctx: Option<&VfmContext<'_>>,
) -> (Transformed, Option<VfmSamples>) {
    let mut rng = Rng::new(42);
    let mut planar_rng = rng.clone();
    let (out, vfm) = tf
        .apply_rect_inner(size, 0, ds.len(), &|i| ds.get(i).map(|sm| Fetched::decoded(i, sm)), &mut rng, ctx)
        .unwrap();
    let [mut r, mut g, mut b] = std::array::from_fn(|_| vec![0u8; (size[0] * size[1]) as usize]);
    let meta = tf
        .apply_into_planar(
            size,
            0,
            ds.len(),
            &|i| ds.get(i).map(|sm| FetchedSample::decoded(i, sm)),
            &mut planar_rng,
            &mut PlanarDst::U8 { r: &mut r, g: &mut g, b: &mut b },
            ctx,
        )
        .unwrap();
    assert_eq!(rng.next_u64(), planar_rng.next_u64(), "rng stream diverged for {tf:?}");
    assert_eq!(meta.weights.is_some(), out.sample.weights.is_some());
    if let Some(weights) = &out.sample.weights {
        assert_f32_bits_eq(meta.weights.as_ref().unwrap(), weights, "planar weights");
    }
    crate::test_util::assert_boxes_bit_exact(&meta.boxes, &out.sample.boxes, "planar boxes");
    if ctx.is_some() {
        let (got, want) = (meta.vfm.as_ref().unwrap(), vfm.as_ref().unwrap());
        for (a, b) in [(&got.p5, &want.p5), (got.p4.as_ref().unwrap(), want.p4.as_ref().unwrap())] {
            assert_f32_bits_eq(&a.target, &b.target, "planar VFM target");
            assert_f32_bits_eq(&a.mask, &b.mask, "planar VFM mask");
        }
    }
    let pixels = out.sample.image.data.as_chunks::<3>().0;
    assert_eq!(pixels.len(), r.len());
    for (i, px) in pixels.iter().enumerate() {
        assert_eq!([r[i], g[i], b[i]], *px, "{size:?} at pixel {i} for {tf:?}");
    }
    (out, vfm)
}

#[test]
fn extreme_jitter_keeps_weights_and_both_vfm_grids_aligned() {
    // The feature channels encode [1, u, v] up to a common scale, recoverable after L2 normalization.
    let dir = folo_test_support::TestDir::new("lsj-vfm");
    let grid = (0..8).flat_map(|y| (0..8).flat_map(move |x| [16, 2 * x + 1, 2 * y + 1])).collect();
    crate::test_util::write_vfm_bank(dir.path(), 8, 8, 3, &[("img.png", 1.0, grid)]);
    let store = VfmStore::open(dir.path()).unwrap();
    let ctx = VfmContext {
        store: &store,
        lookup: &|_| store.lookup_name("img.png"),
        want_p4: true,
        want_p3: false,
    };
    let sample = Sample {
        image: Image::new(256, 256, [200; 3]),
        boxes: vec![
            BBox::new(0, 0.5, 0.5, 0.02, 0.02), // too small at 0.15x
            BBox::new(1, 0.5, 0.5, 1.0, 1.0),
            BBox::new(2, 0.5, 0.5, 0.5, 0.1), // too thin at both scales
            BBox::from_xyxy(3, [0.0, 0.4, 0.27, 0.47]), // less than 10% visible at 2x
        ],
        weights: Some(vec![0.1, 0.3, 0.5, 0.7]),
    };
    let ds = InMemoryDataset { samples: vec![sample], classes: vec![], split: Split::Train };
    for zoom in [0.1, 0.15, 2.0] {
        let cfg = AugmentConfig {
            scale_min: Some(zoom),
            scale_max: Some(zoom),
            max_aspect: 4.0,
            ..AugmentConfig::none()
        };
        let mosaic = AugmentConfig { mosaic: 1.0, ..cfg };
        check_planar(TrainTransform::train(256, mosaic, 0, 1), [256; 2], &ds, Some(&ctx));
        let (out, vfm) = check_planar(TrainTransform::train(256, cfg, 0, 1), [256; 2], &ds, Some(&ctx));
        let boxes = &out.sample.boxes;
        let (classes, weights): (&[u32], &[f32]) = match zoom {
            0.1 => (&[1], &[0.3]),
            0.15 => (&[1, 3], &[0.3, 0.7]),
            _ => (&[0, 1], &[0.1, 0.3]),
        };
        assert_eq!(boxes.iter().map(|b| b.class).collect::<Vec<_>>(), classes);
        assert_eq!(out.sample.weights.unwrap(), weights);
        assert!(boxes.iter().all(|b| b.area() > 0.0 && b.xyxy().iter().all(|x| (0.0..=1.0).contains(x))));
        let full = boxes.iter().find(|b| b.class == 1).unwrap();
        assert!((full.w - zoom.min(1.0)).abs() < 1e-6);

        let grids = vfm.unwrap();
        if zoom == 0.1 {
            assert!(grids.p5.mask.iter().all(|&m| m == 0.0));
            assert!(grids.p4.as_ref().unwrap().mask.contains(&1.0));
        }
        for g in [grids.p5, grids.p4.unwrap()] {
            let n = g.gw;
            let source = |i: usize| 0.5 + ((i as f32 + 0.5) / n as f32 - 0.5) / zoom;
            let center = |i: usize| ((i * 256 + 128) / n) as u32;
            for (i, &mask) in g.mask.iter().enumerate() {
                let (u, v) = (source(i % n), source(i / n));
                let valid = (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v);
                assert_eq!(mask, f32::from(valid));
                let rgb = out.sample.image.pixel(center(i % n), center(i / n));
                assert_eq!(rgb, if valid { [200; 3] } else { [PAD_VALUE; 3] });
                let [a, b, c] = std::array::from_fn(|ch| g.target[ch * n * n + i]);
                if valid {
                    assert!((b / a - u).abs() < 1e-5 && (c / a - v).abs() < 1e-5);
                } else {
                    assert_eq!([a, b, c], [0.0; 3]);
                }
            }
        }
    }
}

#[test]
fn mosaic_drops_outer_edge_sliver_and_planar_matches_apply_bit_exact() {
    let s = 400u32;
    let cfg = AugmentConfig {
        mosaic: 1.0,
        mixup: 0.0,
        hsv: [0.0; 3],
        fliplr: 0.0,
        flipud: 0.0,
        scale: 0.5,
        translate: 0.0,
        degrees: 0.0,
        shear: 0.0,
        ..AugmentConfig::default()
    };
    let sliver_samples = |xc: i64, yc: i64| {
        let (x1b, y1b) = ((s as i64 - xc) as f32, (s as i64 - yc) as f32);
        let empty = |c: [u8; 3]| Sample { image: Image::new(s, s, c), boxes: vec![], weights: None };
        [
            Sample {
                image: Image::new(s, s, [200, 40, 40]),
                boxes: vec![
                    BBox::from_pixel_xyxy(0, [0.0, y1b + 20.0, x1b + 6.0, y1b + 160.0], s, s),
                    BBox::from_pixel_xyxy(1, [x1b + 40.0, y1b + 40.0, x1b + 140.0, y1b + 140.0], s, s),
                ],
                weights: None,
            },
            empty([40, 200, 40]),
            empty([40, 40, 200]),
            empty([180, 180, 40]),
        ]
    };
    let find_seed = |skip_tt: bool| {
        (0u64..10_000)
            .find_map(|seed| {
                let mut r = Rng::new(seed);
                if skip_tt {
                    let _ = (r.chance(cfg.mosaic), r.below(4), r.below(4), r.below(4));
                }
                let (xc, yc) = (
                    r.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64,
                    r.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64,
                );
                let _ = r.uniform(-cfg.degrees, cfg.degrees);
                let scale = r.uniform(1.0 - cfg.scale, 1.0 + cfg.scale);
                (xc <= 240 && yc <= 240 && scale <= 0.55).then_some((seed, xc, yc))
            })
            .expect("seed with outer crop and scale <= 0.55")
    };

    let (seed, xc, yc) = find_seed(false);
    let parts = sliver_samples(xc, yc);
    let direct = mosaic_affine([&parts[0], &parts[1], &parts[2], &parts[3]], s, &cfg, &mut Rng::new(seed));
    assert_eq!((direct.boxes.len(), direct.boxes[0].class), (1, 1));

    let (tt_seed, mxc, myc) = find_seed(true);
    let make_ds = |samples: [Sample; 4]| InMemoryDataset {
        samples: samples.to_vec(),
        classes: vec!["sliver".into(), "normal".into()],
        split: Split::Train,
    };
    let applied = TrainTransform::train(s, cfg, 0, 0)
        .apply_dataset(&make_ds(sliver_samples(mxc, myc)), 0, &mut Rng::new(tt_seed))
        .unwrap();
    assert!(
        applied.sample.boxes.iter().all(|b| b.class != 0)
            && applied.sample.boxes.iter().any(|b| b.class == 1)
    );

    let mut parts_w = parts.clone();
    parts_w[0].weights = Some(vec![0.25, 0.85]);
    for ds in [make_ds(parts), make_ds(parts_w)] {
        for aug in [
            cfg,
            AugmentConfig { degrees: 12.0, shear: 4.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig { mixup: 1.0, degrees: 8.0, fliplr: 0.5, ..cfg },
            AugmentConfig { mosaic: 0.0, degrees: 10.0, shear: 3.0, ..cfg },
            AugmentConfig { copy_paste: 1.0, degrees: 8.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig { copy_paste: 1.0, copy_paste_min_weight: 0.5, fliplr: 0.5, ..cfg },
            AugmentConfig { copy_paste: 1.0, mixup: 1.0, fliplr: 0.5, ..cfg },
            AugmentConfig { blur_prob: 1.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig { gray_prob: 1.0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, ..cfg },
            AugmentConfig { erasing_prob: 1.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig {
                copy_paste: 1.0,
                mixup: 1.0,
                blur_prob: 1.0,
                gray_prob: 1.0,
                erasing_prob: 1.0,
                hsv: [0.015, 0.7, 0.4],
                degrees: 6.0,
                fliplr: 0.5,
                flipud: 0.5,
                ..cfg
            },
        ] {
            let tf = TrainTransform::train(s, aug, 0, 0);
            for size in [[s, s], [s, s / 2], [s / 2, s]] {
                check_planar(tf, size, &ds, None);
            }
        }
    }
}
