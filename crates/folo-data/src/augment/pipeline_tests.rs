use super::*;
use crate::augment::mosaic_affine;
use crate::dataset::{InMemoryDataset, Split};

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
                let plane = (size[0] * size[1]) as usize;
                let mut rng_apply = Rng::new(42);
                let want = if size == [s, s] {
                    tf.apply_dataset(&ds, 0, &mut rng_apply)
                } else {
                    tf.apply_dataset_rect(size, &ds, 0, &mut rng_apply)
                }
                .unwrap();
                let (mut r, mut g, mut b) = (vec![0u8; plane], vec![0u8; plane], vec![0u8; plane]);
                let mut rng_planar = Rng::new(42);
                let meta = tf
                    .apply_into_planar(
                        size,
                        0,
                        ds.len(),
                        &|i| ds.get(i).map(|sm| FetchedSample::decoded(i, sm)),
                        &mut rng_planar,
                        &mut PlanarDst::U8 { r: &mut r, g: &mut g, b: &mut b },
                        None,
                    )
                    .unwrap();
                assert_eq!(rng_apply.next_u64(), rng_planar.next_u64(), "rng stream diverged for {aug:?}");
                assert_eq!(meta.boxes.len(), want.sample.boxes.len());
                assert_eq!(meta.weights, want.sample.weights);
                for (gb, wb) in meta.boxes.iter().zip(&want.sample.boxes) {
                    assert_eq!(gb.class, wb.class);
                    assert_eq!(
                        [gb.cx.to_bits(), gb.cy.to_bits(), gb.w.to_bits(), gb.h.to_bits()],
                        [wb.cx.to_bits(), wb.cy.to_bits(), wb.w.to_bits(), wb.h.to_bits()],
                    );
                }
                let pixels = want.sample.image.data.as_chunks::<3>().0;
                assert_eq!(pixels.len(), plane);
                for (i, px) in pixels.iter().enumerate() {
                    assert_eq!([r[i], g[i], b[i]], *px, "{size:?} at pixel {i} for {aug:?}");
                }
            }
        }
    }
}
