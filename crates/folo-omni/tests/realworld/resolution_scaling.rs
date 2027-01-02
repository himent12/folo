//! Integration tests for practical resolution scaling in `folo-omni`:
//! SPD perception stem + windowed 2-D RoPE attention, decoupled pixel-perception + d4 latent
//! dynamics, and 1080p/720p letterbox/unletterbox streaming.

use crate::common::{prelude::*, *};
use folo_core::testing::{GradCheck, grad_check_with};
use folo_data::{Letterbox, LetterboxOptions, letterbox};
use folo_world::{WorldModel, WorldVae, WorldVaeConfig};

fn assert_dets_unmapped(got: &[Detection], raw: &[Detection], lb: &Letterbox, label: &str) {
    assert!(!got.is_empty() && got.len() == raw.len(), "{label}: count mismatch");
    for (g, r) in got.iter().zip(raw) {
        let (want, actual) = (lb.unmap_xyxy(r.bbox.to_array()), g.bbox.to_array());
        assert!(
            g.class == r.class
                && (g.score - r.score).abs() < 1e-6
                && actual.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-4)
        );
    }
}

#[test]
fn spd_stem_windowed_attn_grad_check_and_pixel_perception_latent_d4() {
    // 1. SPD stem + windowed 2-D RoPE non-square forward, .folo roundtrip & grad_check.
    assert_json_omits_and_roundtrips(
        &tiny_cfg(64, 64, 2, 2),
        &["spd_stem", "attn_window", "pixel_perception"],
    );
    let cfg = tiny_cfg(128, 96, 3, 2).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4);
    let model = new_model(cfg.clone(), 901);
    assert!(model.named_tensors().iter().any(|t| t.name == "encoder.stem_spd.conv.weight"));
    let mut rng = Rng::seed(902);
    let img_t = randn([1, 3, 96, 128], 0.5, &mut rng);
    let (head, neck, _) = model.forward_vision(&img_t).unwrap();
    assert_eq!((&neck.n3.dims()[2..], head.box_raw.dims()[2]), (&[12usize, 16][..], 12 * 16 + 6 * 8 + 3 * 4));
    let (loaded, lmeta) = roundtrip_omni_bytes(&model, OdeSolver::Euler, 2, None);
    assert_eq!(lmeta.model, cfg);
    assert_bits_eq(
        &model.forward_vision(&img_t).unwrap().0.cls_raw,
        &loaded.forward_vision(&img_t).unwrap().0.cls_raw,
        "spd roundtrip",
    );

    let gc_m =
        new_model(tiny_cfg(64, 32, 2, 1).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4), 903);
    let opts = GradCheck { eps: 1e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 903 };
    let (gx, x_t_gc, ctx_gc) = (
        randn([1, 3, 32, 64], 0.3, &mut rng),
        randn([1, 3, 32, 64], 0.3, &mut rng),
        randn([1, 3, 32, 64], 0.3, &mut rng),
    );
    grad_check_with(
        |vs| gc_m.forward_vision(&vs[0]).map_err(|e| map_err("fv", e))?.0.cls_raw.square()?.mean_all(),
        &[gx],
        &opts,
    )
    .unwrap();
    let (t_gc, tau_gc, act_gc) = (t_f32(&[0.35], [1]), Tensor::zeros([1]), t_u32(&[1], [1]));
    grad_check_with(
        |vs| {
            let out = gc_m
                .predict_velocity_omni(&vs[0], &ctx_gc, &t_gc, &tau_gc, &act_gc, None, None, true)
                .map_err(|e| map_err("pvo", e))?;
            out.velocity
                .square()?
                .mean_all()?
                .add(&out.future_pyramid.as_ref().unwrap().f3.square()?.mean_all()?)
        },
        &[x_t_gc],
        &opts,
    )
    .unwrap();

    // 2. Decoupled pixel_perception + d4 latent dynamics: validation, zero-init, engines & trainer guard.
    check_bad_cases(
        [
            tiny_cfg(128, 96, 2, 2).with_pixel_perception(true),
            tiny_cfg(128, 96, 2, 2).with_latent(4, 8).with_pixel_perception(true),
            tiny_cfg(100, 96, 2, 2).with_latent(4, 4).with_pixel_perception(true),
        ],
        OmniModelConfig::validate,
    );
    let pp_cfg = tiny_cfg(128, 96, 3, 2)
        .with_latent(4, 4)
        .with_pixel_perception(true)
        .with_spd_stem(true)
        .with_attn_window(4)
        .with_max_grid_hw(4)
        .with_memory_channels(4);
    let mk_vae = || {
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8), &mut Rng::seed(912))
            .unwrap()
    };
    let lat = LatentOmniModel::new(new_model(pp_cfg.clone(), 911), mk_vae()).unwrap();
    let pctx = lat.omni().extract_perception_context(&randn([1, 6, 96, 128], 0.5, &mut rng)).unwrap();
    let (z_t, z_ctx, t, tau, act) = (
        randn([1, 4, 24, 32], 0.5, &mut rng),
        randn([1, 8, 24, 32], 0.5, &mut rng),
        t_f32(&[0.3], [1]),
        t_f32(&[0.1], [1]),
        t_u32(&[0, 1], [1, 2]),
    );
    let vel_out = vel_step(lat.omni(), &z_t, &z_ctx, &t, &tau, &act, None, Some(&pctx), true);
    close(
        &z_t.add(&vel_out.velocity.mul_scalar(0.7).unwrap()).unwrap(),
        &z_ctx.narrow(1, 4, 4).unwrap().mul_scalar(0.9).unwrap(),
        1e-5,
        "step-0 zero-init",
    );
    assert_eq!(vel_out.future_pyramid.as_ref().unwrap().f3.dims()[2..], [12, 16]);
    assert_eq!(lat.predict_velocity(&z_t, &z_ctx, &t, &tau, &act).unwrap().velocity.dims(), [1, 4, 24, 32]);

    let (img, img2, nms) =
        (make_test_image(128, 96, 2), make_test_image(128, 96, 3), nms_conf_iou_max(0.05, 0.5, 16));
    let mut r_eng = rollout_reset(
        LatentOmniModel::new(clone_w(lat.omni()), mk_vae()).unwrap(),
        &[img.clone(), img2.clone()],
        1,
        true,
        42,
    );
    assert_eq!(r_eng.step(&act_d(1)).unwrap().frame.dims(), [1, 3, 96, 128]);
    let mut tde = td_eng(lat, &nms, 0.25);
    tde.reset(&img, 42).unwrap();
    assert!(
        tde.detect_next(&img2, Some(&act_d(1))).unwrap().used_prior
            && tde.anticipate(&disc_acts(&[0, 1])).unwrap().len() == 2
    );

    // 3. 1080p & 720p letterbox/stretch/unletterbox streaming coordinate roundtrip.
    let m_lb =
        new_model(tiny_cfg(128, 96, 2, 2).with_spd_stem(true).with_attn_window(4).with_max_grid_hw(4), 921);
    boost_cls_bias(&m_lb, 1.5);
    let nms_lb = nms_conf_iou_max(0.1, 0.5, 12);
    let (img_1080, img_720) = (make_test_image(1920, 1080, 1), make_test_image(1280, 720, 2));
    let (lb_img_1080, lb_1080) = letterbox(&img_1080, 128, 96, &LetterboxOptions::default());
    let (lb_img_720, lb_720) = letterbox(&img_720, 128, 96, &LetterboxOptions::default());
    let raw_1080 = m_lb.detect_image(&lb_img_1080, &nms_lb, 0.25).unwrap();
    assert_dets_unmapped(
        &m_lb.detect_image_letterboxed(&img_1080, &nms_lb, 0.25).unwrap(),
        &raw_1080,
        &lb_1080,
        "letterboxed",
    );

    assert!(OmniReflexRunner::new(nms_lb.clone(), 0.25).unwrap().step(&m_lb, None, &img_1080).is_err());
    let mut reflex_lb =
        OmniReflexRunner::new(nms_lb.clone(), 0.25).unwrap().with_resize_policy(OmniResizePolicy::Letterbox);
    assert_dets_unmapped(
        &reflex_lb.step(&m_lb, None, &img_1080).unwrap().detections,
        &raw_1080,
        &lb_1080,
        "reflex 1080p",
    );

    let mut tde_raw = td_eng(clone_w(&m_lb), &nms_lb, 0.25);
    let (rt0, rt1) = (
        tde_raw.reset(&lb_img_1080, 77).unwrap(),
        tde_raw.detect_next(&lb_img_720, Some(&act_d(1))).unwrap(),
    );
    let mut tde_lb = td_eng(m_lb, &nms_lb, 0.25).with_resize_policy(OmniResizePolicy::Letterbox);
    assert_dets_unmapped(
        &tde_lb.reset(&img_1080, 77).unwrap().detections,
        &rt0.detections,
        &lb_1080,
        "tde reset",
    );
    assert_dets_unmapped(
        &tde_lb.detect_next(&img_720, Some(&act_d(1))).unwrap().detections,
        &rt1.detections,
        &lb_720,
        "tde next",
    );
}
