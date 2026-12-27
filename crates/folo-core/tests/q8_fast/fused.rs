use super::*;

#[allow(clippy::too_many_arguments)]
fn check_case(
    rng: &mut Rng,
    nhw: (usize, usize, usize),
    part_grids: &[Vec<Grid>],
    geom: (usize, usize, usize, usize),
    (silu, decouple, has_res, check_ref): (bool, bool, bool, bool),
    threads: &[usize],
    tag: &str,
) {
    let ((n, h, w), (o, k, s, pad)) = (nhw, geom);
    let (hw, (oh, ow)) = (h * w, q8::out_size(h, w, k, s, pad).unwrap());
    let (ohw, cin): (usize, usize) = (oh * ow, part_grids.iter().map(Vec::len).sum());
    let (out_g, res_g) = (range_grids(o, -0.5, 0.0, 3.0, 0.1), range_grids(o, -0.8, 0.0, 2.0, 0.07));
    let parts: Vec<_> = part_grids.iter().map(|gs| quant_rand(rng, n, gs.len(), hw, -0.6, 2.0, gs)).collect();
    let (_, rq, _) = quant_rand(rng, n, o, ohw, -0.6, 2.0, &res_g);
    let (wt, bias) = (rand_vec(rng, o * cin * k * k, -0.35, 0.35), rand_vec(rng, o, -0.4, 0.4));
    let gs_refs: Vec<&[Grid]> = part_grids.iter().map(Vec::as_slice).collect();
    let cv = if decouple {
        let cv = QConv::new_parts(&wt, &bias, (o, cin, k), s, pad, silu, &gs_refs, true);
        assert_eq!(cv.num_parts(), part_grids.len(), "{tag} num_parts");
        cv
    } else {
        let all_g: Vec<Grid> = part_grids.iter().flatten().copied().collect();
        QConv::new(&wt, &bias, (o, cin, k), s, pad, silu, &all_g)
    };
    let ref_parts: Vec<(&[u32], &[Grid])> =
        parts.iter().zip(part_grids).map(|((_, q, _), g)| (q.as_slice(), g.as_slice())).collect();
    let expected = check_ref.then(|| {
        ref_conv_parts(&RefConv {
            parts: &ref_parts,
            nhw,
            wt: &wt,
            bias: &bias,
            geom,
            silu,
            decouple,
            res: has_res.then_some((rq.as_slice(), res_g.as_slice())),
            out_grids: &out_g,
        })
    });
    let views: Vec<C4<'_>> = parts
        .iter()
        .zip(part_grids)
        .map(|((_, q, z), g)| c4(q, 0, (g.len() / 4) * hw, g.len(), z[0]))
        .collect();
    let zs: Vec<&[u8]> = parts.iter().map(|(_, _, z)| z.as_slice()).collect();
    let res = has_res.then(|| (c4(&rq, 0, (o / 4) * ohw, o, res_g[0].zero), res_g.as_slice()));
    let (words, mut first) = (n * (o / 4) * ohw, None::<(Vec<u32>, Vec<f32>)>);
    for &thr in threads {
        let (gq, gf) = run_conv_both(thr, &views, &zs, (n, h, w, o, ohw), &cv, res, &out_g);
        if let Some((fq, ff)) = &first {
            assert_eq!(&gq[..words], &fq[..words], "{tag} u8 thr={thr}");
            assert_f32_bits(&gf, ff, &format!("{tag} f32 thr={thr}"));
        } else {
            if let Some((wq, wf)) = &expected {
                assert_eq!(&gq[..words], wq.as_slice(), "{tag} u8 ref");
                assert_f32_bits(&gf, wf, &format!("{tag} f32 ref"));
            }
            first = Some((gq, gf));
        }
    }
}

/// Compare decoupled 1x1 QConv on matched `[c0, c1]` parts vs mismatched `[4, c-4]` parts (bit-exact parity).
fn check_split_parity(
    rng: &mut Rng,
    (n, h, w): (usize, usize, usize),
    (g0, g1): (Vec<Grid>, Vec<Grid>),
    o: usize,
    threads: usize,
    (silu, has_res): (bool, bool),
) {
    let ((c0, c1), hw) = ((g0.len(), g1.len()), h * w);
    let (c, all_g): (usize, Vec<Grid>) = (c0 + c1, g0.iter().chain(&g1).copied().collect());
    let (out_g, res_g) = (range_grids(o, -0.4, 0.0, 3.0, 0.05), range_grids(o, -0.6, 0.0, 2.0, 0.07));
    let ((_, x_all, z_all), (_, r_buf, _)) =
        (quant_rand(rng, n, c, hw, -0.3, 1.1, &all_g), quant_rand(rng, n, o, hw, -0.4, 1.2, &res_g));
    let (wt, bias) = (rand_vec(rng, o * c, -0.25, 0.25), rand_vec(rng, o, -0.2, 0.2));
    let cv = QConv::new_parts(&wt, &bias, (o, c, 1), 1, 0, silu, &[&g0, &g1], true);
    assert_eq!(cv.num_parts(), 2);
    let pv = [c4(&x_all, 0, c / 4 * hw, c0, z_all[0]), c4(&x_all, c0 / 4 * hw, c / 4 * hw, c1, z_all[c0])];
    let uv = [c4(&x_all, 0, c / 4 * hw, 4, z_all[0]), c4(&x_all, hw, c / 4 * hw, c - 4, z_all[4])];
    let res = has_res.then(|| (c4(&r_buf, 0, o / 4 * hw, o, res_g[0].zero), res_g.as_slice()));
    let (qp, fp) =
        run_conv_both(threads, &pv, &[&z_all[..c0], &z_all[c0..]], (n, h, w, o, hw), &cv, res, &out_g);
    let (qr, fr) =
        run_conv_both(threads, &uv, &[&z_all[..4], &z_all[4..]], (n, h, w, o, hw), &cv, res, &out_g);
    assert_eq!(&qp[..n * (o / 4) * hw], &qr[..n * (o / 4) * hw]);
    assert_f32_bits(&fp, &fr, "packed multi f32");
}

#[test]
fn fused_conv_noncontiguous_and_rowband_fill_match_exact_reference() {
    let mut rng = Rng::seed(7009);
    #[rustfmt::skip]
    let cases = [
        (1, 8, 8, 5, 1, 3, 1, 1, true, true, true),    (1, 8, 8, 5, 1, 3, 1, 1, false, true, true),
        (1, 8, 8, 1, 73, 1, 1, 0, true, true, true),   (2, 12, 12, 20, 20, 3, 1, 1, true, true, true),
        (1, 12, 12, 20, 20, 3, 1, 1, false, false, true), (1, 16, 16, 40, 40, 3, 2, 1, true, true, true),
        (1, 8, 8, 96, 96, 3, 2, 1, true, false, true), (1, 8, 8, 128, 128, 3, 1, 1, true, false, false),
        (1, 16, 16, 25, 29, 1, 1, 0, true, true, true), (1, 16, 16, 25, 29, 1, 1, 0, false, true, true),
    ];
    for &(n, c, o, h, w, k, s, pad, silu, has_res, check_ref) in &cases {
        let g = [range_grids(c, -0.4, -0.05, 2.5, 0.0)];
        let tag = format!("single {n},{c}->{o},{h}x{w},k{k}s{s}");
        check_case(&mut rng, (n, h, w), &g, (o, k, s, pad), (silu, false, has_res, check_ref), &[1, 8], &tag);
    }
    for &(h, w, k, pad, silu) in &[(13, 20, 3, 1, true), (9, 29, 1, 0, false)] {
        let gs = [lin_grids(8, 0.003, 0.0004, 25, 0), lin_grids(8, 0.04, 0.005, 85, 0)];
        check_case(
            &mut rng,
            (2, h, w),
            &gs,
            (8, k, 1, pad),
            (silu, true, true, true),
            &[4],
            &format!("multi k={k}"),
        );
    }
}

#[test]
fn fused_3x3_strip_and_multipart_1x1_match_exact_reference() {
    let mut rng = Rng::seed(7012);
    #[rustfmt::skip]
    let s2_cases = [
        (1, 4, 0, 4, 1, 1, true, false),   (1, 4, 0, 4, 1, 49, true, false),
        (2, 8, 0, 8, 2, 3, false, true),   (1, 8, 4, 12, 3, 55, false, true),
        (1, 8, 0, 8, 8, 16, true, true),   (1, 8, 0, 8, 8, 32, false, true),
        (1, 8, 0, 8, 8, 64, true, true),   (1, 8, 0, 8, 8, 80, true, false),
        (2, 8, 4, 12, 29, 35, true, true), (1, 16, 0, 16, 40, 41, false, true),
    ];
    for &(n, c0, c1, o, h, w, silu, has_res) in &s2_cases {
        let mut gs = vec![range_grids(c0, -0.4, 0.0, 2.0, 0.1)];
        if c1 > 0 {
            gs.push(range_grids(c1, -0.3, 0.0, 1.5, 0.1));
        }
        check_case(
            &mut rng,
            (n, h, w),
            &gs,
            (o, 3, 2, 1),
            (silu, false, has_res, true),
            &[1, 4],
            &format!("s2 {h}x{w}"),
        );
    }
    for &w in &[80usize, 81, 88] {
        let g = [range_grids(64, -0.3, 0.0, 1.8, 0.02)];
        check_case(
            &mut rng,
            (1, 80, w),
            &g,
            (8, 3, 1, 1),
            (true, false, true, true),
            &[1, 4],
            &format!("s1 w={w}"),
        );
    }
    for &pc in &[2usize, 4, 8, 9] {
        let gs: Vec<_> = (0..pc).map(|p| range_grids(4, -0.3, 0.0, 1.5 + 0.1 * p as f32, 0.1)).collect();
        check_case(
            &mut rng,
            (2, 7, 13),
            &gs,
            (8, 1, 1, 0),
            (true, false, false, true),
            &[4],
            &format!("1x1 {pc}-part"),
        );
    }
    let gs = (lin_grids(8, 0.004, 0.0002, 20, 0), lin_grids(8, 0.04, 0.003, 90, 0));
    check_split_parity(&mut rng, (1, 7, 11), gs, 8, 1, (true, false));
}

#[test]
fn long_3x3_reductions_match_reference_across_full_and_tail_tiles() {
    let mut rng = Rng::seed(0x3c4);
    // 128 inputs give 288 packed dot products per output. Exercise the 24-pixel
    // loop followed by each tail width, with distinct zero points and an add.
    let grids = [lin_grids(128, 0.007, 0.0001, 17, 1)];
    for (stride, w) in [(1, 31), (2, 79), (1, 47)] {
        check_case(
            &mut rng,
            (1, 5, w),
            &grids,
            (8, 3, stride, 1),
            (true, false, true, true),
            &[1, 4],
            &format!("long 3x3 s{stride} w={w}"),
        );
    }
}

#[test]
fn packed_multipart_1x1_matches_unpacked_bit_exact() {
    let mut rng = Rng::seed(7099);
    #[rustfmt::skip]
    let cases = [
        (1, 32, 33, 16, 24, 20, 1, true, true),  (1, 17, 61, 16, 24, 20, 1, true, false),
        (1, 32, 34, 16, 24, 20, 1, false, true), (1, 19, 55, 16, 24, 20, 1, true, true),
        (1, 40, 28, 16, 24, 20, 1, false, true), (1, 29, 37, 64, 64, 64, 4, true, false),
        (2, 7, 59, 96, 100, 16, 1, true, true),
    ];
    for &(n, h, w, c0, c1, o, thr, silu, has_res) in &cases {
        let g0 =
            (0..c0).map(|i| Grid { scale: 0.004 + 0.0002 * i as f32, zero: 15 + (i % 7) as u8 }).collect();
        let g1 =
            (0..c1).map(|i| Grid { scale: 0.04 + 0.002 * i as f32, zero: 95 + (i % 11) as u8 }).collect();
        check_split_parity(&mut rng, (n, h, w), (g0, g1), o, thr, (silu, has_res));
    }
}
