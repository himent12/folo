//! Sparse-pruned exact rectangular Hungarian (Kuhn-Munkres) linear assignment for IoU track association.

use crate::boxes::{IouKind, Xyxy, iou as box_iou};
use crate::nms::Detection;

use super::Track;

const DISALLOWED_COST: f64 = 1e6;

/// Exact minimum-cost linear assignment for rectangular `n_rows × n_cols` matrices (sorted by ascending `row`).
pub(crate) fn hungarian(n_rows: usize, n_cols: usize, costs: &[f64]) -> Vec<(usize, usize)> {
    if n_rows == 0 || n_cols == 0 {
        return Vec::new();
    }
    if n_rows > n_cols {
        let mut transposed = vec![0.0f64; n_rows * n_cols];
        for r in 0..n_rows {
            for c in 0..n_cols {
                transposed[c * n_rows + r] = costs[r * n_cols + c];
            }
        }
        let mut pairs: Vec<(usize, usize)> =
            hungarian(n_cols, n_rows, &transposed).into_iter().map(|(c, r)| (r, c)).collect();
        pairs.sort_unstable_by_key(|&(r, _)| r);
        return pairs;
    }

    let (mut u, mut v) = (vec![0.0f64; n_rows + 1], vec![0.0f64; n_cols + 1]);
    let (mut p, mut way) = (vec![0usize; n_cols + 1], vec![0usize; n_cols + 1]);
    let (mut minv, mut used) = (vec![0.0f64; n_cols + 1], vec![false; n_cols + 1]);

    for i in 1..=n_rows {
        p[0] = i;
        let mut j0 = 0usize;
        minv.fill(f64::INFINITY);
        used.fill(false);
        loop {
            used[j0] = true;
            let (i0, mut delta, mut j1) = (p[j0], f64::INFINITY, 0usize);
            let row_off = (i0 - 1) * n_cols;
            for j in 1..=n_cols {
                if !used[j] {
                    let cur = costs[row_off + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        (minv[j], way[j]) = (cur, j0);
                    }
                    if minv[j] < delta {
                        (delta, j1) = (minv[j], j);
                    }
                }
            }
            for j in 0..=n_cols {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        }
    }

    let mut pairs: Vec<(usize, usize)> = p
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(_, &row)| row != 0)
        .map(|(j, &row)| (row - 1, j - 1))
        .collect();
    pairs.sort_unstable_by_key(|&(r, _)| r);
    pairs
}

fn compact_active(flags: &[bool]) -> (Vec<usize>, Vec<usize>) {
    let (mut active, mut to_compact) = (Vec::new(), vec![usize::MAX; flags.len()]);
    for (i, &has) in flags.iter().enumerate() {
        if has {
            to_compact[i] = active.len();
            active.push(i);
        }
    }
    (active, to_compact)
}

/// Associate `tracks` with `dets` by optimal IoU matching (`IoU >= min_iou`, class-matched when `class_aware`).
pub(crate) fn associate(
    tracks: &[&Track],
    dets: &[&Detection],
    min_iou: f32,
    class_aware: bool,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    let (nt, nd) = (tracks.len(), dets.len());
    if nt == 0 || nd == 0 {
        return (Vec::new(), (0..nt).collect(), (0..nd).collect());
    }

    let track_boxes: Vec<Xyxy> = tracks.iter().map(|t| t.kalman.bbox()).collect();
    let (mut edges, mut row_has, mut col_has) = (Vec::new(), vec![false; nt], vec![false; nd]);
    for (ti, (track, tb)) in tracks.iter().zip(&track_boxes).enumerate() {
        for (di, det) in dets.iter().enumerate() {
            if class_aware && track.class_id != det.class {
                continue;
            }
            let iou = box_iou(tb, &det.bbox, IouKind::Iou);
            if iou.is_finite() && iou >= min_iou {
                edges.push((ti, di, (1.0 - iou as f64).clamp(0.0, 1.0)));
                (row_has[ti], col_has[di]) = (true, true);
            }
        }
    }
    if edges.is_empty() {
        return (Vec::new(), (0..nt).collect(), (0..nd).collect());
    }

    let ((active_rows, row_to_c), (active_cols, col_to_c)) =
        (compact_active(&row_has), compact_active(&col_has));
    let (r_act, c_act) = (active_rows.len(), active_cols.len());
    let mut compact_costs = vec![DISALLOWED_COST; r_act * c_act];
    for &(ti, di, cost) in &edges {
        compact_costs[row_to_c[ti] * c_act + col_to_c[di]] = cost;
    }

    let assigned = hungarian(r_act, c_act, &compact_costs);
    let (mut matched, mut t_used, mut d_used) =
        (Vec::with_capacity(assigned.len()), vec![false; nt], vec![false; nd]);
    for (rc, cc) in assigned {
        if compact_costs[rc * c_act + cc] < DISALLOWED_COST * 0.5 {
            let (ti, di) = (active_rows[rc], active_cols[cc]);
            matched.push((ti, di));
            (t_used[ti], d_used[di]) = (true, true);
        }
    }
    (matched, (0..nt).filter(|&i| !t_used[i]).collect(), (0..nd).filter(|&i| !d_used[i]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::kalman::KalmanBox;
    use crate::track::{Track, TrackState};

    #[test]
    fn hungarian_optimum_and_sparse_pruning() {
        fn brute(r: usize, c: usize, costs: &[f64]) -> f64 {
            fn dfs(
                row: usize,
                r: usize,
                c: usize,
                costs: &[f64],
                used: &mut [bool],
                acc: f64,
                best: &mut f64,
            ) {
                if row == r {
                    *best = (*best).min(acc);
                    return;
                }
                for col in 0..c {
                    if !used[col] {
                        used[col] = true;
                        dfs(row + 1, r, c, costs, used, acc + costs[row * c + col], best);
                        used[col] = false;
                    }
                }
            }
            if r > c {
                let mut t = vec![0.0; r * c];
                for i in 0..r {
                    for j in 0..c {
                        t[j * r + i] = costs[i * c + j];
                    }
                }
                return brute(c, r, &t);
            }
            let (mut best, mut used) = (f64::INFINITY, vec![false; c]);
            dfs(0, r, c, costs, &mut used, 0.0, &mut best);
            best
        }

        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / ((1u64 << 31) as f64)
        };
        for &(r, c) in &[(1, 1), (2, 3), (3, 2), (4, 4), (3, 5), (5, 3)] {
            for _ in 0..25 {
                let costs: Vec<f64> =
                    (0..r * c).map(|_| if next() < 0.25 { DISALLOWED_COST } else { next() }).collect();
                let got = hungarian(r, c, &costs);
                assert_eq!(got.len(), r.min(c));
                let got_cost: f64 = got.iter().map(|&(ri, ci)| costs[ri * c + ci]).sum();
                assert!((got_cost - brute(r, c, &costs)).abs() < 1e-9);
            }
        }

        let mut tracks: Vec<Track> = (0..400u64)
            .map(|i| Track {
                id: i + 1,
                kalman: KalmanBox::from_bbox(Xyxy::new(i as f32 * 100.0, 0.0, i as f32 * 100.0 + 20.0, 20.0)),
                class_id: 0,
                score: 0.9,
                age: 5,
                hits: 3,
                time_since_update: 2,
                state: TrackState::Lost,
            })
            .collect();
        tracks[17].kalman = KalmanBox::from_bbox(Xyxy::new(10.0, 500.0, 60.0, 550.0));
        tracks[250].kalman = KalmanBox::from_bbox(Xyxy::new(200.0, 500.0, 250.0, 550.0));
        let mut dets: Vec<Detection> = (0..100)
            .map(|i| Detection {
                bbox: Xyxy::new(i as f32 * 100.0, 1000.0, i as f32 * 100.0 + 20.0, 1020.0),
                score: 0.8,
                class: 0,
            })
            .collect();
        dets[5] = Detection { bbox: Xyxy::new(202.0, 502.0, 252.0, 552.0), score: 0.85, class: 0 };
        dets[77] = Detection { bbox: Xyxy::new(12.0, 502.0, 62.0, 552.0), score: 0.88, class: 0 };

        let (t_refs, d_refs): (Vec<&Track>, Vec<&Detection>) =
            (tracks.iter().collect(), dets.iter().collect());
        let (matched, unm_t, unm_d) = associate(&t_refs, &d_refs, 0.5, true);
        assert_eq!((matched, unm_t.len(), unm_d.len()), (vec![(17, 77), (250, 5)], 398, 98));
    }
}
