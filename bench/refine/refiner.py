"""Box refiner (docs/notes/hill/r3-refine.md) in PyTorch: probe geometry, pyramid sampling, side network, loss."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDES, NBINS = (8, 16, 32), 17
T_PROBE, U_PROBE = (-2.0, -1.0, 0.0, 1.0, 2.0), (0.125, 0.375, 0.625, 0.875)
NORMAL = ((-1.0, 0.0), (0.0, -1.0), (1.0, 0.0), (0.0, 1.0))
FINE_STRIDES, STRIP_ACROSS, STRIP_ALONG, SCALARS = (1, 2, 4), 32, 8, 32


def _wh(box, min_wh=1.0):
    return (box[:, 2] - box[:, 0]).clamp(min=min_wh), (box[:, 3] - box[:, 1]).clamp(min=min_wh)


def _side_grid(box, across_offsets, u, along_first: bool = False):
    """Build per-side [N, 4, A, B, 2] grid from per-side `across_offsets` [N, 4, T] and `u` [U]."""
    x1, y1, x2, y2 = box.unbind(1)
    w, h, T, U, out = x2 - x1, y2 - y1, across_offsets.shape[-1], len(u), []
    for e in range(4):
        off = box[:, e, None] + (NORMAL[e][0] + NORMAL[e][1]) * across_offsets[:, e]
        along = (y1[:, None] + u[None, :] * h[:, None]) if e % 2 == 0 else (x1[:, None] + u[None, :] * w[:, None])
        a, b = ((off[:, None, :].expand(-1, U, -1), along[:, :, None].expand(-1, -1, T)) if along_first
                else (off[:, :, None].expand(-1, -1, U), along[:, None, :].expand(-1, T, -1)))
        out.append(torch.stack([a, b] if e % 2 == 0 else [b, a], dim=-1))
    return torch.stack(out, dim=1)


class Geometry:
    """Probe placement (`kappa`, `alpha`, `fixed`, `levels`, `sigma`)."""

    def __init__(self, kappa=1.5, alpha=0.04, fixed=None, levels="closest", sigma="kept", t=T_PROBE, u=U_PROBE):
        self.kappa, self.alpha, self.fixed, self.levels, self.sigma, self.t, self.u = kappa, alpha, fixed, levels, sigma, tuple(t), tuple(u)

    def as_dict(self):
        return {"kappa": self.kappa, "alpha": self.alpha, "fixed": self.fixed, "levels": self.levels, "sigma": self.sigma, "t": list(self.t), "u": list(self.u)}

    def scale(self, box, sigma):
        w, h = _wh(box)
        size = torch.stack([w, h, w, h], dim=1)
        return (self.fixed * size if self.fixed is not None else torch.maximum(self.kappa * sigma, self.alpha * size)).clamp(min=0.5)

    def points(self, box, s):
        dev = box.device
        probes = _side_grid(box, s[:, :, None] * torch.tensor(self.t, device=dev)[None, None, :], torch.tensor(self.u, device=dev))
        x1, y1, x2, y2 = box.unbind(1)
        g = (torch.arange(3, device=dev, dtype=box.dtype) + 0.5) / 3
        cx, cy = x1[:, None] + g[None, :] * (x2 - x1)[:, None], y1[:, None] + g[None, :] * (y2 - y1)[:, None]
        return probes, torch.stack([cx[:, None, :].expand(-1, 3, -1), cy[:, :, None].expand(-1, -1, 3)], dim=-1).reshape(-1, 9, 2)

    def side_level(self, s, level):
        return level[:, None].expand(-1, 4) if self.levels == "anchor" else torch.round(torch.log2(s / STRIDES[0])).clamp(0, 2).long()

    @staticmethod
    def context_level(box):
        w, h = _wh(box)
        return torch.round(torch.log2(torch.minimum(w, h) / 3 / STRIDES[0])).clamp(0, 2).long()


def _bilinear(tab, pts, st, H, W, base):
    cap = lambda x, lim: x.minimum(lim.to(x.dtype)) if torch.is_tensor(lim) else x.clamp(max=lim)
    u, v = cap((pts[..., 0] / st - 0.5).clamp(min=0), W - 1), cap((pts[..., 1] / st - 0.5).clamp(min=0), H - 1)
    x0, y0 = cap(torch.floor(u).long(), W - 2).clamp(min=0), cap(torch.floor(v).long(), H - 2).clamp(min=0)
    fx, fy, i00 = (u - x0).unsqueeze(-1), (v - y0).unsqueeze(-1), base + y0 * W + x0
    return (1 - fy) * ((1 - fx) * tab[i00] + fx * tab[i00 + 1]) + fy * ((1 - fx) * tab[i00 + W] + fx * tab[i00 + W + 1])


def sample(table, sizes, offsets, img, pts, lvl):
    dev = pts.device
    st = torch.tensor(STRIDES, device=dev, dtype=pts.dtype)[lvl]
    H, W = torch.tensor([h for h, _ in sizes], device=dev)[lvl], torch.tensor([w for _, w in sizes], device=dev)[lvl]
    base = img.view(-1, *([1] * (pts.dim() - 2))) * sum(h * w for h, w in sizes) + torch.tensor(offsets, device=dev)[lvl]
    return _bilinear(table, pts, st, H, W, base)


def sample_map(tab, H, W, stride, img, pts):
    return _bilinear(tab, pts, stride, H, W, img.view(-1, *([1] * (pts.dim() - 2))) * (H * W))


def fine_tables(maps):
    return [(m.permute(0, 2, 3, 1).reshape(-1, m.shape[1]).float(), m.shape[2], m.shape[3], st) for m, st in zip(maps, FINE_STRIDES)]


def strip_points(box, s, px=None):
    dev = box.device
    k = torch.arange(STRIP_ACROSS, device=dev, dtype=box.dtype) - (STRIP_ACROSS - 1) / 2
    step = s / 4 if px is None else torch.full_like(s, px)
    u = (torch.arange(STRIP_ALONG, device=dev, dtype=box.dtype) + 0.5) / STRIP_ALONG
    return _side_grid(box, step[:, :, None] * k[None, None, :], u, along_first=True)


class StripNet(nn.Module):
    def __init__(self, out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 32, 3, stride=(1, 2), padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=(2, 2), padding=1), nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.fc = nn.Linear(32 * (STRIP_ACROSS // 4), out)

    def forward(self, x):
        return F.silu(self.fc(self.net(x - 0.5).mean(dim=2).flatten(1)))


def side_scalars(box, s, sigma, sigma_f, score, level, side_lvl, probs, spread, members, valid):
    N, (w, h) = box.shape[0], _wh(box)
    size, border = torch.stack([w, h, w, h], dim=1), (valid - box) * torch.tensor([-1.0, -1.0, 1.0, 1.0], device=box.device)
    f = [torch.log(sigma / size), torch.log(sigma_f / sigma), torch.log(s / size),
         torch.log(w / 640)[:, None].expand(-1, 4), torch.log(h / 640)[:, None].expand(-1, 4), score[:, None].expand(-1, 4)]
    lv, sl = F.one_hot(level.long(), 3).float()[:, None, :].expand(-1, 4, -1), F.one_hot(side_lvl, 3).float()
    tail = [(spread / s).clamp(max=4.0), torch.log1p(members.float())[:, None].expand(-1, 4), (border / s).clamp(-4, 4), (border.abs() < 1).float()]
    return torch.cat([torch.stack(f, dim=-1), lv, sl, probs.float(), torch.stack(tail, dim=-1)], dim=-1).reshape(N, 4, SCALARS)


class Refiner(nn.Module):
    def __init__(self, channels=(64, 128, 256), d=64, hidden=256, layers=2, geometry=None, features=True,
                 shared=True, quality=False, fine=None, strip_px=None):
        super().__init__()
        self.geom, self.d, self.features, self.shared, self.quality = geometry or Geometry(), d, features, shared, quality
        self.fine, self.strip_px, self.channels = fine, strip_px, tuple(channels)
        self.proj, self.ctx, self.side_emb = nn.ModuleList([nn.Conv2d(c, d, 1) for c in channels]), nn.Linear(9 * d, d), nn.Embedding(4, 16)
        if fine == "h1":
            self.fine_proj = nn.Linear(51, d)
        elif fine == "h2":
            self.strip = StripNet(128)
        nl = 3 if fine != "h1" and self.geom.levels == "all" else 1
        fin = ((128 if fine == "h2" else len(self.geom.t) * len(self.geom.u) * nl * d) + d if features else 0) + SCALARS + 16

        def mlp():
            mods = [m for i in range(layers) for m in (nn.Linear(fin if i == 0 else hidden, hidden), nn.SiLU())]
            out = nn.Linear(hidden if layers else fin, NBINS + int(quality))
            nn.init.zeros_(out.weight); nn.init.zeros_(out.bias)
            return nn.Sequential(*mods, out)

        self.mlps = nn.ModuleList([mlp() for _ in range(1 if shared else 4)])
        self.register_buffer("bins", torch.linspace(-2, 2, NBINS))

    def config(self):
        return {
            "channels": list(self.channels), "d": self.d, "hidden": self.mlps[0][0].out_features,
            "layers": sum(isinstance(m, nn.Linear) for m in self.mlps[0]) - 1, "geometry": self.geom.as_dict(),
            "features": self.features, "shared": self.shared, "quality": self.quality, "fine": self.fine, "strip_px": self.strip_px,
        }

    def project(self, pyramid):
        maps = [p(f.float()) for p, f in zip(self.proj, pyramid)]
        sizes, offsets, o = [(m.shape[2], m.shape[3]) for m in maps], [], 0
        for h, w in sizes:
            offsets.append(o); o += h * w
        return torch.cat([m.flatten(2) for m in maps], dim=2).transpose(1, 2).reshape(-1, self.d), sizes, offsets

    def forward(self, proj, b, fine=None):
        box, sig = b["box"], b["sigma"] if self.geom.sigma == "kept" else b["sigma_fused"]
        s, N, parts = self.geom.scale(box, sig), box.shape[0], []
        side_lvl = self.geom.side_level(s, b["level"])
        if self.features:
            tab, sizes, offsets = proj
            probes, ctx = self.geom.points(box, s)
            if self.fine == "h1":
                pf = self.fine_proj(torch.cat([sample_map(t, H, W, st, b["img"], probes) for t, H, W, st in fine], dim=-1))
            elif self.fine == "h2":
                t, H, W, st = fine[0]
                pf = self.strip(sample_map(t, H, W, st, b["img"], strip_points(box, s, self.strip_px)).reshape(N * 4, STRIP_ALONG, STRIP_ACROSS, 3).permute(0, 3, 1, 2))
            elif self.geom.levels == "all":
                pf = torch.cat([sample(tab, sizes, offsets, b["img"], probes, torch.full_like(side_lvl, l)[:, :, None, None].expand(-1, -1, probes.shape[2], probes.shape[3])) for l in range(3)], dim=-1)
            else:
                pf = sample(tab, sizes, offsets, b["img"], probes, side_lvl[:, :, None, None].expand(-1, -1, probes.shape[2], probes.shape[3]))
            cf = sample(tab, sizes, offsets, b["img"], ctx, self.geom.context_level(box)[:, None].expand(-1, 9))
            parts += [pf.reshape(N, 4, -1), F.silu(self.ctx(cf.reshape(N, -1)))[:, None, :].expand(-1, 4, -1)]
        sc = side_scalars(box, s, sig, b["sigma_fused"], b["score"], b["level"], side_lvl, b["probs"], b["spread"], b["members"], b["valid"])
        x = torch.cat(parts + [sc, self.side_emb.weight[None, :, :].expand(N, -1, -1)], dim=-1)
        out = self.mlps[0](x) if self.shared else torch.stack([self.mlps[e](x[:, e]) for e in range(4)], dim=1)
        return out[..., :NBINS], s, (out[..., NBINS:].mean(dim=1).squeeze(-1) if self.quality else None)

    def refine(self, box, logits, s):
        return box + torch.tensor([-1.0, -1.0, 1.0, 1.0], device=box.device) * s * (logits.softmax(-1) * self.bins).sum(-1)


def dfl_loss(logits, target):
    pos = (target.clamp(-2, 2 - 1e-4) + 2) / 0.25
    left = pos.floor().long()
    wr, lp = pos - left, logits.log_softmax(-1)
    return -((1 - wr) * lp.gather(-1, left[..., None])[..., 0] + wr * lp.gather(-1, (left + 1)[..., None])[..., 0])


def _inter_wh(a, b, min_wh):
    (w1, h1), (w2, h2) = _wh(a, min_wh), _wh(b, min_wh)
    inter = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp(min=0) * (
        torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp(min=0)
    return inter, w1, h1, w2, h2


def ciou(a, b, eps=1e-7):
    inter, w1, h1, w2, h2 = _inter_wh(a, b, eps)
    iou = inter / (w1 * h1 + w2 * h2 - inter + eps)
    c2 = (torch.maximum(a[:, 2], b[:, 2]) - torch.minimum(a[:, 0], b[:, 0])) ** 2 + (torch.maximum(a[:, 3], b[:, 3]) - torch.minimum(a[:, 1], b[:, 1])) ** 2 + eps
    rho2 = ((a[:, 0] + a[:, 2] - b[:, 0] - b[:, 2]) ** 2 + (a[:, 1] + a[:, 3] - b[:, 1] - b[:, 3]) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha), iou


def box_iou(a, b):
    inter, w1, h1, w2, h2 = _inter_wh(a, b, 0)
    return inter / (w1 * h1 + w2 * h2 - inter).clamp(min=1e-9)
