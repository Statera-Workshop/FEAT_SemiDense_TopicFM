"""
Phase 11 W4 - learned feature matching (FEAT), S-train from scratch on KITTI Object images (grey, 128x416, frames 0-2999, id % 5 == 0 = test).
A pair = image + random homography of it (corner shift up to 15 % of the height), gain, blur, noise; exact ground truth.
LIGHT re-implementations of the core idea of each paper (small width, homography supervision only, no tuning), not the authors' code.
 detector + descriptor  d2net r2d2 alike aliked zippypoint     value = MMA@3px of mutual matches of 256 key points (0 if < 20 matches);  pass >= shuffled matches + 0.20
 sparse matchers        sgmnet clustergnn nctr comatcher mambaglue (input: OpenCV SIFT, 256 points)  value = F1 of matches (3 px);        pass >= mutual nearest neighbour of the same SIFT
 semi-dense             matchformer aspanformer topicfm jamma adamatcher patch2pix   value = share of all co-visible 8x8 cells matched within 3 px; pass >= no-motion guess + 0.20
 dense                  glunet pdcnet                          value = share of co-visible points with flow error <= 3 px;                pass >= no-motion guess + 0.20
Loss rule: last-10% <= 0.8 x first-10% (pdcnet: end-point error, because its objective can be negative).
"""
import argparse
import math
import os
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P

K = Path(os.environ.get("P11_KITTI", P.DATA / "Physical_AI" / "KITTI_Object" / "training")); H, W, NK = 128, 416, 256


def images(n):
    f = P.P2_ROOT / "datasets" / f"p11_match_{n}.npy"; ids = sorted(p.stem for p in (K / "image_2").glob("*.png"))[:n]
    if len(ids) < 10:
        raise FileNotFoundError(f"missing: {K / 'image_2'}")
    if not f.exists():
        x = np.stack([cv2.resize(cv2.imread(str(K / "image_2" / f"{i}.png"), 0), (W, H), interpolation=cv2.INTER_AREA) for i in ids]); t = f.with_suffix(".tmp.npy"); np.save(t, x); t.replace(f)
    return np.load(f), np.array([int(i) % 5 == 0 for i in ids])


def homog(B, g, dev):
    c = torch.tensor([[0., 0], [W, 0], [W, H], [0, H]], device=dev); d = c + (torch.rand(B, 4, 2, device=dev, generator=g) - .5) * .3 * H; A = torch.zeros(B, 8, 8, device=dev, dtype=torch.float64)
    for i in range(4):
        x, y = c[i]; u, v = d[:, i, 0], d[:, i, 1]; A[:, 2 * i, 0], A[:, 2 * i, 1], A[:, 2 * i, 2], A[:, 2 * i, 6], A[:, 2 * i, 7] = x, y, 1, -u * x, -u * y; A[:, 2 * i + 1, 3], A[:, 2 * i + 1, 4], A[:, 2 * i + 1, 5], A[:, 2 * i + 1, 6], A[:, 2 * i + 1, 7] = x, y, 1, -v * x, -v * y
    M = torch.cat([torch.linalg.solve(A, d.reshape(B, 8).double()), torch.ones(B, 1, device=dev, dtype=torch.float64)], 1).view(B, 3, 3); return M.float(), torch.linalg.inv(M).float()


def tp(M, p):                                   # p B,N,2 in pixels
    q = torch.cat([p, torch.ones_like(p[..., :1])], -1) @ M.transpose(1, 2); return q[..., :2] / q[..., 2:].clamp(min=1e-6)


def grid(s, dev):                               # centres of the s x s cells, y-major
    yy, xx = torch.meshgrid(torch.arange(H // s, device=dev) * s + (s - 1) / 2, torch.arange(W // s, device=dev) * s + (s - 1) / 2, indexing="ij"); return torch.stack([xx, yy], -1).view(1, -1, 2).float()


def smp(f, p):                                  # bilinear sampling of a map of any resolution at pixel positions -> B,N,C
    g = torch.stack([(p[..., 0] + .5) * 2 / W - 1, (p[..., 1] + .5) * 2 / H - 1], -1); return F.grid_sample(f, g[:, None], align_corners=False, padding_mode="border")[:, :, 0].transpose(1, 2)


def inside(p, m=0):
    return (p[..., 0] >= m) & (p[..., 0] <= W - 1 - m) & (p[..., 1] >= m) & (p[..., 1] <= H - 1 - m)


def photo(x, g):
    r = lambda *s: torch.rand(*s, device=x.device, generator=g); y = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1); a = r(len(x), 1, 1, 1); return ((a * x + (1 - a) * y) * (r(len(x), 1, 1, 1) * .5 + .7) + torch.randn(x.shape, device=x.device, generator=g) * .016).clamp(0, 1)


def pair(x, g):                                 # x B,1,H,W -> A, B, M (A->B), Mi
    B = len(x); M, Mi = homog(B, g, x.device); yy, xx = torch.meshgrid(torch.arange(H, device=x.device).float(), torch.arange(W, device=x.device).float(), indexing="ij"); q = tp(Mi, torch.stack([xx, yy], -1).view(1, -1, 2).expand(B, -1, -1)); y = F.grid_sample(x, torch.stack([(q[..., 0] + .5) * 2 / W - 1, (q[..., 1] + .5) * 2 / H - 1], -1).view(B, H, W, 2), align_corners=False); return x, photo(y, g), M, Mi


class BinC(nn.Conv2d):                          # binarised weights and activations, straight-through gradient, real-valued scale
    def forward(s, x):
        x = x.clamp(-1, 1) + (torch.sign(x + 1e-9) - x.clamp(-1, 1)).detach(); w = s.weight; a = w.abs().mean((1, 2, 3), keepdim=True); w = w.clamp(-1, 1) + (torch.sign(w + 1e-9) * a - w.clamp(-1, 1)).detach(); return F.conv2d(x, w, None, s.stride, s.padding)


class BinBlock(nn.Module):                      # binary convolution + BatchNorm with a real-valued shortcut (v2)
    def __init__(s, c, k=3):
        super().__init__(); s.f = nn.Sequential(BinC(c, c, k, 1, k // 2, bias=False), nn.BatchNorm2d(c)); s.p = nn.PReLU(c)

    def forward(s, x):
        return s.p(x + s.f(x))


def cb(i, o, st=1, k=3, C=nn.Conv2d):
    if C is BinC:                               # mixed precision: layers that change resolution or width stay real-valued
        return BinBlock(i, k) if i == o and st == 1 else nn.Sequential(nn.Conv2d(i, o, k, st, k // 2, bias=False), nn.BatchNorm2d(o), nn.PReLU(o))
    return nn.Sequential(C(i, o, k, st, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU() if C is nn.Conv2d else nn.PReLU(o))


class Net(nn.Module):                           # features at 1/2, 1/4, 1/8 with top-down fusion
    def __init__(s, c=(48, 64, 96), C=nn.Conv2d):
        super().__init__(); s.a = nn.Sequential(cb(1, c[0], 2), cb(c[0], c[0], C=C)); s.b = nn.Sequential(cb(c[0], c[1], 2, C=C), cb(c[1], c[1], C=C)); s.d = nn.Sequential(cb(c[1], c[2], 2, C=C), cb(c[2], c[2], C=C), cb(c[2], c[2], C=C)); s.u1, s.u2 = nn.Conv2d(c[2], c[1], 1), nn.Conv2d(c[1], c[0], 1); s.o1, s.o2 = cb(c[1], c[1], C=C), cb(c[0], c[0], C=C)

    def forward(s, x, mid=None):
        x = (x - .4) / .25; a = s.a(x); b = s.b(a); d = s.d(b); d = mid(d) if mid else d; u = lambda v: F.interpolate(v, scale_factor=2, mode="bilinear"); b = s.o1(b + u(s.u1(d))); return s.o2(a + u(s.u2(b))), b, d


def nce(a, b, m, t=.1, w=None):                 # a,b B,N,C matched rows; m valid
    S = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(1, 2) / t; S = S.masked_fill(~(m[:, None] & m[:, :, None]), -1e4); l = -(S.log_softmax(2).diagonal(dim1=1, dim2=2) + S.log_softmax(1).diagonal(dim1=1, dim2=2)) / 2; return l if w == "raw" else (l * m).sum() / m.sum().clamp(min=1)


# ---------------------------------------------------------------- detector + descriptor
class Det(nn.Module):
    kind, amp = "det", 1.

    def __init__(s, D=64, C=nn.Conv2d):
        super().__init__(); s.n = Net(C=C); s.de = nn.Conv2d(48, D, 1); s.up = nn.Sequential(cb(48 + 1, 24), nn.Conv2d(24, 2, 1))

    def maps(s, x):
        f = s.n(x)[0]; sc = torch.sigmoid(s.up(torch.cat([F.interpolate(f, scale_factor=2, mode="bilinear"), x], 1))); return sc[:, :1] * s.rel(sc), s.de(f), sc

    def rel(s, sc):
        return 1.

    def rnd(s, A, M):
        p = torch.rand(len(A), NK, 2, device=A.device) * torch.tensor([W - 1., H - 1], device=A.device); q = tp(M, p); return p, q, inside(q, 2)

    def pk(s, S):                               # peakiness of 9x9 windows
        return 1 - (F.max_pool2d(S, 9, 4) - F.avg_pool2d(S, 9, 4)).mean()

    def rep(s, a, b, M):                        # cosine similarity of score windows after warping B back to A
        yy, xx = torch.meshgrid(torch.arange(H, device=a.device).float(), torch.arange(W, device=a.device).float(), indexing="ij"); q = tp(M, torch.stack([xx, yy], -1).view(1, -1, 2).expand(len(a), -1, -1)); w = smp(b, q).transpose(1, 2).view_as(a); m = inside(q).view(len(a), 1, H, W).float(); u = lambda v: F.normalize(F.unfold(v * m, 9, stride=4), dim=1); return 1 - (u(a) * u(w)).sum(1).mean()

    def describe(s, d, k, x):
        return smp(d, k)

    def loss(s, A, B, M, Mi):
        (sa, da, _), (sb, db, _) = s.maps(A), s.maps(B); p, q, m = s.rnd(A, M); return nce(s.describe(da, p, A), s.describe(db, q, B), m) + s.rep(sa, sb, M) + .5 * (s.pk(sa) + s.pk(sb))

    def extract(s, x):
        S, d, _ = s.maps(x); S = S * (S == F.max_pool2d(S, 5, 1, 2)); S[:, :, :4] = S[:, :, -4:] = 0; S[:, :, :, :4] = S[:, :, :, -4:] = 0; i = S.flatten(1).topk(NK, 1)[1]; k = torch.stack([i % W, i // W], -1).float(); return k, F.normalize(s.describe(d, k, x), dim=-1)

    def match(s, A, B):
        (ka, da), (kb, db) = s.extract(A), s.extract(B); S = da @ db.transpose(1, 2); a, b = S.argmax(2), S.argmax(1); mu = b.gather(1, a) == torch.arange(NK, device=a.device)[None]; return ka, kb.gather(1, a[..., None].expand(-1, -1, 2)), mu


class R2D2(Det):                                # separate repeatability and reliability; unreliable points may be given up at a fixed cost
    def rel(s, sc):
        return sc[:, 1:]

    def loss(s, A, B, M, Mi):
        (sa, da, ra), (sb, db, rb) = s.maps(A), s.maps(B); p, q, m = s.rnd(A, M); l = nce(smp(da, p), smp(db, q), m, w="raw"); r = smp(ra[:, 1:], p)[..., 0]; return ((l * r + (1 - r) * 2.) * m).sum() / m.sum() + s.rep(ra[:, :1], rb[:, :1], M) + .5 * (s.pk(ra[:, :1]) + s.pk(rb[:, :1]))


class D2Net(Det):                               # describe-and-detect: the score is computed from the descriptor channels themselves
    def maps(s, x):
        f = F.relu(s.de(s.n(x)[0])); e = (f / f.amax((1, 2, 3), keepdim=True).clamp(min=1e-6)).exp(); al = e / (9 * F.avg_pool2d(e, 3, 1, 1)); be = f / f.amax(1, keepdim=True).clamp(min=1e-6); g = (al * be).amax(1, keepdim=True); return F.interpolate(g, scale_factor=2, mode="bilinear"), f, g

    def loss(s, A, B, M, Mi):
        (sa, da, _), (sb, db, _) = s.maps(A), s.maps(B); p, q, m = s.rnd(A, M); a, b = F.normalize(smp(da, p), dim=-1), F.normalize(smp(db, q), dim=-1); D = (2 - 2 * a @ b.transpose(1, 2)).clamp(min=1e-6).sqrt(); near = torch.cdist(q, q) < 8; far = D + 9 * (near | ~m[:, None]); neg = torch.minimum(far.amin(2), (D + 9 * (near | ~m[:, :, None])).amin(1)); l = F.relu(1 + D.diagonal(dim1=1, dim2=2) ** 2 - neg ** 2); w = smp(sa, p)[..., 0] * smp(sb, q)[..., 0] * m; return (w * l).sum() / w.sum().clamp(min=1e-6)


class ALIKE(Det):                               # differentiable key points (soft-argmax in 8x8 cells) with a reprojection loss
    def kp(s, S):
        B = len(S); u = F.pixel_unshuffle(S, 8).flatten(2).transpose(1, 2); w = (u / .1).softmax(-1); t = torch.arange(8, device=S.device).float() - 3.5; o = torch.stack([(w * t.repeat(8)).sum(-1), (w * t.repeat_interleave(8)).sum(-1)], -1); return grid(8, S.device) + o, u.amax(-1)

    def loss(s, A, B, M, Mi):
        (sa, da, _), (sb, db, _) = s.maps(A), s.maps(B); p, q, m = s.rnd(A, M); (ka, va), (kb, vb) = s.kp(sa), s.kp(sb); d = torch.cdist(tp(M, ka), kb); dm, j = d.min(2); ok = dm < 5; w = va * vb.gather(1, j) * ok; return nce(s.describe(da, p, A), s.describe(db, q, B), m) + .2 * (w * dm).sum() / w.sum().clamp(min=1e-6) + .5 * (s.pk(sa) + s.pk(sb)) + .5 * s.rep(sa, sb, M)


class ALIKED(ALIKE):                            # sparse deformable descriptor head: 8 learned sampling offsets per key point
    def __init__(s):
        super().__init__(); s.of = nn.Sequential(nn.Linear(64 * 9, 64), nn.ReLU(), nn.Linear(64, 16)); s.w = nn.Linear(8 * 64, 64); nn.init.normal_(s.of[2].weight, std=.01)

    def describe(s, d, k, x):
        B, N = k.shape[:2]; g = torch.tensor([[i, j] for j in (-2., 0, 2) for i in (-2., 0, 2)], device=k.device); f = smp(d, (k[:, :, None] + g).flatten(1, 2)).reshape(B, N, -1); o = s.of(f).view(B, N, 8, 2) * 4 + g[:8]; return smp(d, k) + s.w(smp(d, (k[:, :, None] + o).flatten(1, 2)).reshape(B, N, -1))


class ZippyPoint(Det):                          # binarised convolutions and binary descriptors (Hamming distance)
    def __init__(s):
        super().__init__(D=128, C=BinC)

    def describe(s, d, k, x):
        f = smp(d, k); f = f - f.mean(-1, keepdim=True); t = torch.tanh(f / f.std(-1, keepdim=True).clamp(min=1e-4)); return t + (torch.sign(f + 1e-9) - t).detach()


# ---------------------------------------------------------------- sparse matchers on SIFT
class Att(nn.Module):
    def __init__(s, d, h=4):
        super().__init__(); s.h = h; s.q, s.kv, s.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d); s.f = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(s, x, y, mask=None, bias=None):
        r = lambda v: v.view(len(v), v.shape[1], s.h, -1).transpose(1, 2); k, v = s.kv(y).chunk(2, -1); m = None if mask is None else mask[:, None].float().masked_fill(~mask[:, None], -1e4).masked_fill(mask[:, None], 0.); m = bias[:, None] if m is None and bias is not None else m; z = F.scaled_dot_product_attention(r(s.q(x)), r(k), r(v), attn_mask=m).transpose(1, 2).flatten(2); return x + s.f(torch.cat([x, s.o(z)], -1))


class SSM(nn.Module):                           # gated diagonal state-space layer (bidirectional), evaluated as an FFT convolution; not the selective scan of Mamba
    def __init__(s, d, n=16):
        super().__init__(); s.n = nn.LayerNorm(d); s.i = nn.Linear(d, 2 * d); s.a = nn.Parameter(torch.linspace(-4, 0, n).repeat(2, d, 1)); s.b = nn.Parameter(torch.randn(2, d, n) / n); s.o = nn.Linear(d, d)

    def forward(s, x):
        L = x.shape[1]; u, g = s.i(s.n(x)).chunk(2, -1); t = torch.arange(L, device=x.device).float(); k = torch.einsum("adn,adnl->adl", s.b, torch.exp(-s.a.exp()[..., None] * t)); U = u.transpose(1, 2).float(); c = lambda v, w: torch.fft.irfft(torch.fft.rfft(v, 2 * L) * torch.fft.rfft(w, 2 * L), 2 * L)[..., :L]; y = c(U, k[0]) + c(U.flip(-1), k[1]).flip(-1); return x + s.o(y.transpose(1, 2) * F.silu(g))


class Sparse(nn.Module):
    kind = "sparse"

    def __init__(s, d=128, L=4):
        super().__init__(); s.i = nn.Linear(128, d); s.p = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, d)); s.s, s.c = nn.ModuleList(Att(d) for _ in range(L)), nn.ModuleList(Att(d) for _ in range(L)); s.o = nn.Linear(d, d); s.z = nn.Parameter(torch.tensor(1.)); s.d = d

    def emb(s, k, f):
        q = k[..., :2] / torch.tensor([W, H], device=k.device) * 2 - 1; return s.i(f * 8) + s.p(torch.cat([q, k[..., 2:]], -1))

    def enc(s, a, b, v):
        for l in range(len(s.s)):
            a, b = s.s[l](a, a), s.s[l](b, b); a, b = s.c[l](a, b), s.c[l](b, a)
        return a, b

    def score(s, v):                            # log assignment with dustbins, 20 Sinkhorn iterations
        a, b = s.enc(s.emb(*v[0]), s.emb(*v[1]), v); return s.sink(s.o(a) @ s.o(b).transpose(1, 2) / s.d ** .5)

    def sink(s, S):
        B, m, n = S.shape; S = F.pad(S, (0, 1, 0, 1)); S = S + F.pad(torch.zeros(B, m, n, device=S.device), (0, 1, 0, 1), value=1.) * s.z; mu = torch.cat([torch.zeros(m, device=S.device), torch.tensor([math.log(n)], device=S.device)]).expand(B, -1); nu = torch.cat([torch.zeros(n, device=S.device), torch.tensor([math.log(m)], device=S.device)]).expand(B, -1); u, w = 0 * mu, 0 * nu
        for _ in range(20):
            u = mu - torch.logsumexp(S + w[:, None], 2); w = nu - torch.logsumexp(S + u[:, :, None], 1)
        return S + u[:, :, None] + w[:, None]

    def loss(s, v, gt):
        L = s.score(v); return -(L * gt).sum((1, 2)).div(gt.sum((1, 2))).mean()

    def match(s, v):
        L = s.score(v)[:, :-1, :-1]; a, b = L.argmax(2), L.argmax(1); return a, (b.gather(1, a) == torch.arange(a.shape[1], device=a.device)[None]) & (L.amax(2) > math.log(.2))


class SGMNet(Sparse):                           # 64 seed matches: attentional pooling to seeds, seed processing, unpooling
    def __init__(s):
        super().__init__(); s.po, s.un, s.m = nn.ModuleList(Att(s.d) for _ in range(4)), nn.ModuleList(Att(s.d) for _ in range(4)), nn.Linear(2 * s.d, 2 * s.d)

    def enc(s, a, b, v):
        S = v[0][1] @ v[1][1].transpose(1, 2); c, j = S.max(2); mu = S.argmax(1).gather(1, j) == torch.arange(S.shape[1], device=S.device)[None]; i = (c + mu.float()).topk(64, 1)[1]; g = lambda x, i: x.gather(1, i[..., None].expand(-1, -1, x.shape[-1])); j = j.gather(1, i)
        for l in range(4):
            x, y = s.po[l](g(a, i), a), s.po[l](g(b, j), b); x, y = (torch.cat([x, y], -1) + s.m(torch.cat([x, y], -1))).chunk(2, -1); x, y = s.s[l](x, x), s.s[l](y, y); x, y = s.c[l](x, y), s.c[l](y, x); a, b = s.un[l](a, x), s.un[l](b, y)
        return a, b


class ClusterGNN(Sparse):                       # learned clusters (8); attention only between points of the same cluster
    def __init__(s):
        super().__init__(); s.ce = nn.ParameterList(nn.Parameter(torch.randn(8, s.d) * .1) for _ in range(4)); s.g = nn.ModuleList(Att(s.d) for _ in range(4))

    def enc(s, a, b, v):
        N = a.shape[1]
        for l in range(4):
            x = torch.cat([a, b], 1); q = F.gumbel_softmax(x @ s.ce[l].T, 1., hard=True) if s.training else F.one_hot((x @ s.ce[l].T).argmax(-1), 8).float(); ce = q.transpose(1, 2) @ x / q.sum(1)[..., None].clamp(min=1); x = s.g[l](x, ce) + q @ s.ce[l]; id_ = q.argmax(-1); m = (id_[:, :, None] == id_[:, None]) | torch.eye(2 * N, dtype=torch.bool, device=a.device); a, b = x.split(N, 1); a, b = s.s[l](a, a, m[:, :N, :N]), s.s[l](b, b, m[:, N:, N:]); e = torch.cat([a, b], 1); x = s.c[l](e, e, m); a, b = x.split(N, 1)
        return a, b


class NCTR(Sparse):                             # neighbourhood consensus: current soft matches of the 8 spatial neighbours vote on each match
    def __init__(s):
        super().__init__(); s.v = nn.ModuleList(nn.Linear(s.d + 4, s.d) for _ in range(4)); s.t = nn.Parameter(torch.tensor(5.))

    def enc(s, a, b, v):
        ka, kb = [q[0][..., :2] / H for q in v[:2]]; nn_ = lambda k: torch.cdist(k, k).topk(9, largest=False)[1][:, :, 1:]; ia, ib = nn_(ka), nn_(kb); B = torch.arange(len(a), device=a.device)[:, None, None]
        for l in range(4):
            a, b = s.s[l](a, a), s.s[l](b, b); a, b = s.c[l](a, b), s.c[l](b, a); S = s.t * F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(1, 2) * 2

            def con(x, k, kk, i, p):
                f = p @ kk - k; n = f[B, i]; return x + s.v[l](torch.cat([x[B, i].mean(2), f - n.mean(2), (n.var(2) + 1e-6).sqrt()], -1))
            a, b = con(a, ka, kb, ia, S.softmax(2)), con(b, kb, ka, ib, S.softmax(1).transpose(1, 2))
        return a, b


class CoMatcher(Sparse):                        # two source views are matched to the target together; the second view gives extra context weighted by its match confidence
    def __init__(s):
        super().__init__(); s.x = nn.ModuleList(Att(s.d) for _ in range(4)); s.w = nn.Linear(s.d, 1)

    def enc(s, a, b, v):
        c = s.emb(*v[2])
        for l in range(4):
            a, b, c = s.s[l](a, a), s.s[l](b, b), s.s[l](c, c); w = F.logsigmoid(s.w(c))[..., 0][:, None]; a, c = s.x[l](a, c, bias=w.expand(-1, a.shape[1], -1)), s.x[l](c, a); a, b, c = s.c[l](a, b), s.c[l](b, torch.cat([a, c], 1)), s.c[l](c, b)
        return a, b


class MambaGlue(Sparse):                        # every layer mixes self attention and a state-space branch over points ordered along x
    def __init__(s):
        super().__init__(); s.m = nn.ModuleList(SSM(s.d) for _ in range(4)); s.g = nn.ModuleList(nn.Linear(2 * s.d, s.d) for _ in range(4))

    def enc(s, a, b, v):
        oa, ob = v[0][0][..., 0].argsort(1), v[1][0][..., 0].argsort(1); g = lambda x, i: x.gather(1, i[..., None].expand(-1, -1, x.shape[-1]))

        def mix(l, x, o):
            y = g(s.m[l](g(x, o)), o.argsort(1)); z = s.s[l](x, x); w = torch.sigmoid(s.g[l](torch.cat([y, z], -1))); return w * y + (1 - w) * z
        for l in range(4):
            a, b = mix(l, a, oa), mix(l, b, ob); a, b = s.c[l](a, b), s.c[l](b, a)
        return a, b


def sift(X, idx, n, seed, f):                   # n triples (A, B, C): SIFT of the image and of two random homographies of it
    if f.exists():
        return dict(np.load(f))
    from concurrent.futures import ThreadPoolExecutor
    g = torch.Generator().manual_seed(seed); r = np.random.RandomState(seed); O = {k: [] for k in ("k", "d", "M")}

    def one(im):
        im = cv2.resize(im, (2 * W, 2 * H), interpolation=cv2.INTER_LINEAR); k, d = cv2.SIFT_create(NK, contrastThreshold=.01).detectAndCompute(im, None); K_, D_ = np.zeros((NK, 4), np.float32), np.zeros((NK, 128), np.uint8); K_[:, 0] = r_far; m = min(NK, len(k))
        if m:
            K_[:m] = [(q.pt[0] / 2 - .25, q.pt[1] / 2 - .25, math.log(q.size + 1e-3) / 3, q.angle / 180 - 1) for q in k[:m]]; D_[:m] = d[:m]
        return K_, D_
    r_far = -999.
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, n, 50):
            x = torch.from_numpy(X[r.choice(idx, min(50, n - i))]).float()[:, None] / 255; _, b, M1, _ = pair(x, g); _, c, M2, _ = pair(x, g); im = [(v[:, 0] * 255).byte().numpy() for v in (photo(x, g), b, c)]; q = [list(ex.map(one, v)) for v in im]; O["k"].append(np.stack([np.stack([z[0] for z in v]) for v in q], 1)); O["d"].append(np.stack([np.stack([z[1] for z in v]) for v in q], 1)); O["M"].append(M1.numpy())
    O = {k: np.concatenate(v) for k, v in O.items()}; t = f.with_suffix(".tmp.npz"); np.savez(t, **O); t.replace(f); return O


# ---------------------------------------------------------------- semi-dense and dense
class LA(nn.Module):                            # linear attention block
    def __init__(s, d, h=4):
        super().__init__(); s.h = h; s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4)); s.f = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(s, x, y):
        r = lambda t: t.view(len(t), t.shape[1], s.h, -1); q, k, v = F.elu(r(s.q(x))) + 1, F.elu(r(s.k(y))) + 1, r(s.v(y)); z = torch.einsum("bnhc,bhcd->bnhd", q, torch.einsum("bnhc,bnhd->bhcd", k, v)) / torch.einsum("bnhc,bhc->bnh", q, k.sum(1))[..., None]; return x + s.f(torch.cat([x, s.o(z.flatten(2))], -1))


HC, WC = H // 8, W // 8


class Semi(nn.Module):                          # coarse 1/8 dual-softmax matching, then expectation in a 7x7 window of the 1/2 features
    kind, D = "semi", 96

    def __init__(s):
        super().__init__(); s.n = Net(); s.pe = nn.Parameter(torch.randn(1, 96, HC, WC) * .02); s.l = nn.ModuleList(LA(96) for _ in range(4)); s.fo = nn.Conv2d(48, 48, 1); s.t = nn.Parameter(torch.tensor(math.log(10.)))

    def inter(s, a, b):
        for i, l in enumerate(s.l):
            a, b = (l(a, a), l(b, b)) if i % 2 == 0 else (l(a, b), l(b, a))
        return a, b

    def feat(s, A, B):
        f, _, c = s.n(torch.cat([A, B])); a, b = (c + s.pe).flatten(2).transpose(1, 2).chunk(2); a, b = s.inter(a, b); return a, b, *s.fo(f).chunk(2)

    def conf(s, a, b):
        return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(1, 2) * s.t.exp()

    def refine(s, fa, fb, p, q):
        t = torch.arange(-3, 4, device=p.device).float() * 2; o = torch.stack([t.repeat(7), t.repeat_interleave(7)], -1); B, N = p.shape[:2]; w = smp(fb, (q[:, :, None] + o).flatten(1, 2)).reshape(B, N, 49, -1); h = (torch.einsum("bnc,bnkc->bnk", F.normalize(smp(fa, p), dim=-1), F.normalize(w, dim=-1)) * 15).softmax(-1); return q + h @ o

    def cl(s, S, j, m):                         # both softmax directions at the true cell
        L = S.log_softmax(2) + S.log_softmax(1); return -(L.gather(2, j[..., None])[..., 0] * m).sum() / m.sum().clamp(min=1)

    def gt(s, M, dev):
        p = grid(8, dev).expand(len(M), -1, -1); q = tp(M, p); m = inside(q); j = (q[..., 1] / 8).long().clamp(0, HC - 1) * WC + (q[..., 0] / 8).long().clamp(0, WC - 1); return p, q, m, j

    def loss(s, A, B, M, Mi):
        a, b, fa, fb = s.feat(A, B); p, q, m, j = s.gt(M, A.device); c = grid(8, A.device).expand(len(A), -1, -1).gather(1, j[..., None].expand(-1, -1, 2)); r = s.refine(fa, fb, p, c); return s.cl(s.conf(a, b), j, m) + .25 * (((r - q).norm(dim=-1)) * m).sum() / m.sum() + s.extra(M, m, q, p)

    def extra(s, *a):
        return 0.

    def flow(s, A, B):                          # predicted position in B of every cell centre of A
        a, b, fa, fb = s.feat(A, B); S = s.conf(a, b); p = grid(8, A.device).expand(len(A), -1, -1); i = (S.log_softmax(2) + S.log_softmax(1)).argmax(2); return s.refine(fa, fb, p, p.gather(1, i[..., None].expand(-1, -1, 2)))


class MatchFormer(Semi):                        # self and cross attention interleaved inside the encoder (1/4 and 1/8), not only after it
    def __init__(s):
        super().__init__(); s.e = nn.ModuleList(LA(64) for _ in range(2))

    def feat(s, A, B):
        n = s.n; x = (torch.cat([A, B]) - .4) / .25; f = n.a(x); g = n.b(f); hw = g.shape[2:]; a, b = g.flatten(2).transpose(1, 2).chunk(2); a, b = s.e[0](a, a), s.e[0](b, b); a, b = s.e[1](a, b), s.e[1](b, a); g = torch.cat([a, b]).transpose(1, 2).view(-1, 64, *hw); c = n.d(g); a, b = s.inter(*(c + s.pe).flatten(2).transpose(1, 2).chunk(2)); u = lambda v: F.interpolate(v, scale_factor=2, mode="bilinear"); c = torch.cat([a, b]).transpose(1, 2).view(-1, 96, HC, WC); f = n.o2(f + u(n.u2(n.o1(g + u(n.u1(c)))))); return a, b, *s.fo(f).chunk(2)


class ASpan(Semi):                              # a flow and its uncertainty are predicted in every cross block; attention samples an adaptive window around it
    def __init__(s):
        super().__init__(); s.fl = nn.ModuleList(nn.Linear(96, 3) for _ in range(2)); s.g = nn.ModuleList(LA(96) for _ in range(2)); s.la = nn.ModuleList(nn.MultiheadAttention(96, 4, batch_first=True) for _ in range(2)); s.ln = nn.ModuleList(nn.LayerNorm(96) for _ in range(2))

    def inter(s, a, b):
        p = grid(8, a.device); s.fs = []; t = torch.linspace(-1, 1, 5, device=a.device); o = torch.stack([t.repeat(5), t.repeat_interleave(5)], -1)
        for i in range(2):
            a, b = s.l[2 * i](a, a), s.l[2 * i](b, b); x, y = s.g[i](a, b), s.g[i](b, a); out = []
            for u, v in ((x, y), (y, x)):
                f = s.fl[i](u); c = p + f[..., :2] * 32; sp = 8 + 24 * torch.sigmoid(f[..., 2:]); w = smp(v.transpose(1, 2).view(len(v), 96, HC, WC), (c[:, :, None] + o * sp[:, :, None]).flatten(1, 2)).reshape(-1, 25, 96); out.append(u + s.la[i](s.ln[i](u).reshape(-1, 1, 96), w, w, need_weights=False)[0].view_as(u)); s.fs.append((c, f[..., 2]))
            a, b = out; a, b = s.l[2 * i + 1](a, b), s.l[2 * i + 1](b, a)
        return a, b

    def extra(s, M, m, q, p):                   # Laplace negative log-likelihood of the A->B flows (scale in cells)
        return .2 * sum((((c - q).abs().sum(-1) / 8 * torch.exp(-z.clamp(-3, 3)) + z.clamp(-3, 3) + 3) * m).sum() / m.sum() for c, z in s.fs[::2])


class TopicFM(Semi):                            # 32 latent topics; features are augmented inside their topics before matching
    def __init__(s):
        super().__init__(); s.tp = nn.Parameter(torch.randn(1, 32, 96) * .1); s.ti, s.tq = Att(96), Att(96)

    def inter(s, a, b):
        a, b = s.l[0](a, a), s.l[0](b, b); a, b = s.l[1](a, b), s.l[1](b, a); x = torch.cat([a, b], 1); T = s.ti(s.tp.expand(len(a), -1, -1), x); w = F.gumbel_softmax(x @ T.transpose(1, 2) / 96 ** .5, 1., dim=-1) if s.training else (x @ T.transpose(1, 2) / 96 ** .5).softmax(-1); x = x + w @ T; a, b = x.chunk(2, 1); a, b = s.tq(a, T), s.tq(b, T); a, b = s.l[2](a, a), s.l[2](b, b); return s.l[3](a, b), s.l[3](b, a)


class JamMa(Semi):                              # joint scan: tokens of both images are interleaved and passed through state-space layers in rows and columns
    def __init__(s):
        super().__init__(); s.m = nn.ModuleList(SSM(96) for _ in range(4))

    def inter(s, a, b):
        B = len(a); idx = torch.arange(HC * WC, device=a.device).view(HC, WC)
        for i, m in enumerate(s.m):
            o = (idx if i % 2 == 0 else idx.T).reshape(-1); x = m(torch.stack([a[:, o], b[:, o]], 2).flatten(1, 2)).reshape(B, HC * WC, 2, 96); r = o.argsort(); a, b = x[:, r, 0], x[:, r, 1]
        return a, b


class AdaMatcher(Semi):                         # co-visible area prediction steers the interaction; many-to-one assignment (one softmax direction each way)
    def __init__(s):
        super().__init__(); s.co = nn.Linear(96, 1)

    def inter(s, a, b):
        a, b = s.l[0](a, a), s.l[0](b, b); a, b = s.l[1](a, b), s.l[1](b, a); ca, cb_ = s.co(a), s.co(b); s.cv = ca[..., 0], cb_[..., 0]; a, b = a * (1 + torch.sigmoid(ca)), b * (1 + torch.sigmoid(cb_)); a, b = s.l[2](a, a), s.l[2](b, b); return s.l[3](a, b), s.l[3](b, a)

    def cl(s, S, j, m):
        return -(S.log_softmax(2).gather(2, j[..., None])[..., 0] * m).sum() / m.sum().clamp(min=1) * 2

    def extra(s, M, m, q, p):
        mb = inside(tp(torch.linalg.inv(M.double()).float(), p)); return .5 * (F.binary_cross_entropy_with_logits(s.cv[0], m.float()) + F.binary_cross_entropy_with_logits(s.cv[1], mb.float()))

    def flow(s, A, B):
        a, b, fa, fb = s.feat(A, B); p = grid(8, A.device).expand(len(A), -1, -1); i = s.conf(a, b).argmax(2); return s.refine(fa, fb, p, p.gather(1, i[..., None].expand(-1, -1, 2)))


class Patch2Pix(Semi):                          # match proposals from plain CNN features, then two regressors look at both patches (mid, fine)
    def __init__(s):
        super().__init__(); s.r = nn.ModuleList(nn.Sequential(nn.Linear(2 * 48 * 25, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2)) for _ in range(2))

    def inter(s, a, b):
        return a, b

    def refine(s, fa, fb, p, q):
        B, N = p.shape[:2]; s.st = []
        for r, k in zip(s.r, (4., 2.)):
            t = torch.arange(-2, 3, device=p.device).float() * k; o = torch.stack([t.repeat(5), t.repeat_interleave(5)], -1); g = lambda f, c: smp(f, (c[:, :, None] + o).flatten(1, 2)).reshape(B, N, -1); q = q.detach() + torch.tanh(r(torch.cat([g(fa, p), g(fb, q)], -1))) * k * 2; s.st.append(q)
        return q

    def extra(s, M, m, q, p):
        return .25 * ((s.st[0] - q).norm(dim=-1) * m).sum() / m.sum()


class GLUNet(nn.Module):                        # global correlation at 1/16, then local correlation refinement at 1/8 and 1/4
    kind, unc = "dense", False

    def __init__(s):
        super().__init__(); s.n = Net(); s.d = nn.Sequential(cb(96, 96, 2), cb(96, 96)); o = 3 if s.unc else 2; n = (H // 16) * (W // 16); s.g = nn.Sequential(cb(n, 128), cb(128, 96), cb(96, 64), nn.Conv2d(64, o, 3, 1, 1)); s.r = nn.ModuleList(nn.Sequential(cb(49 + c + o, 96), cb(96, 96), cb(96, 64), nn.Conv2d(64, o, 3, 1, 1)) for c in (96, 64)); s.o = o

    def flows(s, A, B):
        _, f4, f8 = s.n(torch.cat([A, B])); f16 = s.d(f8); nm = lambda f: F.normalize(f, dim=1); a, b = nm(f16).chunk(2); c = torch.einsum("bchw,bcn->bnhw", a, b.flatten(2)); c = F.normalize(F.relu(c), dim=1); fl = s.g(c); fl = torch.cat([fl[:, :2] * 16, fl[:, 2:]], 1); out = [fl]
        for r, f, st in zip(s.r, (f8, f4), (8, 4)):
            fl = F.interpolate(out[-1], scale_factor=2, mode="bilinear").detach() if not s.training else F.interpolate(out[-1], scale_factor=2, mode="bilinear"); a, b = f.chunk(2); h, w = a.shape[2:]; p = grid(st, A.device) + fl[:, :2].flatten(2).transpose(1, 2).detach(); t = torch.arange(-3, 4, device=A.device).float() * st; o = torch.stack([t.repeat(7), t.repeat_interleave(7)], -1); v = smp(nm(b), (p[:, :, None] + o).flatten(1, 2)).reshape(len(a), h * w, 49, -1); c = torch.einsum("bcn,bnkc->bkn", nm(a).flatten(2), v).view(-1, 49, h, w); d = r(torch.cat([F.relu(c), a, fl / torch.tensor([st, st, 1.][:s.o], device=A.device)[None, :, None, None]], 1)); out.append(torch.cat([fl[:, :2] + d[:, :2] * st, d[:, 2:]], 1))
        return out

    def loss(s, A, B, M, Mi):
        L, e = 0., None
        for f, st, w in zip(s.flows(A, B), (16, 8, 4), (.3, .3, 1.)):
            p = grid(st, A.device).expand(len(A), -1, -1); q = tp(M, p); m = inside(q); d = (p + f[:, :2].flatten(2).transpose(1, 2) - q); e = (d.norm(dim=-1) * m).sum() / m.sum()
            if s.unc:                           # two-component Laplace mixture with fixed small and learned large scale
                z = f[:, 2].flatten(1); r = d.abs().sum(-1); lg = lambda b: -2 * math.log(2 * b) - r / b; al = torch.sigmoid(z); n = torch.logaddexp(torch.log(al + 1e-6) + lg(1.), torch.log(1 - al + 1e-6) + lg(11.)); L = L - w * (n * m).sum() / m.sum()
            else:
                L = L + w * e
        s.epe = e.item(); return L

    def flow(s, A, B):
        f = s.flows(A, B)[-1]; p = grid(8, A.device); return p + smp(f[:, :2], p.expand(len(A), -1, -1))


class PDCNet(GLUNet):                           # GLU-Net layout + probabilistic flow (mixture of two Laplace distributions)
    unc = True


MO = {"d2net": D2Net, "r2d2": R2D2, "alike": ALIKE, "aliked": ALIKED, "zippypoint": ZippyPoint, "sgmnet": SGMNet, "clustergnn": ClusterGNN, "nctr": NCTR, "comatcher": CoMatcher, "mambaglue": MambaGlue, "matchformer": MatchFormer, "aspanformer": ASpan, "topicfm": TopicFM, "jamma": JamMa, "adamatcher": AdaMatcher, "patch2pix": Patch2Pix, "glunet": GLUNet, "pdcnet": PDCNet}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=list(MO)); ap.add_argument("--name", required=True); ap.add_argument("--frames", type=int, default=3000); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--bs", type=int, default=0); ap.add_argument("--ntrain", type=int, default=4000); a = ap.parse_args()
    MET = {"det": "MMA_3px", "sparse": "match_F1", "semi": "cells_within_3px", "dense": "PCK_3px"}[MO[a.model].kind]

    def body(job):
        torch.manual_seed(P.SEED); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); X, te = images(a.frames); tr, ts = np.where(~te)[0], np.where(te)[0]; rng = np.random.RandomState(P.SEED); g, gt = torch.Generator(dev).manual_seed(P.SEED), torch.Generator(dev).manual_seed(12345); net = MO[a.model]().to(dev); kd = net.kind; bs = a.bs or (32 if kd == "sparse" else 8); opt = torch.optim.AdamW(net.parameters(), 1e-3 if kd != "sparse" else 5e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); job.extra(params=sum(p.numel() for p in net.parameters()), data="KITTI Object images, synthetic homographies", light_reimplementation=True, seed=P.SEED, bs=bs)
        ld = lambda i: torch.from_numpy(X[i]).to(dev).float()[:, None] / 255
        if kd == "sparse":
            D = P.P2_ROOT / "datasets"; S = [sift(X, tr, a.ntrain, 777, D / f"p11_sift_tr_{a.frames}_{a.ntrain}.npz"), sift(X, ts, 300, 12345, D / f"p11_sift_te_{a.frames}.npz")]

            def get(s, i):
                k, d, M = (torch.from_numpy(s[q][i]).to(dev).float() for q in ("k", "d", "M")); d = F.normalize(d, p=1, dim=-1).clamp(min=0).sqrt(); v = [(k[:, j], d[:, j]) for j in range(3)]; ok = [k[:, j, :, 0] > -900 for j in range(2)]; e = torch.cdist(tp(M, k[:, 0, :, :2]), k[:, 1, :, :2]); e = e.masked_fill(~(ok[0][:, :, None] & ok[1][:, None]), 1e4); mu = (e == e.amin(2, keepdim=True)) & (e == e.amin(1, keepdim=True)) & (e < 3); G = F.pad(mu.float(), (0, 1, 0, 1)); G[:, :-1, -1] = 1 - mu.any(2).float(); G[:, -1, :-1] = 1 - mu.any(1).float(); return v, G, e, mu
        t0 = time.time(); st = 0; net.train()
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            if kd == "sparse":
                v, G, _, _ = get(S[0], rng.randint(0, len(S[0]["M"]), bs)); l = net.loss(v, G)
            else:
                l = net.loss(*pair(ld(rng.choice(tr, bs)), g))
            opt.zero_grad(set_to_none=True); l.backward(); q = nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if not torch.isfinite(q):
                job.finish(None, "fail", "non_finite_gradient"); return
            opt.step(); sch.step(); job.log_step(st, 0, net.epe if kd == "dense" else l.item(), objective=l.item()); st += 1
            if st % 1000 == 0:
                print(st, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval(); torch.save(net.state_dict(), job.dir / "model.pth"); v_, r_, nm = [], [], []
        with torch.no_grad():
            if kd == "sparse":
                tpn = np.zeros((2, 3))
                for i in np.array_split(np.arange(300), 20):
                    v, _, e, mu = get(S[1], i); j, m = net.match(v); s0 = v[0][1] @ v[1][1].transpose(1, 2); s0 = s0.masked_fill(e >= 9e3, -1); j0 = s0.argmax(2); m0 = s0.argmax(1).gather(1, j0) == torch.arange(NK, device=dev)[None]; m0 &= v[0][0][..., 0] > -900
                    for r, (jj, mm) in enumerate(((j, m), (j0, m0))):
                        c = (e.gather(2, jj[..., None])[..., 0] < 3) & mm; tpn[r] += [c.sum().item(), mm.sum().item(), mu.sum().item()]
                f1 = [2 * min(x[0], x[2]) / max(1, x[1] + x[2]) for x in tpn]; val, ref, mn = f1[0], f1[1], f1[1]; job.extra(precision=tpn[0][0] / max(1, tpn[0][1]), mutual_nn_precision=tpn[1][0] / max(1, tpn[1][1]), gt_matches=tpn[0][2] / 300)
            else:
                for i in np.array_split(ts[:300], max(1, min(300, len(ts)) // 10)):
                    A, B, M, _ = pair(ld(i), gt)
                    if kd == "det":
                        ka, kb, m = net.match(A, B); q = tp(M, ka); e = (q - kb).norm(dim=-1) < 3; sh = (q - kb[:, torch.randperm(NK, device=dev)]).norm(dim=-1) < 3; n = m.sum(1); nm.append(n.float()); v_.append(torch.where(n >= 20, (e & m).sum(1) / n.clamp(min=1), 0. * n)); r_.append((sh & m).sum(1) / n.clamp(min=1))
                    else:
                        p = grid(8, dev).expand(len(A), -1, -1); q = tp(M, p); m = inside(q); v_.append(((net.flow(A, B) - q).norm(dim=-1) < 3)[m].float()); r_.append(((p - q).norm(dim=-1) < 3)[m].float())
                val, ref = torch.cat(v_).mean().item(), torch.cat(r_).mean().item(); mn = ref + .2
                if nm:
                    job.extra(mutual_matches=torch.cat(nm).mean().item())
        job.res["criteria"]["metric_min"] = round(mn, 4); job.res["baseline"] = ref; job.extra(simple_reference=ref, train_min=round((time.time() - t0) / 60, 1)); job.finish(float(val))
    P.run_guarded(lambda: P.Job(a.name, "FEAT", "S-train", MET, criteria={"loss_drop": .8, "metric_min": 0.}), body)
