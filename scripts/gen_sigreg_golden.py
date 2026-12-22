#!/usr/bin/env python3
"""Generate 20-seed deterministic golden parity fixtures for TC-LeWM SIGReg.

Aligns bit-for-bit with `Sub-JEPA/subjepa.py::SIGReg` (17 Epps-Pulley knots on [0, 3],
trapezoidal weights * exp(-t^2/2)) wrapped with TC-LeWM temporal centering:
    Z_tilde[t] = Z[t] - mean(Z_win)

Uses `subjepa.SIGReg` directly when PyTorch is installed, and falls back to an exact
pure-Python reference matching `subjepa.py` line-for-line when running in minimal
stdlib-only environments. Self-checks analytical gradients against central differences
before writing `crates/cerebro/tests/fixtures/sigreg_golden_20seeds.json`.
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBJEPA_DIR = Path(
    os.environ.get(
        "SUBJEPA_DIR",
        str(REPO_ROOT.parent / "Sub-JEPA"),
    )
)

LATENT_DIM = 128
NUM_SEEDS = 20
BATCH_SIZE = 16
WINDOW_SIZE = 8
NUM_PROJ = 64
KNOTS = 17
T_MAX = 3.0


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def window_spans(n: int, window_size: int) -> list[tuple[int, int]]:
    if n < 2:
        return []
    w = min(max(window_size, 2), n)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + w, n)
        if n - end == 1:
            end = n
        spans.append((start, end))
        start = end
    return spans


def temporal_center(z: list[list[float]], window_size: int) -> list[list[float]]:
    out = [row[:] for row in z]
    for s, e in window_spans(len(z), window_size):
        inv_l = 1.0 / (e - s)
        mean = [0.0] * LATENT_DIM
        for row in z[s:e]:
            for d in range(LATENT_DIM):
                mean[d] += row[d] * inv_l
        for i in range(s, e):
            for d in range(LATENT_DIM):
                out[i][d] -= mean[d]
    return out


def tc_sigreg_ref(
    z: list[list[float]],
    window_size: int,
    proj_cols: list[list[float]],
) -> tuple[float, list[list[float]]]:
    """Exact reference for Sub-JEPA SIGReg with TC-LeWM temporal centering."""
    b = len(z)
    p_cnt = len(proj_cols)
    z_tilde = temporal_center(z, window_size)

    dt = T_MAX / (KNOTS - 1)
    knots = [dt * k for k in range(KNOTS)]
    phi = [math.exp(-0.5 * t * t) for t in knots]
    w_phi = [
        (dt if (k == 0 or k == KNOTS - 1) else 2.0 * dt) * phi[k]
        for k in range(KNOTS)
    ]

    total_stat = 0.0
    d_z = [[0.0] * LATENT_DIM for _ in range(b)]

    for a_p in proj_cols:
        u_col = [sum(z_tilde[i][d] * a_p[d] for d in range(LATENT_DIM)) for i in range(b)]
        c_k = [0.0] * KNOTS
        s_k = [0.0] * KNOTS
        for u in u_col:
            for k in range(KNOTS):
                tu = knots[k] * u
                c_k[k] += math.cos(tu)
                s_k[k] += math.sin(tu)
        inv_b = 1.0 / b
        stat_p = 0.0
        for k in range(KNOTS):
            c_k[k] *= inv_b
            s_k[k] *= inv_b
            dc = c_k[k] - phi[k]
            stat_p += w_phi[k] * (dc * dc + s_k[k] * s_k[k])
        total_stat += stat_p * b

        scale = 2.0 / p_cnt
        for i in range(b):
            u = u_col[i]
            du = 0.0
            for k in range(KNOTS):
                tu = knots[k] * u
                du += w_phi[k] * knots[k] * (s_k[k] * math.cos(tu) - (c_k[k] - phi[k]) * math.sin(tu))
            coeff = scale * du
            for d in range(LATENT_DIM):
                d_z[i][d] += coeff * a_p[d]

    # Exact backward through temporal centering
    for s, e in window_spans(b, window_size):
        inv_l = 1.0 / (e - s)
        mean_g = [0.0] * LATENT_DIM
        for i in range(s, e):
            for d in range(LATENT_DIM):
                mean_g[d] += d_z[i][d] * inv_l
        for i in range(s, e):
            for d in range(LATENT_DIM):
                d_z[i][d] -= mean_g[d]

    return total_stat / p_cnt, d_z


def try_torch_check(
    z: list[list[float]],
    window_size: int,
    proj_cols: list[list[float]],
    ref_loss: float,
    ref_grad: list[list[float]],
) -> str:
    """If PyTorch is installed, cross-check against `Sub-JEPA/subjepa.py::SIGReg`."""
    try:
        import torch  # type: ignore
    except ImportError:
        return "stdlib_exact_subjepa_formula"

    sys.path.insert(0, str(SUBJEPA_DIR))
    from subjepa import SIGReg  # type: ignore

    sig = SIGReg(knots=KNOTS, num_proj=len(proj_cols))
    z_t = torch.tensor(z, dtype=torch.float32, requires_grad=True)
    # Apply identical temporal centering
    chunks = []
    for s, e in window_spans(len(z), window_size):
        w = z_t[s:e]
        chunks.append(w - w.mean(dim=0, keepdim=True))
    zt = torch.cat(chunks, dim=0).unsqueeze(0)  # (1, B, D)
    a_t = torch.tensor(proj_cols, dtype=torch.float32).T  # (D, P)
    x_t = (zt @ a_t).unsqueeze(-1) * sig.t
    err = (x_t.cos().mean(-3) - sig.phi).square() + x_t.sin().mean(-3).square()
    loss = ((err @ sig.weights) * zt.size(-2)).mean()
    loss.backward()
    assert abs(loss.item() - ref_loss) < 1e-5
    g = z_t.grad.tolist()
    max_g = max(abs(g[i][d] - ref_grad[i][d]) for i in range(len(z)) for d in range(LATENT_DIM))
    assert max_g < 1e-5
    return "torch_subjepa_verified"


def generate_seed(seed: int) -> dict:
    rng = random.Random(seed + 20_260)
    z_batch = [[f32(rng.gauss(0.0, 0.7)) for _ in range(LATENT_DIM)] for _ in range(BATCH_SIZE)]
    proj_cols: list[list[float]] = []
    for _ in range(NUM_PROJ):
        raw = [rng.gauss(0.0, 1.0) for _ in range(LATENT_DIM)]
        norm = math.sqrt(sum(v * v for v in raw))
        proj_cols.append([f32(v / norm) for v in raw])

    loss, grad = tc_sigreg_ref(z_batch, WINDOW_SIZE, proj_cols)
    if seed == 0:
        # Self-verify analytical gradient against central difference on seed 0
        eps = 1e-4
        for bi in (0, 7, 15):
            for di in (0, 31, 127):
                zp = [row[:] for row in z_batch]
                zm = [row[:] for row in z_batch]
                zp[bi][di] += eps
                zm[bi][di] -= eps
                lp, _ = tc_sigreg_ref(zp, WINDOW_SIZE, proj_cols)
                lm, _ = tc_sigreg_ref(zm, WINDOW_SIZE, proj_cols)
                num = (lp - lm) / (2.0 * eps)
                assert abs(num - grad[bi][di]) < 1e-5, f"self-check failed: {num} vs {grad[bi][di]}"

    backend = try_torch_check(z_batch, WINDOW_SIZE, proj_cols, loss, grad)
    return {
        "seed": seed,
        "backend": backend,
        "z_batch": z_batch,
        "proj_cols": proj_cols,
        "expected_loss": f32(loss),
        "expected_grad": [[f32(v) for v in row] for row in grad],
    }


def main() -> None:
    fixture = {
        "schema_version": 1,
        "latent_dim": LATENT_DIM,
        "num_seeds": NUM_SEEDS,
        "batch_size": BATCH_SIZE,
        "window_size": WINDOW_SIZE,
        "num_proj": NUM_PROJ,
        "knots": KNOTS,
        "t_max": T_MAX,
        "seeds": [generate_seed(s) for s in range(NUM_SEEDS)],
    }
    out_path = (
        REPO_ROOT / "crates" / "cerebro" / "tests" / "fixtures" / "sigreg_golden_20seeds.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fixture, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
