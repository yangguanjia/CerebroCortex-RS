#!/usr/bin/env python3
"""Generate 20-seed deterministic golden parity fixtures for HOPE LevelClock and FastMatrix.

Imports `nested_learning/src/nested_learning/levels.py` directly for exact LevelClock
reference schedules, and computes exact Titans Delta-Rule + Momentum + Frobenius
closed-ball trajectories for FastMatrix (128x128) using Python stdlib only.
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
LEVELS_SRC = Path(
    os.environ.get(
        "NESTED_LEARNING_SRC",
        str(REPO_ROOT.parent / "nested_learning" / "src"),
    )
)
sys.path.insert(0, str(LEVELS_SRC))

from nested_learning.levels import LevelClock, LevelSpec  # noqa: E402

LATENT_DIM = 128
NUM_SEEDS = 20
CLOCK_TICKS = 200
MATRIX_STEPS = 50


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def generate_clock_seed(seed: int) -> dict:
    rng = random.Random(seed)
    specs = [
        LevelSpec(
            name="fast",
            update_period=rng.randint(1, 4),
            warmup_steps=rng.randint(0, 6),
            jitter=rng.randint(0, 3),
        ),
        LevelSpec(
            name="mid",
            update_period=rng.randint(6, 24),
            warmup_steps=rng.randint(0, 12),
            jitter=rng.randint(0, 4),
        ),
        LevelSpec(
            name="slow",
            update_period=rng.randint(25, 72),
            warmup_steps=rng.randint(0, 20),
            jitter=rng.randint(0, 5),
        ),
    ]
    clock = LevelClock(specs)
    level_names = sorted(spec.name for spec in specs)
    schedule: list[list[str]] = []

    for _ in range(CLOCK_TICKS):
        clock.tick()
        fired: list[str] = []
        for name in level_names:
            if clock.should_update(name):
                clock.record_update(name)
                fired.append(name)
        schedule.append(fired)

    stats = clock.stats()
    return {
        "specs": [
            {
                "name": s.name,
                "update_period": s.update_period,
                "warmup_steps": s.warmup_steps,
                "jitter": s.jitter,
            }
            for s in specs
        ],
        "schedule": schedule,
        "final_step": clock.step,
        "final_states": {
            name: {
                "last_step": None if st.last_step < 0 else st.last_step,
                "updates": st.updates,
            }
            for name, st in sorted(stats.items())
        },
    }


def generate_matrix_seed(seed: int) -> dict:
    rng = random.Random(seed + 10_000)

    # Tight max_norm on even seeds guarantees active Frobenius closed-ball clipping
    alpha = f32(rng.uniform(0.82, 0.98))
    beta = f32(rng.uniform(0.03, 0.25))
    eta = f32(rng.uniform(0.10, 0.88))
    max_norm = f32(rng.uniform(1.5, 3.5) if seed % 2 == 0 else rng.uniform(4.0, 9.0))

    weights = [[0.0] * LATENT_DIM for _ in range(LATENT_DIM)]
    momentum = [[0.0] * LATENT_DIM for _ in range(LATENT_DIM)]

    keys: list[list[float]] = []
    targets: list[list[float]] = []
    norms: list[float] = []

    for _ in range(MATRIX_STEPS):
        key = [f32(rng.uniform(-0.6, 0.6)) for _ in range(LATENT_DIM)]
        target = [f32(rng.uniform(-0.6, 0.6)) for _ in range(LATENT_DIM)]

        sum_sq = 0.0
        for i in range(LATENT_DIM):
            w_row = weights[i]
            m_row = momentum[i]
            pred_i = 0.0
            for j in range(LATENT_DIM):
                pred_i += w_row[j] * key[j]
            beta_ei = beta * (target[i] - pred_i)
            for j in range(LATENT_DIM):
                s = eta * m_row[j] + beta_ei * key[j]
                w = alpha * w_row[j] + s
                m_row[j] = s
                w_row[j] = w
                sum_sq += w * w

        norm = math.sqrt(sum_sq)
        if norm > max_norm:
            scale = max_norm / norm
            for i in range(LATENT_DIM):
                w_row = weights[i]
                for j in range(LATENT_DIM):
                    w_row[j] *= scale
            norm = max_norm

        keys.append(key)
        targets.append(target)
        norms.append(f32(norm))

    probe_key = [f32(rng.uniform(-0.6, 0.6)) for _ in range(LATENT_DIM)]
    probe_pred = [
        f32(sum(weights[i][j] * probe_key[j] for j in range(LATENT_DIM)))
        for i in range(LATENT_DIM)
    ]
    diag = [f32(weights[i][i]) for i in range(LATENT_DIM)]

    return {
        "params": {
            "alpha": alpha,
            "beta": beta,
            "eta": eta,
            "max_norm": max_norm,
        },
        "keys": keys,
        "targets": targets,
        "step_norms": norms,
        "probe_key": probe_key,
        "probe_pred": probe_pred,
        "final_diag": diag,
    }


def main() -> None:
    fixture = {
        "schema_version": 1,
        "latent_dim": LATENT_DIM,
        "num_seeds": NUM_SEEDS,
        "clock_ticks": CLOCK_TICKS,
        "matrix_steps": MATRIX_STEPS,
        "seeds": [
            {
                "seed": seed,
                "clock": generate_clock_seed(seed),
                "matrix": generate_matrix_seed(seed),
            }
            for seed in range(NUM_SEEDS)
        ],
    }

    out_path = (
        REPO_ROOT / "crates" / "cerebro" / "tests" / "fixtures" / "hope_golden_20seeds.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fixture, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
