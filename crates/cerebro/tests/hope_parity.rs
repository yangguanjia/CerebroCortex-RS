#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::time::Instant;

use cerebro::hope::{
    DeltaGateParams, FastMatrixHandle, LATENT_DIM, LevelClock, LevelSpec, LevelState, MATRIX_BYTES,
    MATRIX_LEN, Quadrant, SurpriseGate, TrackType, delta_step_in_place, frobenius_norm,
    from_le_bytes, predict_residual, to_le_bytes,
};
use proptest::prelude::*;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct GoldenFixture {
    schema_version: u32,
    latent_dim: usize,
    num_seeds: usize,
    clock_ticks: usize,
    matrix_steps: usize,
    seeds: Vec<SeedFixture>,
}

#[derive(Debug, Deserialize)]
struct SeedFixture {
    seed: usize,
    clock: ClockFixture,
    matrix: MatrixFixture,
}

#[derive(Debug, Deserialize)]
struct ClockFixture {
    specs: Vec<SpecFixture>,
    schedule: Vec<Vec<String>>,
    final_step: u64,
    final_states: BTreeMap<String, LevelState>,
}

#[derive(Debug, Deserialize)]
struct SpecFixture {
    name: String,
    update_period: u64,
    warmup_steps: u64,
    jitter: u64,
}

#[derive(Debug, Deserialize)]
struct MatrixFixture {
    params: DeltaGateParams,
    keys: Vec<Vec<f32>>,
    targets: Vec<Vec<f32>>,
    step_norms: Vec<f32>,
    probe_key: Vec<f32>,
    probe_pred: Vec<f32>,
    final_diag: Vec<f32>,
}

fn load_fixture() -> GoldenFixture {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("hope_golden_20seeds.json");
    let raw = std::fs::read_to_string(&path).expect("failed to read hope_golden_20seeds.json");
    let fixture: GoldenFixture =
        serde_json::from_str(&raw).expect("failed to parse hope_golden_20seeds.json");
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.latent_dim, LATENT_DIM);
    assert_eq!(fixture.num_seeds, 20);
    assert_eq!(fixture.clock_ticks, 200);
    assert_eq!(fixture.matrix_steps, 50);
    assert_eq!(fixture.seeds.len(), 20);
    fixture
}

fn vec_to_arr(v: &[f32]) -> [f32; LATENT_DIM] {
    assert_eq!(v.len(), LATENT_DIM);
    let mut out = [0.0f32; LATENT_DIM];
    out.copy_from_slice(v);
    out
}

#[test]
fn level_clock_20seed_exact_parity() {
    let fixture = load_fixture();

    for entry in &fixture.seeds {
        let specs: Vec<LevelSpec> = entry
            .clock
            .specs
            .iter()
            .map(|s| {
                LevelSpec::new(
                    s.name.clone(),
                    NonZeroU64::new(s.update_period).expect("positive period"),
                    s.warmup_steps,
                    s.jitter,
                )
            })
            .collect();

        let mut clock = LevelClock::new(specs).expect("valid specs");
        let level_names: Vec<String> = clock.specs().keys().cloned().collect();
        let mut observed_schedule: Vec<Vec<String>> = Vec::with_capacity(fixture.clock_ticks);

        for _ in 0..fixture.clock_ticks {
            clock.tick();
            let mut fired = Vec::new();
            for name in &level_names {
                if clock.should_update(name).expect("known level") {
                    clock.record_update(name).expect("known level");
                    fired.push(name.clone());
                }
            }
            observed_schedule.push(fired);
        }

        assert_eq!(
            observed_schedule, entry.clock.schedule,
            "clock schedule mismatch on seed {}",
            entry.seed
        );
        assert_eq!(clock.step(), entry.clock.final_step);
        assert_eq!(
            clock.states(),
            &entry.clock.final_states,
            "final states mismatch on seed {}",
            entry.seed
        );
    }
}

#[test]
fn level_clock_triad_and_surprise_gate_invariants() {
    let mut triad = LevelClock::default_hope_triad();
    let ordered: Vec<&str> = triad
        .levels_in_frequency_order()
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(ordered, vec!["fast", "mid", "slow"]);
    assert_eq!(triad.specs()["fast"].update_period.get(), 1);
    assert_eq!(triad.specs()["mid"].update_period.get(), 24);
    assert_eq!(triad.specs()["slow"].update_period.get(), 168);

    triad.tick();
    assert!(triad.should_update("fast").expect("fast"));
    assert!(triad.should_update("mid").expect("mid"));
    assert!(triad.should_update("slow").expect("slow"));
    assert!(triad.should_update("missing").is_err());

    let dup = LevelClock::new(vec![
        LevelSpec::new("dup", NonZeroU64::MIN, 0, 0),
        LevelSpec::new("dup", NonZeroU64::MIN, 0, 0),
    ]);
    assert!(dup.is_err());

    let mut gate = SurpriseGate::default();
    assert!((gate.novelty_threshold() - 0.70).abs() < 1e-6);
    assert!((gate.pe_threshold() - 0.70).abs() < 1e-6);
    assert_eq!(gate.classify(0.90, 0.90), Quadrant::TopicShiftExplore);
    assert_eq!(gate.classify(0.90, 0.10), Quadrant::NovelConsistent);
    assert_eq!(gate.classify(0.10, 0.90), Quadrant::FamiliarSurprise);
    assert_eq!(gate.classify(0.10, 0.10), Quadrant::RedundantReinforce);

    // Bounded adaptive clamp into [0.15, 0.85]
    gate.set_thresholds(0.01, 0.99);
    assert!((gate.novelty_threshold() - 0.15).abs() < 1e-6);
    assert!((gate.pe_threshold() - 0.85).abs() < 1e-6);
    gate.adapt_thresholds(f32::NAN, 0.50, 0.5);
    assert!((gate.novelty_threshold() - 0.15).abs() < 1e-6);
    assert!(gate.pe_threshold() >= 0.15 && gate.pe_threshold() <= 0.85);

    assert_eq!(TrackType::TurnTransition.as_str(), "turn_transition");
    assert_eq!(TrackType::ActionOutcome.as_str(), "action_outcome");
    assert_eq!(Quadrant::FamiliarSurprise.as_str(), "familiar_surprise");
}

#[test]
fn fast_matrix_20seed_golden_parity() {
    let fixture = load_fixture();
    let mut global_max_err = 0.0f32;

    for entry in &fixture.seeds {
        let handle = FastMatrixHandle::new(format!("model-seed-{}", entry.seed), 1);
        let params = entry.matrix.params;

        for step in 0..fixture.matrix_steps {
            let key = vec_to_arr(&entry.matrix.keys[step]);
            let target = vec_to_arr(&entry.matrix.targets[step]);
            let norm = handle
                .update(&key, &target, params)
                .expect("valid golden step");
            let expected_norm = entry.matrix.step_norms[step];
            let err = (norm - expected_norm).abs();
            global_max_err = global_max_err.max(err);
            assert!(
                err <= 1e-5,
                "seed {} step {} norm err {} > 1e-5 (got {}, expected {})",
                entry.seed,
                step,
                err,
                norm,
                expected_norm
            );
            assert!(
                norm <= params.max_norm + 1e-5,
                "seed {} step {} exceeded max_norm",
                entry.seed,
                step
            );
        }

        let probe_key = vec_to_arr(&entry.matrix.probe_key);
        let pred = handle.predict(&probe_key);
        for (i, &val) in pred.iter().enumerate() {
            let err = (val - entry.matrix.probe_pred[i]).abs();
            global_max_err = global_max_err.max(err);
            assert!(
                err <= 1e-5,
                "seed {} probe_pred[{}] err {} > 1e-5",
                entry.seed,
                i,
                err
            );
        }

        let snap = handle.snapshot();
        assert_eq!(snap.step_count, fixture.matrix_steps as u64);
        for i in 0..LATENT_DIM {
            let w_ii = snap.weights[i * LATENT_DIM + i];
            let err = (w_ii - entry.matrix.final_diag[i]).abs();
            global_max_err = global_max_err.max(err);
            assert!(
                err <= 1e-5,
                "seed {} diag[{}] err {} > 1e-5",
                entry.seed,
                i,
                err
            );
        }
    }

    assert!(
        global_max_err <= 1e-5,
        "global max abs error {} exceeded 1e-5",
        global_max_err
    );
}

#[test]
fn fast_matrix_serialization_validation_and_reset() {
    let handle = FastMatrixHandle::new("granite-97m-r2".to_string(), 1);
    let key = [0.25f32; LATENT_DIM];
    let target = [0.5f32; LATENT_DIM];
    let params = DeltaGateParams::default();

    let norm = handle.update(&key, &target, params).expect("valid update");
    assert!(norm > 0.0 && norm <= params.max_norm + 1e-5);

    let bytes = handle.to_le_bytes();
    assert_eq!(bytes.len(), MATRIX_BYTES);
    let restored = from_le_bytes(&bytes).expect("valid round-trip bytes");
    assert_eq!(*restored, *handle.snapshot().weights);

    // Reject bad length and NaN bytes
    assert!(from_le_bytes(&bytes[..MATRIX_BYTES - 4]).is_err());
    let mut bad_bytes = bytes;
    bad_bytes[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(from_le_bytes(&bad_bytes).is_err());

    // Reject NaN key / invalid params
    let mut nan_key = key;
    nan_key[0] = f32::NAN;
    assert!(handle.update(&nan_key, &target, params).is_err());
    assert!(
        handle
            .update(
                &key,
                &target,
                DeltaGateParams {
                    alpha: 1.0,
                    ..params
                }
            )
            .is_err()
    );
    assert!(
        handle
            .update(
                &key,
                &target,
                DeltaGateParams {
                    max_norm: 0.0,
                    ..params
                }
            )
            .is_err()
    );

    // Coordinate shift resets to zero and returns archived snapshot
    let archived = handle.reset_on_coordinate_shift("granite-97m-r3".to_string(), 2);
    assert_eq!(archived.embed_model_id, "granite-97m-r2");
    assert_eq!(archived.step_count, 1);

    let current = handle.snapshot();
    assert_eq!(current.embed_model_id, "granite-97m-r3");
    assert_eq!(current.proj_version, 2);
    assert_eq!(current.step_count, 0);
    assert_eq!(current.energy_norm, 0.0);
    assert_eq!(to_le_bytes(&current.weights).len(), MATRIX_BYTES);
    assert!(current.weights.iter().all(|&x| x == 0.0));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(500))]

    #[test]
    fn fast_matrix_frobenius_ball_and_finiteness(
        alpha in 0.05f32..0.99f32,
        beta in 0.0f32..0.5f32,
        eta in 0.0f32..0.95f32,
        max_norm in 0.25f32..16.0f32,
        key_scale in -3.0f32..3.0f32,
        target_scale in -3.0f32..3.0f32,
        phase in 0u32..10_000u32,
    ) {
        let mut weights = Box::new([0.0f32; MATRIX_LEN]);
        let mut momentum = Box::new([0.0f32; MATRIX_LEN]);
        let params = DeltaGateParams { alpha, beta, eta, max_norm };

        let mut key = [0.0f32; LATENT_DIM];
        let mut target = [0.0f32; LATENT_DIM];
        for i in 0..LATENT_DIM {
            let t = (i as f32 + phase as f32) * 0.13;
            key[i] = t.sin() * key_scale;
            target[i] = t.cos() * target_scale;
        }

        for _ in 0..3 {
            let energy = delta_step_in_place(&mut weights, &mut momentum, &key, &target, params)
                .expect("finite params and inputs");
            prop_assert!(energy.is_finite());
            prop_assert!(energy <= max_norm + 1e-5);
            let actual_norm = frobenius_norm(&weights);
            prop_assert!(actual_norm.is_finite());
            prop_assert!(actual_norm <= max_norm + 1e-5);
        }

        prop_assert!(weights.iter().all(|x| x.is_finite()));
        prop_assert!(momentum.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn bench_fast_matrix_latency() {
    let mut weights = Box::new([0.0f32; MATRIX_LEN]);
    let mut momentum = Box::new([0.0f32; MATRIX_LEN]);
    let mut key = [0.0f32; LATENT_DIM];
    let mut target = [0.0f32; LATENT_DIM];
    for i in 0..LATENT_DIM {
        key[i] = ((i as f32) * 0.07).sin() * 0.5;
        target[i] = ((i as f32) * 0.11).cos() * 0.5;
    }
    let params = DeltaGateParams::default();

    // Warm up caches
    for _ in 0..20 {
        let _ = delta_step_in_place(&mut weights, &mut momentum, &key, &target, params)
            .expect("warmup");
    }

    let iters = 200u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let norm = delta_step_in_place(&mut weights, &mut momentum, &key, &target, params)
            .expect("bench step");
        std::hint::black_box(norm);
    }
    let elapsed = t0.elapsed();
    let per_step_us = elapsed.as_secs_f64() * 1_000_000.0 / f64::from(iters);

    let pred_t0 = Instant::now();
    for _ in 0..iters {
        let out = predict_residual(&weights, &key);
        std::hint::black_box(out);
    }
    let pred_us = pred_t0.elapsed().as_secs_f64() * 1_000_000.0 / f64::from(iters);

    eprintln!(
        "FastMatrix latency: delta_step={per_step_us:.2} us/step, predict={pred_us:.2} us/call"
    );

    #[cfg(not(debug_assertions))]
    assert!(
        per_step_us < 50.0,
        "FastMatrix delta_step_in_place exceeded 50 us budget: {per_step_us:.2} us"
    );
}
