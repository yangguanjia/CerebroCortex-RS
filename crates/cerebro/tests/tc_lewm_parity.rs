#![forbid(unsafe_code)]

//! 20-seed Python → Rust golden parity, central-difference gradient checks,
//! Shadow Gate truth-table checks, and hot-path latency budget tests for TC-LeWM.

use std::path::PathBuf;
use std::time::Instant;

use cerebro::jepa::{
    ARCH_VERSION_PROJECTOR, LatentProjector, MODEL_KEY_PROJECTOR, MODEL_KEY_PROJECTOR_SHADOW,
    PROJECTOR_HIDDEN_DIM, PROJECTOR_IN_DIM, PROJECTOR_OUT_DIM, PROJECTOR_PARAM_COUNT,
    ProjectorHandle, ProjectorState, dot_f32_8x, effective_rank_bp, sample_sigreg_projections,
    tc_sigreg_loss_and_grad_with_proj, temporal_center, train_projector_epochs,
};
use cerebro_math::shadow_gate::should_promote_shadow_bp;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct SigregGolden {
    schema_version: u32,
    latent_dim: usize,
    num_seeds: usize,
    batch_size: usize,
    window_size: usize,
    num_proj: usize,
    seeds: Vec<SeedCase>,
}

#[derive(Debug, Deserialize)]
struct SeedCase {
    seed: usize,
    z_batch: Vec<Vec<f32>>,
    proj_cols: Vec<Vec<f32>>,
    expected_loss: f32,
    expected_grad: Vec<Vec<f32>>,
}

fn load_golden() -> SigregGolden {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("sigreg_golden_20seeds.json");
    let raw = std::fs::read_to_string(&path).expect("failed to read sigreg_golden_20seeds.json");
    let fixture: SigregGolden =
        serde_json::from_str(&raw).expect("failed to parse sigreg_golden_20seeds.json");
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.latent_dim, PROJECTOR_OUT_DIM);
    assert_eq!(fixture.num_seeds, 20);
    assert_eq!(fixture.seeds.len(), 20);
    fixture
}

fn to_arr128(v: &[f32]) -> [f32; PROJECTOR_OUT_DIM] {
    assert_eq!(v.len(), PROJECTOR_OUT_DIM);
    let mut out = [0.0f32; PROJECTOR_OUT_DIM];
    out.copy_from_slice(v);
    out
}

#[test]
fn test_tc_sigreg_20seed_python_rust_parity() {
    let fixture = load_golden();
    let mut max_loss_err = 0.0f32;
    let mut max_grad_err = 0.0f32;

    for case in &fixture.seeds {
        assert_eq!(case.z_batch.len(), fixture.batch_size);
        assert_eq!(case.proj_cols.len(), fixture.num_proj);

        let z_batch: Vec<[f32; PROJECTOR_OUT_DIM]> =
            case.z_batch.iter().map(|r| to_arr128(r)).collect();
        let proj_cols: Vec<[f32; PROJECTOR_OUT_DIM]> =
            case.proj_cols.iter().map(|c| to_arr128(c)).collect();

        // Verify temporal centering zeroes every window mean
        let centered = temporal_center(&z_batch, fixture.window_size);
        for chunk in centered.chunks(fixture.window_size) {
            for d in 0..PROJECTOR_OUT_DIM {
                let mean: f32 = chunk.iter().map(|r| r[d]).sum::<f32>() / (chunk.len() as f32);
                assert!(
                    mean.abs() < 1e-5,
                    "seed {} window mean not zero at dim {}: {}",
                    case.seed,
                    d,
                    mean
                );
            }
        }

        let (loss, grad) =
            tc_sigreg_loss_and_grad_with_proj(&z_batch, fixture.window_size, &proj_cols);
        let loss_err = (loss - case.expected_loss).abs();
        max_loss_err = max_loss_err.max(loss_err);
        assert!(
            loss_err <= 1e-5,
            "seed {} loss mismatch: rust={} py={} err={}",
            case.seed,
            loss,
            case.expected_loss,
            loss_err
        );

        for (bi, (gr, ge)) in grad.iter().zip(case.expected_grad.iter()).enumerate() {
            for (di, (&r, &e)) in gr.iter().zip(ge.iter()).enumerate() {
                let err = (r - e).abs();
                max_grad_err = max_grad_err.max(err);
                assert!(
                    err <= 1e-5,
                    "seed {} grad[{}][{}] mismatch: rust={} py={} err={}",
                    case.seed,
                    bi,
                    di,
                    r,
                    e,
                    err
                );
            }
        }
    }

    assert!(max_loss_err <= 1e-5, "max_loss_err={max_loss_err}");
    assert!(max_grad_err <= 1e-5, "max_grad_err={max_grad_err}");
}

#[test]
fn test_projector_backprop_central_diff_grad_check() {
    let mut proj = LatentProjector::new(1337);
    let mut rng = StdRng::seed_from_u64(2026);
    let mut x = [0.0f32; PROJECTOR_IN_DIM];
    for v in &mut x {
        *v = rng.gen_range(-1.0f32..1.0f32);
    }
    let mut d_out = [0.0f32; PROJECTOR_OUT_DIM];
    for v in &mut d_out {
        *v = rng.gen_range(-1.0f32..1.0f32);
    }

    let cache = proj.forward_with_cache(&x).expect("forward_with_cache");
    let mut grads = vec![0.0f32; PROJECTOR_PARAM_COUNT];
    proj.backward_accumulate(&cache, &d_out, &mut grads);

    // Check representative indices across LN1, W1, b1, LN2, W2, b2
    let eps = 1e-3f32;
    let check_indices = [
        0usize,
        17,
        384 + 5,
        768 + 100,
        768 + 256 * 384 + 3,
        768 + 256 * 384 + 256 + 7,
        768 + 256 * 384 + 256 + 512 + 42,
        PROJECTOR_PARAM_COUNT - 1,
    ];
    for idx in check_indices {
        let orig = proj.params[idx];
        proj.params[idx] = orig + eps;
        let op = proj.forward(&x).expect("fwd+");
        proj.params[idx] = orig - eps;
        let om = proj.forward(&x).expect("fwd-");
        proj.params[idx] = orig;

        let lp = dot_f32_8x(&op, &d_out);
        let lm = dot_f32_8x(&om, &d_out);
        let num = (lp - lm) / (2.0 * eps);
        let err = (num - grads[idx]).abs();
        assert!(
            err < 1e-3,
            "projector grad check failed at idx={idx}: num={num}, ana={}, err={err}",
            grads[idx]
        );
    }
}

#[test]
fn test_projector_train_cjep_handle_and_constants() {
    assert_eq!(MODEL_KEY_PROJECTOR, "tc_lewm_projector_v1");
    assert_eq!(MODEL_KEY_PROJECTOR_SHADOW, "tc_lewm_projector_shadow");
    assert_eq!(ARCH_VERSION_PROJECTOR, 4);
    assert_eq!(PROJECTOR_IN_DIM, 384);
    assert_eq!(PROJECTOR_HIDDEN_DIM, 256);
    assert_eq!(PROJECTOR_OUT_DIM, 128);
    assert_eq!(PROJECTOR_PARAM_COUNT, 132_736);

    let mut rng = StdRng::seed_from_u64(77);
    let mut samples = vec![[0.0f32; PROJECTOR_IN_DIM]; 12];
    for row in &mut samples {
        for v in row.iter_mut() {
            *v = rng.gen_range(-1.0f32..1.0f32);
        }
    }

    let mut proj = LatentProjector::new(7);
    let summary =
        train_projector_epochs(&mut proj, &samples, 3, 1e-3, 1e-4, 0.1, 6, 32, 99).expect("train");
    assert_eq!(summary.epochs, 3);
    assert!(summary.final_loss.is_finite());
    assert!(summary.effective_rank_bp > 0);

    let bytes = proj.to_cjep_bytes();
    let decoded = LatentProjector::from_cjep_bytes(&bytes).expect("decode cjep");
    assert_eq!(proj.params, decoded.params);

    let handle = ProjectorHandle::empty();
    assert!(handle.load().is_none());
    handle.store(ProjectorState {
        projector: decoded,
        embed_model_id: "bge-small-zh-v1.5".to_string(),
        proj_version: 2,
        step_count: 3,
        ema_loss: summary.final_loss,
    });
    let z = handle
        .project(&samples[0])
        .expect("project")
        .expect("loaded");
    assert!((dot_f32_8x(&z, &z).sqrt() - 1.0).abs() < 1e-5);
    assert!(effective_rank_bp(&[z, z]) == 0);
    let _ = sample_sigreg_projections(8, 1);
}

#[test]
fn test_shadow_gate_predicate_boundaries() {
    // Exact 2% reduction, rank equal, zero L5 false amplifications -> promote
    assert!(should_promote_shadow_bp(9800, 10000, 7500, 7500, 0));
    // Better than 2% reduction and higher rank -> promote
    assert!(should_promote_shadow_bp(9000, 10000, 8000, 7500, 0));
    // Only 1.99% reduction -> reject
    assert!(!should_promote_shadow_bp(9801, 10000, 8000, 7500, 0));
    // Rank regression -> reject
    assert!(!should_promote_shadow_bp(8000, 10000, 7499, 7500, 0));
    // Non-zero L5 false amplification -> reject
    assert!(!should_promote_shadow_bp(8000, 10000, 8000, 7500, 1));
    // Active PE == 0 -> reject (fail-closed)
    assert!(!should_promote_shadow_bp(0, 0, 8000, 7500, 0));
    // Extreme u32::MAX values never overflow
    assert!(should_promote_shadow_bp(0, u32::MAX, u32::MAX, u32::MAX, 0));
    assert!(!should_promote_shadow_bp(
        u32::MAX,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        0
    ));
}

#[test]
fn test_projector_forward_latency_under_50us() {
    let proj = LatentProjector::new(2026);
    let mut rng = StdRng::seed_from_u64(55);
    let mut x = [0.0f32; PROJECTOR_IN_DIM];
    for v in &mut x {
        *v = rng.gen_range(-1.0f32..1.0f32);
    }

    // Warmup
    let mut acc = 0.0f32;
    for _ in 0..20 {
        let z = proj.forward(&x).expect("warmup");
        acc += z[0];
    }

    let iters = 200u32;
    let start = Instant::now();
    for _ in 0..iters {
        let z = proj.forward(&x).expect("bench");
        acc += z[0];
    }
    let avg_us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
    assert!(acc.is_finite());
    // Enforce < 50 us in release/optimized test profile (dev unoptimized builds are ~10x slower)
    #[cfg(not(debug_assertions))]
    assert!(
        avg_us < 50.0,
        "projector forward avg latency {avg_us:.2} us >= 50 us budget"
    );
    #[cfg(debug_assertions)]
    assert!(
        avg_us < 2_500.0,
        "debug projector forward unexpectedly slow: {avg_us:.2} us"
    );
}
