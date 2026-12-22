#![forbid(unsafe_code)]

//! cerebro-ui — Lucida's native 6-lens Digital Life Observatory.
//! Communicates ONLY with cerebro-api over HTTP (D8 license boundary).
//! House rules: Slint owns the main thread (never #[tokio::main]); every UI
//! write goes through Weak::upgrade_in_event_loop; all flattening happens in
//! logic.rs — main.slint only places and paints.

mod logic;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use serde_json::{Value, json};
use slint::{Color, ComponentHandle, ModelRc, VecModel, Weak};

use cerebro_ui_bindings::*;
use logic::PreppedTrace;

const HOP_MS: u64 = 950; // the web lens's ripple cadence (settings knob there)

// ---------------------------------------------------------------------------
// config + API client
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Api {
    http: reqwest::Client,
    sse_http: reqwest::Client,
    base: String,
    token: Option<String>,
    agent: Option<String>,
}

impl Api {
    fn from_env() -> Result<Self> {
        let base = std::env::var("CEREBRO_API_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8765".into())
            .trim_end_matches('/')
            .to_string();
        // Same fallback order as cerebro-api itself, trimming whitespace and
        // filtering empty-string overrides (`C-05`).
        let token = std::env::var("CEREBRO_API_TOKEN")
            .ok()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .or_else(|| {
                std::env::var("AGENTD_TOKEN")
                    .ok()
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
            });
        let agent = std::env::var("LUCIDA_AGENT")
            .ok()
            .map(|a| a.trim().to_string())
            .filter(|a| !a.is_empty());
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()?;
        let sse_http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        Ok(Self {
            http,
            sse_http,
            base,
            token,
            agent,
        })
    }

    fn req(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let mut r = self.http.request(method, format!("{}{path}", self.base));
        if let Some(t) = &self.token {
            r = r.bearer_auth(t);
        }
        r
    }

    fn sse_req(&self, path: &str) -> reqwest::RequestBuilder {
        let mut r = self
            .sse_http
            .get(format!("{}{path}", self.base))
            .header("Accept", "text/event-stream");
        if let Some(t) = &self.token {
            r = r.bearer_auth(t);
        }
        r
    }

    async fn get(&self, path: &str) -> Result<Value> {
        let resp = self.req(reqwest::Method::GET, path).send().await?;
        anyhow::ensure!(resp.status().is_success(), "GET {path} → {}", resp.status());
        Ok(resp.json().await?)
    }

    /// GET with the agent scope appended, like the web's ?agent= deep link.
    async fn get_scoped(&self, path: &str) -> Result<Value> {
        match &self.agent {
            Some(a) => {
                let sep = if path.contains('?') { '&' } else { '?' };
                self.get(&format!("{path}{sep}agent_id={a}")).await
            }
            None => self.get(path).await,
        }
    }

    async fn post(&self, path: &str, body: Value) -> Result<Value> {
        let resp = self
            .req(reqwest::Method::POST, path)
            .header("X-Cerebro-Request", "1")
            .json(&body)
            .send()
            .await?;
        anyhow::ensure!(
            resp.status().is_success(),
            "POST {path} → {}",
            resp.status()
        );
        Ok(resp.json().await?)
    }
}

// ---------------------------------------------------------------------------
// field state
// ---------------------------------------------------------------------------

/// One kept star, fully resolved (wire row + placement + hue).
struct NodeInfo {
    id: String,
    mtype: String,
    layer: String,
    salience: f32,
    tags: Vec<String>,
    head: String,
    created: String,
    access: i64,
    glow: f32,
    retr: f32,
    valence: String,
    intensity: f32,
    agent: String,
    visibility: String,
    fx: f32,
    fy: f32,
    rim: bool,
    /// U6 rim-label honesty: a rim star that IS embedded is merely awaiting
    /// a layout recompute — saying "no embedding" there would be a lie.
    embedded: bool,
    sovereign: bool,
    superseded: bool,
    hue: u32,
}

/// The honest rim suffix for hover/card text ("" off the rim).
fn rim_note(rim: bool, embedded: bool) -> &'static str {
    match (rim, embedded) {
        (false, _) => "",
        (true, true) => " · rim (awaiting layout)",
        (true, false) => " · rim (no embedding)",
    }
}

fn node_status_suffix(sovereign: bool, superseded: bool) -> &'static str {
    match (sovereign, superseded) {
        (true, true) => " · ★ anchor:core · superseded",
        (true, false) => " · ★ anchor:core",
        (false, true) => " · superseded",
        (false, false) => "",
    }
}

struct Field {
    nodes: Vec<NodeInfo>,
    index: HashMap<String, usize>,
    /// Kept edges as star-index pairs, for focus-mode highlighting.
    edges: Vec<(usize, usize)>,
    edge_cmds: String,
    meta_line: String,
}

/// Ripple animation state: the prepared trace + how far the wavefront is.
struct TraceState {
    prep: PreppedTrace,
    hop: u8,
    l5_badge: Option<String>,
}

#[derive(Default)]
struct Shared {
    field: Option<Field>,
    selected: Option<usize>,
    trace: Option<TraceState>,
    /// Bumped on refresh / new trace — stale animation tasks see it and stop.
    generation: u64,
}

type SharedRef = Arc<Mutex<Shared>>;

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() -> Result<()> {
    let api = Api::from_env()?;
    let ui = MainWindow::new().context("create window")?;
    let shared: SharedRef = Arc::new(Mutex::new(Shared::default()));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;

    ui.set_api_line(
        format!(
            "{}{}",
            api.base,
            api.agent
                .as_deref()
                .map(|a| format!(" · scope {a}"))
                .unwrap_or_default()
        )
        .into(),
    );

    // boot fetch (+ optional snapshot-mode boot query, web ?q= parity)
    let boot_query = std::env::var("LUCIDA_SNAPSHOT_QUERY")
        .ok()
        .filter(|q| !q.is_empty());
    if boot_query.is_some() {
        ui.set_lens(1);
    }
    rt.spawn({
        let weak = ui.as_weak();
        let api = api.clone();
        let shared = shared.clone();
        async move {
            refresh(&weak, &api, &shared).await;
            if let Some(q) = boot_query {
                run_trace(&weak, &api, &shared, q).await;
            }
        }
    });

    // Live SSE subscriber (`GET /events`): streams `hope_tick` and
    // `proactive_impulse` into Heartbeat / Quadrant / Dashboard lenses.
    rt.spawn({
        let weak = ui.as_weak();
        let api = api.clone();
        async move {
            sse_subscriber_loop(weak, api).await;
        }
    });

    ui.on_refresh({
        let weak = ui.as_weak();
        let api = api.clone();
        let shared = shared.clone();
        let handle = rt.handle().clone();
        move || {
            let (weak, api, shared) = (weak.clone(), api.clone(), shared.clone());
            handle.spawn(async move { refresh(&weak, &api, &shared).await });
        }
    });

    ui.on_refresh_telemetry({
        let weak = ui.as_weak();
        let api = api.clone();
        let handle = rt.handle().clone();
        move || {
            let (weak, api) = (weak.clone(), api.clone());
            handle.spawn(async move { refresh_telemetry(&weak, &api).await });
        }
    });

    ui.on_refresh_forks({
        let weak = ui.as_weak();
        let api = api.clone();
        let handle = rt.handle().clone();
        move || {
            let (weak, api) = (weak.clone(), api.clone());
            handle.spawn(async move { refresh_forks(&weak, &api).await });
        }
    });

    ui.on_adjudicate_fork({
        let weak = ui.as_weak();
        let api = api.clone();
        let handle = rt.handle().clone();
        move |branch_id, decision| {
            let branch_id = branch_id.trim().to_string();
            let decision = decision.trim().to_string();
            if branch_id.is_empty() || decision.is_empty() {
                return;
            }
            let (weak, api) = (weak.clone(), api.clone());
            handle.spawn(async move { adjudicate_fork(&weak, &api, branch_id, decision).await });
        }
    });

    ui.on_run_trace({
        let weak = ui.as_weak();
        let api = api.clone();
        let shared = shared.clone();
        let handle = rt.handle().clone();
        move |query| {
            let q = query.trim().to_string();
            if q.is_empty() {
                return;
            }
            let (weak, api, shared) = (weak.clone(), api.clone(), shared.clone());
            handle.spawn(async move { run_trace(&weak, &api, &shared, q).await });
        }
    });

    // Hover: ring + tooltip only — nothing opens (the U0 interaction rule).
    ui.on_hover_probe({
        let weak = ui.as_weak();
        let shared = shared.clone();
        move |fx, fy, tol| {
            let Some(ui) = weak.upgrade() else { return };
            let s = shared.lock().unwrap_or_else(|e| e.into_inner());
            let found = s
                .field
                .as_ref()
                .and_then(|f| hit_test(f, fx, fy, tol).and_then(|i| f.nodes.get(i)));
            match found {
                Some(n) => {
                    ui.set_hover_fx(n.fx);
                    ui.set_hover_fy(n.fy);
                    ui.set_hover_hue(color(if n.sovereign { 0xf2c14e } else { n.hue }, 0xff));
                    ui.set_hover_text(
                        format!(
                            "{} · {}{}{}",
                            trim_chars(&n.head, 64),
                            n.mtype,
                            rim_note(n.rim, n.embedded),
                            node_status_suffix(n.sovereign, n.superseded),
                        )
                        .into(),
                    );
                    ui.set_hover_visible(true);
                }
                None => ui.set_hover_visible(false),
            }
        }
    });

    // Click: select (pinned card) or dismiss on empty sky.
    ui.on_click_probe({
        let weak = ui.as_weak();
        let shared = shared.clone();
        let api = api.clone();
        let handle = rt.handle().clone();
        move |fx, fy, tol| {
            let hit = {
                let s = shared.lock().unwrap_or_else(|e| e.into_inner());
                s.field.as_ref().and_then(|f| hit_test(f, fx, fy, tol))
            };
            match hit {
                Some(i) => select(&weak, &api, &shared, &handle, i),
                None => dismiss(&weak, &shared),
            }
        }
    });

    ui.on_result_clicked({
        let weak = ui.as_weak();
        let shared = shared.clone();
        let api = api.clone();
        let handle = rt.handle().clone();
        move |id| {
            let idx = {
                let s = shared.lock().unwrap_or_else(|e| e.into_inner());
                s.field
                    .as_ref()
                    .and_then(|f| f.index.get(id.as_str()).copied())
            };
            match idx {
                Some(i) => {
                    if let Some(ui) = weak.upgrade() {
                        // fly to the star (M-17: bounds-checked in case a refresh shrunk the field)
                        let s = shared.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(n) = s.field.as_ref().and_then(|f| f.nodes.get(i)) {
                            ui.set_view_cx(n.fx);
                            ui.set_view_cy(n.fy);
                            if ui.get_zoom() < 3.0 {
                                ui.set_zoom(3.0);
                            }
                        }
                    }
                    select(&weak, &api, &shared, &handle, i);
                }
                None => {
                    if let Some(ui) = weak.upgrade() {
                        ui.set_status_line(
                            "that memory is outside the capped field — raise LUCIDA_STARS".into(),
                        );
                    }
                }
            }
        }
    });

    ui.on_dismiss({
        let weak = ui.as_weak();
        let shared = shared.clone();
        move || dismiss(&weak, &shared)
    });

    ui.on_clear_trace({
        let weak = ui.as_weak();
        let shared = shared.clone();
        move || clear_trace(&weak, &shared)
    });

    // LUCIDA_SNAPSHOT: write a PNG after a delay and exit — the headless
    // self-verification hook (`M-17`: exits non-zero if snapshot capture or write fails).
    let _snap_timer = slint::Timer::default();
    if let Ok(path) = std::env::var("LUCIDA_SNAPSHOT") {
        let ms: u64 = std::env::var("LUCIDA_SNAPSHOT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2500);
        let weak = ui.as_weak();
        _snap_timer.start(
            slint::TimerMode::SingleShot,
            Duration::from_millis(ms),
            move || {
                let mut ok = false;
                if let Some(ui) = weak.upgrade() {
                    match ui.window().take_snapshot() {
                        Ok(buf) => {
                            let (w, h) = (buf.width(), buf.height());
                            if let Err(e) = image::save_buffer(
                                &path,
                                buf.as_bytes(),
                                w,
                                h,
                                image::ExtendedColorType::Rgba8,
                            ) {
                                eprintln!("snapshot save failed: {e}");
                            } else {
                                eprintln!("snapshot written: {path}");
                                ok = true;
                            }
                        }
                        Err(e) => eprintln!("take_snapshot failed: {e}"),
                    }
                }
                if !ok {
                    std::process::exit(1);
                }
                let _ = slint::quit_event_loop();
            },
        );
    }

    ui.run()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// flows
// ---------------------------------------------------------------------------

async fn refresh(weak: &Weak<MainWindow>, api: &Api, shared: &SharedRef) {
    // M-17: claim generation BEFORE awaiting network I/O so an older slow refresh
    // cannot overwrite a newer refresh or trace started while this request was in flight.
    let my_gen = {
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        s.generation += 1;
        s.generation
    };
    set_status(weak, "fetching…", None);
    let fetched = tokio::try_join!(
        api.get("/meta"),
        api.get("/stats"),
        api.get_scoped("/graph/export?cap=8000"),
        api.get("/graph/layout"),
    );
    let (meta, stats, export, layout) = match fetched {
        Ok(v) => v,
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("401") {
                set_status(
                    weak,
                    "unauthorized (401) — set CEREBRO_API_TOKEN or AGENTD_TOKEN",
                    Some(false),
                );
            } else {
                set_status(
                    weak,
                    &format!("cerebro-api unreachable: {msg}"),
                    Some(false),
                );
            }
            return;
        }
    };
    let field = build_field(&export, &layout, api.agent.as_deref());

    // dashboard lines
    let db_line = format!(
        "{} · v{}",
        meta["db_path"].as_str().unwrap_or("unknown"),
        meta["version"].as_str().unwrap_or("?")
    );
    let totals_line = format!(
        "{} memories · {} links · {} in trash",
        stats["total_memories"].as_i64().unwrap_or(0),
        stats["total_links"].as_i64().unwrap_or(0),
        stats["deleted_memories"].as_i64().unwrap_or(0),
    );
    let mut by_type: Vec<(String, i64)> = stats["by_type"]
        .as_object()
        .map(|m| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.as_i64().unwrap_or(0)))
                .collect()
        })
        .unwrap_or_default();
    by_type.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
    let type_stats: Vec<TypeStat> = by_type
        .iter()
        .map(|(t, c)| TypeStat {
            name: t.clone().into(),
            count: c.to_string().into(),
            hue: color(logic::type_color(t), 0xff),
        })
        .collect();

    {
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        if s.generation != my_gen {
            return;
        }
        s.field = Some(field);
        s.selected = None;
        s.trace = None;
    }

    let stars = star_items(shared);
    let (edge_cmds, meta_line) = {
        let s = shared.lock().unwrap_or_else(|e| e.into_inner());
        let Some(f) = s.field.as_ref() else { return };
        (f.edge_cmds.clone(), f.meta_line.clone())
    };
    let stamp = chrono::Local::now().format("%H:%M:%S");
    let status = format!("refreshed {stamp}");
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_stars(ModelRc::from(std::rc::Rc::new(VecModel::from(stars))));
        ui.set_edge_cmds(edge_cmds.into());
        ui.set_focus_cmds("".into());
        ui.set_trace_done_cmds("".into());
        ui.set_trace_active_cmds("".into());
        ui.set_trace_l5_badge("".into());
        ui.set_trace_l5_active(false);
        ui.set_meta_line(meta_line.into());
        ui.set_db_line(db_line.into());
        ui.set_totals_line(totals_line.into());
        ui.set_type_stats(ModelRc::from(std::rc::Rc::new(VecModel::from(type_stats))));
        ui.set_results(ModelRc::from(std::rc::Rc::new(VecModel::from(Vec::<
            ResultItem,
        >::new(
        )))));
        ui.set_trace_meta("".into());
        ui.set_sel_visible(false);
        ui.set_hover_visible(false);
        ui.set_connected(true);
        ui.set_status_line(status.into());
    });

    // Concurrently refresh Wave 3 Digital Life lenses (graceful if endpoints are absent).
    tokio::join!(refresh_telemetry(weak, api), refresh_forks(weak, api),);
}

async fn refresh_telemetry(weak: &Weak<MainWindow>, api: &Api) {
    let Ok(raw) = api.get("/hope/telemetry").await else {
        return;
    };
    let t = logic::parse_hope_telemetry(&raw);
    let ratio = logic::energy_ratio(t.fast_matrix.energy_norm, t.fast_matrix.max_norm);
    let energy_label =
        logic::format_energy_gauge(t.fast_matrix.energy_norm, t.fast_matrix.max_norm);
    let alpha_label = format!("{:.3}", t.fast_matrix.alpha);
    let steps_label = t.fast_matrix.step_count.to_string();
    let last_sleep = t
        .clock
        .last_sleep_at
        .clone()
        .unwrap_or_else(|| "never".to_string());

    let mode_rgb = match t.hope_mode.to_lowercase().as_str() {
        "online" | "active" => 0x3aa76c,
        "shadow" => 0xf2c14e,
        "passive" | "off" => 0x8fa0b8,
        _ => 0x3a7de0,
    };

    let impulses = to_impulse_items(&t.proactive_impulses);
    let impulses_count = format!("{} proactive impulses", impulses.len());

    let q_points: Vec<QuadrantDot> = t
        .quadrants
        .recent_points
        .iter()
        .map(|p| QuadrantDot {
            nx: p.novelty,
            ny: p.pe,
            hue: color(logic::quadrant_color(&p.quadrant), 0xff),
        })
        .collect();
    let q_recent_summary = match t.quadrants.recent_points.last() {
        Some(last) => format!(
            "{} pts · latest: {}",
            q_points.len(),
            logic::quadrant_label(&last.quadrant)
        ),
        None => "0 recent points".to_string(),
    };

    let l5_summary = logic::format_l5_gate_summary(&t.l5);
    let l5_block_ratio = if t.l5.total_checks == 0 {
        0.0
    } else {
        (t.l5.blocked as f32 / t.l5.total_checks as f32).clamp(0.0, 1.0)
    };

    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_embed_profile_badge(t.active_embed_profile_id.into());
        ui.set_hope_mode_badge(t.hope_mode.into());
        ui.set_hope_mode_hue(color(mode_rgb, 0xff));

        ui.set_clock_step(t.clock.step.to_string().into());
        ui.set_clock_fast(t.clock.fast_updates.to_string().into());
        ui.set_clock_mid(t.clock.mid_updates.to_string().into());
        ui.set_clock_slow(t.clock.slow_updates.to_string().into());
        ui.set_clock_last_sleep(last_sleep.into());

        ui.set_fm_energy_label(energy_label.into());
        ui.set_fm_energy_ratio(ratio);
        ui.set_fm_alpha_label(alpha_label.into());
        ui.set_fm_steps_label(steps_label.into());
        ui.set_impulses(ModelRc::from(std::rc::Rc::new(VecModel::from(impulses))));
        ui.set_impulses_count(impulses_count.into());

        ui.set_q_topic_shift(t.quadrants.topic_shift.to_string().into());
        ui.set_q_novel_consistent(t.quadrants.novel_consistent.to_string().into());
        ui.set_q_familiar_surprise(t.quadrants.familiar_surprise.to_string().into());
        ui.set_q_redundant(t.quadrants.redundant.to_string().into());
        ui.set_q_recent_summary(q_recent_summary.into());
        ui.set_quadrant_points(ModelRc::from(std::rc::Rc::new(VecModel::from(q_points))));

        ui.set_l5_basal_floor(format!("{:.2}", t.l5.basal_floor).into());
        ui.set_l5_total_checks(t.l5.total_checks.to_string().into());
        ui.set_l5_bursts(t.l5.bursts.to_string().into());
        ui.set_l5_blocked(t.l5.blocked.to_string().into());
        ui.set_l5_summary(l5_summary.into());
        ui.set_l5_block_ratio(l5_block_ratio);
    });
}

fn to_impulse_items(views: &[logic::ProactiveImpulseView]) -> Vec<ImpulseItem> {
    views
        .iter()
        .map(|imp| {
            let hue_rgb = if imp.priority >= 0.75 {
                0xe07a3a
            } else if imp.priority >= 0.45 {
                0xf2c14e
            } else {
                0x3a7de0
            };
            let meta = match &imp.memory_id {
                Some(mid) => format!("mem: {mid} · {}", imp.created_at),
                None => imp.created_at.clone(),
            };
            ImpulseItem {
                id: imp.id.clone().into(),
                kind: imp.kind.clone().into(),
                title: imp.title.clone().into(),
                detail: imp.detail.clone().into(),
                meta: meta.into(),
                priority_label: format!("P {:.2}", imp.priority).into(),
                hue: color(hue_rgb, 0xff),
            }
        })
        .collect()
}

/// Long-lived background SSE subscriber for `GET /events`.
/// Streams `hope_tick` and `proactive_impulse` frames into Slint via
/// `Weak::upgrade_in_event_loop` with exponential reconnect backoff (1s..30s).
async fn sse_subscriber_loop(weak: Weak<MainWindow>, api: Api) {
    let mut backoff = Duration::from_secs(1);
    let max_backoff = Duration::from_secs(30);

    loop {
        match api.sse_req("/events").send().await {
            Ok(mut resp) if resp.status().is_success() => {
                backoff = Duration::from_secs(1);
                let mut parser = logic::SseFrameParser::default();
                loop {
                    let next_chunk =
                        tokio::time::timeout(Duration::from_secs(45), resp.chunk()).await;
                    match next_chunk {
                        Ok(Ok(Some(bytes))) => {
                            for (event, data) in parser.push_bytes(&bytes) {
                                if !dispatch_sse_event(&weak, &event, &data) {
                                    // Slint event loop has terminated.
                                    return;
                                }
                            }
                        }
                        Ok(Ok(None)) | Ok(Err(_)) | Err(_) => {
                            // Stream closed, read error, or keep-alive stall — reconnect.
                            break;
                        }
                    }
                }
            }
            Ok(_) | Err(_) => {}
        }

        // Check whether the UI event loop is still alive before sleeping & reconnecting.
        if weak.upgrade_in_event_loop(|_| {}).is_err() {
            return;
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(max_backoff);
    }
}

/// Dispatch one parsed SSE frame into Slint lenses. Returns `false` if the UI
/// event loop has shut down.
fn dispatch_sse_event(weak: &Weak<MainWindow>, event: &str, data: &str) -> bool {
    match event {
        "hope_tick" => {
            let Ok(val) = serde_json::from_str::<Value>(data) else {
                return true;
            };
            let Some(tick) = logic::parse_hope_tick_sse(&val) else {
                return true;
            };
            let ratio = logic::energy_ratio(tick.energy_norm, tick.max_norm);
            let energy_label = logic::format_energy_gauge(tick.energy_norm, tick.max_norm);
            let alpha_label = format!("{:.3}", tick.alpha);
            weak.upgrade_in_event_loop(move |ui| {
                ui.set_connected(true);
                ui.set_clock_step(tick.step.to_string().into());
                ui.set_fm_energy_label(energy_label.into());
                ui.set_fm_energy_ratio(ratio);
                ui.set_fm_alpha_label(alpha_label.into());
                ui.set_l5_bursts(tick.l5_bursts.to_string().into());
                ui.set_l5_blocked(tick.l5_blocked.to_string().into());
                ui.set_q_topic_shift(tick.topic_shift.to_string().into());
                ui.set_q_novel_consistent(tick.novel_consistent.to_string().into());
                ui.set_q_familiar_surprise(tick.familiar_surprise.to_string().into());
                ui.set_q_redundant(tick.redundant.to_string().into());
            })
            .is_ok()
        }
        "proactive_impulse" => {
            let Ok(val) = serde_json::from_str::<Value>(data) else {
                return true;
            };
            let parsed = logic::parse_proactive_impulses_sse(&val);
            if parsed.is_empty() {
                return true;
            }
            let items = to_impulse_items(&parsed);
            let count_label = format!("{} proactive impulses", items.len());
            weak.upgrade_in_event_loop(move |ui| {
                ui.set_connected(true);
                ui.set_impulses(ModelRc::from(std::rc::Rc::new(VecModel::from(items))));
                ui.set_impulses_count(count_label.into());
            })
            .is_ok()
        }
        _ => true,
    }
}

async fn refresh_forks(weak: &Weak<MainWindow>, api: &Api) {
    let Ok(raw) = api.get("/jepa/forks").await else {
        return;
    };
    let parsed = logic::parse_fork_branches(&raw);
    let pending = parsed.iter().filter(|f| f.can_adjudicate).count();
    let summary = format!("{} total · {} pending HITL", parsed.len(), pending);
    let items: Vec<ForkItem> = parsed
        .into_iter()
        .map(|f| ForkItem {
            branch_id: f.branch_id.into(),
            parent_id: f.parent_memory_id.into(),
            condition_label: f.condition_label.into(),
            ev_label: format!("EV: {:.3}", f.expected_value_score).into(),
            status_hue: color(logic::fork_status_color(&f.status), 0xff),
            status: f.status.into(),
            ttl_label: logic::format_ttl_remaining(f.ttl_remaining_secs).into(),
            can_adjudicate: f.can_adjudicate,
        })
        .collect();

    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_forks(ModelRc::from(std::rc::Rc::new(VecModel::from(items))));
        ui.set_forks_summary(summary.into());
    });
}

async fn adjudicate_fork(weak: &Weak<MainWindow>, api: &Api, branch_id: String, decision: String) {
    set_status(
        weak,
        &format!("adjudicating {branch_id} → {decision}…"),
        None,
    );
    let body = json!({
        "branch_id": branch_id,
        "decision": decision,
    });
    match api.post("/hitl/adjudicate", body).await {
        Ok(resp) => {
            let new_status = resp["status"].as_str().unwrap_or(&decision);
            set_status(weak, &format!("HITL {branch_id}: {new_status}"), None);
            tokio::join!(refresh_forks(weak, api), refresh_telemetry(weak, api));
        }
        Err(e) => {
            set_status(weak, &format!("HITL adjudicate failed: {e}"), None);
        }
    }
}

/// The wire → field flattening: placement (web-parity math), brightest-N
/// ranking, strongest-N edges, the honest meta line.
fn build_field(export: &Value, layout: &Value, agent: Option<&str>) -> Field {
    let star_cap = env_cap("LUCIDA_STARS", 400, 50, 2000);
    let edge_cap = env_cap("LUCIDA_EDGES", 900, 100, 5000);
    let coords = layout["coords"].as_object();
    let empty = vec![];
    let wire_nodes = export["nodes"].as_array().unwrap_or(&empty);

    let channels: Vec<(f32, f32)> = wire_nodes
        .iter()
        .map(|n| (f32_of(&n["activation"]), f32_of(&n["salience"])))
        .collect();
    let kept = logic::pick_stars(&channels, star_cap);

    let mut nodes = Vec::with_capacity(kept.len());
    let mut index = HashMap::with_capacity(kept.len());
    let mut rim_count = 0usize;
    for &wi in &kept {
        let n = &wire_nodes[wi];
        let id = n["id"].as_str().unwrap_or_default().to_string();
        let coord = coords
            .and_then(|c| c.get(&id))
            .and_then(|v| v.as_array())
            .and_then(|a| Some((a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32)));
        let (fx, fy, rim) = logic::field_pos(coord, &id);
        rim_count += rim as usize;
        let mtype = n["memory_type"].as_str().unwrap_or("?").to_string();
        let tags: Vec<String> = n["tags"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|t| t.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let sovereign = logic::is_sovereign_node(&tags);
        let superseded = logic::is_superseded_node(n, &tags);
        index.insert(id.clone(), nodes.len());
        nodes.push(NodeInfo {
            hue: logic::type_color(&mtype),
            mtype,
            layer: n["layer"].as_str().unwrap_or("?").to_string(),
            salience: f32_of(&n["salience"]),
            tags,
            head: n["content_head"].as_str().unwrap_or_default().to_string(),
            created: n["created_at"].as_str().unwrap_or_default().to_string(),
            access: n["access_count"].as_i64().unwrap_or(0),
            glow: f32_of(&n["activation"]),
            retr: f32_of(&n["retrievability"]),
            valence: n["valence"].as_str().unwrap_or("neutral").to_string(),
            intensity: f32_of(&n["intensity"]),
            agent: n["agent_id"].as_str().unwrap_or("—").to_string(),
            visibility: n["visibility"].as_str().unwrap_or("?").to_string(),
            fx,
            fy,
            rim,
            embedded: n["embedded"].as_bool().unwrap_or(false),
            sovereign,
            superseded,
            id,
        });
    }

    let wire_edges = export["edges"].as_array().unwrap_or(&empty);
    let candidate: Vec<(usize, usize, f32)> = wire_edges
        .iter()
        .filter_map(|e| {
            let a = *index.get(e["source"].as_str()?)?;
            let b = *index.get(e["target"].as_str()?)?;
            Some((a, b, f32_of(&e["effective_weight"])))
        })
        .collect();
    let eff: Vec<f32> = candidate.iter().map(|c| c.2).collect();
    let edges: Vec<(usize, usize)> = logic::pick_edges(&eff, edge_cap)
        .into_iter()
        .map(|i| (candidate[i].0, candidate[i].1))
        .collect();
    let edge_cmds = logic::path_commands(edges.iter().map(|&(a, b)| {
        let (ax, ay) = (nodes[a].fx, nodes[a].fy);
        let (bx, by) = (nodes[b].fx, nodes[b].fy);
        (ax, ay, bx, by)
    }));

    let meta_line = format!(
        "{} of {} stars · {} on rim · {} of {} links{}{}",
        nodes.len(),
        wire_nodes.len(),
        rim_count,
        edges.len(),
        wire_edges.len(),
        agent.map(|a| format!(" · scope {a}")).unwrap_or_default(),
        if export["truncated"].as_bool().unwrap_or(false) {
            " · export truncated"
        } else {
            ""
        },
    );

    Field {
        nodes,
        index,
        edges,
        edge_cmds,
        meta_line,
    }
}

async fn run_trace(weak: &Weak<MainWindow>, api: &Api, shared: &SharedRef, query: String) {
    let my_gen = {
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        s.generation += 1;
        s.generation
    };
    set_busy(weak, true);
    set_status(
        weak,
        "recalling (reinforces — watching a thought is thinking it)…",
        None,
    );
    let mut body = json!({ "query": query, "top_k": 12 });
    if let Some(a) = &api.agent {
        body["agent_id"] = json!(a);
    }
    let resp = match api.post("/recall/trace", body).await {
        Ok(v) => v,
        Err(e) => {
            set_busy(weak, false);
            set_status(weak, &format!("recall failed: {e}"), None);
            return;
        }
    };
    set_busy(weak, false);

    // wire → prepared trace, against the capped field
    let (prep, results) = {
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        if s.generation != my_gen {
            return;
        }
        let Some(f) = s.field.as_ref() else { return };
        let seeds = pairs_of(&resp["trace"]["seeds"]);
        let activated = pairs_of(&resp["trace"]["activated"]);
        let events: Vec<(u8, String, String, f32)> = resp["trace"]["events"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|e| {
                        (
                            e["hop"].as_u64().unwrap_or(0) as u8,
                            e["source"].as_str().unwrap_or_default().to_string(),
                            e["target"].as_str().unwrap_or_default().to_string(),
                            f32_of(&e["amount"]),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let pos: Vec<(f32, f32)> = f.nodes.iter().map(|n| (n.fx, n.fy)).collect();
        let prep = logic::prep_trace(&seeds, &events, &activated, &f.index, &pos);
        let l5_badge = logic::parse_trace_l5_status(&resp["trace"]);

        let results: Vec<(String, String, String, u32)> = resp["results"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .enumerate()
                    .map(|(i, r)| {
                        (
                            r["id"].as_str().unwrap_or_default().to_string(),
                            format!("{}.", i + 1),
                            format!(
                                "{:.2}|{}",
                                f32_of(&r["score"]),
                                trim_chars(r["content_head"].as_str().unwrap_or_default(), 90)
                            ),
                            logic::type_color(r["memory_type"].as_str().unwrap_or("?")),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();

        s.selected = None;
        s.trace = Some(TraceState {
            prep: prep.clone(),
            hop: 0,
            l5_badge,
        });
        (prep, results)
    };

    // hop 0: seeds ignite
    push_trace_frame(weak, shared, &results, false);
    let max_hop = prep.max_hop;
    for hop in 1..=max_hop {
        tokio::time::sleep(Duration::from_millis(HOP_MS)).await;
        {
            let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
            if s.generation != my_gen {
                return; // superseded by a newer trace / refresh
            }
            if let Some(t) = s.trace.as_mut() {
                t.hop = hop;
            }
        }
        push_trace_frame(weak, shared, &results, hop == max_hop);
    }
    if max_hop == 0 {
        // no walks survived — crystallize immediately, honestly
        push_trace_frame(weak, shared, &results, true);
    }
    set_status(weak, "trace complete — click a result to fly to it", None);
}

/// Ship one animation frame: star boosts up to the current hop, done/active
/// edge layers, ranked results (lit when the constellation crystallizes).
fn push_trace_frame(
    weak: &Weak<MainWindow>,
    shared: &SharedRef,
    results: &[(String, String, String, u32)],
    done: bool,
) {
    let stars = star_items(shared);
    let (done_cmds, active_cmds, meta, l5_badge) = {
        let s = shared.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = s.trace.as_ref() else { return };
        let hop = t.hop as usize;
        // done layer = fully fired hops; the current hop rides the bright
        // active layer until the animation crystallizes.
        let upto = if done { hop } else { hop.saturating_sub(1) };
        let done_cmds = t.prep.hop_cmds[..upto.min(t.prep.hop_cmds.len())].concat();
        let active_cmds = if !done && hop >= 1 {
            t.prep.hop_cmds.get(hop - 1).cloned().unwrap_or_default()
        } else {
            String::new()
        };
        let meta = if done {
            format!(
                "{} walks ({} shown) · {} activated · reinforced",
                t.prep.walks_total, t.prep.walks_shown, t.prep.activated_total
            )
        } else {
            format!(
                "hop {} / {} · {} walks",
                t.hop, t.prep.max_hop, t.prep.walks_total
            )
        };
        (done_cmds, active_cmds, meta, t.l5_badge.clone())
    };
    let rows: Vec<ResultItem> = results
        .iter()
        .map(|(id, rank, packed, hue)| {
            let (score, head) = packed.split_once('|').unwrap_or(("", packed));
            ResultItem {
                id: id.clone().into(),
                rank: rank.clone().into(),
                score: score.to_string().into(),
                head: head.to_string().into(),
                hue: color(*hue, 0xff),
                lit: done,
            }
        })
        .collect();
    let l5_active = l5_badge.is_some();
    let l5_text = l5_badge.unwrap_or_default();
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_stars(ModelRc::from(std::rc::Rc::new(VecModel::from(stars))));
        ui.set_trace_done_cmds(done_cmds.into());
        ui.set_trace_active_cmds(active_cmds.into());
        ui.set_trace_meta(meta.into());
        ui.set_trace_l5_badge(l5_text.into());
        ui.set_trace_l5_active(l5_active);
        ui.set_results(ModelRc::from(std::rc::Rc::new(VecModel::from(rows))));
    });
}

fn select(
    weak: &Weak<MainWindow>,
    api: &Api,
    shared: &SharedRef,
    handle: &tokio::runtime::Handle,
    i: usize,
) {
    let Some((focus_cmds, id, card)) = ({
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        let f = s.field.as_ref();
        match f.and_then(|field| field.nodes.get(i).map(|n| (field, n))) {
            Some((f, n)) => {
                let focus = logic::path_commands(
                    f.edges
                        .iter()
                        .filter(|&&(a, b)| a == i || b == i)
                        .filter_map(|&(a, b)| {
                            let na = f.nodes.get(a)?;
                            let nb = f.nodes.get(b)?;
                            Some((na.fx, na.fy, nb.fx, nb.fy))
                        }),
                );
                let out = (focus, n.id.clone(), card_props(n));
                s.selected = Some(i);
                Some(out)
            }
            None => None,
        }
    }) else {
        return;
    };
    let stars = star_items(shared);
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_stars(ModelRc::from(std::rc::Rc::new(VecModel::from(stars))));
        ui.set_focus_cmds(focus_cmds.into());
        apply_card(&ui, card);
    });

    // H-16: use `get_scoped` so `Private` memories load under `LUCIDA_AGENT`.
    let (weak, api, shared) = (weak.clone(), api.clone(), shared.clone());
    handle.spawn(async move {
        let Ok(v) = api.get_scoped(&format!("/memory/{id}")).await else {
            return;
        };
        let still = {
            let s = shared.lock().unwrap_or_else(|e| e.into_inner());
            s.selected
                .and_then(|idx| s.field.as_ref()?.nodes.get(idx).map(|n| n.id == id))
                .unwrap_or(false)
        };
        if still && let Some(content) = v["content"].as_str() {
            let content = content.to_string();
            let _ = weak.upgrade_in_event_loop(move |ui| ui.set_sel_content(content.into()));
        }
    });
}

fn clear_trace(weak: &Weak<MainWindow>, shared: &SharedRef) {
    {
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        if s.trace.is_none() {
            return;
        }
        s.generation += 1;
        s.trace = None;
    }
    let stars = star_items(shared);
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_stars(ModelRc::from(std::rc::Rc::new(VecModel::from(stars))));
        ui.set_trace_done_cmds("".into());
        ui.set_trace_active_cmds("".into());
        ui.set_trace_meta("".into());
        ui.set_trace_l5_badge("".into());
        ui.set_trace_l5_active(false);
        ui.set_results(ModelRc::from(std::rc::Rc::new(VecModel::from(Vec::<
            ResultItem,
        >::new(
        )))));
    });
}

fn dismiss(weak: &Weak<MainWindow>, shared: &SharedRef) {
    {
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        if s.selected.is_none() {
            return;
        }
        s.selected = None;
    }
    let stars = star_items(shared);
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_stars(ModelRc::from(std::rc::Rc::new(VecModel::from(stars))));
        ui.set_focus_cmds("".into());
        ui.set_sel_visible(false);
    });
}

// ---------------------------------------------------------------------------
// flattening helpers
// ---------------------------------------------------------------------------

/// Build the star model from field + selection + trace state. Trace dimming
/// (non-participants recede) takes precedence over focus dimming.
fn star_items(shared: &SharedRef) -> Vec<StarItem> {
    let s = shared.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = s.field.as_ref() else {
        return vec![];
    };
    let neighbors: Option<std::collections::HashSet<usize>> = s.selected.map(|sel| {
        f.edges
            .iter()
            .filter(|&&(a, b)| a == sel || b == sel)
            .flat_map(|&(a, b)| [a, b])
            .chain([sel])
            .collect()
    });
    f.nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let (boost, seed, trace_dim) = match s.trace.as_ref() {
                Some(t) => {
                    let lit = t.prep.ignite.get(&i).map(|&h| h <= t.hop).unwrap_or(false);
                    (
                        if lit {
                            t.prep.boost.get(&i).copied().unwrap_or(0.55)
                        } else {
                            0.0
                        },
                        lit && t.prep.ignite.get(&i) == Some(&0),
                        !lit,
                    )
                }
                None => (0.0, false, false),
            };
            let dimmed = if s.trace.is_some() {
                trace_dim
            } else {
                neighbors
                    .as_ref()
                    .map(|nb| !nb.contains(&i))
                    .unwrap_or(false)
            };
            // L-08: blend 0.2 * activation + 0.8 * retrievability to match ui-web star brightness.
            let act = (0.2 * n.glow + 0.8 * n.retr).clamp(0.06, 1.0);
            let halo_alpha = ((0.22 + 0.62 * act + 0.4 * boost).min(1.0) * 255.0) as u8;
            StarItem {
                fx: n.fx,
                fy: n.fy,
                size: 3.0 + n.salience * 4.0,
                core: color(n.hue, 0xff),
                halo: color(n.hue, halo_alpha),
                boost,
                seed,
                dimmed,
                sovereign: n.sovereign,
                superseded: n.superseded,
            }
        })
        .collect()
}

/// Card fields, flattened (full content arrives async from /memory/:id).
struct CardProps {
    fx: f32,
    fy: f32,
    hue: u32,
    mtype: String,
    id: String,
    content: String,
    tags: String,
    meta1: String,
    meta2: String,
    meta3: String,
}

fn card_props(n: &NodeInfo) -> CardProps {
    CardProps {
        fx: n.fx,
        fy: n.fy,
        hue: if n.sovereign { 0xf2c14e } else { n.hue },
        mtype: n.mtype.clone(),
        id: n.id.clone(),
        content: n.head.clone(),
        tags: n.tags.join(" · "),
        meta1: format!(
            "salience {:.2} · activation {:.2} · retrievability {:.2}",
            n.salience, n.glow, n.retr
        ),
        meta2: format!("{} · intensity {:.2} · {}", n.valence, n.intensity, n.layer),
        meta3: format!(
            "created {} · access {} · {} · {}{}{}",
            n.created.get(..10).unwrap_or(&n.created),
            n.access,
            n.agent,
            n.visibility,
            rim_note(n.rim, n.embedded),
            node_status_suffix(n.sovereign, n.superseded),
        ),
    }
}

fn apply_card(ui: &MainWindow, c: CardProps) {
    ui.set_sel_fx(c.fx);
    ui.set_sel_fy(c.fy);
    ui.set_sel_hue(color(c.hue, 0xff));
    ui.set_sel_type(c.mtype.into());
    ui.set_sel_id(c.id.into());
    ui.set_sel_content(c.content.into());
    ui.set_sel_tags(c.tags.into());
    ui.set_sel_meta1(c.meta1.into());
    ui.set_sel_meta2(c.meta2.into());
    ui.set_sel_meta3(c.meta3.into());
    ui.set_sel_visible(true);
    ui.set_hover_visible(false);
}

fn hit_test(f: &Field, fx: f32, fy: f32, tol: f32) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, n) in f.nodes.iter().enumerate() {
        let d2 = (n.fx - fx).powi(2) + (n.fy - fy).powi(2);
        if d2 <= tol * tol && best.map(|(_, bd)| d2 < bd).unwrap_or(true) {
            best = Some((i, d2));
        }
    }
    best.map(|(i, _)| i)
}

fn set_status(weak: &Weak<MainWindow>, msg: &str, connected: Option<bool>) {
    let msg = msg.to_string();
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_status_line(msg.into());
        if let Some(c) = connected {
            ui.set_connected(c);
        }
    });
}

fn set_busy(weak: &Weak<MainWindow>, busy: bool) {
    let _ = weak.upgrade_in_event_loop(move |ui| ui.set_busy(busy));
}

fn color(rgb: u32, alpha: u8) -> Color {
    Color::from_argb_u8(alpha, (rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
}

fn f32_of(v: &Value) -> f32 {
    v.as_f64().unwrap_or(0.0) as f32
}

/// [[id, value], …] wire pairs (RecallTrace seeds/activated).
fn pairs_of(v: &Value) -> Vec<(String, f32)> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|p| {
                    let arr = p.as_array()?;
                    Some((
                        arr.first()?.as_str()?.to_string(),
                        arr.get(1)?.as_f64()? as f32,
                    ))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn trim_chars(s: &str, max: usize) -> String {
    let mut out: String = s.chars().take(max).collect();
    if s.chars().count() > max {
        out.push('…');
    }
    out.replace('\n', " ")
}

fn env_cap(var: &str, default: usize, lo: usize, hi: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
        .clamp(lo, hi)
}
