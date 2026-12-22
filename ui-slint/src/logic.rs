#![forbid(unsafe_code)]

//! Pure field & observatory logic for the native mirror — placement, ranking,
//! Path command building, trace preparation, HOPE telemetry flattening, and
//! JEPA Fork/HITL parsing. Everything here is deterministic and unit-tested;
//! main.rs only orchestrates I/O and ships the results into Slint models.
//! The placement math is ported verbatim from ui-web/app.js so the two skies
//! match star-for-star.

use std::collections::HashMap;

use serde_json::Value;

/// ui-web's WORLD constant: layout coords in [-1,1] scale to ±850 field units.
pub const WORLD: f32 = 850.0;

/// FNV-1a hash mapped to [0,1) over UTF-16 code units (`H-16`) — exact parity
/// with ui-web's `idHash` (`s.charCodeAt(i)`), including non-ASCII suffixes like
/// `"{id}·"` (`U+00B7` = 1 UTF-16 code unit `0x00B7` vs 2 UTF-8 bytes).
pub fn id_hash(s: &str) -> f32 {
    let mut h: u32 = 2166136261;
    for cu in s.encode_utf16() {
        h ^= cu as u32;
        h = h.wrapping_mul(16777619);
    }
    h as f32 / 4294967296.0
}

/// Field position for one memory: cached PCA coord + deterministic jitter, or
/// the honest outer rim when un-embedded (never faked into the semantic map).
/// Returns (x, y, rim) in centered field units (web parity: y down, no flip).
pub fn field_pos(coord: Option<(f32, f32)>, id: &str) -> (f32, f32, bool) {
    let h = id_hash(id);
    match coord {
        Some((cx, cy)) => {
            let x = cx * WORLD + (h - 0.5) * 30.0;
            let y = cy * WORLD + (id_hash(&format!("{id}·")) - 0.5) * 30.0;
            (x, y, false)
        }
        None => {
            let ang = h * std::f32::consts::PI * 2.0;
            let r = WORLD * 1.35 + id_hash(&format!("{id}r")) * 120.0;
            (ang.cos() * r, ang.sin() * r * 0.72, true)
        }
    }
}

/// The simplified field keeps only the brightest stars: rank by live
/// activation (glow), tiebreak salience, both descending. Returns kept
/// indices in rank order, capped.
pub fn pick_stars(channels: &[(f32, f32)], cap: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..channels.len()).collect();
    idx.sort_by(|&a, &b| {
        let (ga, sa) = channels[a];
        let (gb, sb) = channels[b];
        gb.partial_cmp(&ga)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal))
    });
    idx.truncate(cap);
    idx
}

/// Rank edge indices by effective weight descending and cap — the native
/// stand-in for the web's zoom-dependent edge LOD.
pub fn pick_edges(effective: &[f32], cap: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..effective.len()).collect();
    idx.sort_by(|&a, &b| {
        effective[b]
            .partial_cmp(&effective[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(cap);
    idx
}

/// Batch line segments into one Slint Path command string in field
/// coordinates ("M x1 y1 L x2 y2 …"). Pan/zoom happens in the Path's
/// viewbox bindings, so this string is built once, not per frame.
pub fn path_commands<I: IntoIterator<Item = (f32, f32, f32, f32)>>(segs: I) -> String {
    let mut out = String::new();
    for (x1, y1, x2, y2) in segs {
        out.push_str(&format!("M {x1:.1} {y1:.1} L {x2:.1} {y2:.1} "));
    }
    out
}

/// One spread walk resolved to field indices, grouped by hop in `prep_trace`.
#[derive(Debug, Clone, PartialEq)]
pub struct PreppedTrace {
    /// Highest hop number present (0 = seeds only, no walks survived).
    pub max_hop: u8,
    /// Per-hop Path commands, index 0 = hop 1 (seeds are stars, not edges).
    pub hop_cmds: Vec<String>,
    /// star index → hop at which it first ignites (0 = seed).
    pub ignite: HashMap<usize, u8>,
    /// star index → post-spread activation normalized to [0,1].
    pub boost: HashMap<usize, f32>,
    /// Seed star indices with raw similarity, for the seed ring.
    pub seeds: Vec<(usize, f32)>,
    /// Honest totals: every recorded walk vs the ones the capped field can show.
    pub walks_total: usize,
    pub walks_shown: usize,
    pub activated_total: usize,
}

/// Flatten a wire trace into what the ripple animation needs. Events whose
/// endpoints fall outside the capped field are dropped from the drawing but
/// kept in the honest totals (the web lens does the same against its export
/// cap). `pos` gives field coords per star index.
pub fn prep_trace(
    seeds: &[(String, f32)],
    events: &[(u8, String, String, f32)],
    activated: &[(String, f32)],
    index: &HashMap<String, usize>,
    pos: &[(f32, f32)],
) -> PreppedTrace {
    let mut ignite: HashMap<usize, u8> = HashMap::new();
    let seed_idx: Vec<(usize, f32)> = seeds
        .iter()
        .filter_map(|(id, sim)| index.get(id).map(|&i| (i, *sim)))
        .collect();
    for (i, _) in &seed_idx {
        ignite.insert(*i, 0);
    }

    let max_hop = events.iter().map(|e| e.0).max().unwrap_or(0);
    let mut hop_segs: Vec<Vec<(f32, f32, f32, f32)>> = vec![Vec::new(); max_hop as usize];
    let mut walks_shown = 0usize;
    for (hop, src, dst, _amount) in events {
        let (Some(&a), Some(&b)) = (index.get(src), index.get(dst)) else {
            continue;
        };
        walks_shown += 1;
        let (ax, ay) = pos[a];
        let (bx, by) = pos[b];
        if *hop >= 1 {
            hop_segs[(*hop - 1) as usize].push((ax, ay, bx, by));
        }
        // First ignition wins — a star lit on hop 2 stays a hop-2 star even
        // if activation flows back through it later.
        ignite.entry(b).or_insert(*hop);
    }

    let max_act = activated
        .iter()
        .map(|(_, a)| *a)
        .fold(f32::MIN_POSITIVE, f32::max);
    let boost: HashMap<usize, f32> = activated
        .iter()
        .filter_map(|(id, a)| index.get(id).map(|&i| (i, (a / max_act).clamp(0.0, 1.0))))
        .collect();

    PreppedTrace {
        max_hop,
        hop_cmds: hop_segs.into_iter().map(path_commands).collect(),
        ignite,
        boost,
        seeds: seed_idx,
        walks_total: events.len(),
        walks_shown,
        activated_total: activated.len(),
    }
}

/// Memory-type hue, transcribed from ui-web's TYPE_COLOR (the validated
/// categorical set). Fallback is the ink-2 grey.
pub fn type_color(memory_type: &str) -> u32 {
    match memory_type {
        "episodic" => 0xc07f28,
        "affective" => 0x2fa8a0,
        "semantic" => 0x3a7de0,
        "prospective" => 0x3aa76c,
        "procedural" => 0x8f6ee0,
        "schematic" => 0xcf5d96,
        _ => 0x8fa0b8,
    }
}

/// True if a node carries the sovereign `anchor:core` tag.
pub fn is_sovereign_node(tags: &[String]) -> bool {
    tags.iter().any(|t| t == "anchor:core")
}

/// True if a node is bi-temporally superseded (either via wire fields or tag).
pub fn is_superseded_node(node: &Value, tags: &[String]) -> bool {
    if node["superseded"].as_bool().unwrap_or(false) {
        return true;
    }
    if node["valid_to"]
        .as_str()
        .map(|s| !s.is_empty())
        .unwrap_or(false)
    {
        return true;
    }
    if node["superseded_by"]
        .as_str()
        .map(|s| !s.is_empty())
        .unwrap_or(false)
    {
        return true;
    }
    tags.iter()
        .any(|t| t == "superseded" || t.starts_with("superseded:"))
}

/// Extract L5 burst / 128d phantom-hop status from a `/recall/trace` payload
/// when present. Parses real `RecallTrace` fields (`apical_bursts`, `jepa_seeds`)
/// alongside legacy/fallback keys. Returns `None` when neither signal appears.
pub fn parse_trace_l5_status(trace: &Value) -> Option<String> {
    let mut bursts = trace["apical_bursts"]
        .as_array()
        .map(|a| a.len() as u64)
        .or_else(|| trace["apical_bursts"].as_u64())
        .or_else(|| trace["l5_bursts"].as_u64())
        .or_else(|| trace["l5"]["bursts"].as_u64())
        .unwrap_or(0);
    if trace["l5_burst"].as_bool().unwrap_or(false) && bursts == 0 {
        bursts = 1;
    }
    let blocked = trace["l5_blocked"]
        .as_u64()
        .or_else(|| trace["l5"]["blocked"].as_u64())
        .unwrap_or(0);
    let mut phantom_hops = trace["jepa_seeds"]
        .as_array()
        .map(|a| a.len() as u64)
        .or_else(|| trace["jepa_seeds"].as_u64())
        .or_else(|| trace["phantom_hop_count"].as_u64())
        .or_else(|| trace["phantom_hops"].as_u64())
        .or_else(|| trace["phantom_hops"].as_array().map(|a| a.len() as u64))
        .unwrap_or(0);

    if let Some(events) = trace["events"].as_array() {
        for ev in events {
            if ev["l5_burst"].as_bool().unwrap_or(false) {
                bursts = bursts.saturating_add(1);
            }
            let is_phantom = ev["phantom"].as_bool().unwrap_or(false)
                || ev["is_phantom"].as_bool().unwrap_or(false)
                || ev["hop_kind"]
                    .as_str()
                    .map(|k| k.contains("phantom") || k.contains("128d"))
                    .unwrap_or(false);
            if is_phantom {
                phantom_hops = phantom_hops.saturating_add(1);
            }
        }
    }

    let mut parts = Vec::new();
    if bursts > 0 {
        parts.push(format!("L5 burst ×{bursts}"));
    }
    if blocked > 0 {
        parts.push(format!("L5 blocked ×{blocked}"));
    }
    if phantom_hops > 0 {
        parts.push(format!("128d phantom-hop ×{phantom_hops}"));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" · "))
    }
}

// ---------------------------------------------------------------------------
// Wave 3 Digital Life Observatory models (HOPE telemetry + JEPA Forks / HITL)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClockTelemetry {
    pub step: u64,
    pub fast_updates: u64,
    pub mid_updates: u64,
    pub slow_updates: u64,
    pub last_sleep_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FastMatrixTelemetry {
    pub step_count: u64,
    pub energy_norm: f32,
    pub max_norm: f32,
    pub alpha: f32,
}

impl Default for FastMatrixTelemetry {
    fn default() -> Self {
        Self {
            step_count: 0,
            energy_norm: 0.0,
            max_norm: 10.0,
            alpha: 0.95,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuadrantPoint {
    pub novelty: f32,
    pub pe: f32,
    pub quadrant: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct QuadrantTelemetry {
    pub topic_shift: u64,
    pub novel_consistent: u64,
    pub familiar_surprise: u64,
    pub redundant: u64,
    pub recent_points: Vec<QuadrantPoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct L5Telemetry {
    pub basal_floor: f32,
    pub total_checks: u64,
    pub bursts: u64,
    pub blocked: u64,
}

impl Default for L5Telemetry {
    fn default() -> Self {
        Self {
            basal_floor: 0.15,
            total_checks: 0,
            bursts: 0,
            blocked: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProactiveImpulseView {
    pub id: String,
    pub kind: String,
    pub memory_id: Option<String>,
    pub title: String,
    pub detail: String,
    pub priority: f32,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HopeTelemetry {
    pub active_embed_profile_id: String,
    pub hope_mode: String,
    pub clock: ClockTelemetry,
    pub fast_matrix: FastMatrixTelemetry,
    pub quadrants: QuadrantTelemetry,
    pub l5: L5Telemetry,
    pub proactive_impulses: Vec<ProactiveImpulseView>,
}

/// Flatten `GET /hope/telemetry` JSON into a deterministic, panic-free struct.
pub fn parse_hope_telemetry(v: &Value) -> HopeTelemetry {
    let active_embed_profile_id = v["active_embed_profile_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();
    let hope_mode = v["hope_mode"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("passive")
        .to_string();

    let clk = &v["clock"];
    let clock = ClockTelemetry {
        step: clk["step"].as_u64().unwrap_or(0),
        fast_updates: clk["fast_updates"].as_u64().unwrap_or(0),
        mid_updates: clk["mid_updates"].as_u64().unwrap_or(0),
        slow_updates: clk["slow_updates"].as_u64().unwrap_or(0),
        last_sleep_at: clk["last_sleep_at"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(String::from),
    };

    let fm = &v["fast_matrix"];
    let fast_matrix = FastMatrixTelemetry {
        step_count: fm["step_count"].as_u64().unwrap_or(0),
        energy_norm: finite_f32(&fm["energy_norm"], 0.0).max(0.0),
        max_norm: finite_f32(&fm["max_norm"], 10.0).max(0.0),
        alpha: finite_f32(&fm["alpha"], 0.95).clamp(0.0, 1.0),
    };

    let q = &v["quadrants"];
    let recent_points: Vec<QuadrantPoint> = q["recent_points"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|p| QuadrantPoint {
                    novelty: finite_f32(&p["novelty"], 0.0).clamp(0.0, 1.0),
                    pe: finite_f32(&p["pe"], 0.0).clamp(0.0, 1.0),
                    quadrant: p["quadrant"].as_str().unwrap_or("redundant").to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    let quadrants = QuadrantTelemetry {
        topic_shift: q["topic_shift"].as_u64().unwrap_or(0),
        novel_consistent: q["novel_consistent"].as_u64().unwrap_or(0),
        familiar_surprise: q["familiar_surprise"].as_u64().unwrap_or(0),
        redundant: q["redundant"].as_u64().unwrap_or(0),
        recent_points,
    };

    let l5_json = &v["l5"];
    let l5 = L5Telemetry {
        basal_floor: finite_f32(&l5_json["basal_floor"], 0.15).clamp(0.0, 1.0),
        total_checks: l5_json["total_checks"].as_u64().unwrap_or(0),
        bursts: l5_json["bursts"].as_u64().unwrap_or(0),
        blocked: l5_json["blocked"].as_u64().unwrap_or(0),
    };

    let proactive_impulses: Vec<ProactiveImpulseView> = v["proactive_impulses"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|imp| ProactiveImpulseView {
                    id: imp["id"].as_str().unwrap_or_default().to_string(),
                    kind: imp["kind"].as_str().unwrap_or("impulse").to_string(),
                    memory_id: imp["memory_id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(String::from),
                    title: imp["title"].as_str().unwrap_or("(untitled)").to_string(),
                    detail: imp["detail"].as_str().unwrap_or_default().to_string(),
                    priority: finite_f32(&imp["priority"], 0.0).clamp(0.0, 1.0),
                    created_at: imp["created_at"].as_str().unwrap_or_default().to_string(),
                })
                .collect()
        })
        .unwrap_or_default();

    HopeTelemetry {
        active_embed_profile_id,
        hope_mode,
        clock,
        fast_matrix,
        quadrants,
        l5,
        proactive_impulses,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForkBranchView {
    pub branch_id: String,
    pub parent_memory_id: String,
    pub condition_label: String,
    pub expected_value_score: f32,
    pub status: String,
    pub created_at: String,
    pub ttl_expires_at: String,
    pub ttl_remaining_secs: i64,
    pub can_adjudicate: bool,
}

/// Flatten `GET /jepa/forks` JSON into a list of `ForkBranchView`.
pub fn parse_fork_branches(v: &Value) -> Vec<ForkBranchView> {
    let Some(arr) = v["forks"].as_array() else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| {
            let status = item["status"].as_str().unwrap_or("hypothesis").to_string();
            let ttl_remaining_secs = item["ttl_remaining_secs"].as_i64().unwrap_or(0);
            let can_adjudicate = status.eq_ignore_ascii_case("hypothesis");
            ForkBranchView {
                branch_id: item["branch_id"].as_str().unwrap_or_default().to_string(),
                parent_memory_id: item["parent_memory_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
                condition_label: item["condition_label"]
                    .as_str()
                    .unwrap_or("(unlabeled condition)")
                    .to_string(),
                expected_value_score: finite_f32(&item["expected_value_score"], 0.0),
                status,
                created_at: item["created_at"].as_str().unwrap_or_default().to_string(),
                ttl_expires_at: item["ttl_expires_at"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
                ttl_remaining_secs,
                can_adjudicate,
            }
        })
        .collect()
}

/// Safe `energy_norm / max_norm` ratio clamped to `[0.0, 1.0]`.
pub fn energy_ratio(energy_norm: f32, max_norm: f32) -> f32 {
    if !energy_norm.is_finite() || !max_norm.is_finite() || max_norm <= 0.0 {
        return 0.0;
    }
    (energy_norm / max_norm).clamp(0.0, 1.0)
}

/// Format `FastMatrix` energy gauge label (`energy_norm / max_norm (pct%)`).
pub fn format_energy_gauge(energy_norm: f32, max_norm: f32) -> String {
    let ratio = energy_ratio(energy_norm, max_norm);
    format!(
        "{:.2} / {:.2} ({:.0}%)",
        energy_norm.max(0.0),
        max_norm.max(0.0),
        ratio * 100.0
    )
}

/// Format TTL remaining seconds into a concise human-readable countdown.
pub fn format_ttl_remaining(secs: i64) -> String {
    if secs <= 0 {
        return "expired".to_string();
    }
    if secs < 60 {
        return format!("{secs}s left");
    }
    let mins = secs / 60;
    let rem_s = secs % 60;
    if mins < 60 {
        return format!("{mins}m {rem_s}s left");
    }
    let hours = mins / 60;
    let rem_m = mins % 60;
    if hours < 24 {
        return format!("{hours}h {rem_m}m left");
    }
    let days = hours / 24;
    let rem_h = hours % 24;
    format!("{days}d {rem_h}h left")
}

/// Color coding for the 4 Novelty × PE quadrants.
pub fn quadrant_color(quadrant: &str) -> u32 {
    match quadrant {
        "topic_shift" | "TopicShiftExplore" => 0xe07a3a,
        "novel_consistent" | "NovelConsistent" => 0x3aa76c,
        "familiar_surprise" | "FamiliarSurprise" => 0xcf5d96,
        "redundant" | "RedundantReinforce" => 0x3a7de0,
        _ => 0x8fa0b8,
    }
}

/// Human-readable label for a Novelty × PE quadrant key.
pub fn quadrant_label(quadrant: &str) -> &'static str {
    match quadrant {
        "topic_shift" | "TopicShiftExplore" => "Topic Shift",
        "novel_consistent" | "NovelConsistent" => "Novel Consistent",
        "familiar_surprise" | "FamiliarSurprise" => "Familiar Surprise",
        "redundant" | "RedundantReinforce" => "Redundant",
        _ => "Unknown",
    }
}

/// Color coding for `ForkBranch` status badges.
pub fn fork_status_color(status: &str) -> u32 {
    match status {
        "hypothesis" | "Hypothesis" => 0xf2c14e,
        "promoted" | "Promoted" => 0x3aa76c,
        "rejected_by_hitl" | "RejectedByHitl" => 0xe05252,
        "expired" | "Expired" => 0x5a6a82,
        _ => 0x8fa0b8,
    }
}

/// Format L5 anti-hallucination gate summary line.
pub fn format_l5_gate_summary(l5: &L5Telemetry) -> String {
    let block_pct = if l5.total_checks == 0 {
        0.0
    } else {
        (l5.blocked as f32 / l5.total_checks as f32 * 100.0).clamp(0.0, 100.0)
    };
    format!(
        "floor {:.2} · {} checks · {} bursts · {} blocked ({:.1}%)",
        l5.basal_floor, l5.total_checks, l5.bursts, l5.blocked, block_pct
    )
}

fn finite_f32(v: &Value, default: f32) -> f32 {
    match v.as_f64() {
        Some(x) if x.is_finite() => x as f32,
        _ => default,
    }
}

// ---------------------------------------------------------------------------
// Live SSE stream parsing (`GET /events`: `hope_tick`, `proactive_impulse`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct HopeTickEvent {
    pub step: u64,
    pub energy_norm: f32,
    pub max_norm: f32,
    pub alpha: f32,
    pub l5_bursts: u64,
    pub l5_blocked: u64,
    pub topic_shift: u64,
    pub novel_consistent: u64,
    pub familiar_surprise: u64,
    pub redundant: u64,
}

/// Parse an SSE `event: hope_tick` JSON payload emitted by `GET /events`.
pub fn parse_hope_tick_sse(v: &Value) -> Option<HopeTickEvent> {
    let step = v["step"].as_u64()?;
    let q = &v["quadrants"];
    Some(HopeTickEvent {
        step,
        energy_norm: finite_f32(&v["energy_norm"], 0.0).max(0.0),
        max_norm: finite_f32(&v["max_norm"], 10.0).max(0.0),
        alpha: finite_f32(&v["alpha"], 0.95).clamp(0.0, 1.0),
        l5_bursts: v["l5_bursts"].as_u64().unwrap_or(0),
        l5_blocked: v["l5_blocked"].as_u64().unwrap_or(0),
        topic_shift: q["topic_shift"].as_u64().unwrap_or(0),
        novel_consistent: q["novel_consistent"].as_u64().unwrap_or(0),
        familiar_surprise: q["familiar_surprise"].as_u64().unwrap_or(0),
        redundant: q["redundant"].as_u64().unwrap_or(0),
    })
}

/// Parse an SSE `event: proactive_impulse` JSON array payload emitted by `GET /events`.
pub fn parse_proactive_impulses_sse(v: &Value) -> Vec<ProactiveImpulseView> {
    let Some(arr) = v.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .map(|imp| ProactiveImpulseView {
            id: imp["id"].as_str().unwrap_or_default().to_string(),
            kind: imp["kind"].as_str().unwrap_or("impulse").to_string(),
            memory_id: imp["memory_id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(String::from),
            title: imp["title"].as_str().unwrap_or("(untitled)").to_string(),
            detail: imp["detail"].as_str().unwrap_or_default().to_string(),
            priority: finite_f32(&imp["priority"], 0.0).clamp(0.0, 1.0),
            created_at: imp["created_at"].as_str().unwrap_or_default().to_string(),
        })
        .collect()
}

/// Incremental SSE line/frame parser (UTF-8 chunk safe, panic-free).
#[derive(Default)]
pub struct SseFrameParser {
    buf: Vec<u8>,
    event: String,
    data: String,
}

impl SseFrameParser {
    /// Feed raw bytes from an HTTP chunk and return all completed `(event, data)` frames.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<(String, String)> {
        self.buf.extend_from_slice(chunk);
        let mut frames = Vec::new();
        while let Some(nl_pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut raw_line: Vec<u8> = self.buf.drain(..=nl_pos).collect();
            if raw_line.last() == Some(&b'\n') {
                raw_line.pop();
            }
            if raw_line.last() == Some(&b'\r') {
                raw_line.pop();
            }
            let line = String::from_utf8_lossy(&raw_line);
            if line.is_empty() {
                if !self.data.is_empty() {
                    let ev = if self.event.is_empty() {
                        "message".to_string()
                    } else {
                        std::mem::take(&mut self.event)
                    };
                    let data = std::mem::take(&mut self.data);
                    frames.push((ev, data));
                } else {
                    self.event.clear();
                }
            } else if line.starts_with(':') {
                // SSE keep-alive comment
            } else if let Some(rest) = line.strip_prefix("event:") {
                self.event = rest.strip_prefix(' ').unwrap_or(rest).to_string();
            } else if let Some(rest) = line.strip_prefix("data:") {
                if !self.data.is_empty() {
                    self.data.push('\n');
                }
                self.data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
            }
        }
        frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn id_hash_is_deterministic_and_bounded() {
        for id in ["", "a", "mem_8b9fbb54439f", "271daa5d-591e"] {
            let h = id_hash(id);
            assert_eq!(h, id_hash(id));
            assert!((0.0..1.0).contains(&h), "{id} → {h}");
        }
        assert_ne!(id_hash("mem_a"), id_hash("mem_b"));
    }

    #[test]
    fn id_hash_matches_the_js_fnv1a() {
        assert!((id_hash("") - 2166136261.0f32 / 4294967296.0).abs() < 1e-7);
        assert!((id_hash("a") - 3826002220.0f32 / 4294967296.0).abs() < 1e-7);
        let expected_utf16 =
            (3826002220u32 ^ 0x00B7u32).wrapping_mul(16777619) as f32 / 4294967296.0;
        assert!(
            (id_hash("a·") - expected_utf16).abs() < 1e-7,
            "id_hash must hash UTF-16 code units like JS charCodeAt"
        );
    }

    #[test]
    fn field_pos_embedded_scales_and_jitters() {
        let (x, y, rim) = field_pos(Some((0.0, 0.0)), "m1");
        assert!(!rim);
        assert!(x.abs() <= 15.0 && y.abs() <= 15.0);
        let (x2, _, _) = field_pos(Some((1.0, -1.0)), "m1");
        assert!((x2 - WORLD).abs() <= 15.0);
    }

    #[test]
    fn field_pos_unembedded_sits_on_the_rim() {
        let (x, y, rim) = field_pos(None, "no-embedding");
        assert!(rim);
        let r = (x * x + (y / 0.72) * (y / 0.72)).sqrt();
        assert!(
            (WORLD * 1.35 - 1.0..=WORLD * 1.35 + 121.0).contains(&r),
            "r = {r}"
        );
    }

    #[test]
    fn pick_stars_ranks_by_glow_then_salience() {
        let ch = [(0.2, 0.9), (0.8, 0.1), (0.2, 1.0), (0.5, 0.5)];
        assert_eq!(pick_stars(&ch, 3), vec![1, 3, 2]);
        assert_eq!(pick_stars(&ch, 10).len(), 4);
    }

    #[test]
    fn pick_edges_ranks_by_effective_weight() {
        assert_eq!(pick_edges(&[0.1, 0.9, 0.5], 2), vec![1, 2]);
    }

    #[test]
    fn path_commands_formats_moveto_lineto_pairs() {
        let s = path_commands([(0.0, 1.0, 2.0, 3.0), (4.05, 5.0, 6.0, 7.0)]);
        assert_eq!(s, "M 0.0 1.0 L 2.0 3.0 M 4.1 5.0 L 6.0 7.0 ");
    }

    #[test]
    fn prep_trace_groups_hops_and_keeps_honest_totals() {
        let index: HashMap<String, usize> = [("a", 0), ("b", 1), ("c", 2)]
            .map(|(k, v)| (k.to_string(), v))
            .into();
        let pos = vec![(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)];
        let seeds = vec![("a".to_string(), 0.9)];
        let events = vec![
            (1, "a".to_string(), "b".to_string(), 0.5),
            (2, "b".to_string(), "c".to_string(), 0.2),
            (2, "b".to_string(), "ghost".to_string(), 0.1),
        ];
        let activated = vec![("b".to_string(), 0.4), ("c".to_string(), 0.2)];
        let t = prep_trace(&seeds, &events, &activated, &index, &pos);
        assert_eq!(t.max_hop, 2);
        assert_eq!(t.hop_cmds.len(), 2);
        assert!(t.hop_cmds[0].starts_with("M 0.0 0.0 L 10.0"));
        assert_eq!(t.walks_total, 3);
        assert_eq!(t.walks_shown, 2);
        assert_eq!(t.ignite[&0], 0);
        assert_eq!(t.ignite[&1], 1);
        assert_eq!(t.ignite[&2], 2);
        assert!((t.boost[&1] - 1.0).abs() < 1e-6);
        assert!((t.boost[&2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn prep_trace_first_ignition_wins() {
        let index: HashMap<String, usize> =
            [("a", 0), ("b", 1)].map(|(k, v)| (k.to_string(), v)).into();
        let pos = vec![(0.0, 0.0), (1.0, 1.0)];
        let events = vec![
            (1, "a".to_string(), "b".to_string(), 0.5),
            (3, "a".to_string(), "b".to_string(), 0.1),
        ];
        let t = prep_trace(&[], &events, &[], &index, &pos);
        assert_eq!(t.ignite[&1], 1);
    }

    #[test]
    fn type_color_covers_the_six_and_falls_back() {
        assert_eq!(type_color("episodic"), 0xc07f28);
        assert_eq!(type_color("schematic"), 0xcf5d96);
        assert_eq!(type_color("unknown"), 0x8fa0b8);
    }

    #[test]
    fn parse_hope_telemetry_extracts_all_wave3_fields() {
        let payload = json!({
            "active_embed_profile_id": "granite-97m-r2",
            "hope_mode": "online",
            "clock": {
                "step": 420,
                "fast_updates": 420,
                "mid_updates": 21,
                "slow_updates": 3,
                "last_sleep_at": "2026-12-22T12:00:00Z"
            },
            "fast_matrix": {
                "step_count": 420,
                "energy_norm": 4.25,
                "max_norm": 10.0,
                "alpha": 0.94
            },
            "quadrants": {
                "topic_shift": 12,
                "novel_consistent": 34,
                "familiar_surprise": 7,
                "redundant": 88,
                "recent_points": [
                    { "novelty": 0.82, "pe": 0.71, "quadrant": "topic_shift" },
                    { "novelty": 0.25, "pe": 0.18, "quadrant": "redundant" }
                ]
            },
            "l5": {
                "basal_floor": 0.15,
                "total_checks": 200,
                "bursts": 14,
                "blocked": 6
            },
            "proactive_impulses": [
                {
                    "id": "imp_1",
                    "kind": "at_risk_commitment",
                    "memory_id": "mem_42",
                    "title": "Follow up on Wave 3 PGO build",
                    "detail": "FSRS retrievability dropped to 0.31",
                    "priority": 0.88,
                    "created_at": "2026-12-22T12:30:00Z"
                }
            ]
        });

        let t = parse_hope_telemetry(&payload);
        assert_eq!(t.active_embed_profile_id, "granite-97m-r2");
        assert_eq!(t.hope_mode, "online");
        assert_eq!(t.clock.step, 420);
        assert_eq!(t.clock.fast_updates, 420);
        assert_eq!(t.clock.mid_updates, 21);
        assert_eq!(t.clock.slow_updates, 3);
        assert_eq!(
            t.clock.last_sleep_at.as_deref(),
            Some("2026-12-22T12:00:00Z")
        );
        assert!((t.fast_matrix.energy_norm - 4.25).abs() < 1e-6);
        assert!((t.fast_matrix.max_norm - 10.0).abs() < 1e-6);
        assert!((t.fast_matrix.alpha - 0.94).abs() < 1e-6);
        assert_eq!(t.quadrants.topic_shift, 12);
        assert_eq!(t.quadrants.novel_consistent, 34);
        assert_eq!(t.quadrants.familiar_surprise, 7);
        assert_eq!(t.quadrants.redundant, 88);
        assert_eq!(t.quadrants.recent_points.len(), 2);
        assert_eq!(t.quadrants.recent_points[0].quadrant, "topic_shift");
        assert_eq!(t.l5.total_checks, 200);
        assert_eq!(t.l5.bursts, 14);
        assert_eq!(t.l5.blocked, 6);
        assert_eq!(t.proactive_impulses.len(), 1);
        assert_eq!(t.proactive_impulses[0].id, "imp_1");
        assert_eq!(t.proactive_impulses[0].memory_id.as_deref(), Some("mem_42"));
    }

    #[test]
    fn parse_hope_telemetry_handles_empty_json_safely() {
        let t = parse_hope_telemetry(&json!({}));
        assert_eq!(t.active_embed_profile_id, "default");
        assert_eq!(t.hope_mode, "passive");
        assert_eq!(t.clock.step, 0);
        assert_eq!(t.clock.last_sleep_at, None);
        assert_eq!(t.quadrants.recent_points.len(), 0);
        assert_eq!(t.proactive_impulses.len(), 0);
    }

    #[test]
    fn parse_fork_branches_parses_and_sets_adjudicate_flag() {
        let payload = json!({
            "forks": [
                {
                    "branch_id": "fork_01",
                    "parent_memory_id": "mem_10",
                    "condition_label": "If we raise alpha to 0.98",
                    "expected_value_score": 0.74,
                    "status": "hypothesis",
                    "created_at": "2026-12-22T10:00:00Z",
                    "ttl_expires_at": "2026-12-29T10:00:00Z",
                    "ttl_remaining_secs": 604800
                },
                {
                    "branch_id": "fork_02",
                    "parent_memory_id": "mem_11",
                    "condition_label": "Already promoted path",
                    "expected_value_score": 0.91,
                    "status": "promoted",
                    "created_at": "2026-12-21T10:00:00Z",
                    "ttl_expires_at": "2026-12-28T10:00:00Z",
                    "ttl_remaining_secs": 0
                }
            ]
        });

        let forks = parse_fork_branches(&payload);
        assert_eq!(forks.len(), 2);
        assert_eq!(forks[0].branch_id, "fork_01");
        assert!(forks[0].can_adjudicate);
        assert_eq!(forks[0].ttl_remaining_secs, 604800);
        assert!(!forks[1].can_adjudicate);
        assert_eq!(forks[1].status, "promoted");
    }

    #[test]
    fn format_ttl_remaining_covers_all_buckets() {
        assert_eq!(format_ttl_remaining(-5), "expired");
        assert_eq!(format_ttl_remaining(0), "expired");
        assert_eq!(format_ttl_remaining(45), "45s left");
        assert_eq!(format_ttl_remaining(125), "2m 5s left");
        assert_eq!(format_ttl_remaining(7320), "2h 2m left");
        assert_eq!(format_ttl_remaining(90000), "1d 1h left");
    }

    #[test]
    fn quadrant_and_energy_and_l5_formatting() {
        assert_eq!(quadrant_color("topic_shift"), 0xe07a3a);
        assert_eq!(quadrant_color("novel_consistent"), 0x3aa76c);
        assert_eq!(quadrant_color("familiar_surprise"), 0xcf5d96);
        assert_eq!(quadrant_color("redundant"), 0x3a7de0);
        assert_eq!(quadrant_label("topic_shift"), "Topic Shift");
        assert_eq!(quadrant_label("familiar_surprise"), "Familiar Surprise");

        assert!((energy_ratio(5.0, 10.0) - 0.5).abs() < 1e-6);
        assert_eq!(energy_ratio(5.0, 0.0), 0.0);
        assert_eq!(energy_ratio(f32::NAN, 10.0), 0.0);
        assert_eq!(format_energy_gauge(4.25, 10.0), "4.25 / 10.00 (42%)");

        let l5 = L5Telemetry {
            basal_floor: 0.15,
            total_checks: 200,
            bursts: 14,
            blocked: 6,
        };
        assert_eq!(
            format_l5_gate_summary(&l5),
            "floor 0.15 · 200 checks · 14 bursts · 6 blocked (3.0%)"
        );
    }

    #[test]
    fn sovereign_superseded_and_trace_l5_detection() {
        let core_tags = vec!["anchor:core".to_string(), "work".to_string()];
        assert!(is_sovereign_node(&core_tags));
        assert!(!is_sovereign_node(&["work".to_string()]));

        assert!(is_superseded_node(&json!({"superseded": true}), &[]));
        assert!(is_superseded_node(
            &json!({"valid_to": "2026-12-20T00:00:00Z"}),
            &[]
        ));
        assert!(is_superseded_node(&json!({}), &["superseded".to_string()]));
        assert!(!is_superseded_node(&json!({}), &core_tags));

        assert_eq!(parse_trace_l5_status(&json!({"events": []})), None);
        let badge = parse_trace_l5_status(&json!({
            "l5_bursts": 2,
            "phantom_hop_count": 3,
            "events": [{"hop": 1, "l5_burst": false}]
        }));
        assert_eq!(badge.as_deref(), Some("L5 burst ×2 · 128d phantom-hop ×3"));
    }

    #[test]
    fn parse_trace_l5_status_parses_real_recall_trace_shape() {
        let trace = json!({
            "seeds": [["mem_1", 0.91]],
            "jepa_seeds": [["mem_2", 0.77], ["mem_3", 0.68]],
            "apical_bursts": [["mem_1", 1.28]],
            "events": [],
            "activated": [["mem_1", 0.95]]
        });
        let badge = parse_trace_l5_status(&trace);
        assert_eq!(badge.as_deref(), Some("L5 burst ×1 · 128d phantom-hop ×2"));
    }

    #[test]
    fn sse_frame_parser_handles_split_chunks_and_events() {
        let mut parser = SseFrameParser::default();
        let part1 =
            b": keep-alive\n\nevent: hope_tick\ndata: {\"step\": 42, \"energy_norm\": 3.5, ";
        let part2 = b"\"max_norm\": 10.0, \"alpha\": 0.95, \"l5_bursts\": 4, \"l5_blocked\": 1, \"quadrants\": {\"topic_shift\": 2, \"novel_consistent\": 5, \"familiar_surprise\": 1, \"redundant\": 9}}\n\n";
        assert!(parser.push_bytes(part1).is_empty());
        let frames = parser.push_bytes(part2);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].0, "hope_tick");
        let val: Value = serde_json::from_str(&frames[0].1).expect("valid json");
        let tick = parse_hope_tick_sse(&val).expect("parsed hope_tick");
        assert_eq!(tick.step, 42);
        assert!((tick.energy_norm - 3.5).abs() < 1e-6);
        assert_eq!(tick.l5_bursts, 4);
        assert_eq!(tick.l5_blocked, 1);
        assert_eq!(tick.topic_shift, 2);
        assert_eq!(tick.redundant, 9);

        let imp_frames = parser.push_bytes(
            b"event: proactive_impulse\ndata: [{\"id\":\"imp_9\",\"kind\":\"curiosity\",\"title\":\"Check drift\",\"detail\":\"High PE\",\"priority\":0.82,\"created_at\":\"2026-12-22T21:00:00Z\"}]\n\n",
        );
        assert_eq!(imp_frames.len(), 1);
        assert_eq!(imp_frames[0].0, "proactive_impulse");
        let imp_val: Value = serde_json::from_str(&imp_frames[0].1).expect("valid json");
        let imps = parse_proactive_impulses_sse(&imp_val);
        assert_eq!(imps.len(), 1);
        assert_eq!(imps[0].id, "imp_9");
        assert_eq!(imps[0].title, "Check drift");
    }
}
