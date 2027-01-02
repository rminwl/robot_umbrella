// 화면 제어: 지도·버튼 -> 서버(/api/scenario)에 날씨 요청 -> 3D 화면과 패널에 표시.
// 날씨 값은 모두 서버가 만든다. 수동 조절 값도 서버로 보내 서버가 적용한다.
import { WeatherView } from "./scene3d.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const BENCH = params.has("bench");

const st = {
  lat: +(params.get("lat") ?? 37.5665), lon: +(params.get("lon") ?? 126.978),
  mode: params.get("mode") ?? "api", seed: +(params.get("seed") ?? 1), spread: 0.5,
  manual: null, busy: false,
};

const view = new WeatherView($("view"));
window.__view = view;
const gpu = view.gpuName();

// ------------------------------------------------------------------ 지도
const map = L.map("map", { zoomControl: true }).setView([st.lat, st.lon], 6);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 18, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
}).addTo(map);
const marker = L.marker([st.lat, st.lon]).addTo(map);
fetch("/api/regions").then((r) => r.json()).then((regs) => {
  for (const reg of regs) for (const poly of reg.polygons)
    L.polygon(poly, { color: "#2f6fb3", weight: 1, fillOpacity: 0.04, interactive: false }).addTo(map);
});
map.on("click", (e) => { load({ lat: e.latlng.lat, lon: e.latlng.lng }); });

// ------------------------------------------------------------------ 컨트롤
$("mode").value = st.mode;
$("seed").value = st.seed;
const syncSpread = () => { $("spread-row").classList.toggle("hidden", $("mode").value !== "api_random"); };
syncSpread();
$("mode").addEventListener("change", () => { syncSpread(); load(); });
$("spread").addEventListener("input", () => ($("spread-out").value = (+$("spread").value).toFixed(2)));
$("spread").addEventListener("change", () => load());
$("seed-rand").addEventListener("click", () => { $("seed").value = Math.floor(Math.random() * 2 ** 31); load(); });
$("load").addEventListener("click", () => load());
$("play").addEventListener("click", () => {
  view.setPlaying(!view.playing);
  $("play").textContent = view.playing ? "정지" : "시작";
});
const out = (id, f) => { const u = () => ($(id + "-out").value = f(+$(id).value)); $(id).addEventListener("input", u); u(); };
out("m-speed", (v) => `${v.toFixed(1)} m/s`);
out("m-dir", (v) => `${v}°`);
out("m-rain", (v) => `${v.toFixed(1)} mm/h`);
out("q-max", (v) => `${v}`);
out("c-pitch", (v) => `${v}°`);
out("c-roll", (v) => `${v}°`);
out("sim-dur", (v) => `${v} s`);
out("facing", (v) => `${v}°`);
$("m-apply").addEventListener("click", () => {
  st.manual = { wind_speed: +$("m-speed").value, wind_dir: +$("m-dir").value, precip: +$("m-rain").value };
  load();
});
$("m-clear").addEventListener("click", () => { st.manual = null; load(); });
$("q-max").addEventListener("change", () => view.setRainCap(+$("q-max").value));
$("q-auto").addEventListener("change", () => (view.autoQuality = $("q-auto").checked));
view.onQuality = (n) => { $("q-max-out").value = `${n} (자동)`; };

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._h);
  toast._h = setTimeout(() => t.classList.add("hidden"), 4500);
}

// ------------------------------------------------------------------ 불러오기
async function load(over = {}) {
  const next = { ...st, ...over, mode: $("mode").value, seed: Math.max(0, Math.floor(+$("seed").value || 0)),
                 spread: +$("spread").value };
  const q = new URLSearchParams({ lat: next.lat.toFixed(5), lon: next.lon.toFixed(5), mode: next.mode,
                                  seed: next.seed, duration: 300, dt: 0.1 });
  if (next.mode === "api_random") q.set("spread", next.spread);
  const man = over.manual !== undefined ? over.manual : st.manual;
  if (man) for (const [k, v] of Object.entries(man)) q.set(k, v);
  const r = await fetch(`/api/scenario?${q}`);
  const b = await r.json();
  if (!b.ok) { toast(b.error ?? "날씨를 가져오지 못했습니다"); return null; }
  Object.assign(st, { lat: next.lat, lon: next.lon, mode: next.mode, seed: b.seed, spread: next.spread, manual: man });
  marker.setLatLng([st.lat, st.lon]);
  view.setData(b);
  render(b);
  st.lastQuery = q;
  runSim();
  return b;
}

// ------------------------------------------------------------------ 물리 (서버 MuJoCo 결과를 재생만 함)
let simSeq = 0;
async function runSim() {
  const my = ++simSeq;
  if (!$("sim-on").checked || !st.lastQuery) { view.setSim(null); $("sim-status").textContent = "물리 꺼짐"; table("simtab", []); $("sim-events").textContent = ""; return; }
  const q = new URLSearchParams(st.lastQuery);
  q.delete("dt"); q.set("duration", $("sim-dur").value);
  q.set("controller", $("ctrl").value); q.set("tilt_motor", $("tilt-motor").value);
  if ($("design").value) q.set("variant", $("design").value);
  q.set("posture", $("posture").value); q.set("facing", $("facing").value);
  q.set("pitch", $("c-pitch").value); q.set("roll", $("c-roll").value);
  $("sim-status").textContent = "물리 계산 중... (길이에 따라 수십 초 걸릴 수 있음)";
  const r = await fetch(`/api/sim?${q}`);
  const b = await r.json();
  if (my !== simSeq) return;                       // 더 새로운 요청이 있으면 버림
  if (!b.ok) { $("sim-status").textContent = b.error ?? "물리 계산 실패"; return; }
  view.setSim(b);
  view.simT = 0;
  renderSim(b);
}
for (const id of ["ctrl", "tilt-motor", "sim-dur", "c-pitch", "c-roll", "sim-on", "posture", "facing"]) $(id).addEventListener("change", () => runSim());
$("sim-run").addEventListener("click", () => runSim());
async function loadScene() {
  const v = $("design").value;
  const b = await (await fetch("/api/scene" + (v ? `?variant=${v}` : ""))).json();
  if (!b.ok) { toast(b.error ?? "장면을 불러오지 못했습니다"); return; }
  if (v !== $("design").value) return;             // 그 사이 다른 설계를 고름
  view.setScene(b);
}
$("design").addEventListener("change", async () => { await loadScene(); runSim(); });
$("ctrl").addEventListener("change", () => document.querySelectorAll(".ctrl-manual").forEach((e) => e.classList.toggle("hidden", $("ctrl").value !== "manual")));

const pct = (v) => (v === null || v === undefined ? "-" : `${(v * 100).toFixed(0)} %`);
const EV = { tip_over: "넘어짐", wheel_lift: "바퀴 들림", torque_limit: "토크 한계" };
function renderSim(b) {
  const S = b.summary, tm = S.tilt_motor, wm = S.wheel_motor, mi = b.motor_info;
  $("sim-status").textContent = `계산 ${b.wall_s}s (실시간의 ${b.realtime_factor}배) · 제어: ${b.controller}` + (S.tipped ? " · ⚠ 넘어짐" : "");
  const arr = (a, d = 2) => a.map((x) => (+x).toFixed(d)).join(" / ");
  table("simtab", [
    ["기울기 모터", `${mi.tilt.name}${mi.tilt.count[0] > 1 ? ` · pitch ${mi.tilt.count[0]}개, roll ${mi.tilt.count[1]}개 · 1개` : " ·"} 최대 ${mi.tilt.stall_nm} N·m` + (mi.tilt.verified ? "" : ' <span class="est">(사양 미확인)</span>')],
    ["바퀴 모터", `${mi.wheel.name} · 최대 ${mi.wheel.stall_nm} N·m` + (mi.wheel.verified ? "" : ' <span class="est">(사양 미확인)</span>')],
    ["넘어짐", S.tipped ? `예 (${S.tipped_at_s.toFixed(2)} s)` : `아니오 (최대 기울기 ${S.max_base_tilt_deg}°)`],
    ["기울기 토크 한계 시간 (pitch/roll)", `${arr(tm.saturated_s)} s`],
    ["버티지 못한 시간 (pitch/roll)", `${arr(tm.hold_fail_s)} s`],
    ["필요 토크 최대 (pitch/roll)", `${arr(tm.peak_demand_nm)} N·m`],
    ...(S.awning ? [["펼침 길이 (평균 / 최소)", `${(S.awning.mean_ext_m * 100).toFixed(0)} / ${(S.awning.min_ext_m * 100).toFixed(0)} cm`],
      ["롤러 토크 최대", `${S.awning.roller_max_nm.toFixed(2)} N·m`]] : []),
    ...(S.brake ? [["제동기 (체결 횟수 / 시간)", `${S.brake.brake_count}회 / ${S.brake.brake_engaged_s.toFixed(1)} s`]] : []),
    ["바퀴 토크 한계 시간", `${arr(wm.saturated_s, 1)} s`],
    ["시작 위치에서 이동한 거리", `${S.base_displacement_m.toFixed(2)} m`],
    ["비를 막은 비율 (평균)", pct(S.mean_rain_blocked)],
    ["햇빛을 가린 비율 (평균)", pct(S.mean_sun_blocked)],
    ["젖지 않은 몸 면적 (평균)", pct(S.mean_dry_area)],
    ["사람과 최소 거리", `${S.min_person_distance_m.toFixed(2)} m` + (S.safety_violation_s > 0 ? ` ⚠ 안전거리 미달 ${S.safety_violation_s.toFixed(1)} s` : "")],
    ...(S.sensing ? [["관절 추정 (유효 / 평균 오차)", `${pct(S.sensing.pose_valid)} / ${S.sensing.joint_err_m === null ? "-" : (S.sensing.joint_err_m * 100).toFixed(0) + " cm"}`],
      ["ToF 거리를 쓴 비율", `${pct(S.sensing.tof_used)}`]] : []),
    ["에너지 (기계 / 전기 추정)", `기울기 ${tm.energy_mech_j.toFixed(0)} / ${tm.energy_elec_j === null ? "-" : tm.energy_elec_j.toFixed(0)} J, 바퀴 ${wm.energy_mech_j.toFixed(0)} / ${wm.energy_elec_j === null ? "-" : wm.energy_elec_j.toFixed(0)} J`],
  ]);
  const ev = S.events.slice(0, 12).map((e) => `${e.t.toFixed(2)} s  ${EV[e.type] ?? e.type}` + (e.joint ? ` ${e.joint}` : "") + (e.side ? ` (${e.side === "left" ? "왼쪽" : "오른쪽"})` : ""));
  $("sim-events").textContent = ev.length ? `기록 (${S.n_events}개 중 앞 ${ev.length}개)\n` + ev.join("\n") : "기록된 사건 없음";
}

// ------------------------------------------------------------------ 패널
const PTY = { none: "없음", rain: "비", rain_snow: "비/눈", snow: "눈", drizzle: "빗방울", drizzle_snow: "빗방울눈날림", snow_flurry: "눈날림" };
const fmt = (v, unit, d = 1) => (v === null || v === undefined ? "결측" : `${Number(v).toFixed(d)} ${unit}`);
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const table = (id, rs) => ($(id).querySelector("tbody").innerHTML = rs.map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join(""));

function render(b) {
  const s = b.state, ph = b.physics, dp = b.display, w = b.wind;
  const est = (f) => (s.estimated.includes(f) ? '<span class="est">(추정)</span>' : "");
  const kst = (t) => (t ? new Date(t).toLocaleString("ko-KR", { timeZone: "Asia/Seoul" }) : "-");
  table("wx", [
    ["모드 / 시드", `${b.mode} / ${b.seed}`],
    ["위치", `${s.location.lat.toFixed(4)}, ${s.location.lon.toFixed(4)}` + (s.location.extra.nx ? ` (격자 ${s.location.extra.nx}, ${s.location.extra.ny})` : "")],
    ["날씨 시각", kst(s.time)],
    ["평균 풍속 (10m)", fmt(s.wind_speed_ms, "m/s") + est("wind_speed_ms")],
    ["풍향 (불어오는 쪽)", fmt(s.wind_dir_deg, "°", 0) + est("wind_dir_deg")],
    ["바람 종류", `${w.kind} (${Object.entries(w.weights).map(([k, v]) => `${k} ${(+v).toFixed(2)}`).join(", ")})`],
    ["돌풍", `가상 · 600초에 ${w.gust_count}회 · 순간 최대 ${w.max_speed_ms.toFixed(1)} m/s`],
    ["시간당 강수량", fmt(s.precip_mm_h, "mm/h") + est("precip_mm_h")],
    ["강수형태", PTY[s.precip_type] ?? s.precip_type],
    ["구름양", s.cloud_cover === null ? "결측" : `${Math.round(s.cloud_cover * 100)} %` + est("cloud_cover")],
    ["기온", fmt(s.temperature_c, "°C")],
    ["태양 고도 / 방위", `${s.sun_elevation_deg.toFixed(1)}° / ${s.sun_azimuth_deg.toFixed(1)}°`],
    ["일사량", fmt(s.irradiance_w_m2, "W/m²", 0) + est("irradiance_w_m2")],
  ]);
  const v3 = (v) => (v ? `(${v.map((x) => x.toFixed(2)).join(", ")})` : "없음");
  table("phys", [
    [`캐노피 높이 평균 바람 (×${ph.wind_height_factor})`, v3(ph.wind_canopy_ms) + " m/s"],
    ["빗방울 속도", ph.rain_velocity_ms ? v3(ph.rain_velocity_ms) + " m/s" : (dp.precip_kind === "snow" ? "눈: 물리 미구현" : "비 없음")],
    ["강수량 (물리)", `${ph.precip_mm_h.toFixed(1)} mm/h`],
    ["태양 방향", v3(ph.sun_dir)],
    ["공기 밀도", `${ph.air_density_kg_m3.toFixed(3)} kg/m³`],
  ]);
  table("disp", [
    ["구름", dp.cloud.toFixed(2)], ["비 밀도", `${dp.rain_density.toFixed(2)} (${dp.precip_kind})`],
    ["밝기", dp.brightness.toFixed(2) + (dp.sun_up ? "" : " (해 진 뒤)")], ["바람 세기", dp.wind_strength.toFixed(2)],
  ]);
  const src = $("source"), banner = $("banner");
  if (b.is_real) {
    src.className = "source real";
    src.textContent = `출처: 기상청 실제 날씨 (${s.source}) — 돌풍·난류는 가상`;
    banner.classList.add("hidden");
  } else {
    src.className = "source fake";
    src.textContent = `출처: ${s.source} — 실제 날씨 아님`;
    const why = b.fallback_reason ? `<small>이유: ${esc(b.fallback_reason)}</small>`
      : `<small>${b.mode === "random" ? "무작위 날씨" : s.source.includes("manual") ? "수동 조절 값" : "실제 날씨를 변형한 값"}</small>`;
    banner.innerHTML = `⚠ 실제 날씨가 아닙니다 (${esc(s.source)})${why}`;
    banner.classList.remove("hidden");
  }
  $("notes").textContent = s.notes.join("\n");
  view.resize();
}

// ------------------------------------------------------------------ HUD
const BRAKE = { engaged: "체결", released: "해제", engaging: "체결 중", releasing: "해제 중" };
function simHud() {
  const fr = view.simFrameAt(view.simT);
  if (!fr) return "물리: 없음\n";
  const p = (v) => (v === null || v === undefined ? " -" : `${(v * 100).toFixed(0).padStart(3)}%`);
  return `물리: 캐노피 pitch ${fr.tilt_q_deg[0].toFixed(1)}° roll ${fr.tilt_q_deg[1].toFixed(1)}°` +
    (fr.tilt_sat[0] || fr.tilt_sat[1] ? "  ⚠토크 한계" : "") + (fr.base_tilt_deg > 10 ? `  ⚠베이스 ${fr.base_tilt_deg.toFixed(0)}°` : "") +
    `\n      비 막음 ${p(fr.rain_blocked)}  햇빛 가림 ${p(fr.sun_blocked)}  사람 거리 ${fr.person_dist_m.toFixed(2)} m\n` +
    (fr.brake ? `      ${fr.ext_m === undefined ? "" : `펼침 ${(fr.ext_m * 100).toFixed(0)} cm  `}제동기 ${BRAKE[fr.brake]}\n` : "");
}
const POSE = { stand: "서 있음", sit_chair: "의자에 앉음", sit_floor: "바닥에 앉음", lie: "누움", lie_side: "옆으로 누움" };
function poseHud() {
  const fr = view.simFrameAt(view.simT);
  if (!fr?.posture) return "";
  const s = fr.sensing;
  return `자세: ${POSE[fr.posture]}` + (s ? `  → 추정: ${s.valid ? POSE[s.posture_est] : "사람 안 보임"}  (ToF로 잰 관절 ${s.tof_joints ?? "-"}개)` : "") + "\n";
}
let hudT = 0;
view.onFrame = (w) => {
  const now = performance.now();
  if (!w || now - hudT < 250) return;
  hudT = now;
  const sp = Math.hypot(w.uc, w.vc);
  $("hud").textContent =
    `FPS ${view.fps.toFixed(0).padStart(3)}   계산 ${view.cpuMs.toFixed(1)} ms/프레임\n` +
    `빗줄기 ${String(view.activeDrops ?? 0).padStart(5)} / 최대 ${view.rainMax}\n` +
    `캐노피에 막힘 ${view.blockedPerSec.toFixed(0)} 개/s\n` +
    `t = ${view.simT.toFixed(1)} s   캐노피 높이 풍속 ${sp.toFixed(1)} m/s\n` +
    simHud() + poseHud() +
    `GPU: ${gpu}`;
  $("gust").classList.toggle("hidden", !w.gust);
  // 위에서 본 나침반: 바람이 흘러가는 방향 (북쪽 위, 시계방향 각도)
  const bearing = (Math.atan2(w.uc, w.vc) * 180) / Math.PI;
  const arrow = $("compass-arrow");
  arrow.setAttribute("transform", `rotate(${bearing.toFixed(1)})`);
  arrow.querySelectorAll("line,path").forEach((e) => e.setAttribute(e.tagName === "line" ? "stroke" : "fill", w.gust ? "#ff8f00" : "#4fc3f7"));
  arrow.style.opacity = sp > 0.05 ? 1 : 0.15;
  const from = (bearing + 180 + 360) % 360;
  const DIRS = ["북", "북동", "동", "남동", "남", "남서", "서", "북서"];
  $("compass-text").textContent = sp > 0.05 ? `${sp.toFixed(1)} m/s · ${DIRS[Math.round(from / 45) % 8]}풍` : "바람 거의 없음";
};

// ------------------------------------------------------------------ 시작
await loadScene();
if (!BENCH) {
  await load();
} else {
  // 벤치마크: 서버에 강수 50 mm/h(비 밀도 1)·풍속 8 m/s 수동 값을 요청해 빗줄기 수만 바꿔 가며 FPS 측정
  $("q-auto").checked = false;
  await load({ manual: { wind_speed: 8, wind_dir: 270, precip: 50 } });
  const levels = (params.get("levels") ?? "0,2000,5000,10000,20000,30000,40000").split(",").map(Number);
  window.__bench = { status: "running" };
  const results = await view.benchmark(levels, +(params.get("secs") ?? 4));
  window.__bench = { status: "done", gpu, size: [innerWidth, innerHeight], dpr: devicePixelRatio, results };
}
