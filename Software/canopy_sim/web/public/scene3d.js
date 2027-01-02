// 3D 날씨 화면. 서버가 준 WeatherState·변환값·바람 시계열을 그리기만 한다 (날씨를 만들지 않는다).
// 세계 좌표: x 동, y 북, z 위  →  three.js 좌표: (x, z, -y)
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const W = (x, y, z) => new THREE.Vector3(x, z, -y);
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };

const MAX_DROPS = 40000;      // 빗줄기 버퍼 크기 (화질 슬라이더 상한)
const RAIN_HALF = 7.0;        // 비 영역: 로봇 둘레 ±7 m
const RAIN_TOP = 9.0;         //          높이 9 m
const TRACERS = 160;          // 바람 흐름선 수
const WIND_HALF = 9.0;
const CLOUDS = 36;

export class WeatherView {
  constructor(container) {
    this.container = container;
    const r = (this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" }));
    r.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;      // r186부터 PCFSoftShadowMap은 deprecated
    container.appendChild(r.domElement);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(0x9fb6cc, 40, 140);
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.1, 500);
    this.camera.position.copy(W(-6.5, -8.5, 4.2));
    this.controls = new OrbitControls(this.camera, r.domElement);
    this.controls.target.copy(W(0.35, 0, 1.2));
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.update();

    this.rainCap = 12000;          // 사용자가 정한 최대
    this.rainMax = 12000;          // 실제 사용 (자동 조절이 낮출 수 있음)
    this.autoQuality = true;
    this.playing = true;
    this.simT = 0;
    this.data = null;
    this.blockedPerSec = 0;
    this._blocked = 0;
    this.fps = 0; this.cpuMs = 0;
    this._frames = 0; this._fpsT = performance.now(); this._last = performance.now(); this._qT = performance.now();
    this.onFrame = null; this.onQuality = null;

    this._buildLights();
    this._buildRain();
    this._buildWind();
    this._buildSky();
    window.addEventListener("resize", () => this.resize());
    this.resize();
    r.setAnimationLoop(() => this._frame());
  }

  resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  gpuName() {
    const gl = this.renderer.getContext();
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  }

  // ------------------------------------------------------------------ 장면 (지면·로봇·사람)
  setScene(desc) {
    if (this.staticGroup) this.scene.remove(this.staticGroup);
    const g = (this.staticGroup = new THREE.Group());
    const [sx, sy] = desc.scene.ground.size_m;
    this.groundMat = new THREE.MeshStandardMaterial({ color: 0x8b9a7b, roughness: 0.95 });
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(sx, sy), this.groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    g.add(ground);
    const grid = new THREE.GridHelper(Math.min(sx, sy), Math.min(sx, sy), 0x6d7a62, 0x7d8a70);
    grid.position.y = 0.002;
    grid.material.transparent = true; grid.material.opacity = 0.35;
    g.add(grid);
    for (const [txt, x, y] of [["N", 0, 8], ["E", 8, 0], ["S", 0, -8], ["W", -8, 0]]) {
      const s = textSprite(txt, txt === "N" ? "#b3261e" : "#1d2530");
      s.position.copy(W(x, y, 0.5)); s.scale.set(0.9, 0.9, 1);
      g.add(s);
    }

    // 로봇 (단순 도형, 치수는 config/robot.yaml의 가정값). 기하는 물리 모델(phys)과 같다.
    const R = desc.robot, F = R.phys, [rx, ry] = R.position_xy;
    const metal = new THREE.MeshStandardMaterial({ color: 0x5b6673, roughness: 0.6, metalness: 0.3 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x23272e, roughness: 0.9 });
    const robot = (this.robotBody = new THREE.Group());        // 베이스 중심 = 원점, 물리 결과로 위치·자세를 바꿈
    this.robotHome = { pos: [rx, ry, F.base_center_z] };
    robot.position.copy(W(rx, ry, F.base_center_z));
    const b = R.base;
    robot.add(new THREE.Mesh(new THREE.BoxGeometry(b.length, b.height, b.width), metal));
    const wr = R.wheels.radius, ww = R.wheels.width;
    for (const sxn of [-1, 1]) for (const syn of [-1, 1]) {
      const wh = new THREE.Mesh(new THREE.CylinderGeometry(wr, wr, ww, 20), dark);
      wh.rotation.x = Math.PI / 2;
      wh.position.copy(W(sxn * F.wheel_x, syn * F.wheel_y, F.wheel_z_rel));
      robot.add(wh);
      if (R.drive === "mecanum") for (let k = 0; k < 10; k++) {       // 메카넘 롤러 (45° 기울어진 작은 원기둥)
        const th = (k / 10) * 2 * Math.PI, holder = new THREE.Group();
        const ro = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.009, ww * 1.3, 6), metal);
        ro.position.y = wr - 0.003; ro.rotation.order = "YXZ"; ro.rotation.set(Math.PI / 2, (-sxn * syn * Math.PI) / 4, 0);
        holder.add(ro); holder.rotation.z = th; holder.position.copy(wh.position); robot.add(holder);
      }
    }
    const A = R.awning ?? null;                                // 어닝형이면 기둥 위가 앞으로 굽은 목
    const poleH = A ? A.neck_z_m - R.base_top_z : R.pole.height;
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(R.pole.radius, R.pole.radius, poleH, 12), metal);
    pole.position.y = b.height / 2 + poleH / 2;
    robot.add(pole);
    // 짐벌: pitch(몸체 y축) → roll(그 다음 x축). three 좌표에서 몸체 y = -z 이므로 pitch는 z축 둘레 -각도
    // 어닝형은 roll → pitch 순서
    this.pitchG = new THREE.Group(); this.rollG = new THREE.Group();
    const [outer, inner] = F.gimbal_order === "rp" ? [this.rollG, this.pitchG] : [this.pitchG, this.rollG];
    outer.position.set(F.gimbal_x, F.pivot_z_rel, 0); outer.add(inner);
    if (!A && F.gimbal_x > 0) {                                       // 기둥 꼭대기에서 앞으로 나온 팔
      const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, F.gimbal_x, 10), metal);
      arm.rotation.z = Math.PI / 2; arm.position.set(F.gimbal_x / 2, F.pivot_z_rel, 0); robot.add(arm);
    }
    const c = R.canopy;
    this.canopySize = [c.length, c.width];
    this.canopyMat = new THREE.MeshStandardMaterial({ color: 0x2f6fb3, roughness: 0.7, side: THREE.DoubleSide });
    this.dome = c.shape === "dome" ? { R: c.length / 2, H: c.rise } : null;      // 둥근 우산 (아니면 평평한 판)
    const canopy = this.dome ? this._buildUmbrella(c, F, robot, outer, inner, metal, dark)
      : new THREE.Mesh(new THREE.BoxGeometry(c.length, c.thickness, c.width), this.canopyMat);
    canopy.position.set(F.canopy_fwd, F.canopy_offset, 0);
    this.canopyPivot = new THREE.Group();                      // 빗방울 차단 계산은 이 판의 실제 위치를 읽는다
    this.canopyPivot.position.copy(canopy.position); canopy.position.set(0, 0, 0);
    this.canopyPivot.add(canopy); this.canopyMesh = canopy;
    inner.add(this.canopyPivot);
    robot.add(outer);
    this.awning = A ? this._buildAwning(R, robot, outer, inner, metal, dark) : null;
    this.brake = R.brake ? this._buildBrake(R, robot) : null;
    robot.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    g.add(robot);
    this.setCanopyPose(desc.canopy_pose);
    this.setAwning(A ? A.start_ext_m : null); this.setBrake("released");

    // 사람: 물리 모델과 같은 캡슐·구 부위. 부위 묶음(머리·몸통·팔·다리)마다 색으로 젖음/햇빛 표시
    const P = desc.person, [px, py] = P.position_xy;
    const person = new THREE.Group();
    person.position.copy(W(px, py, 0));
    this.personMats = {};
    const base = { head: 0xe0b994, torso: 0x9aa3ad, arms: 0xc9a27e, legs: 0x5f6b7a };
    for (const grp of Object.keys(base)) this.personMats[grp] = new THREE.MeshStandardMaterial({ color: base[grp], roughness: 0.8 });
    this.personBase = Object.fromEntries(Object.entries(base).map(([k, v]) => [k, new THREE.Color(v)]));
    this.personParts = [];
    for (const sg of P.segments) {
      const mat = this.personMats[sg.group];
      let mesh;
      if (!sg.b) {
        mesh = new THREE.Mesh(new THREE.SphereGeometry(sg.radius, 20, 14), mat);
        mesh.position.copy(W(...sg.a));
      } else {
        const A = W(...sg.a), B = W(...sg.b), len = A.distanceTo(B);
        mesh = new THREE.Mesh(new THREE.CapsuleGeometry(sg.radius, len, 6, 14), mat);
        mesh.position.copy(A).add(B).multiplyScalar(0.5);
        mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
      }
      person.add(mesh);
      this.personParts.push({ mesh, r: sg.radius, home: [...sg.a, ...(sg.b ?? sg.a)] });
    }
    person.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    g.add(person);
    // 의자: 화면 표시용 (물리·센서에는 없음)
    this.chair = new THREE.Group();
    const wood = new THREE.MeshStandardMaterial({ color: 0x8d6e4f, roughness: 0.8 });
    const seat = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.04, 0.42), wood); seat.position.set(0.1, 0.40, 0);
    this.chair.add(seat);
    for (const a of [-0.08, 0.28]) for (const b of [-0.18, 0.18]) {
      const leg = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.4, 0.03), wood); leg.position.set(a, 0.2, b); this.chair.add(leg);
    }
    this.chair.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
    this.chair.visible = false;
    person.add(this.chair);
    this.personXY = [px, py];
    this.setPersonPose(null);
    this.sim = null;

    this.scene.add(g);
    this.sun.target.position.copy(W(rx + 0.35, ry, 1.0));
    this.scene.add(this.sun.target);
  }

  // 둥근 우산: 천(물리와 같은 포물면)을 돌려주고, 우산살·버팀살·우산대·기울기 모터는 표시용으로 붙인다
  _buildUmbrella(c, F, robot, outer, inner, metal, dark) {
    const { R, H } = this.dome, N = 12, z = (r) => H * (1 - (r / R) ** 2);
    const prof = Array.from({ length: N + 1 }, (_, i) => new THREE.Vector2(Math.max(1e-4, (R * i) / N), z((R * i) / N)));
    const fabric = new THREE.Mesh(new THREE.LatheGeometry(prof, 64), this.canopyMat);
    const rod = (r, mat, a, b) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 1, 8), mat); this._rod(m, a, b); return m; };
    const steel = new THREE.MeshStandardMaterial({ color: 0xc3cad2, roughness: 0.4, metalness: 0.5 });
    const motor = new THREE.MeshStandardMaterial({ color: 0xc77700, roughness: 0.6 });
    const ribs = c.ribs ?? 8, runner = Math.max(0.01, 0.35 * H);
    for (let k = 0; k < ribs; k++) {
      const th = ((k + 0.5) * 2 * Math.PI) / ribs, p = (r, dz) => W(r * Math.cos(th), r * Math.sin(th), z(r) + dz);
      for (let i = 0; i < 6; i++) fabric.add(rod(0.005, steel, p((R * i) / 6, -0.006), p((R * (i + 1)) / 6, -0.006)));
      fabric.add(rod(0.004, steel, W(0, 0, runner), p(0.5 * R, -0.008)));              // 버팀살
      const tip = new THREE.Mesh(new THREE.SphereGeometry(0.011, 8, 6), steel); tip.position.copy(p(R, 0)); fabric.add(tip);
    }
    fabric.add(rod(0.012, metal, W(-F.canopy_fwd, 0, -F.canopy_offset), W(0, 0, H + 0.05)));       // 우산대 (회전축 → 꼭지)
    const box = (g, s, x, y) => { const m = new THREE.Mesh(new THREE.BoxGeometry(...s), motor); m.position.copy(W(x, y, 0)); g.add(m); };
    box(outer, [0.05, 0.04, 0.06], 0, 0.05); box(inner, [0.06, 0.04, 0.05], -0.05, 0);              // pitch, roll 모터
    return fabric;
  }

  // 어닝형: 목, 두 갈래와 모터, 카세트, 접이식 팔, 앞 바, 제동기
  _buildAwning(R, robot, outer, inner, metal, dark) {
    const A = R.awning, F = R.phys, px = F.gimbal_x, hw = R.canopy.width / 2;
    const rod = (r, mat) => new THREE.Mesh(new THREE.CylinderGeometry(r, r, 1, 12), mat);
    const motor = new THREE.MeshStandardMaterial({ color: 0xc77700, roughness: 0.6 });
    const neck = rod(R.pole.radius, metal);
    this._rod(neck, W(0, 0, A.neck_z_m - F.base_center_z), W(px, 0, F.pivot_z_rel)); robot.add(neck);
    const fork = rod(A.fork_d_m / 2, metal);
    this._rod(fork, W(0, -A.fork_half_width_m, 0), W(0, A.fork_half_width_m, 0)); outer.add(fork);
    for (const y of [-A.fork_half_width_m, 0, A.fork_half_width_m]) {        // pitch 모터 2개(양 끝), roll 모터 1개(가운데)
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.05, 0.04), motor); m.position.copy(W(0, y, 0)); outer.add(m);
    }
    const cas = rod(A.cassette_d_m / 2, metal), bar = rod(A.bar_d_m / 2, metal), z = F.canopy_offset;
    this._rod(cas, W(-px, -hw, z), W(-px, hw, z)); inner.add(cas, bar);
    const arms = [-1, 1].map((s) => ({ s, up: rod(0.012, dark), fore: rod(0.012, dark) }));
    for (const a of arms) inner.add(a.up, a.fore);
    return { A, px, hw, z, E: R.canopy.length, bar, arms };
  }

  // 베이스 아래 제동 발판 4개 (umbrella, awning)
  _buildBrake(R, robot) {
    const F = R.phys;
    const padMat = new THREE.MeshStandardMaterial({ color: 0x777777, roughness: 0.8 }), pads = new THREE.Group(), q = R.brake.pad_radius_m / Math.SQRT2;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const p = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.02, 14), padMat); p.position.copy(W(sx * q, sy * q, 0)); pads.add(p);
    }
    robot.add(pads);
    return { pads, padMat, padUp: R.brake.clearance_m + 0.01 - F.base_center_z, drop: R.brake.clearance_m };
  }

  setBrake(brake) {
    const w = this.brake;
    if (!w) return;
    const down = brake === "engaged" ? 1 : brake === "released" ? 0 : 0.5;
    w.pads.position.y = w.padUp - down * w.drop;
    w.padMat.color.set({ engaged: 0xc62828, released: 0x777777 }[brake] ?? 0xffa000);
  }

  _rod(mesh, a, b) {                                           // 길이 1인 원기둥을 a-b 사이에 놓음
    const d = b.clone().sub(a), len = Math.max(d.length(), 1e-4);
    mesh.scale.set(1, len, 1); mesh.position.copy(a).add(b).multiplyScalar(0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.divideScalar(len));
  }

  setAwning(ext) {
    const w = this.awning;
    if (!w || ext === null || ext === undefined) return;
    const e = Math.max(ext, 0.001);
    this.canopySize[0] = e;
    this.canopyMesh.scale.x = e / w.E;
    this.canopyPivot.position.x = e / 2 - w.px;
    this._rod(w.bar, W(e - w.px, -w.hw, w.z), W(e - w.px, w.hw, w.z));
    const L = w.A.arm_link_m, zs = w.z - 0.03;                 // 팔: 바깥 어깨 → 가운데 쪽 팔꿈치 → 앞 바
    for (const a of w.arms) {
      const half = e / 2, y0 = w.A.shoulder_y_m, ye = y0 - Math.sqrt(Math.max(0, L * L - half * half));
      const S = W(-w.px, a.s * y0, zs), K = W(half - w.px, a.s * ye, zs), B = W(e - w.px, a.s * y0, zs);
      this._rod(a.up, S, K); this._rod(a.fore, K, B);
    }
  }

  setCanopyPose(pose) {
    const d2r = Math.PI / 180;
    this.pitchG.rotation.set(0, 0, -(pose?.pitch_deg ?? 0) * d2r);
    this.rollG.rotation.set((pose?.roll_deg ?? 0) * d2r, 0, 0);
  }

  // 부위 끝점 목록 [ax, ay, az, bx, by, bz] (사람 좌표). null이면 기본 선 자세
  setPersonPose(segs, posture = null) {
    if (this._poseNow === segs && segs) return;
    this._poseNow = segs;
    const [px, py] = this.personXY, hit = [];
    const box = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9];
    this.personParts.forEach((p, i) => {
      const s = segs ? segs[i] : p.home, A = W(s[0], s[1], s[2]), B = W(s[3], s[4], s[5]);
      p.mesh.position.copy(A).add(B).multiplyScalar(0.5);
      if (A.distanceTo(B) > 1e-6) p.mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
      const a = [s[0] + px, s[1] + py, s[2]], b = [s[3] + px, s[4] + py, s[5]], ab = b.map((v, j) => v - a[j]);
      hit.push({ a, ab, l2: Math.max(1e-9, ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2), r2: (p.r + 0.02) ** 2 });
      for (let j = 0; j < 3; j++) {
        box[j] = Math.min(box[j], a[j] - p.r - 0.02, b[j] - p.r - 0.02);
        box[j + 3] = Math.max(box[j + 3], a[j] + p.r + 0.02, b[j] + p.r + 0.02);
      }
    });
    this.personHit = { box, hit };
    this.chair.visible = posture === "sit_chair";
    if (this.chair.visible) {
      const t = segs[6];                                       // 왼쪽 허벅지 방향 = 앉은 방향
      this.chair.rotation.y = Math.atan2(t[4] - t[1], t[3] - t[0]);
    }
  }

  _hitsPerson(x, y, z) {
    const { box, hit } = this.personHit;
    if (x < box[0] || y < box[1] || z < box[2] || x > box[3] || y > box[4] || z > box[5]) return false;
    for (const h of hit) {
      const dx = x - h.a[0], dy = y - h.a[1], dz = z - h.a[2];
      const t = clamp((dx * h.ab[0] + dy * h.ab[1] + dz * h.ab[2]) / h.l2, 0, 1);
      if ((dx - t * h.ab[0]) ** 2 + (dy - t * h.ab[1]) ** 2 + (dz - t * h.ab[2]) ** 2 < h.r2) return true;
    }
    return false;
  }

  // ------------------------------------------------------------------ 물리 결과 재생 (서버 /api/sim)
  setSim(sim) {
    this.sim = sim;
    if (!sim) { this._applyRobotFrame(null); return; }
    let last = null;                                           // 자세가 그대로인 프레임은 앞 프레임 것을 쓴다
    for (const f of sim.frames) last = f.person = f.person ?? last;
    this.simDuration = sim.frames[sim.frames.length - 1].t;
  }

  simFrameAt(t) {
    const S = this.sim;
    if (!S) return null;
    const i = Math.min(S.frames.length - 1, Math.max(0, Math.round(t / S.frame_dt)));
    return S.frames[i];
  }

  _applyRobotFrame(fr) {
    this.setPersonPose(fr?.person ?? null, fr?.posture);
    if (!fr) {
      const [x, y, z] = this.robotHome.pos;
      this.robotBody.position.copy(W(x, y, z)); this.robotBody.quaternion.identity();
      this.setCanopyPose({ pitch_deg: 0, roll_deg: 0 });
      this.setAwning(this.awning?.A.start_ext_m); this.setBrake("released");
      for (const [k, m] of Object.entries(this.personMats)) m.color.copy(this.personBase[k]);
      this.canopyMat.color.set(0x2f6fb3);
      return;
    }
    const [x, y, z] = fr.base_xyz, [qw, qx, qy, qz] = fr.base_quat;
    this.robotBody.position.copy(W(x, y, z));
    this.robotBody.quaternion.set(qx, qz, -qy, qw);          // 세계 → three (x, z, -y)
    this.setCanopyPose({ pitch_deg: fr.tilt_q_deg[0], roll_deg: fr.tilt_q_deg[1] });
    this.setAwning(fr.ext_m); this.setBrake(fr.brake);
    this.canopyMat.color.set(fr.tilt_sat[0] || fr.tilt_sat[1] ? 0xd84315 : 0x2f6fb3);   // 토크 한계면 주황
    if (fr.groups) {
      // 젖음: 쌓인 물(mm)이 많을수록 파랗게. 지금 직사광을 받는 비율 × 밝기만큼 노랗게 덧칠
      const wet = new THREE.Color(0x1565c0), sun = new THREE.Color(0xffc107);
      for (const [k, m] of Object.entries(this.personMats)) {
        const gr = fr.groups[k];
        m.color.copy(this.personBase[k]).lerp(wet, clamp(gr.wet_mm / 0.2, 0, 0.9));
        m.color.lerp(sun, 0.45 * gr.sun_now * (this.data?.display.brightness ?? 1));   // 흐리면 햇빛 색을 약하게
      }
    }
  }

  // 캐노피 평면(중심·법선·두 축)을 세계 좌표로. 빗방울 차단에 씀 (화면 객체에서 직접 읽어 그림과 항상 일치)
  _canopyFrame() {
    this.canopyPivot.updateWorldMatrix(true, false);
    const e = this.canopyPivot.matrixWorld.elements;
    const tw = (x, y, z) => [x, -z, y];                // three -> 세계
    const n = tw(e[4], e[5], e[6]), ex = tw(e[0], e[1], e[2]), ey = tw(e[8], e[9], e[10]), c = tw(e[12], e[13], e[14]);
    return { c, n, ex, ey, hl: this.canopySize[0] / 2, hw: this.canopySize[1] / 2, dome: this.dome };
  }

  // ------------------------------------------------------------------ 빛·하늘
  _buildLights() {
    this.hemi = new THREE.HemisphereLight(0xcfe3ff, 0x5a5a48, 0.6);
    this.scene.add(this.hemi);
    const s = (this.sun = new THREE.DirectionalLight(0xfff6e8, 2.0));
    s.castShadow = true;
    s.shadow.mapSize.set(2048, 2048);
    Object.assign(s.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 1, far: 60 });
    s.shadow.bias = -0.0004;
    this.scene.add(s);
  }

  _buildSky() {
    const tex = cloudTexture();
    this.clouds = [];
    const rnd = mulberry32(7);                     // 구름 배치만 고정 난수 (날씨 값이 아님)
    for (let i = 0; i < CLOUDS; i++) {
      const m = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, fog: false }));
      const sc = 18 + rnd() * 16;
      m.scale.set(sc, sc * 0.55, 1);
      m.userData = { x: (rnd() * 2 - 1) * 80, y: (rnd() * 2 - 1) * 80, z: 26 + rnd() * 14 };
      m.position.copy(W(m.userData.x, m.userData.y, m.userData.z));
      this.scene.add(m);
      this.clouds.push(m);
    }
    this.sunDisc = new THREE.Sprite(new THREE.SpriteMaterial({ map: sunTexture(), transparent: true, depthWrite: false, fog: false }));
    this.sunDisc.scale.set(14, 14, 1);
    this.scene.add(this.sunDisc);
  }

  _applySky() {
    const d = this.data.display, st = this.data.state;
    const el = st.sun_elevation_deg ?? -30, day = smooth(-6, 8, el), cloud = d.cloud, rain = d.rain_density;
    const clear = new THREE.Color(0x78aee0), over = new THREE.Color(0xa3abb4), night = new THREE.Color(0x0c1222);
    const sky = clear.clone().lerp(over, cloud).lerp(night, 1 - day).multiplyScalar(1 - 0.3 * rain);
    this.scene.background = sky;
    this.scene.fog.color.copy(sky);
    this.scene.fog.far = lerp(140, 35, rain);
    this.scene.fog.near = lerp(40, 8, rain);

    const sdir = d.sun_dir;                        // 세계 좌표 단위벡터 (서버 계산)
    const up = el > -0.5;
    this.sun.position.copy(this.sun.target.position).add(W(sdir[0] * 25, sdir[1] * 25, sdir[2] * 25));
    this.sun.intensity = up ? 0.1 + 3.0 * d.brightness : 0;
    this.sun.color.set(0xffb37a).lerp(new THREE.Color(0xfff6e8), smooth(0, 25, el));
    this.sun.castShadow = up && d.brightness > 0.02;
    this.hemi.intensity = 0.08 + day * (0.55 + 0.25 * cloud);
    this.hemi.color.copy(sky).lerp(new THREE.Color(0xffffff), 0.4);
    this.sunDisc.visible = up;
    this.sunDisc.position.copy(this.camera.position).add(W(sdir[0] * 150, sdir[1] * 150, sdir[2] * 150));
    this.sunDisc.material.opacity = clamp(1 - 0.9 * cloud, 0.05, 1);

    const nVis = Math.round(cloud * CLOUDS);
    const grey = new THREE.Color(0xffffff).lerp(new THREE.Color(0x7f8791), clamp((cloud - 0.5) * 2, 0, 1))
      .multiplyScalar(0.25 + 0.75 * day);
    this.clouds.forEach((c, i) => { c.visible = i < nVis; c.material.color.copy(grey); c.material.opacity = 0.75 + 0.2 * cloud; });
    this.groundMat.color.set(0x8b9a7b).lerp(new THREE.Color(0x56634d), rain);   // 젖은 땅
  }

  // ------------------------------------------------------------------ 비·눈
  _buildRain() {
    this.drops = new Float32Array(MAX_DROPS * 3);       // 세계 좌표
    this.dropJit = new Float32Array(MAX_DROPS);
    for (let i = 0; i < MAX_DROPS; i++) {
      this._respawn(i, Math.random() * RAIN_TOP);
      this.dropJit[i] = 0.85 + Math.random() * 0.3;
    }
    this.rainSeg = new Float32Array(MAX_DROPS * 6);
    const rg = new THREE.BufferGeometry();
    rg.setAttribute("position", new THREE.BufferAttribute(this.rainSeg, 3).setUsage(THREE.DynamicDrawUsage));
    this.rainLines = new THREE.LineSegments(rg, new THREE.LineBasicMaterial({ color: 0xb4cbe6, transparent: true, opacity: 0.6 }));
    this.rainLines.frustumCulled = false;
    this.scene.add(this.rainLines);

    this.snowPos = new Float32Array(MAX_DROPS * 3);
    const sg = new THREE.BufferGeometry();
    sg.setAttribute("position", new THREE.BufferAttribute(this.snowPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.snowPts = new THREE.Points(sg, new THREE.PointsMaterial({ color: 0xffffff, size: 0.07, map: dotTexture(),
      transparent: true, alphaTest: 0.2, depthWrite: false }));
    this.snowPts.frustumCulled = false;
    this.scene.add(this.snowPts);
  }

  _respawn(i, z) {
    this.drops[i * 3] = (Math.random() * 2 - 1) * RAIN_HALF;
    this.drops[i * 3 + 1] = (Math.random() * 2 - 1) * RAIN_HALF;
    this.drops[i * 3 + 2] = z;
  }

  _updatePrecip(dt, w) {
    const d = this.data.display, kind = d.precip_kind;
    const total = kind === "none" ? 0 : Math.round(d.rain_density * this.rainMax);
    const nSnow = kind === "snow" ? total : kind === "mixed" ? Math.floor(total / 2) : 0;
    const nRain = total - nSnow;
    const fall = this.data.physics.rain_fall_speed_ms, sfall = d.snow_fall_speed_ms;
    const cf = this._canopyFrame();
    const [cx, cy, cz] = cf.c, [nx, ny, nz] = cf.n, [ax, ay, az] = cf.ex, [bx, by, bz] = cf.ey;
    const P = this.drops, S = this.rainSeg, Q = this.snowPos, J = this.dropJit;
    let blocked = 0;
    for (let i = 0; i < total; i++) {
      const snow = i >= nRain, k = i * 3;
      const px = P[k], py = P[k + 1], pz = P[k + 2];
      const vx = w.uc + (snow ? 0.3 * Math.sin(this.simT * 1.7 + i) : 0);
      const vy = w.vc + (snow ? 0.3 * Math.cos(this.simT * 1.3 + i * 0.7) : 0);
      const vz = w.wc - (snow ? sfall : fall) * J[i];
      let qx = px + vx * dt, qy = py + vy * dt, qz = pz + vz * dt;
      // 캐노피 평면을 위에서 아래로 지나면, 그 점이 캐노피 사각형 안인지 확인 -> 막힘
      const sp = (px - cx) * nx + (py - cy) * ny + (pz - cz) * nz;
      const sq = (qx - cx) * nx + (qy - cy) * ny + (qz - cz) * nz;
      let hit = false;
      if (cf.dome) {                                            // 둥근 우산: 포물면을 위에서 아래로 지나는 점
        const { R, H } = cf.dome;
        if (Math.min(sp, sq) < H && Math.max(sp, sq) > 0) {
          const a0 = (px - cx) * ax + (py - cy) * ay + (pz - cz) * az, b0 = (px - cx) * bx + (py - cy) * by + (pz - cz) * bz;
          const a1 = (qx - cx) * ax + (qy - cy) * ay + (qz - cz) * az, b1 = (qx - cx) * bx + (qy - cy) * by + (qz - cz) * bz;
          const g0 = sp - H * (1 - (a0 * a0 + b0 * b0) / (R * R)), g1 = sq - H * (1 - (a1 * a1 + b1 * b1) / (R * R));
          if (g0 > 0 && g1 <= 0) {
            const f = g0 / (g0 - g1);
            hit = Math.hypot(a0 + (a1 - a0) * f, b0 + (b1 - b0) * f) <= R;
            if (hit) blocked++;
          }
        }
      } else if (sp > 0 && sq <= 0) {
        const f = sp / (sp - sq);
        const hx = px + (qx - px) * f - cx, hy = py + (qy - py) * f - cy, hz = pz + (qz - pz) * f - cz;
        hit = Math.abs(hx * ax + hy * ay + hz * az) <= cf.hl && Math.abs(hx * bx + hy * by + hz * bz) <= cf.hw;
        if (hit) blocked++;
      }
      if (hit || qz <= 0 || this._hitsPerson(qx, qy, qz)) {
        this._respawn(i, RAIN_TOP * (0.97 + 0.03 * Math.random()));
        qx = P[k]; qy = P[k + 1]; qz = P[k + 2];
      } else {
        if (qx > RAIN_HALF) qx -= 2 * RAIN_HALF; else if (qx < -RAIN_HALF) qx += 2 * RAIN_HALF;
        if (qy > RAIN_HALF) qy -= 2 * RAIN_HALF; else if (qy < -RAIN_HALF) qy += 2 * RAIN_HALF;
        P[k] = qx; P[k + 1] = qy; P[k + 2] = qz;
      }
      if (snow) {
        const j = (i - nRain) * 3;
        Q[j] = qx; Q[j + 1] = qz; Q[j + 2] = -qy;
      } else {
        // 빗줄기: 속도 방향으로 기울어진 선 (바람에 따라 기울기)
        const sp2 = Math.hypot(vx, vy, vz) || 1, len = clamp(sp2 * 0.035, 0.12, 0.6) / sp2;
        const o = i * 6;
        S[o] = qx; S[o + 1] = qz; S[o + 2] = -qy;
        S[o + 3] = qx - vx * len; S[o + 4] = qz - vz * len; S[o + 5] = -(qy - vy * len);
      }
    }
    this.rainLines.geometry.setDrawRange(0, nRain * 2);
    this.rainLines.geometry.attributes.position.needsUpdate = true;
    this.snowPts.geometry.setDrawRange(0, nSnow);
    this.snowPts.geometry.attributes.position.needsUpdate = true;
    this.activeDrops = total;
    this._blocked += blocked;
  }

  // ------------------------------------------------------------------ 바람
  _buildWind() {
    this.tr = new Float32Array(TRACERS * 3);
    for (let i = 0; i < TRACERS; i++) {
      this.tr[i * 3] = (Math.random() * 2 - 1) * WIND_HALF;
      this.tr[i * 3 + 1] = (Math.random() * 2 - 1) * WIND_HALF;
      this.tr[i * 3 + 2] = 0.3 + Math.random() * 4.5;
    }
    this.trSeg = new Float32Array(TRACERS * 6);
    this.trCol = new Float32Array(TRACERS * 6);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(this.trSeg, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("color", new THREE.BufferAttribute(this.trCol, 3).setUsage(THREE.DynamicDrawUsage));
    this.trLines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.7 }));
    this.trLines.frustumCulled = false;
    this.scene.add(this.trLines);
    this.arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), W(-2.2, -2.2, 0.08), 1, 0x4fc3f7, 0.5, 0.3);
    this.scene.add(this.arrow);
  }

  _updateWind(dt, w, move) {
    const sp = Math.hypot(w.uc, w.vc), L = clamp(sp * 0.6, 0.05, 6);
    const ux = sp > 1e-6 ? w.uc / sp : 0, uy = sp > 1e-6 ? w.vc / sp : 0;
    const head = w.gust ? [1.0, 0.62, 0.15] : [0.85, 0.93, 1.0];
    const T = this.tr, S = this.trSeg, C = this.trCol;
    for (let i = 0; i < TRACERS; i++) {
      const k = i * 3;
      if (move) {
        T[k] += w.uc * dt; T[k + 1] += w.vc * dt;
        if (T[k] > WIND_HALF) T[k] -= 2 * WIND_HALF; else if (T[k] < -WIND_HALF) T[k] += 2 * WIND_HALF;
        if (T[k + 1] > WIND_HALF) T[k + 1] -= 2 * WIND_HALF; else if (T[k + 1] < -WIND_HALF) T[k + 1] += 2 * WIND_HALF;
      }
      const x = T[k], y = T[k + 1], z = T[k + 2], o = i * 6;
      S[o] = x; S[o + 1] = z; S[o + 2] = -y;
      S[o + 3] = x - ux * L; S[o + 4] = z; S[o + 5] = -(y - uy * L);
      C[o] = head[0]; C[o + 1] = head[1]; C[o + 2] = head[2];
      C[o + 3] = head[0] * 0.25; C[o + 4] = head[1] * 0.25; C[o + 5] = head[2] * 0.25;
    }
    this.trLines.geometry.attributes.position.needsUpdate = true;
    this.trLines.geometry.attributes.color.needsUpdate = true;
    this.trLines.material.opacity = clamp(0.15 + 0.06 * sp, 0.15, 0.95);

    if (sp > 0.05) {
      this.arrow.visible = true;
      this.arrow.setDirection(W(ux, uy, 0).normalize());
      const len = 0.6 + sp * 0.35;
      this.arrow.setLength(len, Math.min(0.8, len * 0.35), 0.45);
      this.arrow.setColor(w.gust ? 0xff8f00 : 0x4fc3f7);
      this.arrow.position.copy(W(-2.2 - 0.5 * len * ux, -2.2 - 0.5 * len * uy, 0.08));   // 로봇 남서쪽 땅 위
    } else this.arrow.visible = false;

    if (move) {
      for (const c of this.clouds) {     // 구름은 10m 바람 방향으로 흐름
        const u = c.userData;
        u.x += w.u10 * dt; u.y += w.v10 * dt;
        if (u.x > 80) u.x -= 160; else if (u.x < -80) u.x += 160;
        if (u.y > 80) u.y -= 160; else if (u.y < -80) u.y += 160;
        c.position.copy(W(u.x, u.y, u.z));
      }
    }
  }

  // ------------------------------------------------------------------ 데이터·재생
  setData(payload) {
    const s = payload.series;
    this.data = payload;
    this.ser = {
      dt: s.t.length > 1 ? s.t[1] - s.t[0] : 0.1, n: s.t.length,
      uc: Float32Array.from(s.u_canopy), vc: Float32Array.from(s.v_canopy), wc: Float32Array.from(s.w_canopy),
      u10: Float32Array.from(s.u), v10: Float32Array.from(s.v), gust: s.gust_active,
    };
    this.duration = s.t[s.t.length - 1];
    this.simT = 0;
    this._applySky();
  }

  windAt(t) {
    const S = this.ser, x = t / S.dt, i = Math.min(S.n - 2, Math.max(0, Math.floor(x))), f = clamp(x - i, 0, 1);
    const g = (a) => a[i] + (a[i + 1] - a[i]) * f;
    return { uc: g(S.uc), vc: g(S.vc), wc: g(S.wc), u10: g(S.u10), v10: g(S.v10), gust: !!S.gust[i] };
  }

  // 검증용: 현재 바람에서 캐노피가 가리는 영역(캐노피 사각형에서 빗방울 속도 반대 방향으로 내려간 기둥) 안의 빗방울 수
  // ox, oy: 대조군용으로 사각형을 옆으로 옮겨 셈 (막는 것이 없으므로 기대값과 비슷해야 함)
  shadowCount(ox = 0, oy = 0) {
    const w = this.windAt(this.simT), fall = this.data.physics.rain_fall_speed_ms;
    const cf = this._canopyFrame(), [nx, ny, nz] = cf.n, cx = cf.c[0] + ox, cy = cf.c[1] + oy, cz = cf.c[2];
    const P = this.drops, J = this.dropJit, n = this.activeDrops ?? 0;
    let inside = 0;
    for (let i = 0; i < n; i++) {
      const k = i * 3, px = P[k], py = P[k + 1], pz = P[k + 2];
      const vx = w.uc, vy = w.vc, vz = w.wc - fall * J[i];
      const sp = (px - cx) * nx + (py - cy) * ny + (pz - cz) * nz;
      if (sp >= 0) continue;                                    // 캐노피보다 위
      const vn = vx * nx + vy * ny + vz * nz;
      if (vn >= 0) continue;
      const tb = sp / vn;                                       // 거꾸로 tb초 가면 캐노피 평면
      const hx = px - vx * tb - cx, hy = py - vy * tb - cy, hz = pz - vz * tb - cz;
      const a = hx * cf.ex[0] + hy * cf.ex[1] + hz * cf.ex[2], b = hx * cf.ey[0] + hy * cf.ey[1] + hz * cf.ey[2];
      if (cf.dome ? Math.hypot(a, b) <= cf.dome.R : Math.abs(a) <= cf.hl && Math.abs(b) <= cf.hw) inside++;
    }
    const area = (cf.dome ? Math.PI * cf.dome.R ** 2 : 4 * cf.hl * cf.hw) * Math.abs(nz), vol = area * cz;   // 비 그늘 기둥 부피 (수평 면적 × 캐노피 높이)
    return { drops: n, inside, expected_if_not_blocked: +(n * vol / ((2 * RAIN_HALF) ** 2 * RAIN_TOP)).toFixed(1) };
  }

  setPlaying(p) { this.playing = p; }
  setRainCap(n) { this.rainCap = n; this.rainMax = n; }

  _frame() {
    const now = performance.now();
    const dt = Math.min(0.05, (now - this._last) / 1000);
    this._last = now;
    const t0 = performance.now();
    let w = null;
    if (this.data) {
      const loop = this.sim ? Math.min(this.duration, this.simDuration) : this.duration;
      if (this.playing) this.simT = (this.simT + dt) % loop;
      if (this.sim) this._applyRobotFrame(this.simFrameAt(this.simT));
      w = this.windAt(this.simT);
      if (this.playing) this._updatePrecip(dt, w);
      this._updateWind(dt, w, this.playing);
      this.sunDisc.position.copy(this.camera.position).add(
        W(this.data.display.sun_dir[0] * 150, this.data.display.sun_dir[1] * 150, this.data.display.sun_dir[2] * 150));
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.cpuMs = this.cpuMs * 0.9 + (performance.now() - t0) * 0.1;

    this._frames++;
    if (now - this._fpsT >= 1000) {
      this.fps = (this._frames * 1000) / (now - this._fpsT);
      this.blockedPerSec = (this._blocked * 1000) / (now - this._fpsT);
      this._frames = 0; this._blocked = 0; this._fpsT = now;
    }
    if (this.autoQuality && now - this._qT > 2000 && this.fps > 0) {
      this._qT = now;
      const before = this.rainMax;
      if (this.fps < 45) this.rainMax = Math.max(1000, Math.round(this.rainMax * 0.8));
      else if (this.fps > 57 && this.rainMax < this.rainCap) this.rainMax = Math.min(this.rainCap, Math.round(this.rainMax * 1.1));
      if (before !== this.rainMax) this.onQuality?.(this.rainMax);
    }
    this.onFrame?.(w);
  }

  // 벤치마크: 빗줄기 수를 바꿔 가며 평균 FPS, 프레임당 계산 시간 측정
  async benchmark(levels, seconds = 4, warmup = 1) {
    const auto = this.autoQuality;
    this.autoQuality = false;
    const out = [];
    for (const n of levels) {
      this.rainMax = n;
      await sleep(warmup * 1000);
      let frames = 0, cpu = 0;
      const prev = this.onFrame, t0 = performance.now();
      this.onFrame = (w) => { frames++; cpu += this.cpuMs; prev?.(w); };
      await sleep(seconds * 1000);
      this.onFrame = prev;
      const el = (performance.now() - t0) / 1000;
      out.push({ rain_max: n, active_drops: this.activeDrops, fps: +(frames / el).toFixed(1), cpu_ms: +(cpu / Math.max(1, frames)).toFixed(2) });
    }
    this.autoQuality = auto;
    this.rainMax = this.rainCap;
    return out;
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function mulberry32(a) {
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function cloudTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d");
  for (const [x, y, r] of [[64, 70, 44], [40, 74, 30], [88, 74, 32], [60, 52, 30]]) {
    const gr = g.createRadialGradient(x, y, 0, x, y, r);
    gr.addColorStop(0, "rgba(255,255,255,0.9)"); gr.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = gr; g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

function dotTexture() {      // 둥근 눈송이
  const c = document.createElement("canvas"); c.width = c.height = 32;
  const g = c.getContext("2d"), gr = g.createRadialGradient(16, 16, 0, 16, 16, 16);
  gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(0.6, "rgba(255,255,255,0.8)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 32, 32);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

function sunTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const g = c.getContext("2d"), gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, "rgba(255,250,225,1)"); gr.addColorStop(0.25, "rgba(255,238,170,0.95)"); gr.addColorStop(1, "rgba(255,220,120,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

function textSprite(text, color) {
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const g = c.getContext("2d");
  g.fillStyle = "rgba(255,255,255,0.85)"; g.beginPath(); g.arc(32, 32, 28, 0, Math.PI * 2); g.fill();
  g.fillStyle = color; g.font = "bold 36px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, 32, 34);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  return new THREE.Sprite(new THREE.SpriteMaterial({ map: t, transparent: true }));
}
