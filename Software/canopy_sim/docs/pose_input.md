# 7단계: 실제 사람 관절 입력 인터페이스

★ ROS 2는 설치·사용하지 않았고, 이 문서의 `live.py`는 실물 모터로 명령을 보내지 않습니다. 명령은 `DryRunSink`가 파일에 기록만 합니다.
★ 시험은 전부 가짜 자료(FakePoseSource, 시험용 UDP 송신)로 했습니다. 실제 카메라·자세 추정 프로그램으로는 시험하지 않았습니다.

## 1. 구조

```
자세 추정 프로그램(미정) ──UDP 127.0.0.1:47800──┐
기록 파일(JSONL) ───────────────────────────────┼─> PoseSource ─> PoseAdapter ─> SensorFrame.person ─> 제어기(기준/PPO) ─> 안전 필터 ─> DryRunSink (파일)
FakePoseSource (시험용 가짜 사람) ───────────────┘     이름 맞춤·좌표 변환·검사·평활                                  └> MuJoCo 시뮬레이션
```

- 코드: `src/canopy/sensors/pose_input.py` (입력원·처리), `src/canopy/sensors/live.py` (실행 고리), 설정 `config/sensors.yaml`.
- 제어기·안전 필터는 6단계와 같은 것을 그대로 씁니다. 사람 관절 값만 시뮬레이션 참값 대신 입력값으로 바뀝니다.

## 2. 입력 형식

한 프레임 = JSON 하나 (UDP 패킷 하나, 또는 JSONL 한 줄):

```json
{"t": 12.34, "frame": "camera", "joints": {"neck": [0.62, 0.01, 1.05], "hip_l": [...], ...}, "confidence": {"neck": 0.9}}
```

| 항목 | 뜻 |
|---|---|
| `t` | 보내는 쪽 시각 [s]. UDP는 받은 시각을 우리 시계로 다시 찍음 (시계 맞출 필요 없음) |
| `frame` | `camera` (로봇에 붙은 카메라 좌표) 또는 `robot` (로봇 몸체 좌표) |
| `joints` | 관절 이름 → [x, y, z] m. 축: x 앞, y 왼쪽, z 위. 원점: camera면 카메라, robot이면 베이스 중심의 바닥 |
| 이름 | 우리 14개(head, neck, shoulder/elbow/wrist/hip/knee/ankle _l/_r) 또는 MediaPipe Pose 이름(`--names mediapipe`, neck은 두 어깨 중간) |

카메라 위치·방향은 `sensors.yaml`의 `camera_on_robot` (가정값: 베이스 앞 0.25 m, 높이 0.40 m, 앞을 봄).
실제 카메라 좌표축이 다르면(예: 광학 좌표 z 앞) `rpy_deg`로 돌려 맞춰야 합니다.

## 3. 입력 처리 규칙 (`PoseAdapter`)

| 경우 | 처리 |
|---|---|
| 값이 NaN·길이 틀림 | 그 관절은 빠진 것으로 |
| 높이가 −0.2~2.4 m 밖 | 그 관절 버림 |
| 관절이 4 m/s보다 빨리 움직인 것으로 나옴 (+0.10 m 여유) | 그 프레임 전체 버림 (튐) |
| 관절이 잠깐 빠짐 | 0.3 s까지 마지막 값으로 채움 |
| 필수 관절(목, 엉덩이, 무릎, 발목) 없음 | 그 프레임 무효 |
| 0.5 s 넘게 유효한 프레임 없음 | **사람 정보 없음 → 캐노피 수평, 정지** (안전 필터보다 앞섬) |
| 그 뒤 다시 들어옴 | 평활 상태를 지우고 새로 시작 |
| 이름 체계가 다름 (예: MediaPipe 이름인데 설정은 ours) | 필수 관절이 없어 전부 무효 → 정지 (실제로 확인됨) |

평활: 지수 평활 α = 0.6 (15 Hz 입력 기준).

## 4. 실행

```powershell
# 가짜 사람 (stand | walk | approach | sway | dropout | glitch | stale), 기준 제어기
.\.venv\Scripts\python.exe -m canopy.sensors.live --scenario walk --controller baseline --duration 30
# UDP 입력 받기 (실제 시간으로 진행) + 다른 창에서 시험 송신
.\.venv\Scripts\python.exe -m canopy.sensors.live --source udp --names mediapipe --duration 12
.\.venv\Scripts\python.exe -m canopy.sensors.pose_input --duration 6 --names mediapipe
# 기록 파일 재생
.\.venv\Scripts\python.exe -m canopy.sensors.live --source jsonl --jsonl 기록.jsonl
```

결과: `outputs/live/<입력>_<시나리오>_<제어기>_commands.jsonl` (보낼 명령, `"dry_run": true`), `..._summary.json`.

## 5. 시험 결과 (2026-12-28, 가짜 자료, 기준 제어기, 30 s, 같은 날씨 random/2000000007, 맑음·약한 바람)

| 가짜 사람 | 유효 비율 | 최장 무효 | 관절 오차 평균/최대 | 버린 프레임 | 최소 거리 | 0.20 m 안 시간 |
|---|---|---|---|---|---|---|
| stand (잡음 2 cm) | 100 % | 0 s | 2.2 / 3.5 cm | 0 | 0.26 m | 0 s |
| walk (0.15 m/s 왕복) | 100 % | 0 s | 2.2 / 4.0 cm | 0 | 0.26 m | 0 s |
| approach (0.1 m/s로 다가옴) | 100 % | 0 s | 2.4 / 5.4 cm | 0 | 0.26 m | 0 s |
| sway | 100 % | 0 s | 2.5 / 5.2 cm | 0 | 0.28 m | 0 s |
| dropout (관절 15 % 빠짐) | 99.3 % | 0.2 s | 2.7 / 5.9 cm | 2 (필수 관절 없음) | 0.26 m | 0 s |
| glitch (5 % 프레임에서 2 m 튐) | 100 % | 0 s | 2.2 / 3.8 cm | 23 (튐) | 0.26 m | 0 s |
| stale (3~5 s 끊김) | 95 % | 1.5 s | 2.4 / 17.6 cm | 0 | 0.26 m | 0 s |

- stale: 끊긴 뒤 0.5 s 동안은 마지막 값을 쓰고(오차 최대 17.6 cm는 이때), 그 뒤 1.5 s는 정지·수평 명령만 나감 (시험으로 확인).
- UDP (실제 시간, 별도 프로세스가 MediaPipe 이름으로 6 s 송신): 2.4~8.8 s 유효, 송신이 끝나고 0.5 s 뒤 무효 → 그 뒤 명령 전부 0.
- **안전 필터 개선 (이 단계에서 발견)**: 로봇이 가만히 있는데(수평 고정 제어기) 사람이 옆에서 0.1 m/s로 다가오면,
  처음 필터는 물러나지 못해 사람과 겹쳤습니다(최소 −0.08 m, 0.20 m 안 19 s). 원인은 두 가지였습니다:
  ① 관절이 사각형 안에 들어오면 거리가 움직임과 상관없이 같은 값이 됨, ② 사람이 바로 옆이면 앞뒤 이동이 0.5 s 안에는 거리를 늘리지 못함.
  거리를 부호 있는 거리로 바꾸고, 물러날 방향을 4 s 뒤 거리로 고르고, 물러나는 속도를 0.15 → 0.30 m/s로 올렸습니다.
  → 최소 0.11 m (겹침 없음), 0.20 m 안 1.6 s. **0.20 m 안에 잠깐 들어오는 것은 여전히 막지 못합니다** (로봇은 옆으로 못 감).
- 이 필터 변경은 6단계 평가에도 들어가므로, 6단계 평가를 모두 새 필터로 다시 했습니다 (`docs/rl.md`).

## 6. 실제 장치에 붙이기 전에 정해야 할 것

1. 자세 추정 장치(카메라·라이다)와 프로그램, 그 좌표축과 로봇에 붙는 위치 → `camera_on_robot`.
2. 실제 지연·잡음 측정 → `config/rl.yaml` sensors.person (지금 3 cm, 0.1 s 가정).
3. 여러 사람이 보일 때 누구를 따라갈지 (지금은 한 사람만 받음).
4. 실물 모터 출력 — 2026-12-29에 `canopy.hardware.play`로 추가 ([`design_umbrella.md`](umbrella/design_umbrella.md) 6절). 이 문서의 `live.py`는 여전히 파일에만 기록함.
