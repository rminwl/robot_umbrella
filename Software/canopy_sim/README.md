# 캐노피 로봇 날씨 시뮬레이션 (canopy_sim)

사람을 비와 햇빛으로부터 막아 주는 **바퀴형 캐노피 로봇**의 제어를, 실제 날씨를 반영한 3D 가상환경에서 개발합니다.

- 날씨: 기상청 단기예보(실제 날씨) 또는 API 없는 무작위 날씨 (참고 논문 DeepQTest, WAND)
- 물리: MuJoCo / 학습: Gymnasium + Stable-Baselines3(PPO), PyTorch CPU
- 3D 화면: 브라우저 Three.js, 지도: Leaflet
- NVIDIA GPU 없이 노트북 CPU(Intel Core Ultra 7 258V)만으로 실행합니다.

> ★ 로봇 치수·무게·모터·센서 값은 대부분 **가정값**입니다. 목록은 [`docs/assumptions.md`](docs/assumptions.md)에 있습니다.

## 진행 상황

| 단계 | 내용 | 상태 | 문서 |
|---|---|---|---|
| 0 | 환경 확인·설치, 논문 정리 | 완료 | [`papers.md`](docs/papers.md) |
| 1 | 지도와 실제 날씨(기상청) | 완료 | |
| 2 | 날씨 → 가상환경 값 변환 | 완료 | [`weather_mapping.md`](docs/weather_mapping.md) |
| 3 | 날씨 시나리오 생성 (api / random / api_random) | 완료 | |
| 4 | 3D 날씨 화면 | 완료 | |
| 5 | 로봇과 물리 (바람 힘, 모터, 넘어짐, 젖음·그늘) | 완료 | [`physics.md`](docs/physics.md) |
| 6 | 기준 제어기와 PPO 학습 | 완료 | [`rl.md`](docs/rl.md) |
| 7 | 실제 사람 관절 입력 인터페이스 (가짜 자료로 시험) | 완료 | [`pose_input.md`](docs/pose_input.md) |
| 8 | 사람 자세(앉기·눕기) 대응, RGB + ToF 관절 입력 (센서는 흉내) | 시뮬레이션만 | [`posture.md`](docs/posture.md) |
| 9 | 로봇 구조 재설계(메카넘 베이스, 앞으로 낸 캐노피)와 실물 모터 재생 | 시뮬레이션만, 실물 미시험 | [`hardware_design.md`](docs/hardware_design.md) |
| 10 | 사람 추종 + 장애물 회피 (UWB 태그 + 2D LiDAR) | 시뮬레이션만, 실물 미시험 | [`follow.md`](docs/follow.md) |

시험: `pytest` 310개 통과 (2026-12-29).

## 주요 결과

> 아래는 이전 베이스의 결과입니다. 새 구조의 결과는 [`hardware_design.md`](docs/hardware_design.md) 5절에 있습니다.

**모터·넘어짐 한계** (캐노피 높이 풍속, 가장 불리한 방향, 정적 분석):

| 항목 | 버티는 최대 풍속 |
|---|---|
| 기울기 모터 RDS3235 / RDS5160 / RDS51150(기본 가정) | 5.0 / 6.5 / 10.5 m/s |
| 넘어짐 (캐노피를 비 쪽으로 기울임 / 수평) | 3.5 / 11.5 m/s |

**제어기 비교** (학습에 안 쓴 무작위 날씨 120개):

| | 기준 제어기 | PPO (처음부터) | **잔차 PPO** | PPO v2 | 수평 고정 |
|---|---|---|---|---|---|
| 넘어짐 | 15.8 % | 48.3 % | **16.7 %** | 20.8 % | 10.0 % |
| 비 막은 비율 | 38.9 % | 30.1 % | **41.2 %** | 33.3 % | 30.1 % |
| 햇빛 가린 비율 | 48.3 % | 33.4 % | **50.6 %** | 11.6 % | 8.3 % |

- 처음부터 학습한 PPO는 기준 제어기보다 나빴습니다.
- 잔차 PPO(기준 제어기 + 보정)는 넘어짐이 기준과 같은 수준이고, 비·햇빛을 약 2 %p 더 막습니다.
- 수평 고정도 10 % 넘어집니다. 가정한 로봇(12.4 kg, 바퀴 간격 0.4 m)이 돌풍에 약하기 때문입니다.

## 설치

### uv로 환경 구성하기 (Windows PowerShell)

[uv 사용 가이드](../../uv_guide.html)는 저장소를 받은 뒤 브라우저에서 열어 보세요.
uv와 Node.js를 설치하고 **저장소 루트**에서 실행합니다. 전처리 도구와 같은 루트 `.venv`를 사용합니다.

```powershell
uv sync --locked --python 3.14
npm.cmd ci --prefix Software/canopy_sim/web
uv run --locked python -m canopy.server
```

서버가 시작되면 [시뮬레이션 화면](http://127.0.0.1:8000/)을 엽니다.
이후 Python 의존성은 `uv sync --locked`로 동기화합니다.

### pip로 환경 구성하기 (Python 3.12 이상, uv 사용 시 생략)

```powershell
cd Software/canopy_sim
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install -e ../..
cd web; npm install; cd ..
```

### 기상청 인증키 (선택)

공공데이터포털에서 "기상청_단기예보 조회서비스" 키를 받아 **환경변수로만** 설정합니다. 코드·파일·git에는 넣지 않습니다.

```powershell
setx KMA_SERVICE_KEY "발급받은키"   # 새 터미널부터 적용
```

키가 없거나 API가 실패하면 예시 날씨(PresetProvider)로 실행되고, 화면에 **"실제 날씨 아님"**이 크게 표시됩니다.

## 실행

아래 예시는 `Software/canopy_sim`에서 실행합니다. pip 환경을 사용한다면 `uv run --locked python`을 해당 가상환경의 `python`으로 바꾸세요.


```powershell
uv run --locked python -m canopy.server      # 브라우저로 http://127.0.0.1:8000
uv run --locked python -m pytest -q          # 시험
```

### 3D 화면 (1~5단계)

- 지도를 클릭하면 그 위치의 날씨를 불러옵니다(현재 한국만 지원). 모드, 변화 폭, 시드, 수동 조절(풍속·풍향·강수량)을 오른쪽 패널에서 고릅니다.
- 비는 바람에 따라 기울고 캐노피에 막힙니다. 바람은 흐르는 선·땅 위 화살표·나침반으로, 햇빛은 태양 위치와 그림자로 보여 줍니다. 돌풍은 주황색 "돌풍 (가상)"으로 표시합니다.
- "물리 (MuJoCo)"에서 제어 방식·기울기 모터·길이를 고르면, 서버가 같은 날씨로 물리를 계산합니다. 화면은 결과(로봇 자세, 넘어짐, 토크 한계, 사람 젖음·햇빛 색)를 재생합니다.
- 화면은 서버가 준 값을 그리기만 하고 날씨를 만들지 않습니다.

### 날씨 시나리오

| 모드 | 내용 |
|---|---|
| `api` (기본) | 기상청 실제 날씨를 평균으로, 작은 난류와 **가상** 돌풍을 더함 |
| `random` | API 없이 완전 무작위 (WAND 방식 바람) |
| `api_random` | 실제 날씨를 중심으로 크게 변형. 폭은 `--spread 0~1` |

```powershell
uv run --locked python -m canopy.weather.plot_wind --mode random --seed 42 --duration 120
```

같은 시드면 같은 날씨가 나옵니다. 결과는 `outputs/wind/`에 저장됩니다.

### 물리 분석 (5단계)

```powershell
uv run --locked python -m canopy.physics.capability              # 풍속·풍향별 모터·넘어짐 한계
uv run --locked python -m canopy.physics.episodes --n 100 --duration 60   # 무작위 돌풍 에피소드
```

### 제어와 학습 (6단계)

```powershell
# 평가: baseline | level | ppo,  세트: random(평가) | val(검증) | api(기상청 6개 도시)
uv run --locked python -m canopy.rl.evaluate --controller baseline --set random --n 120
uv run --locked python -m canopy.rl.evaluate --controller baseline --set api --n 30 --time 2026-12-28T13:00+09:00
# PPO 학습 (병렬 6개, 설정 config/rl.yaml). 300만 step에 약 1시간. --profile residual | v2
uv run --locked python -m canopy.rl.train --profile residual --out outputs/rl/run2_residual
uv run --locked python -m canopy.rl.evaluate --controller ppo --profile residual --model outputs/rl/run2_residual/checkpoints/ppo_999990_steps.zip --set random --n 120
```

학습된 모델(`outputs/`)은 git에 포함하지 않습니다. 필요하면 위 명령으로 다시 학습합니다.

### 사람 관절 입력 (7단계)

ROS 2는 쓰지 않습니다. 이 도구는 실물 모터로 아무것도 보내지 않고, 명령을 파일에 기록만 합니다(`"dry_run": true`).

```powershell
# 가짜 사람: stand | walk | approach | sway | dropout | glitch | stale
uv run --locked python -m canopy.sensors.live --scenario walk --controller baseline --duration 30
# UDP(127.0.0.1:47800) 입력 받기 + 다른 창에서 시험 송신
uv run --locked python -m canopy.sensors.live --source udp --names mediapipe --duration 12
uv run --locked python -m canopy.sensors.pose_input --duration 6 --names mediapipe
```

입력 형식과 처리 규칙은 [`docs/pose_input.md`](docs/pose_input.md)에 있습니다.

### 실물 모터로 재현 (9단계)

가상 로봇이 움직인 결과를 서보 명령으로 바꿉니다. `--port`를 주지 않으면 파일만 만듭니다. 설명: [`docs/hardware_design.md`](docs/hardware_design.md) 6절

```powershell
uv run --locked python -m canopy.hardware.play --posture lie --seed 7
```

### 사람 추종 + 장애물 회피 (10단계)

```powershell
uv run --locked python -m canopy.follow.evaluate      # 시나리오 A~D, 속도 측정, GIF → outputs/follow/
```

설명과 결과: [`docs/follow.md`](docs/follow.md)

## 폴더 구조

```
config/          지역·날씨·장면·로봇·학습·센서 설정 (로봇·센서 값은 가정)
src/canopy/
  weather/       날씨 공급원(기상청·무작위·예비값), 시나리오, 바람 생성
  mapping/       날씨 → 가상환경 값 변환
  scenes/        장면 (현재 평지만)
  physics/       MuJoCo 모델, 바람 힘, 모터, 젖음·그늘 계산
  control/       기준 제어기, 안전 필터
  rl/            Gymnasium 환경, PPO 학습·평가
  sensors/       센서 잡음·지연 모델, 사람 관절 입력
  follow/        사람 추종, 장애물 구분·회피 (제어 부분은 MuJoCo 없이 동작)
  hardware/      가상 로봇의 움직임 → 실물 모터 명령
  server/        FastAPI 서버
web/public/      3D 화면 (index.html, main.js, scene3d.js) — 보여주기만 함
firmware/        ESP32 모터 프로그램 (Jetson에서 USB로 명령을 받음)
tests/           pytest
docs/            논문 정리, 변환표, 물리·학습·입력 설명, 가정 목록
outputs/         그래프·로그·모델 (git 제외)
```

## 남은 과제

1. 두 번째 모터 모델 확정과 데이터시트 확인 (지금은 RDS51150 가정, 판매처 정보만 있음)
2. ESP32에 모터 프로그램 올리기, 서보 펄스 맞추기
3. 실제 자세 추정 장치 연결 (카메라 위치·좌표축, 지연·잡음 측정, 여러 사람 처리)
4. 비 오는 날 기상청 자료로 다시 평가
