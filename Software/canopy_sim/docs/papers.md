# 참고 논문 정리

원본 PDF 위치: `C:\Users\User\Desktop\univ\2027 1학기\캡스톤 디자인(2)\Papers\`
(`paper1_DeepQTest.pdf`, `paper2_WAND.pdf`). arXiv에서 받아 `pdftotext`로 본문을 추출해 읽었다.
아래 "원문"은 PDF 본문을 그대로 옮긴 것이고, "적용"은 이 프로젝트에서의 결정이다.
논문에 없는 내용은 "논문에 없음"으로 적고 추측하지 않는다.

---

## 논문 1: DeepQTest

- 제목: *DeepQTest: Testing Autonomous Driving Systems with Reinforcement Learning and Real-world Weather Data* — **일치 확인**
- 저자: Chengjie Lu, Tao Yue, Man Zhang, Shaukat Ali
- arXiv:2310.05170v1 [cs.SE], 2023-10-08
- 읽은 부분: 4.3 Real-world Weather Generation (+ 관련된 4.2(3), 5장 Realistic Constraints)

### 원문 요점 (4.3절)

| 항목 | 내용 |
|---|---|
| 날씨 출처 | OpenWeather API ("history, and current, short-term, and long-term weather forecasts at any location") |
| 조회 입력 | 도시 좌표 `coor = (latitude, longitude)`, 날짜·시각 `(d, t)` → Unix timestamp |
| 구조 | `G_R : (coor; d, t)_R → W_R` (실제 날씨 조회), `M_COOR : coor_R → coor_S` (좌표 매핑, HD 지도 사용), `M_T : (d,t)_R → (d,t)_S` (시각 매핑, LGSVL 자체 지원), `M_COOR,T : W_R → W_S` (날씨 값 매핑) |
| 사용 파라미터 | `W_S = {cloudiness, rain, fog, wetness}` — 시뮬레이터(LGSVL)가 이 4개만 조작 가능하기 때문 |
| 제외 파라미터 | temperature, pressure, wind 등. 이유: "due to the limitation of the simulator" (설계상 배제가 아니라 시뮬레이터 한계) |
| 변환 예시 (본문에 명시된 유일한 식) | 구름양: 실제 0%~100% → 시뮬레이터 0~1, "1 is the maximum intensity of cloudiness, which is equal to 100%" |
| 날씨 변화 | "we decide not to control the change of weather conditions" — 날씨를 에이전트가 바꾸지 않고 실제 값을 그대로 넣음 |

### 원문 요점 (4.2절 (3): 단계 구분)

- Cloudiness 5단계: clear [0,11%], few (11,25%], scattered (25,51%], broken (51,84%], overcast (84,100%]
- Rain / Fog / Wetness: 각각 5단계, 20% 간격 ([0,20], (20,40], (40,60], (60,80], (80,100]%)
- **논문에 없음:** 강수량 mm/h → rainLevel(%) 변환식, fog·wetness의 실측값 → level 변환식.

### 원문 요점 (5장: Realistic Constraints, 1시간 내 변화 한계)

| 값 | 1시간 내 최대 변화 |
|---|---|
| rain level | 20% |
| cloudiness level | 25% |
| fog level | 10% |
| wetness level | 5% |
| time of day | 시뮬레이션 시간 이하로 흐름 |

### 이 프로젝트에 적용

- 같은 구조 `G_R`(조회) → `M`(변환)을 쓰되 API는 **기상청 단기예보 조회서비스**로 바꾼다.
  좌표 매핑 `M_COOR`는 HD 지도 대신 위경도 → 기상청 5km 격자(nx, ny) 변환으로 한다.
- 화면용 값(구름양, 비 밀도, 밝기)은 논문처럼 0~1로 정규화한다. 구름양은 기상청 SKY 코드 → 0~1.
- mm/h → 0~1 변환식은 논문에 없으므로 직접 정하고 `docs/assumptions.md`에 가정으로 기록한다.
- **논문과 다른 점:** 바람을 다룬다(캐노피 로봇에 핵심). 물리 계산은 정규화값이 아니라 실제 단위(m/s, mm/h).
- 5장의 1시간 변화 한계는 3단계 무작위 날씨를 "말이 되게" 만드는 참고로 쓸 수 있다(적용 여부는 3단계에서 결정).
- 제외: 자율주행차, DQN 테스트 생성, HD 도시 지도, LGSVL.

---

## 논문 2: WAND

- 제목: *WAND: Learning Robust Navigation under Complex Wind Disturbances and Dense Obstacles for Quadrotors* — **일치 확인**
- 저자: Zhonghan Tang, Chenhui Li, Shuai Liang, Zhongrui You, Jianan Li, Bin Zhao, Zhigang Wang, Xuelong Li
- arXiv:2610.11809v1 [cs.RO], 2026-10-08
- 읽은 부분: III-C Simulation and Training Setup — Wind-Profile Generation, 식 (16)~(19)

### 원문 요점

- 세계 좌표계 바람 속도 `v_w^W(t)`의 해석적 프로파일 4종. 공간적으로 균일하고 시간에만 의존.
- **"its type and parameters are resampled at each episode reset"** — 에피소드마다 *종류*와 값을 모두 새로 뽑음.
- 세기는 스칼라 A, 방향은 단위벡터 `d^W = [dx, dy, dz]ᵀ`, ‖d‖₂ = 1 (3차원).

| 식 | 이름 | 형태 |
|---|---|---|
| (16) | 일정한 바람 | `v_const(t) = A · d` |
| (17) | 난류 | `v_turb(t) = Σ_{i=1..n} A_i sin(ω_i t + φ_i) d_i` (성분마다 방향 d_i 독립) |
| (18) | 돌풍 | 도착 시각 {t_ℓ}: 비율 λ의 균질 포아송 과정. `τ_ℓ = (t − t_ℓ)/T_gust`, `c_{α,β} = max_{0≤u≤1} u^{α−1}(1−u)^{β−1}`. `v_gust,ℓ(t) = (A / c_{α,β}) · τ^{α−1}(1−τ)^{β−1} · d`, 0≤τ≤1일 때만, 그 외 0. 동시에 켜진 펄스는 더함. 정규화로 A가 돌풍 최대 풍속이 됨 |
| (19) | 혼합 | `v_mix(t) = Σ_{k∈{const,turb,gust}} w_k v_k(t)`, `w_k = u_k / Σ_j u_j`, `u_k ~ U(0,1)` |

| 파라미터 (학습용) | 값 |
|---|---|
| V_max | 15 m/s |
| n (사인파 수) | 8 |
| λ (돌풍 발생률) | 0.2 s⁻¹ |
| 일정한 바람·돌풍 세기 A | U(0.5·V_max, V_max) |
| 난류 성분 세기 A_i | U(0.5·V_max/n, V_max/n) |
| ω_i | U(0.5, 1.5) rad/s |
| φ_i | U(0, 2π) |
| T_gust | U(2, 8) s |
| α / β | U(3, 5) / U(5, 8) |
| 방향 d, d_i | 무작위로 뽑아 단위 길이로 정규화 |
| 평가 | 학습에 쓰지 않은 별도 혼합 바람 데이터셋 |

- **논문에 없음:** 방향 벡터를 뽑는 분포(구면 균일인지 등), 4종류 중 하나를 고르는 확률.

### 이 프로젝트에 적용

- 바람 생성 방식(식 16~19)만 쓴다. 드론 제어, TCN 추정기, 장애물 회피, Isaac Sim은 제외.
- 풍속 범위는 논문의 V_max=15 대신 3단계 설정(평균 0~12 m/s, 순간 상한 20 m/s)을 따른다.
- 종류 선택: 논문처럼 에피소드마다 {const, turb, gust, mix} 중 하나를 뽑는 것을 기본으로, config로 "항상 mix" 가능. (사용자 승인 2026-12-28)
- 방향: 지상 로봇이므로 수평 방향(dz=0)을 기본으로, 수직 성분은 config 옵션. (사용자 승인 2026-12-28)
- 종류 선택 확률은 논문에 없으므로 균등(각 1/4)으로 두고 가정으로 기록.
- 평가에 학습과 다른 시드의 날씨를 쓰는 방식은 6단계에 적용.
