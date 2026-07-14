# CF-KIST — Q1 저널 타겟 종합 정리 (Contribution · 차별화 · 실험 · 로드맵)

> 목적: "되게 만드는 디버깅" 단계를 넘어 **무엇을 신규 기여로 내세우고 / 무엇과 차별화하고 / 어떤 baseline·ablation·지표로 증명할지**를 한 문서로 고정한다. 이게 논문 뼈대(Abstract → Related Work → Method → Experiments)다.
> 최종 업데이트: 2026-06-23

---

## 0. 한 줄 포지셔닝

> **"MPC의 예측–평가–선택 구조를 학습 정책 안에 내재화하여, 반사실(counterfactual) 후보의 *결과*를 보고 제어를 고르는 — 빠르고, 해석가능하며, 안전성이 검증가능한 레이싱 플래너."**

- 경쟁 축: ~~SOTA 성능 경쟁~~ ❌ → **해석가능성 + 안전 마진 + 모델 구조 내재화** ✅
- "또 하나의 end-to-end 플래너"로 싸우면 진다. **검증가능성**으로 차별화한다.

---

## 1. 신규 기여 (리뷰어가 인용할 문장)

### C1 (메인) — MPC 구조를 내재화한 Consequence-aware counterfactual control
제어를 직접 회귀(블랙박스)하지 않는다. **MPC와 동일한 미분가능 bicycle model을 네트워크에 내장**(`kinematic_forward`)하고, 후보 행동들을 그 동역학으로 **rollout → 각 후보의 결과(궤적·충돌위험·경계이탈·진행도)를 평가 → 결과 기반으로 선택**한다.
→ 즉 **MPC가 하던 "예측–평가–선택"을 학습형 정책으로 옮긴 것.** "imitation"이 아니라 "결과를 보고 고른다"를 목적함수로 정식화.

### C2 — 고정 perturbation → 학습된/연속 counterfactual set
현재 손으로 박은 7개(±ε) 한계 제거. 후보를 **상황별 네트워크 생성** 또는 **안전·진행 의미를 가진 구조적 set + 연속 가중**으로 확장 → 큰 회피까지 표현. (지금은 u_inter 주변 좁은 hull에 갇혀 pert≈0)

### C3 — 검증가능한 해석가능성
각 후보가 사람이 읽는 의미(감속/좌·우 회피/추월)를 갖고, 선택 weight가 **"왜 그 행동인지"를 사후 설명**. 안전 개입을 정량 audit 가능 — 블랙박스에 없는 속성.

> **C1이 본체, C2는 C1을 가능케 하는 방법, C3는 차별화 축.** 하나의 스토리: *결과를 평가 → 선택 → 그 선택을 설명*.

---

## 2. 선행연구와의 차별 (Related Work에서 못 박을 것)

| 선행 계열 | 그들 | 우리 차별점 |
|---|---|---|
| **MPC-as-expert 모방** (GPS, MPC-Net, Learning-by-Cheating) | 느린 MPC를 빠른 NN으로 distill | "모방"이 아니라 **MPC의 동역학·평가 구조를 정책에 내재화** + 결과기반 선택 |
| **Differentiable MPC** (Amos et al.), Deep MPC | MPC 최적화를 미분가능하게 풀거나 근사 | 최적화를 푸는 게 아니라 **이산 counterfactual 후보 + 결과평가 선택 + 해석가능 weight** |
| **End-to-end 플래너** (PlanT, TransFuser++, Hydra-MDP) | 블랙박스 회귀/스코어링 | **물리 동역학 내장 + 검증가능 해석가능성 + 안전 마진 정량화** |

> 핵심 한 문단: *"우리는 MPC를 모방하지도(C-against-1), MPC 최적화를 미분하지도(C-against-2) 않는다. MPC의 model-based 예측–평가 구조만 정책에 상속하고, 선택을 학습한다."*

---

## 3. 방법 업그레이드 (현재 → 논문용)

| 요소 | 현재 | 논문 타겟 | 기여 |
|---|---|---|---|
| Counterfactual set | 고정 7개 ±ε | 학습 생성 / 연속 가중 + 안전 의미 | C2 |
| 선택 목적함수 | softmax(imitation) | **consequence score**(충돌위험+경계+진행+편안함)로 평가→선택 | C1 |
| 동역학 내장 | bicycle model rollout ✔ | 그대로 + 정식화 강조 | C1 |
| 안전 항 | boundary loss만 | 후보별 **충돌위험/TTC** 명시 평가 | 안전 마진 |
| GT 가속도 | 실제 a_long_real ✔(완료) | 그대로 | (setup 품질) |
| 해석가능성 | weight 로깅 | 후보별 결과·선택 근거 시각화/지표 | C3 |

> 핵심 이동: **loss를 "imitation" → "imitation + consequence-based selection"으로.** 이게 method novelty 본체.

---

## 4. 실험 설계 (Q1을 가르는 부분)

### 4.1 평가 범위 — 단일 트랙은 즉사
- **트랙 ≥ 3개** (Track01 + 최소 2개, 곡률 분포 다양).
- **시나리오**: 정적 장애물 / 저·고속 NPC / 정면·측면 / 다중 NPC 밀집 / 추월 요구.
- (가능시) 다른 town·시드로 **held-out 일반화** 분리.

### 4.2 Baseline (강하게)
- **PlanT** (우리 백본 원본) — delta 입증 기준.
- **TransFuser++ / Hydra-MDP 류** ≥1.
- **no-CF 회귀판** (CF 모듈 제거) — 내부 ablation 겸 baseline.
- **MPC**(데이터 수집기) — 상한선 참조.

### 4.3 Ablation — CF 모듈 효과를 *분리* 입증 (논문 핵심 표)
| 변형 | 검증 |
|---|---|
| full | 최종 성능 |
| − consequence selection (imitation만) | **C1** |
| − 학습 perturbation (고정 7개) | **C2** |
| − GRU (mean-pool) | 시간정보 인코딩 |
| − 안전 항 | 안전 마진 |
| − Phase-2 (u_inter만) | 2-phase 정당성 |

### 4.4 지표
- **성능**: 완주율, lap time, route completion, 속도.
- **안전(핵심)**: 충돌률, 최소 TTC, 경계위반율, infraction score.
- **물리/승차감**: jerk, ay 위반율.
- **해석가능성**: 위험상황에서 회피/감속 선택 정밀도, weight 엔트로피.
- **통계**: 시드 ≥ 3, 평균±표준편차, 유의성.

### 4.5 정성 그림
- 위험 상황에서 7후보 궤적 + 선택 weight + 결과 점수 오버레이("왜 이 행동인지" 한 장).
- baseline 충돌 vs ours 회피 나란히.

---

## 5. 리스크 & 선제 방어

| 리뷰어 공격 | 대응 |
|---|---|
| "그냥 PlanT + 모듈" | C1 ablation(full vs imitation-only)로 delta 정량화 |
| "MPC 모방일 뿐" | "모방 아님 — 구조 내재화 + 결과선택" (2절) |
| "differentiable MPC 아니냐" | "최적화 푸는 게 아니라 후보 결과 선택" (2절) |
| "왜 counterfactual이냐" | MPC 예측–평가–선택을 학습형으로 정식화 |
| "단일 트랙·시뮬" | 다중 트랙 + held-out |
| "SOTA냐" | 성능 동급 + **안전/해석 우위**로 프레임 |

---

## 6. 마일스톤 (현재 위치 표시)

1. **M1 — 기본 동작 확정 ◀ 현재** *(기여 아님, 통과 조건)*
   - 새 데이터(real accel)로 재학습 → **한 바퀴 완주 + 회피 확인**.
   - 완료 기준: 멈추지 않고 1랩 + NPC 횡회피.
   - 리스크: 정지직전 OOD 브레이크 고착(speed=0, a=−6.42) 잔존 가능 → 안 되면 추론측 최소속도 floor 등 +1일.
2. **M2 — Method novelty 구현** *(논문 본체, 최대 레버)*
   - consequence selection 목적함수(C1) + perturbation 확장(C2).
   - 먼저 `full vs imitation-only` 두 줄 ablation으로 효과 확인.
3. **M3 — 평가 인프라**: 트랙 2개 추가 + baseline(PlanT, no-CF) 동일 프로토콜 + 지표 자동화(충돌/TTC/완주).
4. **M4 — 본 실험**: ablation 표 + 시드 3 + 통계 + 정성 그림.
5. **M5 — 집필**: C1~C3 중심 Method/Experiments + 한계·일반화.

> **가장 큰 레버 = M2·M3.** M1 디버깅은 통과 조건일 뿐 기여가 아니다.

---

## 7. 이번 주 발표용 (진행 미팅 기준)

스토리라인:
> **문제**(코너 과속·정지·회피 실패) → **원인 규명**(GT 가속도 2회 차분 노이즈 / 회피는 조향 아닌 횡 offset) → **수정**(실제 CARLA 가속도 GT, 새 회피 데이터 검증) → **결과**(완주 + 회피) → **로드맵**(M2 consequence selection = 핵심 기여 예고)

- 수치 그림: jerk 6.16→0.87, 회피 횡편차 NPC 2.2m vs 평상시 1.1m, GT a std 27→3.5.
- 진행 미팅이면 **M1 + Q1 로드맵 묶음**으로 충분. 저널/심사 발표면 M1만으론 얇음(M2 필요).

---

## 8. 타겟 venue
- 상위: IEEE **T-ITS**(안전/해석 축 강하면), **T-RO**(제어/동역학 정식화 강하면), RA-L(+ICRA/IROS), IJRR.

---

### 한 문장 요약
> 지금 구조는 *씨앗*이다. **MPC 모방을 "구조 내재화 + 결과기반 선택"으로 각도를 틀고(C1), 고정ε를 학습/연속화하고(C2), 다중 트랙·강baseline·ablation으로 안전/해석 우위를 입증하면(4절)** Q1이 현실이 된다. 코너 감속·회피 디버깅(M1)은 출발선일 뿐이다.
