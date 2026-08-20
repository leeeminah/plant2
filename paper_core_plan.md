# Paper Direction — Transformer BC from a Constrained NMPC Expert (IEEE Access)

> 최종 갱신: 2026-08-19. 지금까지 확정된 논문 방향 요약.

## 제목
**Transformer-Based Behavior Cloning From a Constrained NMPC Expert for Autonomous Racing**
- 고려: `...for Real-Time Autonomous Racing`(payoff 강조) 또는 부제 `Inheriting Constraint-Aware Behavior: ...`
- ⚠️ 의문형 제목 금지 (긍정 프레임인데 "한계 분석"처럼 읽힘)

## 프레이밍 (긍정 "모방 품질")
논문 정체성 = **"한계 분석"이 아니라 "constrained NMPC expert를 잘 모방하는 Transformer 제어기 설계·검증"**.
스토리 = "NMPC가 생성한 제약 기반 control horizon을 BERT Transformer가 open-loop·closed-loop서 얼마나 정확히 모방하나".

**"모방을 잘한다" 4정의 (= evaluation 4축):**
1. open-loop control horizon 높은 정확도 모방 (accel/steering pred error)
2. closed-loop서 expert와 유사한 laptime·lateral tracking
3. 제약 직접 안 풀어도 constraint-aware 거동 상당부분 재현
4. online opt 없이 일정 inference time 실시간

## 핵심 지표 (metric)
- **제약 위반율 = ay_kin = v²·tan(δ)/L (applied δ)** ← 헤드라인
- ✅ `ay_kin` 로그 필드 = 재계산과 일치 → 이걸 표준으로
- ❌ `funnel_viol` 플래그 = 버그(항상 True), 안 씀
- ❌ racetrack summary "kinematic ay" = idx200서 필드와 불일치(commanded δ 추정), 안 씀

## Contributions
1. **Frenet constrained NMPC expert** (횡가속도·트랙 경계·friction ellipse) → 제약 기반 데이터 생성
2. **BERT-style Transformer/GRU BC policy** → NMPC 20-step control horizon 모방 (route+차량상태 → a·δ seq)
3. **open+closed loop 평가로 "높은 정확도 모방" 입증** + **입력 설계·demonstration 커버리지·targeted 증강이 상속 충실도(위반율)를 높임** 분석
4. **NMPC solver → ~7ms feedforward 실시간** + 정확도–제약만족–연산속도 trade-off

## 핵심 결과 (idx394 완주, ay_kin metric)

| 모델 | ay_kin 위반 | 실측 ay | 완주 | 비고 |
|---|---|---|---|---|
| ① start-only | 9.1% | 1.1% | ✓ | baseline |
| **diverse** | **4.7%** | **0%** | ✓ | 커버리지가 위반 절반↓ |
| **diverse + DAgger** | **?** (학습 예정) | ? | ? | targeted 증강 |

- ⭐ **커버리지가 ay 위반 절반 감소 (9.1%→4.7%)** = contribution 3 핵심 발견
- **route-only best** (입력 ablation: +v_ref/+frenet 악화 — covariate shift)
- **~7ms 일정** inference

## 데이터 (Section 3)

**수집**: `collect_frenet_ggv17_corner.py` (Frenet constrained NMPC expert, 4-corner box + friction ellipse)
- diverse: 전구간 다양 스폰(offset/heading, v=0) 400 route
- DAgger: 위반구간 200~400m 前 스폰 → save_s 구간만 저장 (`--dagger`)

**필터**:
- diverse = **프레임 단위**(`validate_dataset.py --delete`): full-lap이라 코너마다 marginal 이탈 → route단위면 ~90% 날아감
- DAgger = **route 단위**(`filter_dagger_routes.py`): 짧은 save구간이라 이탈 적음

**학습 데이터 통계 (필터 후, 완전 clean):**
| ay 위반 | δ funnel | 트랙 이탈(4-corner) | friction ellipse | infeasible |
|---|---|---|---|---|
| 0% | 0% | 0% | 0% | 0% |
> 각주: raw 트랙이탈 ~0.17%(kinematic-model↔physics 갭, <0.16m) → 프레임단위 제거. infeasible route 1개(>9) → route단위 제거.

## DAgger targeted 증강 파이프라인
1. `extract_violation_regions.py <추론로그>` → 위반 s 구간 추출
2. `collect_frenet_ggv17_corner.py --dagger` → 위반 前 스폰, at-speed 진입, save_s만 저장
3. `filter_dagger_routes.py` → 트랙이탈·ay·ellipse·infeasible 있는 route drop
4. diverse에 병합 → 재학습 → 재추론
> 발견: 위반은 **고속(중곡률) 코너**에 집중(ay가 δ오차에 v²로 민감), 고곡률(저속)은 만족. region 2는 언덕(z변화)이라 spawn 뒤로 빼서 재수집.

## 목차 (TOC)
- I. Introduction
- II. Related Work (MPC/NMPC racing / Imitation control / Transformer policies)
- III. Constrained NMPC Expert (Frenet model / Constraints / NMPC / Demo 생성)
- IV. Transformer BC Policy (Input / Architecture / Control horizon / Training)
- V. Experiments (Setup / Open-loop 정확도 / Closed-loop / **Constraint inheritance 위반율⭐** / 입력·커버리지·targeted ablation / Compute·real-time / Discussion·Limitations)
- VI. Conclusion

## Open items
- [ ] **DAgger 재학습** → 위반율 (4.7%→?) 확인
- [ ] **① at idx200** robustness 비교
- [ ] 베이스라인 비교(MLP/LSTM) — 리뷰어 방어용 (선택)
- [ ] idx200 = out-dist covariate-shift 한계 삽화 (Limitation)

## 정직 프레이밍
- 4.7%는 "완벽 아니라 상당부분 재현 + speed(7ms) trade-off"
- 실측 ay 0% = 실제 횡가속 안전은 100% (kinematic 위반은 commanded δ funnel)

## 재현성 (Code/Data Availability)
- **코드**: github.com/leeeminah/plant2 (public 전환 + release/tag 권장)
- **데이터**: 7GB → Zenodo(DOI) 또는 Drive, "available on request"
- **환경**: plant2 conda env + **custom CARLA build** (AMG GT racecar + Track01) — 완전 재현은 코드+데이터로
