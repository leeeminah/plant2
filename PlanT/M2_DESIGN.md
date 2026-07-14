# M2 — Consequence-aware Selection 설계 초안

> 목적(C1): Phase-2의 후보 선택을 "imitation"에서 **"후보의 결과(consequence)를 평가해 고른다"**로 바꾼다.
> **원칙: 기존 코드 0줄 수정.** 전부 신규 파일 + opt-in config. 지금 도는 M1 학습/추론 경로 무영향.
> 작성: 2026-06-23 · 상태: 초안(검토 후 .py 생성)

---

## 0. 비침습 구조

| 신규 파일 | 역할 | 기존 파일 영향 |
|---|---|---|
| `m2_consequence.py` | 후보 재rollout + 결과점수 + selection loss (순수 함수) | 없음 (import만) |
| `lit_module_m2.py` | `LitKIST_CF` 상속, `_step`에 consequence 항 추가 | 없음 (상속) |
| `config/model/PlanT_cf_m2.yaml` | PlanT_cf 확장 + 새 플래그 | 없음 (별도 config) |

실행: `python lit_train_race_cf.py model=PlanT_cf_m2` — 이때만 M2 동작. `model=PlanT_cf`는 그대로 M1.

### 핵심 제약과 우회
`model.forward`는 후보별 궤적 `cf_trajs (B,K,T,2)`를 반환하지 않는다(내부에만 존재).
→ 반환되는 `u_inter`(B,T,2) + `model.perturbations`(K,2 버퍼) + `batch`의 `input_ego_speed`/`input_Fyf`로 **새 모듈에서 K개 후보를 동일 동역학으로 재구성**한다. `kinematic_forward`는 import. (비용: 7개 작은 적분, 저렴)

---

## 1. 후보 재구성 (m2_consequence.py)

```python
import torch
from model_race_counterfactual import kinematic_forward  # import, 수정 X

def rollout_candidates(u_inter, perturbations, ego_speed, Fyf=None):
    """
    u_inter:      (B, T, 2)  Phase-1 제어 [a, δ]  (forward 반환)
    perturbations:(K, 2)     model.perturbations 버퍼
    ego_speed:    (B,)       batch['input_ego_speed']
    Returns: cf_trajs (B, K, T, 2)  — model 내부와 동일
    """
    B, T, _ = u_inter.shape
    K = perturbations.shape[0]
    ego_state = torch.zeros(B, 4, device=u_inter.device, dtype=u_inter.dtype)
    ego_state[:, 3] = ego_speed.to(u_inter.dtype)
    u_cand = u_inter.unsqueeze(1) + perturbations.view(1, K, 1, 2)   # (B,K,T,2)
    trajs = [kinematic_forward(ego_state, u_cand[:, k], Fyf=Fyf) for k in range(K)]
    return torch.stack(trajs, dim=1)   # (B,K,T,2)
```

> model.forward의 후보 생성([model:295-302](model_race_counterfactual.py#L295-L302))과 **동일 식**이므로 train/inference 정의 일치. detach 정책은 §4 참고.

---

## 2. 결과 점수 (consequence score)

후보 k의 **비용 score_k (낮을수록 좋음)** = 충돌위험 + 경계이탈 − 진행.
모두 후보 궤적(ego-frame)에서 미분가능하게 계산. shape (B, K).

### 2.1 충돌 위험 (collision risk)
NPC 박스(`x_objs`: [type,x,y,yaw,spd,w,l], ego-frame)를 horizon 동안 등속 전파 후, 후보 궤적 점과의 거리로 soft penalty.

```python
def collision_risk(cf_trajs, npc_xy, npc_vel, dt=0.1, safe_r=4.0, beta=2.0):
    # cf_trajs (B,K,T,2), npc_xy (B,M,2), npc_vel (B,M,2)
    B,K,T,_ = cf_trajs.shape
    t = torch.arange(1, T+1, device=cf_trajs.device).view(1,1,T,1) * dt
    npc_fut = npc_xy[:,None,:, :] + npc_vel[:,None,:,:]*0   # (B,1,M,2) 등속이면 t 곱
    # 거리: (B,K,T,M)
    d = torch.cdist(cf_trajs.reshape(B,K*T,2), npc_xy).reshape(B,K,T,-1)
    pen = torch.nn.functional.softplus(beta*(safe_r - d))   # 가까울수록 ↑
    return pen.amax(dim=-1).sum(dim=-1)                     # (B,K) 시간합·최근접NPC
```
*(NPC 전파는 초안에선 정지/등속 옵션. yaw·speed로 미래위치 propagate 권장 — §6.)*

### 2.2 경계 이탈 (boundary)
centerline 대비 횡편차가 `lateral_limit` 초과분 제곱합. lit의 `_boundary_loss` 로직 재사용(후보축 K 추가).

```python
def boundary_cost(cf_trajs, centerline, lat_limit=6.0):
    # centerline (B,T,3)[x,y,yaw] → 각 후보점의 횡편차 e_lat
    # violation = relu(|e_lat| - lat_limit); return (B,K) 제곱합
```

### 2.3 진행 (progress, 보상 → 음수 비용)
후보 종점이 route 방향으로 얼마나 전진했나. 종방향 투영 또는 누적 arc-length.

```python
def progress_reward(cf_trajs, route_dir):  # route_dir (B,2) 단위벡터
    disp = cf_trajs[:,:,-1,:] - cf_trajs[:,:,0,:]   # (B,K,2) 종점변위
    return (disp * route_dir[:,None,:]).sum(-1)     # (B,K) 전진거리
```

### 2.4 종합
```python
score = w_col*collision_risk + w_bnd*boundary_cost - w_prog*progress_reward  # (B,K)
```
가중치 `w_col, w_bnd, w_prog`는 config. 초기 제안: 1.0 / 0.3 / 0.1 (충돌 최우선).

---

## 3. Selection Loss

모델의 softmax `weights (B,T,K)`가 **저비용 후보에 질량을 두도록** 학습.
시간축 T는 평균(또는 t=0만). 두 방식:

**(A) Expected-cost (권장, 정책-그래디언트 유사·완전 미분):**
```python
w = weights.mean(dim=1)                    # (B,K)  후보별 평균 선택확률
L_cons = (w * score.detach()).sum(-1).mean()   # 기대 비용 최소화
```
- `score.detach()`: **선택(Phase-2 weights)만 consequence로 학습.** Phase-1(u_inter)은 MPC-imitation anchor로 보존 → 변수 통제 + collapse 방지.

**(B) Soft-target CE (대안):**
```python
target = torch.softmax(-score.detach()/tau, dim=-1)   # 저비용=고확률
L_cons = -(target * torch.log(w+1e-8)).sum(-1).mean()
```

> 기존 imitation loss(inter/final action·traj, improve, boundary)는 **그대로 유지**하고 `L_cons`만 가산. u_final은 여전히 waypoints(회피 포함) 모방 + 선택은 결과기반 → "consequence-aware"가 명시화됨.

---

## 4. lit 통합 (lit_module_m2.py)

```python
from lit_module_counterfactual import LitKIST_CF
from m2_consequence import rollout_candidates, consequence_score, selection_loss

class LitKIST_CF_M2(LitKIST_CF):
    def __init__(self, cfg):
        super().__init__(cfg)
        m = cfg.model
        self.cons_w   = m.get("consequence_weight", 0.0)
        self.sel_mode = m.get("selection_mode", "full")   # full | imitation
        self.cons_cfg = dict(w_col=m.get("w_col",1.0), w_bnd=m.get("w_bnd",0.3),
                             w_prog=m.get("w_prog",0.1))

    def _step(self, batch):
        out = super()._step(batch)                 # 기존 손실 전부 (M1 동일)
        if self.sel_mode == "imitation" or self.cons_w == 0:
            return out                             # ← ablation: consequence OFF
        # weights/u_inter 확보 위해 forward 1회 (초안: 단순·비침습)
        u_inter, _, _, _, _, weights = self(batch)
        cf = rollout_candidates(u_inter, self.model.perturbations,
                                batch["input_ego_speed"], batch.get("input_Fyf"))
        score  = consequence_score(cf, batch, **self.cons_cfg)   # (B,K)
        L_cons = selection_loss(weights, score)
        out["loss_all"] = out["loss_all"] + self.cons_w * L_cons
        out["consequence"] = L_cons.detach()
        return out
```

- `selection_mode="imitation"` → **imitation-only (ablation baseline)**, consequence 완전 OFF.
- `selection_mode="full"` → consequence 가산.
- forward 2회 비용은 초안 단순화. M2 검증 후 model.forward에 cf_trajs 반환 1줄 추가로 단일화(그때 기존코드 1줄 손댐).

---

## 5. Config (PlanT_cf_m2.yaml)

```yaml
defaults: [PlanT_cf]          # M1 config 전체 상속
# ── M2 추가 플래그 ──
consequence_weight: 0.5       # L_cons 가중 (ablation시 0)
selection_mode:    full       # full | imitation
w_col:  1.0                   # 충돌위험
w_bnd:  0.3                   # 경계이탈
w_prog: 0.1                   # 진행보상
safe_r: 4.0                   # 충돌 안전반경(m)
tau:    0.5                   # soft-target 온도(방식 B)
```

---

## 6. Ablation 매핑 (논문 §4.3)

| 변형 | 설정 | 검증 |
|---|---|---|
| full | `selection_mode=full, consequence_weight=0.5` | C1 최종 |
| imitation-only | `selection_mode=imitation` | **C1 효과 분리** |
| w/o collision | `w_col=0` | 충돌항 기여 |
| w/o progress | `w_prog=0` | 진행항 기여 |

> 핵심 표 한 줄: **full vs imitation-only**가 "결과기반 선택"의 효과를 단독 입증.

---

## 7. 리스크 / TODO
- **NPC 미래전파**: 초안은 현재위치. yaw·speed로 horizon propagate해야 충돌위험 정확(§2.1). batch에 npc_vel 필요 → x_objs[...,4](speed)·[...,3](yaw)로 구성.
- **score 스케일**: collision/boundary/progress 단위 상이 → 정규화 or 가중 튜닝 필요. 학습 전 분포 점검.
- **detach 정책**: score.detach()로 Phase-1 보존이 기본. 만약 Phase-1까지 consequence로 밀고 싶으면 detach 해제(단 변수통제 약화).
- **forward 2회**: 초안 허용. 최적화는 M2 검증 후.
- **t축 처리**: weights.mean(T) vs t=0만 — 실주행은 t=0 제어만 인가되므로 t=0 가중도 실험.

---

### 한 줄 요약
> 기존 imitation은 그대로 두고, **새 모듈에서 후보를 재rollout→결과점수(충돌·경계·진행)→softmax weights가 저비용 후보를 고르도록 L_cons만 가산**한다. 상속·신규config로 **기존 코드 0줄 수정**, ablation은 `selection_mode` 플래그 하나.
