"""
M2 — Consequence-aware candidate selection (loss-side only)
=============================================================
Phase-2 softmax weight를 "imitation"이 아니라 "후보별 결과(consequence) 점수"로
학습시키는 항을 제공한다. 모델 forward는 안 건드리고(추론 코드 무영향), lit_module의
_step에서 u_inter + perturbations로 K개 후보를 재-rollout하여 score를 계산한다.

score_k = w_col·충돌위험 − w_prog·진행   (낮을수록 좋음)
L_cons  = Σ_k softmax(weight)_k · score_k.detach()   (기대비용, NPC 프레임만)
  → softmax가 저비용(=충돌 적고 전진하는) 후보로 쏠리게 강제 → NPC 회피 선택.
"""
import torch
import torch.nn.functional as F
from model_race_counterfactual import kinematic_forward


def rollout_candidates(u_inter, perturbations, ego_speed, Fyf=None):
    """u_inter(B,T,2) + K개 고정 perturbation → 각 후보 궤적 (B,K,T,2).
    model.forward 내부 cf_trajs와 동일 식(같은 kinematic_forward)."""
    B, T, _ = u_inter.shape
    K = perturbations.shape[0]
    ego_state = torch.zeros(B, 4, device=u_inter.device, dtype=u_inter.dtype)
    ego_state[:, 3] = ego_speed.to(u_inter.dtype)
    u_cand = u_inter.unsqueeze(1) + perturbations.view(1, K, 1, 2).to(u_inter.dtype)
    trajs = [kinematic_forward(ego_state, u_cand[:, k], Fyf=Fyf) for k in range(K)]
    return torch.stack(trajs, dim=1)   # (B,K,T,2)


def consequence_score(cf_trajs, batch, w_col=1.0, w_prog=0.0, safe_r=4.0, beta=3.0,
                      w_bnd=0.3, lat_limit=6.0, dt=0.1):
    """후보별 결과 비용 (B,K). 낮을수록 좋은 후보.
       충돌위험: 후보궤적 점 vs NPC(미래 전파) 거리 → softplus(safe_r-dist).
       경계이탈: 후보가 centerline에서 lat_limit 넘게 벗어나면 벌점 (트랙 밖 회피 방지).
       진행(보상): w_prog>0이면 전방거리 보상 (옵션, 정지 회피용)."""
    B, K, T, _ = cf_trajs.shape
    device = cf_trajs.device

    # ── 충돌 위험 (NPC가 score에 들어오는 핵심 고리) ──
    if "x_objs" in batch and "idxs" in batch:
        idxs = batch["idxs"].long()                  # (B, M)
        obj = batch["x_objs"][idxs]                  # (B, M, 7) [type,x,y,yaw(deg),spd(km/h),w,l]
        npc_xy0 = obj[..., 1:3]                       # (B, M, 2) ego-frame 현재위치
        valid = batch["idxs"] > 0                     # (B, M)
        # NPC 미래 전파 (등속): 속도(km/h→m/s) + 상대heading(deg→rad)
        spd = obj[..., 4] / 3.6                       # (B, M) m/s
        yaw = obj[..., 3] * (3.141592653589793 / 180.0)
        vx = spd * torch.cos(yaw); vy = spd * torch.sin(yaw)   # (B, M)
        t = torch.arange(1, T + 1, device=device, dtype=cf_trajs.dtype) * dt   # (T,)
        npc_x = npc_xy0[..., 0:1] + vx.unsqueeze(-1) * t        # (B, M, T)
        npc_y = npc_xy0[..., 1:2] + vy.unsqueeze(-1) * t
        npc_pos = torch.stack([npc_x, npc_y], dim=-1)          # (B, M, T, 2)
        # 거리: cf_trajs(B,K,T,2) vs npc_pos(B,M,T,2) — 같은 시간 t에서
        diff = cf_trajs.unsqueeze(2) - npc_pos.unsqueeze(1)    # (B,K,M,T,2)
        dist = diff.norm(dim=-1)                                # (B,K,M,T)
        dist = dist.masked_fill(~valid[:, None, :, None], 1e6)
        risk = F.softplus(beta * (safe_r - dist))              # 가까울수록 ↑
        collision = risk.amax(dim=2).amax(dim=-1)              # (B,K) 최근접(NPC·시간 통틀어 가장 가까운 순간)
        collision = collision / F.softplus(torch.tensor(beta * safe_r))  # [0,1] 정규화(직격=1)
    else:
        collision = torch.zeros(B, K, device=device)

    score = w_col * collision                                  # (B,K)

    # ── 경계 이탈 (트랙 밖으로 튀는 회피 후보 벌점) ──
    if w_bnd > 0 and "centerline" in batch:
        cl = batch["centerline"][..., :2]                      # (B, Tc, 2)
        d = torch.cdist(cf_trajs.reshape(B, K * T, 2), cl)     # (B, K*T, Tc)
        d = d.reshape(B, K, T, -1).min(dim=-1)[0]              # (B,K,T) centerline까지 최단거리
        boundary = F.relu(d - lat_limit).pow(2).mean(dim=-1)   # (B,K) 이탈 시간평균(정규화)
        score = score + w_bnd * boundary

    # ── 진행(추월) 보상 — "박지 말고 지나가라" ──
    #   forward 도달거리를 직진기준속도로 정규화([~0,1.3]) → collision[0,1]과 균형.
    #   브레이크-팔로우(낮은 progress)보다 옆으로 돌아 전진하는 후보를 선택하게 만든다.
    if w_prog > 0:
        fwd = cf_trajs[:, :, -1, 0]                            # (B,K) 전방 도달거리
        if "input_ego_speed" in batch:
            scale = (batch["input_ego_speed"].to(fwd.dtype) * dt * T).clamp(min=5.0)  # (B,) 직진기준
            progress = fwd / scale.unsqueeze(-1)
        else:
            progress = fwd / 30.0
        # safe gate: 충돌위험 있는 후보엔 progress 안 줌 → 정면NPC에 "가속돌진" 방지.
        #   안전(collision 낮음) 후보들 사이에서만 전진 보상 → 옆으로 돌아 추월 유도.
        safe_gate = torch.sigmoid((0.3 - collision) * 8.0)    # collision<0.3(≈3m이상)일때만 ≈1
        score = score - w_prog * progress * safe_gate         # 안전+전진 후보 우대
    return score


def selection_loss(weights, score, has_npc):
    """기대비용 = Σ_k softmax(weight)_k · score_k.detach().  NPC 프레임만 평균.
       score.detach() → Phase-2 선택(weight)만 consequence로 학습, Phase-1은 anchor 유지."""
    w = weights.mean(dim=1)                          # (B,K) horizon 평균 선택확률
    per = (w * score.detach()).sum(-1)               # (B,)
    hn = has_npc.float()
    return (per * hn).sum() / hn.sum().clamp(min=1.0)
