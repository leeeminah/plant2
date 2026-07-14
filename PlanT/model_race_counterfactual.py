"""
Counterfactual KIST (CF-KIST)

Phase-1: Context Encoding → Intermediate Head → u_inter (a, δ)
CF Gen:  u_inter ± fixed perturbations → K=7 candidates
Rollout: kinematic_forward per candidate → K trajectory hypotheses
Encode:  traj_encoder + mean-pool → K counterfactual tokens
Phase-2: concat(ctx_ctrl, cf_tokens, hist, rest) → Refinement BERT
Final:   Final Head → Δu (residual)
Output:  u_final = u_inter + Δu  (end-to-end, no detach)

Loss targets:
  inter_loss:    L(u_inter,  MPC GT action)
  traj_loss:     L(traj_final, MPC GT trajectory)   ← Phase-2 supervised here
  boundary_loss: centerline-based lateral violation  ← on traj_final
  smooth_loss:   consecutive-step Δu smoothness
"""

import logging

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModel

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
WHEEL_BASE   = 3.0       # Tesla Model 3 (object 데이터 수집 차량) — nogru와 정렬
VEHICLE_MASS = 1845.0    # Tesla Model 3 kg — kinematic Fyf 항

# Loss 정규화 상수 (a/δ 균형용 — 차량 actuator 한계가 아니라 튜닝값. 0621 검증값 유지)
A_MAX = 8.0    # Tesla MPC accel cap (object_v2 |a| max=8.0; 추론 agent도 8.0). AMG는 13. a/A_MAX∈[-1,1]
D_MAX = 1.22   # rad   — max_steer_angle (정규화 = actuator 한계 일치, 차량 무관)


def kinematic_forward(state, controls, Fyf=None, dt=0.1):
    """
    Euler bicycle model (identical to KIST / MPC dynamics).

    Args:
        state:    (B, 4)    [x, y, θ, v]
        controls: (B, T, 2) [a, δ]
        Fyf:      (B,)  or None
    Returns:
        traj: (B, T, 2) ego-frame [x, y]
    """
    x, y, theta, v = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
    pts = []
    for t in range(controls.shape[1]):
        a     = controls[:, t, 0]
        delta = controls[:, t, 1]
        if Fyf is not None:
            v_n = torch.clamp(v + dt * (a - torch.sin(delta) * Fyf / VEHICLE_MASS), min=0.0)
        else:
            v_n = torch.clamp(v + dt * a, min=0.0)
        th_n = theta + dt * (v / WHEEL_BASE) * torch.tan(delta)
        x_n  = x + dt * torch.cos(theta) * v
        y_n  = y + dt * torch.sin(theta) * v
        x, y, theta, v = x_n, y_n, th_n, v_n
        pts.append(torch.stack([x, y], dim=-1))
    return torch.stack(pts, dim=1)   # (B, T, 2)


# ──────────────────────────────────────────────────────────────────────────────
class KIST_CF(nn.Module):
    """Counterfactual KIST"""

    def __init__(self, config_net, config_all):
        super().__init__()
        self.config_all = config_all
        self.config_net = config_net

        # ── BERT backbone ──────────────────────────────────────────────
        bert_cfg      = AutoConfig.from_pretrained(config_net.hf_checkpoint)
        self.n_embd   = bert_cfg.hidden_size
        self.n_layers = bert_cfg.num_hidden_layers
        self.model    = AutoModel.from_config(config=bert_cfg)
        self.model.embeddings.word_embeddings = None
        self.model.pooler                     = None

        self.split_layer = config_net.get("split_layer", self.n_layers // 2)
        self.ctrl_len    = config_all.model.waypoints.wps_len   # 15

        # ── Counterfactual config ──────────────────────────────────────
        self.K         = config_all.model.get("n_candidates", 7)
        self.eps_delta = config_all.model.get("eps_delta",    0.05)
        self.eps_a     = config_all.model.get("eps_a",        1.0)

        # nogru 복제: 제어 정규화 제거 (물리 단위 직접, ctrl_scale 버퍼 불필요)
        # Perturbations in PHYSICAL units [m/s², rad]
        eps_d = self.eps_delta   # rad   (0.05)
        eps_a = self.eps_a       # m/s²  (1.0)
        perturbs = torch.tensor([
            [ 0.0,    0.0   ],  # k=0  original
            [ 0.0,   +eps_d ],  # k=1  steer right
            [ 0.0,   -eps_d ],  # k=2  steer left
            [-eps_a,  0.0   ],  # k=3  decelerate
            [+eps_a,  0.0   ],  # k=4  accelerate
            [-eps_a, +eps_d ],  # k=5  decel + steer right
            [-eps_a, -eps_d ],  # k=6  decel + steer left
        ], dtype=torch.float32)  # (K, 2) — physical scale
        self.register_buffer("perturbations", perturbs)

        # ── Input embeddings ───────────────────────────────────────────
        self.route_emb     = nn.Linear(2, self.n_embd)
        self.ego_speed_emb = nn.Linear(1, self.n_embd)

        self.use_target_speed = config_all.model.training.get("input_target_speed", False)
        if self.use_target_speed:
            self.target_speed_emb = nn.Linear(1, self.n_embd)

        # Object tokens
        self.object_types   = 7
        self.num_attributes = 6
        self.tok_emb = nn.ModuleList([
            nn.Linear(self.num_attributes, self.n_embd)
            for _ in range(self.object_types)
        ])

        # Hist tokens (Phase-2 input)
        self.hist_len = config_all.model.training.get("hist_len", 0)
        if self.hist_len > 0:
            self.hist_emb = nn.Linear(4, self.n_embd)

        # ── Action query tokens (learnable) ───────────────────────────
        # nogru(성공)과 동일하게 std=1.0 — 0.02로 초기화하면 초기 attention이 너무 약해
        # ctrl_token이 route/speed/obj에 attend하지 못하고 입력 무시 collapse로 직결된다.
        self.ctrl_token = nn.Parameter(torch.randn(self.ctrl_len, self.n_embd))

        # ── Intermediate Head  (Phase-1) ──────────────────────────────
        self.intermediate_head = nn.Linear(self.n_embd, 2)

        # ── Trajectory encoder (shared across K candidates) ───────────
        # GRU로 시간 순서 인코딩 (mean-pool은 "언제 어디로 가는지" 시간정보 소실 →
        # 회피 후보 구별 불가). 각 후보 궤적(T스텝)을 GRU로 → 마지막 hidden = 1 token.
        self.traj_gru = nn.GRU(2, self.n_embd, batch_first=True)

        # ── Final Head  (Phase-2) → K candidate logits ────────────────
        # residual(Δu) 대신 candidate weight를 예측 → softmax → 가중 perturbation
        # (tanh residual의 gradient-vanishing 포화 문제를 구조적으로 회피)
        self.final_head = nn.Linear(self.n_embd, self.K)

        # ── Dropout ────────────────────────────────────────────────────
        if config_net.get("use_dropout", False):
            self.drop = nn.Dropout(config_net.embd_pdrop)

        # vocab_size: backward-compat placeholder
        precisions = [
            config_all.model.pre_training.get("precision_pos",   4),
            config_all.model.pre_training.get("precision_pos",   4),
            config_all.model.pre_training.get("precision_angle", 4),
            config_all.model.pre_training.get("precision_speed", 4),
        ]
        self.vocab_size    = [2 ** p for p in precisions]
        self.vocab_size[0] = int(
            (1 + config_all.model.training.get("range_factor_front", 1)) / 2
            * self.vocab_size[0]
        )

        logger.info("KIST_CF — parameters: %e", sum(p.numel() for p in self.parameters()))
        logger.info("  split=%d/%d  ctrl_len=%d  K=%d  eps_d=%.3f  eps_a=%.2f",
                    self.split_layer, self.n_layers, self.ctrl_len,
                    self.K, self.eps_delta, self.eps_a)

        self.apply(self._init_weights)
        # tanh(0.5) ≈ 0.46 → 0.46 × A_MAX ≈ 3.7 m/s² 초기 가속
        nn.init.constant_(self.intermediate_head.bias[0], 0.5)
        # final_head bias=0 (_init_weights에서 zero) → 초기 softmax는 uniform

    # ──────────────────────────────────────────────────────────────────
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    # ──────────────────────────────────────────────────────────────────
    def configure_optimizers(self, train_config):
        decay, no_decay = set(), set()
        whitelist = (nn.Linear, nn.Conv2d)
        blacklist = (nn.LayerNorm, nn.BatchNorm2d, nn.Embedding)

        for mn, m in self.named_modules():
            for pn, _ in m.named_parameters():
                fpn = f"{mn}.{pn}" if mn else pn
                if pn.endswith("bias"):
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist):
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist):
                    no_decay.add(fpn)
                elif "_ih_l" in pn or "_hh_l" in pn:   # GRU 게이트 (weight/bias_ih/hh_l0)
                    no_decay.add(fpn)
                elif pn.endswith("_emb") or "_token" in pn:
                    no_decay.add(fpn)

        param_dict   = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0
        assert len(param_dict.keys() - union_params) == 0, (
            f"uncategorized: {param_dict.keys() - union_params}"
        )

        optim_groups = [
            {"params": [param_dict[p] for p in sorted(decay)],
             "weight_decay": train_config.weight_decay},
            {"params": [param_dict[p] for p in sorted(no_decay)],
             "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            optim_groups,
            lr=train_config.learning_rate,
            betas=train_config.betas,
        )

    # ──────────────────────────────────────────────────────────────────
    def _build_tokens(self, batch):
        route_batch = batch["route"]
        B = route_batch.shape[0]

        ctrl_tokens = self.ctrl_token.expand(B, -1, -1)
        route_tok   = self.route_emb(route_batch)
        ego_spd     = self.ego_speed_emb(batch["input_ego_speed"][:, None])[:, None]

        embedding = torch.cat([ctrl_tokens, route_tok, ego_spd], dim=1)

        if self.use_target_speed and "target_speed" in batch:
            tgt_spd   = self.target_speed_emb(batch["target_speed"][:, None])[:, None]
            embedding = torch.cat([embedding, tgt_spd], dim=1)

        if "x_objs" in batch and "idxs" in batch:
            x_objs     = batch["x_objs"]
            batch_idxs = batch["idxs"].long()
            obj_emb    = torch.zeros(
                (*x_objs.shape[:-1], self.n_embd), device=x_objs.device
            )
            for i in range(len(self.tok_emb)):
                mask = x_objs[..., 0] == i
                if mask.any():
                    obj_emb[mask] = self.tok_emb[i](x_objs[mask, 1:])
            obj_tokens = obj_emb[batch_idxs]
            embedding  = torch.cat([embedding, obj_tokens], dim=1)

        return embedding   # (B, N_ctx, n_embd)

    # ──────────────────────────────────────────────────────────────────
    def forward(self, batch):
        """
        Returns:
            u_inter:    (B, T, 2)  Phase-1 intermediate control (a, δ)
            traj_final: (B, T, 2)  kinematic(u_final) ego-frame trajectory
            u_final:    (B, T, 2)  u_inter + Δu  (end-to-end, no detach)
            delta_u:    (B, T, 2)  Δu residual from Phase-2
            None
        """
        B = batch["route"].shape[0]

        # ── 1. Input embedding ──────────────────────────────────────
        embedding = self._build_tokens(batch)
        if self.config_net.get("use_dropout", False):
            embedding = self.drop(embedding)

        # ── 2. BERT position embedding ─────────────────────────────
        x = self.model.embeddings(inputs_embeds=embedding)

        # ── 3. Phase-1: Context Encoding ───────────────────────────
        for layer in self.model.encoder.layer[:self.split_layer]:
            x = layer(x, attention_mask=None)[0]
        x_ctx = x   # (B, N_ctx, n_embd)

        # ── 4. Intermediate Head → u_inter (물리 단위 직접, nogru 복제) ──
        # tanh 제거: nogru처럼 head 출력을 물리 단위 [m/s², rad]로 직접 사용
        u_inter      = self.intermediate_head(x_ctx[:, :self.ctrl_len, :])  # (B, T, 2) 물리
        u_inter_phys = u_inter                     # 이미 물리 단위

        # ── 5. Ego state for kinematic rollout ──────────────────────
        ego_state = torch.zeros(B, 4, device=x.device, dtype=x.dtype)
        ego_state[:, 3] = batch["input_ego_speed"].to(x.dtype)

        Fyf_batch = batch.get("input_Fyf", None)
        if Fyf_batch is not None:
            Fyf_batch = Fyf_batch.to(x.dtype)

        # ── 6. Counterfactual candidate generation ──────────────────
        # perturbations: 정규화 공간 (K, 2)
        # detach 제거: traj_loss가 Phase-1(u_inter)로도 흐르게 한다.
        #   → Phase-1이 "코너에서 조향 안 하면 궤적이 틀어진다"를 학습 (입력 무시 collapse 방지)
        u_base      = u_inter             # (B, T, 2) 물리 단위 — end-to-end
        u_cand_phys = u_base.unsqueeze(1) + self.perturbations.view(1, self.K, 1, 2).to(x.dtype)

        # Rollout each candidate
        cf_traj_list = []
        for k in range(self.K):
            traj_k = kinematic_forward(ego_state, u_cand_phys[:, k], Fyf=Fyf_batch)
            cf_traj_list.append(traj_k)
        cf_trajs = torch.stack(cf_traj_list, dim=1)   # (B, K, T, 2)

        # ── 7. Encode candidates → K tokens (GRU, 시간 순서 보존) ─────
        BK = B * self.K
        _, h_n = self.traj_gru(cf_trajs.reshape(BK, self.ctrl_len, 2))  # h_n: (1, BK, n_embd)
        cf_tokens = h_n[-1].reshape(B, self.K, self.n_embd)             # 마지막 hidden = 후보 요약

        # ── 8. Phase-2 input: [ctrl | cf_tokens | hist | rest] ──────
        x_ctrl = x_ctx[:, :self.ctrl_len, :]
        x_rest = x_ctx[:, self.ctrl_len:, :]

        if self.hist_len > 0 and "hist_traj" in batch:
            hist_tok = self.hist_emb(batch["hist_traj"].float().to(x.device))
            x_aug    = torch.cat([x_ctrl, cf_tokens, hist_tok, x_rest], dim=1)
        else:
            x_aug = torch.cat([x_ctrl, cf_tokens, x_rest], dim=1)

        # ── 9. Phase-2: Refinement ──────────────────────────────────
        for layer in self.model.encoder.layer[self.split_layer:]:
            x_aug = layer(x_aug, attention_mask=None)[0]
        x_ref = x_aug

        # ── 10. Final Head → candidate weights → weighted perturbation ─
        # residual(tanh) 대신 K개 candidate에 대한 softmax weight를 예측한다.
        #   weighted_pert = Σ_k softmax(w)_k · perturbation_k  (perturbation hull 안)
        # softmax는 합=1 제약이라 한 candidate로 쏠려도 유효한 offset → tanh의
        # gradient-vanishing 포화가 구조적으로 없다. u_inter.detach()로 보정은
        # Phase-2만 학습.
        logits  = self.final_head(x_ref[:, :self.ctrl_len, :])        # (B, T, K)
        weights = torch.softmax(logits, dim=-1)                       # (B, T, K)
        weighted_pert = torch.einsum(
            "btk,kc->btc", weights, self.perturbations.to(x.dtype)
        )                                                             # (B, T, 2) 물리 단위
        # nogru 복제: 물리 단위 직접, clamp 제거 (weighted_pert는 perturbation hull 안)
        u_final      = u_inter + weighted_pert                        # (B, T, 2) 물리
        u_final_phys = u_final                                        # 이미 물리 단위

        # ── 11. Final trajectory for loss computation ────────────────
        traj_final = kinematic_forward(ego_state, u_final_phys, Fyf=Fyf_batch)

        # Phase-1 궤적: 후보 k=0 (perturbation 0) = kinematic(u_inter)
        #   nogru처럼 Phase-1이 궤적을 직접 책임지게 → loss_traj_inter(mpc_trajectory)용
        traj_inter = cf_trajs[:, 0]   # (B, T, 2)

        #   traj_inter:    Phase-1 궤적 (MPC 모방 학습용)
        #   weighted_pert: smooth/temporal-consistency loss 용
        #   weights:       candidate 분포 모니터링용
        return u_inter, traj_inter, traj_final, u_final, weighted_pert, weights
