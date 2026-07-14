"""
KIST: Kinematics-Informed Split Transformer

구조:
  [ctrl_token × T] + [route × T] + [speed] + [ego_speed] + [objects]
           ↓
    BERT layers 0 ~ split_layer-1   (Context Encoding)
           ↓
    Intermediate Head  →  (a, κ) 임시 예측
           ↓
    Kinematic Layer    →  물리 수식 기반 궤적 (미분 가능, 학습 파라미터 無)
           ↓
    traj_encoder       →  Trajectory Token (T개)
           ↓
    concat(context tokens, trajectory tokens)
           ↓
    BERT layers split_layer ~ end    (Refinement)
           ↓
    Final Head         →  (a, κ) 최종 출력
"""

import logging

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModel

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Kinematic Layer (학습 파라미터 無, 완전 미분 가능)
# ──────────────────────────────────────────────────────────────────────────────

WHEEL_BASE = 3.0242    # AMG racecar (measure_tire_limits.py, wideMap 실측) — MPC GT와 일치
VEHICLE_MASS = 2380.0  # AMG racecar kg (wideMap 실측) — MPC GT와 일치

def kinematic_forward(state, controls, Fyf=None, dt=0.1):
    """
    Euler integration — MPC 동역학과 동일:
        ξ_{k+1} = ξ_k + dt·cos(θ_k)·v_k
        η_{k+1} = η_k + dt·sin(θ_k)·v_k
        θ_{k+1} = θ_k + dt·(v_k/L)·tan(δ)
        v_{k+1} = v_k + dt·(a - sin(δ)·Fyf/m)

    Args:
        state:    (B, 4)    [x, y, θ, v]  — ego frame; 시작 시 x=y=θ=0, v=현재속도
        controls: (B, T, 2) [a, δ]        — δ: 조향각 (rad)
        Fyf:      (B,) or None  전륜 횡력 (N); None이면 0으로 처리
        dt:       float     시간 간격 (MPC dt = 0.1 s)

    Returns:
        traj: (B, T, 2)  ego frame 내 [x, y] 예측 궤적 (초기점 제외)
    """
    x, y, theta, v = state[:, 0], state[:, 1], state[:, 2], state[:, 3]

    pts = []
    T = controls.shape[1]
    for t in range(T):
        a     = controls[:, t, 0]
        delta = controls[:, t, 1]

        if Fyf is not None:
            v_n = torch.clamp(v + dt * (a - torch.sin(delta) * Fyf / VEHICLE_MASS), min=0.0)
        else:
            v_n = torch.clamp(v + dt * a, min=0.0)
        th_n  = theta + dt * (v / WHEEL_BASE) * torch.tan(delta)
        x_n   = x + dt * torch.cos(theta) * v
        y_n   = y + dt * torch.sin(theta) * v

        x, y, theta, v = x_n, y_n, th_n, v_n
        pts.append(torch.stack([x, y], dim=-1))   # (B, 2)

    return torch.stack(pts, dim=1)   # (B, T, 2)


# ──────────────────────────────────────────────────────────────────────────────
# KIST Model
# ──────────────────────────────────────────────────────────────────────────────

class KIST(nn.Module):
    def __init__(self, config_net, config_all):
        super().__init__()
        self.config_all = config_all
        self.config_net = config_net

        # BERT backbone
        bert_cfg       = AutoConfig.from_pretrained(config_net.hf_checkpoint)
        self.n_embd    = bert_cfg.hidden_size        # 512 for bert-medium
        self.n_layers  = bert_cfg.num_hidden_layers  # 8  for bert-medium
        self.model     = AutoModel.from_config(config=bert_cfg)

        # 불필요한 서브모듈 제거
        self.model.embeddings.word_embeddings = None
        self.model.pooler                     = None

        # 레이어 분할 지점 (기본: 절반)
        self.split_layer = config_net.get("split_layer", self.n_layers // 2)  # 4

        # single_stage=True → split 제거: 8 layer 통째 → control_head → kinematic rollout
        #   (inter_head / traj_encoder / 2단계 refinement 미사용. PlanT처럼 단일 BERT지만
        #    waypoint 직접예측 대신 제어 예측 후 물리 rollout으로 궤적 계산.)
        self.single_stage = config_net.get("single_stage", False)

        # ── 제어 시퀀스 길이 ──────────────────────────────────────────
        self.ctrl_len = config_all.model.waypoints.wps_len   # 15

        # ── 입력 임베딩 ───────────────────────────────────────────────
        self.route_emb = nn.Linear(2, self.n_embd)           # raceline waypoint (x,y) per step
        self.ego_speed_emb = nn.Linear(1, self.n_embd)       # 현재 속도 (kinematic layer 초기값)

        self.use_target_speed = config_all.model.training.get("input_target_speed", False)
        if self.use_target_speed:
            self.target_speed_emb = nn.Linear(1, self.n_embd)  # 레이스라인 목표속도

        # ── Object token embedding ─────────────────────────────────────
        # [type, x, y, yaw, speed, width, length] → type은 index, 나머지 6개가 특성
        self.object_types  = 7
        self.num_attributes = 6
        self.tok_emb = nn.ModuleList([
            nn.Linear(self.num_attributes, self.n_embd)
            for _ in range(self.object_types)
        ])

        # ── Hist token embedding (Phase-2 입력) ───────────────────────
        self.hist_len = config_all.model.training.get("hist_len", 0)
        if self.hist_len > 0:
            self.hist_emb = nn.Linear(4, self.n_embd)  # (rel_x, rel_y, v, rel_θ)

        # ── Action query tokens (learnable, Phase-1 앞단 위치) ─────────
        self.ctrl_token = nn.Parameter(torch.randn(self.ctrl_len, self.n_embd))

        # ── Intermediate Head  (Phase-1 끝, 임시 (a,κ) 예측) ──────────
        self.intermediate_head = nn.Linear(self.n_embd, 2)

        # ── Trajectory Token Encoder  (물리 궤적 → token) ─────────────
        self.traj_encoder = nn.Linear(2, self.n_embd)   # (x,y) per step

        # ── Final Head  (Phase-2 끝, 최종 (a,κ) 예측) ─────────────────
        self.final_head = nn.Linear(self.n_embd, 2)

        # ── Dropout ────────────────────────────────────────────────────
        if config_net.get("use_dropout", False):
            self.drop = nn.Dropout(config_net.embd_pdrop)

        # vocab_size: forecasting head는 사용하지 않지만 하위 호환성 유지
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

        logger.info("KIST — parameters: %e", sum(p.numel() for p in self.parameters()))
        logger.info("  split_layer=%d/%d  ctrl_len=%d",
                    self.split_layer, self.n_layers, self.ctrl_len)

        # 가중치 초기화
        self.apply(self._init_weights)
        # acc 편향 초기화: 초기 예측이 ~4 m/s² 가속으로 시작하도록
        nn.init.constant_(self.intermediate_head.bias[0], 4.0 / 8.0)
        nn.init.constant_(self.final_head.bias[0],        4.0 / 8.0)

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
                elif pn.endswith(("_ih", "_hh")) or (
                    len(pn.split("_")) >= 2 and pn.split("_")[-2] in ("ih", "hh")
                ):
                    no_decay.add(fpn)
                elif pn.endswith("_emb") or "_token" in pn:
                    no_decay.add(fpn)

        param_dict   = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, f"decay∩no_decay: {inter_params}"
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
        """입력 토큰 시퀀스 구성"""
        route_batch = batch["route"]   # (B, T, 2)
        B = route_batch.shape[0]

        # [1] Action query tokens  (B, ctrl_len, n_embd)
        ctrl_tokens = self.ctrl_token.expand(B, -1, -1)

        # [2] Route tokens  (B, T, n_embd)
        route_tok = self.route_emb(route_batch)

        # [3] Ego speed token  (B, 1, n_embd) — kinematic layer 초기 속도로도 사용
        ego_spd = self.ego_speed_emb(batch["input_ego_speed"][:, None])[:, None]

        embedding = torch.cat([ctrl_tokens, route_tok, ego_spd], dim=1)

        # [5] Target speed token (optional) — 레이스라인 목표속도
        if self.use_target_speed and "target_speed" in batch:
            tgt_spd = self.target_speed_emb(batch["target_speed"][:, None])[:, None]
            embedding = torch.cat([embedding, tgt_spd], dim=1)

        # [6] Object tokens
        if "x_objs" in batch and "idxs" in batch:
            x_objs     = batch["x_objs"]              # (N_total, 7)
            batch_idxs = batch["idxs"].long()          # (B, maxseq)
            obj_emb = torch.zeros(
                (*x_objs.shape[:-1], self.n_embd), device=x_objs.device
            )
            for i in range(len(self.tok_emb)):
                mask = x_objs[..., 0] == i
                if mask.any():
                    obj_emb[mask] = self.tok_emb[i](x_objs[mask, 1:])
            obj_tokens = obj_emb[batch_idxs]           # (B, maxseq, n_embd)
            embedding  = torch.cat([embedding, obj_tokens], dim=1)

        return embedding   # (B, N_ctx, n_embd)

    # ──────────────────────────────────────────────────────────────────
    def forward(self, batch):
        """
        Returns:
            pred_inter:  (B, T, 2) — Phase-1 중간 (a,κ) 예측
            pred_traj:   (B, T, 2) — Kinematic Layer 궤적 (ego frame x,y)
            pred_final:  (B, T, 2) — Phase-2 최종 (a,κ) 예측
            attn_maps:   list of attention tensors (None)
        """
        B = batch["route"].shape[0]

        # ── 1. 입력 임베딩 구성 ──────────────────────────────────────
        embedding = self._build_tokens(batch)          # (B, N_ctx, n_embd)

        if self.config_net.get("use_dropout", False):
            embedding = self.drop(embedding)

        # ── 2. BERT position / token-type embedding 적용 ────────────
        x = self.model.embeddings(inputs_embeds=embedding)  # (B, N_ctx, n_embd)

        # ── single_stage: split 없이 8 layer 통째 → control_head → kinematic ─
        if self.single_stage:
            for layer_module in self.model.encoder.layer:        # 전체 레이어
                x = layer_module(x, attention_mask=None)[0]
            pred_final = self.final_head(x[:, :self.ctrl_len, :])  # (B, ctrl_len, 2) 제어
            ego_state = torch.zeros(B, 4, device=x.device, dtype=x.dtype)
            ego_state[:, 3] = batch["input_ego_speed"].to(x.dtype)
            Fyf_batch = batch.get("input_Fyf", None)
            if Fyf_batch is not None:
                Fyf_batch = Fyf_batch.to(x.dtype)
            pred_traj = kinematic_forward(ego_state, pred_final, Fyf=Fyf_batch)
            return None, pred_traj, pred_final, None   # pred_inter 없음

        # ── 3. Phase-1: Context Encoding  (layers 0 ~ split_layer-1) ─
        for layer_module in self.model.encoder.layer[:self.split_layer]:
            x = layer_module(x, attention_mask=None)[0]

        x_ctx = x   # (B, N_ctx, n_embd)

        # ── 4. Intermediate Head → (a, κ) 임시 예측 ─────────────────
        # ctrl_token이 앞 ctrl_len 위치에 있으므로 그 위치를 읽음
        pred_inter = self.intermediate_head(
            x_ctx[:, :self.ctrl_len, :]
        )   # (B, ctrl_len, 2)

        # ── 5. Kinematic Layer → 물리 궤적 (ego frame) ───────────────
        ego_state = torch.zeros(B, 4, device=x.device, dtype=x.dtype)
        ego_state[:, 3] = batch["input_ego_speed"].to(x.dtype)  # v = 현재 속도

        Fyf_batch = batch.get("input_Fyf", None)
        if Fyf_batch is not None:
            Fyf_batch = Fyf_batch.to(x.dtype)

        pred_traj = kinematic_forward(
            ego_state, pred_inter, Fyf=Fyf_batch
        )   # (B, ctrl_len, 2) — 초기점 제외한 T개 future points

        # ── 6. Trajectory Token 생성 ─────────────────────────────────
        traj_tokens = self.traj_encoder(pred_traj)   # (B, ctrl_len, n_embd)

        # ── 7. Context + Trajectory Token + Hist Token 결합 ─────────
        # [ctrl(15) | traj(15) | hist(K) | route+speed+objects]
        x_ctrl = x_ctx[:, :self.ctrl_len, :]   # (B, ctrl_len, n_embd)
        x_rest = x_ctx[:, self.ctrl_len:, :]   # (B, N_ctx-ctrl_len, n_embd)

        if self.hist_len > 0 and "hist_traj" in batch:
            hist_tok = self.hist_emb(batch["hist_traj"].float().to(x.device))  # (B, K, n_embd)
            x_aug = torch.cat([x_ctrl, traj_tokens, hist_tok, x_rest], dim=1)
        else:
            x_aug = torch.cat([x_ctrl, traj_tokens, x_rest], dim=1)

        # ── 8. Phase-2: Refinement  (layers split_layer ~ end) ───────
        for layer_module in self.model.encoder.layer[self.split_layer:]:
            x_aug = layer_module(x_aug, attention_mask=None)[0]

        x_ref = x_aug   # (B, N_ctx+ctrl_len, n_embd)

        # ── 9. Final Head → (a, κ) 최종 출력 ────────────────────────
        pred_final = self.final_head(
            x_ref[:, :self.ctrl_len, :]
        )   # (B, ctrl_len, 2)

        return pred_inter, pred_traj, pred_final, None
