#!/usr/bin/env python
"""
통합 모델 — Phase-1(control) + Phase-2(offset selector) 한 모델, joint 학습.
기존 model_race_counterfactual.KIST_CF 를 ★상속★ (수정 안 함) — forward만 offset용으로 교체.

★CF 정통 구조 (기존 traj_gru 재사용)★:
  Phase-1: 하위층 + intermediate_head → u_inter → kinematic → traj_inter (control/궤적)
  offset rollout: traj_inter 를 ±{-3..+3}m 만큼 normal로 밀어 K개 ★후보 궤적★
  GRU: 각 후보 궤적 → traj_gru → 후보 토큰 (원래 CF가 control섭동 궤적을 GRU한 그 자리)
  Phase-2: 상위층([ctrl + 후보토큰]) → 후보별 score → offset 선택
forward가 cand_traj(B,K,T,2)도 반환 → 학습 중 후보 궤적 시각화 가능.
"""
import torch

from model_race_counterfactual import KIST_CF, kinematic_forward
from offset_head_lib import OFFSET_CLASSES, N_CLASSES
import torch.nn as nn


class KIST_Offset(KIST_CF):
    def __init__(self, config_net, config_all):
        super().__init__(config_net, config_all)
        self.K_off = N_CLASSES
        self.offset_score = nn.Linear(self.n_embd, 1)     # 후보 토큰 → score
        self.register_buffer('offset_vals', OFFSET_CLASSES.clone())

    def forward(self, batch):
        # ── 토큰화 + 하위층 (Phase-1 context) ──
        emb = self._build_tokens(batch)
        if self.config_net.get("use_dropout", False):
            emb = self.drop(emb)
        x = self.model.embeddings(inputs_embeds=emb)
        for layer in self.model.encoder.layer[:self.split_layer]:
            x = layer(x, attention_mask=None)[0]
        x_ctx = x

        # ── Phase-1: control → 궤적 ──
        u_inter = self.intermediate_head(x_ctx[:, :self.ctrl_len])           # (B,T,2)
        B, T = u_inter.shape[0], u_inter.shape[1]
        ego_state = torch.zeros(B, 4, device=x.device, dtype=x.dtype)
        ego_state[:, 3] = batch["input_ego_speed"].to(x.dtype)
        Fyf = batch.get("input_Fyf", None)
        Fyf = Fyf.to(x.dtype) if Fyf is not None else None
        traj_inter = kinematic_forward(ego_state, u_inter, Fyf=Fyf)          # (B,T,2)

        # ── offset rollout: traj_inter를 ±offset 만큼 자기 normal로 밀어 K개 후보 궤적 ──
        d = traj_inter[:, 1:] - traj_inter[:, :-1]
        d = torch.cat([d, d[:, -1:]], dim=1)
        tang = d / (d.norm(dim=-1, keepdim=True) + 1e-6)
        nrm = torch.stack([-tang[..., 1], tang[..., 0]], dim=-1)             # (B,T,2) left-normal
        K = self.K_off
        offs = self.offset_vals.to(x.device).view(1, K, 1, 1)               # (1,K,1,1)
        cand_traj = traj_inter.unsqueeze(1) + offs * nrm.unsqueeze(1)        # (B,K,T,2)

        # ── GRU 인코딩 (기존 traj_gru 재사용) → 후보 토큰 ──
        _, h_n = self.traj_gru(cand_traj.reshape(B * K, T, 2).to(x.dtype))
        cand_tok = h_n[-1].reshape(B, K, self.n_embd)                        # (B,K,D)

        # ── Phase-2 상위층: [ctrl + 후보토큰] → 후보별 score ──
        seq = torch.cat([x_ctx[:, :self.ctrl_len], cand_tok], dim=1)
        for layer in self.model.encoder.layer[self.split_layer:]:
            seq = layer(seq, attention_mask=None)[0]
        offset_logits = self.offset_score(seq[:, self.ctrl_len:]).squeeze(-1)  # (B,K)

        return u_inter, traj_inter, offset_logits, cand_traj
