#!/usr/bin/env python
"""
부채꼴(fan) 후보 모델 — Phase-1(MPC 모방, frozen) + Phase-2(부채꼴 후보 선택).
기존 KIST_CF 상속 (Phase-1/BERT/traj_gru 재사용) — forward만 부채꼴용.

★구조 (one-pass, 재실행 없음)★:
  Phase-1: 하위층 + intermediate_head → u_inter → kinematic → traj_inter
  부채꼴:  target lateral y_k(±3.5, K개) → steering bias δ_k=2L·y_k/(v²T²) → u_inter+δ_k 롤아웃
           → ★ego서 출발해 ±3.5m로 휘는 arc K개★ (displaced 아님, 처음부터 휨)
  GRU:     각 arc → traj_gru → 후보 토큰
  Phase-2: 상위층([ctrl+후보토큰]) → 후보별 logit
  출력:    학습=consequence loss / 추론=argmax k* → u_inter + (0, δ_k*)  (제어 직접출력)
forward는 (u_inter, traj_inter, logits, cand_traj, delta_bias) 반환.
"""
import torch
import torch.nn as nn

from model_race_counterfactual import KIST_CF, kinematic_forward, WHEEL_BASE
from offset_head_lib import fan_targets, fan_steering_bias


class KIST_Fan(KIST_CF):
    def __init__(self, config_net, config_all):
        super().__init__(config_net, config_all)
        m = config_all.model
        self.K_fan = int(m.get("fan_K", 29))
        max_lat = float(m.get("fan_max_lat", 3.5))
        self.d_max = float(m.get("d_max", 1.22))
        self.fan_score = nn.Linear(self.n_embd, 1)              # 후보 토큰 → logit
        self.register_buffer("fan_y", fan_targets(max_lat, self.K_fan))   # (K,) 목표 횡변위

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

        # ── one-pass 제어 후보: u_inter의 steering에 bias 더해 arc K개 (★선택 후보의 제어 직접 출력★) ──
        K = self.K_fan
        v = batch["input_ego_speed"].to(x.dtype)                            # (B,)
        delta_bias = fan_steering_bias(self.fan_y, v, L=WHEEL_BASE,
                                       T=self.ctrl_len * 0.1).to(x.dtype)    # (B,K) 목표 y_k → 조향 bias
        u_k = u_inter.unsqueeze(1).repeat(1, K, 1, 1).clone()               # (B,K,T,2)
        u_k[..., 1] = (u_k[..., 1] + delta_bias.unsqueeze(-1)).clamp(-self.d_max, self.d_max)
        ego_k = ego_state.unsqueeze(1).repeat(1, K, 1).reshape(B * K, 4)
        Fyf_k = Fyf.unsqueeze(1).repeat(1, K).reshape(B * K) if Fyf is not None else None
        cand_traj = kinematic_forward(ego_k, u_k.reshape(B * K, T, 2),
                                      Fyf=Fyf_k).reshape(B, K, T, 2)         # (B,K,T,2) ego서 휘는 arc

        # ── GRU 인코딩 → 후보 토큰 ──
        _, h_n = self.traj_gru(cand_traj.reshape(B * K, T, 2).to(x.dtype))
        cand_tok = h_n[-1].reshape(B, K, self.n_embd)                        # (B,K,D)

        # ── Phase-2 상위층: [ctrl + 후보토큰] → 후보별 logit ──
        seq = torch.cat([x_ctx[:, :self.ctrl_len], cand_tok], dim=1)
        for layer in self.model.encoder.layer[self.split_layer:]:
            seq = layer(seq, attention_mask=None)[0]
        logits = self.fan_score(seq[:, self.ctrl_len:]).squeeze(-1)         # (B,K)

        return u_inter, traj_inter, logits, cand_traj, delta_bias
