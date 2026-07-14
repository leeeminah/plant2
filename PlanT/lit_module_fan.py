#!/usr/bin/env python
"""
부채꼴 lit — Phase-1 frozen, Phase-2(부채꼴 선택)만 ★consequence loss★ 로 학습.
  loss = Σ_k softmax(logit)_k · cost(cand_traj_k)    (cost = 충돌+경계+deviation)
  추론(agent)은 argmax k* (softmax 가중평균 아님 — 하나 선택).
기존 lit_module_offset 안 건드림.
"""
import os
import torch
import torch.nn.functional as F
import pytorch_lightning as pl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_race_fan import KIST_Fan
from offset_head_lib import (nearest_frontal_npc_t, nearest_frontal_npc_pos,
                             consequence_cost_traj, ego_offset_from_centerline)


class LitFan(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.cfg_train = cfg.model.training
        self.model = KIST_Fan(cfg.model.network, cfg)

        m = cfg.model
        self.det = float(m.get("conseq_det", 70.0))
        self.cq_safe = float(m.get("conseq_safe_r", 2.5))
        self.cq_col = float(m.get("conseq_w_col", 1.0))
        self.cq_dev = float(m.get("conseq_w_dev", 0.12))
        self.cq_bnd = float(m.get("conseq_w_bnd", 0.5))
        self.half_width = float(m.get("lateral_limit", 6.0))
        self.npc_weight = float(m.get("conseq_npc_weight", 100.0))   # NPC 위협 프레임 loss 가중
        self.viz_every = int(m.get("viz_every", 200))
        self.viz_dir = m.get("viz_dir", "viz_fan")
        os.makedirs(self.viz_dir, exist_ok=True)

    def forward(self, batch):
        return self.model(batch)

    def _losses(self, batch):
        u_inter, traj_inter, logits, cand_traj, delta_bias = self.model(batch)
        npc_dist, npc_xy = nearest_frontal_npc_pos(batch)                    # NPC의 ego-frame (x,y)
        c0 = ego_offset_from_centerline(batch["centerline"]) if "centerline" in batch else None
        cost = consequence_cost_traj(cand_traj, traj_inter, npc_dist, npc_xy, c0,
                                     safe_r=self.cq_safe, det=self.det, w_col=self.cq_col,
                                     w_dev=self.cq_dev, w_bnd=self.cq_bnd,
                                     half_width=self.half_width)             # (B,K) ★궤적별 consequence cost★
        # ── 위협(좌/우/중)/안전 ★4그룹 동등★ loss (개수 무관 → NPC 유무 + ★좌우★ 조건반영) ──
        k0 = self.model.K_fan // 2                                          # k=0(nominal) 인덱스
        is_threat = cost[:, k0].detach() > 0.1                              # nominal이 위험한 프레임
        npc_y = npc_xy[:, 1]                                                # NPC 횡위치 (부호=좌우)
        exp_per = (logits.softmax(-1) * cost).sum(1)                        # (B,) 프레임별 기대 cost
        z = torch.zeros((), device=exp_per.device)
        g = lambda m: exp_per[m].mean() if m.any() else z
        loss = (g(is_threat & (npc_y < -0.3))        # 위협·NPC-쪽 → +회피 배워야
                + g(is_threat & (npc_y > 0.3))       # 위협·NPC+쪽 → -회피 배워야
                + g(is_threat & (npc_y.abs() <= 0.3))# 위협·정중앙
                + g(~is_threat))                     # 안전 → k=0
        exp_cost = loss                                                     # ★좌/우 동등 → 데이터 치우침 무관, side-bias 방지★

        # ── 메트릭 ──
        sel = logits.argmax(1)                                              # (B,) argmax 선택
        sel_y = self.model.fan_y.to(sel.device)[sel]                       # (B,) 선택된 offset
        npc = torch.isfinite(npc_dist) & (npc_dist < self.det)
        avoid = sel_y.abs()[npc].mean() if npc.any() else torch.zeros((), device=sel.device)
        return loss, exp_cost, avoid, (logits, cand_traj, npc_xy, npc_dist, sel, traj_inter)

    def training_step(self, batch, idx):
        loss, cost, avoid, extra = self._losses(batch)
        bs = batch["route"].shape[0]
        self.log("train_loss", loss, prog_bar=True, batch_size=bs)
        self.log("train_cost", cost, batch_size=bs)
        self.log("train_npc_avoid", avoid, prog_bar=True, batch_size=bs)    # NPC프레임 평균|선택offset|
        if self.global_step % self.viz_every == 0:
            self._viz(batch, extra, f"train_{self.global_step:06d}")
        return loss

    def validation_step(self, batch, idx):
        loss, cost, avoid, extra = self._losses(batch)
        bs = batch["route"].shape[0]
        self.log("val_loss_all", loss, prog_bar=True, batch_size=bs, sync_dist=True)
        self.log("val_npc_avoid", avoid, prog_bar=True, batch_size=bs, sync_dist=True)
        if idx == 0:
            self._viz(batch, extra, f"val_{self.global_step:06d}")
        return loss

    @torch.no_grad()
    def _viz(self, batch, extra, tag):
        """NPC ~40m 프레임의 부채꼴 후보 K개 + 선택(argmax) + NPC + raceline 저장."""
        logits, cand_traj, npc_xy, npc_dist, sel, traj_inter = extra
        dist, _ = nearest_frontal_npc_t(batch, x_max=80.0)
        finite = torch.isfinite(dist)
        if finite.any():
            score = torch.where(finite, (dist - 40.0).abs(), torch.full_like(dist, 1e9))
            b = int(score.argmin())
        else:
            b = 0
        ct = cand_traj[b].float().cpu().numpy()              # (K,T,2)
        nom = traj_inter[b].float().cpu().numpy()            # (T,2) nominal=u_inter 예측궤적
        route = batch["route"][b].float().cpu().numpy()
        k_sel = int(sel[b])
        fan_y = self.model.fan_y.cpu().numpy()
        npc = []
        try:
            objs = batch["x_objs"][batch["idxs"][b].long()].cpu().numpy()
            npc = [(o[1], o[2]) for o in objs if o[0] == 1.0 and o[1] > 0]
        except Exception:
            pass

        fig, ax = plt.subplots(figsize=(5, 6))
        ax.plot(route[:, 1], route[:, 0], "k-", lw=2, label="raceline", alpha=0.4)
        for k in range(ct.shape[0]):                          # 부채꼴 후보 K개 (회색)
            if k != k_sel:
                ax.plot(ct[k, :, 1], ct[k, :, 0], "-", color="0.8", lw=0.6)
        ax.plot(nom[:, 1], nom[:, 0], "b--", lw=1.5, label="nominal(u_inter)", alpha=0.7)
        ax.plot(ct[k_sel, :, 1], ct[k_sel, :, 0], "r-", lw=2.5, label=f"선택 {fan_y[k_sel]:+.2f}m")
        for nx, ny in npc:                                    # NPC (파란 사각)
            ax.plot(ny, nx, "bs", ms=11)
        ax.set_aspect("equal"); ax.invert_xaxis()
        ax.set_xlabel("lateral (左+)"); ax.set_ylabel("forward")
        npc_s = f"NPC@{float(dist[b]):.0f}m" if torch.isfinite(dist[b]) else "NPC없음"
        ax.set_title(f"{tag} 부채꼴K={ct.shape[0]} 선택={fan_y[k_sel]:+.2f}m {npc_s}")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(self.viz_dir, f"{tag}.png"), dpi=80)
        plt.close(fig)

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]   # frozen 제외
        opt = torch.optim.AdamW(params, lr=self.cfg_train.learning_rate,
                                weight_decay=self.cfg_train.weight_decay,
                                betas=tuple(self.cfg_train.betas))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg_train.max_epochs)
        return [opt], [sched]
