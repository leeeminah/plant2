#!/usr/bin/env python
"""
통합 lit — joint 학습 (Phase-1 control + Phase-2 offset CE).
  L = a/δ control loss + cross-track traj loss + offset CrossEntropy
학습 중 ★offset rollout 후보 궤적 시각화★ (viz_offset/ 에 주기적 저장).
기존 lit_module_counterfactual 은 안 건드림.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_race_offset import KIST_Offset
from offset_head_lib import (cross_track_t, offset_gt_active, nearest_frontal_npc_t,
                             consequence_cost, ego_offset_from_centerline,
                             N_CLASSES, OFFSET_CLASSES)


class LitOffset(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.cfg_train = cfg.model.training
        self.model = KIST_Offset(cfg.model.network, cfg)

        m = cfg.model
        self.a_w = float(m.get("a_loss_weight", 1.0))
        self.d_w = float(m.get("delta_loss_weight", 30.0))
        self.traj_w = float(m.get("inter_traj_loss_weight", 0.3))
        self.off_w = float(m.get("offset_loss_weight", 1.0))
        cw = m.get("offset_class_weight", None)
        self.register_buffer("cls_w", torch.tensor(list(cw), dtype=torch.float32)
                             if cw else torch.ones(N_CLASSES))
        self.viz_every = int(m.get("viz_every", 200))
        self.viz_dir = m.get("viz_dir", "viz_offset")
        os.makedirs(self.viz_dir, exist_ok=True)

        # ── consequence (objective 기반 offset 선택) — 기존 CF의 safe_r/w_col과 안 겹치게 conseq_* ──
        self.use_consequence = bool(m.get("use_consequence", False))
        self.conseq_w = float(m.get("conseq_w", 1.0))
        self.anchor_w = float(m.get("anchor_w", 0.3))      # active_offset CE anchor (안정/초기유도)
        self.cq_safe = float(m.get("conseq_safe_r", 2.5))
        self.cq_col = float(m.get("conseq_w_col", 1.0))
        self.cq_dev = float(m.get("conseq_w_dev", 0.12))
        self.cq_bnd = float(m.get("conseq_w_bnd", 0.5))
        self.half_width = float(m.get("lateral_limit", 6.0))

    def forward(self, batch):
        return self.model(batch)

    def _losses(self, batch):
        u_inter, traj_inter, off_logits, cand_traj = self.model(batch)
        mpc = batch["mpc_controls"].to(u_inter.dtype)
        a_loss = F.smooth_l1_loss(u_inter[..., 0], mpc[..., 0])
        d_loss = F.smooth_l1_loss(u_inter[..., 1], mpc[..., 1])
        ct = cross_track_t(traj_inter, batch["route"])
        ct_gt = cross_track_t(batch["mpc_trajectory"], batch["route"])
        traj_loss = F.smooth_l1_loss(ct, ct_gt)
        ctrl_loss = self.a_w * a_loss + self.d_w * d_loss + self.traj_w * traj_loss

        y = offset_gt_active(batch)        # ★MPC active_offset GT를 박스에서 on-the-fly★
        anchor = F.cross_entropy(off_logits, y, weight=self.cls_w.to(off_logits.device))
        if self.use_consequence:
            # ★consequence: 각 offset의 결과(충돌+경계+deviation) cost 최소화★ (규칙 모방 X)
            npc_dist, npc_cross = nearest_frontal_npc_t(batch)
            c0 = ego_offset_from_centerline(batch["centerline"]) if "centerline" in batch else None
            cost = consequence_cost(npc_cross, npc_dist, ego_c0=c0, safe_r=self.cq_safe,
                                    w_col=self.cq_col, w_dev=self.cq_dev, w_bnd=self.cq_bnd,
                                    half_width=self.half_width)        # (B,K)
            exp_cost = (off_logits.softmax(-1) * cost).sum(1).mean()    # 기대 cost (최소화)
            off_loss = self.conseq_w * exp_cost + self.anchor_w * anchor
        else:
            off_loss = anchor                                          # active_offset CE (baseline)
        pred = off_logits.argmax(1)
        off_acc = (pred == y).float().mean()
        # ★NPC 있는(회피 필요) 프레임만의 정확도 — 이게 진짜 신호 (전체 acc는 94% 0m라 무의미)★
        npc = y != 3
        off_acc_npc = (pred[npc] == y[npc]).float().mean() if npc.any() else torch.zeros((), device=y.device)
        loss = ctrl_loss + self.off_w * off_loss
        return loss, ctrl_loss, off_loss, off_acc, off_acc_npc, npc, (off_logits, cand_traj, y)

    def training_step(self, batch, idx):
        loss, ctrl, off, acc, acc_npc, npc, extra = self._losses(batch)
        bs = batch["route"].shape[0]
        self.log("train_loss", loss, prog_bar=True, batch_size=bs)
        self.log("train_off_acc", acc, batch_size=bs)
        self.log("train_off_acc_npc", acc_npc, prog_bar=True, batch_size=bs)  # ★진짜 신호★
        if self.global_step % self.viz_every == 0:
            self._viz(batch, extra, f"train_{self.global_step:06d}")
        return loss

    def validation_step(self, batch, idx):
        loss, ctrl, off, acc, acc_npc, npc, extra = self._losses(batch)
        bs = batch["route"].shape[0]
        self.log("val_loss_all", loss, prog_bar=True, batch_size=bs, sync_dist=True)
        self.log("val_off_acc", acc, batch_size=bs, sync_dist=True)
        self.log("val_off_acc_npc", acc_npc, prog_bar=True, batch_size=bs, sync_dist=True)
        if idx == 0:
            self._viz(batch, extra, f"val_{self.global_step:06d}")
        return loss

    @torch.no_grad()
    def _viz(self, batch, extra, tag):
        """★NPC 있는(가장 가까운) 프레임★의 offset 후보궤적 K개 + 선택 + GT + NPC + route 저장."""
        off_logits, cand_traj, y = extra
        # ★접근 중(NPC ~40m, span 중간)★ 프레임 고름 — 가장 가까운(추월직전, forward~0) 말고
        dist, _ = nearest_frontal_npc_t(batch, x_max=80.0)
        finite = torch.isfinite(dist)
        if finite.any():
            score = torch.where(finite, (dist - 40.0).abs(), torch.full_like(dist, 1e9))
            b = int(score.argmin())                          # NPC가 40m에 가장 가까운 프레임
        else:
            b = 0
        ct = cand_traj[b].float().cpu().numpy()              # (K,T,2)
        route = batch["route"][b].float().cpu().numpy()      # (L,2)
        gt = batch["mpc_trajectory"][b].float().cpu().numpy()
        sel = int(off_logits[b].argmax())
        gtc = int(y[b])
        # NPC (frame b 객체)
        npc = []
        try:
            objs = batch["x_objs"][batch["idxs"][b].long()].cpu().numpy()
            npc = [(o[1], o[2]) for o in objs if o[0] == 1.0 and o[1] > 0]
        except Exception:
            pass

        fig, ax = plt.subplots(figsize=(5, 6))
        ax.plot(route[:, 1], route[:, 0], "k-", lw=2, label="raceline", alpha=0.5)
        for k in range(ct.shape[0]):
            o = float(OFFSET_CLASSES[k])
            if k == sel:
                ax.plot(ct[k, :, 1], ct[k, :, 0], "r-", lw=2.5, label=f"선택 {o:+.0f}m")
            else:
                ax.plot(ct[k, :, 1], ct[k, :, 0], "-", color="0.7", lw=1)
        ax.plot(gt[:, 1], gt[:, 0], "g--", lw=2, label=f"GT {OFFSET_CLASSES[gtc]:+.0f}m")
        for nx, ny in npc:
            ax.plot(ny, nx, "bs", ms=10)
        ax.set_aspect("equal"); ax.invert_xaxis()
        ax.set_xlabel("lateral (左+)"); ax.set_ylabel("forward")
        npc_s = f"NPC@{float(dist[b]):.0f}m" if torch.isfinite(dist[b]) else "NPC없음"
        ax.set_title(f"{tag} sel={OFFSET_CLASSES[sel]:+.0f} GT={OFFSET_CLASSES[gtc]:+.0f} {npc_s}")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(self.viz_dir, f"{tag}.png"), dpi=80)
        plt.close(fig)

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]   # frozen 제외
        opt = torch.optim.AdamW(params,
                                lr=self.cfg_train.learning_rate,
                                weight_decay=self.cfg_train.weight_decay,
                                betas=tuple(self.cfg_train.betas))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.cfg_train.max_epochs)
        return [opt], [sched]
