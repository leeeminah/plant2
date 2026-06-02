import logging

import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import MultiStepLR

from model_race_nogru import KIST

logger = logging.getLogger(__name__)


class LitHFLM(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()

        self.cfg = cfg
        self.cfg_train = self.cfg.model.training
        self.model = KIST(self.cfg.model.network, self.cfg)

        # [a, κ] per-dimension weights (단위 차이 보정)
        self.a_weight = self.cfg.model.get("a_loss_weight",     1.0)
        self.k_weight = self.cfg.model.get("k_loss_weight",    20.0)

        # 3-phase loss weights
        self.inter_weight    = self.cfg.model.get("inter_loss_weight",    0.5)
        self.traj_weight     = self.cfg.model.get("traj_loss_weight",     1.0)
        self.final_weight    = self.cfg.model.get("final_loss_weight",    1.0)
        self.boundary_weight = self.cfg.model.get("boundary_loss_weight", 0.3)
        self.lateral_limit   = self.cfg.model.get("lateral_limit",        3.0)

    def forward(self, batch):
        return self.model(batch)

    def configure_optimizers(self):
        optimizer = self.model.configure_optimizers(self.cfg.model.training)
        scheduler = MultiStepLR(
            optimizer,
            milestones=[self.cfg.lrDecay_epoch, self.cfg.lrDecay_epoch + 10],
            gamma=0.1,
        )
        return [optimizer], [scheduler]

    def _ak_loss(self, pred, gt):
        """[a, κ] 예측 vs GT: 각 차원에 가중치 적용 후 합산."""
        gt = gt.float()
        loss_a = F.smooth_l1_loss(pred[..., 0], gt[..., 0])
        loss_k = F.smooth_l1_loss(pred[..., 1], gt[..., 1])
        return loss_a, loss_k, self.a_weight * loss_a + self.k_weight * loss_k

    def _boundary_loss(self, pred_traj, route):
        """
        pred_traj: (B, T, 2) kinematic layer 출력 (ego frame)
        route:     (B, T, 2) raceline centerline 근사 (ego frame)
        returns:   scalar — lateral violation penalty
        """
        route = route.float()

        # 각 route 포인트의 진행 방향 (tangent)
        tangent = route[:, 1:, :] - route[:, :-1, :]          # (B, T-1, 2)
        tangent = F.normalize(tangent, dim=-1)
        tangent = torch.cat([tangent, tangent[:, -1:, :]], dim=1)  # (B, T, 2)

        # 법선 방향 (perpendicular)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)  # (B, T, 2)

        # 횡방향 오차
        e_lat = ((pred_traj - route) * normal).sum(dim=-1).abs()   # (B, T)

        # 한계 초과분에만 quadratic penalty
        violation = torch.clamp(e_lat - self.lateral_limit, min=0.0)
        return (violation ** 2).mean()

    def _step(self, batch):
        pred_inter, pred_traj, pred_final, _ = self(batch)

        gt_ak   = batch.get("mpc_controls")    # (B, T, 2)
        gt_traj = batch.get("mpc_trajectory")  # (B, T, 2) ego frame
        route   = batch.get("route")           # (B, T, 2) ego frame

        if gt_ak is None:
            zero = torch.tensor(0.0, device=self.device)
            return zero, zero, zero, zero, zero, zero, zero, zero

        loss_a_inter, loss_k_inter, loss_ak_inter = self._ak_loss(pred_inter, gt_ak)
        loss_a_final, loss_k_final, loss_ak_final = self._ak_loss(pred_final, gt_ak)

        if gt_traj is not None:
            loss_traj = F.smooth_l1_loss(pred_traj, gt_traj.float())
        else:
            loss_traj = torch.tensor(0.0, device=self.device)

        if route is not None:
            loss_boundary = self._boundary_loss(pred_traj, route)
        else:
            loss_boundary = torch.tensor(0.0, device=self.device)

        loss_all = (
            self.inter_weight    * loss_ak_inter
            + self.traj_weight   * loss_traj
            + self.final_weight  * loss_ak_final
            + self.boundary_weight * loss_boundary
        )

        return loss_a_inter, loss_k_inter, loss_a_final, loss_k_final, loss_traj, loss_ak_final, loss_boundary, loss_all

    def training_step(self, batch, batch_idx):
        la_i, lk_i, la_f, lk_f, lt, lf, lb, loss_all = self._step(batch)

        if batch_idx == 0 and self.current_epoch % 5 == 0:
            print(f"\n[EPOCH {self.current_epoch}] Loss breakdown")
            print(f"  inter    — a: {la_i.item():.4f}  δ: {lk_i.item():.5f}")
            print(f"  traj     — xy: {lt.item():.4f}")
            print(f"  final    — a: {la_f.item():.4f}  δ: {lk_f.item():.5f}")
            print(f"  boundary — {lb.item():.5f}")
            print(f"  total: {loss_all.item():.4f}")

        bs  = self.cfg_train.batch_size
        syn = self.cfg.gpus > 1
        self.log("train/loss_inter",    self.inter_weight * (self.a_weight * la_i + self.k_weight * lk_i),
                 on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_traj",     lt,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_final",    lf,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_boundary", lb,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("train/loss_all",      loss_all, on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)

        return loss_all

    def validation_step(self, batch, batch_idx):
        la_i, lk_i, la_f, lk_f, lt, lf, lb, loss_all = self._step(batch)

        bs  = self.cfg_train.batch_size
        syn = self.cfg.gpus > 1
        self.log("val/loss_inter",    self.inter_weight * (self.a_weight * la_i + self.k_weight * lk_i),
                 on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_traj",     lt,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_final",    lf,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val/loss_boundary", lb,       on_step=False, on_epoch=True, prog_bar=False, sync_dist=syn, batch_size=bs)
        self.log("val_loss_all",      loss_all, on_step=False, on_epoch=True, prog_bar=True,  sync_dist=syn, batch_size=bs)

        return {"val_loss": loss_all}

    def on_after_backward(self):
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg_train.grad_norm_clip
        )
