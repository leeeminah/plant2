import logging

import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch import nn
from torch.optim.lr_scheduler import MultiStepLR

from model_race_ak import HFLM

from plant_variables import PlanTVariables

logger = logging.getLogger(__name__)


class LitHFLM(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()

        self.cfg = cfg
        self.cfg_train = self.cfg.model.training
        self.model = HFLM(self.cfg.model.network, self.cfg)

        # [a, κ] loss weights — acceleration 단위(~8 m/s²) vs curvature 단위(~0.37 m⁻¹) 보정
        self.a_weight = self.cfg.model.get("a_loss_weight", 1.0)
        self.k_weight = self.cfg.model.get("k_loss_weight", 20.0)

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

    def _compute_ak_losses(self, pred_controls, mpc_controls_batch):
        """[a, κ] GT와 예측값 사이의 loss 계산"""
        pred_a = pred_controls[..., 0]          # (B, T)
        pred_k = pred_controls[..., 1]

        gt_a = mpc_controls_batch[..., 0].float()
        gt_k = mpc_controls_batch[..., 1].float()

        loss_a = F.smooth_l1_loss(pred_a, gt_a)
        loss_k = F.smooth_l1_loss(pred_k, gt_k)

        loss_all = self.a_weight * loss_a + self.k_weight * loss_k

        return loss_a, loss_k, loss_all

    def training_step(self, batch, batch_idx):
        _, _, pred_plan, _ = self(batch)
        pred_controls     = pred_plan[3]            # (B, T, 2): [a, κ]
        mpc_controls_batch = batch.get("mpc_controls")  # (B, T, 2): [a, κ]

        if pred_controls is not None and mpc_controls_batch is not None:
            loss_a, loss_k, loss_all = self._compute_ak_losses(pred_controls, mpc_controls_batch)

            if batch_idx == 0 and self.current_epoch % 5 == 0:
                print(f"\n[EPOCH {self.current_epoch}] Loss breakdown")
                print(f"  loss_a: {loss_a.item():.4f} (×{self.a_weight})")
                print(f"  loss_k: {loss_k.item():.5f} (×{self.k_weight})")
                print(f"  loss_all: {loss_all.item():.4f}")
        else:
            loss_a = loss_k = loss_all = torch.tensor(0.0, device=self.device)

        self.log("train/loss_a",   loss_a,   on_step=False, on_epoch=True, prog_bar=False,
                 sync_dist=self.cfg.gpus > 1, batch_size=self.cfg_train.batch_size)
        self.log("train/loss_k",   loss_k,   on_step=False, on_epoch=True, prog_bar=False,
                 sync_dist=self.cfg.gpus > 1, batch_size=self.cfg_train.batch_size)
        self.log("train/loss_all", loss_all, on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=self.cfg.gpus > 1, batch_size=self.cfg_train.batch_size)

        return loss_all

    def validation_step(self, batch, batch_idx):
        _, _, pred_plan, _ = self(batch)
        pred_controls      = pred_plan[3]
        mpc_controls_batch = batch.get("mpc_controls")

        if pred_controls is not None and mpc_controls_batch is not None:
            loss_a, loss_k, loss_all = self._compute_ak_losses(pred_controls, mpc_controls_batch)
        else:
            loss_a = loss_k = loss_all = torch.tensor(0.0, device=self.device)

        self.log("val/loss_a",    loss_a,   on_step=False, on_epoch=True, prog_bar=False,
                 sync_dist=self.cfg.gpus > 1, batch_size=self.cfg_train.batch_size)
        self.log("val/loss_k",    loss_k,   on_step=False, on_epoch=True, prog_bar=False,
                 sync_dist=self.cfg.gpus > 1, batch_size=self.cfg_train.batch_size)
        self.log("val_loss_all",  loss_all, on_step=False, on_epoch=True, prog_bar=True,
                 sync_dist=self.cfg.gpus > 1, batch_size=self.cfg_train.batch_size)

        return {"val_loss": loss_all}

    def on_after_backward(self):
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg_train.grad_norm_clip
        )
