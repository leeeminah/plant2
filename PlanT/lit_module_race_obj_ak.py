"""
LitHFLM (a, δ) — object 학습용, ★롤아웃 제거 버전★
────────────────────────────────────────────────────────────────────────
접근 B(가속 a, 조향각 δ 예측)에서 kinematic 롤아웃 궤적손실을 뺀 형태.

손실 = acc_weight·loss_acc + delta_weight·loss_delta
  - loss_acc   = smooth_l1(pred_a/ACC_SCALE, gt_a/ACC_SCALE)
  - loss_delta = mse(pred_δ/DELTA_SCALE, gt_δ/DELTA_SCALE)
  - ❌ loss_traj / kinematic_forward_trapezoid / roll-out consistency  → 전부 제거

모델   : model_race.py HFLM (제어헤드 3D 출력 → [0]=a, [1]=δ만 사용)
데이터 : dataset_race_obj_ak.py (mpc_controls=[a, δ] + object 토큰)

스케일(=손실 밸런스용, 출력 스케일 무관): 데이터 실측 δ(rad) std≈0.07.
        → DELTA_SCALE=0.07 (δ_norm 단위분산 → acc와 밸런스).
        물리 최댓값(max_steer=1.22)으로 잡으면 δ_norm이 쪼그라들어 δ 학습이 죽으므로 X.
        acc/δ 밸런스 미세조정은 acc_loss_weight / delta_loss_weight로.
"""

import logging

import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch import nn
from torch.optim.lr_scheduler import MultiStepLR
from torchmetrics import Accuracy

from model_race import HFLM

from plant_variables import PlanTVariables

logger = logging.getLogger(__name__)

# 정규화 스케일 = 손실 밸런스용 (출력 스케일과 무관: 헤드는 raw a,δ 출력 → 추론서 δ/max_steer, a/a_max).
#   데이터 std 기준으로 a·δ 손실이 비슷하게 기여하도록 잡음 (물리 최댓값으로 잡으면 δ 학습이 죽음).
ACC_SCALE   = 4.6    # a(m/s²) 실측 std≈4.6 → a_norm ≈ 단위분산 (8.0은 noobject 유산; std 0.58이라 a 과소가중이었음)
DELTA_SCALE = 0.07   # δ(rad) 실측 std≈0.074 → δ_norm ≈ 단위분산 (acc와 밸런스)


class LitHFLM(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()

        self.cfg = cfg
        self.plant_variables = PlanTVariables()
        self.cfg_train = self.cfg.model.training
        self.model = HFLM(self.cfg.model.network, self.cfg)

        self.metrics_forecasting_acc = nn.ModuleList(
            [Accuracy(task="multiclass", num_classes=classes) for classes in self.model.vocab_size]
        )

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

    # ──────────────────────────────────────────────────────────────
    def _ak_loss(self, pred_controls, mpc_controls_batch):
        """(a, κ) 제어손실 — 롤아웃 없음."""
        pred_acc_norm = pred_controls[..., 0] / ACC_SCALE
        gt_acc_norm   = mpc_controls_batch[..., 0] / ACC_SCALE

        pred_curv_norm = pred_controls[..., 1] / CURV_SCALE
        gt_curv_norm   = mpc_controls_batch[..., 1] / CURV_SCALE

        loss_acc  = F.smooth_l1_loss(pred_acc_norm,  gt_acc_norm)
        loss_curv = F.mse_loss(pred_curv_norm, gt_curv_norm)
        return loss_acc, loss_curv

    # ──────────────────────────────────────────────────────────────
    def training_step(self, batch, batch_idx):
        self.model.current_epoch = self.current_epoch

        mpc_controls_batch = batch.get("mpc_controls")
        _, _, pred_plan, _ = self(batch)
        pred_controls = pred_plan[3]

        losses = {}

        if pred_controls is not None and mpc_controls_batch is not None:
            loss_acc, loss_curv = self._ak_loss(pred_controls, mpc_controls_batch)

            acc_weight  = self.cfg.model.get("acc_loss_weight",  1.0)
            curv_weight = self.cfg.model.get("curv_loss_weight", 1.0)

            losses["loss_acc"]  = loss_acc
            losses["loss_curv"] = loss_curv
            losses["loss_mpc_controls"] = acc_weight * loss_acc + curv_weight * loss_curv

            # 진단 로그 (5 epoch마다) — 롤아웃 관련 전부 제거, std 비율만
            if batch_idx == 0 and self.current_epoch % 5 == 0:
                gt_acc  = mpc_controls_batch[..., 0].detach()
                gt_curv = mpc_controls_batch[..., 1].detach()
                pr_acc  = pred_controls[..., 0].detach()
                pr_curv = pred_controls[..., 1].detach()
                print(f"\n[EPOCH {self.current_epoch}] (a,κ) no-rollout")
                print(f"  loss_acc={loss_acc.item():.5f}  loss_curv={loss_curv.item():.5f}  "
                      f"total={losses['loss_mpc_controls'].item():.5f}")
                print(f"  acc  GT μ{gt_acc.mean():.3f}/σ{gt_acc.std():.3f} | "
                      f"PRED μ{pr_acc.mean():.3f}/σ{pr_acc.std():.3f} "
                      f"(σ비 {pr_acc.std()/(gt_acc.std()+1e-8)*100:.0f}%)")
                print(f"  curv GT σ{gt_curv.std():.5f} | PRED σ{pr_curv.std():.5f} "
                      f"(σ비 {pr_curv.std()/(gt_curv.std()+1e-8)*100:.0f}%)")
        else:
            losses["loss_mpc_controls"] = torch.tensor(0.0, device=self.device)

        for name, loss in losses.items():
            self.log(f"train/{name}", loss, on_step=False, on_epoch=True,
                     prog_bar=True, sync_dist=self.cfg.gpus > 1,
                     batch_size=self.cfg.model.training.batch_size)

        loss_all = losses["loss_mpc_controls"]
        self.log("train/loss_all", loss_all, on_step=False, on_epoch=True,
                 prog_bar=True, sync_dist=self.cfg.gpus > 1,
                 batch_size=self.cfg.model.training.batch_size)
        return loss_all

    # ──────────────────────────────────────────────────────────────
    def validation_step(self, batch, batch_idx):
        _, _, pred_plan, _ = self.model(batch)
        pred_controls = pred_plan[3]

        losses = {}
        if self.model.use_mpc_controls and pred_controls is not None:
            mpc_controls_batch = batch.get("mpc_controls", None)
            if mpc_controls_batch is not None:
                loss_acc, loss_curv = self._ak_loss(pred_controls, mpc_controls_batch)

                acc_weight  = self.cfg.model.get("acc_loss_weight",  1.0)
                curv_weight = self.cfg.model.get("curv_loss_weight", 1.0)

                losses["val_loss_acc"]  = loss_acc
                losses["val_loss_curv"] = loss_curv
                losses["val_loss_mpc_controls"] = acc_weight * loss_acc + curv_weight * loss_curv

        total_loss = losses.get("val_loss_mpc_controls", torch.tensor(0.0, device=self.device))
        losses["val_loss_all"] = total_loss

        self.log_dict(losses, on_step=False, on_epoch=True, prog_bar=True,
                      sync_dist=self.cfg.gpus > 1,
                      batch_size=self.cfg.model.training.batch_size)
        return {"val_loss": total_loss}

    def on_after_backward(self):
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg_train.grad_norm_clip
        )
