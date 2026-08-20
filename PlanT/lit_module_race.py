import logging
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch import nn
from torch.optim.lr_scheduler import MultiStepLR
from torchmetrics import Accuracy

from model_race import HFLM

from plant_variables import PlanTVariables

logger = logging.getLogger(__name__)

# ==================== 추가: Kinematic model ====================
def kinematic_forward_trapezoid(initial_state, controls, dt=0.1):
    """
    Trapezoid integration (same as MPC dynamics)
    
    Args:
        initial_state: (B, 4) [x, y, theta, v]
        controls: (B, horizon, 2) [a, kappa]
        dt: time step (0.1s)
    
    Returns:
        trajectory: (B, horizon+1, 4) [x, y, theta, v]
    """
    B, H, _ = controls.shape
    
    trajectory = [initial_state]
    state = initial_state
    
    for t in range(H):
        x, y, theta, v = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
        a = controls[:, t, 0]
        kappa = controls[:, t, 1]
        
        # Velocity (Euler)
        v_next = v + dt * a
        
        # Heading (2nd order)
        theta_next = theta + dt * kappa * v + (dt**2 / 2) * kappa * a
        
        # Position (trapezoid)
        x_next = x + (dt / 2) * (
            v * torch.cos(theta) + v_next * torch.cos(theta_next)
        )
        y_next = y + (dt / 2) * (
            v * torch.sin(theta) + v_next * torch.sin(theta_next)
        )
        
        state = torch.stack([x_next, y_next, theta_next, v_next], dim=1)
        trajectory.append(state)
    
    return torch.stack(trajectory, dim=1)
# ================================================================

class LitHFLM(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters()

        self.cfg = cfg

        self.plant_variables = PlanTVariables()

        # self.wp_rep = self.cfg.model.waypoints.representation

        # self.last_epoch = 0
        self.cfg_train = self.cfg.model.training
        self.model = HFLM(self.cfg.model.network, self.cfg)

        # (a, δ) 정규화 상수 = 실제 데이터 범위 + 여유 (tanh 포화 방지)
        #   a: 데이터 max 13 + 여유 → 15 (max가 0.87 매핑)
        #   δ: 데이터 max 0.25(14.4°) + 여유 → 0.35 (max가 0.72 매핑; 1.22는 5배 과대였음)
        self.A_MAX     = self.cfg.model.get("a_max", 15.0)      # m/s²
        self.DELTA_MAX = self.cfg.model.get("delta_max", 0.35)  # rad (=20°)

        # # Loss functions
        # self.criterion_speed = nn.CrossEntropyLoss() # weight & label smoothing
        # self.criterion_forecast = nn.CrossEntropyLoss(ignore_index=-999)

        # Metrics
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

    def training_step(self, batch, batch_idx):

        self.model.current_epoch = self.current_epoch
        waypoints_batch = batch["waypoints"]
        path_batch = batch["route"]
        targetspeed_batch = batch["target_speed"]

        # MPC controls
        mpc_controls_batch = batch.get("mpc_controls")
 
        # # 데이터 로드 직후 확인
        # gt_curvs = mpc_controls_batch[..., 1]
        # print(f"GT curv: mean={gt_curvs.mean():.4f}, std={gt_curvs.std():.4f}")
        # print(f"GT curv zeros ratio: {(gt_curvs.abs() < 0.01).float().mean():.2%}")

        # logits, targets, pred_plan, _ = self(batch)
        _, _, pred_plan, _ = self(batch)
        pred_controls = pred_plan[3] 

        losses = {}

        if (
            batch_idx == 0
            and self.current_epoch == 0
            and pred_controls is not None
            and mpc_controls_batch is not None
        ):
            print("[DEBUG][GT] (a, δ)")
            print(f"  a:  mean={mpc_controls_batch[...,0].mean():.3f}, std={mpc_controls_batch[...,0].std():.3f} m/s²")
            print(f"  δ:  mean={mpc_controls_batch[...,1].mean():.4f}, std={mpc_controls_batch[...,1].std():.4f} rad")

        if pred_controls is not None and mpc_controls_batch is not None:
            # 타겟 = (a, δ). 스케일 차(a~±13, δ~±1.22) → 정규화해서 학습, tanh로 [-1,1] bound
            A_MAX, DELTA_MAX = self.A_MAX, self.DELTA_MAX
            pred_a     = torch.tanh(pred_controls[..., 0])                 # 정규화 예측 [-1,1]
            pred_delta = torch.tanh(pred_controls[..., 1])
            gt_a     = (mpc_controls_batch[..., 0] / A_MAX).clamp(-1, 1)   # 정규화 GT
            gt_delta = (mpc_controls_batch[..., 1] / DELTA_MAX).clamp(-1, 1)

            loss_a     = F.smooth_l1_loss(pred_a,     gt_a)
            loss_delta = F.smooth_l1_loss(pred_delta, gt_delta)

            a_weight     = self.cfg.model.get("a_loss_weight",     1.0)
            delta_weight = self.cfg.model.get("delta_loss_weight", 2.0)   # 조향 더 중요

            losses["loss_a"]     = loss_a
            losses["loss_delta"] = loss_delta

            losses["loss_mpc_controls"] = a_weight * loss_a + delta_weight * loss_delta
            if batch_idx == 0 and self.trainer.current_epoch % 5 == 0:
                print(f"\n[EPOCH {self.current_epoch}] Loss breakdown (정규화)")
                print(f"  loss_a:     {loss_a.item():.4f} (×{a_weight})")
                print(f"  loss_delta: {loss_delta.item():.4f} (×{delta_weight})")

        else: 
            losses["loss_mpc_controls"] = torch.tensor(0.0, device=self.device)
            
        for name, loss in losses.items():
            self.log(
                f"train/{name}",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=self.cfg.gpus > 1,
                batch_size=self.cfg.model.training.batch_size,
            )

        # weights = {
        #     # "loss_wp": self.cfg.model.waypoints.get("wps_weight", 0.2), 
        #     # "loss_forecast": self.cfg.model.pre_training.get("forecastLoss_weight", 0),
        #     # "loss_path": self.cfg.model.waypoints.get("path_weight", 1),
        #     # "loss_egospeed": self.cfg.model.waypoints.get("speed_weight", 1),
        #     "loss_mpc_controls": self.cfg.model.get("mpc_control_weight", 1.0),  # ✅ 추가
        # }

        # loss_all = sum([loss * weights.get(name, 0.0) for name, loss in losses.items()])
        loss_all = losses["loss_mpc_controls"] 

        self.log(
            "train/loss_all",
            loss_all,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=self.cfg.gpus > 1,
            batch_size=self.cfg.model.training.batch_size,
        )

        return loss_all

    def validation_step(self, batch, batch_idx):
        """Validation step - training_step과 거의 동일"""
        
        # Forward pass
        logits, targets, pred_plan, attn_map = self.model(batch)
        
        pred_path, pred_wps, pred_speed, pred_controls = pred_plan
        
        losses = {}
        
        # ==================== MPC Controls Loss ====================
        if self.model.use_mpc_controls and pred_controls is not None:
            mpc_controls_batch = batch.get("mpc_controls", None)
            
            if mpc_controls_batch is not None:
                pred_a     = torch.tanh(pred_controls[..., 0])
                pred_delta = torch.tanh(pred_controls[..., 1])
                gt_a     = (mpc_controls_batch[..., 0] / self.A_MAX).clamp(-1, 1)
                gt_delta = (mpc_controls_batch[..., 1] / self.DELTA_MAX).clamp(-1, 1)

                loss_a     = F.smooth_l1_loss(pred_a,     gt_a)
                loss_delta = F.smooth_l1_loss(pred_delta, gt_delta)

                a_weight     = self.cfg.model.get("a_loss_weight",     1.0)
                delta_weight = self.cfg.model.get("delta_loss_weight", 2.0)

                losses["val_loss_a"]     = loss_a
                losses["val_loss_delta"] = loss_delta
                losses["val_loss_mpc_controls"] = a_weight * loss_a + delta_weight * loss_delta

        # Total loss
        total_loss = losses.get("val_loss_mpc_controls", torch.tensor(0.0))
        losses["val_loss_all"] = total_loss

        # std ratio log (δ 정규화 기준)
        if self.model.use_mpc_controls and pred_controls is not None:
            mpc_controls_batch = batch.get("mpc_controls", None)
            if mpc_controls_batch is not None:
                losses["val/pred_delta_std"] = torch.tanh(pred_controls[..., 1]).std()
                losses["val/gt_delta_std"]   = (mpc_controls_batch[..., 1] / self.DELTA_MAX).std()

        self.log_dict(losses, on_step=False, on_epoch=True, prog_bar=True)

        return {"val_loss": total_loss}

    def on_validation_epoch_end(self):
        pass

    def on_after_backward(self):
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg_train.grad_norm_clip
        )

    # # Torch version of get_two_hot_encoding in data.py which also works with batches
    # # target_speed Bx1, config_target_speeds C, brake Bx1
    def get_two_hot_encoding(self, target_speed, config_target_speeds, brake):
        if torch.any(target_speed < 0):
            raise ValueError('Target speed value must be non-negative for two-hot encoding.')
        
        # Calculate two-hot labes as described in https://arxiv.org/pdf/2403.03950.pdf
        labels = torch.zeros(target_speed.shape[0], len(config_target_speeds), device=target_speed.device)

        # Compare each target speed with the config speeds
        diffs = (config_target_speeds > target_speed[:, None]).float()
        vals, idxs = diffs.max(dim=1)

        # Doing this calculation for all rows and fixing the exceptions later
        upper_ind = idxs
        lower_ind = idxs - 1
        upper_val = config_target_speeds[upper_ind]
        lower_val = config_target_speeds[lower_ind]

        lower_weight = (upper_val-target_speed) / (upper_val - lower_val)
        upper_weight = (target_speed-lower_val) / (upper_val - lower_val)

        labels[torch.arange(target_speed.shape[0]), lower_ind] = lower_weight
        labels[torch.arange(target_speed.shape[0]), upper_ind] = upper_weight

        # Clear rows where brake or no config value greater than target speed
        labels[torch.logical_or(brake, vals==0)] = 0

        # Set brake rows to 0
        labels[brake, 0] = 1.0

        # Set rows with max speed and without brake pressed to last bin
        labels[torch.logical_and(vals==0, ~brake), -1] = 1.0

        return labels
