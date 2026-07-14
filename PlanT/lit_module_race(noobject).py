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
            gt_acc  = mpc_controls_batch[..., 0].detach()
            gt_curv = mpc_controls_batch[..., 1].detach()

            print("gt curv mean:", mpc_controls_batch[...,1].mean().item())

            print("[DEBUG][GT]")
            print("  acc std :", gt_acc.std().item())
            print("  curv std:", gt_curv.std().item())

            pred_acc  = pred_controls[..., 0].detach()
            pred_curv = pred_controls[..., 1].detach()

            print("[DEBUG][PRED]")
            print("  acc std :", pred_acc.std().item())
            print("  curv std:", pred_curv.std().item())
            route_sample = batch["route"][0, 0]     # 첫 번째 배치의 첫 번째 점
            wp_sample = batch["waypoints"][0, 0]    # 첫 번째 배치의 첫 번째 점
            
            print(f"DEBUG: Route[0]={route_sample}, WP[0]={wp_sample}")
            
            if torch.allclose(route_sample, wp_sample):
                print("✅ Route and Waypoints are identical. (Good)")
            else:
                print("⚠️ Warning: Route and Waypoints are different!")

        if pred_controls is not None and mpc_controls_batch is not None:
            pred_acc_raw = pred_controls[..., 0]
            pred_curv_raw = pred_controls[..., 1]
            
            pred_acc_limited = torch.clamp(pred_acc_raw, min=-8.0, max=8.0)
            pred_curv_limited = torch.clamp(pred_curv_raw, min=-0.03, max=0.03)

            pred_controls_limited = torch.stack([pred_acc_limited, pred_curv_limited], dim=-1)
            
            # ==================== Normalize ====================
            pred_acc_norm = pred_controls[..., 0] / 8.0
            gt_acc_norm = mpc_controls_batch[..., 0] / 8.0
            
            pred_curv_norm = pred_controls[..., 1] / 0.03
            gt_curv_norm = mpc_controls_batch[..., 1] / 0.03
            # ===================== Control loss ==========================

            loss_acc = F.smooth_l1_loss(pred_acc_norm, gt_acc_norm)
            loss_curv = F.mse_loss(pred_curv_norm, gt_curv_norm)

            # # ==================== Trajectory loss (새로 추가) ====================
            B = pred_controls.shape[0]
            
            # Initial state (ego frame, origin)
            initial_state = torch.zeros((B, 4), device=pred_controls.device)
            initial_state[:, 2] = 0.0
            initial_state[:, 3] = batch["input_ego_speed"]  # v_0
            
            # Rollout predicted trajectory
            pred_traj = kinematic_forward_trapezoid(
                initial_state,
                pred_controls_limited,
                dt=0.1
            )  # (B, horizon+1, 4)
            
            # GT waypoints
            gt_waypoints = batch["waypoints"]  # (B, horizon, 2)
            
            # max_dist = 30.0 
        
            # ✅ Trajectory loss (normalized)
            TRAJ_SCALE = 10.0  # 10m characteristic scale
            pred_traj_norm = pred_traj[:, 1:, :2] / TRAJ_SCALE
            gt_waypoints_norm = gt_waypoints / TRAJ_SCALE
        
            loss_traj = F.smooth_l1_loss(pred_traj_norm, gt_waypoints_norm)

            # # Position loss (x, y)
            # loss_traj = F.smooth_l1_loss(
            #     pred_traj[:, 1:, :2],  # Skip initial state, (B, horizon, 2)
            #     gt_waypoints
            # )
            # ===================================================================
            acc_weight = self.cfg.model.get("acc_loss_weight", 1.0)
            curv_weight = self.cfg.model.get("curv_loss_weight", 1.0)
            traj_weight = self.cfg.model.get("traj_loss_weight", 1.0)

            losses["loss_acc"] = loss_acc
            losses["loss_curv"] = loss_curv
            losses["loss_traj"] = loss_traj
            
            losses["loss_mpc_controls"] = (
                acc_weight * loss_acc + 
                curv_weight * loss_curv + 
                traj_weight * loss_traj
            )
            # losses["loss_mpc_controls"] = (
            #     loss_acc + 
            #     curv_weight * loss_curv 
            # )
            # ======================================================
                    # ROLL-OUT CONSISTENCY CHECK (의미있는 버전)
            if batch_idx == 0:
                print("\n[ROLL-OUT CONSISTENCY CHECK]")
                
                B = mpc_controls_batch.shape[0]
                
                # t=0에서 실제 실행된 control은 curvatures[0]만
                # 나머지는 각 timestep에서 재수집된 값이어야 함
                # → 현재 데이터로는 검증 불가
                
                # 대신 확인할 것:
                # 1. GT waypoints[0] ≈ kinematic(v0, acc[0], curv[0]) * dt
                #    즉 첫 번째 스텝만 단일 step rollout으로 확인
                
                v0 = batch["input_ego_speed"]  # (B,)
                a0 = mpc_controls_batch[:, 0, 0]  # (B,)
                k0 = mpc_controls_batch[:, 0, 1]  # (B,)
                dt = 0.1
                
                # 단일 step 예측
                v1 = v0 + dt * a0
                theta1 = dt * k0 * v0 + (dt**2 / 2) * k0 * a0
                x1 = (dt / 2) * (v0 + v1 * torch.cos(theta1))
                y1 = (dt / 2) * (v1 * torch.sin(theta1))
                
                pred_step1 = torch.stack([x1, y1], dim=1)  # (B, 2)
                gt_step1   = batch["waypoints"][:, 0, :]   # (B, 2)
                
                err1 = torch.norm(pred_step1 - gt_step1, dim=1)
                
                print(f"  1-step kinematic vs GT waypoint[0]:")
                print(f"    pred: x={x1[0]:.3f}, y={y1[0]:.3f}")
                print(f"    GT:   x={gt_step1[0,0]:.3f}, y={gt_step1[0,1]:.3f}")
                print(f"    err mean: {err1.mean():.3f}m")
                print(f"    err max:  {err1.max():.3f}m")
                
                # 2. pred_controls로 rollout한 궤적이 GT waypoints와 얼마나 다른지
                initial_state = torch.zeros((B, 4), device=pred_controls.device)
                initial_state[:, 3] = batch["input_ego_speed"]
                
                pred_traj = kinematic_forward_trapezoid(initial_state, pred_controls_limited, dt=0.1)
                gt_traj   = batch["waypoints"]
                
                traj_err = torch.norm(pred_traj[:, 1:, :2] - gt_traj, dim=-1)
                
                print(f"\n  pred_controls rollout vs GT waypoints:")
                print(f"    step1 err:  {traj_err[:, 0].mean():.3f}m")
                print(f"    step8 err:  {traj_err[:, 7].mean():.3f}m")
                print(f"    step15 err: {traj_err[:, -1].mean():.3f}m")
                print(f"    mean err:   {traj_err.mean():.3f}m")
                
                # 3. GT waypoints 자체 sanity check
                wp = batch["waypoints"]
                step_dists = torch.norm(wp[:, 1:, :] - wp[:, :-1, :], dim=-1)  # (B, 14)
                print(f"\n  GT waypoints sanity:")
                print(f"    step dist mean: {step_dists.mean():.3f}m (기대값: ~v*0.1s)")
                print(f"    wp[0] x>0 ratio: {(wp[:, 0, 0] > 0).float().mean():.1%}")
                print(f"    wp[-1] dist from origin: {torch.norm(wp[:, -1, :], dim=-1).mean():.1f}m")
                
            if batch_idx == 0 and self.trainer.current_epoch % 5 == 0:
                gt_acc = mpc_controls_batch[..., 0].detach()
                gt_curv = mpc_controls_batch[..., 1].detach()
                pred_acc = pred_controls[..., 0].detach()
                pred_curv = pred_controls[..., 1].detach()
            
                print(f"\n[EPOCH {self.current_epoch}] Stats")    
                print(f"  GT:")
                print(f"    acc:  mean={gt_acc.mean():.4f}, std={gt_acc.std():.4f}")
                print(f"    acc: min={gt_acc.min().item():.6f}, max={gt_acc.max().item():.6f}")
                print(f"    curv: mean={gt_curv.mean():.6f}, std={gt_curv.std():.6f}")
                print(f"    curv: min={gt_curv.min().item():.6f}, max={gt_curv.max().item():.6f}")
                print(f"  PRED:")
                print(f"    acc:  mean={pred_acc.mean():.4f}, std={pred_acc.std():.4f}")
                print(f"    curv: mean={pred_curv.mean():.6f}, std={pred_curv.std():.6f}")
                print(f"  Ratio (PRED/GT):")
                print(f"    acc_std:  {pred_acc.std()/gt_acc.std()*100:.1f}%")
                print(f"    curv_std: {pred_curv.std()/gt_curv.std()*100:.1f}%")

                print(f"\n[EPOCH {self.current_epoch}] Loss breakdown")
                print(f"  loss_acc:  {loss_acc.item():.6f}")
                print(f"  loss_curv: {loss_curv.item():.6f}")
                print(f"  loss_traj: {loss_traj.item():.6f}")
                print(f"  Weighted:")
                print(f"    acc:  {loss_acc.item():.6f} (×1.0)")
                print(f"    curv: {curv_weight * loss_curv.item():.6f} (×{curv_weight})")
                print(f"    traj: {traj_weight * loss_traj.item():.6f} (×{traj_weight})")
                total_weighted = loss_acc.item() + curv_weight * loss_curv.item() + traj_weight * loss_traj.item()
                print(f"  Total: {total_weighted:.6f}")
                print(f"  Ratio: acc={loss_acc.item()/total_weighted*100:.1f}%, "
                    f"curv={(curv_weight*loss_curv.item())/total_weighted*100:.1f}%, "
                    f"traj={(traj_weight*loss_traj.item())/total_weighted*100:.1f}%")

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
                # ✅ Clamp 추가 (training과 동일)
                pred_acc_raw = pred_controls[..., 0]
                pred_curv_raw = pred_controls[..., 1]
                
                pred_acc_limited = torch.clamp(pred_acc_raw, min=-8.0, max=8.0)
                pred_curv_limited = torch.clamp(pred_curv_raw, min=-0.03, max=0.03)
                
                pred_controls_limited = torch.stack([pred_acc_limited, pred_curv_limited], dim=-1)
                
                # Normalize
                pred_acc_norm = pred_controls[..., 0] / 8.0
                gt_acc_norm = mpc_controls_batch[..., 0] / 8.0
                
                pred_curv_norm = pred_controls[..., 1] / 0.03
                gt_curv_norm = mpc_controls_batch[..., 1] / 0.03
                
                # Control loss
                loss_acc = F.smooth_l1_loss(pred_acc_norm, gt_acc_norm)
                loss_curv = F.mse_loss(pred_curv_norm, gt_curv_norm)
                
                losses["val_loss_acc"] = loss_acc
                losses["val_loss_curv"] = loss_curv
                
                # Trajectory loss (kinematic rollout)
                dt = 0.1
                initial_state = torch.zeros((pred_controls.shape[0], 4), 
                                           device=pred_controls.device)
                initial_state[:, 3] = batch["input_ego_speed"]
                
                pred_traj = kinematic_forward_trapezoid(
                    initial_state, 
                    pred_controls_limited, 
                    dt=dt
                )
                
                gt_waypoints = batch["waypoints"]
                # loss_traj = F.smooth_l1_loss(
                #     pred_traj[:, 1:, :2], 
                #     gt_waypoints
                # )
                    
                # ✅ Trajectory loss normalized
                TRAJ_SCALE = 10.0
                pred_traj_norm = pred_traj[:, 1:, :2] / TRAJ_SCALE
                gt_waypoints_norm = gt_waypoints / TRAJ_SCALE
                
                loss_traj = F.smooth_l1_loss(pred_traj_norm, gt_waypoints_norm)
                
                
                losses["val_loss_traj"] = loss_traj
                
                # Total control loss
                acc_weight = self.cfg.model.get("acc_loss_weight", 1.0)
                curv_weight = self.cfg.model.get("curv_loss_weight", 1.0)
                traj_weight = self.cfg.model.get("traj_loss_weight", 1.0)
                
                losses["val_loss_mpc_controls"] = (
                    acc_weight * loss_acc + 
                    curv_weight * loss_curv + 
                    traj_weight * loss_traj
                )
        
        # Total loss
        total_loss = losses.get("val_loss_mpc_controls", torch.tensor(0.0))
        losses["val_loss_all"] = total_loss
        
        # ✅ Log all losses
        self.log_dict(losses, on_step=False, on_epoch=True, prog_bar=True)
        
        return {"val_loss": total_loss}

        # ✅ Validation epoch end
    
    def on_validation_epoch_end(self):
        """Validation epoch 끝날 때 통계 출력"""
        
        # Validation loader에서 한 배치 가져오기
        val_loader = self.trainer.val_dataloaders
        if val_loader is None:
            return
        
        batch = next(iter(val_loader))
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        with torch.no_grad():
            _, _, pred_plan, _ = self.model(batch)
            pred_controls = pred_plan[3]
            
            if pred_controls is not None:
                mpc_controls_batch = batch.get("mpc_controls", None)
                
                if mpc_controls_batch is not None:
                    # Statistics
                    gt_acc = mpc_controls_batch[..., 0]
                    pred_acc = pred_controls[..., 0]
                    
                    gt_curv = mpc_controls_batch[..., 1]
                    pred_curv = pred_controls[..., 1]
                    
                    acc_std_ratio = pred_acc.std() / (gt_acc.std() + 1e-8)
                    curv_std_ratio = pred_curv.std() / (gt_curv.std() + 1e-8)
                    
                    print(f"\n[VAL EPOCH {self.current_epoch}] Stats")
                    print(f"  GT:")
                    print(f"    acc:  mean={gt_acc.mean():.4f}, std={gt_acc.std():.4f}")
                    print(f"    curv: mean={gt_curv.mean():.6f}, std={gt_curv.std():.6f}")
                    print(f"  PRED:")
                    print(f"    acc:  mean={pred_acc.mean():.4f}, std={pred_acc.std():.4f}")
                    print(f"    curv: mean={pred_curv.mean():.6f}, std={pred_curv.std():.6f}")
                    print(f"  Ratio (PRED/GT):")
                    print(f"    acc_std:  {acc_std_ratio*100:.1f}%")
                    print(f"    curv_std: {curv_std_ratio*100:.1f}%")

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
