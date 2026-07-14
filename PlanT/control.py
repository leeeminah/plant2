# 역변환 
def controls_to_kinematic(throttle, brake, steering, velocity,
                         wheelbase=2.875, max_steer_angle=25.0):
    """
    Inverse conversion: (throttle, brake, steering) → (acceleration, curvature)
    
    Must match the forward conversion in control_to_carla()
    
    Args:
        throttle: (B, H) - [0, 1]
        brake: (B, H) - [0, 1]
        steering: (B, H) - [-1, 1] (normalized)
        velocity: (B,) or (B, H) - [m/s]
        wheelbase: vehicle wheelbase [m]
        max_steer_angle: maximum steering angle [degrees]
    
    Returns:
        acceleration: (B, H) - [m/s²]
        curvature: (B, H) - [1/m]
    """
    # ==================== Throttle/Brake → Acceleration ====================
    is_braking = brake > throttle
    acceleration = torch.where(
        is_braking,
        brake * (-8.0),     # Brake: [-8, 0]
        throttle * 8.0      # Throttle: [0, 8]
    )
    
    # ==================== Steering → Curvature ====================
    # steering ∈ [-1, 1] → steering_angle ∈ [-max_steer, max_steer]
    max_steer_rad = torch.deg2rad(torch.tensor(max_steer_angle, 
                                               device=steering.device,
                                               dtype=steering.dtype))
    
    steering_angle = steering * max_steer_rad  # rad
    
    # Bicycle model inverse: κ = tan(δ) / L
    curvature = torch.tan(steering_angle) / wheelbase
    
    return acceleration, curvature

def training_step(self, batch, batch_idx):
    self.model.current_epoch = self.current_epoch
    
    # GT: (B, 15, 3) - [throttle, brake, steering]
    gt_controls = batch.get("mpc_controls")
    
    # Forward
    _, _, pred_plan, _ = self(batch)
    pred_controls = pred_plan[3]  # (B, 15, 3)
    
    losses = {}
    
    if pred_controls is not None and gt_controls is not None:
        # Extract
        pred_throttle = pred_controls[..., 0]  # (B, 15)
        pred_brake = pred_controls[..., 1]
        pred_steer = pred_controls[..., 2]
        
        gt_throttle = gt_controls[..., 0]
        gt_brake = gt_controls[..., 1]
        gt_steer = gt_controls[..., 2]
        
        # Clamp
        pred_throttle = torch.clamp(pred_throttle, 0.0, 1.0)
        pred_brake = torch.clamp(pred_brake, 0.0, 1.0)
        pred_steer = torch.clamp(pred_steer, -1.0, 1.0)
        
        # ==================== Control Loss ====================
        loss_throttle = F.smooth_l1_loss(pred_throttle, gt_throttle)
        loss_brake = F.smooth_l1_loss(pred_brake, gt_brake)
        loss_steer = F.mse_loss(pred_steer, gt_steer)
        
        losses["loss_throttle"] = loss_throttle
        losses["loss_brake"] = loss_brake
        losses["loss_steer"] = loss_steer
        
        # ==================== Convert to Kinematic ====================
        B = pred_controls.shape[0]
        ego_speed = batch["input_ego_speed"]  # (B,)
        
        # Convert
        pred_acc, pred_curv = controls_to_kinematic(
            pred_throttle, pred_brake, pred_steer, ego_speed
        )
        
        # Stack for rollout
        pred_kinematic = torch.stack([pred_acc, pred_curv], dim=-1)  # (B, 15, 2)
        
        # ==================== Trajectory Loss ====================
        initial_state = torch.zeros((B, 4), device=pred_controls.device)
        initial_state[:, 3] = ego_speed
        
        pred_traj = kinematic_forward_trapezoid(
            initial_state,
            pred_kinematic,
            dt=0.1
        )  # (B, 16, 4)
        
        gt_waypoints = batch["waypoints"]  # (B, 15, 2)
        
        loss_traj = F.smooth_l1_loss(
            pred_traj[:, 1:, :2],
            gt_waypoints
        )
        
        losses["loss_traj"] = loss_traj
        
        # ==================== Total Loss ====================
        traj_weight = self.cfg.model.get("traj_loss_weight", 0.05)
        
        losses["loss_all"] = (
            loss_throttle + 
            loss_brake + 
            loss_steer + 
            traj_weight * loss_traj
        )
        
        # ==================== Debug ====================
        if batch_idx == 0 and self.current_epoch % 5 == 0:
            print(f"\n[EPOCH {self.current_epoch}] Stats")
            print(f"  GT: throttle={gt_throttle.mean():.3f}, "
                  f"brake={gt_brake.mean():.3f}, "
                  f"steer={gt_steer.mean():.3f}")
            print(f"  PRED: throttle={pred_throttle.mean():.3f}, "
                  f"brake={pred_brake.mean():.3f}, "
                  f"steer={pred_steer.mean():.3f}")
            
            traj_err = torch.norm(pred_traj[:, 1:, :2] - gt_waypoints, dim=-1)
            print(f"  Traj err: step1={traj_err[:, 0].mean():.3f}m, "
                  f"step15={traj_err[:, -1].mean():.3f}m")
            
            print(f"  Loss: throttle={loss_throttle.item():.4f}, "
                  f"brake={loss_brake.item():.4f}, "
                  f"steer={loss_steer.item():.4f}, "
                  f"traj={loss_traj.item():.4f}")
    
    else:
        losses["loss_all"] = torch.tensor(0.0, device=self.device)
    
    # Log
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
    
    return losses["loss_all"]