"""
MPC Control Inference Agent for Racing
Predicts acceleration and curvature using trained PlanT model
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import carla

from pathlib import Path
from omegaconf import OmegaConf

from model_race import HFLM
from dataset_race import PlanTDataset


class MPCControlAgent:
    """
    Agent that predicts MPC controls (acceleration, curvature) using PlanT
    """
    
    def __init__(self, checkpoint_path, config_path=None):
        """
        Args:
            checkpoint_path: Path to .ckpt file
            config_path: Path to config.yaml (optional)
        """
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # print(f"Using device: {agent.model.device}")
        # print(f"CUDA available: {torch.cuda.is_available()}")
                
        # Load config
        if config_path is None:
            config_path = "/workspace/plant2/PlanT/config/config.yaml"
        
        with open(config_path, 'r') as f:
            cfg = OmegaConf.load(f)
        
        # Load model config
        model_config_path = "/workspace/plant2/PlanT/config/model/PlanT.yaml"
        with open(model_config_path, 'r') as f:
            model_cfg = OmegaConf.load(f)
        
        cfg.model = model_cfg
        self.cfg = cfg
        
        # Load checkpoint
        print(f"Loading checkpoint: {checkpoint_path}")
        # checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Initialize model
        from lit_module_race import LitHFLM
        self.model = LitHFLM.load_from_checkpoint(
            checkpoint_path,
            cfg=cfg,
            map_location=self.device
        )
        self.model.eval()
        self.model.to(self.device)
        
        print(f"Model loaded successfully on {self.device}")
        print(f"MPC controls enabled: {self.model.model.use_mpc_controls}")

        # Initialize dataset helper (for preprocessing)
        self.dataset = PlanTDataset(
            root="/workspace/data/dummy",  # Not used for inference
            cfg=cfg,
            shared_dict=None
        )
        
        # ==================== ✅ GPU Warm-up ====================
        print("Warming up GPU...")
        dummy_route = np.random.randn(20, 2).astype(np.float32)
        
        # 3번 warm-up 추론
        for i in range(3):
            _ = self.predict(
                input_ego_speed=10.0,
                route=dummy_route,
                speed_limit=50.0,
                target_speed=15.0
            )
        
        print("✅ GPU warm-up completed")
        # =======================================================

    
    @torch.inference_mode()
    def predict(self, 
                input_ego_speed,           # float: m/s
                route,               # np.array: (20, 2) - local frame
                bounding_boxes=None, # list of dicts
                speed_limit=50.0,    # float: km/h
                target_speed=None):  # ✅ float: m/s (from raceline velocity)
        """
        Predict MPC controls from current state
        
        Args:
            ego_speed: Current speed in m/s
            route: Route waypoints in ego frame (20, 2)
            bounding_boxes: Optional list of bounding boxes
            speed_limit: Speed limit in km/h
            target_speed: Target speed in m/s (from raceline velocity) - ✅ ADDED
        
        Returns:
            controls: dict with keys:
                - acceleration: scalar (m/s²)
                - curvature: scalar (1/m) - FEEDBACK ONLY (κ_fb)
                - waypoints: np.array (M, 2) - predicted trajectory
        """
        
        # ==================== Preprocess inputs ====================
        
        # # ✅ Timing 시작
        # import time
        # t0 = time.perf_counter()
        
        # 1. Route (20 points)
        route_tensor = torch.tensor(route, dtype=torch.float32).unsqueeze(0)
        route_tensor = route_tensor.to(self.device)
        
        # 2. Speed limit category
        speed_limit_kmh = round(speed_limit)
        speed_cat = self.dataset.speed_cats.get(speed_limit_kmh, 1)
        speed_limit_tensor = torch.tensor([speed_cat], dtype=torch.int).to(self.device)
        
        # 3. Ego speed
        ego_speed_tensor = torch.tensor([input_ego_speed], dtype=torch.float32).to(self.device)
        
        # 4. ✅ Target speed (raceline velocity or fallback to ego)
        if target_speed is None:
            print("⚠️  WARNING: target_speed not provided, using ego_speed as fallback")
            target_speed = input_ego_speed
        
        target_speed_tensor = torch.tensor(
            [target_speed], 
            dtype=torch.float32
        ).to(self.device)
        
        # 5. Bounding boxes (objects)
        if bounding_boxes is None or len(bounding_boxes) == 0:
            # Empty scene
            x_objs = torch.tensor([[0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
            batch_idxs = torch.zeros((1, 0), dtype=torch.int32)
        else:
            x_objs = [[0, 0, 0, 0, 0, 0, 0]]  # Padding
            input_objects = []
            
            for bb in bounding_boxes:
                # Parse bounding box
                obj = [
                    bb.get('class_id', 1),      # type
                    bb['position'][0],          # x
                    bb['position'][1],          # y
                    bb['yaw'],                  # yaw (degrees)
                    bb.get('speed', 0.0) * 3.6, # speed (km/h)
                    bb['extent'][1] * 2,        # width
                    bb['extent'][0] * 2,        # length
                ]
                input_objects.append(obj)
            
            x_objs.extend(input_objects)
            x_objs = torch.tensor(x_objs, dtype=torch.float32)
            
            batch_idxs = torch.zeros((1, len(input_objects)), dtype=torch.int32)
            batch_idxs[0, :] = torch.arange(1, len(input_objects) + 1)
        
        x_objs = x_objs.to(self.device)
        batch_idxs = batch_idxs.to(self.device)
        
        # 6. Dummy waypoints (for shape compatibility)
        waypoints = torch.zeros((1, self.cfg.model.waypoints.wps_len, 2), dtype=torch.float32)
        waypoints = waypoints.to(self.device)
        
        # ==================== Build batch ====================
        batch = {
            'idxs': batch_idxs,
            'route': route_tensor,
            'speed_limit': speed_limit_tensor,
            'waypoints': waypoints,
            'target_speed': target_speed_tensor,  # ✅ raceline velocity
            'input_ego_speed': ego_speed_tensor,
        }

        # ✅ Preprocess 끝
        # t1 = time.perf_counter()
        
        # ==================== Forward pass ====================
        logits, targets, pred_plan, attn_map = self.model.model(batch)
        
            # ✅ Forward 끝
        # t2 = time.perf_counter()

        pred_path, pred_wps, pred_speed, pred_controls = pred_plan
        # None, None, None, pred_controls = pred_plan
        # ==================== Extract results ====================
        results = {}
        
        # 1. Waypoints (trajectory)
        if pred_wps is not None:
            waypoints_pred = pred_wps[0].detach().cpu().numpy()  # (N, 2)
            results['waypoints'] = waypoints_pred
        
        # 2. MPC Controls (κ_fb only!)
        if pred_controls is not None:
            controls_norm = pred_controls[0].detach().cpu().numpy()  # (N, 2)
            
            accelerations = controls_norm[:, 0]  # (N,)
            curvatures_fb = controls_norm[:, 1]  # (N,) - ✅ κ_fb only!
            
            results['accelerations'] = accelerations
            results['curvatures_fb'] = curvatures_fb  # ✅ Renamed to make clear
            
            # First step control (immediate action)
            results['acceleration'] = float(accelerations[0])
            results['curvature'] = float(curvatures_fb[0])  # ✅ κ_fb only!
        else:
            print("WARNING: Model did not output controls!")
            results['accelerations'] = np.zeros(self.cfg.model.waypoints.wps_len)
            results['curvatures'] = np.zeros(self.cfg.model.waypoints.wps_len)
            results['acceleration'] = 0.0
            results['curvature'] = 0.0
        
        # 3. Path (optional)
        if pred_path is not None:
            path_pred = pred_path[0].detach().cpu().numpy()
            results['path'] = path_pred
        
            # ✅ Postprocess 끝
        # t3 = time.perf_counter()
        #     # ✅ 시간 출력
        # print(f"  Preprocess: {(t1-t0)*1000:.2f}ms")
        # print(f"  Forward: {(t2-t1)*1000:.2f}ms")
        # print(f"  Postprocess: {(t3-t2)*1000:.2f}ms")
        # print(f"  Total: {(t3-t0)*1000:.2f}ms")
        
        return results

    def control_to_carla(self, acceleration, curvature, current_speed,
                         wheelbase=2.875, max_steer=1.22, dt=0.05):
        """
        Convert MPC controls to CARLA VehicleControl
        
        Args:
            acceleration: m/s^2
            curvature: 1/m (total: κ_fb + κ_ff)
            current_speed: m/s
            wheelbase: vehicle wheelbase (m)
            max_steer: max steering angle (rad)
            dt: control timestep (s)
        
        Returns:
            carla.VehicleControl
        """
        # kappa_cmd = np.clip(curvature, -0.2, 0.2)
        
        steering_angle = np.arctan(curvature * wheelbase)
        steering_angle = np.clip(steering_angle, -max_steer, max_steer)
        steer = float(steering_angle / max_steer)

        
        # Curvature → Steering angle
        # steering_angle = np.arctan((curvature + 0.002) * wheelbase)
        # steering_angle = np.clip(steering_angle, -max_steer, max_steer)
        # steer = float(steering_angle / max_steer)  # Normalize to [-1, 1]
        
        # Acceleration → Throttle/Brake
        if acceleration > 0:
            throttle = float(np.clip(acceleration / 8.0, 0.0, 1.0))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(-acceleration / 8.0, 0.0, 1.0))
        
        control = carla.VehicleControl()
        control.steer = steer
        control.throttle = throttle
        control.brake = brake
        
        return control


# ==================== Usage Example ====================

def main():
    """Example usage"""
    
    # 1. Initialize agent
    checkpoint_path = "/workspace/plant2/PlanT/checkpoints/last_42.ckpt"
    agent = MPCControlAgent(checkpoint_path)
    
    # 2. Prepare inputs (example)
    input_ego_speed = 10.0  # m/s
    target_speed = 15.0  # m/s (from raceline)
    kappa_ff = 0.02  # 1/m (from raceline curvature)
    
    # Route in ego frame (20 waypoints)
    route = np.array([
        [2.0 * i, 0.1 * i**2] for i in range(20)
    ])
    
    # Bounding boxes (optional)
    bounding_boxes = [
        {
            'class_id': 1,  # vehicle
            'position': [10.0, 2.0, 0.0],
            'yaw': 5.0,  # degrees
            'speed': 8.0,  # m/s
            'extent': [2.0, 1.0, 0.8],  # length, width, height
        }
    ]
    
    # 3. Predict (κ_fb only)
    results = agent.predict(
        input_ego_speed=input_ego_speed,
        route=route,
        bounding_boxes=bounding_boxes,
        speed_limit=50.0,
        target_speed=target_speed  # ✅ Added
    )
    
    # 4. ✅ Combine feedback + feedforward curvature
    kappa_fb = results['curvature']
    # is_straight = abs(kappa_ff) < 5e-4
    # if is_straight:
    #     kappa_cmd_raw = 0.1 * kappa_fb + kappa_ff  # ✅
    # else:
    #     kappa_cmd_raw = kappa_fb + kappa_ff
        
    # 5. Results
    print("=" * 60)
    print("MPC Control Prediction Results:")
    print("=" * 60)
    print(f"Ego speed: {ego_speed:.2f} m/s ({ego_speed*3.6:.1f} km/h)")
    print(f"Target speed: {target_speed:.2f} m/s ({target_speed*3.6:.1f} km/h)")
    print(f"\nImmediate acceleration: {results['acceleration']:.3f} m/s²")
    print(f"Curvature feedback (κ_fb): {kappa_fb:.4f} 1/m")
    print(f"Curvature feedforward (κ_ff): {kappa_ff:.4f} 1/m")
    print(f"Total curvature (κ_total): {kappa_total:.4f} 1/m")
    print(f"\nPredicted waypoints:\n{results['waypoints']}")
    
    # 6. Convert to CARLA control (using total curvature)
    control = agent.control_to_carla(
        results['acceleration'],
        kappa_cmd_raw,  # ✅ κ_fb + κ_ff
        input_ego_speed
    )
    
    print("\n" + "=" * 60)
    print("CARLA Control:")
    print("=" * 60)
    print(f"Steer: {control.steer:.3f}")
    print(f"Throttle: {control.throttle:.3f}")
    print(f"Brake: {control.brake:.3f}")


if __name__ == '__main__':
    main()