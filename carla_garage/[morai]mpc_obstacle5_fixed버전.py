#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPC Controller with VehicleStatus UDP Feedback
State estimation from VehicleStatus (x_loc, y_loc, z_rot, x_vel, y_vel)

Fix log:
  [FIX-1] SyntaxError: speed_raw f-string 괄호 위치 수정
  [FIX-2] find_closest_point: closed-loop wrap 처리 추가
  [FIX-3] get_reference_trajectory: ref heading 연속성 보장 (랩 경계 unwrap)
  [FIX-4] kappa_lat 저속 과대허용 방지 (min_velocity_for_lat_limit 적용)
  [FIX-5] main()에서 len(ref_path.n_points) TypeError 주석 제거/수정
"""

import sys
import os
import socket
import struct
import json
import time
import threading
from collections import deque
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional
import matplotlib.pyplot as plt

import numpy as np
import casadi as ca
from scipy.interpolate import splprep, splev
from scipy.spatial.transform import Rotation
import pickle
from mpc_gtsensor import GTSensorReceiver

# =============================
# UDP Communication Formats
# =============================
CONTROL_STRUCT_FORMAT = "<ddd"  # throttle, brake, steering (output)

# VehicleStatus format (port 9094)
VS_FORMAT = '<qi24s' + 'f' * 18
VS_PACKET_SIZE = struct.calcsize(VS_FORMAT)

# IMU format (56 bytes) - 백업용
IMU_FORMAT = "<ddddffffff"


# =============================
# Configuration Classes
# =============================
@dataclass
class VehicleConfig:
    """Vehicle physical parameters"""
    wheelbase: float = 2.35
    max_steer_angle: float = 0.20
    max_acceleration: float = 20.0
    min_acceleration: float = -20.0
    max_velocity: float = 20.0
    min_velocity: float = 0.0
    max_lateral_accel: float = 5.0
    steering_ratio: float = 18.0


@dataclass
class MPCConfig:
    """MPC optimization parameters"""
    horizon: int = 15
    dt: float = 0.1

    Q: np.ndarray = None
    R: np.ndarray = None
    Qf: np.ndarray = None

    discount_rate: float = 1.0
    velocity_scale: float = 1.0
    max_reference_velocity: float = 20.0

    def __post_init__(self):
        if self.Q is None:
            self.Q = np.diag([100.0, 100.0, 20.0, 1.0])
        if self.R is None:
            self.R = np.diag([1.0, 500.0])
        if self.Qf is None:
            self.Qf = np.diag([200.0, 200.0, 40.0, 1.0])


# =============================
# VehicleStatus Receiver
# =============================
class VehicleStatusReceiver(threading.Thread):
    """VehicleStatus receiver via UDP (port 9094)"""

    def __init__(self, ip: str = "127.0.0.1", port: int = 9094):
        super().__init__(daemon=True)
        self.ip = ip
        self.port = port
        self.running = False

        self.lock = threading.Lock()
        self.latest_data = None
        self.data_received = False
        self.packet_count = 0
        self.error_count = 0

        self.fmt = VS_FORMAT
        self.packet_size = VS_PACKET_SIZE

    def run(self):
        self.running = True
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self.ip, self.port))
        sock.settimeout(0.1)

        print(f"🚗 VehicleStatus receiver started: {self.ip}:{self.port}")

        while self.running:
            try:
                data, _ = sock.recvfrom(2048)
                if len(data) != self.packet_size:
                    self.error_count += 1
                    continue

                u = struct.unpack(self.fmt, data)
                parsed = {
                    'timestamp':   time.time(),
                    'x_loc':       u[3],
                    'y_loc':       u[4],
                    'z_loc':       u[5],
                    'x_rot':       u[6],
                    'y_rot':       u[7],
                    'z_rot':       u[8],   # yaw [deg]
                    'x_vel':       u[9],
                    'y_vel':       u[10],
                    'z_vel':       u[11],
                    'x_acc':       u[12],
                    'y_acc':       u[13],
                    'z_acc':       u[14],
                    'x_ang':       u[15],
                    'y_ang':       u[16],
                    'z_ang':       u[17],
                    'throttle':    u[18],
                    'brake':       u[19],
                    'steer_angle': u[20],
                }

                with self.lock:
                    self.latest_data = parsed
                    self.data_received = True
                    self.packet_count += 1

            except socket.timeout:
                continue
            except Exception as e:
                self.error_count += 1
                if self.error_count % 100 == 0:
                    print(f"⚠️ VehicleStatus error: {e}")

        sock.close()
        print("🚗 VehicleStatus receiver stopped")

    def get_latest(self) -> Optional[Dict]:
        with self.lock:
            return self.latest_data.copy() if self.latest_data else None

    def stop(self):
        self.running = False

# =============================
# State Estimator
# =============================
class StateEstimator:
    """State estimator using VehicleStatus as primary source"""

    SANGAM_MAP_ORIGIN_UTM = np.array([
        313008.55819800857,
        4161698.628368007,
        35.66435583359189
    ])

    def __init__(self, vs_receiver, imu_receiver=None):
        self.vs_rx = vs_receiver
        self.imu_rx = imu_receiver

        self.state = np.zeros(4)
        self.state_valid = False
        self._initialized = False

        print(f"\n📍 StateEstimator: using VehicleStatus as primary source")
        print(f"   Map origin (UTM): East={self.SANGAM_MAP_ORIGIN_UTM[0]:.2f}, "
              f"North={self.SANGAM_MAP_ORIGIN_UTM[1]:.2f}")

    def update(self) -> np.ndarray:
        """Update state from VehicleStatus"""
        vs_data = self.vs_rx.get_latest()

        if vs_data is not None:
            x_local = vs_data['x_loc']
            y_local = vs_data['y_loc']

            heading = np.deg2rad(vs_data['z_rot'])
            heading = np.arctan2(np.sin(heading), np.cos(heading))

            speed = np.sqrt(vs_data['x_vel']**2 + vs_data['y_vel']**2)

            self.state[0] = x_local
            self.state[1] = y_local
            self.state[2] = heading
            self.state[3] = speed
            self.state_valid = True

            if not self._initialized:
                print(f"\n🚗 Vehicle initialized from VehicleStatus:")
                print(f"   World pos: ({vs_data['x_loc']:.2f}, {vs_data['y_loc']:.2f})")
                print(f"   Local pos: ({x_local:.2f}, {y_local:.2f}) m")
                print(f"   Heading:   {vs_data['z_rot']:.2f}° = {np.rad2deg(heading):.2f}°")
                print(f"   Speed:     {speed:.2f} m/s")
                print(f"\n  ✓ Sanity check:")
                print(f"    X should be ~1000-3000: {'✅' if 1000 < x_local < 3000 else '❌'} ({x_local:.1f})")
                print(f"    Y should be ~-1800~+500: {'✅' if -2000 < y_local < 600 else '❌'} ({y_local:.1f})\n")
                self._initialized = True

                # [FIX-1] SyntaxError 수정: 닫는 괄호를 f-string 밖으로 이동
                print(f"[RAW] x_vel={vs_data['x_vel']:.2f}, y_vel={vs_data['y_vel']:.2f}, "
                      f"speed_raw={speed:.2f}")

        elif self.imu_rx is not None:
            imu_data = self.imu_rx.get_latest()
            if imu_data is not None:
                q = imu_data['orientation']
                r = Rotation.from_quat([q['x'], q['y'], q['z'], q['w']])
                euler = r.as_euler('xyz', degrees=False)
                self.state[2] = euler[2]

        return self.state.copy()

    def get_state(self) -> Tuple[np.ndarray, bool]:
        return self.state.copy(), self.state_valid

class ReferencePath:
    """CommonRoad raceline (.pkl) based reference"""

    def __init__(self, pkl_path: str):

        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        self.raceline = data['raceline']
        self.metadata = data.get('metadata', {})

        self.path_x    = np.array([wp['x']         for wp in self.raceline])
        self.path_y    = np.array([wp['y']         for wp in self.raceline])
        self.heading   = np.array([wp['yaw']        for wp in self.raceline])
        self.curvature = np.array([wp['curvature']  for wp in self.raceline])
        self.velocity  = np.array([wp['velocity']   for wp in self.raceline])
        self.s         = np.array([wp.get('s', i)   for i, wp in enumerate(self.raceline)])
        
        #heading 반전 추가 
        self.path_x    = self.path_x[::-1].copy()
        self.path_y    = self.path_y[::-1].copy()
        self.heading   = self.heading[::-1].copy()
        self.heading   = np.arctan2(
            np.sin(self.heading),
            np.cos(self.heading)
        )        
        self.heading = np.arctan2(
            np.sin(self.heading - np.pi/2),
            np.cos(self.heading - np.pi/2)
        )                             
        self.curvature = -self.curvature[::-1].copy()
        self.velocity  = self.velocity[::-1].copy()
        self.s         = self.s[::-1].copy()
        
        # ⭐ 5m 간격으로 리샘플링
        self._resample_to_fixed_interval(interval=2.0)
        
        self.n_points    = len(self.path_x)
        self.total_length = self._compute_path_length()
        self.prev_closest_idx = 0
        self._initialized = False 

        print("\n✅ Raceline loaded")
        print(f"   Points: {self.n_points}")
        print(f"   Length: {self.total_length:.2f} m")
        print(f"   Max |κ|: {np.abs(self.curvature).max():.4f}")
        print(f"   Max vel: {np.max(self.velocity):.2f} m/s")

    def _resample_to_fixed_interval(self, interval: float = 5.0):
        """
        고정 간격(예: 5m)으로 waypoint 리샘플링
        
        Args:
            interval: 원하는 간격 (meter)
        """
        from scipy.interpolate import interp1d
        
        # 누적 arc length 계산
        s_cumul = np.zeros(len(self.path_x))
        for i in range(1, len(self.path_x)):
            dx = self.path_x[i] - self.path_x[i-1]
            dy = self.path_y[i] - self.path_y[i-1]
            s_cumul[i] = s_cumul[i-1] + np.sqrt(dx**2 + dy**2)
        
        total_length = s_cumul[-1]
        
        # 새로운 간격으로 샘플링할 위치
        n_new_points = int(total_length / interval) + 1
        s_new = np.linspace(0, total_length, n_new_points)
        
        # 보간
        interp_x = interp1d(s_cumul, self.path_x, kind='linear', fill_value='extrapolate')
        interp_y = interp1d(s_cumul, self.path_y, kind='linear', fill_value='extrapolate')
        interp_heading = interp1d(s_cumul, self.heading, kind='linear', fill_value='extrapolate')
        interp_curvature = interp1d(s_cumul, self.curvature, kind='linear', fill_value='extrapolate')
        interp_velocity = interp1d(s_cumul, self.velocity, kind='linear', fill_value='extrapolate')
        
        # 리샘플링
        self.path_x = interp_x(s_new)
        self.path_y = interp_y(s_new)
        self.heading = interp_heading(s_new)
        self.curvature = interp_curvature(s_new)
        self.velocity = interp_velocity(s_new)
        self.s = s_new
        
        print(f"   Resampled: {len(self.path_x)} points at {interval}m interval")

    def _compute_path_length(self):
        dx = np.diff(self.path_x)
        dy = np.diff(self.path_y)
        return np.sum(np.sqrt(dx**2 + dy**2))

    def find_closest_point(self, x: float, y: float, 
                        vehicle_heading: float = None,
                        search_window: int = 80) -> int:
        if not self._initialized:
            dx = self.path_x - x
            dy = self.path_y - y
            distances = dx**2 + dy**2
            
            # ⭐ 간단하게: 가장 가까운 점 찾기
            idx = int(np.argmin(distances))
            
            # ⭐ Heading 필터링 (방향 체크)
            if vehicle_heading is not None:
                # 가까운 점 주변 10개 후보
                candidates = [(idx + i) % self.n_points for i in range(-5, 15)]
                
                valid_candidates = []
                for cand_idx in candidates:
                    next_idx = (cand_idx + 1) % self.n_points
                    wp_dir = np.arctan2(
                        self.path_y[next_idx] - self.path_y[cand_idx],
                        self.path_x[next_idx] - self.path_x[cand_idx]
                    )
                    heading_diff = abs(np.arctan2(
                        np.sin(wp_dir - vehicle_heading),
                        np.cos(wp_dir - vehicle_heading)
                    ))
                    
                    # 90도 이내면 유효
                    if heading_diff < np.pi / 2:
                        dist = distances[cand_idx]
                        valid_candidates.append((cand_idx, dist))
                
                if valid_candidates:
                    # 유효한 후보 중 가장 가까운 것
                    idx = min(valid_candidates, key=lambda x: x[1])[0]

            self.prev_closest_idx = idx
            self._initialized = True
            
            print(f"\n🔍 [GLOBAL SEARCH]")
            print(f"   차량 위치: ({x:.1f}, {y:.1f})")
            print(f"   차량 heading: {np.rad2deg(vehicle_heading):.1f}°" if vehicle_heading else "   차량 heading: None")
            print(f"   ✅ Closest idx: {idx}")
            print(f"   WP 위치: ({self.path_x[idx]:.1f}, {self.path_y[idx]:.1f})")
            print(f"   Distance: {np.sqrt(distances[idx]):.2f}m\n")

        else:
            # Local search (기존 코드 그대로)
            indices = [(self.prev_closest_idx + i) % self.n_points
                    for i in range(search_window)]
            dx = self.path_x[indices] - x
            dy = self.path_y[indices] - y
            dists = dx**2 + dy**2

            if vehicle_heading is not None:
                valid_mask = np.ones(len(indices), dtype=bool)
                for i, idx in enumerate(indices):
                    next_idx = (idx + 1) % self.n_points
                    wp_dir = np.arctan2(
                        self.path_y[next_idx] - self.path_y[idx],
                        self.path_x[next_idx] - self.path_x[idx]
                    )
                    heading_diff = abs(np.arctan2(
                        np.sin(wp_dir - vehicle_heading),
                        np.cos(wp_dir - vehicle_heading)
                    ))
                    if heading_diff > np.pi / 2:
                        valid_mask[i] = False

                dists[~valid_mask] = np.inf

            local_best = int(np.argmin(dists))
            self.prev_closest_idx = indices[local_best]

        return self.prev_closest_idx
    

    # -------------------------------------------------
    # Lookahead extraction
    # -------------------------------------------------
    def get_lookahead_waypoints(self, x: float, y: float, n_points: int = 30, vehicle_heading=None) -> Tuple[List, int]:
        closest_idx = self.find_closest_point(x, y, vehicle_heading=vehicle_heading)
        lookahead = []

        for i in range(n_points):
            idx = (closest_idx + i) % self.n_points
            lookahead.append({
                'point':     [self.path_x[idx], self.path_y[idx]],
                'heading':   self.heading[idx],
                'curvature': self.curvature[idx],
                'velocity':  self.velocity[idx],
            })

        return lookahead, closest_idx

class CasADiMPCController:
    """CasADi-based MPC with bicycle model (kappa control) + Obstacle Avoidance"""

    def __init__(self, vehicle_cfg, mpc_cfg, 
                 ref_path: None,
                 enable_obstacles=False,
                 gt_sensor_port=2009,
                 max_obstacles=5,
                 safety_margin=2.0):
        
        self.vehicle = vehicle_cfg
        self.mpc_cfg = mpc_cfg
        self.ref_path = ref_path  
        self.prev_solution = None
        self.optimal_trajectory = None
        
        # ===== 장애물 회피 설정 =====
        self.enable_obstacles = enable_obstacles
        self.max_obstacles = max_obstacles
        self.safety_margin = safety_margin

        # ⭐⭐⭐ 회피 상태 변수 추가 ⭐⭐⭐
        self.avoiding_vehicle_id = None  # 회피 중인 차량 ID
        self.avoiding_side = None    

        if self.enable_obstacles:
            self.gt_sensor = GTSensorReceiver(ip="127.0.0.1", port=gt_sensor_port)
            self.gt_sensor.start()
            print(f"📡 GT Sensor started (port={gt_sensor_port})")
        else:
            self.gt_sensor = None
        
        self._setup_mpc()

        print("✅ MPC Controller initialized")
        print(f"   Horizon: N={self.mpc_cfg.horizon}, dt={self.mpc_cfg.dt}s")
        print(f"   Q={np.diag(self.mpc_cfg.Q)}")
        print(f"   R={np.diag(self.mpc_cfg.R)}")
        if self.enable_obstacles:
            print(f"   Obstacle avoidance: ON (max={max_obstacles}, margin={safety_margin}m)")

    def _setup_mpc(self):
        """MPC with Reference Tracking + Obstacle Constraints"""
        N = self.mpc_cfg.horizon
        dt = self.mpc_cfg.dt

        X = ca.SX.sym('X', 4, N + 1)
        U = ca.SX.sym('U', 2, N)
        P = ca.SX.sym('P', 4)
        REF = ca.SX.sym('REF', 4, N + 1)
        
        # ⭐⭐⭐ 장애물 파라미터 추가 ⭐⭐⭐
        if self.enable_obstacles:
            # 동적 장애물: (max_obstacles * (N+1)) x 3
            # 각 행: [x_obs, y_obs, radius_obs]
            OBS = ca.SX.sym('OBS', self.max_obstacles * (N + 1), 3)

        # Dynamics
        x = ca.SX.sym('x', 4)
        u = ca.SX.sym('u', 2)
        pos_x, pos_y, theta, v = x[0], x[1], x[2], x[3]
        a, kappa = u[0], u[1]

        theta_next = theta + dt * kappa * v + (dt**2 / 2) * kappa * a
        v_next = v + dt * a

        x_next = ca.vertcat(
            pos_x + (dt / 2) * (v * ca.cos(theta) + v_next * ca.cos(theta_next)),
            pos_y + (dt / 2) * (v * ca.sin(theta) + v_next * ca.sin(theta_next)),
            theta_next,
            v_next
        )
        self.f = ca.Function('f', [x, u], [x_next])

        # Cost
        cost = 0
        for k in range(N):
            discount = self.mpc_cfg.discount_rate ** k
            state_error = ca.vertcat(
                X[0, k] - REF[0, k],
                X[1, k] - REF[1, k],
                ca.atan2(ca.sin(X[2, k] - REF[2, k]), ca.cos(X[2, k] - REF[2, k])),
                X[3, k] - REF[3, k]
            )
            cost += discount * ca.mtimes([state_error.T, self.mpc_cfg.Q, state_error])
            cost += ca.mtimes([U[:, k].T, self.mpc_cfg.R, U[:, k]])
        
        # Rate penalty
        for k in range(1, N):
            accel_rate = (U[0, k] - U[0, k-1]) / dt
            kappa_rate = (U[1, k] - U[1, k-1]) / dt
            cost += 5.0 * accel_rate**2
            cost += 1.0 * kappa_rate**2
        
        # Terminal cost
        state_error_final = ca.vertcat(
            X[0, N] - REF[0, N],
            X[1, N] - REF[1, N],
            ca.atan2(ca.sin(X[2, N] - REF[2, N]), ca.cos(X[2, N] - REF[2, N])),
            X[3, N] - REF[3, N]
        )
        cost += ca.mtimes([state_error_final.T, self.mpc_cfg.Qf, state_error_final])
        
        # ===== Constraints =====
        g = [X[:, 0] - P]
        for k in range(N):
            g.append(X[:, k + 1] - self.f(X[:, k], U[:, k]))
        
        # ⭐⭐⭐ 장애물 회피 제약 추가 ⭐⭐⭐
        if self.enable_obstacles:
            for k in range(N + 1):
                for i in range(self.max_obstacles):
                    obs_idx = i * (N + 1) + k
                    x_obs = OBS[obs_idx, 0]
                    y_obs = OBS[obs_idx, 1]
                    r_obs = OBS[obs_idx, 2]
                    
                    # Distance squared
                    dist_sq = (X[0, k] - x_obs)**2 + (X[1, k] - y_obs)**2
                    
                    # Constraint: dist^2 >= (safety_margin + r_obs)^2
                    # Reformulate: dist^2 - (safety_margin + r_obs)^2 >= 0
                    g.append(dist_sq - (self.safety_margin + r_obs)**2)
        
        g = ca.vertcat(*g)

        # Bounds
        lbx, ubx = [], []
        for _ in range(N + 1):
            lbx.extend([-ca.inf, -ca.inf, -ca.pi, self.vehicle.min_velocity])
            ubx.extend([ca.inf, ca.inf, ca.pi, self.vehicle.max_velocity])

        kappa_max = np.tan(self.vehicle.max_steer_angle) / self.vehicle.wheelbase
        for _ in range(N):
            lbx.extend([self.vehicle.min_acceleration, -kappa_max])
            ubx.extend([self.vehicle.max_acceleration, kappa_max])

        # Constraint bounds
        n_eq = 4 + 4 * N  # Dynamics constraints
        lbg = [0.0] * n_eq
        ubg = [0.0] * n_eq
        
        # ⭐ 장애물 제약 bounds
        if self.enable_obstacles:
            n_obs_constraints = self.max_obstacles * (N + 1)
            lbg += [0.0] * n_obs_constraints      # dist^2 - safe^2 >= 0
            ubg += [ca.inf] * n_obs_constraints   # No upper bound

        Z = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        
        # ⭐ Parameter 구성
        if self.enable_obstacles:
            params = ca.vertcat(P, ca.reshape(REF, -1, 1), ca.reshape(OBS, -1, 1))
        else:
            params = ca.vertcat(P, ca.reshape(REF, -1, 1))
        
        nlp = {'x': Z, 'f': cost, 'g': g, 'p': params}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 150,  # ⭐ 제약 많아져서 증가
            'ipopt.tol': 1e-3,
            'print_time': 0
        }

        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        self.lbx_template = lbx
        self.ubx_template = ubx
        self.lbg = lbg
        self.ubg = ubg

        if self.enable_obstacles:
            print(f"\n   🎯 Reference Tracking + Obstacle Constraints")
            print(f"   Max obstacles: {self.max_obstacles}")
            print(f"   Safety margin: {self.safety_margin}m")
        else:
            print(f"\n   🎯 Pure Reference Tracking MPC")
            
    def _prepare_obstacle_params(self, current_state, horizon, dt):
        """정지 차량만 hard constraint, 주행 차량은 constraint 제외"""
        obs_param = np.zeros((self.max_obstacles * (horizon + 1), 3))
        
        if not self.gt_sensor:
            obs_param[:, 0] = 1e6
            obs_param[:, 1] = 1e6
            obs_param[:, 2] = 0.1
            return obs_param, 0
        
        vehicles = self.gt_sensor.get_nearby_vehicles(
            current_state[0],
            current_state[1],
            ego_heading=current_state[2],
            max_distance=7.5,
            front_angle_deg=180.0
        )
        
        if not vehicles:
            obs_param[:, 0] = 1e6
            obs_param[:, 1] = 1e6
            obs_param[:, 2] = 0.1
            return obs_param, 0
        
        vehicles_sorted = sorted(
            vehicles,
            key=lambda v: np.sqrt((v.x - current_state[0])**2 + 
                                (v.y - current_state[1])**2)
        )[:self.max_obstacles]
        
        VEHICLE_LENGTH = 3.93
        VEHICLE_WIDTH  = 1.703
        vehicle_radius = np.sqrt(VEHICLE_LENGTH**2 + VEHICLE_WIDTH**2) / 2.0
        
        print(f"\n[OBS PREDICT] Predicting {len(vehicles_sorted)} vehicles for MPC:")
        
        n_hard_constraints = 0  # ⭐ 실제 constraint 걸린 차량 수
        
        for obs_idx, vehicle in enumerate(vehicles_sorted):
            vel_x  = vehicle.vel_x
            vel_y  = vehicle.vel_y
            speed  = np.sqrt(vel_x**2 + vel_y**2)
            
            # ⭐ 정지 기준: 0.05 m/s
            is_stationary = speed < 0.05
            
            vehicle_id = getattr(vehicle, 'entity_id', f'Obs{obs_idx}')
            
            if is_stationary:
                # ✅ 정지 차량: hard constraint 적용 (실제 위치)
                print(f"  [{obs_idx}] {vehicle_id}: STATIONARY → HARD CONSTRAINT")
                print(f"      pos=({vehicle.x:.1f}, {vehicle.y:.1f}), speed={speed:.2f} m/s")
                
                for k in range(horizon + 1):
                    param_idx = obs_idx * (horizon + 1) + k
                    obs_param[param_idx, 0] = vehicle.x
                    obs_param[param_idx, 1] = vehicle.y
                    obs_param[param_idx, 2] = vehicle_radius
                
                n_hard_constraints += 1
            
            else:
                # ⭐ 주행 차량: constraint 비활성화 (1e6으로 배치)
                # → get_reference_trajectory()의 offset/boost로만 처리
                print(f"  [{obs_idx}] {vehicle_id}: MOVING → REFERENCE ONLY (no constraint)")
                print(f"      pos=({vehicle.x:.1f}, {vehicle.y:.1f}), speed={speed:.2f} m/s → skip constraint")
                
                for k in range(horizon + 1):
                    param_idx = obs_idx * (horizon + 1) + k
                    obs_param[param_idx, 0] = 1e6   # ⭐ constraint 비활성화
                    obs_param[param_idx, 1] = 1e6
                    obs_param[param_idx, 2] = 0.1
        
        # 나머지 슬롯
        for obs_idx in range(len(vehicles_sorted), self.max_obstacles):
            for k in range(horizon + 1):
                param_idx = obs_idx * (horizon + 1) + k
                obs_param[param_idx, 0] = 1e6
                obs_param[param_idx, 1] = 1e6
                obs_param[param_idx, 2] = 0.1
        
        print(f"[OBS PREDICT] Complete! Hard constraints: {n_hard_constraints}/{len(vehicles_sorted)}\n")
        
        return obs_param, n_hard_constraints

    def _get_lateral_offset(self, x, y):
        """Raceline 기준 lateral offset 계산"""
        closest_idx = self.ref_path.find_closest_point(x, y)
        
        ref_x = self.ref_path.path_x[closest_idx]
        ref_y = self.ref_path.path_y[closest_idx]
        
        next_idx = (closest_idx + 1) % self.ref_path.n_points
        dx = self.ref_path.path_x[next_idx] - ref_x
        dy = self.ref_path.path_y[next_idx] - ref_y
        
        # 법선 벡터 (왼쪽 = 90도 회전)
        length = np.sqrt(dx**2 + dy**2)
        normal_x = -dy / length
        normal_y = dx / length
        
        # Lateral offset (+ = 왼쪽, - = 오른쪽)
        to_point_x = x - ref_x
        to_point_y = y - ref_y
        
        return normal_x * to_point_x + normal_y * to_point_y
    
    def get_reference_trajectory(self, lookahead_wps, current_velocity, current_heading,
                                obstacle_distance=None,
                                obstacles=None, ego_position=None):
        """속도 프로파일 + 회피 방향 고정 전략"""
        N = self.mpc_cfg.horizon
        dt = self.mpc_cfg.dt
        n_wps = len(lookahead_wps)
        
        # ── 1. 누적 arc length ──
        s_cumul = np.zeros(n_wps)
        for i in range(1, n_wps):
            dx = lookahead_wps[i]['point'][0] - lookahead_wps[i-1]['point'][0]
            dy = lookahead_wps[i]['point'][1] - lookahead_wps[i-1]['point'][1]
            s_cumul[i] = s_cumul[i-1] + np.sqrt(dx**2 + dy**2)
        
        # ── 2. 장애물 분석 ──
        active_offset = 0.0
        velocity_boost = 1.0
        
        if obstacles is not None and len(obstacles) > 0:
            # ⭐⭐⭐ Ego 위치 통일 ⭐⭐⭐
            if ego_position is not None:
                ego_x, ego_y = ego_position
            else:
                # Fallback: waypoint 사용
                ego_x = lookahead_wps[0]['point'][0]
                ego_y = lookahead_wps[0]['point'][1]
            
            ego_heading = current_heading
            
            ego_dir_x = np.cos(ego_heading)
            ego_dir_y = np.sin(ego_heading)
            
            # ⭐⭐⭐ 가장 가까운 앞차 찾기 ⭐⭐⭐
            closest_vehicle = None
            min_dist = float('inf')
            
            print(f"\n[FILTER] Ego at ({ego_x:.1f}, {ego_y:.1f})")
            print(f"[FILTER] Checking {len(obstacles)} vehicles:")
            
            for i, v in enumerate(obstacles):
                to_v_x = v.x - ego_x
                to_v_y = v.y - ego_y
                dist = np.sqrt(to_v_x**2 + to_v_y**2)
                
                # 전방 거리
                forward_dist = to_v_x * ego_dir_x + to_v_y * ego_dir_y
                
                vehicle_id = getattr(v, 'entity_id', f'V{i}')
                print(f"  {vehicle_id}: ({v.x:.1f}, {v.y:.1f}), dist={dist:.1f}m, forward={forward_dist:+.1f}m", end="")
                
                # # ⭐⭐⭐ 필터링 (2m → 1m로 완화) ⭐⭐⭐
                # if dist < 1.0:
                #     print(f" → FILTERED (too close)")
                #     continue
                
                # if forward_dist < 1.0:
                #     print(f" → FILTERED (behind)")
                #     continue
                
                if dist < min_dist:
                    closest_vehicle = v
                    min_dist = dist
                    print(f" → SELECTED ✅")
                else:
                    print(f" → SKIPPED")
            
            print(f"[FILTER] Result: closest={'Found' if closest_vehicle else 'None'}, dist={min_dist:.1f}m\n")
            
            
            # ⭐⭐⭐ 회피 로직 (방향 고정 + Dead Zone) ⭐⭐⭐
            if closest_vehicle is not None:
                vehicle_id = getattr(closest_vehicle, 'entity_id', 'Unknown')
                vehicle_speed = np.sqrt(closest_vehicle.vel_x**2 + closest_vehicle.vel_y**2)
                is_stationary = vehicle_speed < 1.0
                
                # 차량 타입별 파라미터
                if is_stationary:
                    IGNORE_DISTANCE = 80.0
                    OFFSET_DISTANCE = 40.0
                    TRACK_WIDTH = 5.0
                    MAX_OFFSET = TRACK_WIDTH / 2.0
                    MIN_OFFSET_FACTOR = 0.7
                else:
                    IGNORE_DISTANCE = 60.0
                    OFFSET_DISTANCE = 30.0
                    TRACK_WIDTH = 8.0
                    MAX_OFFSET = TRACK_WIDTH / 2.0
                    MIN_OFFSET_FACTOR = 0.6
                
                # 전방 거리 (재계산)
                to_vehicle_x = closest_vehicle.x - ego_x
                to_vehicle_y = closest_vehicle.y - ego_y
                forward_dist = to_vehicle_x * ego_dir_x + to_vehicle_y * ego_dir_y
                
                OVERTAKE_THRESHOLD = -1.0
                
                if min_dist > IGNORE_DISTANCE:
                    # 너무 멀음 → 회피 해제
                    active_offset = 0.0
                    velocity_boost = 1.0
                    
                    # ⭐ 상태 초기화
                    self.avoiding_vehicle_id = None
                    self.avoiding_side = None
                    
                elif forward_dist < OVERTAKE_THRESHOLD:
                    # 이미 추월함 → 회피 해제
                    active_offset = 0.0
                    velocity_boost = 1.0
                    
                    # ⭐ 상태 초기화
                    if self.avoiding_vehicle_id == vehicle_id:
                        print(f"✅ Overtake complete: {vehicle_id}")
                        self.avoiding_vehicle_id = None
                        self.avoiding_side = None
                    
                else:
                    # ⭐⭐⭐ 회피 방향 결정 (Hysteresis + Dead Zone) ⭐⭐⭐
                    
                    # Lateral position 계산
                    wp_0 = lookahead_wps[0]
                    wp_heading = wp_0['heading']
                    
                    normal_x = -np.sin(wp_heading)
                    normal_y = np.cos(wp_heading)
                    
                    dx_v = closest_vehicle.x - wp_0['point'][0]
                    dy_v = closest_vehicle.y - wp_0['point'][1]
                    vehicle_lateral = normal_x * dx_v + normal_y * dy_v
                    
                    # ⭐ Dead Zone 설정
                    DEAD_ZONE = 1.5  # ±1.5m
                    
                    # Case 1: 같은 차량 계속 회피 중
                    if self.avoiding_vehicle_id == vehicle_id and self.avoiding_side is not None:
                        # 기존 방향 유지 (Dead Zone 내에서는 무조건 유지)
                        if abs(vehicle_lateral) < DEAD_ZONE * 2:  # ±3m까지 유지
                            avoid_side = self.avoiding_side
                            
                            if avoid_side == "RIGHT":
                                target_offset = -MAX_OFFSET
                            else:
                                target_offset = +MAX_OFFSET
                            
                            print(f"🔄 Continue {avoid_side} (same vehicle, lateral={vehicle_lateral:+.1f}m)")
                        else:
                            # Dead Zone 벗어나면 재평가
                            if vehicle_lateral > 0:
                                target_offset = -MAX_OFFSET
                                avoid_side = "RIGHT"
                            else:
                                target_offset = +MAX_OFFSET
                                avoid_side = "LEFT"
                            
                            self.avoiding_side = avoid_side
                            print(f"🔄 Update direction: {avoid_side} (lateral={vehicle_lateral:+.1f}m)")
                    
                    # Case 2: 새로운 회피 시작
                    else:
                        # Dead Zone 체크
                        if abs(vehicle_lateral) < DEAD_ZONE:
                            # 중앙 영역: 기존 방향 유지 또는 기본값
                            if self.avoiding_side is not None:
                                avoid_side = self.avoiding_side
                                print(f"🟡 Dead zone (lateral={vehicle_lateral:+.1f}m) → keep {avoid_side}")
                            else:
                                # 처음이면 오른쪽 기본
                                avoid_side = "RIGHT"
                                print(f"🟡 Dead zone (lateral={vehicle_lateral:+.1f}m) → default RIGHT")
                        else:
                            # 명확한 영역: 새로 결정
                            if vehicle_lateral > 0:
                                avoid_side = "RIGHT"
                            else:
                                avoid_side = "LEFT"
                            
                            print(f"🆕 New avoidance: {avoid_side} (lateral={vehicle_lateral:+.1f}m)")
                        
                        # ⭐ 상태 저장
                        self.avoiding_vehicle_id = vehicle_id
                        self.avoiding_side = avoid_side
                        
                        # Offset 결정
                        if avoid_side == "RIGHT":
                            target_offset = -MAX_OFFSET
                        else:
                            target_offset = +MAX_OFFSET
                    
                    # Offset 비율 계산
                    if min_dist < OFFSET_DISTANCE:
                        offset_factor = max((OFFSET_DISTANCE - min_dist) / OFFSET_DISTANCE, MIN_OFFSET_FACTOR)
                    else:
                        offset_factor = MIN_OFFSET_FACTOR * (IGNORE_DISTANCE - min_dist) / (IGNORE_DISTANCE - OFFSET_DISTANCE)
                        offset_factor = max(offset_factor, 0.0)
                    
                    active_offset = target_offset * offset_factor
                    
                    # ⭐⭐⭐ 속도 전략 ⭐⭐⭐
                    if is_stationary:
                        # # # 정지 차량: 감속
                        if min_dist < 10.0:
                            velocity_boost = 0.1
                        elif min_dist < 30.0:
                            velocity_boost = 0.5
                        else:
                            velocity_boost = 1.0
                        
                        print(f"🎯 Avoid {avoid_side} (STATIONARY): dist={min_dist:.1f}m, "
                            f"offset={active_offset:+.1f}m, v_boost={velocity_boost:.1f}x")
                    else:
                        # # # # 주행 차량: 가속
                        # if min_dist < 7.0:
                        #     velocity_boost = 2.5
                        # elif min_dist < 10.0:
                        #     # velocity_boost = 1.0 + 1.5 * (30.0 - min_dist) / 15.0
                        #     velocity_boost= 1.2
                        # else:
                        #     velocity_boost = 1.0
                        
                        print(f"🎯 Avoid {avoid_side} (MOVING): dist={min_dist:.1f}m, forward={forward_dist:+.1f}m, "
                            f"offset={active_offset:+.1f}m, v_boost={velocity_boost:.1f}x")
            else:
                # 유효한 차량 없음
                if self.avoiding_vehicle_id is not None:
                    print(f"✅ No valid vehicles → reset avoidance")
                    self.avoiding_vehicle_id = None
                    self.avoiding_side = None
        
        # ── 3. WP 속도 프로파일 (곡률 기반) ──
        wp_vel = np.zeros(n_wps)
        for i in range(n_wps):
            kappa = abs(lookahead_wps[i]['curvature'])
            if kappa > 1e-4:
                v_safe = np.sqrt(self.vehicle.max_lateral_accel / kappa) * 0.7
                wp_vel[i] = min(lookahead_wps[i]['velocity'], v_safe)
            else:
                wp_vel[i] = np.clip(lookahead_wps[i]['velocity'], 
                                self.vehicle.min_velocity, 
                                self.vehicle.max_velocity)
        
        # Velocity boost 적용
        wp_vel = wp_vel * velocity_boost
        wp_vel = np.clip(wp_vel, self.vehicle.min_velocity, self.vehicle.max_velocity)
        
        # ── 4. Backward smoothing ──
        for i in range(n_wps - 2, -1, -1):
            ds_i = max(s_cumul[i+1] - s_cumul[i], 0.01)
            dt_i = ds_i / max(current_velocity, 1.0)
            wp_vel[i] = min(wp_vel[i],
                            wp_vel[i+1] + self.vehicle.max_acceleration * dt_i)
        
        # ── 5. Reference trajectory 생성 ──
        ref_traj = np.zeros((4, N + 1))
        s_k = 0.0
        
        for k in range(N + 1):
            wp_idx = int(np.searchsorted(s_cumul, s_k))
            wp_idx = min(wp_idx, n_wps - 1)
            
            wp = lookahead_wps[wp_idx]
            wp_x = wp['point'][0]
            wp_y = wp['point'][1]
            raw_heading = wp['heading']
            
            # Offset 적용
            normal_x = -np.sin(raw_heading)
            normal_y = np.cos(raw_heading)
            
            ref_traj[0, k] = wp_x + active_offset * normal_x
            ref_traj[1, k] = wp_y + active_offset * normal_y
            
            # Heading unwrap
            if k == 0:
                diff = raw_heading - current_heading
                if diff > np.pi:    raw_heading -= 2*np.pi
                elif diff < -np.pi: raw_heading += 2*np.pi
                ref_traj[2, k] = raw_heading
            else:
                diff = raw_heading - ref_traj[2, k-1]
                if diff > np.pi:    raw_heading -= 2*np.pi
                elif diff < -np.pi: raw_heading += 2*np.pi
                ref_traj[2, k] = raw_heading
            
            ref_traj[3, k] = wp_vel[wp_idx]
            
            if k < N:
                s_k += ref_traj[3, k] * dt
        
        # Velocity floor
        v_floor = current_velocity * 0.9
        for k in range(N + 1):
            ref_traj[3, k] = max(ref_traj[3, k], v_floor)
        
        print(f"[REF] v_current={current_velocity:.1f}, "
            f"ref[0]={ref_traj[3,0]:.1f}, ref[N]={ref_traj[3,-1]:.1f}, "
            f"boost={velocity_boost:.1f}x")
        
        # ⭐⭐⭐ 시각화용 저장 ⭐⭐⭐
        self.last_ref_traj = ref_traj.copy()
        
        return ref_traj

    def solve(self, current_state: np.ndarray, ref_traj: np.ndarray) -> Tuple[float, float, bool]:
        N = self.mpc_cfg.horizon

        # ⭐⭐⭐ 장애물 파라미터 준비 ⭐⭐⭐
        if self.enable_obstacles:
            obs_param, n_hard = self._prepare_obstacle_params(
                current_state, N, self.mpc_cfg.dt
            )
            if n_hard > 0:
                print(f"🚗 MPC hard constraint: {n_hard} stationary vehicles")
                
        # Warm start
        if self.prev_solution is not None:
            X_prev = self.prev_solution['X']
            U_prev = self.prev_solution['U']
            X0 = np.hstack([X_prev[:, 1:], X_prev[:, -1:]])
            U0 = np.hstack([U_prev[:, 1:], U_prev[:, -1:]])
        else:
            X0 = ref_traj.copy()
            X0[:, 0] = current_state
            U0 = np.zeros((2, N))

        Z0 = np.concatenate((X0.reshape(-1, order='F'), U0.reshape(-1, order='F')))
        
        # ⭐ Parameter 구성
        if self.enable_obstacles:
            p_val = np.concatenate((
                current_state,
                ref_traj.reshape(-1, order='F'),
                obs_param.reshape(-1, order='F')  # ⭐ 장애물 추가
            ))
        else:
            p_val = np.concatenate((current_state, ref_traj.reshape(-1, order='F')))

        try:
            if self.prev_solution is not None:
                sol = self.solver(
                    x0=Z0,
                    lam_x0=self.prev_solution['lam_x'],
                    lam_g0=self.prev_solution['lam_g'],
                    lbx=self.lbx_template, ubx=self.ubx_template,
                    lbg=self.lbg, ubg=self.ubg,
                    p=p_val
                )
            else:
                sol = self.solver(
                    x0=Z0,
                    lbx=self.lbx_template, ubx=self.ubx_template,
                    lbg=self.lbg, ubg=self.ubg,
                    p=p_val
                )

            Z_opt = sol['x'].full().flatten()
            n_states = 4 * (N + 1)
            X_opt = Z_opt[:n_states].reshape((4, N + 1), order='F')
            U_opt = Z_opt[n_states:].reshape((2, N), order='F')
            
            self.optimal_trajectory = (X_opt[0, :], X_opt[1, :])
            self.last_predicted_traj = X_opt

            self.prev_solution = {
                'X': X_opt,
                'U': U_opt,
                'lam_x': sol['lam_x'].full().flatten(),
                'lam_g': sol['lam_g'].full().flatten()
            }

            return float(U_opt[0, 0]), float(U_opt[1, 0]), True

        except Exception as e:
            print(f"❌ MPC failed: {e}")
            return 0.0, 0.0, False
            

# =============================
# Control Command Conversion
# =============================
def control_to_vehicle_command(acceleration: float,
                               curvature: float,
                               vehicle_cfg: VehicleConfig,
                               current_velocity: float,
                               ref_velocity: float) -> Tuple[float, float, float]:
    if acceleration > 0:
        throttle = np.clip(acceleration / vehicle_cfg.max_acceleration, 0.0, 1.0)
        brake    = 0.0
    else:
        throttle = 0.0
        brake    = np.clip(-acceleration / abs(vehicle_cfg.min_acceleration), 0.0, 1.0)

    delta_rad = np.arctan(vehicle_cfg.wheelbase * curvature)
    delta_deg = np.rad2deg(delta_rad)

    # if abs(curvature) > 0.001:
        # print(f"[STEERING] κ={curvature:+.4f} → δ={delta_deg:+.2f}°")

    return throttle, brake, delta_deg


# =============================
# Main Controller
# =============================
class MPCVehicleController:
    """Main controller: VehicleStatus + MPC"""

    # [FIX-4] 저속에서 lateral accel 기반 kappa_lat이 과도하게 커지는 것을 방지하는
    #         최소 속도 기준값 (실제 차량 속도가 이보다 낮으면 이 값을 사용)
    MIN_VELOCITY_FOR_LAT_LIMIT: float = 3.0  # [m/s]

    def __init__(self,
                 reference_path: ReferencePath,
                 vehicle_cfg:    Optional[VehicleConfig] = None,
                 mpc_cfg:        Optional[MPCConfig]     = None,
                 vs_ip:          str   = "127.0.0.1",  vs_port:      int = 9094,
                 imu_ip:         str   = "127.0.0.1",  imu_port:     int = 2006,
                 control_ip:     str   = "127.0.0.1",  control_port: int = 9095):

        self.vehicle_cfg = vehicle_cfg or VehicleConfig()
        self.mpc_cfg     = mpc_cfg     or MPCConfig()
        self.ref_path    = reference_path

        self.vs_rx  = VehicleStatusReceiver(vs_ip, vs_port)
        # self.imu_rx = IMUReceiver(imu_ip, imu_port)

        self.imu_rx = None

        self.estimator = StateEstimator(self.vs_rx, self.imu_rx)
        # self.mpc       = CasADiMPCController(self.vehicle_cfg, self.mpc_cfg)
        

        self.mpc = CasADiMPCController(
            vehicle_cfg,
            mpc_cfg,
            ref_path=reference_path,
            enable_obstacles=True,      # ⭐ True로 설정
            gt_sensor_port=2009,        # GT Sensor UDP 포트
            max_obstacles=5,            # 최대 고려 장애물 수
            safety_margin=1.0        # 안전 거리 (meter)
        )

        # EMA smoothing for kappa
        self.kappa_ema   = 0.0
        self.kappa_alpha = 0.5

        self.control_sock  = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.control_ip    = control_ip
        self.control_port  = control_port

        self.state_history      = deque(maxlen=1000)
        self.control_history    = deque(maxlen=1000)
        self.trajectory_history = []
        self.optimal_trajectory = None
    
        self.last_ref_traj = None
        self.last_predicted_traj = None
        self.lookahead_wps = None
        self.nearby_obstacles = None
        self.colorbar = None
        
        self.setup_visualization()

        print(f"\n✅ MPC Vehicle Controller Ready")
        print(f"   VehicleStatus: {vs_ip}:{vs_port}")
        print(f"   IMU (backup):  {imu_ip}:{imu_port}")
        print(f"   Control out:   {control_ip}:{control_port}")

    def start_sensors(self):
        self.vs_rx.start()
        # self.imu_rx.start()
        time.sleep(0.5)
        print("✅ Sensors started")

    def send_control_command(self, throttle: float, brake: float, steering: float):
        try:
            payload = struct.pack(CONTROL_STRUCT_FORMAT, throttle, brake, steering)
            self.control_sock.sendto(payload, (self.control_ip, self.control_port))
        except Exception as e:
            print(f"❌ Control send error: {e}")

    def step(self) -> Dict:
        if not hasattr(self, '_last_step_time'):
            self._last_step_time = time.time()
        actual_dt = time.time() - self._last_step_time
        self._last_step_time = time.time()

        current_state = self.estimator.update()
        state_valid = self.estimator.state_valid

        if not state_valid:
            print("⚠️ No valid sensor data, sending zero control")
            self.send_control_command(0.0, 0.5, 0.0)
            return {'success': False, 'state_valid': False}
        
        lookahead_wps, closest_idx = self.ref_path.get_lookahead_waypoints(
            current_state[0], current_state[1],
            n_points=50,
            vehicle_heading=current_state[2]
        )
        
        # ⭐ 장애물 정보 수집
        nearby_obstacles = []
        
        if self.mpc.enable_obstacles and self.mpc.gt_sensor:
            vehicles = self.mpc.gt_sensor.get_nearby_vehicles(
                current_state[0], current_state[1],
                ego_heading=current_state[2],
                max_distance=30.0,
                front_angle_deg=180.0
            )
            
            nearby_obstacles = vehicles  # ⭐ 저장!
                
            # ⭐ 디버깅
            if vehicles:
                print(f"\n🚗 Detected {len(vehicles)} vehicles:")
                for i, v in enumerate(vehicles):
                    dist = np.sqrt((v.x - current_state[0])**2 + (v.y - current_state[1])**2)
                    print(f"  Vehicle {i}: ({v.x:.1f}, {v.y:.1f}), dist={dist:.1f}m")
            
        # ⭐⭐⭐ Ego 위치를 인자로 전달! ⭐⭐⭐
        ref_traj = self.mpc.get_reference_trajectory(
            lookahead_wps=lookahead_wps,
            current_velocity=current_state[3],
            current_heading=current_state[2],
            obstacles=nearby_obstacles,
            ego_position=(current_state[0], current_state[1])  # ⭐ 추가!
        )
        
        # ❌ 속도 스케일 제거!
        # ref_traj[3, :] *= velocity_scale
        
        # MPC solve
        acceleration, curvature_mpc, success = self.mpc.solve(current_state, ref_traj)

        if success and self.mpc.prev_solution is not None:
            X_opt = self.mpc.prev_solution['X']
            self.optimal_trajectory = (X_opt[0, :], X_opt[1, :])
        

        # Kappa limiting
        current_velocity = current_state[3]
        v_for_lat = max(current_velocity, self.MIN_VELOCITY_FOR_LAT_LIMIT)
        kappa_max = np.tan(self.vehicle_cfg.max_steer_angle) / self.vehicle_cfg.wheelbase
        kappa_lat = self.vehicle_cfg.max_lateral_accel / (v_for_lat ** 2)
        kappa_safe = min(kappa_max, kappa_lat)
        kappa = np.clip(curvature_mpc, -kappa_safe, kappa_safe)

        print(f"solve kappa : {curvature_mpc}, safe kappa:{kappa}")

        throttle, brake, steering = control_to_vehicle_command(
            acceleration, curvature_mpc, self.vehicle_cfg,
            current_velocity=current_state[3],
            ref_velocity=ref_traj[3, 0]
        )

        self.send_control_command(throttle, brake, steering)

        dx = current_state[0] - lookahead_wps[0]['point'][0]
        dy = current_state[1] - lookahead_wps[0]['point'][1]
        cte = np.sqrt(dx**2 + dy**2)

        self.state_history.append(current_state.copy())
        self.control_history.append(np.array([acceleration, kappa]))
        self.trajectory_history.append(current_state.copy())
        self.update_visualization(lookahead_wps)

        return {
            'state': current_state,
            'state_valid': state_valid,
            'acceleration': acceleration,
            'curvature': kappa,
            'throttle': throttle,
            'brake': brake,
            'steering': steering,
            'cte': cte,
            'closest_idx': closest_idx,
            'success': success,
            'vs_packets': self.vs_rx.packet_count,
            'loop_dt': actual_dt,
        }
    
    def stop(self):
        self.vs_rx.stop()
        # self.imu_rx.stop()
        self.control_sock.close()
        print("✅ Controller stopped")

    def setup_visualization(self):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.current_pos_plot,  = self.ax.plot([], [], 'ro',  markersize=12, label='Vehicle',  zorder=5)
        self.trajectory_plot,   = self.ax.plot([], [], 'b-',  linewidth=2,   label='History',  alpha=0.7)
        self.optimal_path_plot, = self.ax.plot([], [], 'r--', linewidth=3,   label='MPC Path', alpha=0.8)
        self.waypoints_plot,    = self.ax.plot([], [], 'g*',  markersize=10, label='Raceline', alpha=0.6)

        # 장애물 시각화
        self.obstacles_plot, = self.ax.plot([], [], 'mo', markersize=15, label='Obstacles', zorder=4)
        self.obstacle_circles = []
        
        # ⭐⭐⭐ Reference trajectory plot 추가 ⭐⭐⭐
        self.reference_plot, = self.ax.plot(
            [], [], 
            'b-',  # 파란 실선
            linewidth=3, 
            alpha=0.8,
            label='Reference',
            zorder=5
        )
        
        # ⭐ Reference 시작점
        self.reference_start_plot, = self.ax.plot(
            [], [],
            'go',  # 초록 원
            markersize=12,
            label='Ref Start',
            zorder=10
        )
        
        # ⭐⭐⭐ MPC 예측 궤적 plot 추가 ⭐⭐⭐
        self.predicted_plot, = self.ax.plot(
            [], [],
            'm--',  # 보라 점선
            linewidth=2,
            alpha=0.6,
            label='MPC Predicted',
            zorder=3
        )
        
        # ⭐ 장애물 텍스트 리스트
        self.obstacle_texts = []

        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_title('MPC Controller - Sangam Track', fontsize=14, fontweight='bold')
        self.ax.legend(loc='upper left', fontsize=9)  # ⭐ 추가
        self.ax.grid(True, alpha=0.3)
        self.ax.set_aspect('equal')
        plt.tight_layout()

    def update_visualization(self, waypoints=None):
        """시각화 업데이트 (Reference + 예측 + 장애물 포함)"""
        current_state = self.estimator.state
        
        # 1. 자차 현재 위치
        self.current_pos_plot.set_data([current_state[0]], [current_state[1]])
        
        # 2. 주행 궤적
        if len(self.trajectory_history) > 1:
            self.trajectory_plot.set_data(
                [p[0] for p in self.trajectory_history],
                [p[1] for p in self.trajectory_history]
            )
        
        # 3. MPC Optimal trajectory (기존)
        if self.optimal_trajectory is not None:
            self.optimal_path_plot.set_data(*self.optimal_trajectory)
        
        # 4. Original waypoints (기존)
        if waypoints is not None:
            self.waypoints_plot.set_data(
                [wp['point'][0] for wp in waypoints],
                [wp['point'][1] for wp in waypoints]
            )
        
        # ⭐⭐⭐ 5. Reference Trajectory 추가! ⭐⭐⭐
        if hasattr(self.mpc, 'last_ref_traj') and self.mpc.last_ref_traj is not None:
            ref_traj = self.mpc.last_ref_traj
            ref_x = ref_traj[0, :]
            ref_y = ref_traj[1, :]
            
            # Reference 경로 그리기
            self.reference_plot.set_data(ref_x, ref_y)
            
            # Reference 시작점 강조
            self.reference_start_plot.set_data([ref_x[0]], [ref_y[0]])
        
        # ⭐⭐⭐ 6. MPC 예측 궤적 추가 ⭐⭐⭐
        if hasattr(self.mpc, 'last_predicted_traj') and self.mpc.last_predicted_traj is not None:
            pred_traj = self.mpc.last_predicted_traj
            pred_x = pred_traj[0, :]
            pred_y = pred_traj[1, :]
            
            self.predicted_plot.set_data(pred_x, pred_y)
        
        # 7. 장애물 시각화 (개선)
        if self.mpc.enable_obstacles and self.mpc.gt_sensor:
            vehicles = self.mpc.gt_sensor.get_nearby_vehicles(
                current_state[0], current_state[1],
                ego_heading=current_state[2],
                max_distance=50.0,
                front_angle_deg=120.0
            )
            
            if vehicles:
                # 장애물 위치
                obs_x = [v.x for v in vehicles]
                obs_y = [v.y for v in vehicles]
                self.obstacles_plot.set_data(obs_x, obs_y)
                
                # 기존 원 제거
                for circle in self.obstacle_circles:
                    circle.remove()
                self.obstacle_circles.clear()
                
                # ⭐ 기존 텍스트 제거
                if hasattr(self, 'obstacle_texts'):
                    for text in self.obstacle_texts:
                        text.remove()
                    self.obstacle_texts.clear()
                else:
                    self.obstacle_texts = []
                
                # 장애물 원 + 정보 그리기
                for v in vehicles:
                    # 차량 크기
                    VEHICLE_LENGTH = 3.93
                    VEHICLE_WIDTH = 1.703
                    vehicle_radius = np.sqrt(VEHICLE_LENGTH**2 + VEHICLE_WIDTH**2) / 2.0
                    
                    # 안전 반경
                    safety_radius = vehicle_radius + self.mpc.safety_margin
                    
                    circle = plt.Circle(
                        (v.x, v.y), 
                        safety_radius,
                        color='orange',
                        fill=True,
                        alpha=0.6,
                        edgecolor='darkorange',
                        linewidth=2
                    )
                    self.ax.add_patch(circle)
                    self.obstacle_circles.append(circle)
                    
                    # ⭐ 장애물 이름 + 거리
                    obs_name = getattr(v, 'entity_id', 'Vehicle')
                    dist = np.sqrt((v.x - current_state[0])**2 + (v.y - current_state[1])**2)
                    
                    text = self.ax.text(
                        v.x, v.y + 4, 
                        f'{obs_name}\n{dist:.1f}m',
                        ha='center', 
                        fontsize=9, 
                        color='darkorange',
                        fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7)
                    )
                    self.obstacle_texts.append(text)
            else:
                self.obstacles_plot.set_data([], [])
        
        # 8. 축 범위
        zoom = 100
        self.ax.set_xlim([current_state[0] - zoom, current_state[0] + zoom])
        self.ax.set_ylim([current_state[1] - zoom, current_state[1] + zoom])
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

# =============================
# Main
# =============================
def main():
    print("Loading reference path...")
    ref_path = ReferencePath(
        r"C:\Users\USER\Desktop\개발폴더\Code\260319\260319\code\reference path\MGeo 배포자료_260127\Sangam Track_MGeo_260127\Sangam Track_MGeo_260127\sangantrack_mincurv3_4.5m_5.pkl"
    )

    vehicle_cfg = VehicleConfig(
        wheelbase=2.35,
        max_steer_angle=0.42,
        max_acceleration=8.0,
        min_acceleration=-8.0,
        max_velocity=50.0,
        max_lateral_accel=15.0,
        steering_ratio=18.0
    )

    mpc_cfg = MPCConfig(
        horizon=20, 
        dt=0.1,
        # Q  = np.diag([0.07, 0.1, 5.0, 0.01]),   # 1/[5², 5², 0.5², 10²]
        # R  = np.diag([0.04, 2000.0]),              # 1/[5², 0.08²]  ← kappa 정규화
        # Qf = np.diag([0.1, 0.15, 6.0, 0.02]),
        # Q  = np.diag([1.5, 1.5, 8.0, 0.02]),   # 1/[5², 5², 0.5², 10²]
        # R  = np.diag([0.04, 1000.0]),              # 1/[5², 0.08²]  ← kappa 정규화
        # Qf = np.diag([1.5, 1.5, 8.0, 0.03]),
        # real
        Q  = np.diag([0.1, 0.1, 8.0, 0.02]),   # 1/[5², 5², 0.5², 10²]
        R  = np.diag([0.04, 1000.0]),              # 1/[5², 0.08²]  ← kappa 정규화
        Qf = np.diag([0.1, 0.1, 8.0, 0.03]),
        discount_rate=0.98,
        velocity_scale=1.0,
        max_reference_velocity=50.0
    )

    controller = MPCVehicleController(
        reference_path=ref_path,
        vehicle_cfg=vehicle_cfg,
        mpc_cfg=mpc_cfg,
        vs_ip="127.0.0.1",      vs_port=9090,
        imu_ip="127.0.0.1",     imu_port=2013,
        control_ip="127.0.0.1", control_port=9092
    )

    controller.start_sensors()

    print("\n" + "="*80)
    print("🏁 MPC Controller Started")
    print("="*80)

    try:
        step = 0
        while True:
            result = controller.step()

            # if step % 10 == 0:
            #     print(f"\n{'='*80}")
                # [FIX-5] n_points는 int이므로 len() 제거, 직접 참조
                # print(f"Step {step:4d} | "
                #       f"WP: {result.get('closest_idx', 0)}/{ref_path.n_points} | "
                #       f"loop_dt={result.get('loop_dt', 0):.3f}s")
                # print(f"{'='*80}")

                # if result['state_valid']:
                #     s = result['state']
                #     print(f"Position:  ({s[0]:8.2f}, {s[1]:8.2f}) m")
                #     print(f"Heading:   {np.rad2deg(s[2]):6.1f}°")
                #     print(f"Velocity:  {s[3]:5.2f} m/s ({s[3]*3.6:.1f} km/h)")
                #     print(f"CTE:       {result['cte']:5.2f} m")
                #     print(f"\nControl:")
                #     print(f"  Accel:    {result['acceleration']:+6.2f} m/s²")
                #     print(f"  κ:        {result['curvature']:+7.4f} 1/m")
                #     print(f"  Throttle: {result['throttle']:.3f}")
                #     print(f"  Brake:    {result['brake']:.3f}")
                #     print(f"  Steering: {result['steering']:+7.1f}°")
                #     print(f"\nSensors:")
                #     print(f"  VS pkts:  {result['vs_packets']}")
                #     # print(f"  IMU pkts: {result['imu_packets']}")
                # else:
                #     print("⚠️ No valid sensor data!")

            time.sleep(mpc_cfg.dt)
            step += 1

    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
    finally:
        controller.stop()
        print("\n✅ Done!")


if __name__ == "__main__":
    main()