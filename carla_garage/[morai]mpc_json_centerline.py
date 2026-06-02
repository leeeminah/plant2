#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPC Controller with VehicleStatus UDP Feedback
State estimation from VehicleStatus (x_loc, y_loc, z_rot, x_vel, y_vel)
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
    wheelbase: float = 2.35          # [m]
    max_steer_angle: float = 0.20    # [rad] ~25 degrees
    max_acceleration: float = 20.0   # [m/s^2]
    min_acceleration: float = -20.0  # [m/s^2]
    max_velocity: float = 20.0       # [m/s]
    min_velocity: float = 0.0        # [m/s]
    max_lateral_accel: float = 5.0   # [m/s^2]
    steering_ratio: float = 18.0     # steering wheel to road wheel ratio


@dataclass
class MPCConfig:
    """MPC optimization parameters"""
    horizon: int = 15
    dt: float = 0.1

    Q: np.ndarray = None   # State weights [x, y, θ, v]
    R: np.ndarray = None   # Control weights [a, κ]
    Qf: np.ndarray = None  # Terminal weights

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
    """VehicleStatus receiver via UDP (port 9094)
    Provides: position (x_loc, y_loc), heading (z_rot deg),
              velocity (x_vel, y_vel m/s), acceleration, steer_angle
    """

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
                    'timestamp': time.time(),
                    'x_loc':     u[3],
                    'y_loc':     u[4],
                    'z_loc':     u[5],
                    'x_rot':     u[6],
                    'y_rot':     u[7],
                    'z_rot':     u[8],   # yaw [deg]
                    'x_vel':     u[9],
                    'y_vel':     u[10],
                    'z_vel':     u[11],
                    'x_acc':     u[12],
                    'y_acc':     u[13],
                    'z_acc':     u[14],
                    'x_ang':     u[15],
                    'y_ang':     u[16],
                    'z_ang':     u[17],
                    'throttle':  u[18],
                    'brake':     u[19],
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
# IMU Receiver (백업용)
# =============================
class IMUReceiver(threading.Thread):
    """IMU receiver - backup for heading if VehicleStatus unavailable"""

    def __init__(self, ip: str = "127.0.0.1", port: int = 2006):
        super().__init__(daemon=True)
        self.ip = ip
        self.port = port
        self.running = False

        self.lock = threading.Lock()
        self.latest_data = None
        self.data_received = False
        self.packet_count = 0
        self.error_count = 0

    def run(self):
        self.running = True
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self.ip, self.port))
        sock.settimeout(0.1)

        print(f"🧭 IMU receiver started: {self.ip}:{self.port}")

        while self.running:
            try:
                data, addr = sock.recvfrom(1024)
                if len(data) != struct.calcsize(IMU_FORMAT):
                    self.error_count += 1
                    continue

                unpacked = struct.unpack(IMU_FORMAT, data)
                imu_data = {
                    'orientation': {
                        'x': unpacked[0], 'y': unpacked[1],
                        'z': unpacked[2], 'w': unpacked[3]
                    },
                    'angular_velocity': {
                        'x': unpacked[4], 'y': unpacked[5], 'z': unpacked[6]
                    },
                    'acceleration': {
                        'x': unpacked[7], 'y': unpacked[8], 'z': unpacked[9]
                    }
                }

                with self.lock:
                    self.latest_data = imu_data
                    self.data_received = True
                    self.packet_count += 1

            except socket.timeout:
                continue
            except Exception as e:
                self.error_count += 1
                if self.error_count % 100 == 0:
                    print(f"⚠️ IMU error: {e}")

        sock.close()
        print("🧭 IMU receiver stopped")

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

    # Sangam Track map origin (UTM)
    SANGAM_MAP_ORIGIN_UTM = np.array([
        313008.55819800857,  # East (X)
        4161698.628368007,   # North (Y)
        35.66435583359189    # Up (Z)
    ])

    def __init__(self, vs_receiver, imu_receiver=None):
        self.vs_rx = vs_receiver
        self.imu_rx = imu_receiver

        # State [x, y, θ, v] in Sangam local coordinates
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
            # x_loc, y_loc이 이미 로컬 좌표 → 원점 빼기 불필요
            x_local = vs_data['x_loc']
            y_local = vs_data['y_loc']

            heading = np.deg2rad(vs_data['z_rot'])
            heading = np.arctan2(np.sin(heading), np.cos(heading))

            #  # ==================== Unwrap ====================
            # if self.prev_heading is not None:
            #     diff = heading - self.prev_heading
            #     if diff > np.pi:
            #         heading -= 2 * np.pi
            #     elif diff < -np.pi:
            #         heading += 2 * np.pi
            # self.prev_heading = heading
            # # ================================================


            speed = np.sqrt(vs_data['x_vel']**2 + vs_data['y_vel']**2)

            self.state[0] = x_local
            self.state[1] = y_local
            self.state[2] = heading # radians
            self.state[3] = speed  # km/h → m/s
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
                
                print(f"[RAW] x_vel={vs_data['x_vel']:.2f}, y_vel={vs_data['y_vel']:.2f}, "
                        f"speed_raw={speed}):.2f")
        
        elif self.imu_rx is not None:
            # Fallback: IMU heading only
            imu_data = self.imu_rx.get_latest()
            if imu_data is not None:
                q = imu_data['orientation']
                r = Rotation.from_quat([q['x'], q['y'], q['z'], q['w']])
                euler = r.as_euler('xyz', degrees=False)
                self.state[2] = euler[2]

        
        return self.state.copy()

    def get_state(self) -> Tuple[np.ndarray, bool]:
        return self.state.copy(), self.state_valid


# =============================
# Reference Path Handler
# =============================
class ReferencePath:
    """Handle JSON waypoint format"""

    def __init__(self, json_path: str, resample_resolution: float = 5.0):
        self.waypoints = self._load_waypoints(json_path)
        self.path_x = np.array([wp['point'][0] for wp in self.waypoints])
        self.path_y = np.array([wp['point'][1] for wp in self.waypoints])

        self._compute_path_properties()
        self.tck, self.u = self._create_spline()
        self.total_length = self._compute_path_length()

        self._resample_path(resolution=resample_resolution)
        self._compute_path_properties()
        self.total_length = self._compute_path_length()

        self.prev_closest_idx = 0
        self._initialized = False

        print(f"Reference path loaded:")
        print(f"   Original waypoints: {len(self.waypoints)}")
        print(f"   Resampled points:   {len(self.path_x)} (res={resample_resolution}m)")
        print(f"   Total length:       {self.total_length:.2f} m")
        print(f"   Max |curvature|:    {np.abs(self.curvature).max():.4f} 1/m")

    def _load_waypoints(self, json_path: str) -> List[dict]:
        with open(json_path, 'r') as f:
            return json.load(f)

    def _resample_path(self, resolution: float = 1.0):
        num_samples = int(self.total_length / resolution)
        u_fine = np.linspace(0, 1, num_samples)
        x_fine, y_fine = splev(u_fine, self.tck)
        self.path_x = np.array(x_fine)
        self.path_y = np.array(y_fine)
        print(f"🔁 Path resampled: {len(self.path_x)} points at {resolution}m resolution")

    def _compute_path_properties(self):
        n = len(self.path_x)
        self.heading = np.zeros(n)
        for i in range(n):
            i_next = (i + 1) % n
            dx = self.path_x[i_next] - self.path_x[i]
            dy = self.path_y[i_next] - self.path_y[i]
            self.heading[i] = np.arctan2(dy, dx)

        # 곡률: ±3점 범위로 계산 (±1보다 날카로운 코너를 더 정확히 포착)
        CURV_HALF = 3
        self.curvature = np.zeros(n)
        for i in range(n):
            i_prev = (i - CURV_HALF) % n
            i_next = (i + CURV_HALF) % n
            dtheta = self.heading[i_next] - self.heading[i_prev]
            dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))
            ds = np.sqrt((self.path_x[i_next] - self.path_x[i_prev])**2 +
                         (self.path_y[i_next] - self.path_y[i_prev])**2)
            if ds > 1e-6:
                self.curvature[i] = dtheta / ds

    def _create_spline(self):
        tck, u = splprep([self.path_x, self.path_y], s=0.5, k=3, per=False)
        return tck, u

    def _compute_path_length(self) -> float:
        dx = np.diff(self.path_x)
        dy = np.diff(self.path_y)
        return np.sum(np.sqrt(dx**2 + dy**2))

    def find_closest_point(self, x: float, y: float,
                           current_heading: Optional[float] = None,
                           search_window: int = 80) -> int:
        n = len(self.path_x)

        if not self._initialized:
            # 최초: global search + 앞쪽 WP로 보정
            dx = self.path_x - x
            dy = self.path_y - y
            idx = int(np.argmin(dx**2 + dy**2))

            for offset in range(10):
                test_idx = (idx + offset) % n
                next_idx = (test_idx + 1) % n
                wp_dir = np.arctan2(
                    self.path_y[next_idx] - self.path_y[test_idx],
                    self.path_x[next_idx] - self.path_x[test_idx]
                )
                to_vehicle = np.arctan2(y - self.path_y[test_idx],
                                        x - self.path_x[test_idx])
                cross = np.arctan2(np.sin(to_vehicle - wp_dir),
                                   np.cos(to_vehicle - wp_dir))
                if cross < 0:
                    break
                idx = test_idx

            self.prev_closest_idx = idx
            self._initialized = True
            print(f"Global search → closest idx: {idx} "
                  f"({self.path_x[idx]:.1f}, {self.path_y[idx]:.1f})")

        else:
            # 이후: local search (앞쪽 search_window개만)
            indices = [(self.prev_closest_idx + i) % n for i in range(search_window)]
            dx = self.path_x[indices] - x
            dy = self.path_y[indices] - y
            dists = dx**2 + dy**2

            # 차량 heading과 90° 이상 차이나는 WP 제외
            if current_heading is not None:
                valid_mask = np.ones(len(indices), dtype=bool)
                for i, idx in enumerate(indices):
                    next_idx = (idx + 1) % n
                    wp_dir = np.arctan2(
                        self.path_y[next_idx] - self.path_y[idx],
                        self.path_x[next_idx] - self.path_x[idx]
                    )
                    heading_diff = abs(np.arctan2(
                        np.sin(wp_dir - current_heading),
                        np.cos(wp_dir - current_heading)
                    ))
                    if heading_diff > np.pi / 2:
                        valid_mask[i] = False
                dists[~valid_mask] = np.inf

            local_best = int(np.argmin(dists))
            self.prev_closest_idx = indices[local_best]

        return self.prev_closest_idx

    def get_lookahead_waypoints(self, x, y, current_heading=None, n_points=25):
        closest_idx = self.find_closest_point(x, y, current_heading)
        n_path = len(self.path_x)

        lookahead_wps = []
        for i in range(n_points):
            idx = (closest_idx + i) % n_path
            lookahead_wps.append({
                'point': [self.path_x[idx], self.path_y[idx]],
                'heading': self.heading[idx],
                'curvature': self.curvature[idx]
            })

        # Display index mapping
        closest_idx_display = int(closest_idx * len(self.waypoints) / n_path)
        # print(f"Closest idx: {closest_idx}/{n_path} → {closest_idx_display}/{len(self.waypoints)}")

        return lookahead_wps, closest_idx_display

# =============================
# MPC Controller
# =============================
class CasADiMPCController:
    """CasADi-based MPC with bicycle model (kappa control)"""

    def __init__(self, vehicle_cfg: VehicleConfig, mpc_cfg: MPCConfig):
        self.vehicle = vehicle_cfg
        self.mpc_cfg = mpc_cfg
        self.prev_solution = None
        self.optimal_trajectory = None

        self._setup_mpc()

        print("✅ MPC Controller initialized")
        print(f"   Horizon: N={self.mpc_cfg.horizon}, dt={self.mpc_cfg.dt}s")
        print(f"   Q={np.diag(self.mpc_cfg.Q)}")
        print(f"   R={np.diag(self.mpc_cfg.R)}")

    def _setup_mpc(self):
        N = self.mpc_cfg.horizon
        dt = self.mpc_cfg.dt

        X = ca.SX.sym('X', 4, N + 1)
        U = ca.SX.sym('U', 2, N)
        P = ca.SX.sym('P', 4)
        REF = ca.SX.sym('REF', 4, N + 1)

        x = ca.SX.sym('x', 4)
        u = ca.SX.sym('u', 2)

        pos_x, pos_y, theta, v = x[0], x[1], x[2], x[3]
        a, kappa = u[0], u[1]

        # Bicycle model (trapezoidal integration)
        theta_next = theta + dt * kappa * v + (dt**2 / 2) * kappa * a
        # theta_next = theta + dt * kappa * v 
        v_next = v + dt * a

        x_next = ca.vertcat(
            pos_x + (dt / 2) * (v * ca.cos(theta) + v_next * ca.cos(theta_next)),
            pos_y + (dt / 2) * (v * ca.sin(theta) + v_next * ca.sin(theta_next)),
            theta_next,
            v_next
        )

        self.f = ca.Function('f', [x, u], [x_next])

        # Cost function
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

            # # ⭐ Acceleration rate penalty (강화!)
            for k in range(1, N):
                accel_rate = (U[0, k] - U[0, k-1]) / self.mpc_cfg.dt
                cost += 5.0 * accel_rate**2  # 10.0 → 50.0 ⭐
            
            # # ⭐ Curvature rate penalty
            for k in range(1, N):
                kappa_rate = (U[1, k] - U[1, k-1]) / self.mpc_cfg.dt
                cost += 5.0 * kappa_rate**2

        # Terminal cost
        state_error_final = ca.vertcat(
            X[0, N] - REF[0, N],
            X[1, N] - REF[1, N],
            ca.atan2(ca.sin(X[2, N] - REF[2, N]), ca.cos(X[2, N] - REF[2, N])),
            X[3, N] - REF[3, N]
        )
        cost += ca.mtimes([state_error_final.T, self.mpc_cfg.Qf, state_error_final])

        # Constraints
        g = [X[:, 0] - P]
        for k in range(N):
            g.append(X[:, k+1] - self.f(X[:, k], U[:, k]))
        g = ca.vertcat(*g)

        # Bounds: states
        lbx_states, ubx_states = [], []
        for _ in range(N + 1):
            lbx_states.extend([-ca.inf, -ca.inf, -ca.pi, self.vehicle.min_velocity])
            ubx_states.extend([ca.inf, ca.inf, ca.pi, self.vehicle.max_velocity])

        # Bounds: controls
        kappa_max = np.tan(self.vehicle.max_steer_angle) / self.vehicle.wheelbase
        lbx_controls, ubx_controls = [], []
        for _ in range(N):
            lbx_controls.extend([self.vehicle.min_acceleration, -kappa_max])
            ubx_controls.extend([self.vehicle.max_acceleration,  kappa_max])

        lbx = lbx_states + lbx_controls
        ubx = ubx_states + ubx_controls

        self.n_eq = 4 + 4 * N
        lbg = [0.0] * self.n_eq
        ubg = [0.0] * self.n_eq

        Z = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        params = ca.vertcat(P, ca.reshape(REF, -1, 1))
        nlp = {'x': Z, 'f': cost, 'g': g, 'p': params}

        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 100,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.tol': 1e-3,
            'ipopt.acceptable_tol': 1e-2,
            'print_time': 0
        }

        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        self.lbx_template = lbx
        self.ubx_template = ubx
        self.lbg = lbg
        self.ubg = ubg

        print(f"   κ_max: {kappa_max:.4f} 1/m (min radius: {1/kappa_max:.2f}m)")

    def get_reference_trajectory(self, lookahead_wps, current_velocity=0.0, current_heading=0.0):
        N  = self.mpc_cfg.horizon
        dt = self.mpc_cfg.dt
        n_wps = len(lookahead_wps)

        # ── 1. 누적 arc length 계산 ──
        s_cumul = np.zeros(n_wps)
        for i in range(1, n_wps):
            dx = lookahead_wps[i]['point'][0] - lookahead_wps[i-1]['point'][0]
            dy = lookahead_wps[i]['point'][1] - lookahead_wps[i-1]['point'][1]
            s_cumul[i] = s_cumul[i-1] + np.sqrt(dx**2 + dy**2)

        # ── 2. 곡률 기반 속도 프로파일 + backward smoothing ──
        # 코너 preview: 앞쪽 5개 WP 중 최대 곡률 사용 → 코너 진입 전 미리 감속
        PREVIEW = 5
        SAFETY  = 0.7   # mpc_pkl.py 동일 safety factor
        wp_vel = np.zeros(n_wps)
        for i in range(n_wps):
            preview_end = min(i + PREVIEW, n_wps)
            kappa = max(abs(lookahead_wps[j]['curvature']) for j in range(i, preview_end))
            kappa = max(kappa, 1e-4)
            v_curve = np.sqrt(self.vehicle.max_lateral_accel / kappa) * SAFETY
            wp_vel[i] = np.clip(v_curve, self.vehicle.min_velocity, self.mpc_cfg.max_reference_velocity)

        # backward smoothing: dt_i는 해당 WP의 속도로 계산 (current_velocity 아님)
        for i in range(n_wps - 2, -1, -1):
            ds_i = max(s_cumul[i+1] - s_cumul[i], 0.01)
            dt_i = ds_i / max(wp_vel[i+1], 1.0)  # ← 다음 WP 속도 기반으로 수정
            wp_vel[i] = min(wp_vel[i], wp_vel[i+1] + self.vehicle.max_acceleration * dt_i)

        # ── 3. 속도 적분으로 s_k 계산, heading unwrap ──
        ref_traj = np.zeros((4, N + 1))
        s_k = 0.0

        for k in range(N + 1):
            wp_idx = int(np.searchsorted(s_cumul, s_k))
            wp_idx = min(wp_idx, n_wps - 1)
            wp = lookahead_wps[wp_idx]

            ref_traj[0, k] = wp['point'][0]
            ref_traj[1, k] = wp['point'][1]

            raw_heading = wp['heading']
            if k == 0:
                diff = raw_heading - current_heading
                if diff > np.pi:    raw_heading -= 2 * np.pi
                elif diff < -np.pi: raw_heading += 2 * np.pi
                ref_traj[2, k] = raw_heading
            else:
                diff = raw_heading - ref_traj[2, k-1]
                if diff > np.pi:    raw_heading -= 2 * np.pi
                elif diff < -np.pi: raw_heading += 2 * np.pi
                ref_traj[2, k] = raw_heading

            ref_traj[3, k] = wp_vel[wp_idx]

            if k < N:
                s_k += ref_traj[3, k] * dt

        # ── 4. v_floor: 저속에서만 적용 (고속 코너 진입 시 과감속 허용) ──
        v_floor = max(current_velocity * 0.5, 2.0)
        for k in range(N + 1):
            ref_traj[3, k] = max(ref_traj[3, k], v_floor)

        # print(f"[REF] v={current_velocity:.1f}, "
        #       f"ref_vel[0]={ref_traj[3,0]:.1f}, ref_vel[N]={ref_traj[3,-1]:.1f}, "
        #       f"total_s={s_k:.1f}m")
        return ref_traj

    def solve(self, current_state: np.ndarray, ref_traj: np.ndarray) -> Tuple[float, float, bool]:
        N = self.mpc_cfg.horizon

        # print(f"[MPC IN] state: x={current_state[0]:.1f}, y={current_state[1]:.1f}, "
        #       f"θ={np.rad2deg(current_state[2]):+.1f}°, v={current_state[3]:.1f}")
        # print(f"[MPC IN] ref[0]: x={ref_traj[0,0]:.1f}, y={ref_traj[1,0]:.1f}, "
        #       f"θ={np.rad2deg(ref_traj[2,0]):+.1f}°, v={ref_traj[3,0]:.1f}")
        # print(f"[MPC IN] err: Δx={current_state[0]-ref_traj[0,0]:.2f}, "
        #       f"Δy={current_state[1]-ref_traj[1,0]:.2f}, "
        #       f"Δθ={np.rad2deg(current_state[2]-ref_traj[2,0]):+.1f}°")

        # Initial guess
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
def control_to_vehicle_command(acceleration: float, curvature: float,
                               vehicle_cfg: VehicleConfig,
                               current_velocity: float, ref_velocity: float) -> Tuple[float, float, float]:
    # Throttle / Brake
    if acceleration > 0:
        throttle = np.clip(acceleration / vehicle_cfg.max_acceleration, 0.0, 1.0)
        brake = 0.0
    else:
        throttle = 0.0
        brake = np.clip(-acceleration / abs(vehicle_cfg.min_acceleration), 0.0, 1.0)

    # Steering: curvature → road wheel angle → normalize to [-1, 1]
    delta_rad = np.arctan(vehicle_cfg.wheelbase * curvature)
    delta_deg = np.rad2deg(delta_rad)
    max_steer_deg = np.rad2deg(vehicle_cfg.max_steer_angle)
    normalized_steering = np.clip(delta_deg / max_steer_deg, -1.0, 1.0)

    # if abs(curvature) > 0.001:
    #     print(f"[STEERING] κ={curvature:+.4f} → δ={delta_deg:+.2f}° → norm={normalized_steering:+.4f}")

    return throttle, brake, normalized_steering

# =============================
# Main Controller
# =============================
class MPCVehicleController:
    """Main controller: VehicleStatus + MPC"""

    def __init__(self,
                 reference_path: ReferencePath,
                 vehicle_cfg: Optional[VehicleConfig] = None,
                 mpc_cfg: Optional[MPCConfig] = None,
                 vs_ip: str = "127.0.0.1",   vs_port: int = 9094,
                 imu_ip: str = "127.0.0.1",  imu_port: int = 2006,
                 control_ip: str = "127.0.0.1", control_port: int = 9095):

        self.vehicle_cfg = vehicle_cfg or VehicleConfig()
        self.mpc_cfg = mpc_cfg or MPCConfig()
        self.ref_path = reference_path

        # Receivers
        self.vs_rx  = VehicleStatusReceiver(vs_ip, vs_port)
        self.imu_rx = IMUReceiver(imu_ip, imu_port)

        # State estimator (VehicleStatus primary)
        self.estimator = StateEstimator(self.vs_rx, self.imu_rx)

        # MPC
        self.mpc = CasADiMPCController(self.vehicle_cfg, self.mpc_cfg)

        # EMA smoothing for kappa
        self.kappa_ema = 0.0
        self.kappa_alpha = 0.5  # 1.0 = no smoothing

        # Control output
        self.control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.control_ip = control_ip
        self.control_port = control_port

        # History
        self.state_history = deque(maxlen=1000)
        self.control_history = deque(maxlen=1000)
        self.trajectory_history = []
        self.optimal_trajectory = None

        # self.setup_visualization()

        print(f"\n✅ MPC Vehicle Controller Ready")
        print(f"   VehicleStatus: {vs_ip}:{vs_port}")
        print(f"   IMU (backup):  {imu_ip}:{imu_port}")
        print(f"   Control out:   {control_ip}:{control_port}")

    def start_sensors(self):
        self.vs_rx.start()
        self.imu_rx.start()
        time.sleep(0.5)
        print("✅ Sensors started")

    def send_control_command(self, throttle: float, brake: float, steering: float):
        try:
            payload = struct.pack(CONTROL_STRUCT_FORMAT, throttle, brake, steering)
            self.control_sock.sendto(payload, (self.control_ip, self.control_port))
        except Exception as e:
            print(f"❌ Control send error: {e}")

    def step(self) -> Dict:
        # Loop timing
        if not hasattr(self, '_last_step_time'):
            self._last_step_time = time.time()
        actual_dt = time.time() - self._last_step_time
        self._last_step_time = time.time()

        # State update
        current_state = self.estimator.update()
        state_valid = self.estimator.state_valid

        if not state_valid:
            print("⚠️ No valid sensor data, sending zero control")
            self.send_control_command(0.0, 0.5, 0.0)
            return {'success': False, 'state_valid': False}

        # n_points 동적 계산
        # v_effective = max(abs(current_state[3]), 5.0)
        # ds = 5.0
        # max_idx_needed = int(self.mpc_cfg.horizon * self.mpc_cfg.dt * v_effective / ds)
        # n_points = max_idx_needed + 20
        # n_points = max(n_points, self.mpc_cfg.horizon + 5)

        # Lookahead waypoints
        lookahead_wps, closest_idx = self.ref_path.get_lookahead_waypoints(
            current_state[0], current_state[1],
            current_heading=current_state[2],
            n_points=50
        )

        # # YAW debug
        # yaw_imu = current_state[2]
        # yaw_ref = lookahead_wps[0]['heading']
        # yaw_diff = np.arctan2(np.sin(yaw_imu - yaw_ref), np.cos(yaw_imu - yaw_ref))
        # print(f"[YAW] IMU={np.rad2deg(yaw_imu):+.2f}° | "
        #       f"REF={np.rad2deg(yaw_ref):+.2f}° | "
        #       f"DIFF={np.rad2deg(yaw_diff):+.2f}° | "
        #       f"loop_dt={actual_dt:.3f}s")

        # Reference trajectory
        ref_traj = self.mpc.get_reference_trajectory(
            lookahead_wps,
            current_velocity=current_state[3],
            current_heading=current_state[2]
        )

        # Solve MPC
        acceleration, curvature_mpc, success = self.mpc.solve(current_state, ref_traj)

        # print(f"[XY] vehicle=({current_state[0]:.1f}, {current_state[1]:.1f}) "
        #       f"ref[0]=({ref_traj[0,0]:.1f}, {ref_traj[1,0]:.1f}) "
        #       f"ref[N]=({ref_traj[0,-1]:.1f}, {ref_traj[1,-1]:.1f})")

        # # EMA smoothing
        # if success:
        #     self.kappa_ema = self.kappa_alpha * curvature_mpc + \
        #                      (1 - self.kappa_alpha) * self.kappa_ema
        #     curvature_mpc = self.kappa_ema

        if success and self.mpc.prev_solution is not None:
            X_opt = self.mpc.prev_solution['X']
            self.optimal_trajectory = (X_opt[0, :], X_opt[1, :])

        # Safety clip

        # # m/s^2
        current_velocity = current_state[3]
        # kappa_limit = self.vehicle_cfg.max_lateral_accel / (current_velocity**2)
        # kappa = np.clip(curvature_mpc, -kappa_limit, kappa_limit)

        # # kappa_max = np.tan(self.vehicle_cfg.max_steer_angle) / self.vehicle_cfg.wheelbase
        # # curvature_safe = np.clip(curvature_mpc, -kappa_max, kappa_max)

        kappa_max = np.tan(self.vehicle_cfg.max_steer_angle) / self.vehicle_cfg.wheelbase
        kappa_lat = self.vehicle_cfg.max_lateral_accel / max(current_velocity**2, 1.0)
        kappa_safe = min(kappa_max, kappa_lat)
        kappa = np.clip(curvature_mpc, -kappa_safe, kappa_safe)


        # Vehicle command
        throttle, brake, steering = control_to_vehicle_command(
            acceleration, kappa, self.vehicle_cfg, current_velocity = current_state[3], ref_velocity=ref_traj[3, 0]
        )

        self.send_control_command(throttle, brake, steering)

        # CTE
        dx = current_state[0] - lookahead_wps[0]['point'][0]
        dy = current_state[1] - lookahead_wps[0]['point'][1]
        cte = np.sqrt(dx**2 + dy**2)

        # History
        self.state_history.append(current_state.copy())
        self.control_history.append(np.array([acceleration, kappa]))
        self.trajectory_history.append(current_state.copy())
        # self.update_visualization(lookahead_wps)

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
            'imu_packets': self.imu_rx.packet_count,
            'loop_dt': actual_dt,
        }

    def stop(self):
        self.vs_rx.stop()
        self.imu_rx.stop()
        self.control_sock.close()
        print("✅ Controller stopped")

    def setup_visualization(self):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.current_pos_plot, = self.ax.plot([], [], 'ro', markersize=12, label='Vehicle', zorder=5)
        self.trajectory_plot,  = self.ax.plot([], [], 'b-', linewidth=2, label='History', alpha=0.7)
        self.optimal_path_plot,= self.ax.plot([], [], 'r--', linewidth=3, label='MPC Path', alpha=0.8)
        self.waypoints_plot,   = self.ax.plot([], [], 'g*', markersize=10, label='Raceline', alpha=0.6)
        self.ax.set_xlabel('X (m)'); self.ax.set_ylabel('Y (m)')
        self.ax.set_title('MPC Controller - Sangam Track', fontsize=14, fontweight='bold')
        self.ax.legend(); self.ax.grid(True, alpha=0.3); self.ax.set_aspect('equal')
        plt.tight_layout()

    def update_visualization(self, waypoints=None):
        current_state = self.estimator.state
        self.current_pos_plot.set_data([current_state[0]], [current_state[1]])

        if len(self.trajectory_history) > 1:
            self.trajectory_plot.set_data(
                [p[0] for p in self.trajectory_history],
                [p[1] for p in self.trajectory_history]
            )

        if self.optimal_trajectory is not None:
            self.optimal_path_plot.set_data(*self.optimal_trajectory)

        if waypoints is not None:
            self.waypoints_plot.set_data(
                [wp['point'][0] for wp in waypoints],
                [wp['point'][1] for wp in waypoints]
            )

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
        r"C:\Users\leeminah\Desktop\개발폴더\Code\leeminah\reference path\MGeo 배포자료_260127\Sangam Track_MGeo_260127\Sangam Track_MGeo_260127\route_0413_resampled.json",
        resample_resolution=2.0
    )

    vehicle_cfg = VehicleConfig(
        wheelbase=2.35,
        max_steer_angle=0.42,    # ~1° (kappa ≈ 0.085 1/m)
        max_acceleration=8.0,
        min_acceleration=-8.0,
        max_velocity=50.0,
        max_lateral_accel=15.0,
        steering_ratio=18.0
    )

    mpc_cfg = MPCConfig(
        horizon=20,
        dt=0.1,
        # Q=np.diag([100.0, 100.0, 100.0, 50.0]),   # heading 가중치 높게
        # R=np.diag([0.5, 1.0]),
        # Qf=np.diag([200.0, 200.0, 150.0, 50.0]),    
        Q  = np.diag([0.1, 0.1, 5.0, 0.02]),   # 1/[5², 5², 0.5², 10²]
        R  = np.diag([0.04, 1000.0]),              # 1/[5², 0.08²]  ← kappa 정규화
        Qf = np.diag([0.5, 0.5, 10.0, 0.03]),
        discount_rate=0.98,
        velocity_scale=1.0,
        max_reference_velocity=50.0
    )

    controller = MPCVehicleController(
        reference_path=ref_path,
        vehicle_cfg=vehicle_cfg,
        mpc_cfg=mpc_cfg,
        vs_ip="127.0.0.1",      vs_port=9090,
        imu_ip="127.0.0.1",     imu_port=9091,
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

            if step % 10 == 0:
                # print(f"\n{'='*80}")
                # print(f"Step {step:4d} | "
                #       f"WP: {result.get('closest_idx',0)}/{len(ref_path.waypoints)} | "
                #       f"loop_dt={result.get('loop_dt',0):.3f}s")
                # print(f"{'='*80}")

                if result['state_valid']:
                    s = result['state']
                    # print(f"Position:  ({s[0]:8.2f}, {s[1]:8.2f}) m")
                    # print(f"Heading:   {np.rad2deg(s[2]):6.1f}°")
                    # print(f"Velocity:  {s[3]:5.2f} m/s ({s[3]*3.6:.1f} km/h)")
                    # print(f"CTE:       {result['cte']:5.2f} m")
                    # print(f"\nControl:")
                    # print(f"  Accel:    {result['acceleration']:+6.2f} m/s²")
                    # print(f"  κ:        {result['curvature']:+7.4f} 1/m")
                    # print(f"  Throttle: {result['throttle']:.3f}")
                    # print(f"  Brake:    {result['brake']:.3f}")
                    # print(f"  Steering: {result['steering']:+7.1f}°")
                    # print(f"\nSensors:")
                    # print(f"  VS pkts:  {result['vs_packets']}")
                    # print(f"  IMU pkts: {result['imu_packets']}")
                else:
                    print("⚠️ No valid sensor data!")

            time.sleep(mpc_cfg.dt)
            step += 1

    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
    finally:
        controller.stop()
        print("\n✅ Done!")


if __name__ == "__main__":
    main()