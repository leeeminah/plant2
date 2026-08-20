#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARLA MPC Agent with MORAI-style constraints and resampling
"""

import sys
import math
import time
import json
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from collections import deque
import pickle
from scipy.spatial import cKDTree

try:
    import carla
except ImportError:
    print("CARLA Python API not found!")
    sys.exit(1)


def load_raceline(filename='routes/track01_centerline_mincurv8.pkl',
                  v_max=50.0, v_min=2.0, a_max=8.0):
    """
    pkl의 yaw/curvature를 그대로 사용하고, velocity만 클리핑 + backward smoothing 적용.

    Args:
        v_max: 최대 속도 (m/s) — pkl velocity 상한 클리핑
        v_min: 최소 속도 (m/s)
        a_max: 최대 가속도 (m/s²) — backward smoothing용
    """
    with open(filename, 'rb') as f:
        data = pickle.load(f)

    raw = data['raceline']
    metadata = data.get('metadata', {})
    n = len(raw)
    print(f"Loaded {n} waypoints from {filename}")

    # ── 1. arc length 계산 ──
    path_x = np.array([wp['x'] for wp in raw])
    path_y = np.array([wp['y'] for wp in raw])
    dx = np.diff(path_x)
    dy = np.diff(path_y)
    s  = np.concatenate([[0.0], np.cumsum(np.sqrt(dx**2 + dy**2))])
    total_length = float(s[-1])

    # ── 2. yaw offset 보정 (pkl yaw와 실제 방향의 좌표계 차이) ──
    actual_yaw = np.arctan2(raw[1]['y'] - raw[0]['y'], raw[1]['x'] - raw[0]['x'])
    yaw_offset = np.arctan2(np.sin(actual_yaw - raw[0]['yaw']),
                            np.cos(actual_yaw - raw[0]['yaw']))
    print(f"  YAW offset: {np.rad2deg(yaw_offset):.2f}°")

    # ── 3. velocity 클리핑 + backward smoothing ──
    wp_vel = np.array([float(np.clip(wp['velocity'], v_min, v_max)) for wp in raw])
    for i in range(n - 2, -1, -1):
        ds_i = max(s[i + 1] - s[i], 0.01)
        dt_i = ds_i / max(wp_vel[i + 1], 1.0)
        wp_vel[i] = min(wp_vel[i], wp_vel[i + 1] + a_max * dt_i)

    # ── 4. raceline dict 조립 ──
    raceline = []
    for i in range(n):
        yaw = raw[i]['yaw'] + yaw_offset
        yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
        raceline.append({
            'x':         float(raw[i]['x']),
            'y':         float(raw[i]['y']),
            'yaw':       yaw,
            'curvature': float(raw[i]['curvature']),
            'velocity':  float(wp_vel[i]),
            's':         float(s[i]),
        })

    velocities = [wp['velocity'] for wp in raceline]
    curvatures = [abs(wp['curvature']) for wp in raceline]
    print(f"  Total length:    {total_length:.1f} m  ({total_length/1000:.2f} km)")
    print(f"  Velocity (m/s):  min={min(velocities):.1f}  max={max(velocities):.1f}  avg={np.mean(velocities):.1f}")
    print(f"  Velocity (km/h): min={min(velocities)*3.6:.1f}  max={max(velocities)*3.6:.1f}")
    print(f"  Max |curvature|: {max(curvatures):.4f} 1/m  →  min radius: {1/max(curvatures):.1f} m")

    return raceline, metadata


# ============================================================
# MPCOptimizer  —  CasADi 문제 설정 + 최적화 풀이
# ============================================================

class MPCOptimizer:
    """CasADi NLP 구성 및 IPOPT 풀이를 담당한다."""

    def __init__(self, config):
        # Vehicle parameters
        self.wheel_base = config.get('wheelbase', 2.875)
        self.max_steer_angle = config.get('max_steer_angle', 1.22)  # rad

        # MPC parameters
        self.horizon = config.get('horizon', 15)
        self.dt = config.get('dt', 0.1)

        # Weights
        self.Q  = ca.diag(config.get('Q',  [200.0, 200.0, 10.0, 50.0]))
        self.R  = ca.diag(config.get('R',  [0.5, 7.0]))
        self.Qf = ca.diag(config.get('Qf', [200.0, 200.0, 10.0, 50.0]))

        # Control limits
        self.a_min = config.get('a_min', -10.0)
        self.a_max = config.get('a_max',  10.0)

        # ==================== 제어 제약 ====================
        self.ay_max    = config.get('ay_max', 10.0)
        self.delta_max = self.max_steer_angle          # 정적 상한: ±max_steer_angle
        self.delta_min = -self.delta_max
        # ay_max 기반 동적 제약은 solve()에서 매 step 적용

        # Track boundary: soft penalty (인피저블 방지)
        self.lateral_limit   = config.get('lateral_limit', 6.0)
        self.lateral_penalty = config.get('lateral_penalty', 500.0)

        # Friction circle: soft penalty
        # (a_long/a_max)² + (a_lat/a_lat_max)² ≤ 1,  a_lat = v²·tan(δ)/L
        self.a_lat_max        = config.get('a_lat_max', 12.0)   # 횡방향 가속도 한계 (m/s²)
        self.friction_penalty = config.get('friction_penalty', 300.0)

        cl_file = config.get('centerline_file', None)
        if cl_file is not None:
            with open(cl_file, 'rb') as f:
                cl_data = pickle.load(f)
            cl_raw = cl_data['raceline']
            self.cl_xy   = np.array([[wp['x'], wp['y']] for wp in cl_raw])
            self.cl_yaw  = np.array([wp['yaw'] for wp in cl_raw])
            self.cl_tree = cKDTree(self.cl_xy)
            self.cl_last_idx  = 0
            self.cl_initialized = False   # 첫 solve() 호출 시 전역 KD-tree로 초기화
            print(f"  Centerline: {cl_file}  ({len(cl_raw)} pts)")
        else:
            self.cl_xy = self.cl_yaw = self.cl_tree = None

        # Vehicle mass for Fyf dynamics correction
        self.mass = config.get('mass', 1845.0)   # Tesla Model 3 kg

        print(f"  Steering limits: ±{np.rad2deg(self.delta_max):.1f}° (static)")
        print(f"  ay_max: {self.ay_max:.1f} m/s² (dynamic δ constraint)")
        print(f"  Lateral limit:  ±{self.lateral_limit:.1f} m from centerline")
        # ======================================================

        # State limits
        self.v_min = config.get('v_min', 0.0)
        self.v_max = config.get('v_max', 40.0)

        self.discount_rate = config.get('discount_rate', 0.95)

        self.prev_solution    = None
        self.optimal_trajectory = None

        self._setup_mpc()

    def _setup_mpc(self):
        """Setup CasADi optimization with pre-computed bounds templates"""
        # State: [x, y, θ, v]
        x     = ca.SX.sym('x', 4)
        u     = ca.SX.sym('u', 2)      # [a, δ]  — δ: 조향각 (rad)
        Fyf_p = ca.SX.sym('Fyf', 1)   # 전륜 횡력 (N)

        pos_x, pos_y, theta, v = x[0], x[1], x[2], x[3]
        a, delta = u[0], u[1]          # δ 직접 사용, 변환 불필요

        # Euler integration:
        #   ξ_{k+1} = ξ_k + ΔT·cos(θ_k)·v_k
        #   η_{k+1} = η_k + ΔT·sin(θ_k)·v_k
        #   θ_{k+1} = θ_k + ΔT·(v_k/L)·tan(δ)
        #   v_{k+1} = v_k + ΔT·(a - sin(δ)·Fyf/m)
        v_next     = v + self.dt * (a - ca.sin(delta) * Fyf_p / self.mass)
        theta_next = theta + self.dt * (v / self.wheel_base) * ca.tan(delta)

        x_next = ca.vertcat(
            pos_x + self.dt * ca.cos(theta) * v,
            pos_y + self.dt * ca.sin(theta) * v,
            theta_next,
            v_next,
        )

        self.f = ca.Function('f', [x, u, Fyf_p], [x_next])

        # Optimization variables
        N    = self.horizon
        X    = ca.SX.sym('X', 4, N + 1)
        U    = ca.SX.sym('U', 2, N)
        P    = ca.SX.sym('P', 4)
        REF  = ca.SX.sym('REF', 4, N + 1)
        CL   = ca.SX.sym('CL', 3, N + 1)   # centerline (x, y, ψ) per step
        Fyf  = ca.SX.sym('Fyf_nl', 1)       # NLP 파라미터 (매 solve마다 측정값 주입)

        # Cost function
        cost = 0
        for k in range(N):
            discount    = self.discount_rate ** k
            state_error = ca.vertcat(
                X[0, k] - REF[0, k],
                X[1, k] - REF[1, k],
                ca.atan2(ca.sin(X[2, k] - REF[2, k]), ca.cos(X[2, k] - REF[2, k])),
                X[3, k] - REF[3, k]
            )
            cost += discount * ca.mtimes([state_error.T, self.Q, state_error])
            cost += ca.mtimes([U[:, k].T, self.R, U[:, k]])

        # Rate penalties (control smoothness)
        for k in range(1, N):
            accel_rate = (U[0, k] - U[0, k - 1]) / self.dt
            delta_rate = (U[1, k] - U[1, k - 1]) / self.dt
            cost += 0.01  * accel_rate ** 2
            cost += 1.5  * delta_rate ** 2   # 0.13→1.5: 고속 조향 평활화

        # Terminal cost
        state_error_final = ca.vertcat(
            X[0, N] - REF[0, N],
            X[1, N] - REF[1, N],
            ca.atan2(ca.sin(X[2, N] - REF[2, N]), ca.cos(X[2, N] - REF[2, N])),
            X[3, N] - REF[3, N]
        )
        cost += ca.mtimes([state_error_final.T, self.Qf, state_error_final])

        # ── Soft lateral constraint: centerline 기준 ±lateral_limit m ──
        for k in range(1, N + 1):
            e_lat = (
                -ca.sin(CL[2, k]) * (X[0, k] - CL[0, k])
                + ca.cos(CL[2, k]) * (X[1, k] - CL[1, k])
            )
            violation = ca.fmax(ca.fabs(e_lat) - self.lateral_limit, 0.0)
            cost += self.lateral_penalty * violation ** 2

        # ── Friction circle: soft penalty ──
        # (a_long/a_max)² + (v²·tan(δ)/L / a_lat_max)² ≤ 1
        for k in range(N):
            a_k     = U[0, k]
            delta_k = U[1, k]
            v_k     = X[3, k]
            a_lat_k = v_k ** 2 * ca.tan(delta_k) / self.wheel_base
            fc      = (a_k / self.a_max) ** 2 + (a_lat_k / self.a_lat_max) ** 2
            fc_viol = ca.fmax(fc - 1.0, 0.0)
            cost   += self.friction_penalty * fc_viol ** 2

        # Constraints (dynamics equality only)
        g = []
        g.append(X[:, 0] - P)
        for k in range(N):
            g.append(X[:, k + 1] - self.f(X[:, k], U[:, k], Fyf))

        g = ca.vertcat(*g)

        # Decision variables
        Z      = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        params = ca.vertcat(P, ca.reshape(REF, -1, 1), ca.reshape(CL, -1, 1), Fyf)

        nlp  = {'x': Z, 'f': cost, 'g': g, 'p': params}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 150,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 1e-3,
            'print_time': 0
        }

        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        self.n_eq   = 4 + 4 * N   # dynamics equality only

        # ==================== Bounds templates ====================
        lbx_states, ubx_states = [], []
        for _ in range(N + 1):
            lbx_states.extend([-ca.inf, -ca.inf, -ca.pi, self.v_min])
            ubx_states.extend([ ca.inf,  ca.inf,  ca.pi, self.v_max])

        lbx_controls, ubx_controls = [], []
        for _ in range(N):
            lbx_controls.extend([self.a_min, self.delta_min])
            ubx_controls.extend([self.a_max, self.delta_max])

        self.lbx_template = lbx_states + lbx_controls
        self.ubx_template = ubx_states + ubx_controls
        self.lbg = [0.0] * self.n_eq   # equality constraints only
        self.ubg = [0.0] * self.n_eq
        # ==========================================================

    def solve(self, current_state, ref_traj, Fyf=0.0):
        """
        Solve MPC with dynamic curvature constraints.

        Args:
            Fyf: 현재 전륜 횡력 합 (N), 텔레메트리에서 측정.
                 미측정 시 0.0 (Fyf=0 → 기존 순수 kinematic 모델과 동일)

        조향각 제약: 정적 상한(max_steer_angle)만 사용.
        ay_max 기반 동적 δ 제약 제거 — 속도 계획은 get_reference_trajectory의 v_curve로 처리.
        """
        N = self.horizon

        lbx = self.lbx_template.copy()
        ubx = self.ubx_template.copy()

        # ── 동적 조향 제약 (속도 의존) — object 컨트롤러와 동일 ──
        #   δ_max(v) = arctan(ay_max·L / v²)  → 고속일수록 조향 상한 축소 (스핀/오버슈트 방지)
        n_states = 4 * (N + 1)
        ego_speed = max(current_state[3], 2.0)
        delta_max_k0 = self.delta_max
        for k in range(N):
            v_k = max(min(ego_speed, ref_traj[3, k]), 2.0)
            delta_dynamic_max = np.arctan(self.ay_max * self.wheel_base / (v_k ** 2))
            delta_max_k = min(delta_dynamic_max, self.delta_max)
            idx = n_states + k * 2 + 1
            lbx[idx] = -delta_max_k
            ubx[idx] =  delta_max_k
            if k == 0:
                delta_max_k0 = delta_max_k
        self.last_delta_max_deg = np.rad2deg(delta_max_k0)  # 로그용 (k=0 동적 상한)

        # Shifted warm start: 이전 해를 한 스텝 밀어서 초기값으로 사용
        if self.prev_solution is not None:
            X_prev = self.prev_solution['X']
            U_prev = self.prev_solution['U']
            X0 = np.hstack([X_prev[:, 1:], X_prev[:, -1:]])
            U0 = np.hstack([U_prev[:, 1:], U_prev[:, -1:]])
            X0[:, 0] = current_state
            # oscillation 방지: 첫 번째 control은 이전에 실제 적용한 값으로 초기화
            U0[:, 0] = U_prev[:, 0]
        else:
            X0 = ref_traj.copy()
            X0[:, 0] = current_state
            U0 = np.zeros((2, N))

        x0 = np.concatenate((X0.reshape(-1, order='F'), U0.reshape(-1, order='F')))

        # ── Centerline 참조 계산 (윈도우 탐색으로 aliasing 방지) ──
        if self.cl_tree is not None:
            n_cl   = len(self.cl_xy)
            window = 80
            cl_ref = np.zeros((3, N + 1))

            if not self.cl_initialized:
                _, self.cl_last_idx = self.cl_tree.query(current_state[:2])
                self.cl_initialized = True

            for k in range(N + 1):
                query_pt = ref_traj[:2, k]
                cands    = np.arange(self.cl_last_idx - 10,
                                     self.cl_last_idx + window + 1) % n_cl
                sub_d    = np.linalg.norm(self.cl_xy[cands] - query_pt, axis=1)
                best     = int(cands[sub_d.argmin()])
                cl_ref[:, k] = [self.cl_xy[best, 0], self.cl_xy[best, 1], self.cl_yaw[best]]
                if k == 0:
                    self.cl_last_idx = best
        else:
            cl_ref = ref_traj[:3, :]   # fallback: REF로 대체

        p_val = np.concatenate((
            current_state,
            ref_traj.reshape(-1, order='F'),
            cl_ref.reshape(-1, order='F'),
            [Fyf],
        ))

        try:
            sol = self.solver(
                x0=x0,
                lbx=lbx, ubx=ubx,
                lbg=self.lbg, ubg=self.ubg,
                p=p_val
            )

            Z = sol['x'].full().flatten()
            n_states_total = 4 * (N + 1)
            X_opt = Z[:n_states_total].reshape((4, N + 1), order='F')
            U_opt = Z[n_states_total:].reshape((2, N), order='F')

            self.prev_solution = {
                'X': X_opt, 'U': U_opt,
                'lam_x': sol['lam_x'].full().flatten(),
                'lam_g': sol['lam_g'].full().flatten()
            }
            self.optimal_trajectory = (X_opt[0, :], X_opt[1, :])
            self.last_solve_success = True

            return float(U_opt[0, 0]), float(U_opt[1, 0]), True

        except Exception as e:
            print(f"❌ MPC failed: {e}")
            self.last_solve_success = False
            return 0.0, 0.0, False


# ============================================================
# RacelineTracker  —  경로 탐색 + 랩 카운팅
# ============================================================

class RacelineTracker:
    """레이스라인에서 lookahead 웨이포인트 추출과 랩 카운팅을 담당한다."""

    def __init__(self, raceline, config):
        self.raceline         = raceline
        self.path_length      = len(raceline)
        self.last_waypoint_idx = 0
        self.lap_count        = 0
        self.target_laps      = config.get('target_laps', 1)
        self.total_traveled   = 0  # 누적 이동 waypoint 수

        # Vectorized XY array for fast distance computation
        self._raceline_xy = np.array([[wp['x'], wp['y']] for wp in raceline])

    def get_lookahead_waypoints(self, current_location, current_heading=None, lookahead=25):
        """Extract lookahead waypoints from raceline with wrap-around support"""
        n     = self.path_length
        ego_x = current_location.x
        ego_y = current_location.y

        # ==================== Vectorized distance 계산 ====================
        distances   = np.sqrt((self._raceline_xy[:, 0] - ego_x)**2 +
                              (self._raceline_xy[:, 1] - ego_y)**2)
        raw_closest = int(np.argmin(distances))
        # ================================================================

        # ==================== Wrap-around search window ====================
        start_idx  = max(self.last_waypoint_idx, raw_closest - 5)
        candidates = [(start_idx + i) % n for i in range(30)]

        if current_heading is not None:
            forward = [
                i for i in candidates
                if (self._raceline_xy[i, 0] - ego_x) * np.cos(current_heading) +
                   (self._raceline_xy[i, 1] - ego_y) * np.sin(current_heading) > 0
            ]
            if forward:
                candidates = forward

        closest_idx = min(candidates, key=lambda i: distances[i])
        # ================================================================

        # ==================== 랩 감지: 누적 이동량 기반 ====================
        forward_diff = (closest_idx - self.last_waypoint_idx) % n
        if forward_diff < n // 2:  # 역주행 노이즈 제거
            self.total_traveled += forward_diff

        if self.total_traveled >= n * 0.99:
            self.lap_count += 1
            self.total_traveled = 0
            print(f"\n🏁 Lap {self.lap_count} completed!")

        self.last_waypoint_idx = closest_idx
        # ====================================================================

        lookahead_wps = []
        for i in range(lookahead):
            idx = (closest_idx + i) % n
            lookahead_wps.append(self.raceline[idx])

        return lookahead_wps, closest_idx

    def is_finished(self):
        """Check if race is finished"""
        return self.lap_count >= self.target_laps


# ============================================================
# RaceVisualizer  —  matplotlib 실시간 시각화
# ============================================================

class RaceVisualizer:
    """차량 위치, 궤적, MPC 경로를 matplotlib으로 실시간 표시한다."""

    def __init__(self):
        self.trajectory_history = deque(maxlen=1000)
        self._setup()

    def _setup(self):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(12, 10))

        self.current_pos_plot,   = self.ax.plot([], [], 'ro',  markersize=12, label='Vehicle',  zorder=5)
        self.trajectory_plot,    = self.ax.plot([], [], 'b-',  linewidth=2,   label='History',  alpha=0.7)
        self.optimal_path_plot,  = self.ax.plot([], [], 'r--', linewidth=3,   label='MPC Path', alpha=0.8)
        self.waypoints_plot,     = self.ax.plot([], [], 'g*',  markersize=10, label='Raceline', alpha=0.6)

        self.ax.set_xlabel('X (m)', fontsize=12)
        self.ax.set_ylabel('Y (m)', fontsize=12)
        self.ax.set_title('MPC Controller - CommonRoad Raceline Tracking',
                          fontsize=14, fontweight='bold')
        self.ax.legend(fontsize=10)
        self.ax.grid(True, alpha=0.3)
        self.ax.set_aspect('equal')
        plt.tight_layout()

    def record(self, x, y):
        """궤적 이력에 현재 위치 추가"""
        self.trajectory_history.append((x, y))

    def update(self, current_state, optimal_trajectory=None, waypoints=None):
        """플롯 갱신"""
        self.current_pos_plot.set_data([current_state[0]], [current_state[1]])

        if len(self.trajectory_history) > 1:
            traj_x = [pos[0] for pos in self.trajectory_history]
            traj_y = [pos[1] for pos in self.trajectory_history]
            self.trajectory_plot.set_data(traj_x, traj_y)

        if optimal_trajectory is not None:
            opt_x, opt_y = optimal_trajectory
            self.optimal_path_plot.set_data(opt_x, opt_y)

        if waypoints is not None:
            wp_x = [wp['x'] for wp in waypoints]
            wp_y = [wp['y'] for wp in waypoints]
            self.waypoints_plot.set_data(wp_x, wp_y)

        zoom_range = 100
        self.ax.set_xlim([current_state[0] - zoom_range, current_state[0] + zoom_range])
        self.ax.set_ylim([current_state[1] - zoom_range, current_state[1] + zoom_range])

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


# ============================================================
# MPCRaceController  —  상위 컨트롤러 (세 클래스 조율)
# ============================================================

class MPCRaceController:
    """MPCOptimizer / RacelineTracker / RaceVisualizer 를 조율하는 메인 컨트롤러"""

    def __init__(self, vehicle, raceline=None, config=None):
        self.vehicle = vehicle
        if config is None:
            config = {}

        self.optimizer  = MPCOptimizer(config)
        self.tracker    = RacelineTracker(raceline, config)
        self.visualizer = RaceVisualizer()

        # 편의를 위해 자주 쓰는 파라미터를 직접 참조
        self.wheel_base      = self.optimizer.wheel_base
        self.max_steer_angle = self.optimizer.max_steer_angle
        self.delta_min       = self.optimizer.delta_min
        self.delta_max       = self.optimizer.delta_max
        self.a_min           = self.optimizer.a_min
        self.a_max           = self.optimizer.a_max
        self.horizon         = self.optimizer.horizon
        self.dt              = self.optimizer.dt
        self.ay_max          = self.optimizer.ay_max

        self.velocity_scale = config.get('velocity_scale', 0.5)
        self.raceline_ds    = config.get('raceline_ds', 2.0)
        # 코너 속도 안전계수: v_safe = √(ay_max/κ)·factor 로 pkl 속도를 캡.
        #   1.0 → v_safe가 pkl보다 커서 사실상 pkl 속도 그대로 사용 (레이스라인 신뢰)
        #   <1.0 → 코너를 더 보수적으로 (미끄러지면 낮춤)
        self.corner_speed_factor = config.get('corner_speed_factor', 1.0)
        # 브레이크 shaping 지수: brake = (|명령감속|/|a_min|)^p
        #   1.0 → 선형, 0.5 → 제곱근(작은 감속에도 더 세게 제동, 코너 진입 제동 강화)
        self.brake_power = config.get('brake_power', 1.0)
        self.prev_delta_cmd = 0.0   # 조향 변화율 제한용

        print("MPC Controller initialized (MORAI-style)")
        print(f"  Horizon: {self.horizon}, dt: {self.dt}s")
        print(f"  v_max: {self.optimizer.v_max} m/s ({self.optimizer.v_max*3.6:.1f} km/h)")
        print(f"  Raceline ds: {self.raceline_ds}m")

    # ----------------------------------------------------------
    # State
    # ----------------------------------------------------------

    def get_state(self):
        """Get current vehicle state: [x, y, θ, v]"""
        transform = self.vehicle.get_transform()
        velocity  = self.vehicle.get_velocity()

        x     = transform.location.x
        y     = transform.location.y
        theta = np.deg2rad(transform.rotation.yaw)
        v     = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)

        return np.array([x, y, theta, v])

    # ----------------------------------------------------------
    # Reference trajectory
    # ----------------------------------------------------------

    def get_reference_trajectory(self, lookahead_wps, current_velocity, current_heading=0.0):
        """
        arc length 기반 + 전방 preview 곡률 + heading unwrap + v_floor

        Args:
            lookahead_wps:    list of waypoint dicts (x, y, yaw, curvature, velocity)
            current_velocity: current vehicle speed (m/s)
            current_heading:  current vehicle heading (rad), for heading unwrap

        Returns:
            ref_traj: (4, N+1) array
        """
        N      = self.horizon
        dt     = self.dt
        n_wps  = len(lookahead_wps)

        # ── 1. 누적 arc length 계산 ──
        s_cumul = np.zeros(n_wps)
        for i in range(1, n_wps):
            dx = lookahead_wps[i]['x'] - lookahead_wps[i - 1]['x']
            dy = lookahead_wps[i]['y'] - lookahead_wps[i - 1]['y']
            s_cumul[i] = s_cumul[i - 1] + np.sqrt(dx ** 2 + dy ** 2)

        # ── 2. 곡률 기반 안전속도 캡 + velocity_scale (object 컨트롤러와 동일) ──
        #   코너 웨이포인트 속도를 v_safe = √(ay_max/κ)·0.7 로 눌러 코너 진입 전 감속 유도
        wp_vel = np.zeros(n_wps)
        for i in range(n_wps):
            kappa = abs(lookahead_wps[i]['curvature'])
            if kappa > 1e-4:
                v_safe = np.sqrt(self.optimizer.ay_max / kappa) * self.corner_speed_factor
                wp_vel[i] = min(lookahead_wps[i]['velocity'], v_safe)
            else:
                wp_vel[i] = lookahead_wps[i]['velocity']
        # object 컨트롤러와 동일: 자유주행 시 boost=1.0 (velocity_scale은 미사용 dead config).
        #   ※ 회피 컨트롤러에서만 boost가 0.3/0.6으로 낮아져 감속 — race엔 장애물 없으므로 1.0 고정.
        velocity_boost = 1.0
        wp_vel = wp_vel * velocity_boost
        wp_vel = np.clip(wp_vel, self.optimizer.v_min, self.optimizer.v_max)

        # ── 3. Forward smoothing (가속 제한) — object 컨트롤러와 동일 ──
        #   첫 ref를 현재 속도로 클램프 → 저속에서 목표속도가 튀어 급가속/쏠림 나는 것 방지.
        #   이후 거리기반 v²=v0²+2·a·ds 로 도달 가능한 속도만 허용.
        wp_vel[0] = min(wp_vel[0], max(current_velocity, self.optimizer.v_min))
        for i in range(1, n_wps):
            ds_i = max(s_cumul[i] - s_cumul[i - 1], 0.01)
            v_reachable = np.sqrt(wp_vel[i - 1] ** 2 + 2.0 * self.a_max * ds_i)
            wp_vel[i] = min(wp_vel[i], v_reachable)

        # ── 4. 속도 적분으로 s_k 계산 + heading unwrap ──
        ref_traj = np.zeros((4, N + 1))
        s_k = 0.0

        for k in range(N + 1):
            wp_idx = int(np.searchsorted(s_cumul, s_k))
            wp_idx = min(wp_idx, n_wps - 1)
            wp = lookahead_wps[wp_idx]

            ref_traj[0, k] = wp['x']
            ref_traj[1, k] = wp['y']

            # heading unwrap: 이전 ref와의 연속성 보장
            raw_heading = wp['yaw']
            if k == 0:
                diff = raw_heading - current_heading
                if diff >  np.pi: raw_heading -= 2 * np.pi
                elif diff < -np.pi: raw_heading += 2 * np.pi
            else:
                diff = raw_heading - ref_traj[2, k - 1]
                if diff >  np.pi: raw_heading -= 2 * np.pi
                elif diff < -np.pi: raw_heading += 2 * np.pi
            ref_traj[2, k] = raw_heading

            ref_traj[3, k] = wp_vel[wp_idx]

            if k < N:
                s_k += ref_traj[3, k] * dt

        return ref_traj

    # ----------------------------------------------------------
    # Control step
    # ----------------------------------------------------------

    def step(self, waypoints, Fyf=0.0):
        """Execute one control step"""
        current_state = self.get_state()
        ref_traj      = self.get_reference_trajectory(waypoints, current_state[3], current_state[2])

        acceleration, delta_fb, success = self.optimizer.solve(current_state, ref_traj, Fyf=Fyf)

        self.visualizer.record(current_state[0], current_state[1])

        control = carla.VehicleControl()
        control.manual_gear_shift = False

        if success:
            kappa_ff  = waypoints[0]['curvature']   # 레이스라인 참고용 (로깅)
            delta_cmd = np.clip(delta_fb, self.delta_min, self.delta_max)

            # 조향 변화율 제한: 속도 낮을수록 더 보수적 (출발 시 튐 방지)
            v_ratio = np.clip(current_state[3] / self.optimizer.v_max, 0.0, 1.0)
            max_delta_step = self.delta_max * (0.05 + 0.15 * v_ratio)
            delta_cmd = np.clip(delta_cmd,
                                self.prev_delta_cmd - max_delta_step,
                                self.prev_delta_cmd + max_delta_step)
            self.prev_delta_cmd = delta_cmd

            control.steer = float(delta_cmd / self.max_steer_angle)  # 직접 정규화

            if acceleration > 0:
                control.throttle = float(np.clip(acceleration / self.a_max, 0.0, 1.0))
                control.brake    = 0.0
            else:
                control.throttle = 0.0
                brake_linear     = np.clip(-acceleration / abs(self.a_min), 0.0, 1.0)
                control.brake    = float(brake_linear ** self.brake_power)

            return control, acceleration, delta_fb, kappa_ff, delta_cmd, ref_traj

        else:
            control.throttle = 0.0
            control.brake    = 0.5
            control.steer    = 0.0
            return control, 0.0, 0.0, 0.0, 0.0, ref_traj

    # ----------------------------------------------------------
    # Delegation helpers
    # ----------------------------------------------------------

    def get_lookahead_waypoints(self, current_location, current_heading=None, lookahead=25):
        return self.tracker.get_lookahead_waypoints(current_location, current_heading, lookahead)

    def is_finished(self):
        return self.tracker.is_finished()

    def update_visualization(self, waypoints=None):
        current_state = self.get_state()
        self.visualizer.update(current_state, self.optimizer.optimal_trajectory, waypoints)

    # ----------------------------------------------------------
    # Delegation: optimizer 내부 속성을 외부에서 직접 접근 가능하게
    # ----------------------------------------------------------

    def solve(self, current_state, ref_traj, Fyf=0.0):
        return self.optimizer.solve(current_state, ref_traj, Fyf=Fyf)

    @property
    def optimal_trajectory(self):
        return self.optimizer.optimal_trajectory

    @property
    def prev_solution(self):
        return self.optimizer.prev_solution


# ============================================================
# run_town04_racing  —  CARLA 메인 루프
# ============================================================

def run_town04_racing():
    """Main racing function with smooth synchronous mode"""

    # ==================== CARLA Setup ====================
    client = carla.Client('localhost', 3000)
    client.set_timeout(60.0)   # 맵 로딩 대기 (10→60초)
    world = client.load_world('Track01', carla.MapLayer.NONE)

    world.unload_map_layer(carla.MapLayer.Foliage)
    world.unload_map_layer(carla.MapLayer.Buildings)
    world.unload_map_layer(carla.MapLayer.ParkedVehicles)
    world.unload_map_layer(carla.MapLayer.Props)
    world.unload_map_layer(carla.MapLayer.StreetLights)
    world.unload_map_layer(carla.MapLayer.Particles)

    weather = carla.WeatherParameters.ClearNoon
    world.set_weather(weather)

    settings = world.get_settings()
    original_settings = settings
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1  # 10 Hz (collect과 동기화)
    world.apply_settings(settings)
    print("✅ Synchronous mode enabled (10 Hz)")

    # ✅ Profiling 변수
    mpc_times    = []
    control_times = []
    total_times  = []

    # ==================== Load raceline ====================
    raceline, metadata = load_raceline(
        'routes/track01_centerline_mincurv7.pkl',
        v_max=70.0,   # 실측 최고속(53 m/s) 이상으로 여유 마진 → 풀 가속 유지 (collect과 일치)
    )

    # ==================== Spawn vehicle ====================
    blueprint_library = world.get_blueprint_library()
    vehicle_bp        = blueprint_library.filter('vehicle.amg_racecar.amg_racecar')[0]
    vehicle_bp.set_attribute('role_name', 'hero')  # manual_control.py 뷰어 연동

    # raceline 기반 스폰 (하늘에서 떨어지는 문제 방지)
    # get_map()은 OpenDRIVE 파싱 실패로 죽을 수 있음 → 실패 시 넉넉한 높이로 스폰 후 착지 대기.
    # 주행은 pkl 레이스라인만 쓰므로 get_map 없어도 됨.
    spawn_idx = int(0.5 * len(raceline))
    wp0 = raceline[spawn_idx]
    spawn_z = 1.0
    try:
        road_wp = world.get_map().get_waypoint(
            carla.Location(x=wp0['x'], y=wp0['y'], z=0.0), project_to_road=True
        )
        if road_wp:
            spawn_z = road_wp.transform.location.z + 0.3
    except Exception as e:
        print(f"⚠️ get_map 실패 → 높이 {spawn_z}m로 스폰 후 착지 대기: {e}")
    spawn_transform = carla.Transform(
        carla.Location(x=wp0['x'], y=wp0['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(wp0['yaw']))
    )

    vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
    if vehicle is None:
        spawn_transform.location.z += 2.0
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
    if vehicle is None:
        print("❌ Failed to spawn vehicle!")
        settings.synchronous_mode = False
        world.apply_settings(settings)
        return

    print(f"✅ Vehicle spawned at Z={spawn_z:.2f}m")

    # 착지 대기
    print("⏳ Waiting for vehicle to settle...")
    for _ in range(30):
        world.tick()
    print(f"  Z after settle: {vehicle.get_location().z:.2f}m  ✅\n")

    # Spectator (manual_control.py 뷰어로 대체)
    spectator = world.get_spectator()

    # ==================== MPC Config ====================
    mpc_config = {
        # ── with_nps_track_v2 (배포 컨트롤러, 픽스)와 완전 동기화 ──
        'wheelbase':       2.6324,   # CARLA physics_control 실측 (기존 3.0242는 추정값)
        'max_steer_angle': 1.22,
        'horizon':         15,
        'dt':              0.1,
        'Q':               [30.0, 30.0, 1.0, 10.0],
        'R':               [0.04, 1.0],   # 조향 크기 페널티 ↓ (코너 컷 방지, 라인 추종↑)
        'Qf':              [1.5, 1.5, 0.1, 10.0],
        'a_min':          -20.0,   # 실측 제동 -25.64 → 보수적 -20.0
        'a_max':           13.0,   # 실측 가속 12.97
        'ay_max':          20.0,   # 실측 횡가속 피크 19.96 (80~100 km/h)
        'v_min':            0.0,
        'v_max':           70.0,
        'discount_rate':    0.82,
        'velocity_scale':   1.50,
        'corner_speed_factor': 1.0,   # 1.0=pkl 속도 그대로, <1.0=코너 더 보수적
        'raceline_ds':      2.0,
        'target_laps':      2,
        'lateral_limit':    6.0,
        'lateral_penalty':  0.0,
        'a_lat_max':        20.0,   # friction circle
        'friction_penalty': 1000.0,
        'centerline_file':  'routes/track01_centerline.pkl',
        'mass':             2380.0,
        'enable_obstacles': True,
        'max_obstacles':    2,      # ⚠️ race와 동일하게 2 (3-NPC 시나리오 주의: 아래 설명)
        'safety_margin':    2.0,
        'avoidance_mode':   'offset',
        'obstacle_penalty': 1000.0,
    }

    mpc      = MPCRaceController(vehicle, raceline, config=mpc_config)
    lookahead = 50   # 50→120: 240m 참조, 고속 감속 거리 충분히 커버

    dt        = 0.1  # 10 Hz (collect과 동기화)
    last_tick = time.time()
    step      = 0
    drive_log   = []
    timing_log  = []
    AY_MAX    = mpc_config['ay_max']
    WHEELBASE = mpc_config['wheelbase']

    try:
        print("\n🏁 Starting race...")

        while True:
            step_start = time.perf_counter()

            # Real-time synchronization
            current_time = time.time()
            elapsed      = current_time - last_tick
            if elapsed < dt:
                time.sleep(dt - elapsed)

            last_tick = time.time()
            world.tick()
            t_after_tick = time.perf_counter()   # 상태 수신 완료 시점

            # ==================== Get vehicle state ====================
            current_location  = vehicle.get_location()
            current_transform = vehicle.get_transform()
            current_heading   = np.deg2rad(current_transform.rotation.yaw)

            # ==================== MPC step ====================
            mpc_start = time.perf_counter()

            lookahead_waypoints, closest_idx = mpc.get_lookahead_waypoints(
                current_location,
                current_heading=current_heading,
                lookahead=lookahead
            )

            # 전륜 횡력: 텔레메트리에서 직접 측정 (FL + FR)
            try:
                tel = vehicle.get_telemetry_data()
                Fyf = tel.wheels[0].lat_force + tel.wheels[1].lat_force
            except Exception:
                Fyf = 0.0

            control, accel, delta_fb, kappa_ff, delta_cmd, ref_traj = mpc.step(lookahead_waypoints, Fyf=Fyf)

            mpc_end  = time.perf_counter()
            mpc_time = (mpc_end - mpc_start) * 1000
            mpc_times.append(mpc_time)

            vehicle.apply_control(control)
            t_apply = time.perf_counter()        # 제어 명령 전송 시점

            sim_time_s   = step * dt
            calc_time_ms = (t_apply - t_after_tick) * 1000   # 상태 수신 → 명령 전송

            # ── 제약 관련 측정값 ──────────────────────────────
            vel      = vehicle.get_velocity()
            speed    = np.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            accel_vec = vehicle.get_acceleration()
            ax_meas  = ( np.cos(current_heading) * accel_vec.x
                        + np.sin(current_heading) * accel_vec.y)   # 종방향
            ay_meas  = (-np.sin(current_heading) * accel_vec.x
                        + np.cos(current_heading) * accel_vec.y)   # 횡방향

            a_lat_max = mpc.optimizer.a_lat_max
            a_max_val = mpc.optimizer.a_max
            fc_usage  = np.sqrt((ax_meas / a_max_val) ** 2
                                + (ay_meas / a_lat_max) ** 2)      # 1.0 초과 = 마찰원 위반

            timing_log.append({
                'step':          step,
                'sim_time_s':    float(sim_time_s),
                'calc_time_ms':  float(calc_time_ms),
                'mpc_time_ms':   float(mpc_time),
                'deadline_ms':   float(dt * 1000),
                'feasible':      bool(getattr(mpc.optimizer, 'last_solve_success', True)),
                # 실제 차량 위치
                'x':             float(current_location.x),
                'y':             float(current_location.y),
                # reference 위치 (MPC k=0 기준)
                'ref_x':         float(ref_traj[0, 0]),
                'ref_y':         float(ref_traj[1, 0]),
                # 속도
                'speed_kmh':     float(speed * 3.6),
                'ref_vel_kmh':   float(ref_traj[3, 0] * 3.6),          # k=0 (현재속도로 클램프됨)
                'ref_vel_pkl_kmh':  float(lookahead_waypoints[0]['velocity'] * 3.6),  # 현재 지점 pkl 목표
                'ref_vel_ahead_kmh': float(ref_traj[3, -1] * 3.6),     # 호라이즌 끝(1.5s 앞) 목표
                # 제어
                'delta_deg':     float(np.rad2deg(delta_cmd)),
                # 가속도 & friction circle
                'ax_ms2':        float(ax_meas),
                'ay_ms2':        float(ay_meas),
                'fc_usage':      float(fc_usage),
                'Fyf_N':         float(Fyf),
                'ay_max':        float(AY_MAX),
            })

            # ==================== 완주 확인 ====================
            if mpc.is_finished():
                print("Race finished!")
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
                break

            # Spectator (manual_control.py pygame 뷰어로 대체)
            ego_transform = vehicle.get_transform()
            ego_yaw       = np.deg2rad(ego_transform.rotation.yaw)
            camera_x = ego_transform.location.x - 10.0 * np.cos(ego_yaw)
            camera_y = ego_transform.location.y - 10.0 * np.sin(ego_yaw)
            camera_z = ego_transform.location.z + 5.0
            spectator.set_transform(carla.Transform(
                carla.Location(x=camera_x, y=camera_y, z=camera_z),
                carla.Rotation(pitch=-15, yaw=ego_transform.rotation.yaw)
            ))

            # ==================== Logging ====================
            if step % 10 == 0:
                mpc.update_visualization(lookahead_waypoints)

                feasible  = getattr(mpc.optimizer, 'last_solve_success', True)
                fc_warn   = ' ⚠️FC' if fc_usage > 1.0 else ''
                lat_err   = np.sqrt((current_location.x - ref_traj[0,0])**2
                                  + (current_location.y - ref_traj[1,0])**2)
                print(f"[Step {step:4d}] "
                      f"{'✅' if feasible else '❌ MPC FAIL'} | "
                      f"xy=({current_location.x:.1f},{current_location.y:.1f}) "
                      f"ref=({ref_traj[0,0]:.1f},{ref_traj[1,0]:.1f}) "
                      f"err={lat_err:.1f}m | "
                      f"Speed: {speed*3.6:5.1f} km/h | "
                      f"RefVel(pkl): {lookahead_waypoints[0]['velocity']*3.6:5.1f} km/h | "
                      f"RefVel→(1.5s): {ref_traj[3,-1]*3.6:5.1f} km/h | "
                      f"Acc: {accel:+5.2f} m/s² | "
                      f"δ: {np.rad2deg(delta_cmd):+6.1f}° | "
                      f"FC: {fc_usage:.2f}{fc_warn}")

            step += 1

            if step > 5000:
                print("\n⏱️ Timeout")
                break

        print(f"\nFinished after {step} steps")

    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        settings.synchronous_mode   = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)

        if vehicle is not None:
            vehicle.destroy()

        if timing_log:
            calc_ms  = [r['calc_time_ms'] for r in timing_log]
            mpc_ms   = [r['mpc_time_ms']  for r in timing_log]
            deadline = timing_log[0]['deadline_ms']
            miss     = sum(1 for t in calc_ms if t > deadline)
            print(f"\n[Timing Summary]")
            print(f"  Calc time  : mean={np.mean(calc_ms):.1f}ms  max={np.max(calc_ms):.1f}ms  std={np.std(calc_ms):.1f}ms")
            print(f"  MPC solve  : mean={np.mean(mpc_ms):.1f}ms  max={np.max(mpc_ms):.1f}ms")
            print(f"  Deadline ({deadline:.0f}ms) miss: {miss}/{len(timing_log)} ({100*miss/len(timing_log):.1f}%)")
            with open('mpc_timing_log.json', 'w') as f:
                json.dump(timing_log, f)
            print("  Saved → mpc_timing_log.json")

        print("✅ Asynchronous mode restored")
        print("Done!")


if __name__ == '__main__':
    run_town04_racing()
