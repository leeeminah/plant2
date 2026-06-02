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


def load_raceline(filename='town04_raceline_mincurv.pkl',
                  ay_max=12.0, v_max=40.0, v_min=2.0,
                  a_max=8.0, safety=0.85, curv_half=3):
    """
    x, y만 사용해 heading / curvature / velocity를 MORAI 방식으로 재계산.

    Args:
        ay_max:    최대 횡가속도 (m/s²) — 코너 속도 상한
        v_max:     최대 속도 (m/s)
        v_min:     최소 속도 (m/s)
        a_max:     최대 가속도 (m/s²) — backward smoothing용
        safety:    곡률 기반 속도의 safety factor
        curv_half: 곡률 계산 window 반경 (±curv_half 포인트)
    """
    with open(filename, 'rb') as f:
        data = pickle.load(f)

    raw = data['raceline']
    metadata = data.get('metadata', {})
    print(f"Loaded {len(raw)} waypoints from {filename}")

    # ── 1. x, y 추출 ──
    path_x = np.array([wp['x'] for wp in raw])
    path_y = np.array([wp['y'] for wp in raw])
    n = len(path_x)

    # ── 2. arc length 계산 ──
    dx = np.diff(path_x)
    dy = np.diff(path_y)
    ds = np.sqrt(dx**2 + dy**2)
    s  = np.concatenate([[0.0], np.cumsum(ds)])
    total_length = float(s[-1])

    # ── 3. heading: 연속 점의 arctan2 ──
    heading = np.zeros(n)
    for i in range(n):
        i_next = (i + 1) % n
        heading[i] = np.arctan2(path_y[i_next] - path_y[i],
                                path_x[i_next] - path_x[i])

    # ── 4. curvature: ±curv_half 포인트 (MORAI 방식) ──
    curvature = np.zeros(n)
    for i in range(n):
        i_prev = (i - curv_half) % n
        i_next = (i + curv_half) % n
        dtheta = np.arctan2(np.sin(heading[i_next] - heading[i_prev]),
                            np.cos(heading[i_next] - heading[i_prev]))
        dist = np.sqrt((path_x[i_next] - path_x[i_prev])**2 +
                       (path_y[i_next] - path_y[i_prev])**2)
        curvature[i] = dtheta / dist if dist > 1e-6 else 0.0

    # ── 5. 곡률 기반 속도 프로파일 ──
    wp_vel = np.zeros(n)
    for i in range(n):
        kappa = max(abs(curvature[i]), 1e-4)
        v_curve = np.sqrt(ay_max / kappa) * safety
        wp_vel[i] = float(np.clip(v_curve, v_min, v_max))

    # ── 6. backward smoothing: 감속 전파 ──
    for i in range(n - 2, -1, -1):
        ds_i = max(s[i + 1] - s[i], 0.01)
        dt_i = ds_i / max(wp_vel[i + 1], 1.0)
        wp_vel[i] = min(wp_vel[i], wp_vel[i + 1] + a_max * dt_i)

    # ── 7. raceline dict 조립 ──
    raceline = []
    for i in range(n):
        raceline.append({
            'x':         float(path_x[i]),
            'y':         float(path_y[i]),
            'yaw':       float(heading[i]),
            'curvature': float(curvature[i]),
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
            cost += 1.0  * accel_rate ** 2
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
        # 위반량만큼 quadratic penalty → 인피저블 없음
        # e_lat = -sin(ψ_cl)·(x − x_cl) + cos(ψ_cl)·(y − y_cl)
        for k in range(1, N + 1):
            e_lat = (
                -ca.sin(CL[2, k]) * (X[0, k] - CL[0, k])
                + ca.cos(CL[2, k]) * (X[1, k] - CL[1, k])
            )
            violation = ca.fmax(ca.fabs(e_lat) - self.lateral_limit, 0.0)
            cost += self.lateral_penalty * violation ** 2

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

        ==================== MORAI 스타일 2중 제약 ====================
        1. Static: Wheelbase + max_steer (template에 적용됨)
        2. Dynamic: ay_max / v² (속도 기반, 매 solve마다)
        ==============================================================
        """
        N = self.horizon

        # ==================== Dynamic bounds ====================
        lbx = self.lbx_template.copy()
        ubx = self.ubx_template.copy()

        n_states = 4 * (N + 1)
        for k in range(N):
            v_k = max(ref_traj[3, k], 5.0)
            delta_dynamic_max = np.arctan(self.ay_max * self.wheel_base / (v_k ** 2))
            delta_max_k = min(delta_dynamic_max, self.delta_max)
            idx = n_states + k * 2 + 1
            lbx[idx] = -delta_max_k
            ubx[idx] =  delta_max_k
            if k == 0:
                self.last_delta_max_deg = np.rad2deg(delta_max_k)
        # =======================================================

        # Shifted warm start: 이전 해를 한 스텝 밀어서 초기값으로 사용
        if self.prev_solution is not None:
            X_prev = self.prev_solution['X']
            U_prev = self.prev_solution['U']
            X0 = np.hstack([X_prev[:, 1:], X_prev[:, -1:]])
            U0 = np.hstack([U_prev[:, 1:], U_prev[:, -1:]])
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
            if self.prev_solution is not None:
                sol = self.solver(
                    x0=x0,
                    lam_x0=self.prev_solution['lam_x'],
                    lam_g0=self.prev_solution['lam_g'],
                    lbx=lbx, ubx=ubx,
                    lbg=self.lbg, ubg=self.ubg,
                    p=p_val
                )
            else:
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
        MORAI 스타일: arc length 기반 + 전방 preview 곡률 + heading unwrap + v_floor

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

        # ── 2. 전방 PREVIEW개 WP 중 최대 곡률로 속도 프로파일 계산 ──
        PREVIEW = 5
        SAFETY  = 1.0
        wp_vel  = np.zeros(n_wps)
        for i in range(n_wps):
            preview_end = min(i + PREVIEW, n_wps)
            kappa = max(abs(lookahead_wps[j]['curvature']) for j in range(i, preview_end))
            kappa = max(kappa, 1e-4)
            v_curve = np.sqrt(self.ay_max / kappa) * SAFETY
            v_ref   = lookahead_wps[i]['velocity'] * self.velocity_scale
            wp_vel[i] = np.clip(min(v_curve, v_ref), self.optimizer.v_min, self.optimizer.v_max)

        # ── 3. backward smoothing: 감속 전파 ──
        for i in range(n_wps - 2, -1, -1):
            ds_i = max(s_cumul[i + 1] - s_cumul[i], 0.01)
            dt_i = ds_i / max(wp_vel[i + 1], 1.0)
            wp_vel[i] = min(wp_vel[i], wp_vel[i + 1] + self.a_max * 0.5 * dt_i)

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

        # ── 5. v_floor: 너무 낮은 속도 방지 ──
        v_floor = max(current_velocity * 0.5, 2.0)
        for k in range(N + 1):
            ref_traj[3, k] = max(ref_traj[3, k], v_floor)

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

        if success:
            kappa_ff  = waypoints[0]['curvature']   # 레이스라인 참고용 (로깅)
            delta_cmd = np.clip(delta_fb, self.delta_min, self.delta_max)
            control.steer = float(delta_cmd / self.max_steer_angle)  # 직접 정규화

            if acceleration > 0:
                control.throttle = float(np.clip(acceleration / self.a_max, 0.0, 1.0))
                control.brake    = 0.0
            else:
                control.throttle = 0.0
                brake_linear     = np.clip(-acceleration / abs(self.a_min), 0.0, 1.0)
                control.brake    = float(brake_linear ** 0.5)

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
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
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
    settings.fixed_delta_seconds = 0.05  # 20 Hz
    world.apply_settings(settings)
    print("✅ Synchronous mode enabled (20 Hz)")

    # ✅ Profiling 변수
    mpc_times    = []
    control_times = []
    total_times  = []

    # ==================== Load raceline ====================
    raceline, metadata = load_raceline(
        'routes/track01_centerline_mincurv8.pkl',
        ay_max=30.0,   # 12.0 → 30.0: 직선 구간 속도 상한 해제 (κ=0.0078 → √(30/0.0078)×0.85≈52 m/s)
        v_max=55.0,    # 40.0 → 55.0: ~200 km/h 상한
    )

    # ==================== Spawn vehicle ====================
    blueprint_library = world.get_blueprint_library()
    vehicle_bp        = blueprint_library.filter('vehicle.tesla.model3')[0]

    # Track01 스폰 포인트 [0]: x=-301.3, y=73.9, z=7.1, yaw=-90.1 (직선 구간)
    spawn_points = world.get_map().get_spawn_points()
    spawn_transform = spawn_points[0]
    spawn_transform.rotation.yaw += 180.0

    vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
    if vehicle is None:
        print("❌ Failed to spawn vehicle!")
        settings.synchronous_mode = False
        world.apply_settings(settings)
        return

    print("✅ Vehicle spawned")

    spectator = world.get_spectator()

    # ==================== MPC Config ====================
    mpc_config = {
        'wheelbase':       3.0,    # Tesla Model 3 (CARLA physics 실측: FL→RL 300.5cm)
        'max_steer_angle': 1.22,   # CARLA steer=1.0 → ~70°
        'horizon':         15,
        'dt':              0.1,
        'Q':               [0.2, 0.2, 5.0, 0.5],   # θ: 3→5, v: 0.04→0.5 (고속 속도추적 강화)
        'R':               [0.04, 13.0],
        'Qf':              [0.5,  0.5,  5.0, 0.5],
        'a_min':           -8.0,
        'a_max':            8.0,
        'ay_max':          34.0,   # 15→25: δ_max 확대 (80km/h: 5.2°→8.7°, 60km/h: 9.2°→15.1°)
        'v_min':            0.0,
        'v_max':           50.0,
        'discount_rate':    0.98,              # 0.95→0.98: 미래 중시, 코너 미리 계획
        'velocity_scale':   1.0,
        'raceline_ds':      2.0,
        'target_laps':      1,
        'lateral_limit':    6.0,
        'lateral_penalty':  1500.0,            # 500→1500: 고속 트랙 이탈 억제
        'centerline_file':  'routes/track01_centerline.pkl',
        'mass':             1845.0,  # Tesla Model 3 kg
    }

    mpc      = MPCRaceController(vehicle, raceline, config=mpc_config)
    lookahead = 50   # 50→120: 240m 참조, 고속 감속 거리 충분히 커버

    dt        = 0.05  # 20 Hz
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
            # 횡방향 가속도: 차체 좌표계 (heading 기준 법선 방향)
            ay_meas  = (-np.sin(current_heading) * accel_vec.x
                        + np.cos(current_heading) * accel_vec.y)

            timing_log.append({
                'step':          step,
                'sim_time_s':    float(sim_time_s),
                'calc_time_ms':  float(calc_time_ms),
                'mpc_time_ms':   float(mpc_time),
                'deadline_ms':   float(dt * 1000),
                'feasible':      bool(getattr(mpc.optimizer, 'last_solve_success', True)),
                'speed_kmh':     float(speed * 3.6),
                'ref_vel_kmh':   float(ref_traj[3, 0] * 3.6),
                'delta_deg':     float(np.rad2deg(delta_cmd)),
                'ay_ms2':        float(ay_meas),
                'Fyf_N':         float(Fyf),
                'ay_max':        float(AY_MAX),
            })

            # ==================== 완주 확인 ====================
            if mpc.is_finished():
                print("Race finished!")
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
                break

            # ==================== Spectator update ====================
            ego_transform = vehicle.get_transform()
            ego_yaw       = np.deg2rad(ego_transform.rotation.yaw)

            camera_x = ego_transform.location.x - 10.0 * np.cos(ego_yaw)
            camera_y = ego_transform.location.y - 10.0 * np.sin(ego_yaw)
            camera_z = ego_transform.location.z + 5.0

            spectator_transform = carla.Transform(
                carla.Location(x=camera_x, y=camera_y, z=camera_z),
                carla.Rotation(pitch=-15, yaw=ego_transform.rotation.yaw)
            )
            spectator.set_transform(spectator_transform)

            # ==================== Logging ====================
            if step % 10 == 0:
                mpc.update_visualization(lookahead_waypoints)

                velocity = vehicle.get_velocity()
                speed    = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)

                delta_max_deg = getattr(mpc.optimizer, 'last_delta_max_deg', float('nan'))
                print(f"[Step {step:4d}] "
                      f"Speed: {speed*3.6:5.1f} km/h | "
                      f"Progress: {100*mpc.tracker.total_traveled/len(raceline):5.1f}% | "
                      f"Acc: {accel:+5.2f} m/s² | "
                      f"δ_cmd: {np.rad2deg(delta_cmd):+6.1f}° | "
                      f"δ_max: {delta_max_deg:5.1f}° | "
                      f"Steer: {control.steer:+5.2f}")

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
