#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARLA MPC Agent with MORAI-style constraints and resampling
"""

import sys
import math
import time
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from collections import deque
import pickle

try:
    import carla
except ImportError:
    print("CARLA Python API not found!")
    sys.exit(1)


# ============================================================
# Utility functions
# ============================================================

def interpolate_route(points):
    """
    points: (20, 2) local route (ego frame)
    return: (20, 2) 1m arc-length spaced route
    """
    route = np.concatenate((np.zeros_like(points[:1]), points))
    shift = np.roll(route, 1, axis=0)
    shift[0] = shift[1]

    dists = np.linalg.norm(route - shift, axis=1)
    dists = np.cumsum(dists)
    dists += np.arange(0, len(dists)) * 1e-4

    x = np.arange(0, 20, 1)
    interp_points = np.array([
        np.interp(x, dists, route[:, 0]),
        np.interp(x, dists, route[:, 1])
    ]).T

    return interp_points


def load_raceline(filename='town04_raceline_mincurv.pkl'):
    """Load CommonRoad raceline with velocity and curvature"""
    with open(filename, 'rb') as f:
        data = pickle.load(f)

    raceline = data['raceline']
    metadata = data.get('metadata', {})

    print(f"Loaded raceline: {len(raceline)} waypoints")
    print(f"  Method: {metadata.get('method', 'unknown')}")

    # YAW offset correction
    first_wp = raceline[0]
    second_wp = raceline[1]

    dx = second_wp['x'] - first_wp['x']
    dy = second_wp['y'] - first_wp['y']
    actual_yaw = np.arctan2(dy, dx)

    yaw_offset = actual_yaw - first_wp['yaw']
    yaw_offset = np.arctan2(np.sin(yaw_offset), np.cos(yaw_offset))

    print(f"  YAW offset: {np.rad2deg(yaw_offset):.2f}°")

    for wp in raceline:
        wp['yaw_original'] = wp['yaw']
        wp['yaw'] = wp['yaw'] + yaw_offset
        wp['yaw'] = np.arctan2(np.sin(wp['yaw']), np.cos(wp['yaw']))

    velocities = [wp['velocity'] for wp in raceline]
    curvatures = [abs(wp['curvature']) for wp in raceline]

    print(f"  Velocity: {min(velocities):.1f} - {max(velocities):.1f} m/s")
    print(f"  Max |curvature|: {max(curvatures):.4f} (1/m)")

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

        # ==================== MORAI 스타일 제약 ====================
        kappa_from_steer = np.tan(self.max_steer_angle) / self.wheel_base
        self.ay_max   = config.get('ay_max', 10.0)
        self.kappa_max = min(kappa_from_steer, 0.2)
        self.kappa_min = -self.kappa_max

        print(f"  Curvature limits:")
        print(f"    From steering: ±{kappa_from_steer:.4f} (1/m)")
        print(f"    ay_max limit:  {self.ay_max:.1f} m/s²")
        print(f"    Static final:  ±{self.kappa_max:.4f} (1/m)")
        # ==========================================================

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
        x = ca.SX.sym('x', 4)
        u = ca.SX.sym('u', 2)  # [a, κ]

        pos_x, pos_y, theta, v = x[0], x[1], x[2], x[3]
        a, kappa = u[0], u[1]

        # Dynamics (trapezoid integration)
        v_next     = v + self.dt * a
        theta_next = theta + self.dt * kappa * v + (self.dt**2 / 2) * kappa * a

        x_next = ca.vertcat(
            pos_x + (self.dt / 2) * (v * ca.cos(theta) + v_next * ca.cos(theta_next)),
            pos_y + (self.dt / 2) * (v * ca.sin(theta) + v_next * ca.sin(theta_next)),
            theta_next,
            v_next
        )

        self.f = ca.Function('f', [x, u], [x_next])

        # Optimization variables
        N   = self.horizon
        X   = ca.SX.sym('X', 4, N + 1)
        U   = ca.SX.sym('U', 2, N)
        P   = ca.SX.sym('P', 4)
        REF = ca.SX.sym('REF', 4, N + 1)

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

        # Terminal cost
        state_error_final = ca.vertcat(
            X[0, N] - REF[0, N],
            X[1, N] - REF[1, N],
            ca.atan2(ca.sin(X[2, N] - REF[2, N]), ca.cos(X[2, N] - REF[2, N])),
            X[3, N] - REF[3, N]
        )
        cost += ca.mtimes([state_error_final.T, self.Qf, state_error_final])

        # Constraints
        g = []
        g.append(X[:, 0] - P)
        for k in range(N):
            g.append(X[:, k + 1] - self.f(X[:, k], U[:, k]))
        g = ca.vertcat(*g)

        # Decision variables
        Z      = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        params = ca.vertcat(P, ca.reshape(REF, -1, 1))

        nlp  = {'x': Z, 'f': cost, 'g': g, 'p': params}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 150,
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 1e-3,
            'print_time': 0
        }

        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        self.n_eq   = 4 + 4 * N

        # ==================== Bounds templates ====================
        lbx_states, ubx_states = [], []
        for _ in range(N + 1):
            lbx_states.extend([-ca.inf, -ca.inf, -ca.pi, self.v_min])
            ubx_states.extend([ ca.inf,  ca.inf,  ca.pi, self.v_max])

        lbx_controls, ubx_controls = [], []
        for _ in range(N):
            lbx_controls.extend([self.a_min, self.kappa_min])
            ubx_controls.extend([self.a_max, self.kappa_max])

        self.lbx_template = lbx_states + lbx_controls
        self.ubx_template = ubx_states + ubx_controls
        self.lbg = [0.0] * self.n_eq
        self.ubg = [0.0] * self.n_eq
        # ==========================================================

    def solve(self, current_state, ref_traj):
        """
        Solve MPC with dynamic curvature constraints.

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
            kappa_dynamic_max = self.ay_max / (v_k ** 2)
            kappa_max_k = min(kappa_dynamic_max, self.kappa_max)
            kappa_min_k = max(-kappa_dynamic_max, self.kappa_min)

            idx = n_states + k * 2 + 1
            lbx[idx] = kappa_min_k
            ubx[idx] = kappa_max_k
        # =======================================================

        X0 = ref_traj.copy()
        X0[:, 0] = current_state
        U0 = np.zeros((2, N))

        x0      = np.concatenate((X0.reshape(-1, order='F'), U0.reshape(-1, order='F')))
        lam_x0  = np.zeros(len(lbx))
        lam_g0  = np.zeros(self.n_eq)
        p_val   = np.concatenate((current_state, ref_traj.reshape(-1, order='F')))

        try:
            sol = self.solver(
                x0=x0, lam_x0=lam_x0, lam_g0=lam_g0,
                lbx=lbx, ubx=ubx,
                lbg=self.lbg, ubg=self.ubg,
                p=p_val
            )

            Z             = sol['x'].full().flatten()
            n_states_total = 4 * (N + 1)
            X_opt = Z[:n_states_total].reshape((4, N + 1), order='F')
            U_opt = Z[n_states_total:].reshape((2, N), order='F')

            self.prev_solution = {
                'X': X_opt, 'U': U_opt,
                'lam_x': sol['lam_x'].full().flatten(),
                'lam_g': sol['lam_g'].full().flatten()
            }
            self.optimal_trajectory = (X_opt[0, :], X_opt[1, :])

            return float(U_opt[0, 0]), float(U_opt[1, 0]), True

        except Exception as e:
            print(f"❌ MPC failed: {e}")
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
        self.lap_threshold    = int(self.path_length * 0.9)

        # Vectorized XY array for fast distance computation
        self._raceline_xy = np.array([[wp['x'], wp['y']] for wp in raceline])

    def get_lookahead_waypoints(self, current_location, current_heading=None, lookahead=25):
        """Extract lookahead waypoints from raceline (MORAI style)"""
        ego_x = current_location.x
        ego_y = current_location.y

        # ==================== Vectorized distance 계산 ====================
        distances   = np.sqrt((self._raceline_xy[:, 0] - ego_x)**2 +
                              (self._raceline_xy[:, 1] - ego_y)**2)
        raw_closest = int(np.argmin(distances))
        # ================================================================

        # ==================== Forward search window ====================
        start_idx  = max(self.last_waypoint_idx, raw_closest - 5)
        end_idx    = min(len(self.raceline), start_idx + 30)
        candidates = list(range(start_idx, end_idx))

        if current_heading is not None:
            forward = [
                i for i in candidates
                if (self._raceline_xy[i, 0] - ego_x) * np.cos(current_heading) +
                   (self._raceline_xy[i, 1] - ego_y) * np.sin(current_heading) > 0
            ]
            if forward:
                candidates = forward

        closest_idx = min(candidates, key=lambda i: distances[i])
        # ==============================================================

        self.last_waypoint_idx = closest_idx

        lookahead_wps = []
        for i in range(lookahead):
            idx = (closest_idx + i) % len(self.raceline)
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
        self.kappa_min       = self.optimizer.kappa_min
        self.kappa_max       = self.optimizer.kappa_max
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

    def get_reference_trajectory(self, lookahead_wps, current_velocity):
        """
        MORAI 스타일 시간 기반 resampling

        Args:
            lookahead_wps: list of waypoint dicts
            current_velocity: current vehicle speed (m/s)

        Returns:
            ref_traj: (4, N+1) array
        """
        N  = self.horizon
        dt = self.dt
        ds = self.raceline_ds

        ref_traj    = np.zeros((4, N + 1))
        v_effective = max(current_velocity, 10.0)

        for k in range(N + 1):
            t_k    = k * dt
            s_k    = t_k * v_effective
            wp_idx = int(s_k / ds)
            wp_idx = min(wp_idx, len(lookahead_wps) - 1)

            wp = lookahead_wps[wp_idx]
            ref_traj[0, k] = wp['x']
            ref_traj[1, k] = wp['y']
            ref_traj[2, k] = wp['yaw']

            # ==================== 곡률 기반 안전 속도 ====================
            kappa = abs(wp['curvature'])
            if kappa > 1e-4:
                v_safe = np.sqrt(self.ay_max / kappa) * 0.7
                ref_traj[3, k] = min(wp['velocity'] * self.velocity_scale, v_safe)
            else:
                ref_traj[3, k] = wp['velocity'] * self.velocity_scale
            # ===========================================================

        # ==================== 전방 감속 전파 ====================
        for k in range(N - 1, -1, -1):
            ref_traj[3, k] = min(ref_traj[3, k], ref_traj[3, k + 1] + self.a_max * dt)
        # ======================================================

        return ref_traj

    # ----------------------------------------------------------
    # Control step
    # ----------------------------------------------------------

    def step(self, waypoints):
        """Execute one control step"""
        current_state = self.get_state()
        ref_traj      = self.get_reference_trajectory(waypoints, current_state[3])

        acceleration, kappa_fb, success = self.optimizer.solve(current_state, ref_traj)

        self.visualizer.record(current_state[0], current_state[1])

        control = carla.VehicleControl()

        if success:
            kappa_ff  = waypoints[0]['curvature']
            kappa_cmd = kappa_fb
            kappa_cmd = np.clip(kappa_cmd, self.kappa_min, self.kappa_max)

            steering_angle = np.arctan(kappa_cmd * self.wheel_base)
            steering_angle = np.clip(steering_angle, -self.max_steer_angle, self.max_steer_angle)
            control.steer  = float(steering_angle / self.max_steer_angle)

            if acceleration > 0:
                control.throttle = float(np.clip(acceleration / self.a_max, 0.0, 1.0))
                control.brake    = 0.0
            else:
                control.throttle = 0.0
                control.brake    = float(np.clip(-acceleration / abs(self.a_min), 0.0, 1.0))

            return control, acceleration, kappa_fb, kappa_ff, kappa_cmd, ref_traj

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

    def solve(self, current_state, ref_traj):
        return self.optimizer.solve(current_state, ref_traj)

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
    world = client.load_world('Town04', carla.MapLayer.NONE)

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
    raceline, metadata = load_raceline('routes/town04_raceline_mincurv13_1.pkl')

    # ==================== Spawn vehicle ====================
    blueprint_library = world.get_blueprint_library()
    # vehicle_bp        = blueprint_library.filter('vehicle.tesla.model3')[0]
    vehicle_bp        = blueprint_library.filter('vehicle.audi.tt')[0]
    
    first_wp  = raceline[0]
    map_obj   = world.get_map()
    test_loc  = carla.Location(x=first_wp['x'], y=first_wp['y'], z=0.0)
    road_wp   = map_obj.get_waypoint(test_loc, project_to_road=True)
    spawn_z   = road_wp.transform.location.z + 1.0 if road_wp else 1.0

    spawn_transform = carla.Transform(
        carla.Location(x=first_wp['x'], y=first_wp['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(first_wp['yaw']))
    )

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
        'wheelbase':       2.875,
        'max_steer_angle': 1.22,
        'horizon':         15,
        'dt':              0.1,
        'Q':               [0.07, 0.07, 5.0, 0.04],
        'R':               [0.04, 500.0],
        'Qf':              [0.1,  0.1,  5.0, 0.04],
        'a_min':           -8.0,
        'a_max':            8.0,
        'ay_max':          15.0,
        'v_min':            0.0,
        'v_max':           50.0,
        'discount_rate':    0.95,
        'velocity_scale':   0.8,
        'raceline_ds':      2.0,
        'target_laps':      1,
    }

    mpc      = MPCRaceController(vehicle, raceline, config=mpc_config)
    lookahead = 50

    dt        = 0.05  # 20 Hz
    last_tick = time.time()
    step      = 0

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

            # ==================== Get vehicle state ====================
            current_location  = vehicle.get_location()
            current_transform = vehicle.get_transform()
            current_heading   = np.deg2rad(current_transform.rotation.yaw)

            if mpc.is_finished():
                print(f"\n🏁 Race finished! {mpc.tracker.lap_count} lap(s) completed")
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
                break

            # ==================== MPC step ====================
            mpc_start = time.perf_counter()

            lookahead_waypoints, closest_idx = mpc.get_lookahead_waypoints(
                current_location,
                current_heading=current_heading,
                lookahead=lookahead
            )

            control, accel, kappa_fb, kappa_ff, kappa_cmd, ref_traj = mpc.step(lookahead_waypoints)

            mpc_end  = time.perf_counter()
            mpc_time = (mpc_end - mpc_start) * 1000
            mpc_times.append(mpc_time)

            vehicle.apply_control(control)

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

                print(f"[Step {step:4d}] "
                      f"Speed: {speed*3.6:5.1f} km/h | "
                      f"Progress: {100*closest_idx/len(raceline):5.1f}% | "
                      f"Acc: {accel:+5.2f} m/s² | "
                      f"κ_cmd: {kappa_cmd:+6.3f} | "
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

        print("✅ Asynchronous mode restored")
        print("Done!")


if __name__ == '__main__':
    run_town04_racing()
