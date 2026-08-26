#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARLA MPC Agent with MORAI-style constraints and resampling
"""

import os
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
from frenet_mpc_corner import FrenetMPCOptimizer, FrenetTransform   # 4-corner 바운더리 버전

try:
    import carla
except ImportError:
    print("CARLA Python API not found!")
    sys.exit(1)


def load_raceline(filename='routes/track01_centerline_mincurv8.pkl',
                  v_max=50.0, v_min=2.0, a_max=8.0, smooth_vel=True):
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

    # ── 3. velocity 클리핑 + backward smoothing (smooth_vel=False면 raw PKL 그대로) ──
    wp_vel = np.array([float(np.clip(wp['velocity'], v_min, v_max)) for wp in raw])
    if smooth_vel:
        for i in range(n - 2, -1, -1):
            ds_i = max(s[i + 1] - s[i], 0.01)
            dt_i = ds_i / max(wp_vel[i + 1], 1.0)
            wp_vel[i] = min(wp_vel[i], wp_vel[i + 1] + a_max * dt_i)
    else:
        print("  ⚠️  vref backward smoothing OFF → raw PKL velocity 그대로 사용")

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

        if self.total_traveled >= n:          # 100% = 스폰까지 완주 (학생 tracker와 동일. 옛 0.99는 ~30m 일찍 끊김)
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

    def __init__(self, boundary_pkl=None):
        self.trajectory_history = deque(maxlen=1000)
        self.boundary_pkl = boundary_pkl
        self._setup()

    def _setup(self):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(12, 10))

        # ── 트랙 바운더리 (좌/우 벽) 정적 표시 ──
        if self.boundary_pkl:
            try:
                b = pickle.load(open(self.boundary_pkl, 'rb'))
                left = np.asarray(b['left'], float); right = np.asarray(b['right'], float)
                self.ax.plot(left[:, 0],  left[:, 1],  'k-', lw=1.5, label='Track boundary', zorder=1)
                self.ax.plot(right[:, 0], right[:, 1], 'k-', lw=1.5, zorder=1)
                print(f"  [Viz] 트랙 바운더리 로드: 좌 {len(left)}점, 우 {len(right)}점")
            except Exception as e:
                print(f"  [Viz] 바운더리 로드 실패({e})")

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
    """Frenet 오차동역학 NMPC 기반 레이싱 컨트롤러 (RacelineTracker/RaceVisualizer 조율)"""

    def __init__(self, vehicle, raceline=None, config=None):
        self.vehicle = vehicle
        if config is None:
            config = {}

        self.tracker    = RacelineTracker(raceline, config)
        self.visualizer = RaceVisualizer(config.get('boundary_pkl'))
        self.raceline   = raceline

        # ── Frenet 오차동역학 NMPC (Phase B1) ──
        fcfg = dict(config)
        fcfg['delta_max'] = config.get('max_steer_angle', np.deg2rad(70.0))
        self.frenet_mpc = FrenetMPCOptimizer(fcfg, raceline)
        self.frenet_tf  = FrenetTransform(raceline)
        self.last_frenet   = np.zeros(4)   # [s, e1, e2, v]  (로깅용)
        self.last_solve_ms = 0.0
        self.last_solve_ok = True

        # 자주 쓰는 파라미터 (config에서 직접)
        self.wheel_base      = config.get('wheelbase', 2.6324)
        self.max_steer_angle = config.get('max_steer_angle', 1.22)
        self.delta_max       = self.max_steer_angle
        self.delta_min       = -self.delta_max
        self.a_min           = config.get('a_min', -22.0)
        self.a_max           = config.get('a_max', 13.0)
        self.horizon         = config.get('horizon', 15)
        self.dt              = config.get('dt', 0.1)
        self.ay_max          = config.get('ay_max', 20.6)
        self.v_max           = config.get('v_max', 60.0)
        # 브레이크 shaping 지수: brake = (|명령감속|/|a_min|)^p
        self.brake_power     = config.get('brake_power', 1.0)
        self.prev_delta_cmd  = 0.0   # 조향 변화율 제한용

        print("★ Frenet error-dynamics MPC initialized")
        print(f"  N={self.horizon}, dt={self.dt}s, v_max={self.v_max*3.6:.0f}km/h, "
              f"ay_max={self.ay_max}, a∈[{self.a_min},{self.a_max}]")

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
    # Frenet 제어 스텝
    # ----------------------------------------------------------

    def step(self, waypoints):
        st = self.get_state()                         # [x, y, θ, v]
        t0 = time.perf_counter()
        fren, idx = self.frenet_tf.transform(st[0], st[1], st[2], st[3])   # [s,e1,e2,v]
        a, delta, predX, ok = self.frenet_mpc.solve(fren)
        self.last_solve_ms = (time.perf_counter() - t0) * 1000.0
        self.last_frenet   = fren
        self.last_solve_ok = ok
        self.visualizer.record(st[0], st[1])

        control = carla.VehicleControl(); control.manual_gear_shift = False
        if not ok:
            # infeasible fallback: 가속 금지(감속만 허용) + 이전 조향 유지 경향
            a = min(a, 0.0)

        # 조향 변화율 제한 (기존과 동일 로직)
        # delta_cmd = np.clip(delta, self.delta_min, self.delta_max)
        # v_ratio = np.clip(st[3] / self.frenet_mpc.v_max, 0.0, 1.0)
        # max_delta_step = self.delta_max * (0.05 + 0.15 * v_ratio)
        # delta_cmd = np.clip(delta_cmd, self.prev_delta_cmd - max_delta_step,
        #                     self.prev_delta_cmd + max_delta_step)
        delta_cmd = delta
        self.prev_delta_cmd = delta_cmd
        control.steer = float(delta_cmd / self.max_steer_angle)
        if a > 0:
            control.throttle = float(np.clip(a / self.a_max, 0.0, 1.0)); control.brake = 0.0
        else:
            control.throttle = 0.0
            control.brake = float(np.clip(-a / abs(self.a_min), 0.0, 1.0) ** self.brake_power)

        # 로깅 호환용 ref_traj (4,N+1): row0/1 = 최근접 ref x,y, row3 = v_ref
        N = self.frenet_mpc.N
        ref_traj = np.zeros((4, N + 1))
        ref_traj[0, 0] = self.raceline[idx]['x']
        ref_traj[1, 0] = self.raceline[idx]['y']
        ref_traj[3, 0] = float(self.frenet_mpc.vref_of_s(fren[0] % self.frenet_mpc.L_track))
        ref_traj[3, -1] = float(self.frenet_mpc.vref_of_s(predX[0, -1] % self.frenet_mpc.L_track))
        # 예측 궤적(Frenet)을 글로벌 xy로 변환 → 시각화 MPC Path
        #   global = ref(s) + e1·좌법선,  좌법선=(−sinψ_ref, cosψ_ref)
        rs, rx, ry, ryaw = (self.frenet_tf.rs, self.frenet_tf.rx,
                            self.frenet_tf.ry, self.frenet_tf.ryaw)
        Lt = self.frenet_tf.L_track; nrl = len(rs)
        px, py = [], []
        for k in range(predX.shape[1]):
            j = min(int(np.searchsorted(rs, predX[0, k] % Lt)), nrl - 1)
            e1k = predX[1, k]
            px.append(rx[j] - e1k * np.sin(ryaw[j]))
            py.append(ry[j] + e1k * np.cos(ryaw[j]))
            ref_traj[3, k] = float(self.frenet_mpc.vref_of_s(predX[0, k] % self.frenet_mpc.L_track))
        self.pred_xy = (px, py)

        kappa_ff = waypoints[0]['curvature'] if waypoints else 0.0
        return control, a, delta, kappa_ff, delta_cmd, ref_traj

    # ----------------------------------------------------------
    # Delegation helpers
    # ----------------------------------------------------------

    def get_lookahead_waypoints(self, current_location, current_heading=None, lookahead=25):
        return self.tracker.get_lookahead_waypoints(current_location, current_heading, lookahead)

    def is_finished(self):
        return self.tracker.is_finished()

    def update_visualization(self, waypoints=None):
        current_state = self.get_state()
        self.visualizer.update(current_state, getattr(self, 'pred_xy', None), waypoints)

# ============================================================
# run_town04_racing  —  CARLA 메인 루프
# ============================================================

def run_town04_racing(raceline_override=None, config_override=None):
    """Main racing function with smooth synchronous mode.
    raceline_override/config_override: 주면 내부 로드/config 대신 사용 (centerline 실험용)."""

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
    if raceline_override is not None:
        raceline, metadata = raceline_override, {}
    else:
        raceline, metadata = load_raceline(
            'routes/track01_centerline_mincurv_0814.pkl',   # 2026-08-14 ggv ax20.6/ay17.5 (MPC-consistent)
            v_max=70.0,   # 실측 최고속(53 m/s) 이상으로 여유 마진 → 풀 가속 유지 (collect과 일치)
            smooth_vel=os.environ.get('SMOOTH', '0') != '0',   # 기본 OFF (raw PKL). SMOOTH=1로 재활성
        )

    # ==================== Spawn vehicle ====================
    blueprint_library = world.get_blueprint_library()
    vehicle_bp        = blueprint_library.filter('vehicle.amg_racecar.amg_racecar')[0]
    vehicle_bp.set_attribute('role_name', 'hero')  # manual_control.py 뷰어 연동

    # raceline 기반 스폰 (하늘에서 떨어지는 문제 방지)
    # get_map()은 OpenDRIVE 파싱 실패로 죽을 수 있음 → 실패 시 넉넉한 높이로 스폰 후 착지 대기.
    # 주행은 pkl 레이스라인만 쓰므로 get_map 없어도 됨.
    # 이전과 같은 물리 위치(트랙 메인 직선)에 스폰 — raceline 시작 인덱스가 바뀌어도
    # 항상 이 지점 근처에 스폰되도록 최근접 인덱스를 찾음.
    SPAWN_XY = (-300.5, 73.6)   # 옛 spawn 위치 (mincurv7/8의 0.5*len 지점)
    _rxy = np.array([[w['x'], w['y']] for w in raceline])
    spawn_idx = int(np.argmin(np.hypot(_rxy[:, 0] - SPAWN_XY[0],
                                       _rxy[:, 1] - SPAWN_XY[1])))
    wp0 = raceline[spawn_idx]
    print(f"🏁 spawn_idx={spawn_idx} 좌표=({wp0['x']:.1f},{wp0['y']:.1f}) (스폰 위치))")
    # 실제 지면 높이를 raycast로 탐지 (get_map은 Track01 OpenDRIVE 파싱 실패로 못 씀).
    # Track01은 고저차가 있어 고정 z=1.0은 허공/지하 스폰을 유발함.
    spawn_z = None
    try:
        top = carla.Location(x=wp0['x'], y=wp0['y'], z=300.0)
        bot = carla.Location(x=wp0['x'], y=wp0['y'], z=-300.0)
        hits = world.cast_ray(top, bot)
        ground = [h.location.z for h in hits if h.location.z < 250.0]
        if ground:
            spawn_z = max(ground) + 0.5   # 최상단 표면 + 여유
            print(f"🛬 raycast 지면 z={max(ground):.2f}m → spawn_z={spawn_z:.2f}m")
    except Exception as e:
        print(f"⚠️ raycast 실패: {e}")
    if spawn_z is None:
        spawn_z = 1.0   # 폴백(착지 대기)
        print(f"⚠️ 지면 탐지 실패 → spawn_z={spawn_z}m 폴백")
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
    mpc_config = config_override if config_override is not None else {
        # ── 차량 (CARLA physics_control 실측) ──
        'wheelbase':       2.6324,
        'max_steer_angle': 1.22,     # δ_max 70°
        # ── MPC ──
        'horizon':         20,
        'dt':              0.1,
        'warm_start':      os.environ.get('WARM_START', '1') != '0',   # WARM_START=0 → cold z0(primal)
        'warm_init_point': os.environ.get('WARM_INITPOINT', os.environ.get('WARM_START', '1')) != '0',  # =0 → IPOPT init_point no (z0는 warm 유지). 기본은 WARM_START 따름
        'v_min':            0.0,
        'v_max':           60.0,     # 실측 top speed 60.3 m/s (217 km/h)
        'a_min':          -20.6,     # GGV ax_max 정합 (실측 제동 -25.5
        'a_max':           13.0,     # 실측 가속 (고속 감소 → 보수)
        'ay_max':          float(os.environ.get('AY_MAX', '20.6')),   # A1 δ깔때기 한계. AY_MAX=1e6 → funnel 무력화(제약없음 비교)
        'friction_ellipse': os.environ.get('ELLIPSE', '0') != '0',   # ELLIPSE=1 → ax-ay 마찰원 결합제약
        'ax_fric':         20.6,     # 마찰원 반경(대칭). (a/20.6)²+(ay/20.6)²≤1
        # ── 트랙 바운더리 (boundary_only.pkl, 대칭 등폭) ──
        'd_left':           5.7,
        'd_right':          5.7,
        'margin':           0.0,     # 차폭/2 + 여유
        'boundary_pkl':     'routes/track01_boundary_only.pkl',  # s-종속 d_left/d_right
        'boundary_mode':    os.environ.get('BOUNDARY', 'hard'),  # 'hard'|'off' — BOUNDARY=off=트랙제약없음(이탈 관찰)
        # ── 4-corner 바운더리 (차량 사각형 각 코너를 트랙 안에, 방향 e2 반영) ──
        'corner_boundary':  os.environ.get('CORNER', '1') != '0',  # CORNER=0 → 기존 center+margin
        'car_half_length':  2.2675,  # AMG racecar 실측 half-extent (전장 4.535m) — get_amg_extent.py
        'car_half_width':   1.0309,  # 실측 (전폭 2.062m)
        'corner_buffer':    0.0,     # 0=풀트랙(벽 딱 붙는 것 허용) — k=0 스킵과 함께 infeasible↓
        'skip_k0_boundary': os.environ.get('SKIPK0', '1') != '0',  # SKIPK0=0 → k=0(step0) 제약 포함(infeasible 비교용)
        'vref_margin':      1.0,     # GGV(ay_max=17)가 v_ref 제어 → frenet 캡은 no-op 안전망
        'vref_scale':       0.98,    # v_ref 스케일 (검증본=0.95; 1.0은 코너 진입과속→FC>1 크래시). smoothing OFF면 특히 필요
        # ── 비용 가중 ──
        'q_e1':            25.0,    # 횡오차 (q_v와 스케일 맞춰야 저속 heading 안정)
        'q_e2':            10.0,    # heading오차 (1이면 q_v=3에 압도돼 δ 발산)
        'q_v':              0.1,     # 속도추 종 (코너 전 제동)
        'rd_a':             0.1,    # Δa 변화율 페널티 (가속 뱅뱅 억제 — 학습 라벨 평활화)
        'r_delta':          20.0,   # δ 크기 페널티 (저속 과조향 방지)
        'rd_delta':         2000.0,   # Δδ 변화율 페널티 (저속 급조향 차단 — 0이면 δ 폭발)
        # ── 기타 ──
        'target_laps':      1,   # 5랩 (랩타임 통계용; is_finished()가 lap_count≥이 값이면 brake+break)
    }

    mpc      = MPCRaceController(vehicle, raceline, config=mpc_config)
    lookahead = 50   # 50→120: 240m 참조, 고속 감속 거리 충분히 커버

    # ── tracker prime: 스폰이 mid-track(idx≈394, 26%)이라 last_waypoint_idx를 실제 위치로 초기화 ──
    #    안 하면 첫 forward_diff=(spawn_idx−0)=394가 total_traveled에 튀어 lap이 73%서 조기종료됨.
    _loc  = vehicle.get_transform().location
    _dist = np.hypot(mpc.tracker._raceline_xy[:, 0] - _loc.x,
                     mpc.tracker._raceline_xy[:, 1] - _loc.y)
    mpc.tracker.last_waypoint_idx = int(np.argmin(_dist))
    mpc.tracker.total_traveled    = 0
    mpc.tracker.lap_count         = 0
    print(f"🎯 tracker prime → waypoint {mpc.tracker.last_waypoint_idx} (스폰 정합, lap 조기종료 방지)")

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

            control, accel, delta_fb, kappa_ff, delta_cmd, ref_traj = mpc.step(lookahead_waypoints)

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

            a_lat_max = mpc.ay_max
            a_max_val = mpc.a_max
            fc_usage  = np.sqrt((ax_meas / a_max_val) ** 2
                                + (ay_meas / a_lat_max) ** 2)      # 1.0 초과 = 마찰원 위반

            timing_log.append({
                'step':          step,
                'sim_time_s':    float(sim_time_s),
                'lap':           int(mpc.tracker.lap_count),   # 랩타임 추출용 (학생 로그와 대칭)
                'calc_time_ms':  float(calc_time_ms),
                'mpc_time_ms':   float(mpc_time),
                'deadline_ms':   float(dt * 1000),
                'feasible':      bool(mpc.last_solve_ok),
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
                'a_cmd':         float(accel),        # 가속 명령 (m/s²)
                # 가속도 & friction circle
                'ax_ms2':        float(ax_meas),
                'ay_ms2':        float(ay_meas),
                'fc_usage':      float(fc_usage),
                'ay_max':        float(AY_MAX),
                # ── Phase B1 Frenet 상태 (문서 로그 스키마) ──
                's':             float(getattr(mpc, 'last_frenet', [0, 0, 0, 0])[0]),
                'e1':            float(getattr(mpc, 'last_frenet', [0, 0, 0, 0])[1]),
                'e2':            float(getattr(mpc, 'last_frenet', [0, 0, 0, 0])[2]),
                'solve_ms':      float(getattr(mpc, 'last_solve_ms', 0.0)),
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
            if step % 1 == 0:
                # mpc.update_visualization(lookahead_waypoints)

                feasible  = mpc.last_solve_ok
                fc_warn   = ' ⚠️FC' if fc_usage > 1.0 else ''
                lat_err   = np.sqrt((current_location.x - ref_traj[0,0])**2
                                  + (current_location.y - ref_traj[1,0])**2)
                # ── 트랙 경계 이탈량: e1 vs s-종속 corridor −(d_R−m) ≤ e1 ≤ (d_L−m) ──
                fr = mpc.last_frenet; fm = mpc.frenet_mpc
                sw = fr[0] % fm.L_track
                dL = float(fm.dleft_of_s(sw)); dR = float(fm.dright_of_s(sw)); mb = fm.margin
                e1c = fr[1]
                if   e1c > dL - mb: bdev = f"⚠️OUT-L {e1c-(dL-mb):+.2f}m"   # 좌벽 밖
                elif e1c < -(dR-mb): bdev = f"⚠️OUT-R {e1c+(dR-mb):+.2f}m"  # 우벽 밖
                else:               bdev = f"in(여유{min((dL-mb)-e1c, e1c+(dR-mb)):.2f})"
                # 호라이즌 전체 v_ref 프로파일 (MPC 실사용, 5스텝 간격) — 절벽/램프 확인
                vref_hz = ' '.join(f"{ref_traj[3,k]*3.6:3.0f}" for k in range(0, ref_traj.shape[1], 5))
                print(f"[Step {step:4d}] "
                      f"{'✅' if feasible else '❌ MPC FAIL'} | "
                      f"xy=({current_location.x:.1f},{current_location.y:.1f}) "
                      f"ref=({ref_traj[0,0]:.1f},{ref_traj[1,0]:.1f}) "
                      f"err={lat_err:.1f}m | "
                      f"e1={e1c:+.2f} L{dL:.1f}/R{dR:.1f} {bdev} | "
                      f"Speed: {speed*3.6:5.1f} km/h | "
                      f"RefVel(pkl): {lookahead_waypoints[0]['velocity']*3.6:5.1f} km/h | "
                      f"vref_hz[km/h]: {vref_hz} | "
                      f"Acc: {accel:+5.2f} m/s² | "
                      f"δ: {np.rad2deg(delta_cmd):+6.1f}° | "
                      f"FC: {fc_usage:.2f}{fc_warn}")

            step += 1

            if step > 13000:         # 10랩 완주용 (랩당 ~1170 → 10랩 ~11700 + 여유). 5랩=7000, 6랩=8000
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
            os.makedirs('results', exist_ok=True)   # 로그 전용 폴더 (코드 폴더 안 지저분하게)
            _nlaps   = max((r.get('lap', 0) for r in timing_log), default=0)   # 5랩이면 별도파일(1랩 로그 보존)
            _ws  = os.environ.get('WARM_START', '1') != '0'
            _wi  = os.environ.get('WARM_INITPOINT', os.environ.get('WARM_START', '1')) != '0'
            _tag = '' if (_ws and _wi) else ('_cold' if not _ws else '_noinit')   # A=''  B=_noinit  C=_cold
            if os.environ.get('ELLIPSE', '0') != '0': _tag += '_ellipse'          # friction circle → 별도파일(box 로그 보존)
            log_path = os.path.join('results',
                                    f'mpc_timing_log{_tag}_{_nlaps}lap.json' if _nlaps > 1 else f'mpc_timing_log{_tag}.json')
            with open(log_path, 'w') as f:
                json.dump(timing_log, f)
            print(f"  Saved → {log_path}")

        print("✅ Asynchronous mode restored")
        print("Done!")


if __name__ == '__main__':
    run_town04_racing()
