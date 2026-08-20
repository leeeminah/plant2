"""
carla_mpc_with_npcs_viz.py
CARLA MPC Ego (obstacle-aware) + Pure Pursuit NPCs + Real-time Visualization (Track01)
"""

import numpy as np
import carla
import time
import json
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import pickle

from mpc_race_controller_object import MPCRaceControllerObject
from pure_pursuit_controller import PurePursuitRacingController
# from carla_pygame_viewer import CarlaPygameViewer  # 로컬 GUI 환경에서만 사용


def load_raceline(filename='routes/track01_centerline_mincurv8.pkl',
                  v_max=50.0, v_min=2.0, a_max=8.0):
    """pkl의 yaw/curvature를 그대로 사용하고, velocity만 클리핑 + backward smoothing 적용."""
    with open(filename, 'rb') as f:
        data = pickle.load(f)

    raw = data['raceline']
    metadata = data.get('metadata', {})
    n = len(raw)
    print(f"Loaded {n} waypoints from {filename}")

    # arc length
    path_x = np.array([wp['x'] for wp in raw])
    path_y = np.array([wp['y'] for wp in raw])
    dx = np.diff(path_x)
    dy = np.diff(path_y)
    s = np.concatenate([[0.0], np.cumsum(np.sqrt(dx**2 + dy**2))])
    total_length = float(s[-1])

    # yaw offset 보정
    actual_yaw = np.arctan2(raw[1]['y'] - raw[0]['y'], raw[1]['x'] - raw[0]['x'])
    yaw_offset = np.arctan2(np.sin(actual_yaw - raw[0]['yaw']),
                            np.cos(actual_yaw - raw[0]['yaw']))
    print(f"  YAW offset: {np.rad2deg(yaw_offset):.2f}°")

    # velocity 클리핑 + backward smoothing
    wp_vel = np.array([float(np.clip(wp['velocity'], v_min, v_max)) for wp in raw])
    for i in range(n - 2, -1, -1):
        ds_i = max(s[i + 1] - s[i], 0.01)
        dt_i = ds_i / max(wp_vel[i + 1], 1.0)
        wp_vel[i] = min(wp_vel[i], wp_vel[i + 1] + a_max * dt_i)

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
    print(f"  Total length:    {total_length:.1f} m")
    print(f"  Velocity (m/s):  min={min(velocities):.1f}  max={max(velocities):.1f}  avg={np.mean(velocities):.1f}")
    print(f"  Velocity (km/h): min={min(velocities)*3.6:.1f}  max={max(velocities)*3.6:.1f}")
    print(f"  Max |curvature|: {max(curvatures):.4f} 1/m")

    return raceline, metadata


def spawn_vehicle_at_raceline(world, raceline, blueprint, progress=0.0, name="Vehicle"):
    idx = int(progress * len(raceline))
    idx = min(idx, len(raceline) - 1)
    wp = raceline[idx]

    world_map = world.get_map()
    test_loc = carla.Location(x=wp['x'], y=wp['y'], z=0.0)
    road_wp = world_map.get_waypoint(test_loc, project_to_road=True)
    spawn_z = road_wp.transform.location.z + 0.3 if road_wp else 0.3

    spawn_transform = carla.Transform(
        carla.Location(x=wp['x'], y=wp['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(wp['yaw']))
    )

    vehicle = world.try_spawn_actor(blueprint, spawn_transform)
    if vehicle is None:
        spawn_transform.location.z += 2.0
        vehicle = world.try_spawn_actor(blueprint, spawn_transform)

    if vehicle:
        print(f"  ✅ {name} spawned at {progress*100:.1f}% (ID: {vehicle.id}, Z: {spawn_z:.1f}m)")
    else:
        print(f"  ❌ Failed to spawn {name}")

    return vehicle


class RaceVisualizer:
    """Real-time race visualization"""

    def __init__(self, raceline):
        self.raceline = raceline

        self.path_x = np.array([wp['x'] for wp in raceline])
        self.path_y = np.array([wp['y'] for wp in raceline])

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(14, 10))

        self.raceline_plot, = self.ax.plot(
            self.path_x, self.path_y,
            'gray', linewidth=2, alpha=0.5, label='Raceline'
        )

        self.ego_plot, = self.ax.plot([], [], 'ro', markersize=15, label='Ego (MPC)', zorder=10)
        self.ego_trajectory, = self.ax.plot([], [], 'r-', linewidth=2, alpha=0.7)
        self.ego_heading_arrow = None

        self.mpc_traj_plot, = self.ax.plot([], [], 'b--', linewidth=2, alpha=0.8, label='MPC Plan')
        self.ref_traj_plot, = self.ax.plot([], [], 'g-', linewidth=2, alpha=0.6, label='Reference')

        self.npc_plots = {}
        self.npc_trajectories = {}
        self.npc_colors = ['cyan', 'magenta', 'yellow', 'orange', 'lime']

        self.obstacle_circles = []
        self.obstacle_texts = []

        self.ax.set_xlabel('X (m)', fontsize=12)
        self.ax.set_ylabel('Y (m)', fontsize=12)
        self.ax.set_title('MPC Racing with NPCs', fontsize=14, fontweight='bold')
        self.ax.legend(loc='upper right', fontsize=10)
        self.ax.grid(True, alpha=0.3)
        self.ax.set_aspect('equal')

        plt.tight_layout()

        self.ego_history = []

        print("✅ Visualizer initialized")

    def add_npc(self, name, color_idx=0):
        color = self.npc_colors[color_idx % len(self.npc_colors)]

        npc_plot, = self.ax.plot([], [], 'o', color=color, markersize=12, label=name, zorder=9)
        npc_traj, = self.ax.plot([], [], '-', color=color, linewidth=1.5, alpha=0.5)

        self.npc_plots[name] = npc_plot
        self.npc_trajectories[name] = {'plot': npc_traj, 'history': []}

        self.ax.legend(loc='upper right', fontsize=10)

    def update(self, ego_vehicle, ego_idx, mpc_controller,
               npc_controllers=None, lookahead_wps=None, show_obstacles=False):
        ego_loc = ego_vehicle.get_location()
        ego_transform = ego_vehicle.get_transform()

        self.ego_plot.set_data([ego_loc.x], [ego_loc.y])

        self.ego_history.append((ego_loc.x, ego_loc.y))
        if len(self.ego_history) > 500:
            self.ego_history.pop(0)
        if len(self.ego_history) > 1:
            self.ego_trajectory.set_data(
                [p[0] for p in self.ego_history],
                [p[1] for p in self.ego_history]
            )

        # Heading arrow
        if self.ego_heading_arrow:
            self.ego_heading_arrow.remove()
        ego_yaw = np.deg2rad(ego_transform.rotation.yaw)
        self.ego_heading_arrow = self.ax.arrow(
            ego_loc.x, ego_loc.y,
            5.0 * np.cos(ego_yaw), 5.0 * np.sin(ego_yaw),
            head_width=2.0, head_length=1.5,
            fc='red', ec='darkred', linewidth=2, zorder=11
        )

        # MPC 예측 궤적
        if hasattr(mpc_controller.optimizer, 'last_predicted_traj'):
            pred = mpc_controller.optimizer.last_predicted_traj
            if pred is not None:
                self.mpc_traj_plot.set_data(pred[0, :], pred[1, :])

        # Reference 궤적
        if hasattr(mpc_controller.optimizer, 'last_ref_traj'):
            ref = mpc_controller.optimizer.last_ref_traj
            if ref is not None:
                self.ref_traj_plot.set_data(ref[0, :], ref[1, :])

        # NPCs
        if npc_controllers:
            for name, controller in npc_controllers:
                npc_loc = controller.vehicle.get_location()
                if name in self.npc_plots:
                    self.npc_plots[name].set_data([npc_loc.x], [npc_loc.y])
                    traj_data = self.npc_trajectories[name]
                    traj_data['history'].append((npc_loc.x, npc_loc.y))
                    if len(traj_data['history']) > 300:
                        traj_data['history'].pop(0)
                    if len(traj_data['history']) > 1:
                        traj_data['plot'].set_data(
                            [p[0] for p in traj_data['history']],
                            [p[1] for p in traj_data['history']]
                        )

        # 장애물 원
        if show_obstacles and hasattr(mpc_controller, 'optimizer') and mpc_controller.optimizer.enable_obstacles:
            for circle in self.obstacle_circles:
                circle.remove()
            self.obstacle_circles.clear()
            for text in self.obstacle_texts:
                text.remove()
            self.obstacle_texts.clear()

            world = ego_vehicle.get_world()
            for vehicle in world.get_actors().filter('vehicle.*'):
                if vehicle.id == ego_vehicle.id:
                    continue
                v_loc = vehicle.get_location()
                dist = ego_loc.distance(v_loc)
                if dist < 70.0:
                    circle = Circle((v_loc.x, v_loc.y), 2.0,
                                    color='orange', fill=True, alpha=0.5, zorder=5)
                    self.ax.add_patch(circle)
                    self.obstacle_circles.append(circle)
                    text = self.ax.text(
                        v_loc.x, v_loc.y + 3, f'{dist:.1f}m',
                        ha='center', fontsize=8, color='darkorange', fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7)
                    )
                    self.obstacle_texts.append(text)

        zoom = 80
        self.ax.set_xlim([ego_loc.x - zoom, ego_loc.x + zoom])
        self.ax.set_ylim([ego_loc.y - zoom, ego_loc.y + zoom])

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


def run_mpc_with_npcs_and_viz():
    """Main function with visualization"""

    print("=" * 80)
    print("CARLA MPC (obstacle-aware) + Pure Pursuit NPCs + Visualization (Track01)")
    print("=" * 80 + "\n")

    # CARLA Setup
    client = carla.Client('localhost', 3000)
    client.set_timeout(120.0)

    print("🗺️ Loading Track01...")
    world = client.load_world('Track01', carla.MapLayer.NONE)
    print("✅ Track01 loaded\n")

    client.set_timeout(10.0)

    for layer in [carla.MapLayer.Foliage, carla.MapLayer.Buildings,
                  carla.MapLayer.ParkedVehicles, carla.MapLayer.Props,
                  carla.MapLayer.StreetLights, carla.MapLayer.Particles]:
        try:
            world.unload_map_layer(layer)
        except:
            pass

    world.set_weather(carla.WeatherParameters.ClearNoon)

    # Sync mode
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    print("✅ Synchronous mode enabled (20 Hz)\n")

    # Raceline
    print("📍 Loading raceline...")
    raceline, metadata = load_raceline(
        'routes/track01_centerline_mincurv7.pkl',
        v_max=70.0,   # 실측 최고속(53 m/s) 이상으로 여유 마진 → 풀 가속 유지
    )
    print(f"✅ Loaded raceline: {len(raceline)} waypoints\n")

    # Blueprints
    blueprint_library = world.get_blueprint_library()
    ego_bp = blueprint_library.filter('vehicle.amg_racecar.amg_racecar')[0]
    ego_bp.set_attribute('role_name', 'hero')
    # NPC도 AMG racecar로 → 타차가 고속(target_speed 50 m/s)을 실제로 낼 수 있게
    npc_bp = blueprint_library.filter('vehicle.amg_racecar.amg_racecar')[0]

    # ========== Ego Vehicle (MPC) ==========
    print("🏎️ Spawning Ego vehicle (MPC)...")
    ego_vehicle = spawn_vehicle_at_raceline(world, raceline, ego_bp, progress=0.5, name="Ego")

    if ego_vehicle is None:
        print("❌ Cannot continue!")
        world.apply_settings(original_settings)
        return

    print("\n⚙️ Initializing MPC Controller...")
    mpc_config = {
        # ── AMG racecar 파라미터 (measure_tire_limits.py, wideMap 실측) ──
        'wheelbase':       2.6324,   # CARLA physics_control 실측 (기존 3.0242는 추정값)
        'max_steer_angle': 1.22,
        'horizon':         15,
        'dt':              0.1,
        'Q':               [30.0, 30.0, 1.0, 1.0],
        'R':               [0.04, 1.0],   # 조향 크기 페널티 ↓ (코너 컷 방지, 라인 추종↑)
        'Qf':              [1.5, 1.5, 0.1, 1.0],
        # ── 실측값 (wideMap, AMG racecar) ──
        'a_min':          -20.0,   # 실측 제동 -25.64 → 보수적 -20.0
        'a_max':           13.0,   # 실측 가속 12.97
        'ay_max':          20.0,   # 실측 횡가속 피크 19.96 (80~100 km/h)
        'v_min':            0.0,
        'v_max':           70.0,
        'discount_rate':    0.82,
        'velocity_scale':   1.50,
        'raceline_ds':      2.0,
        'target_laps':      2,
        'lateral_limit':    6.0,
        'lateral_penalty':  0.0,
        # ── Friction circle (wideMap 실측 기반) ──
        'a_lat_max':        20.0,
        'friction_penalty': 0.0,
        'centerline_file':  'routes/track01_centerline.pkl',
        'mass':             2380.0,

        # 장애물 회피
        'enable_obstacles': True,
        'max_obstacles': 2,
        'safety_margin': 2.0,
        # 회피 방식: 'offset'(기존) | 'constraint'(소프트 페널티) ← 실험
        'avoidance_mode': 'offset',
        'obstacle_penalty': 1000.0,   # 클수록 더 멀리 회피 (약하면 낮춰/세게하면 올려)
    }

    ego_mpc = MPCRaceControllerObject(ego_vehicle, raceline, config=mpc_config)
    print("✅ Ego MPC initialized\n")

    # ========== b 스폰 위치 설정 ==========
    # ego는 progress=0.5 (idx≈772) 에 스폰됨
    # NPC progress 기준: 0.507 ≈ 20m 앞, 0.510 ≈ 30m 앞
    npc_configs = [
        # {
        #     'name': 'NPC1',
        #     'progress': 0.52,
        #     'target_speed': 30.0,
        #     'lookahead_base': 8.0,
        #     'throttle_gain': 0.7,
        # }
        # {
        #     'name': 'NPC2',
        #     'progress': 0.61,
        #     'target_speed': 50.0,
        #     'lookahead_base': 8.0,
        #     'throttle_gain': 0.7,
        # },
        # {
        #     'name': 'NPC3',
        #     'progress': 0.70,
        #     'target_speed': 50.0,
        #     'lookahead_base': 8.0,
        #     'throttle_gain': 0.7,
        # },
    ]

    print("🚗 Spawning NPC vehicles (Pure Pursuit)...\n")
    npc_controllers = []

    for cfg in npc_configs:
        name = cfg['name']
        # NPC마다 고유 role_name 부여 → manual_control.py --rolename npc1 로 관전 가능
        npc_bp.set_attribute('role_name', name.lower())   # 'NPC1' → 'npc1'
        vehicle = spawn_vehicle_at_raceline(
            world, raceline, npc_bp,
            progress=cfg['progress'],
            name=name
        )
        if vehicle:
            pp_config = {
                'target_speed':   cfg['target_speed'],
                'lookahead_base': cfg['lookahead_base'],
                'throttle_gain':  cfg['throttle_gain'],
            }
            controller = PurePursuitRacingController(vehicle, raceline, config=pp_config)
            controller.closest_idx = int(cfg['progress'] * len(raceline))
            npc_controllers.append((name, controller))

    print(f"\n✅ Setup complete: Ego + {len(npc_controllers)} NPCs\n")

    # Visualizer
    print("📊 Initializing visualizer...")
    viz = RaceVisualizer(raceline)
    for i, (name, _) in enumerate(npc_controllers):
        viz.add_npc(name, color_idx=i)
    print("✅ Visualizer ready\n")

    # Spectator (manual_control.py pygame 클라이언트로 대체)
    spectator = world.get_spectator()

    # 착지 대기: 스폰 후 도로에 완전히 안착할 때까지 tick
    print("⏳ Waiting for vehicles to settle on track...")
    for _ in range(30):
        world.tick()
    print(f"  Ego Z: {ego_vehicle.get_location().z:.2f}m  ✅\n")

    # ──────── MPC 솔버 웜업 ────────
    # 첫 solve는 CasADi 코드젠/메모리 할당 + warm-start(prev_solution) 부재로 느리고 결과도 튄다.
    # 레이스 루프 전에 제자리에서 몇 번 solve 해서 solver JIT, warm-start, centerline KDTree를
    # 미리 준비한다. 차량은 브레이크로 잡아두고, 이 구간은 timing_log 에 남기지 않는다.
    print("🔥 Warming up MPC solver...")
    warmup_steps = 10
    hold_ctrl = carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0)
    for i in range(warmup_steps):
        world.tick()
        wu_loc = ego_vehicle.get_location()
        wu_hdg = np.deg2rad(ego_vehicle.get_transform().rotation.yaw)
        wu_wps, _ = ego_mpc.get_lookahead_waypoints(wu_loc, wu_hdg, lookahead=50)
        t0 = time.perf_counter()
        try:
            ego_mpc.step(wu_wps, Fyf=0.0)   # 반환 제어는 적용하지 않음 (solve 워밍업만)
        except Exception as e:
            print(f"  ⚠️ warmup solve error: {e}")
        solve_ms = (time.perf_counter() - t0) * 1000
        ego_vehicle.apply_control(hold_ctrl)   # 웜업 중 차량 이동 방지
        if i == 0 or i == warmup_steps - 1:
            print(f"  warmup[{i:2d}] solve = {solve_ms:6.1f} ms")
    print("✅ MPC warmup done\n")


    # Main Loop
    dt             = 0.05  # 20 Hz
    last_tick      = time.time()
    step           = 0
    prev_delta_cmd = 0.0   # 조향 변화율 제한용
    timing_log     = []    # plot_timing_log.py 시각화용
    AY_MAX         = mpc_config['ay_max']

    try:
        print("🏁 Starting race...\n")
        print("=" * 80)

        while True:
            # Real-time synchronization
            current_time = time.time()
            elapsed      = current_time - last_tick
            if elapsed < dt:
                time.sleep(dt - elapsed)
            last_tick = time.time()

            world.tick()
            t_after_tick = time.perf_counter()   # 상태 수신 완료 시점

            # Ego state
            current_location = ego_vehicle.get_location()
            current_transform = ego_vehicle.get_transform()
            current_heading = np.deg2rad(current_transform.rotation.yaw)

            # Height check
            if step % 100 == 0 and current_location.z < -5.0:
                print(f"\n⚠️ Ego fell! Z={current_location.z:.1f}")
                break

            # MPC step
            lookahead_wps, ego_idx = ego_mpc.get_lookahead_waypoints(
                current_location,
                current_heading,
                lookahead=50
            )

            try:
                tel = ego_vehicle.get_telemetry_data()
                Fyf = tel.wheels[0].lat_force + tel.wheels[1].lat_force
            except Exception:
                Fyf = 0.0

            ref_traj  = None
            mpc_start = time.perf_counter()
            try:
                control, accel, kappa, _, _, ref_traj = ego_mpc.step(lookahead_wps, Fyf=Fyf)

                # 조향 변화율 제한: 속도 낮을수록 보수적 (출발 시 튐 방지)
                ego_vel_now = ego_vehicle.get_velocity()
                cur_speed = np.sqrt(ego_vel_now.x**2 + ego_vel_now.y**2 + ego_vel_now.z**2)
                v_ratio = np.clip(cur_speed / mpc_config['v_max'], 0.0, 1.0)
                max_delta_step = mpc_config['max_steer_angle'] * (0.05 + 0.15 * v_ratio)
                delta_raw = control.steer * mpc_config['max_steer_angle']
                delta_clamped = np.clip(delta_raw,
                                        prev_delta_cmd - max_delta_step,
                                        prev_delta_cmd + max_delta_step)
                prev_delta_cmd = delta_clamped
                control.steer = float(delta_clamped / mpc_config['max_steer_angle'])
            except Exception as e:
                print(f"⚠️ MPC error: {e}")
                control = carla.VehicleControl(throttle=0.0, brake=0.5)
            mpc_time_ms = (time.perf_counter() - mpc_start) * 1000

            if control:
                ego_vehicle.apply_control(control)
            t_apply = time.perf_counter()        # 제어 명령 전송 시점

            # ──────── timing log (plot_timing_log.py 호환) — 매 스텝 무조건 기록 ────────
            # track_v2 와 동일하게: MPC 실패(ref_traj=None)여도 feasible=False 로 기록.
            # 로깅 자체 에러가 메인 루프/수집을 절대 멈추지 못하도록 try 로 감쌈.
            try:
                feasible  = ref_traj is not None
                vel       = ego_vehicle.get_velocity()
                speed     = np.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
                accel_vec = ego_vehicle.get_acceleration()
                ax_meas   = ( np.cos(current_heading) * accel_vec.x
                            + np.sin(current_heading) * accel_vec.y)   # 종방향
                ay_meas   = (-np.sin(current_heading) * accel_vec.x
                            + np.cos(current_heading) * accel_vec.y)   # 횡방향
                a_max_val = ego_mpc.optimizer.a_max
                fc_usage  = np.sqrt((ax_meas / a_max_val) ** 2
                                    + (ay_meas / AY_MAX) ** 2)
                delta_applied = float(control.steer * mpc_config['max_steer_angle']) if control else 0.0

                # 전방 최근접 NPC 거리 + 회피 offset + 감지된 타차 위치
                # (MPC 감지 기준과 동일: 70m 이내 & 전방 ±90°일 때만 기록)
                DETECT_RANGE = 70.0
                npc_dist = float('inf')
                ego_dx, ego_dy = np.cos(current_heading), np.sin(current_heading)
                npc_positions = []
                for _name, _ctrl in npc_controllers:
                    try:
                        nloc = _ctrl.vehicle.get_location()
                    except Exception:
                        continue   # NPC 조회 실패는 건너뜀 (수집 계속)
                    dx, dy = nloc.x - current_location.x, nloc.y - current_location.y
                    fwd = dx * ego_dx + dy * ego_dy          # 전방 성분 (>0 → 전방 ±90°)
                    d   = np.sqrt(dx**2 + dy**2)
                    if fwd > 0 and d < DETECT_RANGE:         # 감지됐을 때만 기록
                        npc_positions.append({'name': _name,
                                              'x': float(nloc.x),
                                              'y': float(nloc.y),
                                              'dist_m': float(d)})
                        if d < npc_dist:
                            npc_dist = d
                npc_dist = -1.0 if np.isinf(npc_dist) else float(npc_dist)
                avoid_offset = float(getattr(ego_mpc.optimizer, 'last_active_offset', 0.0))

                # MPC 실패 시 ref 값은 현재 위치/0속도로 대체 (수집 끊김 방지)
                ref_x_v = float(ref_traj[0, 0])       if feasible else float(current_location.x)
                ref_y_v = float(ref_traj[1, 0])       if feasible else float(current_location.y)
                ref_v_v = float(ref_traj[3, 0] * 3.6) if feasible else 0.0

                timing_log.append({
                    'step':         step,
                    'sim_time_s':   float(step * dt),
                    'calc_time_ms': float((t_apply - t_after_tick) * 1000),
                    'mpc_time_ms':  float(mpc_time_ms),
                    'deadline_ms':  float(dt * 1000),
                    'feasible':     bool(feasible),  # MPC 성공 여부 (track_v2 호환)
                    'x':            float(current_location.x),
                    'y':            float(current_location.y),
                    'ref_x':        ref_x_v,
                    'ref_y':        ref_y_v,
                    'speed_kmh':    float(speed * 3.6),
                    'ref_vel_kmh':  ref_v_v,
                    'delta_deg':    float(np.rad2deg(delta_applied)),
                    'ax_ms2':       float(ax_meas),
                    'ay_ms2':       float(ay_meas),
                    'fc_usage':     float(fc_usage),
                    'ay_max':       float(AY_MAX),
                    'npc_dist_m':   npc_dist,        # 전방 최근접 NPC 거리 (-1=없음)
                    'avoid_offset': avoid_offset,    # 회피로 밀린 양 (m)
                    'npcs':         npc_positions,   # 감지된 타차 위치 [{name,x,y,dist_m}, ...] (없으면 [])
                })
            except Exception as e:
                print(f"⚠️ logging error (무시하고 계속): {e}")

            # NPCs
            for name, npc_controller in npc_controllers:
                try:
                    npc_controller.step()
                except Exception as e:
                    print(f"⚠️ {name} error: {e}")

            # Spectator (manual_control.py pygame 클라이언트로 대체)
            ego_yaw = np.deg2rad(current_transform.rotation.yaw)
            camera_x = current_location.x - 10.0 * np.cos(ego_yaw)
            camera_y = current_location.y - 10.0 * np.sin(ego_yaw)
            camera_z = current_location.z + 5.0
            spectator.set_transform(carla.Transform(
                carla.Location(x=camera_x, y=camera_y, z=camera_z),
                carla.Rotation(pitch=-15, yaw=current_transform.rotation.yaw)
            ))

            # Visualization
            if step % 10 == 0:
                viz.update(
                    ego_vehicle,
                    ego_idx,
                    ego_mpc,
                    npc_controllers=npc_controllers,
                    show_obstacles=True,
                )

            # Logging
            if step % 10 == 0:
                velocity = ego_vehicle.get_velocity()
                speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
                progress = 100.0 * ego_mpc.tracker.total_traveled / len(raceline)
                ref_vel_kmh = ref_traj[3, 0] * 3.6 if ref_traj is not None else -1.0

                print(f"[Step {step:4d}] "
                      f"Ego: {speed*3.6:5.1f} km/h | "
                      f"Ref: {ref_vel_kmh:5.1f} km/h | "
                      f"Lap: {ego_mpc.tracker.lap_count} | "
                      f"Progress: {progress:5.1f}% | "
                      f"Z: {current_location.z:5.1f} m")

                # ── Reference xy vs 예측 trajectory xy (라인 추종 확인용) ──
                pred = ego_mpc.optimizer.last_predicted_traj
                if ref_traj is not None and pred is not None:
                    N = pred.shape[1] - 1
                    for k in (0, N // 2, N):
                        rx, ry = ref_traj[0, k], ref_traj[1, k]
                        px, py = pred[0, k], pred[1, k]
                        dev = np.hypot(px - rx, py - ry)   # ref-예측 편차 (m)
                        print(f"         k={k:2d} | ref=({rx:8.2f}, {ry:8.2f}) | "
                              f"pred=({px:8.2f}, {py:8.2f}) | dev={dev:5.2f} m")

            if step % 100 == 0 and step > 0:
                print(f"\n[Step {step:4d}] Race Status:")
                ego_vel = ego_vehicle.get_velocity()
                ego_speed = np.sqrt(ego_vel.x**2 + ego_vel.y**2 + ego_vel.z**2)
                ego_progress = 100.0 * ego_mpc.tracker.total_traveled / len(raceline)
                print(f"  Ego:   {ego_speed*3.6:5.1f} km/h | Lap: {ego_mpc.tracker.lap_count} | Progress: {ego_progress:5.1f}%")

                for name, controller in npc_controllers:
                    npc_vehicle = controller.vehicle
                    npc_vel = npc_vehicle.get_velocity()
                    npc_speed = np.sqrt(npc_vel.x**2 + npc_vel.y**2 + npc_vel.z**2)
                    npc_progress = 100.0 * controller.closest_idx / len(raceline)
                    distance = current_location.distance(npc_vehicle.get_location())
                    print(f"  {name:6s} {npc_speed*3.6:5.1f} km/h | "
                          f"Progress: {npc_progress:5.1f}% | "
                          f"Distance: {distance:6.1f} m")
                print()

            step += 1

    except KeyboardInterrupt:
        print("\n" + "=" * 80)
        print("⚠️ Interrupted")

    finally:
        # ──────── timing log 저장 (가장 먼저! 데이터 보존 최우선) ────────
        # CARLA cleanup 보다 먼저 저장하고, Ctrl-C 중복 입력에도 안 끊기게 재시도
        if timing_log:
            calc_ms  = [r['calc_time_ms'] for r in timing_log]
            mpc_ms   = [r['mpc_time_ms']  for r in timing_log]
            deadline = timing_log[0]['deadline_ms']
            miss     = sum(1 for t in calc_ms if t > deadline)
            print(f"\n[Timing Summary]")
            print(f"  Calc time  : mean={np.mean(calc_ms):.1f}ms  max={np.max(calc_ms):.1f}ms")
            print(f"  MPC solve  : mean={np.mean(mpc_ms):.1f}ms  max={np.max(mpc_ms):.1f}ms")
            print(f"  Deadline ({deadline:.0f}ms) miss: {miss}/{len(timing_log)} ({100*miss/len(timing_log):.1f}%)")
            _tmp = 'mpc_npcs_timing_log.json.tmp'
            for _attempt in range(10):
                try:
                    with open(_tmp, 'w') as f:
                        json.dump(timing_log, f)
                    os.replace(_tmp, 'mpc_npcs_timing_log.json')   # 원자적 교체
                    print("  Saved → mpc_npcs_timing_log.json")
                    break
                except KeyboardInterrupt:
                    print("  (저장 중 Ctrl-C 무시 — 재시도)")
                    continue

        print("\n🧹 Cleaning up...")

        try:
            world.apply_settings(original_settings)
            print("  ✅ Async mode restored")
        except:
            pass

        destroyed_npcs = 0
        for name, npc_controller in npc_controllers:
            try:
                if npc_controller.vehicle.is_alive:
                    npc_controller.vehicle.destroy()
                    destroyed_npcs += 1
            except:
                pass
        print(f"  ✅ Destroyed {destroyed_npcs} NPCs")

        if ego_vehicle:
            try:
                ego_vehicle.destroy()
                print("  ✅ Ego destroyed")
            except:
                pass

        plt.close('all')
        print("\n" + "=" * 80)
        print("Done!")
        print("=" * 80)


if __name__ == '__main__':
    run_mpc_with_npcs_and_viz()
