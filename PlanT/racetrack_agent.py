"""
KIST Racetrack Inference Agent
레이싱 트랙에서 KIST 모델로 주행
"""

import sys
sys.path.insert(0, '/workspace/plant2/PlanT')
sys.path.insert(0, '/workspace/plant2/carla_garage')

import carla
import numpy as np
import time
import pickle
import json
import torch
from collections import deque

from lit_module_nogru import LitHFLM


# ──────────────────────────────────────────────────────────
# Raceline Tracker
# ──────────────────────────────────────────────────────────

class RacelineTracker:
    """
    mpc_collect_multi_scenario_track.py의 MPCRaceController.tracker와
    동일한 로직으로 진행 추적 + lookahead 제공
    """

    def __init__(self, raceline):
        self.raceline = raceline
        self.n = len(raceline)
        self.last_waypoint_idx = 0
        self.total_traveled = 0
        self.lap_count = 0

    def get_lookahead_waypoints(self, ego_location, current_heading, lookahead=50):
        """
        Returns:
            local_wps: list of dict {x, y, curvature}  (ego frame)
            closest_idx: int
        """
        ego_x = ego_location.x
        ego_y = ego_location.y

        # last_waypoint_idx 앞쪽에서 closest 탐색
        search_range = min(100, self.n // 2)
        best_dist = float('inf')
        best_idx = self.last_waypoint_idx

        for i in range(-10, search_range + 1):
            idx = (self.last_waypoint_idx + i) % self.n
            wp = self.raceline[idx]
            d2 = (wp['x'] - ego_x) ** 2 + (wp['y'] - ego_y) ** 2
            if d2 < best_dist:
                best_dist = d2
                best_idx = idx

        # Progress 업데이트
        forward_diff = (best_idx - self.last_waypoint_idx) % self.n
        if forward_diff < self.n // 2:
            self.total_traveled += forward_diff

        if self.total_traveled >= self.n:
            self.lap_count += 1
            self.total_traveled -= self.n

        self.last_waypoint_idx = best_idx

        # Ego frame 변환
        cos_h = np.cos(current_heading)
        sin_h = np.sin(current_heading)

        local_wps = []
        for i in range(lookahead):
            idx = (best_idx + i) % self.n
            wp = self.raceline[idx]
            dx = wp['x'] - ego_x
            dy = wp['y'] - ego_y
            local_wps.append({
                'x':         cos_h * dx + sin_h * dy,
                'y':        -sin_h * dx + cos_h * dy,
                'curvature': wp.get('curvature', 0.0),
            })

        return local_wps, best_idx


# ──────────────────────────────────────────────────────────
# KIST Inference Agent
# ──────────────────────────────────────────────────────────

class KISTAgent:
    """KIST 모델 추론 에이전트"""

    def __init__(self, checkpoint_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        print(f"Loading KIST checkpoint: {checkpoint_path}")
        self.lit = LitHFLM.load_from_checkpoint(
            checkpoint_path,
            map_location=self.device
        )
        self.lit.eval()
        self.lit.to(self.device)
        print(f"  Device : {self.device}")
        print(f"  Params : {sum(p.numel() for p in self.lit.parameters()):,}")

        # Tesla Model 3
        self.wheelbase = 3.0    # CARLA physics 실측: FL→RL 300.5cm
        self.max_steer = 1.22
        self.a_max     = 8.0
        self.a_min     = -8.0
        self.target_len = 15   # wps_len

        # 과거 상태 버퍼 (x, y, theta, speed)
        self.hist_len = self.lit.cfg.model.training.get("hist_len", 0)
        self.hist_buffer = deque(maxlen=self.hist_len) if self.hist_len > 0 else None

    def build_route(self, local_wps, target_dist=50.0):
        """
        Lookahead waypoints (ego frame) → 공간 균등 샘플링 route (15, 2)
        dataset_race_ak.py와 동일한 방식
        """
        pts = np.array([[wp['x'], wp['y']] for wp in local_wps])
        dists = np.cumsum(
            np.concatenate([[0.0], np.linalg.norm(np.diff(pts, axis=0), axis=1)])
        )
        sample_dists = np.linspace(0.0, min(target_dist, dists[-1]), self.target_len)
        route = np.array([
            [np.interp(d, dists, pts[:, 0]),
             np.interp(d, dists, pts[:, 1])]
            for d in sample_dists
        ])
        return route   # (15, 2)

    def push_state(self, x, y, theta, speed):
        """현재 상태를 히스토리 버퍼에 저장 (predict 호출 후 매 스텝 실행)"""
        if self.hist_buffer is not None:
            self.hist_buffer.append((x, y, theta, speed))

    def _compute_hist_traj(self, cur_x, cur_y, cur_theta):
        """버퍼의 과거 상태를 현재 ego frame 기준으로 변환"""
        cos_t = np.cos(cur_theta)
        sin_t = np.sin(cur_theta)
        hist_traj = []
        for px, py, pt, pv in self.hist_buffer:
            dx = px - cur_x
            dy = py - cur_y
            rel_x =  cos_t * dx + sin_t * dy
            rel_y = -sin_t * dx + cos_t * dy
            rel_theta = np.arctan2(np.sin(pt - cur_theta), np.cos(pt - cur_theta))
            hist_traj.append([rel_x, rel_y, pv, rel_theta])
        # 버퍼가 덜 찼으면 앞을 zeros로 패딩
        while len(hist_traj) < self.hist_len:
            hist_traj.insert(0, [0.0, 0.0, 0.0, 0.0])
        return hist_traj

    @torch.no_grad()
    def predict(self, speed, route, cur_x=None, cur_y=None, cur_theta=None,
                target_speed=None, Fyf=0.0):
        """
        Args:
            speed:        float  현재 속도 (m/s)
            route:        (15, 2) numpy  ego frame 경로
            cur_x/y/theta: float  현재 위치 및 heading (hist_traj 계산용)
            target_speed: float  레이스라인 목표속도 (m/s), None이면 모델 입력 생략
            Fyf:          float  전륜 횡력 (N)

        Returns:
            acceleration: float (m/s²)
            curvature:    float (1/m)
        """
        batch = {
            'route': torch.tensor(
                route, dtype=torch.float32
            ).unsqueeze(0).to(self.device),          # (1, 15, 2)
            'input_ego_speed': torch.tensor(
                [speed], dtype=torch.float32
            ).to(self.device),                        # (1,)
        }
        if target_speed is not None:
            batch['target_speed'] = torch.tensor(
                [target_speed], dtype=torch.float32
            ).to(self.device)                         # (1,)

        # hist_traj: 과거 K스텝 궤적 (ego frame)
        if self.hist_len > 0 and cur_x is not None and len(self.hist_buffer) > 0:
            hist_traj = self._compute_hist_traj(cur_x, cur_y, cur_theta)
            batch['hist_traj'] = torch.tensor(
                hist_traj, dtype=torch.float32
            ).unsqueeze(0).to(self.device)            # (1, K, 4)

        _, _, pred_final, _ = self.lit(batch)

        a = pred_final[0, 0, 0].item()
        k = pred_final[0, 0, 1].item()
        return a, k

    def ad_to_control(self, acceleration, delta, speed=None, target_speed=None,
                      velocity_scale=1.0):
        """
        (a, δ) → carla.VehicleControl   (δ: 조향각 rad, 모델 출력)
        """
        control = carla.VehicleControl()

        # Speed governor: 현재 속도가 목표 속도 초과 시 강제 감속
        if speed is not None and target_speed is not None:
            max_speed = target_speed * velocity_scale
            if speed > max_speed:
                acceleration = -4.0

        delta = np.clip(delta, -self.max_steer, self.max_steer)
        control.steer = float(delta / self.max_steer)   # arctan 불필요

        if acceleration > 0:
            control.throttle = float(np.clip(acceleration / self.a_max, 0.0, 1.0))
            control.brake    = 0.0
        else:
            control.throttle = 0.0
            brake_linear = float(np.clip(-acceleration / abs(self.a_min), 0.0, 1.0))
            control.brake = float(brake_linear ** 0.5)

        return control


# ──────────────────────────────────────────────────────────
# Raceline 로드
# ──────────────────────────────────────────────────────────

def load_raceline(filepath):
    """pkl 로드 + yaw offset 적용 (mpc_collect와 동일)"""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)

    raceline = data['raceline']

    first_wp  = raceline[0]
    second_wp = raceline[1]
    actual_yaw = np.arctan2(second_wp['y'] - first_wp['y'],
                            second_wp['x'] - first_wp['x'])
    yaw_offset = np.arctan2(
        np.sin(actual_yaw - first_wp['yaw']),
        np.cos(actual_yaw - first_wp['yaw'])
    )

    for wp in raceline:
        wp['yaw_original'] = wp['yaw']
        wp['yaw'] = np.arctan2(
            np.sin(wp['yaw'] + yaw_offset),
            np.cos(wp['yaw'] + yaw_offset)
        )

    print(f"Raceline: {len(raceline)} waypoints  "
          f"yaw_offset={np.rad2deg(yaw_offset):.2f}°")
    return raceline


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def run_racetrack(
    checkpoint_path,
    raceline_path,
    town='Track01',
    max_laps=1,
    max_steps=10000,
):
    """KIST 모델로 레이싱 트랙 주행"""

    # ── CARLA 연결 ─────────────────────────────────────────
    client = carla.Client('localhost', 3000)
    client.set_timeout(10.0)
    try:
        world = client.load_world(town)
    except RuntimeError:
        world = client.get_world()
        print(f"Using existing world: {world.get_map().name}")

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05   # 20 Hz
    world.apply_settings(settings)

    # ── 잔류 vehicle actor 정리 (이전 크래시로 남은 NPC 제거) ──
    for actor in world.get_actors().filter('vehicle.*'):
        actor.destroy()
    world.tick()

    # ── Raceline & 모델 로드 ───────────────────────────────
    raceline = load_raceline(raceline_path)
    agent    = KISTAgent(checkpoint_path)

    # ── 차량 스폰 (raceline 기반, 도로 표면 Z 계산으로 낙하 방지) ──
    map_obj    = world.get_map()
    bp_lib     = world.get_blueprint_library()
    vehicle_bp = bp_lib.filter('vehicle.tesla.model3')[0]
    if vehicle_bp.has_attribute('role_name'):
        vehicle_bp.set_attribute('role_name', 'hero')

    spawn_idx = int(0.5 * len(raceline))
    wp0 = raceline[spawn_idx]
    road_wp = map_obj.get_waypoint(
        carla.Location(x=wp0['x'], y=wp0['y'], z=0.0), project_to_road=True
    )
    spawn_z = road_wp.transform.location.z + 0.3 if road_wp else 0.3
    spawn_transform = carla.Transform(
        carla.Location(x=wp0['x'], y=wp0['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(wp0['yaw']))
    )

    vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
    if vehicle is None:
        spawn_transform.location.z += 2.0
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
    if vehicle is None:
        raise RuntimeError("Failed to spawn vehicle")

    print(f"Vehicle spawned at Z={spawn_z:.2f}m")

    # 착지 대기 (30 tick = 1.5초)
    print("Waiting for vehicle to settle...")
    for _ in range(30):
        world.tick()
    print(f"  Z after settle: {vehicle.get_location().z:.2f}m")

    tracker   = RacelineTracker(raceline)
    spawn_loc = vehicle.get_transform().location
    xy        = np.array([[wp['x'], wp['y']] for wp in raceline])
    dists     = np.sqrt((xy[:, 0] - spawn_loc.x) ** 2 + (xy[:, 1] - spawn_loc.y) ** 2)
    tracker.last_waypoint_idx = int(np.argmin(dists))
    print(f"Tracker init: waypoint {tracker.last_waypoint_idx}")

    spectator = world.get_spectator()

    # ── 성능 추적 ──────────────────────────────────────────
    speeds          = []
    lateral_errors  = []
    inference_times = []
    drive_log       = []          # 상세 로그 (JSON 저장용)
    timing_log      = []          # 타이밍 + 제약 로그 (plot_timing_log용)
    acceleration    = 0.0
    delta           = 0.0
    target_speed    = None
    Fyf_meas        = 0.0
    control         = carla.VehicleControl()
    step            = 0
    AY_MAX          = 30.0        # 위반 판정 기준 (m/s²)
    WHEELBASE       = agent.wheelbase
    dt              = settings.fixed_delta_seconds   # 0.05s = 20 Hz
    last_time       = time.time()

    print(f"\n=== KIST Racing Start (max {max_laps} lap) ===\n")

    try:
        while step < max_steps:
            # 실시간 동기화 — 시뮬이 wall clock보다 빠르면 대기
            now = time.time()
            elapsed = now - last_time
            if elapsed < dt:
                time.sleep(dt - elapsed)
            last_time = time.time()

            world.tick()
            t_after_tick = time.perf_counter()

            ego_transform   = vehicle.get_transform()
            ego_velocity    = vehicle.get_velocity()
            speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])
            speeds.append(speed)

            current_heading = np.deg2rad(ego_transform.rotation.yaw)

            # 10 Hz 추론 (20 Hz 시뮬 기준 2 step마다)
            if step % 2 == 0:
                lookahead_wps, route_idx = tracker.get_lookahead_waypoints(
                    ego_transform.location,
                    current_heading,
                    lookahead=50
                )

                route = agent.build_route(lookahead_wps)

                # target_speed: 수집 조건(MPC ref)과 동일하게 PREVIEW 곡률 기반 상한 적용
                raw_vel = raceline[route_idx].get('velocity', None)
                if raw_vel is not None:
                    ay_max = 30.0
                    preview_end = min(5, len(lookahead_wps))
                    kappa = max(abs(lookahead_wps[j]['curvature'])
                                for j in range(preview_end))
                    kappa = max(kappa, 1e-4)
                    v_curve = np.sqrt(ay_max / kappa)
                    target_speed = float(min(raw_vel, v_curve))
                else:
                    target_speed = None

                try:
                    tel = vehicle.get_telemetry_data()
                    Fyf_meas = tel.wheels[0].lat_force + tel.wheels[1].lat_force
                except Exception:
                    Fyf_meas = 0.0

                cur_x     = ego_transform.location.x
                cur_y     = ego_transform.location.y
                cur_theta = current_heading

                t0 = time.perf_counter()
                acceleration, delta = agent.predict(
                    speed, route,
                    cur_x=cur_x, cur_y=cur_y, cur_theta=cur_theta,
                    target_speed=target_speed, Fyf=Fyf_meas
                )
                inference_times.append((time.perf_counter() - t0) * 1000)

                control = agent.ad_to_control(
                    acceleration, delta,
                    speed=speed, target_speed=target_speed
                )

                # ── 제약 지표 계산 ────────────────────────
                kappa  = np.tan(delta) / WHEELBASE          # 곡률 (1/m)
                ay     = speed ** 2 * abs(kappa)            # 횡가속도 (m/s²)
                kappa_max = AY_MAX / max(speed ** 2, 0.01)  # 속도별 곡률 한계

                # 횡방향 오차 계산
                closest_wp = raceline[route_idx]
                dx  = ego_transform.location.x - closest_wp['x']
                dy  = ego_transform.location.y - closest_wp['y']
                wp_yaw = closest_wp['yaw']
                lat_err = abs(-np.sin(wp_yaw) * dx + np.cos(wp_yaw) * dy)
                lateral_errors.append(lat_err)

                progress = tracker.total_traveled / len(raceline) * 100
                drive_log.append({
                    'step':          step,
                    'progress':      float(progress),
                    'speed_kmh':     float(speed * 3.6),
                    'acceleration':  float(acceleration),
                    'delta_rad':     float(delta),
                    'kappa':         float(kappa),
                    'ay':            float(ay),
                    'ay_max':        AY_MAX,
                    'ay_violation':  bool(ay > AY_MAX),
                    'kappa_max':     float(kappa_max),
                    'kappa_violation': bool(abs(kappa) > kappa_max),
                    'lateral_error': float(lat_err),
                    'target_speed_kmh': float(target_speed * 3.6) if target_speed else None,
                })

            vehicle.apply_control(control)

            # 20Hz로 상태 저장 (학습 데이터 수집 주기와 동일)
            agent.push_state(
                ego_transform.location.x,
                ego_transform.location.y,
                current_heading,
                speed
            )

            # ── timing + 제약 로깅 (추론 스텝에만) ──────────
            if step % 2 == 0:
                t_apply      = time.perf_counter()
                calc_time_ms = (t_apply - t_after_tick) * 1000
                inf_time_ms  = inference_times[-1] if inference_times else 0.0

                accel_vec = vehicle.get_acceleration()
                ay_meas   = (-np.sin(current_heading) * accel_vec.x
                             + np.cos(current_heading) * accel_vec.y)

                timing_log.append({
                    'step':         step,
                    'sim_time_s':   float(step * dt),
                    'calc_time_ms': float(calc_time_ms),
                    'mpc_time_ms':  float(inf_time_ms),   # 플롯 호환용 키
                    'deadline_ms':  float(dt * 1000),
                    'feasible':     True,
                    'speed_kmh':    float(speed * 3.6),
                    'ref_vel_kmh':  float(target_speed * 3.6) if target_speed else float(speed * 3.6),
                    'delta_deg':    float(np.rad2deg(delta)),
                    'ay_ms2':       float(ay_meas),
                    'Fyf_N':        float(Fyf_meas),
                    'ay_max':       AY_MAX,
                })

            # Spectator (3인칭 후방)
            spectator.set_transform(carla.Transform(
                ego_transform.location
                + carla.Location(z=5)
                + carla.Location(
                    x=-10 * np.cos(np.deg2rad(ego_transform.rotation.yaw)),
                    y=-10 * np.sin(np.deg2rad(ego_transform.rotation.yaw))
                ),
                carla.Rotation(pitch=-15, yaw=ego_transform.rotation.yaw)
            ))

            # 로깅
            if step % 20 == 0:
                progress = tracker.total_traveled / len(raceline) * 100
                print(f"Step {step:5d} | "
                      f"Speed: {speed*3.6:5.1f} km/h | "
                      f"Progress: {progress:5.1f}% | "
                      f"Lap: {tracker.lap_count} | "
                      f"a={acceleration:.3f}  δ={delta:.4f}")

            # 완주 체크
            if tracker.lap_count >= max_laps:
                print(f"\n🏁 {max_laps} lap(s) completed at step {step}!")
                break

            step += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        print("\n" + "=" * 50)
        print("RESULTS")
        print("=" * 50)
        print(f"  Laps completed : {tracker.lap_count}")
        print(f"  Total steps    : {step}")

        if len(speeds) > 0:
            s = np.array(speeds)
            print(f"  Speed  — avg: {s.mean()*3.6:.1f} km/h  "
                  f"max: {s.max()*3.6:.1f} km/h")

        if len(lateral_errors) > 0:
            le = np.array(lateral_errors)
            print(f"  Lateral error — mean: {le.mean():.3f} m  "
                  f"max: {le.max():.3f} m  "
                  f"RMS: {np.sqrt((le**2).mean()):.3f} m")

        if len(inference_times) > 0:
            it = np.array(inference_times)
            print(f"  Inference — mean: {it.mean():.1f} ms  "
                  f"p95: {np.percentile(it, 95):.1f} ms")

        # ── 제약 위반율 요약 출력 ───────────────────────────
        if drive_log:
            ay_viol   = sum(r['ay_violation']    for r in drive_log)
            kap_viol  = sum(r['kappa_violation'] for r in drive_log)
            n         = len(drive_log)
            print(f"  ay    violation rate : {ay_viol}/{n}  ({100*ay_viol/n:.1f}%)")
            print(f"  kappa violation rate : {kap_viol}/{n}  ({100*kap_viol/n:.1f}%)")

            log_path = 'drive_log.json'
            with open(log_path, 'w') as f:
                json.dump(drive_log, f)
            print(f"  Log saved → {log_path}")

        if timing_log:
            it = np.array([r['mpc_time_ms'] for r in timing_log])
            ct = np.array([r['calc_time_ms'] for r in timing_log])
            deadline = timing_log[0]['deadline_ms']
            miss = sum(1 for t in ct if t > deadline)
            print(f"  Inference — mean={it.mean():.1f} ms  max={it.max():.1f} ms")
            print(f"  Calc time — mean={ct.mean():.1f} ms  max={ct.max():.1f} ms")
            print(f"  Deadline ({deadline:.0f}ms) miss: {miss}/{len(timing_log)} ({100*miss/len(timing_log):.1f}%)")
            nn_log_path = '/workspace/plant2/carla_garage/nn_timing_log.json'
            with open(nn_log_path, 'w') as f:
                json.dump(timing_log, f)
            print(f"  Timing log saved → {nn_log_path}")

        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        vehicle.destroy()
        print("\nSimulation ended")


if __name__ == '__main__':
    run_racetrack(
        checkpoint_path=(
            '/workspace/plant2/ckpt/'
            'epoch=035_0608_val_loss_all=0.2819.ckpt'
        ),
        raceline_path=(
            '/workspace/plant2/carla_garage/routes/'
            'track01_centerline_mincurv8.pkl'
        ),
        town='Track01',
        max_laps=1,
    )
