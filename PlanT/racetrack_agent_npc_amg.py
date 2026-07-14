"""
KIST Racetrack Inference Agent (NPC version)
NPC 차량이 있는 레이싱 트랙에서 KIST 모델로 주행
"""

import sys
sys.path.insert(0, '/workspace/plant2/PlanT')
sys.path.insert(0, '/workspace/plant2/carla_garage')

import os
import carla
import numpy as np
import time
import pickle
import json
import torch
from collections import deque

from lit_module_nogru import LitHFLM
from pure_pursuit_controller import PurePursuitRacingController


CAR_TYPE = 1.0          # plant_variables.py class_nums['car']
BB_RANGE_FRONT = 100.0  # ★전방 100m★ — v3 box(100m) 학습과 일치 (70이면 추론서 NPC 늦게 봄 → 회피 지연)
BB_RANGE_SIDE  = 48.0   # 횡방향 탐지 범위 (m)


# ──────────────────────────────────────────────────────────
# Raceline Tracker
# ──────────────────────────────────────────────────────────

class RacelineTracker:
    def __init__(self, raceline):
        self.raceline = raceline
        self.n = len(raceline)
        self.last_waypoint_idx = 0
        self.total_traveled = 0
        self.lap_count = 0

    def get_lookahead_waypoints(self, ego_location, current_heading, lookahead=50):
        ego_x = ego_location.x
        ego_y = ego_location.y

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

        forward_diff = (best_idx - self.last_waypoint_idx) % self.n
        if forward_diff < self.n // 2:
            self.total_traveled += forward_diff

        if self.total_traveled >= self.n:
            self.lap_count += 1
            self.total_traveled -= self.n

        self.last_waypoint_idx = best_idx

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

        # ── AMG racecar 파라미터 (수집 MPC config와 일치) ──
        self.wheelbase  = 3.0242   # AMG (model_race_nogru WHEEL_BASE / MPC wheelbase와 동일)
        self.max_steer  = 1.22     # AMG max_steer_angle
        self.a_max      = 13.0     # AMG 실측 가속 (MPC a_max)
        self.a_min      = -20.0    # AMG 실측 제동 (MPC a_min)
        self.v_max      = 70.0     # AMG MPC v_max (target_speed 상한)
        # 조향 변화율 제한 (수집 L989-997과 일치): max_delta_step = max_steer·(0.05+0.15·v_ratio)
        self.prev_delta = 0.0      # 직전 적용 δ (rate limiter 상태)
        # route 점수 = 학습 wps_len과 자동 일치 (PlanT.yaml=15). 하드코딩(25) 금지 → 체크포인트 cfg에서 읽음
        self.target_len = self.lit.cfg.model.waypoints.wps_len   # 학습 wps_len과 자동 일치 (거리는 50m 유지)
        # NPC 응답 gain: u = no_npc + gain·(final − no_npc)  (counterfactual 증폭)
        #   0=blind(NPC무시)  1=정상  >1=회피 증폭 (작은 NPC효과 Δ0.02를 키움)
        self.npc_gain   = float(os.environ.get("KIST_NPC_GAIN", "1.0"))
        if self.npc_gain != 1.0:
            print(f"  ★ NPC 응답 gain = {self.npc_gain}  (0=blind, 1=정상, >1=회피증폭)")

        self.hist_len    = self.lit.cfg.model.training.get("hist_len", 30)
        self.hist_buffer = deque(maxlen=self.hist_len) if self.hist_len > 0 else None

    def build_route(self, local_wps, target_dist=50.0):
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
        return route  # (target_len, 2)

    def push_state(self, x, y, theta, speed):
        if self.hist_buffer is not None:
            self.hist_buffer.append((x, y, theta, speed))

    def _compute_hist_traj(self, cur_x, cur_y, cur_theta):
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
        while len(hist_traj) < self.hist_len:
            hist_traj.insert(0, [0.0, 0.0, 0.0, 0.0])
        return hist_traj

    @torch.no_grad()
    def predict(self, speed, route, cur_x=None, cur_y=None, cur_theta=None,
                target_speed=None, boxes=None):
        """
        boxes: list of [type, pos_x, pos_y, yaw_deg, speed_kmh, width, length]
               ego frame 기준 NPC 바운딩박스 — dataset_race_ak.py sample['input']과 동일
        """
        batch = {
            'route': torch.tensor(route, dtype=torch.float32).unsqueeze(0).to(self.device),
            'input_ego_speed': torch.tensor([speed], dtype=torch.float32).to(self.device),
        }
        if target_speed is not None:
            batch['target_speed'] = torch.tensor(
                [target_speed], dtype=torch.float32
            ).to(self.device)

        if self.hist_len > 0 and cur_x is not None and len(self.hist_buffer) > 0:
            hist_traj = self._compute_hist_traj(cur_x, cur_y, cur_theta)
            batch['hist_traj'] = torch.tensor(
                hist_traj, dtype=torch.float32
            ).unsqueeze(0).to(self.device)   # (1, K, 4)

        if boxes is not None and len(boxes) > 0:
            # generate_batch() 포맷과 동일: index 0은 padding, 이후 객체
            x_objs_list = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] + boxes
            n = len(boxes)
            idxs = torch.zeros((1, n), dtype=torch.int32)
            idxs[0, :n] = torch.arange(1, n + 1, dtype=torch.int32)
            batch['x_objs'] = torch.tensor(x_objs_list, dtype=torch.float32).to(self.device)
            batch['idxs'] = idxs.to(self.device)

        # NPC 없을 때 출력 (기준값)
        batch_no_npc = {k: v for k, v in batch.items() if k not in ('x_objs', 'idxs')}
        # ★2-stage final head(3번째 반환) 사용★ — PlanT.yaml final_loss_weight=1.0로 학습된 최종 헤드
        #   model forward 반환순서: (pred_inter, pred_traj, pred_final, None)
        _, _, pred_no_npc, _ = self.lit(batch_no_npc)          # 기준(final head)

        _, pred_traj, pred_final, _ = self.lit(batch)   # final head + pred_traj(inter rollout, viz용)

        # counterfactual NPC 응답 증폭: 모델은 회피 "방향"은 맞춤(93~98%), "크기"만 작음(Δ~0.02)
        #   → no_npc 기준에서 NPC가 만든 변화를 gain배 → 작은 회피를 키운다
        a_f = pred_final[0, 0, 0].item();  k_f = pred_final[0, 0, 1].item()
        a_n = pred_no_npc[0, 0, 0].item(); k_n = pred_no_npc[0, 0, 1].item()
        a = a_n + self.npc_gain * (a_f - a_n)
        k = k_n + self.npc_gain * (k_f - k_n)

        if boxes is not None and len(boxes) > 0:
            a_no  = pred_no_npc[0, 0, 0].item()
            k_no  = pred_no_npc[0, 0, 1].item()
            da = abs(a - a_no)
            dk = abs(k - k_no)
            print(f"[NPC {len(boxes)}대] a={a:.3f}(Δ{da:.4f})  δ={k:.4f}(Δ{dk:.4f})  "
                  f"boxes[0]=(x={boxes[0][1]:.1f}m, y={boxes[0][2]:.1f}m)")

        viz_traj = pred_traj[0].detach().cpu().numpy()   # (T,2) 예측궤적 — CARLA viz(초록)용
        return a, k, viz_traj

    def ad_to_control(self, acceleration, delta, speed=None, target_speed=None):
        control = carla.VehicleControl()

        if speed is not None and target_speed is not None:
            if speed > target_speed:
                acceleration = -4.0

        delta = np.clip(delta, -self.max_steer, self.max_steer)

        # ── 조향 변화율 제한 (수집 L989-997과 동일) ──
        #   저속일수록 보수적(출발 튐 방지): max_delta_step = max_steer·(0.05 + 0.15·v_ratio)
        if speed is not None:
            v_ratio = float(np.clip(speed / self.v_max, 0.0, 1.0))
            max_delta_step = self.max_steer * (0.05 + 0.15 * v_ratio)
            delta = float(np.clip(delta,
                                  self.prev_delta - max_delta_step,
                                  self.prev_delta + max_delta_step))
        self.prev_delta = delta

        control.steer = float(delta / self.max_steer)

        if acceleration > 0:
            control.throttle = float(np.clip(acceleration / self.a_max, 0.0, 1.0))
            control.brake    = 0.0
        else:
            control.throttle = 0.0
            brake_linear = float(np.clip(-acceleration / abs(self.a_min), 0.0, 1.0))
            control.brake = float(brake_linear ** 0.5)

        return control


# ──────────────────────────────────────────────────────────
# Bounding Box 계산 (ego frame, dataset과 동일한 포맷)
# ──────────────────────────────────────────────────────────

def get_npc_boxes(world, ego_vehicle, ego_transform):
    """
    주변 NPC 차량을 ego frame으로 변환하여 반환.
    포맷: [type, pos_x, pos_y, yaw_deg, speed_kmh, width, length]
    dataset_race_ak.py input_objects와 동일.
    """
    ego_yaw = np.deg2rad(ego_transform.rotation.yaw)
    ego_loc = ego_transform.location
    cos_h   = np.cos(ego_yaw)
    sin_h   = np.sin(ego_yaw)

    boxes = []
    for actor in world.get_actors().filter('vehicle.*'):
        if actor.id == ego_vehicle.id:
            continue

        v_tf  = actor.get_transform()
        v_vel = actor.get_velocity()

        dx = v_tf.location.x - ego_loc.x
        dy = v_tf.location.y - ego_loc.y
        rel_x =  cos_h * dx + sin_h * dy
        rel_y = -sin_h * dx + cos_h * dy

        if not (0.0 < rel_x < BB_RANGE_FRONT and abs(rel_y) < BB_RANGE_SIDE):
            continue

        rel_yaw_deg = np.rad2deg(
            np.arctan2(np.sin(np.deg2rad(v_tf.rotation.yaw) - ego_yaw),
                       np.cos(np.deg2rad(v_tf.rotation.yaw) - ego_yaw))
        )
        speed_kmh = np.linalg.norm([v_vel.x, v_vel.y, v_vel.z]) * 3.6
        ext    = actor.bounding_box.extent
        width  = ext.y * 2
        length = ext.x * 2

        boxes.append([CAR_TYPE, rel_x, rel_y, rel_yaw_deg, speed_kmh, width, length])

    return boxes


# ──────────────────────────────────────────────────────────
# Raceline 로드 / NPC 스폰 헬퍼
# ──────────────────────────────────────────────────────────

def load_raceline(filepath):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)

    raceline  = data['raceline']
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
    print(f"Raceline: {len(raceline)} waypoints  yaw_offset={np.rad2deg(yaw_offset):.2f}°")
    return raceline


def spawn_vehicle_at_raceline(world, raceline, blueprint, progress=0.0, name="Vehicle"):
    idx     = min(int(progress * len(raceline)), len(raceline) - 1)
    wp      = raceline[idx]
    road_wp = world.get_map().get_waypoint(
        carla.Location(x=wp['x'], y=wp['y'], z=0.0), project_to_road=True
    )
    spawn_z = road_wp.transform.location.z + 0.3 if road_wp else 0.3
    tf = carla.Transform(
        carla.Location(x=wp['x'], y=wp['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(wp['yaw']))
    )
    vehicle = world.try_spawn_actor(blueprint, tf)
    if vehicle is None:
        tf.location.z += 2.0
        vehicle = world.try_spawn_actor(blueprint, tf)
    if vehicle:
        print(f"  {name} spawned at {progress*100:.1f}% (Z={spawn_z:.1f}m)")
    else:
        print(f"  Failed to spawn {name}")
    return vehicle


def draw_prediction(world, ego_tf, heading, pred_traj, route):
    """예측궤적(초록) vs raceline(흰색)을 CARLA 도로에 그림.
    초록이 NPC 근처서 흰색을 벗어나면 = 모델이 회피 예측 중 (차가 따라가는지 눈으로 비교)."""
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    ex, ey, ez = ego_tf.location.x, ego_tf.location.y, ego_tf.location.z
    dbg = world.debug
    def to_world(tx, ty):
        return carla.Location(x=ex + cos_h * tx - sin_h * ty,
                              y=ey + sin_h * tx + cos_h * ty,
                              z=ez + 0.5)
    for p in route:
        dbg.draw_point(to_world(p[0], p[1]), size=0.05,
                       color=carla.Color(220, 220, 220), life_time=0.15)
    for p in pred_traj:
        dbg.draw_point(to_world(p[0], p[1]), size=0.09,
                       color=carla.Color(0, 255, 0), life_time=0.15)


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def run_racetrack_npc(
    checkpoint_path,
    raceline_path,
    town='Track01',
    max_laps=1,
    max_steps=10000,
    viz=False,             # True면 예측궤적(초록)+raceline(흰색)을 CARLA에 그림
):
    # ── CARLA 연결 ─────────────────────────────────────────
    client = carla.Client('localhost', 3000)
    client.set_timeout(10.0)
    try:
        world = client.load_world(town)
    except RuntimeError:
        world = client.get_world()
        print(f"Using existing world: {world.get_map().name}")

    settings = world.get_settings()
    settings.synchronous_mode    = True
    settings.fixed_delta_seconds = 0.05   # 데이터 프레임 간격(0.05s)과 일치 — hist_traj 시간축 정합
    world.apply_settings(settings)

    # 잔류 vehicle 정리
    for actor in world.get_actors().filter('vehicle.*'):
        actor.destroy()
    world.tick()

    # ── Raceline & 모델 로드 ──────────────────────────────
    raceline = load_raceline(raceline_path)
    agent    = KISTAgent(checkpoint_path)

    bp_lib = world.get_blueprint_library()

    # ── Ego 스폰 ─────────────────────────────────────────
    # ego_bp = bp_lib.filter('vehicle.tesla.model3')[0]
    ego_bp = bp_lib.filter('vehicle.amg_racecar.amg_racecar')[0]
    if ego_bp.has_attribute('role_name'):
        ego_bp.set_attribute('role_name', 'hero')

    vehicle = spawn_vehicle_at_raceline(world, raceline, ego_bp, progress=0.5, name="Ego")
    if vehicle is None:
        raise RuntimeError("Failed to spawn ego vehicle")

    # ── NPC 스폰 (Pure Pursuit) ───────────────────────────
    npc_bp = bp_lib.find('vehicle.audi.a2')
    # target_speed는 PurePursuitRacingController에 m/s로 전달됨
    # 수집 코드와 동일: target = raceline_velocity × ratio
    #   NPC1 (0.57): 57.1 m/s × 0.25 = 14.3 m/s
    #   NPC2 (0.63): 39.5 m/s × 0.35 = 13.8 m/s
    #   NPC3 (0.70): 26.0 m/s × 0.45 = 11.7 m/s
    npc_configs = [
        # {'name': 'NPC1', 'progress': 0.54, 'target_speed': 30.0, 'lookahead_base':  8.0, 'throttle_gain': 0.85}
        # {'name': 'NPC2', 'progress': 0.70, 'target_speed': 13.8, 'lookahead_base': 10.0, 'throttle_gain': 0.90},
        # {'name': 'NPC3', 'progress': 0.75, 'target_speed': 11.7, 'lookahead_base': 12.0, 'throttle_gain': 0.90},
    ]

    npc_controllers = []
    for cfg in npc_configs:
        npc_vehicle = spawn_vehicle_at_raceline(
            world, raceline, npc_bp,
            progress=cfg['progress'], name=cfg['name']
        )
        if npc_vehicle:
            pp = PurePursuitRacingController(npc_vehicle, raceline, config={
                'target_speed':   cfg['target_speed'],
                'lookahead_base': cfg['lookahead_base'],
                'throttle_gain':  cfg['throttle_gain'],
            })
            pp.closest_idx = int(cfg['progress'] * len(raceline))
            npc_controllers.append(pp)

    print(f"\nEgo + {len(npc_controllers)} NPCs spawned")

    # 착지 대기
    print("Waiting for vehicles to settle...")
    for _ in range(30):
        world.tick()
    print(f"  Ego Z: {vehicle.get_location().z:.2f}m")

    # Tracker 초기화
    tracker   = RacelineTracker(raceline)
    spawn_loc = vehicle.get_transform().location
    xy        = np.array([[wp['x'], wp['y']] for wp in raceline])
    dists     = np.sqrt((xy[:, 0] - spawn_loc.x) ** 2 + (xy[:, 1] - spawn_loc.y) ** 2)
    tracker.last_waypoint_idx = int(np.argmin(dists))
    print(f"Tracker init: waypoint {tracker.last_waypoint_idx}")

    spectator = world.get_spectator()

    # GPU 워밍업
    _dummy_route = np.zeros((agent.target_len, 2), dtype=np.float32)
    agent.predict(0.0, _dummy_route)

    # ── 루프 변수 ─────────────────────────────────────────
    speeds          = []
    lateral_errors  = []
    inference_times = []
    drive_log       = []
    timing_log      = []
    acceleration    = 0.0
    delta           = 0.0
    target_speed    = None
    control         = carla.VehicleControl()
    boxes           = []
    step            = 0
    AY_MAX          = 20.0   # AMG 실측 횡가속 피크 19.96 (수집 config ay_max/a_lat_max=20.0)
    WHEELBASE       = agent.wheelbase
    dt              = settings.fixed_delta_seconds
    last_tick       = time.time()

    print(f"\n=== KIST NPC Racing Start (max {max_laps} lap) ===\n")

    try:
        while step < max_steps:
            current_time = time.time()
            elapsed = current_time - last_tick
            if elapsed < dt:
                time.sleep(dt - elapsed)
            last_tick = time.time()

            world.tick()
            t_after_tick = time.perf_counter()

            ego_transform   = vehicle.get_transform()
            ego_velocity    = vehicle.get_velocity()
            speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])
            speeds.append(speed)
            current_heading = np.deg2rad(ego_transform.rotation.yaw)

            # NPC step
            for pp in npc_controllers:
                try:
                    pp.step()
                except Exception:
                    pass

            # 10 Hz 추론
            if step % 2 == 0:
                lookahead_wps, route_idx = tracker.get_lookahead_waypoints(
                    ego_transform.location, current_heading, lookahead=50
                )
                route = agent.build_route(lookahead_wps)

                raw_vel = raceline[route_idx].get('velocity', None)
                if raw_vel is not None:
                    preview_end   = min(5, len(lookahead_wps))
                    kappa_preview = max(abs(lookahead_wps[j]['curvature'])
                                        for j in range(preview_end))
                    kappa_preview = max(kappa_preview, 1e-4)
                    # 곡률캡: sqrt(ay_max / kappa) * 0.7.  AMG 수집 config ay_max=20.0(a_lat_max=20).
                    #   이전 34.0(Tesla)은 AMG서 곡선 과속 → 마찰한계 초과/OOD.
                    target_speed  = float(min(raw_vel, np.sqrt(AY_MAX / kappa_preview) * 0.7))
                else:
                    # raceline 속도 없으면 현재속도 (수집 fallback과 동일, target_speed 토큰 누락 방지)
                    target_speed = float(speed)

                # ★취득 GT 재현: ref_traj[3,0]는 k=0에서 현재속도로 클램프됨 (controller line 495).
                #   데이터 실측: target_speed ≈ speed (100% within 2m/s, target>speed 0%).
                #   pkl 원본 고속(최대 217km/h)을 그대로 넣으면 학습분포 밖(OOD) → 현재속도로 캡.
                #   이 min(raceline_cap, speed) 형태는 governor도 올바르게 만듦(코너 과속 시에만 제동).
                target_speed = float(min(target_speed, max(speed, 0.0)))

                cur_x     = ego_transform.location.x
                cur_y     = ego_transform.location.y
                cur_theta = current_heading

                boxes = get_npc_boxes(world, vehicle, ego_transform)

                t0 = time.perf_counter()
                acceleration, delta, pred_traj = agent.predict(
                    speed, route,
                    cur_x=cur_x, cur_y=cur_y, cur_theta=cur_theta,
                    target_speed=target_speed,
                    boxes=boxes if boxes else None,
                )
                if viz:
                    draw_prediction(world, ego_transform, current_heading, pred_traj, route)
                inference_times.append((time.perf_counter() - t0) * 1000)

                control = agent.ad_to_control(
                    acceleration, delta, speed=speed, target_speed=target_speed
                )

                kappa     = np.tan(delta) / WHEELBASE
                ay        = speed ** 2 * abs(kappa)
                kappa_max = AY_MAX / max(speed ** 2, 0.01)

                closest_wp = raceline[route_idx]
                dx      = ego_transform.location.x - closest_wp['x']
                dy      = ego_transform.location.y - closest_wp['y']
                wp_yaw  = closest_wp['yaw']
                lat_err = abs(-np.sin(wp_yaw) * dx + np.cos(wp_yaw) * dy)
                lateral_errors.append(lat_err)

                progress = tracker.total_traveled / len(raceline) * 100
                drive_log.append({
                    'step':             step,
                    'progress':         float(progress),
                    'speed_kmh':        float(speed * 3.6),
                    'acceleration':     float(acceleration),
                    'delta_rad':        float(delta),
                    'kappa':            float(kappa),
                    'ay':               float(ay),
                    'ay_violation':     bool(ay > AY_MAX),
                    'kappa_violation':  bool(abs(kappa) > kappa_max),
                    'lateral_error':    float(lat_err),
                    'num_npc_boxes':    len(boxes),
                    'target_speed_kmh': float(target_speed * 3.6) if target_speed else None,
                })

            vehicle.apply_control(control)

            # 20Hz로 상태 저장
            agent.push_state(
                ego_transform.location.x,
                ego_transform.location.y,
                current_heading,
                speed
            )

            if step % 2 == 0:
                t_apply      = time.perf_counter()
                calc_time_ms = (t_apply - t_after_tick) * 1000
                inf_time_ms  = inference_times[-1] if inference_times else 0.0
                accel_vec    = vehicle.get_acceleration()
                ay_meas      = (-np.sin(current_heading) * accel_vec.x
                                + np.cos(current_heading) * accel_vec.y)
                timing_log.append({
                    'step':          step,
                    'sim_time_s':    float(step * dt),
                    'calc_time_ms':  float(calc_time_ms),
                    'mpc_time_ms':   float(inf_time_ms),
                    'deadline_ms':   float(dt * 1000),
                    'speed_kmh':     float(speed * 3.6),
                    'ref_vel_kmh':   float(target_speed * 3.6) if target_speed else float(speed * 3.6),
                    'delta_deg':     float(np.rad2deg(delta)),
                    'ay_ms2':        float(ay_meas),
                    'ay_max':        AY_MAX,
                    'num_npc_boxes': len(boxes),
                })

            spectator.set_transform(carla.Transform(
                ego_transform.location
                + carla.Location(z=5)
                + carla.Location(
                    x=-10 * np.cos(np.deg2rad(ego_transform.rotation.yaw)),
                    y=-10 * np.sin(np.deg2rad(ego_transform.rotation.yaw))
                ),
                carla.Rotation(pitch=-15, yaw=ego_transform.rotation.yaw)
            ))

            if step % 20 == 0:
                progress = tracker.total_traveled / len(raceline) * 100
                print(f"Step {step:5d} | "
                      f"Speed: {speed*3.6:5.1f} km/h | "
                      f"Progress: {progress:5.1f}% | "
                      f"Lap: {tracker.lap_count} | "
                      f"NPCs in range: {len(boxes)} | "
                      f"a={acceleration:.3f}  δ={delta:.4f}")

            if tracker.lap_count >= max_laps:
                print(f"\n  {max_laps} lap(s) completed at step {step}!")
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

        if speeds:
            s = np.array(speeds)
            print(f"  Speed — avg: {s.mean()*3.6:.1f} km/h  max: {s.max()*3.6:.1f} km/h")

        if lateral_errors:
            le = np.array(lateral_errors)
            print(f"  Lateral error — mean: {le.mean():.3f} m  "
                  f"max: {le.max():.3f} m  "
                  f"RMS: {np.sqrt((le**2).mean()):.3f} m")

        if inference_times:
            it = np.array(inference_times)
            print(f"  Inference — mean: {it.mean():.1f} ms  p95: {np.percentile(it, 95):.1f} ms")

        if drive_log:
            ay_viol  = sum(r['ay_violation']   for r in drive_log)
            kap_viol = sum(r['kappa_violation'] for r in drive_log)
            n        = len(drive_log)
            print(f"  ay violation rate    : {ay_viol}/{n} ({100*ay_viol/n:.1f}%)")
            print(f"  kappa violation rate : {kap_viol}/{n} ({100*kap_viol/n:.1f}%)")
            with open('drive_log_npc.json', 'w') as f:
                json.dump(drive_log, f)
            print("  Log saved → drive_log_npc.json")

        if timing_log:
            ct       = np.array([r['calc_time_ms'] for r in timing_log])
            it       = np.array([r['mpc_time_ms']  for r in timing_log])
            deadline = timing_log[0]['deadline_ms']
            miss     = sum(1 for t in ct if t > deadline)
            print(f"  Calc time — mean={ct.mean():.1f} ms  max={ct.max():.1f} ms")
            print(f"  Deadline ({deadline:.0f}ms) miss: {miss}/{len(timing_log)} ({100*miss/len(timing_log):.1f}%)")
            with open('/workspace/plant2/carla_garage/nn_npc_timing_log.json', 'w') as f:
                json.dump(timing_log, f)
            print("  Timing log saved → nn_npc_timing_log.json")

        try:
            settings.synchronous_mode    = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)
        except Exception:
            pass

        try:
            vehicle.destroy()
        except Exception:
            pass

        for pp in npc_controllers:
            try:
                pp.vehicle.destroy()
            except Exception:
                pass

        print("\nSimulation ended")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default=(
        '/workspace/plant2/PlanT/checkpoints/epoch=047_phase1v3h25_629_val_loss_all=1.8839.ckpt'
    ))
    parser.add_argument('--viz', action='store_true',
                        help='예측궤적(초록)+raceline(흰색)을 CARLA 3D에 그림')
    parser.add_argument('--max_laps', type=int, default=1)
    args = parser.parse_args()
    run_racetrack_npc(
        checkpoint_path=args.ckpt,
        raceline_path=(
            '/workspace/plant2/carla_garage/routes/'
            'track01_centerline_mincurv7.pkl'   # AMG v2/v3 학습라인과 일치 (mincurv8은 0.67m OOD)
        ),
        town='Track01',
        max_laps=args.max_laps,
        viz=args.viz,
    )
