"""
CF-KIST Racetrack Inference Agent (NPC version)
NPC 차량이 있는 레이싱 트랙에서 CF-KIST 모델로 주행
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

from lit_module_counterfactual import LitKIST_CF
from model_race_counterfactual import A_MAX, D_MAX
from pure_pursuit_controller import PurePursuitRacingController


CAR_TYPE = 1.0          # plant_variables.py class_nums['car']
BB_RANGE_FRONT = 70.0   # 전방 탐지 범위 (m) — 수집 코드와 동일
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
# CF-KIST Inference Agent
# ──────────────────────────────────────────────────────────

class CFKISTAgent:
    def __init__(self, checkpoint_path, device='cuda', mode='final'):
        """
        mode: 'final' → Phase-1+2 (u_final = u_inter + weighted_pert)  [기본]
              'inter' → Phase-1만 (u_inter, MPC-like proposal)         [비교군]
        Phase-2(candidate weighting)의 closed-loop 기여를 비교하기 위한 스위치.
        """
        assert mode in ('final', 'inter', 'hard'), f"mode must be 'final', 'inter', or 'hard', got {mode}"
        self.mode   = mode
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        print(f"Loading CF-KIST checkpoint: {checkpoint_path}")
        _mode_desc = {'final': 'Phase-1+2 soft', 'inter': 'Phase-1 only', 'hard': 'Phase-1+2 hard argmax'}
        print(f"  Control mode : {mode}  ({_mode_desc.get(mode, mode)})")
        self.lit = LitKIST_CF.load_from_checkpoint(
            checkpoint_path,
            map_location=self.device
        )
        self.lit.eval()
        self.lit.to(self.device)
        print(f"  Device : {self.device}")
        print(f"  Params : {sum(p.numel() for p in self.lit.parameters()):,}")

        self.wheelbase  = 3.0
        self.max_steer  = D_MAX   # 1.22 rad
        self.a_max      = 8.0     # 원복: 옛(0620) 체크포인트 학습값
        self.a_min      = -8.0
        self.target_len = 15

        self.hist_len    = self.lit.cfg.model.training.get("hist_len", 0)
        self.hist_buffer = deque(maxlen=self.hist_len) if self.hist_len > 0 else None

        # nogru 복제: 모델 출력이 이미 물리 단위 → denorm(ctrl_scale) 불필요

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
        return route  # (15, 2)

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

        # CF-KIST forward: (u_inter, traj_inter, traj_final, u_final, weighted_pert, weights)
        #   u_inter        : Phase-1 proposal (MPC 모방)        [물리 m/s², rad]
        #   u_final        : u_inter + weighted_pert (Phase-2)  [물리 m/s², rad]
        #   weighted_pert  : Σ softmax(w)·perturbation (보정량)
        #   weights        : (1, T, K) candidate 분포
        # mode='inter'면 Phase-1만, 'final'이면 Phase-1+2 사용.
        batch_no_npc = {k: v for k, v in batch.items() if k not in ('x_objs', 'idxs')}
        u_inter_nn, _, _, u_final_nn, _, _ = self.lit(batch_no_npc)

        u_inter, traj_inter, traj_final, u_final, weighted_pert, weights = self.lit(batch)

        if self.mode == 'inter':
            u_ctrl, u_ctrl_nn = u_inter, u_inter_nn
        elif self.mode == 'hard':
            # hard 선택: soft 가중합 대신 top 후보 1개의 perturbation만 적용 (희석 없이 full swerve)
            #   u_final = u_inter + perturbation[argmax(weights)]
            perts     = self.lit.model.perturbations                  # (K, 2) 물리단위
            hard_pert = perts[weights[0].argmax(dim=-1)].unsqueeze(0)  # (1, T, 2)
            u_ctrl    = u_inter + hard_pert
            u_ctrl_nn = u_inter_nn
        else:  # final (soft 가중합)
            u_ctrl, u_ctrl_nn = u_final, u_final_nn

        # nogru 복제: 모델 출력이 이미 물리 단위 [m/s², rad] (denorm 불필요)
        u_phys    = u_ctrl     # (1, T, 2)
        u_phys_nn = u_ctrl_nn

        a = u_phys[0, 0, 0].item()        # 가속도 (m/s²) — 원복: a[0] 직접
        k = u_phys[0, 0, 1].item()        # 조향각 (rad)

        if boxes is not None and len(boxes) > 0:
            a_no = u_phys_nn[0, 0, 0].item()
            k_no = u_phys_nn[0, 0, 1].item()
            da = abs(a - a_no)
            dk = abs(k - k_no)
            # 현재 step(t=0)에서 가장 높은 weight candidate 출력 (Phase-2 동작 확인)
            top_k = weights[0, 0].argmax().item()
            print(f"[NPC {len(boxes)}대] a={a:.3f}(Δ{da:.4f})  δ={k:.4f}(Δ{dk:.4f})  "
                  f"top_cand={top_k}(w={weights[0,0,top_k].item():.2f})  "
                  f"pert_abs={weighted_pert.abs().mean().item():.4f}  "
                  f"boxes[0]=(x={boxes[0][1]:.1f}m, y={boxes[0][2]:.1f}m)")

        # 시각화용 예측 궤적 (ego frame, 적용 control에 대응)
        viz_traj = (traj_inter if self.mode == 'inter' else traj_final)[0].detach().cpu().numpy()
        return a, k, viz_traj

    def ad_to_control(self, acceleration, delta, speed=None, target_speed=None):
        control = carla.VehicleControl()

        if speed is not None and target_speed is not None:
            if speed > target_speed:
                acceleration = -4.0

        delta = np.clip(delta, -self.max_steer, self.max_steer)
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


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def draw_prediction(world, ego_tf, heading, pred_traj, route):
    """예측 궤적(초록) vs raceline(흰색)을 CARLA 도로에 그림.
    초록이 NPC 근처서 흰색을 벗어나면 = 모델이 offset 예측 중 (차가 따라가는지 눈으로 비교)."""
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


def run_racetrack_cf(
    checkpoint_path,
    raceline_path,
    town='Track01',
    max_laps=1,
    max_steps=10000,
    mode='final',          # 'final'=Phase-1+2, 'inter'=Phase-1만 (비교군)
    viz=False,             # True면 예측 궤적(초록)+raceline(흰색)을 CARLA에 그림
):
    # ── CARLA 연결 ─────────────────────────────────────────
    client = carla.Client('localhost', 3000)
    # client = carla.Client('172.22.39.179', 3000)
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
    agent    = CFKISTAgent(checkpoint_path, mode=mode)

    bp_lib = world.get_blueprint_library()

    # ── Ego 스폰 ─────────────────────────────────────────
    # ego_bp = bp_lib.filter('vehicle.amg_racecar.amg_racecar')[0]
    ego_bp = bp_lib.filter('vehicle.tesla.model3')[0]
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
    # 수집 시나리오 #6 NPC2fast (ratio 0.55~0.80 = 회피 GT 최다) — in-distribution
    #   target = raceline_vel(위치) × ratio.  0.545 raceline~56m/s, 0.620 raceline~40m/s
    #   ratio~0.6 → ego(~150km/h)가 따라잡아 실제 추월/회피 발생
    npc_configs = [
        {'name': 'NPC1', 'progress': 0.53,'target_speed': 15.0, 'lookahead_base':  8.0, 'throttle_gain': 0.85},  # ~56×0.6 ≈120km/h
        # {'name': 'NPC2', 'progress': 0.56, 'target_speed': 26.0, 'lookahead_base': 10.0, 'throttle_gain': 0.90},  # ~40×0.65 ≈94km/h
        # {'name': 'NPC3', 'progress': 0.760, 'target_speed': 22.0, 'lookahead_base': 12.0, 'throttle_gain': 0.90}, # 시나리오#7 3대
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
    AY_MAX          = 30.0
    WHEELBASE       = agent.wheelbase
    dt              = settings.fixed_delta_seconds
    last_tick       = time.time()

    print(f"\n=== CF-KIST NPC Racing Start (max {max_laps} lap) ===\n")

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
                    # 곡률 기반 속도 governor (MPC get_reference와 정합)
                    #   MPC: v_safe = sqrt(ay_max/kappa) × 0.7  (ay_max=34)
                    #   추론은 MPC solve의 추가 ay 제약이 없으므로 안전계수를 0.6으로
                    #   더 보수적으로 (코너 과속 → 트랙 이탈 방지). preview도 늘려 일찍 감지.
                    preview_end   = min(12, len(lookahead_wps))
                    kappa_preview = max(abs(lookahead_wps[j]['curvature'])
                                        for j in range(preview_end))
                    kappa_preview = max(kappa_preview, 1e-4)
                    v_safe        = np.sqrt(34.0 / kappa_preview) * 0.5
                    target_speed  = float(min(raw_vel, v_safe))
                else:
                    target_speed = None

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
                frontal = sorted([b for b in boxes if len(b) >= 3 and b[0] == 1.0 and b[1] > 0],
                                 key=lambda b: b[1])   # 정면 NPC 가까운 순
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
                    # ── ego 위치 + offset 결정 + NPC (offset agent 분석용) ──
                    'ego_x':            float(ego_transform.location.x),
                    'ego_y':            float(ego_transform.location.y),
                    'offset':           getattr(agent, 'last_offset', None),        # Phase-2 offset 결정 (m)
                    'offset_probs':     getattr(agent, 'last_offset_probs', None),  # 후보별 확률
                    'npc_dist':         float(frontal[0][1]) if frontal else None,  # 최근접 정면 NPC 거리
                    'npc_lat':          float(frontal[0][2]) if frontal else None,  # 그 NPC 횡위치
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
            drive_path = f'drive_log_cf_{mode}.json'
            with open(drive_path, 'w') as f:
                json.dump(drive_log, f)
            print(f"  Log saved → {drive_path}")

        if timing_log:
            ct       = np.array([r['calc_time_ms'] for r in timing_log])
            it       = np.array([r['mpc_time_ms']  for r in timing_log])
            deadline = timing_log[0]['deadline_ms']
            miss     = sum(1 for t in ct if t > deadline)
            print(f"  Calc time — mean={ct.mean():.1f} ms  max={ct.max():.1f} ms")
            print(f"  Deadline ({deadline:.0f}ms) miss: {miss}/{len(timing_log)} ({100*miss/len(timing_log):.1f}%)")
            timing_path = f'/workspace/plant2/carla_garage/cf_npc_timing_log_{mode}.json'
            with open(timing_path, 'w') as f:
                json.dump(timing_log, f)
            print(f"  Timing log saved → cf_npc_timing_log_{mode}.json")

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
    parser.add_argument('--mode', choices=['final', 'inter', 'hard'], default='final',
                        help="final=Phase-1+2 soft, inter=Phase-1만, hard=top후보1개 argmax(희석X full swerve)")
    parser.add_argument('--ckpt', default=(
        '/workspace/plant2/PlanT/checkpoints/epoch=004_0628_3_val_loss_all=-0.0754.ckpt'   # weighting best
    ))
    parser.add_argument('--max_laps', type=int, default=1)
    parser.add_argument('--viz', action='store_true',
                        help="예측 궤적(초록)+raceline(흰색)을 CARLA 도로에 그림")
    args = parser.parse_args()

    run_racetrack_cf(
        checkpoint_path=args.ckpt,
        raceline_path=(
            '/workspace/plant2/carla_garage/routes/'
            'track01_centerline_mincurv8.pkl'   # 원복: 옛(object_v2) 체크포인트 학습 라인
        ),
        town='Track01',
        max_laps=args.max_laps,
        mode=args.mode,
        viz=args.viz,
    )
