"""
Town04 Racing with MPC Control Agent + NPC Objects
- NPC 차량을 CARLA에 스폰
- 매 스텝마다 주변 객체 감지 → PlanT 모델 인풋에 포함
- 데이터셋 취득(mpc_collect_multi_scenario_object.py)과 동일한 방식
"""

import sys
sys.path.append('/workspace/plant2/carla_garage')

import carla
import numpy as np
import time
import pickle
from mpc_control_agent import MPCControlAgent
from pure_pursuit_controller import PurePursuitRacingController


# ==================== 객체 감지 유틸 ====================

CLASS_ID = {
    'car': 1,
}
BB_RADIUS = 0.0         # 후방 제외 (학습 데이터와 동일)
BB_RADIUS_FRONT = 70.0  # 전방 70m (학습 데이터와 동일)


def get_relative_transform(ego_matrix, target_matrix):
    ego_inv = np.linalg.inv(ego_matrix)
    target_pos_h = np.append(target_matrix[:3, 3], 1.0)
    rel = ego_inv @ target_pos_h
    return rel[:3]


def normalize_angle(angle):
    while angle > np.pi:
        angle -= 2.0 * np.pi
    while angle < -np.pi:
        angle += 2.0 * np.pi
    return angle


def get_bounding_boxes(world, ego_vehicle, debug=False):
    """
    데이터셋 취득 코드와 동일한 방식으로 주변 객체를 PlanT 포맷으로 반환
    mpc_control_agent.py의 bounding_boxes 포맷:
        [{'class_id', 'position', 'yaw'(deg), 'speed'(m/s), 'extent'}, ...]
    """
    boxes = []

    ego_transform = ego_vehicle.get_transform()
    ego_matrix = np.array(ego_transform.get_matrix())
    ego_location = ego_transform.location
    ego_yaw = np.deg2rad(ego_transform.rotation.yaw)

    actors = world.get_actors()

    # 차량
    for vehicle in actors.filter('*vehicle*'):
        if vehicle.id == ego_vehicle.id:
            continue

        v_loc = vehicle.get_location()
        v_transform = vehicle.get_transform()
        v_matrix = np.array(v_transform.get_matrix())

        # 전방 100m / 후방·측방 50m (PlanT 원본 in_range와 동일)
        rel = get_relative_transform(ego_matrix, v_matrix)
        rx, ry, rz = rel
        dist3d = np.linalg.norm([rx, ry, rz])

        if debug:
            v_velocity = vehicle.get_velocity()
            v_speed = np.linalg.norm([v_velocity.x, v_velocity.y, v_velocity.z])
            reason = []
            if rx <= 0.0:
                reason.append(f"rx={rx:.1f}(behind)")
            elif rx >= BB_RADIUS_FRONT:
                reason.append(f"rx={rx:.1f}(>range)")
            if abs(ry) >= 50.0:
                reason.append(f"|ry|={abs(ry):.1f}(>50)")
            tag = "SKIP" if reason else "OK"
            print(f"  [DBG] NPC id={vehicle.id} {tag}: {', '.join(reason) if reason else f'rx={rx:.1f} ry={ry:.1f}'}"
                  f" | dist={dist3d:.1f}m rx={rx:.1f} ry={ry:.1f} rz={rz:.1f}"
                  f" | world=({v_loc.x:.1f},{v_loc.y:.1f},{v_loc.z:.1f})"
                  f" ego=({ego_location.x:.1f},{ego_location.y:.1f},{ego_location.z:.1f})"
                  f" spd={v_speed:.1f}m/s")

        if not (0.0 < rx < BB_RADIUS_FRONT and
                abs(ry) < 50.0 and abs(rz) < 50.0):
            continue
        v_velocity = vehicle.get_velocity()
        v_extent = vehicle.bounding_box.extent

        relative_pos = get_relative_transform(ego_matrix, v_matrix)
        relative_yaw = normalize_angle(np.deg2rad(v_transform.rotation.yaw) - ego_yaw)
        v_speed = np.linalg.norm([v_velocity.x, v_velocity.y, v_velocity.z])

        boxes.append({
            'class_id': CLASS_ID['car'],
            'position': [relative_pos[0], relative_pos[1], relative_pos[2]],
            'yaw': np.rad2deg(relative_yaw),
            'speed': v_speed,
            'extent': [v_extent.x, v_extent.y, v_extent.z],
        })

    return boxes


# ==================== Raceline 로드 ====================

def load_raceline(filename):
    with open(filename, 'rb') as f:
        data = pickle.load(f)

    raceline = data['raceline']
    metadata = data.get('metadata', {})

    # yaw offset 계산 (town04_agent.py와 동일)
    first_wp = raceline[0]
    second_wp = raceline[1]
    dx = second_wp['x'] - first_wp['x']
    dy = second_wp['y'] - first_wp['y']
    actual_yaw = np.arctan2(dy, dx)
    yaw_offset = actual_yaw - first_wp['yaw']
    yaw_offset = np.arctan2(np.sin(yaw_offset), np.cos(yaw_offset))

    for wp in raceline:
        wp['yaw_original'] = wp['yaw']
        wp['yaw'] = np.arctan2(np.sin(wp['yaw'] + yaw_offset), np.cos(wp['yaw'] + yaw_offset))

    velocities = [wp['velocity'] for wp in raceline]
    print(f"Loaded raceline: {len(raceline)} waypoints")
    print(f"  Method: {metadata.get('method', 'unknown')}")
    print(f"  Velocity: {min(velocities):.1f} - {max(velocities):.1f} m/s")

    return raceline


# ==================== Route 계산 ====================

def get_lookahead_waypoints(ego_transform, raceline, raceline_xy, last_idx,
                             target_len=15, lookahead=50):
    ego_x = ego_transform.location.x
    ego_y = ego_transform.location.y
    ego_yaw = np.deg2rad(ego_transform.rotation.yaw)

    # 취득 코드(mpc_race_controller_object.py)와 동일한 방식
    n = len(raceline)
    distances = np.sqrt((raceline_xy[:, 0] - ego_x)**2 + (raceline_xy[:, 1] - ego_y)**2)
    raw_closest = int(np.argmin(distances))

    # raw_closest 주변 창 탐색
    start = raw_closest - 5
    candidates = [(start + j) % n for j in range(35)]

    # current_heading 기준 전방 필터 (진행방향 앞에 있는 것만)
    forward = [
        i for i in candidates
        if (raceline_xy[i, 0] - ego_x) * np.cos(ego_yaw) +
           (raceline_xy[i, 1] - ego_y) * np.sin(ego_yaw) > 0
    ]
    if forward:
        candidates = forward

    closest_idx = min(candidates, key=lambda i: distances[i])

    cos_yaw = np.cos(ego_yaw)
    sin_yaw = np.sin(ego_yaw)

    local_wps = []
    for i in range(1, lookahead + 1):
        idx = (closest_idx + i) % len(raceline)
        wp = raceline[idx]
        dx = wp['x'] - ego_x
        dy = wp['y'] - ego_y
        local_x =  cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        local_wps.append([local_x, local_y])

    local_wps = np.array(local_wps)
    dists_cum = np.cumsum(
        np.concatenate([[0.0], np.linalg.norm(np.diff(local_wps, axis=0), axis=1)])
    )
    sample_dists = np.linspace(0.0, min(50.0, dists_cum[-1]), target_len)
    route = np.array([
        [np.interp(d, dists_cum, local_wps[:, 0]),
         np.interp(d, dists_cum, local_wps[:, 1])]
        for d in sample_dists
    ])
    # velocity_scale=0.8 적용 (학습 데이터: ref_traj[3,0] = raceline_vel * 0.8)
    target_speed = raceline[closest_idx]['velocity'] * 0.8

    return route, closest_idx, target_speed


# ==================== NPC 스폰 ====================

def spawn_npcs(world, raceline, npc_configs, ego_vehicle):
    """
    npc_configs: list of dict
        {'progress': 0.0~1.0, 'target_speed': m/s, 'lookahead_base': m, 'throttle_gain': float}
    """
    bp_lib = world.get_blueprint_library()
    npc_bp = bp_lib.find('vehicle.audi.a2')
    world_map = world.get_map()
    npc_controllers = []

    ego_z = ego_vehicle.get_transform().location.z  # ego 층 기준 (취득 코드와 동일)

    for i, cfg in enumerate(npc_configs):
        idx = int(cfg['progress'] * len(raceline)) % len(raceline)
        wp = raceline[idx]
        road_wp = world_map.get_waypoint(
            carla.Location(x=wp['x'], y=wp['y'], z=ego_z), project_to_road=True
        )
        spawn_z = road_wp.transform.location.z + 1.0 if road_wp else ego_z + 1.0
        spawn_tf = carla.Transform(
            carla.Location(x=wp['x'], y=wp['y'], z=spawn_z),
            carla.Rotation(yaw=np.rad2deg(wp['yaw']))
        )
        npc_vehicle = world.try_spawn_actor(npc_bp, spawn_tf)
        if npc_vehicle is None:
            spawn_tf.location.z += 2.0
            npc_vehicle = world.try_spawn_actor(npc_bp, spawn_tf)

        if npc_vehicle:
            pp = PurePursuitRacingController(npc_vehicle, raceline, config={
                'target_speed': cfg['target_speed'],
                'lookahead_base': cfg.get('lookahead_base', 8.0),
                'throttle_gain': cfg.get('throttle_gain', 0.7),
            })
            npc_controllers.append(pp)
            print(f"  NPC{i+1} spawned: progress={cfg['progress']*100:.1f}%, "
                  f"target={cfg['target_speed']*3.6:.0f} km/h")
        else:
            print(f"  NPC{i+1} spawn failed")

    return npc_controllers


# ==================== Main ====================

def run_town04_racing_npc():

    # -------------------- 설정 --------------------
    CHECKPOINT_PATH = "/workspace/plant2/PlanT/checkpoints/epoch=041_0421_val_loss_all=0.0005.ckpt"
    RACELINE_PATH   = "/workspace/plant2/carla_garage/routes/town04_raceline_mincurv13_1.pkl"

    # NPC 설정: 없으면 [] 로
    # progress: 절대 raceline 진행률 (0.0~1.0)
    #   0.020 → idx~30 (자차 바로 앞, 약 40m)
    #   0.040 → idx~60 (약 80m 앞)
    #   0.060 → idx~90 (약 120m 앞, 초기엔 탐지 불가)
    # target_speed: 학습 데이터 기준 50~100 km/h (13.9~27.8 m/s)
    NPC_CONFIGS = [
        {'progress': 0.020, 'target_speed': 40.0, 'lookahead_base': 8.0, 'throttle_gain': 0.7}  # ~72 km/h
        # {'progress': 0.040, 'target_speed': 40.0, 'lookahead_base': 8.0, 'throttle_gain': 0.7},  # ~72 km/h
        # {'progress': 0.060, 'target_speed': 40.0, 'lookahead_base': 8.0, 'throttle_gain': 0.7}  # ~72 km/h
    ]
    # ----------------------------------------------

    # CARLA 연결
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.load_world('Town04', carla.MapLayer.NONE)
    world.unload_map_layer(carla.MapLayer.Foliage)
    world.unload_map_layer(carla.MapLayer.Buildings)
    world.unload_map_layer(carla.MapLayer.ParkedVehicles)
    world.unload_map_layer(carla.MapLayer.Props)
    world.unload_map_layer(carla.MapLayer.StreetLights)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    # Raceline 로드
    raceline = load_raceline(RACELINE_PATH)
    raceline_xy = np.array([[wp['x'], wp['y']] for wp in raceline])

    # Ego 스폰 (데이터셋 취득과 동일한 base_start_idx=13)
    bp_lib = world.get_blueprint_library()
    vehicle_bp = bp_lib.filter('vehicle.tesla.model3')[0]
    EGO_START_IDX = 13
    first_wp = raceline[EGO_START_IDX]

    map_obj = world.get_map()
    road_wp = map_obj.get_waypoint(
        carla.Location(x=first_wp['x'], y=first_wp['y'], z=0.0),
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )
    spawn_z = road_wp.transform.location.z + 1.0 if road_wp else 1.5

    spawn_transform = carla.Transform(
        carla.Location(x=first_wp['x'], y=first_wp['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(first_wp['yaw']))
    )

    vehicle = None
    for attempt in range(5):
        spawn_transform.location.z = spawn_z + 0.5 * attempt
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
        if vehicle is not None:
            print(f"Ego spawned (attempt {attempt+1})")
            break
    if vehicle is None:
        raise RuntimeError("Failed to spawn ego vehicle")

    # PlanT agent 먼저 로딩 (synchronous 모드에서 tick 중단 최소화)
    agent = MPCControlAgent(CHECKPOINT_PATH)

    # NPC 스폰
    npc_controllers = spawn_npcs(world, raceline, NPC_CONFIGS, vehicle)
    print(f"NPC count: {len(npc_controllers)}")

    # 물리 안정화: 착지 후 physics 리셋으로 frozen body 해제
    for _ in range(10):
        world.tick()
    vehicle.set_simulate_physics(False)
    world.tick()
    vehicle.set_simulate_physics(True)
    # 초기 속도 주입으로 PhysX frozen state 강제 해제
    ego_yaw_rad = np.deg2rad(np.rad2deg(raceline[EGO_START_IDX]['yaw']))
    vehicle.set_target_velocity(carla.Vector3D(
        3.0 * np.cos(ego_yaw_rad),
        3.0 * np.sin(ego_yaw_rad),
        0.0
    ))
    for _ in range(10):
        world.tick()
    print("Vehicle spawned, physics settled")

    # Lap tracking
    raceline_length = len(raceline)
    lap_threshold = int(raceline_length * 0.9)
    lap_count = 0
    last_route_idx = 0
    race_start_time = None
    speeds = []
    lateral_errors = []
    plant_times = []
    prev_npc_count = 0
    npc_lost_step = -1   # NPC 감지가 끊긴 시점

    spectator = world.get_spectator()
    dt = 0.05
    last_tick = time.time()
    step = 0
    control = carla.VehicleControl(throttle=0.0, brake=1.0)

    try:
        print("\nStarting race with NPC objects...")

        while True:
            # 제어 먼저 적용 → 그 다음 tick (CARLA 권장 순서)
            vehicle.apply_control(control)
            for pp in npc_controllers:
                pp.step()

            # Real-time sync
            current_time = time.time()
            elapsed = current_time - last_tick
            if elapsed < dt:
                time.sleep(dt - elapsed)
            last_tick = time.time()

            world.tick()

            ego_transform = vehicle.get_transform()
            ego_velocity = vehicle.get_velocity()
            speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])
            speeds.append(speed)

            # 10Hz로 추론
            if step % 2 == 0:
                route, route_idx, target_speed = get_lookahead_waypoints(
                    ego_transform, raceline, raceline_xy, last_route_idx,
                    target_len=15, lookahead=50
                )

                # 횡방향 오차
                closest_wp = raceline[route_idx]
                dx = ego_transform.location.x - closest_wp['x']
                dy = ego_transform.location.y - closest_wp['y']
                wp_yaw = closest_wp['yaw']
                lateral_error = abs(-np.sin(wp_yaw) * dx + np.cos(wp_yaw) * dy)
                lateral_errors.append(lateral_error)

                if race_start_time is None:
                    race_start_time = time.perf_counter()

                # Lap 완주 체크 (최소 500 스텝 이후부터)
                if step > 500 and last_route_idx > lap_threshold and route_idx < int(raceline_length * 0.1):
                    lap_count += 1
                    elapsed_time = step * 0.05
                    print(f"\nLap {lap_count} completed in {elapsed_time:.1f}s ({step} steps)")
                    if lap_count >= 1:
                        print("Race finished!")
                        break

                last_route_idx = route_idx

                # 주변 객체 감지
                # NPC가 막 사라진 직후 30스텝 동안 디버그 출력
                debug_bb = (npc_lost_step >= 0 and step - npc_lost_step < 30)
                bounding_boxes = get_bounding_boxes(world, vehicle, debug=debug_bb)

                # NPC 소실/재감지 추적
                cur_npc = len(bounding_boxes)
                if prev_npc_count > 0 and cur_npc == 0:
                    npc_lost_step = step
                    print(f"\n*** NPC LOST at step={step} (was {prev_npc_count}) ***")
                elif prev_npc_count == 0 and cur_npc > 0 and npc_lost_step >= 0:
                    print(f"*** NPC RE-DETECTED at step={step} (lost for {step-npc_lost_step} steps) ***\n")
                    npc_lost_step = -1
                prev_npc_count = cur_npc

                # PlanT 추론
                t0 = time.perf_counter()
                results = agent.predict(
                    input_ego_speed=speed,
                    route=route,
                    bounding_boxes=bounding_boxes,
                    speed_limit=50.0,
                    target_speed=target_speed  # raceline velocity
                )
                plant_times.append((time.perf_counter() - t0) * 1000)

                control = agent.control_to_carla(
                    results['throttle'],
                    results['brake'],
                    results['steer']
                )

                if step == 0:
                    print(f"route[0]: {route[0]}, route[-1]: {route[-1]}")
                    print(f"NPC detected: {len(bounding_boxes)}")

            # 초반 디버그: 실제 CARLA가 적용 중인 제어값 확인
            if step < 10:
                actual = vehicle.get_control()
                pos = vehicle.get_transform().location
                print(f"  [DBG step={step}] applied thr={actual.throttle:.2f} brk={actual.brake:.2f} "
                      f"hb={actual.hand_brake} physics={vehicle.is_alive} "
                      f"pos=({pos.x:.2f},{pos.y:.2f},{pos.z:.2f})")

            # Spectator (top-down)
            # spectator.set_transform(carla.Transform(
            #     vehicle.get_transform().location + carla.Location(z=60),
            #     carla.Rotation(pitch=-90)
            # ))            
            # 3인칭 후방 뷰
            spectator.set_transform(carla.Transform(
                ego_transform.location + carla.Location(z=5) +
                carla.Location(x=-10 * np.cos(np.deg2rad(ego_transform.rotation.yaw)),
                               y=-10 * np.sin(np.deg2rad(ego_transform.rotation.yaw))),
                carla.Rotation(pitch=-15, yaw=ego_transform.rotation.yaw)
            ))

            if step % 20 == 0 and step > 0:
                npc_dists = [b['position'][0] for b in bounding_boxes] if bounding_boxes else []
                print(f"step={step} | speed={speed:.1f}m/s | "
                      f"idx={route_idx}({100*route_idx/raceline_length:.1f}%) | "
                      f"tgt={target_speed*3.6:.0f}km/h | "
                      f"NPC={len(bounding_boxes)}"
                      + (f"[{npc_dists[0]:.0f}m]" if npc_dists else "") +
                      f" | thr={results['throttle']:.2f} | "
                      f"brk={results['brake']:.2f} | "
                      f"str={results['steer']:.3f} | "
                      f"lat_err={lateral_error:.2f}m | "
                      f"PlanT={plant_times[-1]:.1f}ms")

            step += 1
            if step > 10000:
                print("Timeout (10000 steps)")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        if len(plant_times) > 0:
            plant_times = np.array(plant_times)
            speeds = np.array(speeds)
            lateral_errors = np.array(lateral_errors) if lateral_errors else np.array([0.0])

            print("\n" + "="*60)
            print("PERFORMANCE STATISTICS")
            print("="*60)
            print(f"Speed:        avg={speeds.mean():.1f} m/s, max={speeds.max():.1f} m/s")
            print(f"Lateral err:  mean={lateral_errors.mean():.3f}m, max={lateral_errors.max():.3f}m")
            print(f"PlanT time:   mean={plant_times.mean():.1f}ms, p95={np.percentile(plant_times, 95):.1f}ms")

        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        vehicle.destroy()
        for pp in npc_controllers:
            try:
                pp.vehicle.destroy()
            except Exception:
                pass
        print("Simulation ended")


if __name__ == '__main__':
    run_town04_racing_npc()
