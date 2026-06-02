"""
Town04 Racing with MPC Control Agent
"""

import carla
import numpy as np
import time
import pickle
from mpc_control_agent import MPCControlAgent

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
    """
    CommonRoad raceline 로드 (velocity, curvature 포함)
    
    Returns:
        raceline: list of dict with keys [x, y, z, yaw, velocity, curvature, s]
        metadata: dict with method and source info
    """
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    
    raceline = data['raceline']
    metadata = data.get('metadata', {})
    
    print(f"Loaded raceline: {len(raceline)} waypoints")
    print(f"  Method: {metadata.get('method', 'unknown')}")
    print(f"  Source: {metadata.get('source', 'unknown')}")
    
    # ==================== YAW OFFSET 계산 ====================
    # 첫 두 waypoint로 실제 진행 방향 계산
    first_wp = raceline[0]
    second_wp = raceline[1]
    
    dx = second_wp['x'] - first_wp['x']
    dy = second_wp['y'] - first_wp['y']
    actual_yaw = np.arctan2(dy, dx)
    
    # CommonRoad yaw와의 차이 = offset
    yaw_offset = actual_yaw - first_wp['yaw']
    
    # Wrap to [-pi, pi]
    yaw_offset = np.arctan2(np.sin(yaw_offset), np.cos(yaw_offset))
    
    print(f"  YAW coordinate transform:")
    print(f"    CommonRoad yaw: {np.rad2deg(first_wp['yaw']):.2f}°")
    print(f"    Actual direction: {np.rad2deg(actual_yaw):.2f}°")
    print(f"    Offset: {np.rad2deg(yaw_offset):.2f}°")
    
    # 모든 waypoint에 offset 적용
    for wp in raceline:
        wp['yaw_original'] = wp['yaw']  # 원본 백업
        wp['yaw'] = wp['yaw'] + yaw_offset  # offset 적용
        # Wrap to [-pi, pi]
        wp['yaw'] = np.arctan2(np.sin(wp['yaw']), np.cos(wp['yaw']))
    
    print(f"    ✅ Applied offset to all {len(raceline)} waypoints")
    # ====================================================
    
    # 통계 출력
    velocities = [wp['velocity'] for wp in raceline]
    curvatures = [abs(wp['curvature']) for wp in raceline]
    
    print(f"  Velocity: {min(velocities):.1f} - {max(velocities):.1f} m/s "
          f"({min(velocities)*3.6:.1f} - {max(velocities)*3.6:.1f} km/h)")
    print(f"  Max |curvature|: {max(curvatures):.4f} (1/m)")
    
    return raceline, metadata

def run_town04_racing():
    """Run racing in Town04 with learned MPC controls"""
    
    # ==================== CARLA Setup ====================
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.load_world('Town04')
    
    # Synchronous mode
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 Hz
    world.apply_settings(settings)
    
    # ==================== Load raceline ====================
    # import pickle
    # with open('mpc/routes/town04_raceline_mincurv.pkl', 'rb') as f:
    #     data = pickle.load(f)
    # raceline = data['raceline']
    raceline, metadata = load_raceline('mpc/routes/town04_raceline_mincurv13_1.pkl')
    
    print(f"Loaded raceline: {len(raceline)} waypoints")
    
    # ==================== Spawn vehicle (SAFE VERSION) ====================
    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]

    first_wp = raceline[0]  # dict: x, y, yaw

    print(f"\n📍 Spawn from raceline[0]")
    print(f"   x={first_wp['x']:.2f}, y={first_wp['y']:.2f}, yaw={np.rad2deg(first_wp['yaw']):.2f}°")

    # --- Project to road to get correct Z ---
    map_obj = world.get_map()
    test_loc = carla.Location(x=first_wp['x'], y=first_wp['y'], z=0.0)
    road_wp = map_obj.get_waypoint(test_loc, project_to_road=True)

    if road_wp is not None:
        spawn_z = road_wp.transform.location.z + 1.0
        print(f"   Road height: {road_wp.transform.location.z:.2f} → spawn_z={spawn_z:.2f}")
    else:
        spawn_z = 1.0
        print("   ⚠️ Road waypoint not found, fallback z=1.0")

    spawn_transform = carla.Transform(
        carla.Location(
            x=first_wp['x'],
            y=first_wp['y'],
            z=spawn_z
        ),
        carla.Rotation(
            yaw=np.rad2deg(first_wp['yaw'])
        )
    )

    vehicle = None
    max_attempts = 5

    for attempt in range(max_attempts):
        try:
            spawn_transform.location.z = spawn_z + 0.5 * attempt
            print(f"Spawn attempt {attempt+1}/{max_attempts} at z={spawn_transform.location.z:.2f}")

            vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
            # # ✅ 초기 속도 설정
            # initial_velocity = carla.Vector3D(
            #     x=20.0 * np.cos(np.deg2rad(spawn_transform.rotation.yaw)),
            #     y=20.0 * np.sin(np.deg2rad(spawn_transform.rotation.yaw)),
            #     z=0.0
            # )
            # vehicle.set_target_velocity(initial_velocity)

            # # ✅ 몇 step 대기 (속도 안정화)
            # for _ in range(20):
            #     world.tick()
            #     time.sleep(0.05)

            # print(f"
            # # ✅ 몇 step 대기 (속도 안정화)
            # for _ in range(20):
            #     world.tick()
            #     time.sleep(0.05)

            # print(f"Initial velocity set: 20 m/s")Initial velocity set: 20 m/s")

            if vehicle is not None:
                print("✅ Vehicle spawned successfully")
                break

            time.sleep(0.5)

        except Exception as e:
            print(f"Spawn error: {e}")
            time.sleep(0.5)

    if vehicle is None:
        raise RuntimeError("❌ Failed to spawn vehicle after multiple attempts")

    time.sleep(0.5)
    
    # ==================== Initialize agent ====================
    checkpoint_path = "/workspace/plant2/PlanT/checkpoints/epoch=027_0310_val_loss_all=0.0169.ckpt"
    agent = MPCControlAgent(checkpoint_path)
    
    def get_lookahead_waypoints(ego_transform, raceline, target_len=15, lookahead=49):
        ego_x = ego_transform.location.x
        ego_y = ego_transform.location.y
        
        # CARLA yaw: 시계방향 degrees → 반시계방향 rad로 변환
        ego_yaw = np.deg2rad(ego_transform.rotation.yaw)  # ← 부호 반전
        
        # Find closest
        min_dist = float('inf')
        closest_idx = 0
        for i, wp in enumerate(raceline):
            dx = wp['x'] - ego_x
            dy = wp['y'] - ego_y
            if dx**2 + dy**2 < min_dist:
                min_dist = dx**2 + dy**2
                closest_idx = i

        cos_yaw = np.cos(ego_yaw)   # ← cos(-(-yaw)) = cos(yaw)
        sin_yaw = np.sin(ego_yaw)   # ← sin(-(-yaw)) = sin(yaw)

        local_wps = []
        for i in range(1, lookahead + 1):
            idx = (closest_idx + i) % len(raceline)
            wp = raceline[idx]
            dx = wp['x'] - ego_x
            dy = wp['y'] - ego_y
            local_x =  cos_yaw * dx + sin_yaw * dy
            local_y = -sin_yaw * dx + cos_yaw * dy
            local_wps.append([local_x, local_y])
        #temporal
        # local_wps = np.array(local_wps)
        # indices = np.linspace(0, len(local_wps)-1, target_len, dtype=int)
        # route = local_wps[indices]
        #spatial
        local_wps = np.array(local_wps)
        dists = np.cumsum(
            np.concatenate([[0.0], np.linalg.norm(np.diff(local_wps, axis=0), axis=1)])
        )
        sample_dists = np.linspace(0.0, min(50.0, dists[-1]), target_len)
        route = np.array([
            [np.interp(d, dists, local_wps[:, 0]),
            np.interp(d, dists, local_wps[:, 1])]
            for d in sample_dists
        ])
        target_speed = raceline[closest_idx]['velocity'] 

        return route, closest_idx, target_speed
    
    # ==================== Main loop ====================
    spectator = world.get_spectator()

    dt = 0.05
    last_tick = time.time()
    
    try:
        for step in range(5000):  # 250 seconds @ 20Hz
            # ✅ Real-time synchronization
            current_time = time.time()
            elapsed = current_time - last_tick
            
            if elapsed < dt:
                time.sleep(dt - elapsed)
            
            tick_start = time.time()
            last_tick = tick_start

            world.tick()
            
            # Get vehicle state
            ego_transform = vehicle.get_transform()
            ego_velocity = vehicle.get_velocity()
            speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])
            # 10hz
            if step % 2 == 0:
            # Get local route
                route, route_idx, target_speed = get_lookahead_waypoints(
                    ego_transform, raceline, target_len=20, lookahead=50
                )

            # After (올바름)
                results = agent.predict(
                    input_ego_speed=speed,
                    route=route,
                    speed_limit=1,         # ✅ 고정값 (학습 데이터와 동일)
                    target_speed=target_speed  # ✅ raceline velocity 
                )
            
            # ✅ Combine feedback + feedforward curvature
            # kappa_fb = results['curvature'] 
            # kappa_total = kappa_fb + kappa_ff

                # Apply control
                control = agent.control_to_carla(
                    results['acceleration'],
                    results['curvature'],
                    speed
                )

            vehicle.apply_control(control)
            if step == 0:
                print(f"route[0]: {route[0]}")    # x 양수여야 함
                print(f"route[-1]: {route[-1]}")  # x 양수, y는 직선이면 ~0
                # print(f"route y range: {route[:,1].min():.1f} ~ {route[:,1].max():.1f()}")

            # Update spectator
            # Spectator
            # if step % 10 == 0:
            vehicle_transform = vehicle.get_transform()
            # Top-down view
            spectator_transform = carla.Transform(
                vehicle_transform.location + carla.Location(z=60),
                carla.Rotation(pitch=-90)
            )
            # 3인칭 후방 뷰
            # spectator_transform = carla.Transform(
            #     ego_transform.location + carla.Location(z=5) + 
            #     carla.Location(x=-10 * np.cos(np.deg2rad(ego_transform.rotation.yaw)),
            #                 y=-10 * np.sin(np.deg2rad(ego_transform.rotation.yaw))),
            #     carla.Rotation(pitch=-15, yaw=ego_transform.rotation.yaw)
            # )
            #후방고정 + 낮은각도
            # spectator_transform = carla.Transform(
            #     ego_transform.location + carla.Location(z=3) +
            #     carla.Location(x=-8 * np.cos(np.deg2rad(ego_transform.rotation.yaw)),
            #                 y=-8 * np.sin(np.deg2rad(ego_transform.rotation.yaw))),
            #     carla.Rotation(pitch=-10, yaw=ego_transform.rotation.yaw)
            # )
            spectator.set_transform(spectator_transform)
                    
            if step % 20 == 0:
                progress = (route_idx / len(raceline)) * 100
                # print(f"Step {step:5d} | "
                #     f"Speed: {speed*3.6:5.1f} km/h | "
                #     f"Target: {target_speed*3.6*0.8:5.1f} km/h | "  # ✅ 추가!
                #     f"Δv: {(target_speed - speed)*3.6:+5.1f} km/h | "  # ✅ 속도 차이
                #     f"Progress: {progress:5.1f}% | "
                #     f"Acc: {results['acceleration']:5.2f} | "
                #     f"κ_fb: {kappa_fb:6.3f} | "  # ✅ 수정
                #     # f"κ_ff: {kappa_ff:6.3f} | "  # ✅ 추가
                #     f"Steer: {control.steer:5.2f}")
                # run_town04.py 메인 루프에서 step % 20 == 0 출력 부분에 추가
            # if step % 20 == 0:
                print(f"--- step {step} ---")
                print(f"route[0]:  {route[0]}")
                print(f"route[7]:  {route[7]}")   # 중간
                print(f"route[-1]: {route[-1]}")
                print(f"speed: {speed:.2f} m/s")
                print(f"acc:   {results['acceleration']:.3f}")
                print(f"curv:  {results['curvature']:.4f}")
                print(f"steer: {control.steer:.3f}")
                # curv_at_idx = raceline[route_idx]['curvature']
                # print(f"raceline curv: {curv_at_idx:.4f}, model curv: {results['curvature']:.4f}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        
        vehicle.destroy()
        print("Simulation ended")


if __name__ == '__main__':
    run_town04_racing()
