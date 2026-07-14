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
    # world = client.load_world('Town04')
    world = client.load_world('Town04_Opt', carla.MapLayer.NONE)

    # 2. 명시적으로 개별 레이어 언로드 (확실하게 제거하는 단계)
    # Town04는 산악 지형이라 Foliage(나무/풀)가 아주 많습니다.
    world.unload_map_layer(carla.MapLayer.Foliage)       # 나무, 수풀 제거
    world.unload_map_layer(carla.MapLayer.Buildings)     # 건물 제거
    world.unload_map_layer(carla.MapLayer.ParkedVehicles) # 주차된 차 제거
    world.unload_map_layer(carla.MapLayer.Props)          # 가로등, 표지판 외 소품 제거
    world.unload_map_layer(carla.MapLayer.StreetLights)   # 가로등 제거
        
    # Synchronous mode
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 Hz
    world.apply_settings(settings)
    # ✅ Profiling 변수
    plant_times = []
    mpc_times = []  # 비교용 (있으면)
    control_times = []
    total_times = []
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
    checkpoint_path = "/workspace/plant2/PlanT/checkpoints/epoch=029_0310_val_loss_all=0.0149.ckpt"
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
    
    
    # ==================== ✅ Lap tracking 변수 추가 ====================
    lap_count = 0
    last_route_idx = 0
    raceline_length = len(raceline)
    lap_threshold = int(raceline_length * 0.9)  # 90% 지점
    # ================================================================

    # ==================== Performance tracking 변수 ====================
    lap_count = 0
    last_route_idx = 0
    raceline_length = len(raceline)
    lap_threshold = int(raceline_length * 0.9)
    race_start_time = None

    # ✅ 추가 성능 지표
    speeds = []              # 속도 기록
    lateral_errors = []      # 횡방향 오차
    # ==================================================================

    # ==================== Main loop ====================
    spectator = world.get_spectator()

    dt = 0.05
    last_tick = time.time()
    step = 0

    try:
        print("\nStarting race ... .")

        # for step in range(5000):  # 250 seconds @ 20Hz
        while True:
            # ✅ Real-time synchronization
            step_start = time.perf_counter()  
            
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

            # ✅ 속도 기록
            speeds.append(speed)
            
            # 10hz
            if step % 2 == 0:
            # Get local route
                route, route_idx, target_speed = get_lookahead_waypoints(
                    ego_transform, raceline, target_len=20, lookahead=50
                )
                
                # ✅ 횡방향 오차 계산
                ego_x = ego_transform.location.x
                ego_y = ego_transform.location.y
                
                # 가장 가까운 raceline waypoint
                closest_wp = raceline[route_idx]
                
                # 횡방향 오차 = 수직 거리
                dx = ego_x - closest_wp['x']
                dy = ego_y - closest_wp['y']
                
                # Waypoint의 heading 방향
                wp_yaw = closest_wp['yaw']
                
                # 횡방향 성분 (cross-track error)
                lateral_error = abs(-np.sin(wp_yaw) * dx + np.cos(wp_yaw) * dy)
                lateral_errors.append(lateral_error)
                
                # 첫 스텝 시작 시간
                if race_start_time is None:
                    race_start_time = time.perf_counter()
                
                # ==================== ✅ Lap 완주 체크 ====================
                if last_route_idx > lap_threshold and route_idx < int(raceline_length * 0.1):
                    lap_count += 1
                    elapsed_time = step * 0.05
                    print(f"\n🏁 Lap {lap_count} completed in {elapsed_time:.1f}s ({step} steps)")
                    
                    if lap_count >= 1:
                        print(f"✅ Race finished!")
                        break  # ✅ while 탈출
                
                last_route_idx = route_idx
                # =======================================================
                            
                # ✅ PlanT inference timing
                plant_start = time.perf_counter()
                results = agent.predict(
                    input_ego_speed=speed,
                    route=route,
                    speed_limit=1,         # ✅ 고정값 (학습 데이터와 동일)
                    target_speed=target_speed  # ✅ raceline velocity 
                )
                plant_end = time.perf_counter()
                plant_time = (plant_end - plant_start) * 1000  # ms
                plant_times.append(plant_time)
                
                # # ✅ Control conversion timing
                # control_start = time.perf_counter()

                # Apply control
                control = agent.control_to_carla(
                    results['acceleration'],
                    results['curvature'],
                    speed
                )
                # control_end = time.perf_counter()
                # control_time = (control_end - control_start) * 1000  # ms
                # control_times.append(control_time)

            vehicle.apply_control(control)
       
            step_end = time.perf_counter()
            total_time = (step_end - step_start) * 1000  # ms
            total_times.append(total_time)
            
            if step == 0:
                print(f"route[0]: {route[0]}")    # x 양수여야 함
                print(f"route[-1]: {route[-1]}")  # x 양수, y는 직선이면 ~0
                # print(f"route y range: {route[:,1].min():.1f} ~ {route[:,1].max():.1f()}")

            # Update spectator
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
                    
            # if step % 20 == 0:
            #     progress = (route_idx / len(raceline)) * 100
            #     print(f"--- step {step} ---")
            #     print(f"route[0]:  {route[0]}")
            #     print(f"route[7]:  {route[7]}")   # 중간
            #     print(f"route[-1]: {route[-1]}")
            #     print(f"speed: {speed:.2f} m/s")
            #     print(f"acc:   {results['acceleration']:.3f}")
            #     print(f"curv:  {results['curvature']:.4f}")
            #     print(f"steer: {control.steer:.3f}")
            
            step += 1
            
            # ✅ 안전 장치 (무한루프 방지)
            if step > 10000:
                print("\n⏱️ Timeout (10000 steps)")
                break
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # ✅ 최종 통계
        if len(plant_times) > 0:
            # plant_times = np.array(plant_times)
            # total_times = np.array(total_times)
            # speeds = np.array(speeds)
            # lateral_errors = np.array(lateral_errors)
            
            # print("\n" + "="*60)
            # print("PERFORMANCE STATISTICS")
            # print("="*60)
            
            # # ✅ 주행 성능
            # if 'lap_time' in locals():
            #     print(f"\n🏁 Race Results:")
            #     print(f"  Lap time:     {lap_time:.2f} s")
            #     print(f"  Total steps:  {step}")
                
            #     print(f"\n📊 Speed Analysis:")
            #     print(f"  Average:      {speeds.mean():.2f} m/s ({speeds.mean()*3.6:.1f} km/h)")
            #     print(f"  Maximum:      {speeds.max():.2f} m/s ({speeds.max()*3.6:.1f} km/h)")
            #     print(f"  Minimum:      {speeds.min():.2f} m/s ({speeds.min()*3.6:.1f} km/h)")
            #     print(f"  Std Dev:      {speeds.std():.2f} m/s")
                
            #     print(f"\n📏 Lateral Error:")
            #     print(f"  Mean:         {lateral_errors.mean():.3f} m ({lateral_errors.mean()*100:.1f} cm)")
            #     print(f"  Max:          {lateral_errors.max():.3f} m ({lateral_errors.max()*100:.1f} cm)")
            #     print(f"  RMS:          {np.sqrt((lateral_errors**2).mean()):.3f} m")
            #     print(f"  95th %ile:    {np.percentile(lateral_errors, 95):.3f} m")
            
            # print("\n⚡ PlanT Inference Time:")  # 또는 "MPC Solve Time:"
            # print(f"  Mean:   {plant_times.mean():.2f} ms")
            # print(f"  Median: {np.median(plant_times):.2f} ms")
            # print(f"  P95:    {np.percentile(plant_times, 95):.2f} ms")
            
            # print("\n" + "="*60)
            
            # ✅ Save to file
            try:
                # np.savez('plant_profiling.npz',  # 또는 'mpc_profiling.npz'
                #         plant_times=plant_times,
                #         total_times=total_times,
                #         speeds=speeds,
                #         lateral_errors=lateral_errors,
                #         lap_time=lap_time if 'lap_time' in locals() else None)
                print("✅ Saved profiling data")
            except Exception as e:
                print(f"⚠️ Failed to save: {e}")
        
        # Cleanup
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        
        vehicle.destroy()
        print("Simulation ended")


if __name__ == '__main__':
    run_town04_racing()
