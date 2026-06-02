"""
Town04 Racing with PlanT Control Agent
Complete version with raceline visualization
"""

import carla
import numpy as np
import time
import pickle
from mpc_control_agent import MPCControlAgent


def draw_global_raceline_realtime_z(world, raceline):
    """
    Draw raceline by querying Z in real-time
    
    Slower but doesn't modify raceline
    """
    print("Drawing global raceline (real-time Z query)...")
    
    map_obj = world.get_map()
    
    for i in range(len(raceline) - 1):
        wp1 = raceline[i]
        wp2 = raceline[i + 1]
        
        # ✅ Z를 실시간으로 가져오기
        loc1 = carla.Location(x=wp1['x'], y=wp1['y'], z=0.0)
        loc2 = carla.Location(x=wp2['x'], y=wp2['y'], z=0.0)
        
        road_wp1 = map_obj.get_waypoint(loc1, project_to_road=True)
        road_wp2 = map_obj.get_waypoint(loc2, project_to_road=True)
        
        z1 = road_wp1.transform.location.z + 0.8 if road_wp1 else 0.8
        z2 = road_wp2.transform.location.z + 0.8 if road_wp2 else 0.8
        
        world.debug.draw_line(
            begin=carla.Location(x=wp1['x'], y=wp1['y'], z=z1),
            end=carla.Location(x=wp2['x'], y=wp2['y'], z=z2),
            thickness=0.08,
            color=carla.Color(r=0, g=100, b=200, a=100),
            life_time=0.0
        )
    
    print("✅ Global raceline drawn")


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
    first_wp = raceline[0]
    second_wp = raceline[1]
    
    dx = second_wp['x'] - first_wp['x']
    dy = second_wp['y'] - first_wp['y']
    actual_yaw = np.arctan2(dy, dx)
    
    yaw_offset = actual_yaw - first_wp['yaw']
    yaw_offset = np.arctan2(np.sin(yaw_offset), np.cos(yaw_offset))
    
    print(f"  YAW coordinate transform:")
    print(f"    CommonRoad yaw: {np.rad2deg(first_wp['yaw']):.2f}°")
    print(f"    Actual direction: {np.rad2deg(actual_yaw):.2f}°")
    print(f"    Offset: {np.rad2deg(yaw_offset):.2f}°")
    
    for wp in raceline:
        wp['yaw_original'] = wp['yaw']
        wp['yaw'] = wp['yaw'] + yaw_offset
        wp['yaw'] = np.arctan2(np.sin(wp['yaw']), np.cos(wp['yaw']))
    
    print(f"    ✅ Applied offset to all {len(raceline)} waypoints")
    
    velocities = [wp['velocity'] for wp in raceline]
    curvatures = [abs(wp['curvature']) for wp in raceline]
    
    print(f"  Velocity: {min(velocities):.1f} - {max(velocities):.1f} m/s "
          f"({min(velocities)*3.6:.1f} - {max(velocities)*3.6:.1f} km/h)")
    print(f"  Max |curvature|: {max(curvatures):.4f} (1/m)")
    
    return raceline, metadata


def run_town04_racing():
    """Run racing in Town04 with learned PlanT controls"""
    
    # ==================== CARLA Setup ====================
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.load_world('Town04')
    
    # Synchronous mode
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 Hz
    world.apply_settings(settings)
    print("✅ Synchronous mode enabled (20 Hz)")
    
    # ✅ Profiling 변수
    plant_times = []
    total_times = []
    
    # ==================== Load raceline ====================
    raceline, metadata = load_raceline('mpc/routes/town04_raceline_mincurv13_1.pkl')
    
    # ✅ Raceline 시각화
    draw_global_raceline_realtime_z(world, raceline)
    
    # ==================== Spawn vehicle ====================
    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]

    first_wp = raceline[0]

    print(f"\n📍 Spawn from raceline[0]")
    print(f"   x={first_wp['x']:.2f}, y={first_wp['y']:.2f}, yaw={np.rad2deg(first_wp['yaw']):.2f}°")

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
        carla.Location(x=first_wp['x'], y=first_wp['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(first_wp['yaw']))
    )

    vehicle = None
    max_attempts = 5

    for attempt in range(max_attempts):
        try:
            spawn_transform.location.z = spawn_z + 0.5 * attempt
            print(f"Spawn attempt {attempt+1}/{max_attempts} at z={spawn_transform.location.z:.2f}")

            vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)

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
        ego_yaw = np.deg2rad(ego_transform.rotation.yaw)
        
        # Find closest
        min_dist = float('inf')
        closest_idx = 0
        for i, wp in enumerate(raceline):
            dx = wp['x'] - ego_x
            dy = wp['y'] - ego_y
            if dx**2 + dy**2 < min_dist:
                min_dist = dx**2 + dy**2
                closest_idx = i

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
        
        # Spatial resampling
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
    
    # ==================== Performance tracking 변수 ====================
    lap_count = 0
    last_route_idx = 0
    raceline_length = len(raceline)
    lap_threshold = int(raceline_length * 0.9)
    race_start_time = None
    
    speeds = []
    lateral_errors = []
    # ==================================================================

    # ==================== Main loop ====================
    spectator = world.get_spectator()

    dt = 0.05
    last_tick = time.time()
    step = 0

    try:
        print("\n🏁 Starting race...")
        print(f"route[0] will be shown at step 0\n")

        while True:
            step_start = time.perf_counter()
            
            current_time = time.time()
            elapsed = current_time - last_tick
            
            if elapsed < dt:
                time.sleep(dt - elapsed)
            
            last_tick = time.time()
            world.tick()
            
            # Get vehicle state
            ego_transform = vehicle.get_transform()
            ego_velocity = vehicle.get_velocity()
            speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])
            speeds.append(speed)
            
            # 10Hz control
            if step % 2 == 0:
                route, route_idx, target_speed = get_lookahead_waypoints(
                    ego_transform, raceline, target_len=20, lookahead=50
                )
                
                # Lateral error
                ego_x = ego_transform.location.x
                ego_y = ego_transform.location.y
                closest_wp = raceline[route_idx]
                dx = ego_x - closest_wp['x']
                dy = ego_y - closest_wp['y']
                wp_yaw = closest_wp['yaw']
                lateral_error = abs(-np.sin(wp_yaw) * dx + np.cos(wp_yaw) * dy)
                lateral_errors.append(lateral_error)
                
                if race_start_time is None:
                    race_start_time = time.perf_counter()
                
                # ✅ Lap 완주 체크
                if last_route_idx > lap_threshold and route_idx < int(raceline_length * 0.1):
                    lap_count += 1
                    race_end_time = time.perf_counter()
                    lap_time = race_end_time - race_start_time
                    
                    print(f"\n🏁 Lap {lap_count} completed in {lap_time:.2f}s ({step} steps)")
                    
                    if lap_count >= 1:
                        vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
                        break
                
                last_route_idx = route_idx
                
                # PlanT inference
                plant_start = time.perf_counter()
                results = agent.predict(
                    input_ego_speed=speed,
                    route=route,
                    speed_limit=1,
                    target_speed=target_speed
                )
                plant_end = time.perf_counter()
                plant_time = (plant_end - plant_start) * 1000
                plant_times.append(plant_time)
                
                control = agent.control_to_carla(
                    results['acceleration'],
                    results['curvature'],
                    speed
                )

            vehicle.apply_control(control)
       
            step_end = time.perf_counter()
            total_time = (step_end - step_start) * 1000
            total_times.append(total_time)
            
            if step == 0:
                print(f"route[0]: {route[0]}")
                print(f"route[-1]: {route[-1]}")

            # Spectator (BEV)
            vehicle_transform = vehicle.get_transform()
            spectator_transform = carla.Transform(
                vehicle_transform.location + carla.Location(z=60),
                carla.Rotation(pitch=-90)
            )
            spectator.set_transform(spectator_transform)
            
            step += 1
            
            if step > 10000:
                print("\n⏱️ Timeout (10000 steps)")
                break
    
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    
    finally:
        # Convert to numpy
        if len(plant_times) > 0:
            plant_times = np.array(plant_times)
        else:
            plant_times = np.array([])
        
        if len(total_times) > 0:
            total_times = np.array(total_times)
        else:
            total_times = np.array([])
        
        if len(speeds) > 0:
            speeds = np.array(speeds)
        else:
            speeds = np.array([])
        
        if len(lateral_errors) > 0:
            lateral_errors = np.array(lateral_errors)
        else:
            lateral_errors = np.array([])
        
        print("\n" + "="*60)
        print("PERFORMANCE STATISTICS")
        print("="*60)
        
        # Race results
        if 'lap_time' in locals() and lap_time is not None:
            print(f"\n🏁 Race Results:")
            print(f"  Lap time:     {lap_time:.2f} s")
            print(f"  Total steps:  {step}")
            
            if len(speeds) > 0:
                print(f"\n📊 Speed Analysis:")
                print(f"  Average:      {speeds.mean():.2f} m/s ({speeds.mean()*3.6:.1f} km/h)")
                print(f"  Maximum:      {speeds.max():.2f} m/s ({speeds.max()*3.6:.1f} km/h)")
                print(f"  Minimum:      {speeds.min():.2f} m/s ({speeds.min()*3.6:.1f} km/h)")
                print(f"  Std Dev:      {speeds.std():.2f} m/s")
            
            if len(lateral_errors) > 0:
                print(f"\n📏 Lateral Error:")
                print(f"  Mean:         {lateral_errors.mean():.3f} m ({lateral_errors.mean()*100:.1f} cm)")
                print(f"  Max:          {lateral_errors.max():.3f} m ({lateral_errors.max()*100:.1f} cm)")
                print(f"  RMS:          {np.sqrt((lateral_errors**2).mean()):.3f} m")
                print(f"  95th %ile:    {np.percentile(lateral_errors, 95):.3f} m")
        else:
            print(f"\n⚠️ Race did not complete")
            print(f"  Total steps:  {step}")
            
            if len(speeds) > 0:
                print(f"\n📊 Speed Analysis:")
                print(f"  Average:      {speeds.mean():.2f} m/s ({speeds.mean()*3.6:.1f} km/h)")
                print(f"  Maximum:      {speeds.max():.2f} m/s ({speeds.max()*3.6:.1f} km/h)")
        
        # Inference time
        if len(plant_times) > 0:
            print("\n⚡ PlanT Inference Time:")
            print(f"  Mean:   {plant_times.mean():.2f} ms")
            print(f"  Median: {np.median(plant_times):.2f} ms")
            print(f"  P95:    {np.percentile(plant_times, 95):.2f} ms")
        
        print("\n" + "="*60)
        
        # Save
        try:
            save_dict = {
                'plant_times': plant_times,
                'total_times': total_times,
                'speeds': speeds,
                'lateral_errors': lateral_errors,
            }
            
            if 'lap_time' in locals() and lap_time is not None:
                save_dict['lap_time'] = lap_time
            else:
                save_dict['lap_time'] = None
            
            np.savez('plant_profiling.npz', **save_dict)
            print("✅ Saved profiling data to plant_profiling.npz")
        except Exception as e:
            print(f"⚠️ Failed to save: {e}")
        
        # Cleanup
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        
        if vehicle is not None:
            vehicle.destroy()
        
        print("✅ Simulation ended")


if __name__ == '__main__':
    run_town04_racing()