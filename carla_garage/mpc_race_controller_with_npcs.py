"""
mpc_with_pure_pursuit_npcs.py
MPC Ego + Pure Pursuit NPCs racing on same raceline
"""

import numpy as np
import carla
import random
import time
import pickle       

# 기존 MPC Controller import
from mpc_race_controller import MPCRaceController

# Pure Pursuit Controller import
from pure_pursuit_controller import PurePursuitRacingController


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


def spawn_vehicle_at_raceline(world, raceline, blueprint, progress=0.0, name="Vehicle"):
    """
    Raceline 특정 위치에 차량 스폰
    
    Args:
        world: CARLA world
        raceline: Raceline waypoints
        blueprint: Vehicle blueprint
        progress: 시작 진행률 (0.0 ~ 1.0)
        name: Vehicle name for logging
    
    Returns:
        vehicle: Spawned vehicle actor (or None)
    """
    # Raceline 위치
    idx = int(progress * len(raceline))
    idx = min(idx, len(raceline) - 1)
    wp = raceline[idx]
    
    # Map에서 높이 가져오기
    world_map = world.get_map()
    test_loc = carla.Location(x=wp['x'], y=wp['y'], z=0.0)
    road_wp = world_map.get_waypoint(test_loc, project_to_road=True)
    spawn_z = road_wp.transform.location.z + 1.0 if road_wp else 1.0
    
    # Spawn transform
    spawn_transform = carla.Transform(
        carla.Location(x=wp['x'], y=wp['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(wp['yaw']))
    )
        
    # 차량 스폰
    vehicle = world.try_spawn_actor(blueprint, spawn_transform)
    
    if vehicle is None:
        print(f"  ⚠️ Failed to spawn {name} at {progress*100:.0f}%")
        # 높이 조정 재시도
        spawn_transform.location.z += 2.0
        vehicle = world.try_spawn_actor(blueprint, spawn_transform)
    
    if vehicle:
        print(f"  ✅ {name} spawned at {progress*100:.0f}% "
              f"(ID: {vehicle.id}, Z: {spawn_z:.1f}m)")
    else:
        print(f"  ❌ Failed to spawn {name}")
    
    return vehicle


def print_race_status(ego_vehicle, ego_idx, npc_controllers, raceline, step):
    """
    레이스 상태 출력
    
    Args:
        ego_vehicle: Ego vehicle actor
        ego_idx: Ego's closest waypoint index
        npc_controllers: List of (name, controller) tuples
        raceline: Raceline waypoints
        step: Current step number
    """
    ego_loc = ego_vehicle.get_location()
    ego_vel = ego_vehicle.get_velocity()
    ego_speed = np.sqrt(ego_vel.x**2 + ego_vel.y**2 + ego_vel.z**2)
    ego_progress = 100.0 * ego_idx / len(raceline)
    
    print(f"\n[Step {step:4d}] Race Status:")
    print(f"  Ego:   {ego_speed*3.6:5.1f} km/h | Progress: {ego_progress:5.1f}%")
    
    for name, controller in npc_controllers:
        npc_vehicle = controller.vehicle
        npc_vel = npc_vehicle.get_velocity()
        npc_speed = np.sqrt(npc_vel.x**2 + npc_vel.y**2 + npc_vel.z**2)
        npc_progress = 100.0 * controller.closest_idx / len(raceline)
        
        distance = ego_loc.distance(npc_vehicle.get_location())
        
        print(f"  {name:6s} {npc_speed*3.6:5.1f} km/h | "
              f"Progress: {npc_progress:5.1f}% | "
              f"Distance: {distance:6.1f} m")


def run_mpc_with_pure_pursuit_npcs():
    """
    Main racing function
    - Ego: MPC control
    - NPCs: Pure Pursuit control
    - All on same raceline
    """
    
    print("=" * 80)
    print("MPC Ego + Pure Pursuit NPCs Racing")
    print("=" * 80 + "\n")
    
    # CARLA 연결
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    
    # Town04 로드
    print("🗺️ Loading Town04...")
    world = client.load_world('Town04')
    print("✅ Town04 loaded\n")
    
    # Foliage 제거
    try:
        world.unload_map_layer(carla.MapLayer.Foliage)
        print("✅ Foliage removed\n")
    except Exception as e:
        print(f"⚠️ Could not unload Foliage: {e}\n")
    
    # 날씨
    weather = carla.WeatherParameters.ClearNoon
    world.set_weather(weather)
    
    # Synchronous mode
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05  # 20 Hz
    world.apply_settings(settings)
    print("✅ Synchronous mode enabled (20 Hz)\n")
    
    # Raceline 로드
    print("📍 Loading raceline...")
    raceline, metadata = load_raceline('routes/town04_raceline_mincurv13_1.pkl')
    # raceline1, metadata1 = load_raceline('routes/town04_raceline_shortest13_1.pkl')
    print(f"✅ Loaded raceline: {len(raceline)} waypoints")
    print(f"   Metadata: {metadata}\n")
    
    # Blueprints
    blueprint_library = world.get_blueprint_library()
    ego_bp = blueprint_library.find('vehicle.tesla.model3')
    npc_bp = blueprint_library.find('vehicle.tesla.model3')
    
    # ========================================
    # Ego Vehicle (MPC)
    # ========================================
    print("🏎️ Spawning Ego vehicle (MPC)...")
    ego_vehicle = spawn_vehicle_at_raceline(
        world, raceline, ego_bp,
        progress=0.0,
        name="Ego"
    )
    
    if ego_vehicle is None:
        print("❌ Cannot continue without Ego!")
        world.apply_settings(original_settings)
        return
    
    # MPC 초기화
    print("\n⚙️ Initializing MPC Controller...")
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
        'v_max':           30.0,
        'discount_rate':    0.95,
        'velocity_scale':   0.8,
        'raceline_ds':      2.0,
        'target_laps':      1,
    }

    
    ego_mpc = MPCRaceController(ego_vehicle, raceline, config=mpc_config)
    print("✅ Ego MPC initialized\n")
    
    # ========================================
    # NPC Vehicles (Pure Pursuit)
    # ========================================
    print("🚗 Spawning NPC vehicles (Pure Pursuit)...\n")
    
    npc_controllers = []
    
    # NPC 1: 20% 앞, 느림 (방해물 역할)
    npc1_vehicle = spawn_vehicle_at_raceline(
        world, raceline, npc_bp,
        progress=0.02,
        name="NPC1"
    )
    
    if npc1_vehicle:
        npc1_config = {
            'target_speed': 50.0,  # 90 km/h
            'lookahead_base': 8.0,
            'throttle_gain': 0.7,
        }
        npc1_controller = PurePursuitRacingController(
            npc1_vehicle, raceline, config=npc1_config
        )
        npc_controllers.append(("NPC1", npc1_controller))
    
    # NPC 2: 40% 앞, 중간 속도 (경쟁자 역할)
    npc2_vehicle = spawn_vehicle_at_raceline(
        world, raceline, npc_bp,
        progress=0.08,
        name="NPC2"
    )
    
    if npc2_vehicle:
        npc2_config = {
            'target_speed': 50.0,  # 160 km/h
            'lookahead_base': 10.0,
            'throttle_gain': 0.8,
        }
        npc2_controller = PurePursuitRacingController(
            npc2_vehicle, raceline, config=npc2_config
        )
        npc_controllers.append(("NPC2", npc2_controller))
    
    print(f"\n✅ Setup complete!")
    print(f"   Ego:  MPC (fast, ~180 km/h)")
    print(f"   NPCs: {len(npc_controllers)} Pure Pursuit racers\n")
    
    # Spectator
    spectator = world.get_spectator()
    
    # ========================================
    # Main Loop
    # ========================================
    step = 0
    
    try:
        print("🏁 Starting race...\n")
        print("=" * 80)
        
        while True:
            world.tick()
            
            # Ego: MPC 제어
            current_location = ego_vehicle.get_location()
            current_transform = ego_vehicle.get_transform()
            current_heading = np.deg2rad(current_transform.rotation.yaw)
            
            # 높이 체크
            if step % 100 == 0:
                if current_location.z < -5.0:
                    print(f"\n⚠️ Ego fell below map! Z={current_location.z:.1f}")
                    break
            
            # MPC step
            lookahead_waypoints, ego_idx = ego_mpc.get_lookahead_waypoints(
                current_location,
                current_heading=current_heading,
                lookahead=50
            )
            
            try:
                control, accel, kappa_fb, kappa_ff, kappa_cmd, ref_traj = \
                    ego_mpc.step(lookahead_waypoints)
            except Exception as e:
                print(f"⚠️ MPC error: {e}")
                control = carla.VehicleControl(throttle=0.0, brake=0.5, steer=0.0)
                accel = 0.0
            
            ego_vehicle.apply_control(control)
            
            # NPCs: Pure Pursuit 제어
            for name, npc_controller in npc_controllers:
                try:
                    npc_controller.step()
                except Exception as e:
                    print(f"⚠️ {name} error: {e}")
            
            # Spectator (Ego 따라가기)
            ego_yaw = np.deg2rad(current_transform.rotation.yaw)
            camera_x = current_location.x - 10.0 * np.cos(ego_yaw)
            camera_y = current_location.y - 10.0 * np.sin(ego_yaw)
            camera_z = current_location.z + 5.0
            
            spectator.set_transform(carla.Transform(
                carla.Location(x=camera_x, y=camera_y, z=camera_z),
                carla.Rotation(pitch=-15, yaw=current_transform.rotation.yaw)
            ))

            # # NPC 따라가기 
            # if npc_controllers:
                # npc1_vehicle = npc_controllers[0][1].vehicle  # ("NPC1", controller)

                # npc_transform = npc1_vehicle.get_transform()
                # npc_location = npc_transform.location
                # npc_yaw = np.deg2rad(npc_transform.rotation.yaw)

                # camera_x = npc_location.x - 10.0 * np.cos(npc_yaw)
                # camera_y = npc_location.y - 10.0 * np.sin(npc_yaw)
                # camera_z = npc_location.z + 5.0

                # spectator.set_transform(carla.Transform(
                #     carla.Location(x=camera_x, y=camera_y, z=camera_z),
                #     carla.Rotation(pitch=-15, yaw=npc_transform.rotation.yaw)
                # ))

                # npc2_vehicle = npc_controllers[1][1].vehicle  # ("NPC2", controller)

                # npc_transform = npc2_vehicle.get_transform()
                # npc_location = npc_transform.location
                # npc_yaw = np.deg2rad(npc_transform.rotation.yaw)

                # camera_x = npc_location.x - 10.0 * np.cos(npc_yaw)
                # camera_y = npc_location.y - 10.0 * np.sin(npc_yaw)
                # camera_z = npc_location.z + 5.0

                # spectator.set_transform(carla.Transform(
                #     carla.Location(x=camera_x, y=camera_y, z=camera_z),
                #     carla.Rotation(pitch=-15, yaw=npc_transform.rotation.yaw)
                # ))

            # Logging (간단)
            if step % 10 == 0:
                ego_mpc.update_visualization(lookahead_waypoints)

                velocity = ego_vehicle.get_velocity()
                speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
                progress = 100.0 * ego_idx / len(raceline)
                
                print(f"[Step {step:4d}] "
                      f"Ego: {speed*3.6:5.1f} km/h | "
                      f"Z: {current_location.z:5.1f} m")
                      f"Progress: {progress:5.1f}% | "
            
            # 상세 레이스 상태 (가끔)
            if step % 100 == 0 and step > 0:
                print_race_status(ego_vehicle, ego_idx, npc_controllers, raceline, step)
            
            step += 1
            
            # 종료 조건
            if step > 10000:
                print("\n" + "=" * 80)
                print("⏱️ Timeout reached")
                break
            
            progress = 100.0 * ego_idx / len(raceline)
            if progress > 99.0:
                print("\n" + "=" * 80)
                print("🏁 Ego completed the race!")
                break
    
    except KeyboardInterrupt:
        print("\n" + "=" * 80)
        print("⚠️ Interrupted by user")
    
    finally:
        print("\n🧹 Cleaning up...")
        
        # Timeout
        try:
            client.set_timeout(2.0)
        except:
            pass
        
        # Async mode 복원
        try:
            world.apply_settings(original_settings)
            print("  ✅ Async mode restored")
        except:
            pass
        
        # NPC 파괴
        destroyed_npcs = 0
        for name, npc_controller in npc_controllers:
            try:
                if npc_controller.vehicle.is_alive:
                    npc_controller.vehicle.destroy()
                    destroyed_npcs += 1
            except:
                pass
        print(f"  ✅ Destroyed {destroyed_npcs} NPC vehicles")
        
        # Ego 파괴
        if ego_vehicle is not None:
            try:
                ego_vehicle.destroy()
                print("  ✅ Ego vehicle destroyed")
            except:
                pass
        
        print("\n" + "=" * 80)
        print("Done!")
        print("=" * 80)


if __name__ == '__main__':
    run_mpc_with_pure_pursuit_npcs()