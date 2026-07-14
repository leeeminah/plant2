"""
mpc_race_controller_object_with_nps_track_async.py
CARLA MPC Ego (obstacle-aware) + Pure Pursuit NPCs — Async Mode (Track01)

Sync 버전과의 차이:
  - synchronous_mode = False (서버가 자체 속도로 실행)
  - world.tick() 없음
  - MPC-Carla 방식: time.sleep(max(dt - mpc_calc_time, 0))
"""

import numpy as np
import carla
import time
import matplotlib.pyplot as plt
import pickle

from mpc_race_controller_object import MPCRaceControllerObject
from pure_pursuit_controller import PurePursuitRacingController


def load_raceline(filename='routes/track01_centerline_mincurv8.pkl',
                  v_max=50.0, v_min=2.0, a_max=8.0):
    with open(filename, 'rb') as f:
        data = pickle.load(f)

    raw = data['raceline']
    metadata = data.get('metadata', {})
    n = len(raw)
    print(f"Loaded {n} waypoints from {filename}")

    path_x = np.array([wp['x'] for wp in raw])
    path_y = np.array([wp['y'] for wp in raw])
    dx = np.diff(path_x)
    dy = np.diff(path_y)
    s = np.concatenate([[0.0], np.cumsum(np.sqrt(dx**2 + dy**2))])
    total_length = float(s[-1])

    actual_yaw = np.arctan2(raw[1]['y'] - raw[0]['y'], raw[1]['x'] - raw[0]['x'])
    yaw_offset = np.arctan2(np.sin(actual_yaw - raw[0]['yaw']),
                            np.cos(actual_yaw - raw[0]['yaw']))
    print(f"  YAW offset: {np.rad2deg(yaw_offset):.2f}°")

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


def run_mpc_async():
    print("=" * 80)
    print("CARLA MPC (obstacle-aware) + Pure Pursuit NPCs — ASYNC Mode (Track01)")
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

    # Async mode (서버가 자체 속도로 실행)
    settings = world.get_settings()
    settings.synchronous_mode = False
    settings.fixed_delta_seconds = None
    world.apply_settings(settings)
    print("✅ Asynchronous mode enabled\n")

    # Raceline
    print("📍 Loading raceline...")
    raceline, metadata = load_raceline('routes/track01_centerline_mincurv8.pkl', v_max=50.0)
    print(f"✅ Loaded raceline: {len(raceline)} waypoints\n")

    # Blueprints
    blueprint_library = world.get_blueprint_library()
    ego_bp = blueprint_library.find('vehicle.tesla.model3')
    ego_bp.set_attribute('role_name', 'hero')
    npc_bp = blueprint_library.find('vehicle.audi.a2')

    # Ego Vehicle
    print("🏎️ Spawning Ego vehicle (MPC)...")
    ego_vehicle = spawn_vehicle_at_raceline(world, raceline, ego_bp, progress=0.5, name="Ego")

    if ego_vehicle is None:
        print("❌ Cannot continue!")
        return

    print("\n⚙️ Initializing MPC Controller...")
    mpc_config = {
        'wheelbase':       3.0,
        'max_steer_angle': 1.22,
        'horizon':         15,
        'dt':              0.1,
        'Q': [2.1, 2.1, 1.0, 0.04],
        'R': [0.04, 10.0],
        'Qf': [2.2, 2.2, 1.0, 0.04],
        'a_min':           -8.0,
        'a_max':            8.0,
        'ay_max':          34.0,
        'v_min':            0.0,
        'v_max':           50.0,
        'discount_rate':    0.98,
        'velocity_scale':   0.8,
        'target_laps':      1,
        'lateral_limit':    6.0,
        'lateral_penalty':  1500.0,
        'centerline_file':  'routes/track01_centerline.pkl',
        'mass':             1845.0,
        'enable_obstacles': True,
        'max_obstacles':    5,
        'safety_margin':    2.0,
    }

    ego_mpc = MPCRaceControllerObject(ego_vehicle, raceline, config=mpc_config)
    print("✅ Ego MPC initialized\n")

    # NPCs
    npc_configs = [
        {
            'name': 'NPC1',
            'progress': 0.6,
            'target_speed': 50.0,
            'lookahead_base': 8.0,
            'throttle_gain': 0.7,
        }
    ]

    print("🚗 Spawning NPC vehicles (Pure Pursuit)...\n")
    npc_controllers = []

    for cfg in npc_configs:
        name = cfg['name']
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

    # 착지 대기 (async: tick 대신 실제 시간 대기)
    print("⏳ Waiting for vehicles to settle on track...")
    time.sleep(2.0)
    print(f"  Ego Z: {ego_vehicle.get_location().z:.2f}m  ✅\n")

    # Main Loop
    dt   = 0.05  # 20 Hz 목표
    step = 0

    try:
        print("🏁 Starting race...\n")
        print("=" * 80)

        while True:
            step_start = time.perf_counter()

            # Ego state
            current_location  = ego_vehicle.get_location()
            current_transform = ego_vehicle.get_transform()
            current_heading   = np.deg2rad(current_transform.rotation.yaw)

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

            try:
                control, accel, kappa, _, _, ref_traj = ego_mpc.step(lookahead_wps, Fyf=Fyf)
            except Exception as e:
                print(f"⚠️ MPC error: {e}")
                control = carla.VehicleControl(throttle=0.0, brake=0.5)

            if control:
                ego_vehicle.apply_control(control)

            # NPCs
            for name, npc_controller in npc_controllers:
                try:
                    npc_controller.step()
                except Exception as e:
                    print(f"⚠️ {name} error: {e}")

            # Logging
            if step % 10 == 0:
                velocity = ego_vehicle.get_velocity()
                speed    = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
                progress = 100.0 * ego_idx / len(raceline)
                mpc_ms   = (time.perf_counter() - step_start) * 1000

                print(f"[Step {step:4d}] "
                      f"Ego: {speed*3.6:5.1f} km/h | "
                      f"Progress: {progress:5.1f}% | "
                      f"MPC: {mpc_ms:5.1f} ms")

            # Async real-time sync (MPC-Carla 방식)
            mpc_calc_time = time.perf_counter() - step_start
            sleep_time    = dt - mpc_calc_time
            if sleep_time > 0:
                time.sleep(sleep_time)

            step += 1

    except KeyboardInterrupt:
        print("\n" + "=" * 80)
        print("⚠️ Interrupted")

    finally:
        print("\n🧹 Cleaning up...")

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
    run_mpc_async()
