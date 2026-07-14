"""
carla_mpc_with_npcs_viz.py
CARLA MPC Ego + Pure Pursuit NPCs + Real-time Visualization
"""

import numpy as np
import carla
import time
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import pickle

# ⭐ Import 수정
from mpc_race_controller_object import MPCRaceControllerObject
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
        """Add NPC to visualization"""
        color = self.npc_colors[color_idx % len(self.npc_colors)]
        
        npc_plot, = self.ax.plot(
            [], [], 'o', color=color, markersize=12,
            label=name, zorder=9
        )
        npc_traj, = self.ax.plot(
            [], [], '-', color=color, linewidth=1.5, alpha=0.5
        )
        
        self.npc_plots[name] = npc_plot
        self.npc_trajectories[name] = {'plot': npc_traj, 'history': []}
        
        self.ax.legend(loc='upper right', fontsize=10)
    
    def update(self, ego_vehicle, ego_idx, mpc_controller, 
               npc_controllers=None, lookahead_wps=None,
               show_obstacles=False):
        """Update visualization"""
        
        # Ego
        ego_loc = ego_vehicle.get_location()
        ego_transform = ego_vehicle.get_transform()
        
        self.ego_plot.set_data([ego_loc.x], [ego_loc.y])
        
        self.ego_history.append((ego_loc.x, ego_loc.y))
        if len(self.ego_history) > 500:
            self.ego_history.pop(0)
        
        if len(self.ego_history) > 1:
            ego_x = [p[0] for p in self.ego_history]
            ego_y = [p[1] for p in self.ego_history]
            self.ego_trajectory.set_data(ego_x, ego_y)
        
        # Heading arrow
        if self.ego_heading_arrow:
            self.ego_heading_arrow.remove()
        
        ego_yaw = np.deg2rad(ego_transform.rotation.yaw)
        arrow_length = 5.0
        dx = arrow_length * np.cos(ego_yaw)
        dy = arrow_length * np.sin(ego_yaw)
        
        self.ego_heading_arrow = self.ax.arrow(
            ego_loc.x, ego_loc.y, dx, dy,
            head_width=2.0, head_length=1.5,
            fc='red', ec='darkred', linewidth=2, zorder=11
        )
        
        # ⭐ MPC Trajectory (optimizer로 접근)
        if hasattr(mpc_controller.optimizer, 'last_predicted_traj'):
            pred_traj = mpc_controller.optimizer.last_predicted_traj
            if pred_traj is not None:
                self.mpc_traj_plot.set_data(pred_traj[0, :], pred_traj[1, :])
        
        # ⭐ Reference Trajectory (optimizer로 접근)
        if hasattr(mpc_controller.optimizer, 'last_ref_traj'):
            ref_traj = mpc_controller.optimizer.last_ref_traj
            if ref_traj is not None:
                self.ref_traj_plot.set_data(ref_traj[0, :], ref_traj[1, :])
        
        # NPCs
        if npc_controllers:
            for name, controller in npc_controllers:
                npc_vehicle = controller.vehicle
                npc_loc = npc_vehicle.get_location()
                
                if name in self.npc_plots:
                    self.npc_plots[name].set_data([npc_loc.x], [npc_loc.y])
                    
                    if name in self.npc_trajectories:
                        traj_data = self.npc_trajectories[name]
                        traj_data['history'].append((npc_loc.x, npc_loc.y))
                        
                        if len(traj_data['history']) > 300:
                            traj_data['history'].pop(0)
                        
                        if len(traj_data['history']) > 1:
                            npc_x = [p[0] for p in traj_data['history']]
                            npc_y = [p[1] for p in traj_data['history']]
                            traj_data['plot'].set_data(npc_x, npc_y)
        
        # ⭐ Obstacles (optimizer로 접근)
        if show_obstacles and hasattr(mpc_controller, 'optimizer') and mpc_controller.optimizer.enable_obstacles:
            # Clear old
            for circle in self.obstacle_circles:
                circle.remove()
            self.obstacle_circles.clear()
            
            for text in self.obstacle_texts:
                text.remove()
            self.obstacle_texts.clear()
            
            # Get vehicles
            world = ego_vehicle.get_world()
            actors = world.get_actors()
            vehicles = actors.filter('vehicle.*')
            
            ego_id = ego_vehicle.id
            
            for vehicle in vehicles:
                if vehicle.id == ego_id:
                    continue
                
                v_loc = vehicle.get_location()
                dist = ego_loc.distance(v_loc)
                
                if dist < 70.0:
                    circle = Circle(
                        (v_loc.x, v_loc.y),
                        2.0,
                        color='orange',
                        fill=True,
                        alpha=0.5,
                        zorder=5
                    )
                    self.ax.add_patch(circle)
                    self.obstacle_circles.append(circle)
                    
                    text = self.ax.text(
                        v_loc.x, v_loc.y + 3,
                        f'{dist:.1f}m',
                        ha='center',
                        fontsize=8,
                        color='darkorange',
                        fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7)
                    )
                    self.obstacle_texts.append(text)
        
        # Axis limits
        zoom = 80
        self.ax.set_xlim([ego_loc.x - zoom, ego_loc.x + zoom])
        self.ax.set_ylim([ego_loc.y - zoom, ego_loc.y + zoom])
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


def run_mpc_with_npcs_and_viz():
    """Main function with visualization"""
    
    print("=" * 80)
    print("CARLA MPC + Pure Pursuit NPCs + Visualization")
    print("=" * 80 + "\n")
    
    # CARLA Setup
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    
    print("🗺️ Loading Town04...")
    world = client.load_world('Town04')
    print("✅ Town04 loaded\n")
    
    try:
        world.unload_map_layer(carla.MapLayer.Foliage)
        print("✅ Foliage removed\n")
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
    raceline, metadata = load_raceline('routes/town04_raceline_mincurv13_1.pkl')
    raceline_npc, metadata_npc = load_raceline('routes/town04_raceline_mincurv13_1.pkl')
    print(f"✅ Loaded raceline: {len(raceline)} waypoints\n")
    
    # Blueprints
    blueprint_library = world.get_blueprint_library()
    ego_bp = blueprint_library.find('vehicle.tesla.model3')
    npc_bp = blueprint_library.find('vehicle.audi.a2')
    
    # ========== Ego Vehicle (MPC) ==========
    print("🏎️ Spawning Ego vehicle (MPC)...")
    ego_vehicle = spawn_vehicle_at_raceline(world, raceline, ego_bp, progress=0.0, name="Ego")
    
    if ego_vehicle is None:
        print("❌ Cannot continue!")
        world.apply_settings(original_settings)
        return
    
    # ⭐⭐⭐ MPC Config (새 구조) ⭐⭐⭐
    print("\n⚙️ Initializing MPC Controller...")
    mpc_config = {
        'wheelbase': 2.875,
        'max_steer_angle': 1.22,
        'horizon': 15,
        'dt': 0.1,
        'Q': [0.1, 0.1, 1.0, 0.04],
        'R': [0.04, 10.0],
        'Qf': [0.2, 0.2, 1.0, 0.04],
        'a_min': -8.0,
        'a_max': 8.0,
        'ay_max': 15.0,
        'v_min': 0.0,
        'v_max': 50.0,
        'discount_rate': 0.95,
        'velocity_scale': 0.8,
        'target_laps': 1,
        
        # 장애물 회피
        'enable_obstacles': True,
        'max_obstacles': 5,
        'safety_margin': 2.0,
    }
    
    ego_mpc = MPCRaceControllerObject(ego_vehicle, raceline, config=mpc_config)
    print("✅ Ego MPC initialized\n")
    
    # ========== NPC Vehicles (Pure Pursuit) ==========
    # ⭐ NPC 설정: progress로 스폰 위치 지정 (0.0 ~ 1.0)
    npc_configs = [
        {
            'name': 'NPC1',
            'progress': 0.01,       # 레이스라인 5% 지점
            'target_speed': 20.0,
            'lookahead_base': 8.0,
            'throttle_gain': 0.7,
        }
        # {
        #     'name': 'NPC2',
        #     'progress': 0.08,       # 레이스라인 8% 지점
        #     'target_speed': 30.0,
        #     'lookahead_base': 10.0,
        #     'throttle_gain': 0.8,
        # },
        # {
        #     'name': 'NPC3',
        #     'progress': 0.1,       # 레이스라인 8% 지점
        #     'target_speed': 40.0,
        #     'lookahead_base': 10.0,
        #     'throttle_gain': 0.8,
        # },
    ]

    print("🚗 Spawning NPC vehicles (Pure Pursuit)...\n")
    npc_controllers = []

    for cfg in npc_configs:
        name = cfg['name']
        if name == 'NPC2' or name == 'NPC3':
            vehicle = spawn_vehicle_at_raceline(
                world, raceline_npc, npc_bp,
                progress=cfg['progress'],
                name=name
            )
            if vehicle:
                pp_config = {
                    'target_speed':   cfg['target_speed'],
                    'lookahead_base': cfg['lookahead_base'],
                    'throttle_gain':  cfg['throttle_gain'],
                }
                controller = PurePursuitRacingController(vehicle, raceline_npc, config=pp_config)
                npc_controllers.append((name, controller))
        else:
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
                npc_controllers.append((name, controller))
    
    print(f"\n✅ Setup complete: Ego + {len(npc_controllers)} NPCs\n")
    
    # Visualizer
    print("📊 Initializing visualizer...")
    viz = RaceVisualizer(raceline)
    for i, (name, _) in enumerate(npc_controllers):
        viz.add_npc(name, color_idx=i)
    print("✅ Visualizer ready\n")
    
    # Spectator
    spectator = world.get_spectator()
    
    # Main Loop
    step = 0
    
    try:
        print("🏁 Starting race...\n")
        print("=" * 80)
        
        while True:
            world.tick()
            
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
                control, accel, kappa, _, _, ref_traj = ego_mpc.step(lookahead_wps)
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
            
            # Spectator
            ego_yaw = np.deg2rad(current_transform.rotation.yaw)
            camera_x = current_location.x - 10.0 * np.cos(ego_yaw)
            camera_y = current_location.y - 10.0 * np.sin(ego_yaw)
            camera_z = current_location.z + 5.0
            
            spectator.set_transform(carla.Transform(
                carla.Location(x=camera_x, y=camera_y, z=camera_z),
                carla.Rotation(pitch=-15, yaw=current_transform.rotation.yaw)
            ))
            
            # Visualization
            if step % 2 == 0:
                viz.update(
                    ego_vehicle,
                    ego_idx,
                    ego_mpc,
                    npc_controllers=npc_controllers,
                    lookahead_wps=lookahead_wps,
                    show_obstacles=True
                )
            
            # Logging
            if step % 10 == 0:
                velocity = ego_vehicle.get_velocity()
                speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
                progress = 100.0 * ego_idx / len(raceline)
                
                print(f"[Step {step:4d}] "
                      f"Ego: {speed*3.6:5.1f} km/h | "
                      f"Progress: {progress:5.1f}% | "
                      f"Z: {current_location.z:5.1f} m")
            
            # Race status
            if step % 100 == 0 and step > 0:
                print(f"\n[Step {step:4d}] Race Status:")
                ego_vel = ego_vehicle.get_velocity()
                ego_speed = np.sqrt(ego_vel.x**2 + ego_vel.y**2 + ego_vel.z**2)
                ego_progress = 100.0 * ego_idx / len(raceline)
                print(f"  Ego:   {ego_speed*3.6:5.1f} km/h | Progress: {ego_progress:5.1f}%")
                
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
            
            # # 종료 조건
            # if step > 10000:
            #     print("\n" + "=" * 80)
            #     print("⏱️ Timeout")
            #     break
            
            # progress = 100.0 * ego_idx / len(raceline)
            # if progress > 99.0:
            #     print("\n" + "=" * 80)
            #     print("🏁 Race completed!")
            #     break
    
    except KeyboardInterrupt:
        print("\n" + "=" * 80)
        print("⚠️ Interrupted")
    
    finally:
        print("\n🧹 Cleaning up...")
        
        try:
            client.set_timeout(2.0)
        except:
            pass
        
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