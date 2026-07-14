#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARLA MPC Agent with CommonRoad Raceline
Control input: [a, delta] (acceleration, steering angle)
"""

import sys
import math
import time
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from collections import deque
import pickle

try:
    import carla
except ImportError:
    print("CARLA Python API not found!")
    sys.exit(1)


def load_raceline(filename='town04_raceline_mincurv.pkl'):
    with open(filename, 'rb') as f:
        data = pickle.load(f)

    raceline = data['raceline']
    metadata = data.get('metadata', {})

    print(f"Loaded raceline: {len(raceline)} waypoints")
    print(f"  Method: {metadata.get('method', 'unknown')}")
    print(f"  Source: {metadata.get('source', 'unknown')}")

    # YAW OFFSET 계산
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


class MPCRaceController:
    """MPC Controller - Control input: [a, delta]"""

    def __init__(self, vehicle, raceline=None, config=None):
        self.vehicle = vehicle

        if config is None:
            config = {}

        self.wheel_base    = config.get('wheelbase', 2.875)
        self.horizon       = config.get('horizon', 10)
        self.dt            = config.get('dt', 0.1)

        # State weights: [x, y, θ, v]
        self.Q  = ca.diag(config.get('Q',  [100.0, 100.0, 50.0, 10.0]))
        # Control weights: [a, delta]
        self.R  = ca.diag(config.get('R',  [1.0, 50.0]))
        # Terminal weights
        self.Qf = ca.diag(config.get('Qf', [200.0, 200.0, 100.0, 100.0]))

        # Control limits
        self.a_min         = config.get('a_min', -5.0)
        self.a_max         = config.get('a_max',  5.0)
        self.max_steer_angle = config.get('max_steer_angle', 1.22)  # rad
        self.delta_min     = -self.max_steer_angle
        self.delta_max     =  self.max_steer_angle

        # State limits
        self.v_min         = config.get('v_min', 0.0)
        self.v_max         = config.get('v_max', 30.0)

        self.discount_rate = config.get('discount_rate', 0.95)
        self.velocity_scale = config.get('velocity_scale', 0.8)
        print(f"  Velocity scaling: {self.velocity_scale * 100:.0f}%")

        # Lap counter
        self.lap_count         = 0
        self.last_waypoint_idx = 0
        self.target_laps       = config.get('target_laps', 1)
        self.path_length       = len(raceline) if raceline else 0
        self.lap_threshold     = int(self.path_length * 0.9)

        self.prev_solution = None

        self.trajectory_history  = deque(maxlen=1000)
        self.optimal_trajectory  = None

        self.enable_viz = config.get('visualization', False)
        if self.enable_viz:
            self.setup_visualization()

        self.raceline = raceline
        self.setup_mpc()

        print("MPC Controller initialized")
        print(f"  Horizon: {self.horizon}")
        print(f"  dt: {self.dt}s")
        print(f"  Control: [a, delta]")
        print(f"  a    : [{self.a_min}, {self.a_max}] m/s²")
        print(f"  delta: [{np.rad2deg(self.delta_min):.1f}, {np.rad2deg(self.delta_max):.1f}] deg")
        print(f"  v_max: {self.v_max} m/s ({self.v_max*3.6:.1f} km/h)")

    # ------------------------------------------------------------------
    def setup_mpc(self):
        """Setup CasADi optimization - control: [a, delta]"""

        # State: [x, y, θ, v]
        x = ca.SX.sym('x', 4)
        # Control: [a, delta]
        u = ca.SX.sym('u', 2)

        pos_x = x[0]
        pos_y = x[1]
        theta = x[2]
        v     = x[3]

        a     = u[0]
        delta = u[1]   # steering angle [rad]

        # Bicycle kinematic model with delta
        # κ = tan(delta) / L
        # theta_dot = v * tan(delta) / L
        v_next     = v + self.dt * a
        theta_next = theta + self.dt * (v * ca.tan(delta) / self.wheel_base) \
                           + (self.dt**2 / 2) * (a * ca.tan(delta) / self.wheel_base)

        x_next = ca.vertcat(
            pos_x + (self.dt / 2) * (v * ca.cos(theta) + v_next * ca.cos(theta_next)),
            pos_y + (self.dt / 2) * (v * ca.sin(theta) + v_next * ca.sin(theta_next)),
            theta_next,
            v_next
        )

        self.f = ca.Function('f', [x, u], [x_next])

        # Optimization variables
        X   = ca.SX.sym('X',   4, self.horizon + 1)
        U   = ca.SX.sym('U',   2, self.horizon)
        P   = ca.SX.sym('P',   4)
        REF = ca.SX.sym('REF', 4, self.horizon + 1)

        # Cost function
        cost = 0
        for k in range(self.horizon):
            discount = self.discount_rate ** k
            state_error = ca.vertcat(
                X[0, k] - REF[0, k],
                X[1, k] - REF[1, k],
                ca.atan2(ca.sin(X[2, k] - REF[2, k]), ca.cos(X[2, k] - REF[2, k])),
                X[3, k] - REF[3, k]
            )
            cost += discount * ca.mtimes([state_error.T, self.Q, state_error])
            cost += ca.mtimes([U[:, k].T, self.R, U[:, k]])

        # Terminal cost
        state_error_final = ca.vertcat(
            X[0, self.horizon] - REF[0, self.horizon],
            X[1, self.horizon] - REF[1, self.horizon],
            ca.atan2(ca.sin(X[2, self.horizon] - REF[2, self.horizon]),
                     ca.cos(X[2, self.horizon] - REF[2, self.horizon])),
            X[3, self.horizon] - REF[3, self.horizon]
        )
        cost += ca.mtimes([state_error_final.T, self.Qf, state_error_final])

        # Constraints
        g = []
        g.append(X[:, 0] - P)  # 초기 조건
        for k in range(self.horizon):
            g.append(X[:, k+1] - self.f(X[:, k], U[:, k]))  # 동역학

        g = ca.vertcat(*g)

        Z      = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        params = ca.vertcat(P, ca.reshape(REF, -1, 1))

        nlp  = {'x': Z, 'f': cost, 'g': g, 'p': params}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 150,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 1e-3,
            'print_time': 0
        }

        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        self.n_eq   = 4 + 4 * self.horizon

    # ------------------------------------------------------------------
    def solve(self, current_state, ref_traj):
        """Solve MPC - returns (acceleration, delta, success)"""

        # ✅ current theta를 ref yaw 기준으로 연속화
        current_state = current_state.copy()
        ref_yaw_0 = ref_traj[2, 0]
        
        diff = current_state[2] - ref_yaw_0
        diff = np.arctan2(np.sin(diff), np.cos(diff))  # [-pi, pi]로 wrap
        current_state[2] = ref_yaw_0 + diff  # ref 기준 연속값
        
        # ✅ ref_traj yaw도 연속화 (k=0 기준)
        ref_traj = ref_traj.copy()
        for k in range(1, self.horizon + 1):
            diff = ref_traj[2, k] - ref_traj[2, k-1]
            diff = np.arctan2(np.sin(diff), np.cos(diff))
            ref_traj[2, k] = ref_traj[2, k-1] + diff
            
        X0 = np.zeros((4, self.horizon + 1))
        for i in range(self.horizon + 1):
            X0[:, i] = ref_traj[:, i]
        X0[:, 0] = current_state

        U0 = np.zeros((2, self.horizon))
        Z0 = np.concatenate((X0.reshape(-1, order='F'), U0.reshape(-1, order='F')))

        # State bounds
        lbx_states, ubx_states = [], []
        for _ in range(self.horizon + 1):
            lbx_states.extend([-ca.inf, -ca.inf, -ca.pi, self.v_min])
            ubx_states.extend([ ca.inf,  ca.inf,  ca.pi, self.v_max])

        # Control bounds: [a, delta] - 정적 제약만
        lbx_controls, ubx_controls = [], []
        for _ in range(self.horizon):
            lbx_controls.extend([self.a_min,   self.delta_min])
            ubx_controls.extend([self.a_max,   self.delta_max])

        lbx = lbx_states + lbx_controls
        ubx = ubx_states + ubx_controls

        lbg = [0.0] * self.n_eq
        ubg = [0.0] * self.n_eq

        p_val = np.concatenate((current_state, ref_traj.reshape(-1, order='F')))

        # Warm start
        if self.prev_solution is not None:
            X_prev = self.prev_solution['X']
            U_prev = self.prev_solution['U']
            X_warm = np.hstack([X_prev[:, 1:], X_prev[:, -1:]])
            U_warm = np.hstack([U_prev[:, 1:], U_prev[:, -1:]])
            x0     = np.concatenate((X_warm.reshape(-1, order='F'),
                                     U_warm.reshape(-1, order='F')))
            lam_x0 = self.prev_solution['lam_x']
            lam_g0 = self.prev_solution['lam_g']
        else:
            x0     = Z0
            lam_x0 = np.zeros(len(lbx))
            lam_g0 = np.zeros(self.n_eq)

        try:
            sol = self.solver(
                x0=x0, lam_x0=lam_x0, lam_g0=lam_g0,
                lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg, p=p_val
            )

            Z_sol     = sol['x'].full().flatten()
            n_states  = 4 * (self.horizon + 1)
            X_opt     = Z_sol[:n_states].reshape((4, self.horizon + 1), order='F')
            U_opt     = Z_sol[n_states:].reshape((2, self.horizon), order='F')

            self.prev_solution = {
                'x':     Z_sol,
                'lam_x': sol['lam_x'].full().flatten(),
                'lam_g': sol['lam_g'].full().flatten(),
                'X':     X_opt,
                'U':     U_opt,
            }

            acceleration = float(U_opt[0, 0])
            delta        = float(U_opt[1, 0])   # steering angle [rad]

            self.optimal_trajectory = (X_opt[0, :], X_opt[1, :])
            # ================= DEBUG =================
            theta     = current_state[2]
            theta_ref = ref_traj[2, 0]

            yaw_err = math.atan2(
                math.sin(theta - theta_ref),
                math.cos(theta - theta_ref)
            )

            print("\n[DEBUG MPC]")
            print(f"  ego yaw      : {math.degrees(theta):+.2f} deg")
            print(f"  ref yaw      : {math.degrees(theta_ref):+.2f} deg")
            print(f"  yaw error    : {math.degrees(yaw_err):+.2f} deg")
            print(f"  MPC delta    : {math.degrees(delta):+.2f} deg")
            print("========================================\n")
            # =========================================

            # === Predict yaw change direction ===
            v = current_state[3]
            L = self.wheel_base

            theta_dot = v * math.tan(delta) / L
            theta_pred = theta + self.dt * theta_dot

            pred_err = math.atan2(
                math.sin(theta_pred - theta_ref),
                math.cos(theta_pred - theta_ref)
            )

            print(f"  predicted yaw after 1 step : {math.degrees(theta_pred):+.2f} deg")
            print(f"  predicted yaw error        : {math.degrees(pred_err):+.2f} deg")

            return acceleration, delta, True

        except Exception as e:
            print(f"MPC solve failed: {e}")
            return 0.0, 0.0, False

    # ------------------------------------------------------------------
    def step(self, waypoints):
        """Execute one control step - returns (control, accel, delta)"""

        current_state = self.get_state()
        ref_traj      = self.get_reference_trajectory(waypoints, current_state[3])

        acceleration, delta, success = self.solve(current_state, ref_traj)

        self.trajectory_history.append((current_state[0], current_state[1]))

        control = carla.VehicleControl()


        if success:
            # delta → CARLA steer (normalized)
            # delta_clipped   = np.clip(delta, self.delta_min, self.delta_max)
            # control.steer   = float(delta_clipped / self.max_steer_angle)
            control.steer = delta

            if acceleration > 0:
                control.throttle = float(np.clip(acceleration / self.a_max, 0.0, 1.0))
                control.brake    = 0.0
            else:
                control.throttle = 0.0
                control.brake    = float(np.clip(-acceleration / abs(self.a_min), 0.0, 1.0))

            control.hand_brake         = False
            control.reverse            = False
            control.manual_gear_shift  = False

            print("\n[DEBUG CARLA APPLY]")
            print(f"  delta (rad)     : {delta:+.4f}")
            print(f"  steer command   : {control.steer:+.4f}")
            print("==========================\n")

            return control, acceleration, delta

        else:
            control.throttle           = 0.0
            control.brake              = 0.5
            control.steer              = 0.0
            control.hand_brake         = False
            control.reverse            = False
            control.manual_gear_shift  = False
            return control, 0.0, 0.0

    # ------------------------------------------------------------------
    def get_state(self):
        """[x, y, θ, v]"""
        transform = self.vehicle.get_transform()
        velocity  = self.vehicle.get_velocity()
        x     = transform.location.x
        y     = transform.location.y
        theta = np.deg2rad(transform.rotation.yaw)
        v     = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        # print(f"  CARLA yaw: {transform.rotation.yaw:.2f}°  →  theta: {np.rad2deg(theta):.2f}°")
        # print(f"  Raceline yaw[0]: {np.rad2deg(self.raceline[0]['yaw']):.2f}°")
        return np.array([x, y, theta, v])

    # def get_reference_trajectory(self, waypoints):
    #     ref_traj = np.zeros((4, self.horizon + 1))

    #     if len(waypoints) < self.horizon + 1:
    #         waypoints_extended = list(waypoints) + [waypoints[-1]] * (self.horizon + 1 - len(waypoints))
    #     else:
    #         waypoints_extended = waypoints[:self.horizon + 1]

    #     for i in range(self.horizon + 1):
    #         wp = waypoints_extended[i]
    #         ref_traj[0, i] = wp['x']
    #         ref_traj[1, i] = wp['y']
    #         ref_traj[2, i] = wp['yaw']
    #         ref_traj[3, i] = wp['velocity'] * self.velocity_scale

    #     return ref_traj

    def get_reference_trajectory(self, waypoints, current_speed):
        ref_traj = np.zeros((4, self.horizon + 1))
        
        # raceline 간격 (약 0.5m)
        ds = 0.5  # 또는 실제 계산
        
        for k in range(self.horizon + 1):
            # k스텝 후 예상 이동 거리
            # 속도가 변하므로 현재 속도 기준으로 근사
            s_k = k * self.dt * max(current_speed, 2.0)
            
            # 거리에 해당하는 waypoint 인덱스
            wp_idx = int(s_k / ds)
            wp_idx = min(wp_idx, len(waypoints) - 1)
            
            wp = waypoints[wp_idx]
            ref_traj[0, k] = wp['x']
            ref_traj[1, k] = wp['y']
            ref_traj[2, k] = wp['yaw']
            ref_traj[3, k] = wp['velocity'] * self.velocity_scale
        
        return ref_traj
        
    def get_lookahead_waypoints(self, current_location, lookahead=25):
        min_dist    = float('inf')
        closest_idx = 0

        for i, wp in enumerate(self.raceline):
            dx   = wp['x'] - current_location.x
            dy   = wp['y'] - current_location.y
            dist = np.sqrt(dx**2 + dy**2)
            if dist < min_dist:
                min_dist    = dist
                closest_idx = i

        # Lap 체크
        if self.last_waypoint_idx > self.lap_threshold and \
                closest_idx < int(self.path_length * 0.1):
            self.lap_count += 1
            print(f"\n🏁 Lap {self.lap_count} completed!")

        self.last_waypoint_idx = closest_idx

        lookahead_wps = []
        for i in range(lookahead):
            idx = (closest_idx + i) % len(self.raceline)
            lookahead_wps.append(self.raceline[idx])

        return lookahead_wps, closest_idx

    # def get_lookahead_waypoints(self, current_location, lookahead=25):
        
    #     # 현재 차량 heading
    #     current_state = self.get_state()
    #     theta = current_state[2]
    #     heading = np.array([np.cos(theta), np.sin(theta)])
        
    #     min_dist    = float('inf')
    #     closest_idx = self.last_waypoint_idx  # 기본값 유지
        
    #     search_window = 80  # 넉넉하게
        
    #     for i in range(search_window):
    #         idx = (self.last_waypoint_idx + i) % len(self.raceline)
    #         wp  = self.raceline[idx]
            
    #         dx = wp['x'] - current_location.x
    #         dy = wp['y'] - current_location.y
            
    #         # ✅ heading 기반 필터: 앞쪽만
    #         vec_wp = np.array([dx, dy])
    #         if np.dot(vec_wp, heading) < 0:
    #             continue  # 뒤쪽 waypoint skip
            
    #         dist = np.sqrt(dx**2 + dy**2)
    #         if dist < min_dist:
    #             min_dist    = dist
    #             closest_idx = idx
        
    #     # ==================== Lap 체크 ====================
    #     if self.last_waypoint_idx > self.lap_threshold and \
    #             closest_idx < int(self.path_length * 0.1):
    #         self.lap_count += 1
    #         print(f"\n🏁 Lap {self.lap_count} completed!")
        
    #     self.last_waypoint_idx = closest_idx
        
    #     # Lookahead 구간 추출
    #     lookahead_wps = []
    #     for i in range(lookahead):
    #         idx = (closest_idx + i) % len(self.raceline)
    #         lookahead_wps.append(self.raceline[idx])
        
    #     return lookahead_wps, closest_idx
    
    def is_finished(self):
        return self.lap_count >= self.target_laps

    # ------------------------------------------------------------------
    def setup_visualization(self):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.current_pos_plot,  = self.ax.plot([], [], 'ro', markersize=12, label='Vehicle', zorder=5)
        self.trajectory_plot,   = self.ax.plot([], [], 'b-', linewidth=2,  label='History',  alpha=0.7)
        self.optimal_path_plot, = self.ax.plot([], [], 'r--', linewidth=3, label='MPC Path', alpha=0.8)
        self.waypoints_plot,    = self.ax.plot([], [], 'g*', markersize=10, label='Raceline', alpha=0.6)
        self.ax.set_xlabel('X (m)'); self.ax.set_ylabel('Y (m)')
        self.ax.set_title('MPC Controller [a, delta]', fontweight='bold')
        self.ax.legend(); self.ax.grid(True, alpha=0.3); self.ax.set_aspect('equal')
        plt.tight_layout()

    def update_visualization(self, waypoints=None):
        if not self.enable_viz:
            return
        current_state = self.get_state()
        self.current_pos_plot.set_data([current_state[0]], [current_state[1]])
        if len(self.trajectory_history) > 1:
            self.trajectory_plot.set_data(
                [p[0] for p in self.trajectory_history],
                [p[1] for p in self.trajectory_history])
        if self.optimal_trajectory is not None:
            self.optimal_path_plot.set_data(*self.optimal_trajectory)
        if waypoints is not None:
            self.waypoints_plot.set_data([wp['x'] for wp in waypoints],
                                         [wp['y'] for wp in waypoints])
        zoom = 100
        self.ax.set_xlim([current_state[0]-zoom, current_state[0]+zoom])
        self.ax.set_ylim([current_state[1]-zoom, current_state[1]+zoom])
        self.fig.canvas.draw(); self.fig.canvas.flush_events()


# ======================================================================
def main():
    print("Connecting to CARLA...")
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)

    world = client.load_world('Town04')
    print(f"Connected: {world.get_map().name}")

    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]

    for actor in world.get_actors():
        tid = actor.type_id.lower()
        if "traffic" in tid or "speed" in tid or "sign" in tid:
            try:
                actor.set_collision_enabled(carla.CollisionEnabled.NoCollision)
            except:
                pass

    raceline, metadata = load_raceline('routes/town04_raceline_mincurv13.pkl')

    first_wp = raceline[0]
    print(f"\n📍 Spawn location: ({first_wp['x']:.2f}, {first_wp['y']:.2f})")

    map_obj         = world.get_map()
    waypoint_on_road = map_obj.get_waypoint(
        carla.Location(x=first_wp['x'], y=first_wp['y'], z=0.0),
        project_to_road=True)
    spawn_z = (waypoint_on_road.transform.location.z + 1.0) if waypoint_on_road else 1.0

    spawn_transform = carla.Transform(
        carla.Location(x=first_wp['x'], y=first_wp['y'], z=spawn_z),
        carla.Rotation(yaw=np.rad2deg(first_wp['yaw']))
    )

    vehicle = None
    for attempt in range(5):
        spawn_transform.location.z = spawn_z + attempt * 0.5
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
        if vehicle:
            print(f"✅ Vehicle spawned (attempt {attempt+1})")
            break
        time.sleep(0.5)

    if vehicle is None:
        print("❌ Failed to spawn vehicle"); return

    time.sleep(1.0)

    mpc_config = {
        'wheelbase':      2.875,
        'horizon':        15,
        'dt':             0.1,
        'Q':              [50.0, 50.0, 10.0, 10.0],
        'R':              [0.1,   0.1],          # [a, delta]
        'Qf':             [200.0, 200.0, 30.0, 10.0],
        'a_min':          -10.0,
        'a_max':           10.0,
        'max_steer_angle': 1.22,                  # rad (~70°)
        'v_min':           0.0,
        'v_max':          30.0,
        'discount_rate':   1.0,
        'velocity_scale':  0.5,
        'visualization':   True,
        'target_laps':     1,
    }

    mpc       = MPCRaceController(vehicle, raceline, config=mpc_config)
    lookahead = 50
    spectator = world.get_spectator()
    step      = 0

    print("\n🏁 Starting race...")

    try:
        while True:
            current_location = vehicle.get_location()

            if mpc.is_finished():
                print(f"\n🏁 Race finished! {mpc.lap_count} lap(s) completed")
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
                break

            lookahead_waypoints, closest_idx = mpc.get_lookahead_waypoints(
                current_location, lookahead=lookahead)


            control, accel, delta = mpc.step(lookahead_waypoints)
            vehicle.apply_control(control)
            
            if step % 10 == 0:
                vt = vehicle.get_transform()
                spectator.set_transform(carla.Transform(
                    vt.location + carla.Location(z=60),
                    carla.Rotation(pitch=-90)))

            if step % 5 == 0:
                mpc.update_visualization(lookahead_waypoints)

                velocity  = vehicle.get_velocity()
                speed     = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
                # ref_traj  = mpc.get_reference_trajectory(lookahead_waypoints, current_state[3])
                # v_ref     = ref_traj[3, 0]

                cte = min(
                    np.sqrt((current_location.x - wp['x'])**2 +
                            (current_location.y - wp['y'])**2)
                    for wp in lookahead_waypoints[:5])
                
                # print(f"ref_yaw{ref_traj[2, 0]}")
                print(f"\n{'='*70}")
                print(f"Step {step:4d} | Progress: {closest_idx}/{len(raceline)} "
                      f"({100*closest_idx/len(raceline):.1f}%)")
                print(f"{'='*70}")
                print(f"Position: ({current_location.x:6.1f}, {current_location.y:6.1f}) | CTE: {cte:5.2f}m")
                # print(f"Velocity: {speed:5.1f} m/s | Ref: {v_ref:5.1f} m/s")
                print(f"\nControl Inputs:")
                print(f"  Acceleration: {accel:+6.2f} m/s²")
                print(f"  Delta:        {np.rad2deg(delta):+6.2f} deg  ({delta:+.4f} rad)")
                print(f"\nCARLA Control:")
                print(f"  Throttle: {control.throttle:.3f}")
                print(f"  Brake:    {control.brake:.3f}")
                print(f"  Steer:    {control.steer:+.3f}")
                print(f"{'='*70}")

            time.sleep(0.1)
            step += 1

            if step > 3000:
                print("\n⏱️ Timeout"); break

        print(f"\nFinished after {step} steps ({step*0.1:.1f}s)")
        if mpc.enable_viz:
            input("\nPress Enter to exit...")

    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback; traceback.print_exc()
    finally:
        print("\nCleaning up...")
        if vehicle is not None:
            vehicle.destroy()
        print("Done!")


if __name__ == '__main__':
    main()