"""
mpc_race_controller.py
CARLA MPC Race Controller with MORAI-style Obstacle Avoidance
"""

import numpy as np
import casadi as ca
import pickle
import matplotlib.pyplot as plt
from collections import deque
import carla


class MPCOptimizer:
    """CasADi MPC solver with obstacle avoidance"""
    
    def __init__(self, config):
        # Vehicle parameters
        self.wheel_base = config.get('wheelbase', 2.875)
        self.max_steer_angle = config.get('max_steer_angle', 1.22)
        
        # MPC parameters
        self.horizon = config.get('horizon', 15)
        self.dt = config.get('dt', 0.1)
        
        # Weights
        self.Q = ca.diag(config.get('Q', [0.07, 0.07, 5.0, 0.04]))
        self.R = ca.diag(config.get('R', [0.04, 500.0]))
        self.Qf = ca.diag(config.get('Qf', [0.1, 0.1, 5.0, 0.04]))
        
        # Control limits
        self.a_min = config.get('a_min', -8.0)
        self.a_max = config.get('a_max', 8.0)
        self.ay_max = config.get('ay_max', 15.0)
        
        # Curvature limits
        kappa_from_steer = np.tan(self.max_steer_angle) / self.wheel_base
        self.kappa_max = min(kappa_from_steer, 0.2)
        self.kappa_min = -self.kappa_max
        
        # State limits
        self.v_min = config.get('v_min', 0.0)
        self.v_max = config.get('v_max', 50.0)
        
        self.discount_rate = config.get('discount_rate', 0.95)
        
        # ⭐ 장애물 회피 설정
        self.enable_obstacles = config.get('enable_obstacles', False)
        self.max_obstacles = config.get('max_obstacles', 5)
        self.safety_margin = config.get('safety_margin', 2.0)
        
        # 회피 상태 변수
        self.avoiding_vehicle_id = None
        self.avoiding_side = None
        
        self.prev_solution = None
        self.last_predicted_traj = None
        self.last_ref_traj = None
        
        self._setup_mpc()
        
        print(f"MPC Optimizer initialized")
        print(f"  Horizon: {self.horizon}, dt: {self.dt}s")
        print(f"  Curvature: ±{self.kappa_max:.4f} (1/m)")
        print(f"  ay_max: {self.ay_max} m/s²")
        if self.enable_obstacles:
            print(f"  Obstacle avoidance: ON (max={self.max_obstacles}, margin={self.safety_margin}m)")
    
    def _setup_mpc(self):
        """Setup CasADi optimization"""
        N = self.horizon
        dt = self.dt
        
        X = ca.SX.sym('X', 4, N + 1)
        U = ca.SX.sym('U', 2, N)
        P = ca.SX.sym('P', 4)
        REF = ca.SX.sym('REF', 4, N + 1)
        
        # ⭐ 장애물 파라미터
        if self.enable_obstacles:
            OBS = ca.SX.sym('OBS', self.max_obstacles * (N + 1), 3)
        
        # Dynamics
        x = ca.SX.sym('x', 4)
        u = ca.SX.sym('u', 2)
        pos_x, pos_y, theta, v = x[0], x[1], x[2], x[3]
        a, kappa = u[0], u[1]
        
        theta_next = theta + dt * kappa * v + (dt**2 / 2) * kappa * a
        v_next = v + dt * a
        
        x_next = ca.vertcat(
            pos_x + (dt / 2) * (v * ca.cos(theta) + v_next * ca.cos(theta_next)),
            pos_y + (dt / 2) * (v * ca.sin(theta) + v_next * ca.sin(theta_next)),
            theta_next,
            v_next
        )
        self.f = ca.Function('f', [x, u], [x_next])
        
        # Cost function
        cost = 0
        for k in range(N):
            discount = self.discount_rate ** k
            state_error = ca.vertcat(
                X[0, k] - REF[0, k],
                X[1, k] - REF[1, k],
                ca.atan2(ca.sin(X[2, k] - REF[2, k]), ca.cos(X[2, k] - REF[2, k])),
                X[3, k] - REF[3, k]
            )
            cost += discount * ca.mtimes([state_error.T, self.Q, state_error])
            cost += ca.mtimes([U[:, k].T, self.R, U[:, k]])
        
        # Rate penalty
        for k in range(1, N):
            accel_rate = (U[0, k] - U[0, k-1]) / dt
            kappa_rate = (U[1, k] - U[1, k-1]) / dt
            cost += 5.0 * accel_rate**2
            cost += 1.0 * kappa_rate**2
        
        # Terminal cost
        state_error_final = ca.vertcat(
            X[0, N] - REF[0, N],
            X[1, N] - REF[1, N],
            ca.atan2(ca.sin(X[2, N] - REF[2, N]), ca.cos(X[2, N] - REF[2, N])),
            X[3, N] - REF[3, N]
        )
        cost += ca.mtimes([state_error_final.T, self.Qf, state_error_final])
        
        # Constraints
        g = [X[:, 0] - P]
        for k in range(N):
            g.append(X[:, k + 1] - self.f(X[:, k], U[:, k]))
        
        # ⭐ 장애물 제약
        if self.enable_obstacles:
            for k in range(N + 1):
                for i in range(self.max_obstacles):
                    obs_idx = i * (N + 1) + k
                    x_obs = OBS[obs_idx, 0]
                    y_obs = OBS[obs_idx, 1]
                    r_obs = OBS[obs_idx, 2]
                    
                    dist_sq = (X[0, k] - x_obs)**2 + (X[1, k] - y_obs)**2
                    g.append(dist_sq - (self.safety_margin + r_obs)**2)
        
        g = ca.vertcat(*g)
        
        # Bounds templates
        lbx_states, ubx_states = [], []
        for _ in range(N + 1):
            lbx_states.extend([-ca.inf, -ca.inf, -ca.pi, self.v_min])
            ubx_states.extend([ca.inf, ca.inf, ca.pi, self.v_max])
        
        lbx_controls, ubx_controls = [], []
        for _ in range(N):
            lbx_controls.extend([self.a_min, self.kappa_min])
            ubx_controls.extend([self.a_max, self.kappa_max])
        
        self.lbx_template = lbx_states + lbx_controls
        self.ubx_template = ubx_states + ubx_controls
        
        # Constraint bounds
        n_eq = 4 + 4 * N
        self.lbg = [0.0] * n_eq
        self.ubg = [0.0] * n_eq
        
        if self.enable_obstacles:
            n_obs = self.max_obstacles * (N + 1)
            self.lbg += [0.0] * n_obs
            self.ubg += [ca.inf] * n_obs
        
        # Solver
        Z = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        
        if self.enable_obstacles:
            params = ca.vertcat(P, ca.reshape(REF, -1, 1), ca.reshape(OBS, -1, 1))
        else:
            params = ca.vertcat(P, ca.reshape(REF, -1, 1))
        
        nlp = {'x': Z, 'f': cost, 'g': g, 'p': params}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 150,
            'ipopt.tol': 1e-3,
            'print_time': 0
        }
        
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
    
    def _prepare_obstacle_params(self, current_state, world):
        """Prepare obstacle parameters (stationary vehicles only)"""
        N = self.horizon
        obs_param = np.zeros((self.max_obstacles * (N + 1), 3))
        
        if world is None:
            obs_param[:, 0] = 1e6
            obs_param[:, 1] = 1e6
            obs_param[:, 2] = 0.1
            return obs_param, 0
        
        # Get nearby vehicles
        actors = world.get_actors()
        vehicles = actors.filter('vehicle.*')
        
        ego_loc = carla.Location(x=current_state[0], y=current_state[1], z=0.0)
        ego_heading = current_state[2]
        
        nearby_vehicles = []
        for vehicle in vehicles:
            v_loc = vehicle.get_location()
            dist = ego_loc.distance(v_loc)

            if dist < 70.0 and dist > 0.0:
                # Forward check
                dx = v_loc.x - ego_loc.x
                dy = v_loc.y - ego_loc.y
                angle = np.arctan2(dy, dx)
                angle_diff = abs(np.arctan2(
                    np.sin(angle - ego_heading),
                    np.cos(angle - ego_heading)
                ))

                if angle_diff < np.deg2rad(90):
                    nearby_vehicles.append((dist, vehicle))
        
        nearby_vehicles.sort(key=lambda x: x[0])
        nearby_vehicles = nearby_vehicles[:self.max_obstacles]
        
        n_hard = 0
        VEHICLE_LENGTH = 3.93
        VEHICLE_WIDTH = 1.703
        vehicle_radius = np.sqrt(VEHICLE_LENGTH**2 + VEHICLE_WIDTH**2) / 2.0
        
        for obs_idx, (dist, vehicle) in enumerate(nearby_vehicles):
            v_loc = vehicle.get_location()
            v_vel = vehicle.get_velocity()
            speed = np.sqrt(v_vel.x**2 + v_vel.y**2 + v_vel.z**2)
            
            is_stationary = speed < 0.5
            
            if is_stationary:
                # Hard constraint
                for k in range(N + 1):
                    param_idx = obs_idx * (N + 1) + k
                    obs_param[param_idx, 0] = v_loc.x
                    obs_param[param_idx, 1] = v_loc.y
                    obs_param[param_idx, 2] = vehicle_radius
                n_hard += 1
            else:
                # Skip constraint
                for k in range(N + 1):
                    param_idx = obs_idx * (N + 1) + k
                    obs_param[param_idx, 0] = 1e6
                    obs_param[param_idx, 1] = 1e6
                    obs_param[param_idx, 2] = 0.1
        
        # Fill remaining slots
        for obs_idx in range(len(nearby_vehicles), self.max_obstacles):
            for k in range(N + 1):
                param_idx = obs_idx * (N + 1) + k
                obs_param[param_idx, 0] = 1e6
                obs_param[param_idx, 1] = 1e6
                obs_param[param_idx, 2] = 0.1
        
        return obs_param, n_hard
    
    def get_reference_trajectory_with_avoidance(self, lookahead_wps, current_velocity, 
                                                current_heading, world=None, ego_position=None):
        N = self.horizon
        dt = self.dt
        n_wps = len(lookahead_wps)
        
        # Arc length
        s_cumul = np.zeros(n_wps)
        for i in range(1, n_wps):
            dx = lookahead_wps[i]['x'] - lookahead_wps[i-1]['x']
            dy = lookahead_wps[i]['y'] - lookahead_wps[i-1]['y']
            s_cumul[i] = s_cumul[i-1] + np.sqrt(dx**2 + dy**2)
        
        # ⭐⭐⭐ Obstacle analysis ⭐⭐⭐
        active_offset = 0.0
        velocity_boost = 1.0
        
        if self.enable_obstacles and world is not None:
            # Get obstacles
            actors = world.get_actors()
            vehicles = actors.filter('vehicle.*')
            
            if ego_position is not None:
                ego_x, ego_y = ego_position
            else:
                ego_x = lookahead_wps[0]['x']
                ego_y = lookahead_wps[0]['y']
            
            ego_dir_x = np.cos(current_heading)
            ego_dir_y = np.sin(current_heading)
            
            # Find closest front vehicle
            closest_vehicle = None
            min_dist = float('inf')
            
            for vehicle in vehicles:
                v_loc = vehicle.get_location()
                dist = np.sqrt((v_loc.x - ego_x)**2 + (v_loc.y - ego_y)**2)

                if dist < 70.0 and dist > 0.0:
                    # Forward distance
                    to_v_x = v_loc.x - ego_x
                    to_v_y = v_loc.y - ego_y
                    forward_dist = to_v_x * ego_dir_x + to_v_y * ego_dir_y

                    if forward_dist > 0 and dist < min_dist:
                        closest_vehicle = vehicle
                        min_dist = dist
            
            # ⭐⭐⭐ Avoidance logic ⭐⭐⭐
            if closest_vehicle is not None:
                v_loc = closest_vehicle.get_location()
                v_vel = closest_vehicle.get_velocity()
                vehicle_speed = np.sqrt(v_vel.x**2 + v_vel.y**2 + v_vel.z**2)
                is_stationary = vehicle_speed < 1.0
                
                vehicle_id = closest_vehicle.id
                
                # Parameters
                if is_stationary:
                    IGNORE_DISTANCE = 150.0
                    OFFSET_DISTANCE = 80.0
                    MAX_OFFSET = 2.5
                    MIN_OFFSET_FACTOR = 0.7
                else:
                    IGNORE_DISTANCE = 150.0  # 40~150m 시나리오 전체 커버
                    OFFSET_DISTANCE = 60.0   # 60m 이내면 최대 offset
                    MAX_OFFSET = 4.0
                    MIN_OFFSET_FACTOR = 0.6
                
                # Forward distance
                to_vehicle_x = v_loc.x - ego_x
                to_vehicle_y = v_loc.y - ego_y
                forward_dist = to_vehicle_x * ego_dir_x + to_vehicle_y * ego_dir_y
                
                # NPC 차량 길이(~4m) + 여유 고려: 충분히 지나쳤을 때만 복귀
                OVERTAKE_THRESHOLD = -5.0

                if min_dist > IGNORE_DISTANCE:
                    # Too far
                    active_offset = 0.0
                    velocity_boost = 1.0
                    self.avoiding_vehicle_id = None
                    self.avoiding_side = None

                elif forward_dist < OVERTAKE_THRESHOLD and min_dist > 20.0:
                    # 충분히 지나쳤고(뒤에 있고) + 거리도 충분할 때만 복귀
                    active_offset = 0.0
                    velocity_boost = 1.0
                    if self.avoiding_vehicle_id == vehicle_id:
                        self.avoiding_vehicle_id = None
                        self.avoiding_side = None
                
                else:
                    # ⭐ Determine avoidance direction
                    wp_0 = lookahead_wps[0]
                    wp_heading = wp_0['yaw']
                    
                    normal_x = -np.sin(wp_heading)
                    normal_y = np.cos(wp_heading)
                    
                    dx_v = v_loc.x - wp_0['x']
                    dy_v = v_loc.y - wp_0['y']
                    vehicle_lateral = normal_x * dx_v + normal_y * dy_v
                    
                    DEAD_ZONE = 1.5
                    
                    # Hysteresis
                    if self.avoiding_vehicle_id == vehicle_id and self.avoiding_side is not None:
                        if abs(vehicle_lateral) < DEAD_ZONE * 2:
                            avoid_side = self.avoiding_side
                        else:
                            avoid_side = "RIGHT" if vehicle_lateral > 0 else "LEFT"
                            self.avoiding_side = avoid_side
                    else:
                        if abs(vehicle_lateral) < DEAD_ZONE:
                            avoid_side = self.avoiding_side if self.avoiding_side else "RIGHT"
                        else:
                            avoid_side = "RIGHT" if vehicle_lateral > 0 else "LEFT"
                        
                        self.avoiding_vehicle_id = vehicle_id
                        self.avoiding_side = avoid_side
                    
                    target_offset = -MAX_OFFSET if avoid_side == "RIGHT" else +MAX_OFFSET
                    
                    # Offset factor
                    if min_dist < OFFSET_DISTANCE:
                        offset_factor = max((OFFSET_DISTANCE - min_dist) / OFFSET_DISTANCE, MIN_OFFSET_FACTOR)
                    else:
                        offset_factor = MIN_OFFSET_FACTOR * (IGNORE_DISTANCE - min_dist) / (IGNORE_DISTANCE - OFFSET_DISTANCE)
                        offset_factor = max(offset_factor, 0.0)
                    
                    active_offset = target_offset * offset_factor

                    # Velocity strategy
                    if is_stationary:
                        if min_dist < 10.0:
                            velocity_boost = 0.3
                        elif min_dist < 30.0:
                            velocity_boost = 0.6
                        else:
                            velocity_boost = 1.0
                    else:
                        velocity_boost = 1.0
        
        # ⭐ Velocity profile
        wp_vel = np.zeros(n_wps)
        for i in range(n_wps):
            kappa = abs(lookahead_wps[i]['curvature'])
            if kappa > 1e-4:
                v_safe = np.sqrt(self.ay_max / kappa) * 0.7
                wp_vel[i] = min(lookahead_wps[i]['velocity'], v_safe)
            else:
                wp_vel[i] = lookahead_wps[i]['velocity']
        
        wp_vel = wp_vel * velocity_boost
        wp_vel = np.clip(wp_vel, self.v_min, self.v_max)
        
        # Backward smoothing
        for i in range(n_wps - 2, -1, -1):
            ds_i = max(s_cumul[i+1] - s_cumul[i], 0.01)
            dt_i = ds_i / max(current_velocity, 1.0)
            wp_vel[i] = min(wp_vel[i], wp_vel[i+1] + self.a_max * dt_i)
        
        # Generate reference
        ref_traj = np.zeros((4, N + 1))
        s_k = 0.0
        
        for k in range(N + 1):
            wp_idx = int(np.searchsorted(s_cumul, s_k))
            wp_idx = min(wp_idx, n_wps - 1)
            
            wp = lookahead_wps[wp_idx]
            wp_x = wp['x']
            wp_y = wp['y']
            raw_heading = wp['yaw']
            
            # Apply offset
            normal_x = -np.sin(raw_heading)
            normal_y = np.cos(raw_heading)
            
            ref_traj[0, k] = wp_x + active_offset * normal_x
            ref_traj[1, k] = wp_y + active_offset * normal_y
            
            # Heading unwrap
            if k == 0:
                diff = raw_heading - current_heading
                if diff > np.pi:
                    raw_heading -= 2*np.pi
                elif diff < -np.pi:
                    raw_heading += 2*np.pi
                ref_traj[2, k] = raw_heading
            else:
                diff = raw_heading - ref_traj[2, k-1]
                if diff > np.pi:
                    raw_heading -= 2*np.pi
                elif diff < -np.pi:
                    raw_heading += 2*np.pi
                ref_traj[2, k] = raw_heading
            
            ref_traj[3, k] = wp_vel[wp_idx]
            
            if k < N:
                s_k += ref_traj[3, k] * dt
        
        self.last_ref_traj = ref_traj.copy()
        return ref_traj
    
    def solve(self, current_state, ref_traj, world=None):
        """Solve MPC with dynamic constraints"""
        N = self.horizon
        
        # Dynamic bounds (velocity-dependent curvature)
        lbx = self.lbx_template.copy()
        ubx = self.ubx_template.copy()
        
        n_states = 4 * (N + 1)
        ego_speed = max(current_state[3], 2.0)
        for k in range(N):
            # 실제 속도와 reference 속도 중 작은 값 사용 (보수적 curvature 한계 방지)
            v_k = max(min(ego_speed, ref_traj[3, k]), 2.0)
            kappa_dynamic = self.ay_max / (v_k ** 2)
            kappa_max_k = min(kappa_dynamic, self.kappa_max)
            kappa_min_k = max(-kappa_dynamic, self.kappa_min)

            idx = n_states + k * 2 + 1
            lbx[idx] = kappa_min_k
            ubx[idx] = kappa_max_k
        
        # Obstacle parameters
        if self.enable_obstacles:
            obs_param, n_hard = self._prepare_obstacle_params(current_state, world)
        
        # Initial guess (warm start: 이전 해 사용)
        if self.prev_solution is not None:
            # 이전 해를 한 스텝 shift해서 초기값으로 사용
            X_prev = self.prev_solution['X']
            U_prev = self.prev_solution['U']
            X0 = np.hstack([X_prev[:, 1:], X_prev[:, -1:]])
            U0 = np.hstack([U_prev[:, 1:], U_prev[:, -1:]])
            X0[:, 0] = current_state
        else:
            X0 = ref_traj.copy()
            X0[:, 0] = current_state
            U0 = np.zeros((2, N))

        x0 = np.concatenate((X0.reshape(-1, order='F'), U0.reshape(-1, order='F')))
        
        # Parameters
        if self.enable_obstacles:
            p_val = np.concatenate((
                current_state,
                ref_traj.reshape(-1, order='F'),
                obs_param.reshape(-1, order='F')
            ))
        else:
            p_val = np.concatenate((current_state, ref_traj.reshape(-1, order='F')))
        
        try:
            sol = self.solver(
                x0=x0,
                lbx=lbx, ubx=ubx,
                lbg=self.lbg, ubg=self.ubg,
                p=p_val
            )
            
            Z = sol['x'].full().flatten()
            n_states_total = 4 * (N + 1)
            X_opt = Z[:n_states_total].reshape((4, N + 1), order='F')
            U_opt = Z[n_states_total:].reshape((2, N), order='F')
            
            self.last_predicted_traj = X_opt
            self.prev_solution = {
                'X': X_opt,
                'U': U_opt,
                'lam_x': sol['lam_x'].full().flatten(),
                'lam_g': sol['lam_g'].full().flatten()
            }
            
            return float(U_opt[0, 0]), float(U_opt[1, 0]), True
        
        except Exception as e:
            print(f"❌ MPC failed: {e}")
            return 0.0, 0.0, False

class RacelineTracker:
    """Raceline waypoint tracking with lap counting"""
    
    def __init__(self, raceline, config):
        self.raceline = raceline
        self.path_length = len(raceline)
        self.last_waypoint_idx = 0
        self.lap_count = 0
        self.target_laps = config.get('target_laps', 1)
        
        self._raceline_xy = np.array([[wp['x'], wp['y']] for wp in raceline])
    
    def get_lookahead_waypoints(self, current_location, current_heading=None, lookahead=25):
        """Get lookahead waypoints"""
        ego_x = current_location.x
        ego_y = current_location.y
        
        # Vectorized distance
        distances = np.sqrt((self._raceline_xy[:, 0] - ego_x)**2 +
                           (self._raceline_xy[:, 1] - ego_y)**2)
        raw_closest = int(np.argmin(distances))
        
        # Forward search (wrap around 지원)
        n = len(self.raceline)
        start_idx = raw_closest - 5
        candidates = [(start_idx + j) % n for j in range(35)]
        
        if current_heading is not None:
            forward = [
                i for i in candidates
                if (self._raceline_xy[i, 0] - ego_x) * np.cos(current_heading) +
                   (self._raceline_xy[i, 1] - ego_y) * np.sin(current_heading) > 0
            ]
            if forward:
                candidates = forward
        
        closest_idx = min(candidates, key=lambda i: distances[i])
        self.last_waypoint_idx = closest_idx % n
        
        # ⭐⭐⭐ 여기가 핵심! ⭐⭐⭐
        lookahead_wps = []
        for i in range(lookahead):
            idx = (closest_idx + i) % len(self.raceline)
            wp = self.raceline[idx]
            
            # ❌ 기존: 그대로 반환 (numpy scalar 문제 발생)
            # lookahead_wps.append(wp)
            
            # ✅ 수정: 명시적으로 float 변환
            lookahead_wps.append({
                'x': float(wp['x']),
                'y': float(wp['y']),
                'yaw': float(wp['yaw']),
                'curvature': float(wp['curvature']),
                'velocity': float(wp['velocity'])
            })
        
        return lookahead_wps, closest_idx

# class RaceVisualizer:
#     """Real-time visualization"""
    
#     def __init__(self):
#         self.trajectory_history = deque(maxlen=1000)
#         self._setup()
    
#     def _setup(self):
#         plt.ion()
#         self.fig, self.ax = plt.subplots(figsize=(12, 10))
        
#         self.current_pos_plot, = self.ax.plot([], [], 'ro', markersize=12, label='Vehicle', zorder=5)
#         self.trajectory_plot, = self.ax.plot([], [], 'b-', linewidth=2, label='History', alpha=0.7)
#         self.optimal_path_plot, = self.ax.plot([], [], 'r--', linewidth=3, label='MPC Path', alpha=0.8)
#         self.waypoints_plot, = self.ax.plot([], [], 'g*', markersize=10, label='Raceline', alpha=0.6)
        
#         self.ax.set_xlabel('X (m)', fontsize=12)
#         self.ax.set_ylabel('Y (m)', fontsize=12)
#         self.ax.set_title('MPC Racing with Obstacle Avoidance', fontsize=14, fontweight='bold')
#         self.ax.legend(fontsize=10)
#         self.ax.grid(True, alpha=0.3)
#         self.ax.set_aspect('equal')
#         plt.tight_layout()
    
#     def record(self, x, y):
#         self.trajectory_history.append((x, y))
    
#     def update(self, current_state, optimal_trajectory=None, waypoints=None):
#         self.current_pos_plot.set_data([current_state[0]], [current_state[1]])
        
#         if len(self.trajectory_history) > 1:
#             traj_x = [pos[0] for pos in self.trajectory_history]
#             traj_y = [pos[1] for pos in self.trajectory_history]
#             self.trajectory_plot.set_data(traj_x, traj_y)
        
#         if optimal_trajectory is not None:
#             opt_x, opt_y = optimal_trajectory
#             self.optimal_path_plot.set_data(opt_x, opt_y)
        
#         if waypoints is not None:
#             wp_x = [wp['x'] for wp in waypoints]
#             wp_y = [wp['y'] for wp in waypoints]
#             self.waypoints_plot.set_data(wp_x, wp_y)
        
#         zoom = 100
#         self.ax.set_xlim([current_state[0] - zoom, current_state[0] + zoom])
#         self.ax.set_ylim([current_state[1] - zoom, current_state[1] + zoom])
        
#         self.fig.canvas.draw()
#         self.fig.canvas.flush_events()


class MPCRaceControllerObject:
    """Main race controller"""
    
    def __init__(self, vehicle, raceline=None, config=None):
        self.vehicle = vehicle
        self.world = vehicle.get_world()
        
        if config is None:
            config = {}
        
        self.optimizer = MPCOptimizer(config)
        self.tracker = RacelineTracker(raceline, config)
        # self.visualizer = RaceVisualizer()
        
        # Aliases
        self.wheel_base = self.optimizer.wheel_base
        self.max_steer_angle = self.optimizer.max_steer_angle
        self.horizon = self.optimizer.horizon
        self.dt = self.optimizer.dt
        
        self.velocity_scale = config.get('velocity_scale', 0.8)
        
        print("✅ MPC Race Controller initialized (with MORAI-style obstacle avoidance)")
    
    def get_state(self):
        """Get vehicle state [x, y, θ, v]"""
        transform = self.vehicle.get_transform()
        velocity = self.vehicle.get_velocity()
        
        x = transform.location.x
        y = transform.location.y
        theta = np.deg2rad(transform.rotation.yaw)
        v = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        
        return np.array([x, y, theta, v])
    
    def step(self, waypoints):
        """Execute one control step"""
        current_state = self.get_state()
        
        # ⭐ Reference with avoidance
        ref_traj = self.optimizer.get_reference_trajectory_with_avoidance(
            waypoints,
            current_state[3],
            current_state[2],
            world=self.world if self.optimizer.enable_obstacles else None,
            ego_position=(current_state[0], current_state[1])
        )
        
        # MPC solve
        acceleration, kappa_fb, success = self.optimizer.solve(
            current_state,
            ref_traj,
            world=self.world if self.optimizer.enable_obstacles else None
        )
        
        # self.visualizer.record(current_state[0], current_state[1])
        
        control = carla.VehicleControl()
        
        if success:
            kappa_cmd = kappa_fb
            kappa_cmd = np.clip(kappa_cmd, self.optimizer.kappa_min, self.optimizer.kappa_max)
            
            steering_angle = np.arctan(kappa_cmd * self.wheel_base)
            steering_angle = np.clip(steering_angle, -self.max_steer_angle, self.max_steer_angle)
            control.steer = float(steering_angle / self.max_steer_angle)
            
            if acceleration > 0:
                control.throttle = float(np.clip(acceleration / self.optimizer.a_max, 0.0, 1.0))
                control.brake = 0.0
            else:
                control.throttle = 0.0
                control.brake = float(np.clip(-acceleration / abs(self.optimizer.a_min), 0.0, 1.0))
            
            return control, acceleration, kappa_fb, 0.0, kappa_cmd, ref_traj
        
        else:
            control.throttle = 0.0
            control.brake = 0.5
            control.steer = 0.0
            return control, 0.0, 0.0, 0.0, 0.0, ref_traj
    
    def get_lookahead_waypoints(self, current_location, current_heading=None, lookahead=25):
        return self.tracker.get_lookahead_waypoints(current_location, current_heading, lookahead)
    
    def is_finished(self):
        return self.tracker.is_finished()
    
    def update_visualization(self, waypoints=None):
        current_state = self.get_state()
        optimal_traj = None
        if self.optimizer.last_predicted_traj is not None:
            X = self.optimizer.last_predicted_traj
            optimal_traj = (X[0, :], X[1, :])
        # self.visualizer.update(current_state, optimal_traj, waypoints)
    
    @property
    def optimal_trajectory(self):
        if self.optimizer.last_predicted_traj is not None:
            X = self.optimizer.last_predicted_traj
            return (X[0, :], X[1, :])
        return None