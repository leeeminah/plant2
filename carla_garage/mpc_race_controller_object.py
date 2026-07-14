"""
mpc_race_controller.py
CARLA MPC Race Controller with MORAI-style Obstacle Avoidance
"""

import numpy as np
import casadi as ca
import pickle
import matplotlib.pyplot as plt
from collections import deque
from scipy.spatial import cKDTree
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

        # Steering limits
        self.delta_max = self.max_steer_angle
        self.delta_min = -self.delta_max

        # Track boundary
        self.lateral_limit   = config.get('lateral_limit', 6.0)
        self.lateral_penalty = config.get('lateral_penalty', 500.0)

        # Centerline for track boundary
        cl_file = config.get('centerline_file', None)
        if cl_file is not None:
            with open(cl_file, 'rb') as f:
                cl_data = pickle.load(f)
            cl_raw = cl_data['raceline']
            self.cl_xy   = np.array([[wp['x'], wp['y']] for wp in cl_raw])
            self.cl_yaw  = np.array([wp['yaw'] for wp in cl_raw])
            self.cl_tree = cKDTree(self.cl_xy)
            self.cl_last_idx   = 0
            self.cl_initialized = False
            print(f"  Centerline: {cl_file} ({len(cl_raw)} pts)")
        else:
            self.cl_xy = self.cl_yaw = self.cl_tree = None
            self.cl_last_idx = 0
            self.cl_initialized = False
        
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
        self.avoiding_was_stationary = None
        
        self.mass = config.get('mass', 1845.0)

        self.last_predicted_traj = None
        self.prev_solution = None
        self.last_ref_traj = None

        self._setup_mpc()
        
        print(f"MPC Optimizer initialized")
        print(f"  Horizon: {self.horizon}, dt: {self.dt}s")
        print(f"  Steering: ±{np.rad2deg(self.delta_max):.1f}° (static), ay_max={self.ay_max} m/s²")
        print(f"  Lateral limit: ±{self.lateral_limit:.1f} m")
        if self.enable_obstacles:
            print(f"  Obstacle avoidance: ON (max={self.max_obstacles}, margin={self.safety_margin}m)")
    
    def _setup_mpc(self):
        """Setup CasADi optimization"""
        N = self.horizon
        dt = self.dt
        
        X   = ca.SX.sym('X', 4, N + 1)
        U   = ca.SX.sym('U', 2, N)
        P   = ca.SX.sym('P', 4)
        REF = ca.SX.sym('REF', 4, N + 1)
        CL  = ca.SX.sym('CL', 3, N + 1)   # centerline (x, y, ψ)

        if self.enable_obstacles:
            OBS = ca.SX.sym('OBS', self.max_obstacles * (N + 1), 3)

        # Dynamics: [a, delta] — Euler integration (track.py 방식)
        x     = ca.SX.sym('x', 4)
        u     = ca.SX.sym('u', 2)
        Fyf_p = ca.SX.sym('Fyf', 1)
        pos_x, pos_y, theta, v = x[0], x[1], x[2], x[3]
        a, delta = u[0], u[1]

        v_next     = v + dt * (a - ca.sin(delta) * Fyf_p / self.mass)
        theta_next = theta + dt * (v / self.wheel_base) * ca.tan(delta)

        x_next = ca.vertcat(
            pos_x + dt * ca.cos(theta) * v,
            pos_y + dt * ca.sin(theta) * v,
            theta_next,
            v_next,
        )
        self.f = ca.Function('f', [x, u, Fyf_p], [x_next])
        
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
            delta_rate = (U[1, k] - U[1, k-1]) / dt
            cost += 1.0 * accel_rate**2
            cost += 1.0 * delta_rate**2   # 조향 변화율 페널티 ↓ (코너 전환 응답↑, 라인 추종↑)

        # Track boundary: soft lateral constraint (centerline 기준)
        for k in range(1, N + 1):
            e_lat = (
                -ca.sin(CL[2, k]) * (X[0, k] - CL[0, k])
                + ca.cos(CL[2, k]) * (X[1, k] - CL[1, k])
            )
            violation = ca.fmax(ca.fabs(e_lat) - self.lateral_limit, 0.0)
            cost += self.lateral_penalty * violation ** 2
        
        # Terminal cost
        state_error_final = ca.vertcat(
            X[0, N] - REF[0, N],
            X[1, N] - REF[1, N],
            ca.atan2(ca.sin(X[2, N] - REF[2, N]), ca.cos(X[2, N] - REF[2, N])),
            X[3, N] - REF[3, N]
        )
        cost += ca.mtimes([state_error_final.T, self.Qf, state_error_final])
        
        # NLP Fyf 파라미터 (매 solve마다 주입)
        Fyf = ca.SX.sym('Fyf_nl', 1)

        # Constraints
        g = [X[:, 0] - P]
        for k in range(N):
            g.append(X[:, k + 1] - self.f(X[:, k], U[:, k], Fyf))
        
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
            lbx_controls.extend([self.a_min, self.delta_min])
            ubx_controls.extend([self.a_max, self.delta_max])
        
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
            params = ca.vertcat(P, ca.reshape(REF, -1, 1), ca.reshape(CL, -1, 1), ca.reshape(OBS, -1, 1), Fyf)
        else:
            params = ca.vertcat(P, ca.reshape(REF, -1, 1), ca.reshape(CL, -1, 1), Fyf)
        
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
                    to_v_x = v_loc.x - ego_x
                    to_v_y = v_loc.y - ego_y
                    forward_dist = to_v_x * ego_dir_x + to_v_y * ego_dir_y

                    if forward_dist > 0 and dist < min_dist:
                        closest_vehicle = vehicle
                        min_dist = dist

            if closest_vehicle is None:
                if not hasattr(self, '_no_vehicle_printed'):
                    # print("[OBS] 전방 70m 이내 차량 없음")
                    self._no_vehicle_printed = True
            else:
                self._no_vehicle_printed = False

            # ⭐⭐⭐ Avoidance logic ⭐⭐⭐
            if closest_vehicle is not None:
                v_loc = closest_vehicle.get_location()
                v_vel = closest_vehicle.get_velocity()
                vehicle_speed = np.sqrt(v_vel.x**2 + v_vel.y**2 + v_vel.z**2)
                is_stationary = vehicle_speed < 0.05
                # print(f"[OBS] 차량 감지: ID={closest_vehicle.id}  dist={min_dist:.1f}m  speed={vehicle_speed*3.6:.1f}km/h  {'정지' if is_stationary else '주행'}"
                #       f"  pos=({v_loc.x:.1f}, {v_loc.y:.1f})  ego=({ego_x:.1f}, {ego_y:.1f})")
                
                vehicle_id = closest_vehicle.id
                
                self.avoiding_was_stationary = is_stationary

                # Parameters
                if is_stationary:
                    IGNORE_DISTANCE = 60.0    # ★회피 60m부터 시작★ (박스100m 안 → raceline 100~60m 초기화 프레임 확보)
                    OFFSET_DISTANCE = 20.0    # ★20m서 full offset★ (NPC 도달 전 클리어 → 충돌방지)
                    MAX_OFFSET = 3.5   # hard constraint(4.14m)보다 크게 설정
                    MIN_OFFSET_FACTOR = 0.9   # (새 factor식선 미사용)
                else:
                    IGNORE_DISTANCE = 50.0    # ★회피 60m부터 시작★ (이동 NPC)
                    OFFSET_DISTANCE = 20.0    # ★20m서 full offset★ (충돌방지)
                    MAX_OFFSET = 3.5
                    MIN_OFFSET_FACTOR = 0.9   # (새 factor식선 미사용)
                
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
                        self.prev_solution = None  # warm start 리셋
                    
                    target_offset = -MAX_OFFSET if avoid_side == "RIGHT" else +MAX_OFFSET
                    
                    # ★근처회피 offset factor★: NPC 도달 前(OFFSET_DISTANCE)에 full로 → 충돌방지
                    #   dist<OFFSET: full(1.0) | OFFSET<dist<IGNORE: 선형 1→0 | dist>IGNORE: 0
                    #   (기존은 full이 dist=0=추월순간이라 근처 시작시 오프셋 덜 참 → 충돌. 50m 실패 원인)
                    if min_dist < OFFSET_DISTANCE:
                        offset_factor = 1.0
                    else:
                        offset_factor = (IGNORE_DISTANCE - min_dist) / (IGNORE_DISTANCE - OFFSET_DISTANCE)
                        offset_factor = max(0.0, min(1.0, offset_factor))
                    
                    # 정지/주행 모두 reference offset으로 방향 유도
                    # 정지 차량은 추가로 hard NLP constraint까지 적용
                    active_offset = target_offset * offset_factor

                    if is_stationary:
                        if min_dist < 10.0:
                            velocity_boost = 0.3
                        elif min_dist < 30.0:
                            velocity_boost = 0.6
                        else:
                            velocity_boost = 1.0
                    else:
                        velocity_boost = 1.0

                    print(f"[AVOID] {'정지' if is_stationary else '주행'}  "
                          f"side={avoid_side}  dist={min_dist:.1f}m  "
                          f"active_offset={active_offset:+.2f}m")

        # ── 오프셋 rate limit (복귀 방향만) ──
        # 추월 완료 후 offset이 -3.5 → 0 으로 한 번에 스냅되면 레퍼런스가 3.5m 순간 이동 → 급조향/떨림.
        # 오프셋 크기가 "줄어드는(복귀)" 경우에만 스텝당 변화량을 제한해 부드럽게 복귀시킨다.
        # (진입 방향은 제한 안 함 → 충돌 회피 타이밍 유지)
        prev_offset = getattr(self, 'last_active_offset', 0.0)
        if abs(active_offset) < abs(prev_offset):
            max_return_step = 0.12   # m/step (약 1.5s에 걸쳐 3.5m 복귀)
            active_offset = float(np.clip(active_offset,
                                          prev_offset - max_return_step,
                                          prev_offset + max_return_step))
        self.last_active_offset = active_offset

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

        # Forward smoothing (가속 제한): 레퍼런스 속도를 "현재 속도에서 a_max로 도달 가능한 값"으로 제한.
        # 거리 기반 v²=v0²+2·a·ds (저속에서도 정확). 이게 없으면 정지 상태에서도 ref가 187km/h를
        # 요구해 레퍼런스 점들이 앞으로 쫙 펼쳐지고 → 출발 시 왼쪽 쏠림(startup veer) + preview corner-cut 발생.
        wp_vel[0] = min(wp_vel[0], max(current_velocity, self.v_min))
        for i in range(1, n_wps):
            ds_i = max(s_cumul[i] - s_cumul[i - 1], 0.01)
            v_reachable = np.sqrt(wp_vel[i - 1] ** 2 + 2.0 * self.a_max * ds_i)
            wp_vel[i] = min(wp_vel[i], v_reachable)

        # # Backward smoothing
        # for i in range(n_wps - 2, -1, -1):
        #     ds_i = max(s_cumul[i+1] - s_cumul[i], 0.01)
        #     dt_i = ds_i / max(current_velocity, 1.0)
        #     wp_vel[i] = min(wp_vel[i], wp_vel[i+1] + self.a_max * dt_i)
        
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
    
    def solve(self, current_state, ref_traj, world=None, Fyf=0.0):
        """Solve MPC with dynamic constraints"""
        N = self.horizon
        
        # Dynamic bounds (velocity-dependent curvature)
        lbx = self.lbx_template.copy()
        ubx = self.ubx_template.copy()
        
        n_states = 4 * (N + 1)
        ego_speed = max(current_state[3], 2.0)
        delta_max_k0 = self.delta_max
        for k in range(N):
            v_k = max(min(ego_speed, ref_traj[3, k]), 2.0)
            delta_dynamic_max = np.arctan(self.ay_max * self.wheel_base / (v_k ** 2))
            delta_max_k = min(delta_dynamic_max, self.delta_max)
            idx = n_states + k * 2 + 1
            lbx[idx] = -delta_max_k
            ubx[idx] =  delta_max_k
            if k == 0:
                delta_max_k0 = delta_max_k
        
        # Obstacle parameters
        if self.enable_obstacles:
            obs_param, n_hard = self._prepare_obstacle_params(current_state, world)
        
        # Initial guess (warm start: 이전 해 사용)
        if self.prev_solution is not None:
            X_prev = self.prev_solution['X']
            U_prev = self.prev_solution['U']
            X0 = np.hstack([X_prev[:, 1:], X_prev[:, -1:]])
            U0 = np.hstack([U_prev[:, 1:], U_prev[:, -1:]])
            X0[:, 0] = current_state
            # oscillation 방지: 첫 번째 control은 이전에 실제 적용한 값으로 초기화
            U0[:, 0] = U_prev[:, 0]
        else:
            X0 = ref_traj.copy()
            X0[:, 0] = current_state
            U0 = np.zeros((2, N))

        x0 = np.concatenate((X0.reshape(-1, order='F'), U0.reshape(-1, order='F')))
        
        # Centerline reference
        if self.cl_tree is not None:
            n_cl   = len(self.cl_xy)
            window = 80
            cl_ref = np.zeros((3, N + 1))
            if not self.cl_initialized:
                _, self.cl_last_idx = self.cl_tree.query(current_state[:2])
                self.cl_initialized = True
            for k in range(N + 1):
                query_pt = ref_traj[:2, k]
                cands  = np.arange(self.cl_last_idx - 10, self.cl_last_idx + window + 1) % n_cl
                sub_d  = np.linalg.norm(self.cl_xy[cands] - query_pt, axis=1)
                best   = int(cands[sub_d.argmin()])
                cl_ref[:, k] = [self.cl_xy[best, 0], self.cl_xy[best, 1], self.cl_yaw[best]]
                if k == 0:
                    self.cl_last_idx = best
        else:
            cl_ref = ref_traj[:3, :]

        # Parameters
        if self.enable_obstacles:
            p_val = np.concatenate((
                current_state,
                ref_traj.reshape(-1, order='F'),
                cl_ref.reshape(-1, order='F'),
                obs_param.reshape(-1, order='F'),
                [Fyf]
            ))
        else:
            p_val = np.concatenate((
                current_state,
                ref_traj.reshape(-1, order='F'),
                cl_ref.reshape(-1, order='F'),
                [Fyf]
            ))
        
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

            a_out     = float(U_opt[0, 0])
            delta_out = float(U_opt[1, 0])
            v_now     = float(current_state[3])
            # print(f"[MPC] v={v_now*3.6:.1f}km/h  "
            #       f"δ_out={np.rad2deg(delta_out):+.2f}°  "
            #       f"δ_max={np.rad2deg(delta_max_k0):.2f}°  "
            #       f"{'⚠️ SATURATED' if abs(delta_out) >= delta_max_k0 * 0.99 else 'OK'}")

            return a_out, delta_out, True

        except Exception as e:
            print(f"❌ MPC failed: {e}")
            return 0.0, 0.0, False

class RacelineTracker:
    """Raceline waypoint tracking with lap counting"""
    
    def __init__(self, raceline, config, start_progress=0.5):
        self.raceline = raceline
        self.path_length = len(raceline)
        self.last_waypoint_idx = int(start_progress * len(raceline)) % len(raceline)
        self.lap_count = 0
        self.target_laps = config.get('target_laps', 1)
        self.total_traveled = 0  # 누적 이동 waypoint 수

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

        # 누적 이동량 기반 랩 감지 (mpc_race_controller_track.py 방식)
        forward_diff = (closest_idx - self.last_waypoint_idx) % n
        if forward_diff < n // 2:  # 역주행 노이즈 제거
            self.total_traveled += forward_diff

        if self.total_traveled >= n * 0.99:
            self.lap_count += 1
            self.total_traveled = 0
            print(f"🏁 Lap {self.lap_count} completed!")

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
    
    def step(self, waypoints, Fyf=0.0):
        """Execute one control step"""
        current_state = self.get_state()

        ref_traj = self.optimizer.get_reference_trajectory_with_avoidance(
            waypoints,
            current_state[3],
            current_state[2],
            world=self.world if self.optimizer.enable_obstacles else None,
            ego_position=(current_state[0], current_state[1])
        )

        acceleration, delta_fb, success = self.optimizer.solve(
            current_state,
            ref_traj,
            world=self.world if self.optimizer.enable_obstacles else None,
            Fyf=Fyf
        )

        control = carla.VehicleControl()

        if success:
            delta_cmd = np.clip(delta_fb, self.optimizer.delta_min, self.optimizer.delta_max)
            control.steer = float(delta_cmd / self.max_steer_angle)

            if acceleration > 0:
                control.throttle = float(np.clip(acceleration / self.optimizer.a_max, 0.0, 1.0))
                control.brake = 0.0
            else:
                control.throttle = 0.0
                control.brake = float(np.clip(-acceleration / abs(self.optimizer.a_min), 0.0, 1.0))

            return control, acceleration, delta_fb, 0.0, delta_cmd, ref_traj
        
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