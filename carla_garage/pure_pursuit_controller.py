"""
pure_pursuit_controller.py
Simple Pure Pursuit controller for NPC racers
"""

import numpy as np
import carla


class PurePursuitRacingController:
    """
    Pure Pursuit 기반 NPC 레이싱 컨트롤러
    
    특징:
    - Raceline 추종
    - 간단한 lookahead 기반 steering
    - 속도 비례 제어
    """
    
    def __init__(self, vehicle, raceline, config=None):
        """
        Args:
            vehicle: CARLA vehicle actor
            raceline: List of waypoint dicts with 'x', 'y', 'z', 'yaw'
            config: Configuration dict (optional)
        """
        self.vehicle = vehicle
        self.raceline = raceline
        
        # 기본 설정
        default_config = {
            'target_speed': 30.0,           # m/s (108 km/h)
            'lookahead_base': 8.0,          # 기본 lookahead 거리 (m)
            'lookahead_gain': 0.3,          # 속도 비례 gain
            'max_lookahead': 20.0,          # 최대 lookahead (m)
            'min_lookahead': 5.0,           # 최소 lookahead (m)
            'throttle_gain': 0.8,           # Throttle gain
            'brake_gain': 0.5,              # Brake gain
            'max_steer_angle': 70.0,        # degrees
            'speed_tolerance': 2.0,         # m/s
            'ignore_leading_vehicle': False, # True면 앞차 감지 비활성화 (NPC 장애물용)
        }
        
        if config:
            default_config.update(config)
        
        self.config = default_config
        
        # 상태 변수
        self.closest_idx = 0
        self.lap_count = 0
        self.total_distance = 0.0
        
        print(f"  PurePursuit initialized: target_speed={self.config['target_speed']*3.6:.1f} km/h")
    
    def find_closest_waypoint(self, location):
        """
        현재 위치에서 가장 가까운 raceline waypoint 찾기
        
        Args:
            location: carla.Location
        
        Returns:
            int: Closest waypoint index
        """
        min_dist = float('inf')
        closest_idx = self.closest_idx
        
        # 효율을 위해 현재 위치 ±100 waypoints 범위만 탐색 (wrap around 지원)
        search_range = 100
        n = len(self.raceline)

        for offset in range(-search_range, search_range):
            i = (self.closest_idx + offset) % n
            wp = self.raceline[i]
            dx = wp['x'] - location.x
            dy = wp['y'] - location.y
            dist = np.sqrt(dx**2 + dy**2)

            if dist < min_dist:
                min_dist = dist
                closest_idx = i

        # Wrap around (lap 체크)
        if closest_idx < self.closest_idx - 50:  # 큰 점프 = lap 완료
            self.lap_count += 1
        
        self.closest_idx = closest_idx
        return closest_idx
    
    def get_lookahead_distance(self, current_speed):
        """
        속도에 비례하는 lookahead 거리 계산
        
        Args:
            current_speed: Current speed (m/s)
        
        Returns:
            float: Lookahead distance (m)
        """
        lookahead = self.config['lookahead_base'] + \
                   self.config['lookahead_gain'] * current_speed
        
        lookahead = np.clip(
            lookahead,
            self.config['min_lookahead'],
            self.config['max_lookahead']
        )
        
        return lookahead
    
    def compute_steering(self, current_location, current_transform, target_location):
        """
        Pure Pursuit steering 계산
        
        Args:
            current_location: carla.Location
            current_transform: carla.Transform
            target_location: carla.Location
        
        Returns:
            float: Steering command [-1, 1]
        """
        # 차량 좌표계 벡터
        forward = current_transform.get_forward_vector()
        right = current_transform.get_right_vector()
        
        # Target까지의 벡터
        dx = target_location.x - current_location.x
        dy = target_location.y - current_location.y
        
        # 차량 로컬 좌표로 변환
        local_x = dx * forward.x + dy * forward.y
        local_y = dx * right.x + dy * right.y
        
        # Pure Pursuit angle
        angle = np.arctan2(local_y, local_x)
        
        # Normalize to [-1, 1]
        max_angle_rad = np.deg2rad(self.config['max_steer_angle'])
        steer = np.clip(angle / max_angle_rad, -1.0, 1.0)
        
        return steer
    
    def compute_throttle_brake(self, current_speed, target_speed):
        """
        속도 제어 (throttle/brake)
        
        Args:
            current_speed: Current speed (m/s)
            target_speed: Target speed (m/s)
        
        Returns:
            tuple: (throttle, brake)
        """
        speed_error = target_speed - current_speed
        
        if speed_error > self.config['speed_tolerance']:
            # 가속 필요
            throttle = self.config['throttle_gain'] * min(speed_error / 10.0, 1.0)
            brake = 0.0
        elif speed_error < -self.config['speed_tolerance']:
            # 감속 필요
            throttle = 0.0
            brake = self.config['brake_gain'] * min(-speed_error / 10.0, 1.0)
        else:
            # 유지
            throttle = 0.3
            brake = 0.0
        
        return throttle, brake
    
    def _get_effective_target_speed(self, location, transform, current_speed):
        """앞차 감지해서 목표 속도 조정"""
        if self.config.get('ignore_leading_vehicle', False):
            return self.config['target_speed']

        try:
            world = self.vehicle.get_world()
            actors = world.get_actors()
            vehicles = actors.filter('vehicle.*')
        except Exception:
            return self.config['target_speed']

        forward = transform.get_forward_vector()
        min_front_dist = float('inf')

        for v in vehicles:
            if v.id == self.vehicle.id:
                continue

            v_loc = v.get_location()
            dx = v_loc.x - location.x
            dy = v_loc.y - location.y

            # 전방 투영
            forward_dist = dx * forward.x + dy * forward.y
            if forward_dist <= 0.5:
                continue

            # 횡방향 거리 (차선 폭 이내만)
            lateral_dist = abs(dx * (-forward.y) + dy * forward.x)
            if lateral_dist > 5.0:
                continue

            dist = np.sqrt(dx**2 + dy**2)
            if dist < min_front_dist:
                min_front_dist = dist

        target_speed = self.config['target_speed']

        # 속도에 비례한 동적 감지 거리
        safe_dist = max(10.0, current_speed * 2.0)   # 예: 14m/s → 28m
        stop_dist = max(5.0, current_speed * 0.8)    # 예: 14m/s → 11m

        if min_front_dist < stop_dist:
            return 0.0
        elif min_front_dist < safe_dist:
            factor = (min_front_dist - stop_dist) / (safe_dist - stop_dist)
            return target_speed * factor

        return target_speed

    def step(self):
        """
        한 스텝 실행
        
        Returns:
            tuple: (control, closest_idx, distance_to_target)
        """
        # 현재 상태
        location = self.vehicle.get_location()
        transform = self.vehicle.get_transform()
        velocity = self.vehicle.get_velocity()
        current_speed = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        
        # 1. 가장 가까운 waypoint 찾기
        closest_idx = self.find_closest_waypoint(location)
        
        # 2. Lookahead distance 계산
        lookahead_distance = self.get_lookahead_distance(current_speed)
        
        # 3. Lookahead waypoint 찾기
        # Raceline을 따라 lookahead_distance만큼 앞의 점
        accumulated_dist = 0.0
        lookahead_idx = closest_idx
        
        n = len(self.raceline)
        for offset in range(1, 101):
            i = (closest_idx + offset - 1) % n
            i_next = (closest_idx + offset) % n
            wp_curr = self.raceline[i]
            wp_next = self.raceline[i_next]

            dx = wp_next['x'] - wp_curr['x']
            dy = wp_next['y'] - wp_curr['y']
            segment_dist = np.sqrt(dx**2 + dy**2)

            accumulated_dist += segment_dist

            if accumulated_dist >= lookahead_distance:
                lookahead_idx = i_next
                break

        lookahead_idx = lookahead_idx % n
        
        target_wp = self.raceline[lookahead_idx]
        target_location = carla.Location(
            x=target_wp['x'],
            y=target_wp['y'],
            z=target_wp.get('z', location.z)
        )
        
        # 4. Steering 계산
        steer = self.compute_steering(location, transform, target_location)

        # 5. 앞차 감지 & 목표 속도 조정
        effective_target_speed = self._get_effective_target_speed(
            location, transform, current_speed
        )

        # 6. Throttle/Brake 계산
        throttle, brake = self.compute_throttle_brake(
            current_speed,
            effective_target_speed
        )
        
        # 6. Control 적용
        control = carla.VehicleControl()
        control.steer = float(steer)
        control.throttle = float(throttle)
        control.brake = float(brake)
        
        self.vehicle.apply_control(control)
        
        # Target까지 거리
        distance_to_target = np.sqrt(
            (target_location.x - location.x)**2 +
            (target_location.y - location.y)**2
        )
        
        return control, closest_idx, distance_to_target
    
    def get_progress(self):
        """
        현재 진행률 반환
        
        Returns:
            float: Progress [0, 1]
        """
        return self.closest_idx / len(self.raceline)
    
    def get_lap_info(self):
        """
        Lap 정보 반환
        
        Returns:
            dict: Lap information
        """
        return {
            'lap_count': self.lap_count,
            'progress': self.get_progress(),
            'closest_idx': self.closest_idx
        }