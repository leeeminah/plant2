#!/usr/bin/env python3
"""
MPC Data Collection - Multi-Scenario with Object Detection
타차(NPC) 정보를 PlanT 형식으로 취득
"""

import sys
import os
sys.path.append('/workspace/plant2/carla_garage')

import carla
import numpy as np
import time
import json
import gzip
import pickle
import shutil
from pathlib import Path

from mpc_race_controller_object import MPCRaceControllerObject
from pure_pursuit_controller import PurePursuitRacingController


# ==================== 추가: Relative Transform 계산 ====================
def get_relative_transform(ego_matrix, target_matrix):
    """
    Ego 기준 상대 좌표 계산
    
    Args:
        ego_matrix: 4x4 transformation matrix of ego vehicle
        target_matrix: 4x4 transformation matrix of target object
    
    Returns:
        relative_pos: [x, y, z] in ego frame
    """
    # Inverse of ego matrix
    ego_inv = np.linalg.inv(ego_matrix)
    
    # Target position in world frame
    target_pos_world = target_matrix[:3, 3]
    target_pos_homogeneous = np.append(target_pos_world, 1.0)
    
    # Transform to ego frame
    relative_pos_homogeneous = ego_inv @ target_pos_homogeneous
    relative_pos = relative_pos_homogeneous[:3]
    
    return relative_pos


def normalize_angle(angle):
    """Normalize angle to [-pi, pi]"""
    while angle > np.pi:
        angle -= 2.0 * np.pi
    while angle < -np.pi:
        angle += 2.0 * np.pi
    return angle
# ========================================================================


class QualityChecker:
    """데이터 품질 검증기"""
    
    def __init__(self, off_track_threshold=10.0, min_success_rate=0.8):
        self.off_track_threshold = off_track_threshold
        self.min_success_rate = min_success_rate
        
        self.total_frames = 0
        self.success_frames = 0
        self.failure_reasons = {
            'off_track': 0,
            'optimization_failed': 0,
            'collision': 0,
            'timeout': 0,
        }
    
    def check_frame(self, mpc_gt, route_dist, collision_detected):
        self.total_frames += 1
        
        if collision_detected:
            self.failure_reasons['collision'] += 1
            return False, False, 'collision'
        
        if route_dist > self.off_track_threshold:
            self.failure_reasons['off_track'] += 1
            return False, False, 'off_track'
        
        if not mpc_gt or not mpc_gt.get('feasible', False):
            reason = mpc_gt.get('reason', 'unknown') if mpc_gt else 'no_mpc_gt'
            self.failure_reasons['optimization_failed'] += 1
            return False, False, f'mpc_failed_{reason}'
        
        self.success_frames += 1
        return True, True, 'success'
    
    def get_success_rate(self):
        if self.total_frames == 0:
            return 0.0
        return self.success_frames / self.total_frames
    
    def is_route_valid(self):
        return self.get_success_rate() >= self.min_success_rate
    
    def get_summary(self):
        return {
            'total_frames': self.total_frames,
            'success_frames': self.success_frames,
            'success_rate': self.get_success_rate(),
            'failure_reasons': self.failure_reasons.copy()
        }


class CollisionSensor:
    """충돌 감지 센서"""
    
    def __init__(self, world, vehicle):
        self.world = world
        self.vehicle = vehicle
        self.collision_detected = False
        self.collision_history = []
        
        bp_lib = world.get_blueprint_library()
        collision_bp = bp_lib.find('sensor.other.collision')
        
        self.sensor = world.spawn_actor(
            collision_bp,
            carla.Transform(),
            attach_to=vehicle
        )
        
        self.sensor.listen(lambda event: self._on_collision(event))
    
    def _on_collision(self, event):
        self.collision_detected = True
        self.collision_history.append({
            'frame': event.frame,
            'actor': event.other_actor.type_id if event.other_actor else 'unknown',
            'intensity': event.normal_impulse.length()
        })
    
    def reset(self):
        self.collision_detected = False
    
    def has_collision(self):
        return self.collision_detected
    
    def destroy(self):
        if self.sensor:
            self.sensor.destroy()


class LaneInvasionSensor:
    """트랙 이탈 감지 센서 (외곽 실선 침범 = 트랙 이탈)"""

    def __init__(self, world, vehicle):
        self.invasion_count = 0
        self._off_track = False
        bp = world.get_blueprint_library().find('sensor.other.lane_invasion')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=vehicle)
        self.sensor.listen(lambda event: self._on_invasion(event))

    def _on_invasion(self, event):
        for marking in event.crossed_lane_markings:
            if marking.type in [carla.LaneMarkingType.Solid,
                                 carla.LaneMarkingType.SolidSolid]:
                self.invasion_count += 1
                self._off_track = True

    def reset(self):
        self.invasion_count = 0
        self._off_track = False

    def is_off_track(self):
        return self._off_track

    def destroy(self):
        if self.sensor:
            self.sensor.destroy()


class ScenarioGenerator:
    """NPC 구성을 다양하게 변형하는 시나리오 생성기"""

    def __init__(self, raceline):
        self.raceline = raceline
        self.total_waypoints = len(raceline)

    def _raceline_speed_at_idx(self, idx):
        """raceline waypoint idx의 velocity 반환 (m/s)"""
        return self.raceline[idx % self.total_waypoints].get('velocity', 50.0)

    def generate_scenarios(self, num_scenarios=50, base_start_idx=0):
        """
        ego는 base_start_idx 고정, NPC는 절댓값 progress로 스폰 (with_npcs 방식과 동일)
        ★ 절댓값 progress 사용 → base_start_idx 위치와 무관하게 올바른 도로에 스폰

        ego base_start_idx=13 → ego_progress ≈ 0.009
        NPC는 ego보다 앞: abs_progress = ego_progress + delta_p
          delta_p=0.008 ≈ 24m 앞  (abs_p ≈ 0.017)
          delta_p=0.020 ≈ 60m 앞  (abs_p ≈ 0.029)
          delta_p=0.040 ≈ 120m 앞 (abs_p ≈ 0.049)
          delta_p=0.070 ≈ 210m 앞 (abs_p ≈ 0.079)

        NPC config 구조:
            [{'progress': 0.0~1.0, 'target_speed': m/s, 'lookahead_base': m, 'throttle_gain': float}, ...]
        """
        scenarios = []
        rng = np.random.default_rng(seed=42)

        # 추월 시나리오용: NPC 속도 상한 (ego보다 확실히 느리게 → 따라잡아 추월)
        # amg_racecar로 바꿔 NPC가 target_speed를 실제로 다 내므로 0.45→0.35로 하향 (너무 빠르지 않게)
        MAX_NPC_RATIO = 0.35

        def make_npc(abs_p, ratio, lookahead=8.0, gain=0.85):
            """abs_p: 절댓값 raceline progress (with_npcs 방식과 동일)
            with_npcs progress=0.020 → idx=30 (지상) 과 동일하게 동작"""
            ratio = min(ratio, MAX_NPC_RATIO)   # 고속 블록(0.55~0.80)도 상한으로 눌러 추월 유도
            npc_idx = int(abs_p * self.total_waypoints) % self.total_waypoints
            s = self._raceline_speed_at_idx(npc_idx) * ratio
            return {'progress': abs_p, 'target_speed': s,
                    'lookahead_base': lookahead, 'throttle_gain': gain}

        # ego at progress=0.5 (index=772) 기준 NPC 절댓값 progress
        # ego 앞: 0.51~0.90, 트랙 wrap 고려 (0.00도 앞쪽)
        # ratio: raceline velocity 배율 (0.25≈50km/h, 0.50≈100km/h)
        # NPC 2대 이상만 구성 (추월/회피 시나리오)

        # ── 1. NPC 2대 ──────────────────────────────────────────────────────────
        for p1, p2 in [
            (0.520, 0.545), (0.520, 0.580), (0.525, 0.560),
            (0.545, 0.600), (0.545, 0.650), (0.550, 0.700),
            (0.560, 0.700), (0.580, 0.750), (0.600, 0.800),
            (0.650, 0.850), (0.700, 0.900), (0.750, 0.000),
        ]:
            for r1, r2 in [(0.25, 0.35), (0.30, 0.45), (0.35, 0.50)]:
                scenarios.append({
                    'start_idx': base_start_idx,
                    'description': f'NPC2_p{int(p1*1000):03d}_{int(p2*1000):03d}_r{int(r1*100):02d}_{int(r2*100):02d}',
                    'npcs': [
                        make_npc(p1, r1),
                        make_npc(p2, r2, lookahead=10.0, gain=0.9),
                    ]
                })

        # ── 4. NPC 3대: 근거리 밀집 ─────────────────────────────────────────────
        for p1, p2, p3 in [
            (0.520, 0.545, 0.560),
            (0.525, 0.545, 0.570),
            (0.545, 0.555, 0.580),
            (0.520, 0.550, 0.600),
            (0.545, 0.560, 0.600),
            (0.545, 0.570, 0.620),
        ]:
            for r1, r2, r3 in [(0.25, 0.35, 0.45), (0.30, 0.40, 0.50), (0.25, 0.30, 0.40)]:
                scenarios.append({
                    'start_idx': base_start_idx,
                    'description': f'NPC3near_p{int(p1*1000):03d}_{int(p2*1000):03d}_{int(p3*1000):03d}',
                    'npcs': [
                        make_npc(p1, r1),
                        make_npc(p2, r2, lookahead=10.0),
                        make_npc(p3, r3, lookahead=12.0, gain=0.9),
                    ]
                })

        # ── 5. NPC 3대: 넓은 간격 ───────────────────────────────────────────────
        for p1, p2, p3 in [
            (0.520, 0.600, 0.750),
            (0.545, 0.650, 0.850),
            (0.545, 0.700, 0.900),
            (0.550, 0.700, 0.000),
            (0.560, 0.750, 0.950),
            (0.580, 0.750, 0.000),
            (0.520, 0.700, 0.900),
            (0.550, 0.800, 0.000),
        ]:
            for r1, r2, r3 in [(0.25, 0.35, 0.45), (0.30, 0.40, 0.50), (0.35, 0.45, 0.50)]:
                scenarios.append({
                    'start_idx': base_start_idx,
                    'description': f'NPC3wide_p{int(p1*1000):03d}_{int(p2*1000):03d}_{int(p3*1000):03d}',
                    'npcs': [
                        make_npc(p1, r1),
                        make_npc(p2, r2, lookahead=10.0),
                        make_npc(p3, r3, lookahead=12.0, gain=0.9),
                    ]
                })

        # ── 6. NPC 2대: 고속 (ratio 0.55~0.80) → 오래 나란히 달려 회피 GT 풍부 ────
        for p1, p2 in [
            (0.520, 0.550), (0.520, 0.580), (0.530, 0.600),
            (0.545, 0.620), (0.550, 0.680), (0.560, 0.720),
            (0.580, 0.750), (0.600, 0.800), (0.650, 0.850),
        ]:
            for r1, r2 in [(0.55, 0.65), (0.60, 0.70), (0.65, 0.75), (0.70, 0.80)]:
                scenarios.append({
                    'start_idx': base_start_idx,
                    'description': f'NPC2fast_p{int(p1*1000):03d}_{int(p2*1000):03d}_r{int(r1*100):02d}_{int(r2*100):02d}',
                    'npcs': [
                        make_npc(p1, r1),
                        make_npc(p2, r2, lookahead=10.0, gain=0.9),
                    ]
                })

        # ── 7. NPC 3대: 고속 + 넓은 간격 → 3번 이상 회피 경험 ──────────────────
        for p1, p2, p3 in [
            (0.520, 0.630, 0.760),
            (0.530, 0.650, 0.800),
            (0.545, 0.680, 0.840),
            (0.550, 0.700, 0.870),
            (0.560, 0.720, 0.900),
            (0.520, 0.660, 0.820),
        ]:
            for r1, r2, r3 in [(0.55, 0.60, 0.65), (0.60, 0.65, 0.70), (0.65, 0.70, 0.75), (0.70, 0.75, 0.80)]:
                scenarios.append({
                    'start_idx': base_start_idx,
                    'description': f'NPC3fast_p{int(p1*1000):03d}_{int(p2*1000):03d}_{int(p3*1000):03d}_r{int(r1*100):02d}',
                    'npcs': [
                        make_npc(p1, r1),
                        make_npc(p2, r2, lookahead=10.0),
                        make_npc(p3, r3, lookahead=12.0, gain=0.9),
                    ]
                })

        # ── 8. NPC 즉시 감지: ego 출발 직후 NPC가 탐지 범위 안에 있는 케이스 ────
        for p1 in [0.510, 0.515, 0.520, 0.525, 0.530]:
            for r1 in [0.35, 0.45, 0.55, 0.65]:
                scenarios.append({
                    'start_idx': base_start_idx,
                    'description': f'NPC1imm_p{int(p1*1000):03d}_r{int(r1*100):02d}',
                    'npcs': [make_npc(p1, r1)]
                })

        # ── 9b. NPC 5대: 랩 전체 분산 (중·후반 구간 회피 GT 확보) ────────────────
        #   ego(progress≈0.5) 앞으로 랩 전체에 5대 배치 → 시작 직선뿐 아니라 코너·중간
        #   구간에서도 회피 경험. 간격 크게(≈0.13~0.18) 줘서 대부분 1~2대씩 순차 조우
        #   (max_obstacles=2와 정합). 위치는 forward 순: 0.6→0.9→wrap 0.0→0.4.
        for spread in [
            [0.62, 0.75, 0.88, 0.05, 0.25],
            [0.58, 0.72, 0.86, 0.98, 0.15],
            [0.65, 0.80, 0.92, 0.10, 0.30],
            [0.60, 0.70, 0.85, 0.00, 0.20],
        ]:
            for r in [0.25, 0.30, 0.35]:
                scenarios.append({
                    'start_idx': base_start_idx,
                    'description': f'NPC5spread_p{int(spread[0]*100):02d}_r{int(r*100):02d}',
                    'npcs': [
                        make_npc(spread[0], r),
                        make_npc(spread[1], r, lookahead=10.0),
                        make_npc(spread[2], r, lookahead=10.0),
                        make_npc(spread[3], r, lookahead=12.0, gain=0.9),
                        make_npc(spread[4], r, lookahead=12.0, gain=0.9),
                    ]
                })

        # ── 9. 랜덤 채우기 ──────────────────────────────────────────────────────
        while len(scenarios) < num_scenarios:
            n_npcs = int(rng.integers(1, 4))
            base_ps = sorted(rng.uniform(0.020, 0.500, n_npcs))
            ps = [base_ps[0]]
            for i in range(1, n_npcs):
                ps.append(max(base_ps[i], ps[-1] + 0.015))
            npcs = []
            for i, p in enumerate(ps):
                ratio = float(rng.uniform(0.25, 0.50))
                npcs.append(make_npc(float(p), ratio,
                                     lookahead=float(rng.uniform(8.0, 12.0)),
                                     gain=float(rng.uniform(0.80, 0.90))))
            scenarios.append({
                'start_idx': base_start_idx,
                'description': f'Random_{len(scenarios):03d}_NPC{n_npcs}',
                'npcs': npcs
            })

        scenarios = scenarios[:num_scenarios]

        print(f"\n{'='*60}")
        print(f"Generated {len(scenarios)} scenarios (ego fixed at wp {base_start_idx})")
        npc_counts = [len(s['npcs']) for s in scenarios]
        for n in range(max(npc_counts) + 1):
            if npc_counts.count(n) > 0:
                print(f"  NPC {n}대: {npc_counts.count(n)}개")
        print(f"{'='*60}\n")

        return scenarios
    
    # ⭐⭐⭐ 수정된 get_spawn_transform ⭐⭐⭐
    def get_spawn_transform(self, scenario, map_obj):
        """
        Ego spawn transform 계산 (간소화)
        - 새 구조: ego는 start_idx에 고정, NPC만 변화
        """
        start_idx = scenario['start_idx'] % self.total_waypoints
        wp = self.raceline[start_idx]
        
        # Ego는 raceline 그대로 사용 (offset 없음)
        base_x = wp['x']
        base_y = wp['y']
        base_yaw = wp['yaw']
        
        # Z coordinate from map
        test_location = carla.Location(x=base_x, y=base_y, z=0.0)
        waypoint_on_road = map_obj.get_waypoint(
            test_location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving
        )
        
        if waypoint_on_road is not None:
            spawn_z = waypoint_on_road.transform.location.z + 0.5
        else:
            spawn_z = wp.get('z', 0.5) + 0.5
        
        spawn_transform = carla.Transform()
        spawn_transform.location = carla.Location(x=base_x, y=base_y, z=spawn_z)
        spawn_transform.rotation = carla.Rotation(yaw=np.rad2deg(base_yaw))
        
        return spawn_transform

class MPCPlanTAgent:
    """MPC Agent with unified waypoint handling"""
    
    def __init__(self, mpc_config):
        self.mpc_config = mpc_config
        self.mpc = None
        self.raceline = None
        self.wheel_base = mpc_config.get('wheelbase', 2.875)
        self.max_steer = mpc_config.get('max_steer_angle', 1.22)
        self.a_max = mpc_config.get('a_max', 8.0)
        self.a_min = mpc_config.get('a_min', -8.0)
        
        self._raceline_xy = None
        self.last_waypoint_idx = 0
        
        self.step_counter = 0
        self.cached_control = None
        self.cached_mpc_gt = None

        self.horizon = mpc_config.get('horizon', 15)
        self.velocity_scale = mpc_config.get('velocity_scale', 0.5)

    def setup(self, vehicle, raceline):
        self.vehicle = vehicle
        self.raceline = raceline
        
        self._raceline_xy = np.array([[wp['x'], wp['y']] for wp in raceline])
        self.last_waypoint_idx = 0
        
        self.mpc = MPCRaceControllerObject(
            vehicle=None,
            raceline=raceline,
            config=self.mpc_config
        )
    
    def get_lookahead_waypoints(self, ego_transform, current_heading=None, lookahead=50):
        ego_x = ego_transform.location.x
        ego_y = ego_transform.location.y
        
        if current_heading is None:
            current_heading = np.deg2rad(ego_transform.rotation.yaw)
        
        distances = np.sqrt((self._raceline_xy[:, 0] - ego_x)**2 +
                           (self._raceline_xy[:, 1] - ego_y)**2)
        raw_closest = int(np.argmin(distances))
        
        start_idx = max(self.last_waypoint_idx, raw_closest - 5)
        end_idx = min(len(self.raceline), start_idx + 30)
        candidates = list(range(start_idx, end_idx))
        
        if current_heading is not None:
            forward = [
                i for i in candidates
                if (self._raceline_xy[i, 0] - ego_x) * np.cos(current_heading) +
                   (self._raceline_xy[i, 1] - ego_y) * np.sin(current_heading) > 0
            ]
            if forward:
                candidates = forward
        
        closest_idx = min(candidates, key=lambda i: distances[i])
        min_dist = distances[closest_idx]
        
        self.last_waypoint_idx = closest_idx
        
        lookahead_wps = []
        for i in range(lookahead):
            idx = (closest_idx + i) % len(self.raceline)
            lookahead_wps.append(self.raceline[idx])
        
        return lookahead_wps, min_dist, closest_idx
    
    def run_step(self, ego_velocity):
        ego_transform = self.vehicle.get_transform()
        speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])
        current_heading = np.deg2rad(ego_transform.rotation.yaw)
        
        lookahead_wps, route_dist, route_idx = self.get_lookahead_waypoints(
            ego_transform,
            current_heading=current_heading,
            lookahead=50
        )
        
        should_solve = (
            self.step_counter % 2 == 0 or
            self.cached_control is None
        )
        
        if should_solve:
            current_state = np.array([
                ego_transform.location.x,
                ego_transform.location.y,
                current_heading,
                speed
            ])
            
            ref_traj = self.mpc.get_reference_trajectory(lookahead_wps, speed)
            acceleration, kappa_fb, success = self.mpc.solve(current_state, ref_traj)
            
            control = carla.VehicleControl()
            
            if success:
                kappa_ff = lookahead_wps[0]['curvature']
                kappa_cmd = kappa_fb
                kappa_cmd = np.clip(kappa_cmd, self.mpc.kappa_min, self.mpc.kappa_max)
                
                steering_angle = np.arctan(kappa_cmd * self.wheel_base)
                steering_angle = np.clip(steering_angle, -self.max_steer, self.max_steer)
                control.steer = float(steering_angle / self.max_steer)
                
                if acceleration > 0:
                    control.throttle = float(np.clip(acceleration / self.a_max, 0.0, 1.0))
                    control.brake = 0.0
                else:
                    control.throttle = 0.0
                    control.brake = float(np.clip(-acceleration / abs(self.a_min), 0.0, 1.0))
            else:
                kappa_ff = 0.0
                kappa_cmd = 0.0
                control.throttle = 0.0
                control.brake = 1.0
            
            if success and self.mpc.optimal_trajectory is not None:
                opt_x, opt_y = self.mpc.optimal_trajectory
                
                if hasattr(self.mpc, 'prev_solution') and self.mpc.prev_solution:
                    U_opt = self.mpc.prev_solution['U']
                    X_opt = self.mpc.prev_solution['X']
                    
                    acceleration_seq = U_opt[0, :].tolist()
                    curvature_seq = U_opt[1, :].tolist()
                    velocity_seq = X_opt[3, :].tolist()
                    
                    curvature_ff_seq = []
                    for i in range(len(curvature_seq)):
                        if i < len(lookahead_wps):
                            curvature_ff_seq.append(float(lookahead_wps[i]['curvature']))
                        else:
                            curvature_ff_seq.append(float(lookahead_wps[-1]['curvature']))
                    
                    curvature_total_seq = [
                        float(np.clip(fb, self.mpc.kappa_min, self.mpc.kappa_max))
                        for fb in curvature_seq
                    ]
                else:
                    horizon_len = self.horizon
                    acceleration_seq = [float(acceleration)] * horizon_len
                    curvature_seq = [float(kappa_fb)] * horizon_len
                    curvature_ff_seq = [float(kappa_ff)] * horizon_len
                    curvature_total_seq = [float(kappa_cmd)] * horizon_len
                    velocity_seq = [float(ref_traj[3, 0])] * (horizon_len + 1)
                
                mpc_gt = {
                    'trajectory': np.stack([opt_x, opt_y], axis=1).tolist(),
                    'accelerations': acceleration_seq,
                    'curvatures': curvature_seq,
                    'curvatures_feedforward': curvature_ff_seq,
                    'curvatures_total': curvature_total_seq,
                    'velocities': velocity_seq,
                    'target_speed': float(ref_traj[3, 0]),
                    'acceleration': float(acceleration),
                    'curvature': float(kappa_fb),
                    'curvature_feedforward': float(kappa_ff),
                    'curvature_total': float(kappa_cmd),
                    'feasible': True,
                    'horizon_length': len(acceleration_seq),
                }
            else:
                mpc_gt = {'feasible': False, 'reason': 'optimization_failed'}
            
            self.cached_control = control
            self.cached_mpc_gt = mpc_gt
            
        else:
            control = self.cached_control
            mpc_gt = self.cached_mpc_gt
        
        self.step_counter += 1
        
        return control, mpc_gt, lookahead_wps, route_idx, route_dist


class PlanTDataCollector:
    """Quality-controlled data collector with object detection"""

    def __init__(self, save_dir='./mpc_plant_dataset_quality', town='Track01'):
        self.client = carla.Client('localhost', 3000)
        self.client.set_timeout(120.0)
        self.world = self.client.load_world(town, carla.MapLayer.NONE)
        self.client.set_timeout(10.0)
        self.town = town
        
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.mpc_agent = None
        self.vehicle = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        
        # ⭐⭐⭐ 타차 탐지 범위 ⭐⭐⭐
        self.bb_save_radius = 50.0       # 후방/측방 반경 (m)
        self.bb_save_radius_front = 100.0  # 전방 반경 (m) — MPC 회피 탐지 범위와 일치
        
        print(f"Collector initialized for {town}")
        print(f"Save directory: {self.save_dir}")
    
    def load_raceline(self, filename, v_max=70.0, v_min=2.0, a_max=8.0):
        """레이스 컨트롤러와 동일한 방식: velocity clipping + backward smoothing
        v_max=70: with_nps_track_v2 (픽스)와 일치"""
        with open(filename, 'rb') as f:
            data = pickle.load(f)

        raw = data['raceline']
        n = len(raw)

        path_x = np.array([wp['x'] for wp in raw])
        path_y = np.array([wp['y'] for wp in raw])
        dx = np.diff(path_x)
        dy = np.diff(path_y)
        s = np.concatenate([[0.0], np.cumsum(np.sqrt(dx**2 + dy**2))])

        actual_yaw = np.arctan2(raw[1]['y'] - raw[0]['y'], raw[1]['x'] - raw[0]['x'])
        yaw_offset = np.arctan2(np.sin(actual_yaw - raw[0]['yaw']),
                                np.cos(actual_yaw - raw[0]['yaw']))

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

        print(f"Loaded raceline: {len(raceline)} waypoints")
        return raceline
    
    def spawn_vehicle(self, spawn_transform):
        bp_lib = self.world.get_blueprint_library()
        vehicle_bp = bp_lib.filter('vehicle.amg_racecar.amg_racecar')[0]
        
        if vehicle_bp.has_attribute('role_name'):
            vehicle_bp.set_attribute('role_name', 'hero')
        
        for z_offset in [0.0, 0.5, 1.0, 1.5]:
            try:
                test_transform = carla.Transform(spawn_transform.location, spawn_transform.rotation)
                test_transform.location.z += z_offset
                
                self.vehicle = self.world.try_spawn_actor(vehicle_bp, test_transform)
                
                if self.vehicle is not None:
                    print(f"  Spawned at z={test_transform.location.z:.2f}")
                    time.sleep(0.5)
                    
                    self.collision_sensor = CollisionSensor(self.world, self.vehicle)
                    self.lane_invasion_sensor = LaneInvasionSensor(self.world, self.vehicle)
                    
                    return True
                
            except Exception as e:
                continue
        
        return False
    
    def get_bounding_boxes(self, ego_transform):
        """PlanT 포맷과 동일한 방식으로 객체 정보 취득"""
        boxes = []

        ego_matrix = np.array(ego_transform.get_matrix())
        ego_location = ego_transform.location
        ego_yaw = np.deg2rad(ego_transform.rotation.yaw)

        # Ego
        ego_extent = self.vehicle.bounding_box.extent
        ego_velocity = self.vehicle.get_velocity()
        ego_speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])

        boxes.append({
            'class': 'ego_car',
            'extent': [ego_extent.x, ego_extent.y, ego_extent.z],
            'position': [0.0, 0.0, 0.0],
            'yaw': 0.0,
            'num_points': -1,
            'distance': -1,
            'speed': ego_speed,
            'brake': 0.0,
            'id': int(self.vehicle.id),
            'matrix': ego_transform.get_matrix(),
        })

        actors = self.world.get_actors()

        # 1. Vehicles
        for vehicle in actors.filter('*vehicle*'):
            if vehicle.id == self.vehicle.id:
                continue

            v_transform = vehicle.get_transform()
            v_matrix = np.array(v_transform.get_matrix())

            # 전방 70m 이내만 저장 — MPC 회피 탐지 범위와 일치
            relative_pos = get_relative_transform(ego_matrix, v_matrix)
            rx, ry, rz = relative_pos
            if not (0.0 < rx < self.bb_save_radius_front and
                    abs(ry) < self.bb_save_radius and abs(rz) < self.bb_save_radius):
                continue

            v_velocity = vehicle.get_velocity()
            v_extent = vehicle.bounding_box.extent
            relative_yaw = normalize_angle(np.deg2rad(v_transform.rotation.yaw) - ego_yaw)
            distance = float(np.linalg.norm(relative_pos))
            v_speed = np.linalg.norm([v_velocity.x, v_velocity.y, v_velocity.z])

            try:
                v_control = vehicle.get_control()
                v_brake = v_control.brake
                v_steer = v_control.steer
                v_throttle = v_control.throttle
            except Exception:
                v_brake, v_steer, v_throttle = 0.0, 0.0, 0.0

            try:
                light_state = int(vehicle.get_light_state())
            except Exception:
                light_state = 0

            try:
                role_name = vehicle.attributes.get('role_name', '')
            except Exception:
                role_name = ''

            boxes.append({
                'class': 'car',
                'extent': [v_extent.x, v_extent.y, v_extent.z],
                'position': [relative_pos[0], relative_pos[1], relative_pos[2]],
                'yaw': relative_yaw,
                'num_points': 0,
                'distance': distance,
                'speed': v_speed,
                'brake': v_brake,
                'steer': v_steer,
                'throttle': v_throttle,
                'id': int(vehicle.id),
                'role_name': role_name,
                'type_id': vehicle.type_id,
                'matrix': v_transform.get_matrix(),
                'light_state': light_state,
                'scenario': '',
            })

        return boxes
    
    def save_frame_data(self, frame_idx, route_dir, ego_transform, ego_velocity,
                        local_route, mpc_gt, boxes,
                        a_long_real=0.0, a_lat_real=0.0):
        speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])

        measurement = {
            'ego_matrix': ego_transform.get_matrix(),
            'pos_global': [ego_transform.location.x,
                          ego_transform.location.y,
                          ego_transform.location.z],
            'theta': np.deg2rad(ego_transform.rotation.yaw),
            'speed': speed,
            # ⭐ 실제 거동 (명령값 아님) — 종/횡 실제 가속도. speed로 후처리 차분도 가능
            'a_long_real': float(a_long_real),
            'a_lat_real':  float(a_lat_real),
            'target_speed': mpc_gt.get('target_speed', speed) if mpc_gt else speed,
            'speed_limit': 50.0,
            'route': [[wp['x'], wp['y']] for wp in local_route],
            'route_original': [[wp['x'], wp['y']] for wp in local_route],
            'brake': False,
            'augmentation_translation': 0.0,
            'augmentation_rotation': 0.0,
            'mpc_gt': mpc_gt,
        }
        
        measurements_file = route_dir / 'measurements' / f'{frame_idx:04d}.json.gz'
        measurements_file.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(measurements_file, 'wt', encoding='utf-8') as f:
            json.dump(measurement, f)
        
        # ⭐⭐⭐ Boxes 저장 (타차 정보!) ⭐⭐⭐
        boxes_file = route_dir / 'boxes' / f'{frame_idx:04d}.json.gz'
        boxes_file.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(boxes_file, 'wt', encoding='utf-8') as f:
            json.dump(boxes, f, indent=4)
        
        if mpc_gt is not None:
            mpc_gt_file = route_dir / 'mpc_gt' / f'{frame_idx:04d}.json.gz'
            mpc_gt_file.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(mpc_gt_file, 'wt', encoding='utf-8') as f:
                json.dump(mpc_gt, f)
    
    def run_scenario(self, scenario_idx, scenario, raceline, raceline_name, max_steps=5000):
        """완주한 route만 저장"""
        
        print(f"\n{'='*60}")
        print(f"Scenario {scenario_idx}: {scenario['description']}")
        
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        self.world.apply_settings(settings)
        
        final_route_name = f"{self.town}_{raceline_name}_S{scenario_idx:03d}_{scenario['description']}"
        temp_route_name = f"temp_{final_route_name}"
        
        temp_route_dir = self.save_dir / temp_route_name
        temp_route_dir.mkdir(parents=True, exist_ok=True)
        
        scenario_gen = ScenarioGenerator(raceline)
        spawn_transform = scenario_gen.get_spawn_transform(scenario, self.world.get_map())
        
        if not self.spawn_vehicle(spawn_transform):
            shutil.rmtree(temp_route_dir, ignore_errors=True)
            return False
        
        mpc_config = {
            # ── with_nps_track_v2 (배포 컨트롤러, 픽스)와 완전 동기화 ──
            'wheelbase':       2.6324,   # CARLA physics_control 실측 (기존 3.0242는 추정값)
            'max_steer_angle': 1.22,
            'horizon':         15,
            'dt':              0.1,
            'Q':               [30.0, 30.0, 1.0, 1.0],
            'R':               [0.04, 1.0],   # 조향 크기 페널티 ↓ (코너 컷 방지, 라인 추종↑)
            'Qf':              [1.5, 1.5, 0.1, 1.0],
            'a_min':          -20.0,   # 실측 제동 -25.64 → 보수적 -20.0
            'a_max':           13.0,   # 실측 가속 12.97
            'ay_max':          20.0,   # 실측 횡가속 피크 19.96 (80~100 km/h)
            'v_min':            0.0,
            'v_max':           70.0,
            'discount_rate':    0.82,
            'velocity_scale':   1.50,
            'raceline_ds':      2.0,
            'target_laps':      2,
            'lateral_limit':    6.0,
            'lateral_penalty':  0.0,
            'a_lat_max':        20.0,   # friction circle
            'friction_penalty': 0.0,
            'centerline_file':  'routes/track01_centerline.pkl',
            'mass':             2380.0,
            'enable_obstacles': True,
            'max_obstacles':    2,      # ⚠️ race와 동일하게 2 (3-NPC 시나리오 주의: 아래 설명)
            'safety_margin':    2.0,
            'avoidance_mode':   'offset',
            'obstacle_penalty': 1000.0,
        }

        ego_mpc = MPCRaceControllerObject(self.vehicle, raceline, config=mpc_config)

        # ========== NPC 스폰 (시나리오별 구성) ==========
        npc_controllers = []
        bp_lib = self.world.get_blueprint_library()
        npc_bp = bp_lib.filter('vehicle.amg_racecar.amg_racecar')[0]   # race와 통일 (고속 대응)
        world_map = self.world.get_map()

        # ego z 기준으로 NPC도 같은 층에 스폰 (고가/지상 혼재 구간 대응)
        ego_z = self.vehicle.get_transform().location.z

        for i, cfg in enumerate(scenario.get('npcs', [])):
            idx = int(cfg['progress'] * len(raceline)) % len(raceline)
            wp = raceline[idx]
            road_wp = world_map.get_waypoint(
                carla.Location(x=wp['x'], y=wp['y'], z=ego_z), project_to_road=True
            )
            spawn_z = road_wp.transform.location.z + 1.0 if road_wp else ego_z + 1.0
            spawn_tf = carla.Transform(
                carla.Location(x=wp['x'], y=wp['y'], z=spawn_z),
                carla.Rotation(yaw=np.rad2deg(wp['yaw']))
            )
            npc_vehicle = self.world.try_spawn_actor(npc_bp, spawn_tf)
            if npc_vehicle is None:
                spawn_tf.location.z += 2.0
                npc_vehicle = self.world.try_spawn_actor(npc_bp, spawn_tf)
            if npc_vehicle:
                pp = PurePursuitRacingController(npc_vehicle, raceline, config={
                    'target_speed': cfg['target_speed'],
                    'lookahead_base': cfg['lookahead_base'],
                    'throttle_gain': cfg['throttle_gain'],
                })
                pp.closest_idx = int(cfg['progress'] * len(raceline)) % len(raceline)
                npc_controllers.append(pp)
                print(f"  ✅ NPC{i+1} spawned at {cfg['progress']*100:.1f}% / {cfg['target_speed']*3.6:.0f}km/h")
            else:
                print(f"  ⚠️ NPC{i+1} spawn failed")

        quality_checker = QualityChecker(
            off_track_threshold=100.0,
            min_success_rate=0.8
        )

        spectator = self.world.get_spectator()

        # 착지 대기: 스폰 후 도로에 완전히 안착할 때까지 tick
        print("  ⏳ Settling vehicles...")
        for _ in range(30):
            self.world.tick()
        print(f"  Ego Z after settle: {self.vehicle.get_location().z:.2f}m")
        self.collision_sensor.reset()  # 착지 중 발생한 충돌 무시
        self.lane_invasion_sensor.reset()  # 착지 중 발생한 트랙 이탈 무시

        frame_count = 0
        success_frames = 0
        route_completed = False
        failure_reason = None
        prev_delta_cmd = 0.0   # 조향 변화율 제한용 (with_nps와 일치)

        max_progress = 0.0

        dt        = settings.fixed_delta_seconds
        last_time = time.time()

        try:
            for step in range(max_steps):
                # Real-time synchronization (sleep before tick)
                now     = time.time()
                elapsed = now - last_time
                if elapsed < dt:
                    time.sleep(dt - elapsed)
                last_time = time.time()

                self.world.tick()
                
                ego_transform = self.vehicle.get_transform()
                ego_velocity = self.vehicle.get_velocity()
                speed = np.linalg.norm([ego_velocity.x, ego_velocity.y, ego_velocity.z])
                current_heading = np.deg2rad(ego_transform.rotation.yaw)

                # ⭐ 실제 가속도 직접 측정 (CARLA get_acceleration → 차체 좌표 투영)
                #    종방향(a_long_real): 코너 감속이 그대로 담김
                #    횡방향(a_lat_real):  코너링 횡가속
                #    speed_real:          후처리 smoothing/차분용 (노이즈 대비)
                ego_accel = self.vehicle.get_acceleration()
                fwd_x, fwd_y   = np.cos(current_heading), np.sin(current_heading)
                left_x, left_y = -np.sin(current_heading), np.cos(current_heading)
                a_long_real = float(ego_accel.x * fwd_x  + ego_accel.y * fwd_y)
                a_lat_real  = float(ego_accel.x * left_x + ego_accel.y * left_y)

                # lookahead waypoints
                lookahead_wps, route_idx = ego_mpc.get_lookahead_waypoints(
                    ego_transform.location, current_heading, lookahead=50
                )

                # route_dist: ego와 가장 가까운 raceline 점까지의 거리
                route_dist = np.sqrt(
                    (ego_transform.location.x - lookahead_wps[0]['x'])**2 +
                    (ego_transform.location.y - lookahead_wps[0]['y'])**2
                )

                # MPC step
                try:
                    tel = self.vehicle.get_telemetry_data()
                    Fyf = tel.wheels[0].lat_force + tel.wheels[1].lat_force
                except Exception:
                    Fyf = 0.0

                try:
                    control, accel, kappa_fb, _, kappa_cmd, ref_traj = ego_mpc.step(lookahead_wps, Fyf=Fyf)

                    # 조향 변화율 제한: 속도 낮을수록 보수적 (출발 시 튐 방지, with_nps와 일치)
                    v_ratio = np.clip(speed / mpc_config['v_max'], 0.0, 1.0)
                    max_delta_step = mpc_config['max_steer_angle'] * (0.05 + 0.15 * v_ratio)
                    delta_raw = control.steer * mpc_config['max_steer_angle']
                    delta_clamped = np.clip(delta_raw,
                                            prev_delta_cmd - max_delta_step,
                                            prev_delta_cmd + max_delta_step)
                    prev_delta_cmd = delta_clamped
                    control.steer = float(delta_clamped / mpc_config['max_steer_angle'])
                except Exception as e:
                    print(f"  ⚠️ MPC error: {e}")
                    control = carla.VehicleControl(throttle=0.0, brake=0.5)
                    accel, kappa_fb, kappa_cmd, ref_traj = 0.0, 0.0, 0.0, None

                # mpc_gt 생성
                optimizer = ego_mpc.optimizer
                has_pred_traj = (hasattr(optimizer, 'last_predicted_traj') and
                                 optimizer.last_predicted_traj is not None)

                if ref_traj is not None:
                    N = optimizer.horizon

                    # predicted trajectory: 첫 solve에선 None일 수 있음 → 빈 배열로 대체
                    if has_pred_traj:
                        X_opt = optimizer.last_predicted_traj
                        trajectory = np.stack([X_opt[0, :], X_opt[1, :]], axis=1).tolist()
                    else:
                        trajectory = []

                    # optimal solution sequence: prev_solution 있으면 사용, 없으면 스칼라 반복
                    if optimizer.prev_solution:
                        U_opt = optimizer.prev_solution['U']
                        accel_seq = U_opt[0, :].tolist()
                        kappa_seq = U_opt[1, :].tolist()
                        vel_seq = optimizer.prev_solution['X'][3, :].tolist()
                    else:
                        accel_seq = [float(accel)] * N
                        kappa_seq = [float(kappa_fb)] * N
                        vel_seq = [float(ref_traj[3, 0])] * (N + 1)

                    kappa_ff_seq = [float(lookahead_wps[min(i, len(lookahead_wps)-1)]['curvature'])
                                    for i in range(len(kappa_seq))]
                    kappa_lim = np.tan(optimizer.delta_max) / optimizer.wheel_base
                    kappa_total_seq = [float(np.clip(k, -kappa_lim, kappa_lim))
                                       for k in kappa_seq]

                    # U_opt[1, :] = δ (optimizer가 δ로 풀기 때문에 변환 불필요)
                    L = optimizer.wheel_base
                    delta_fb_val = float(np.arctan(kappa_fb * L))  # kappa_fb→δ 역변환
                    delta_ff_seq = [float(np.arctan(k * L)) for k in kappa_ff_seq]  # κ_ff→δ_ff

                    mpc_gt = {
                        'trajectory': trajectory,
                        'accelerations': accel_seq,
                        'deltas': optimizer.prev_solution['U'][1, :].tolist() if optimizer.prev_solution else [float(delta_fb_val)] * N,  # δ 직접
                        'deltas_feedforward': delta_ff_seq,
                        'curvatures': kappa_seq,
                        'curvatures_feedforward': kappa_ff_seq,
                        'curvatures_total': kappa_total_seq,
                        'velocities': vel_seq,
                        'target_speed': float(ref_traj[3, 0]),
                        'acceleration': float(accel),
                        'delta': delta_fb_val,
                        'delta_feedforward': float(np.arctan(kappa_ff_seq[0] * L)) if kappa_ff_seq else 0.0,
                        'curvature': float(kappa_fb),
                        'curvature_total': float(kappa_cmd),
                        'throttle': float(control.throttle),
                        'brake': float(control.brake),
                        'steer': float(control.steer),
                        'Fyf': float(Fyf),
                        'feasible': True,
                        'horizon_length': len(accel_seq),
                    }
                else:
                    mpc_gt = {'feasible': False, 'reason': 'optimization_failed'}
                
                # Quality check
                collision = self.collision_sensor.has_collision()
                off_track = self.lane_invasion_sensor.is_off_track()   # 실선 침범 = 트랙 이탈

                if off_track:
                    print(f"  🚧 Off-track detected at step {step} (route_dist={route_dist:.2f}m)")

                is_valid, should_continue, reason = quality_checker.check_frame(
                    mpc_gt,
                    route_dist,
                    collision or off_track       # 충돌 or 트랙이탈 → 제외
                )

                if not should_continue:
                    failure_reason = reason
                    print(f"  ❌ Failed: {reason} at step {step}")
                    break
                
                # Apply control
                self.vehicle.apply_control(control)

                # NPC step
                for pp in npc_controllers:
                    try:
                        pp.step()
                    except Exception:
                        pass
                
                # Bounding boxes 취득 및 저장
                if is_valid:
                    boxes = self.get_bounding_boxes(ego_transform)
                    self.save_frame_data(
                        success_frames,
                        temp_route_dir,
                        ego_transform, ego_velocity,
                        lookahead_wps, mpc_gt, boxes,
                        a_long_real=a_long_real, a_lat_real=a_lat_real,
                    )
                    success_frames += 1
                
                frame_count += 1
                
                # Spectator (manual_control.py 뷰어로 대체)
                ego_yaw_rad = np.deg2rad(ego_transform.rotation.yaw)
                camera_x = ego_transform.location.x - 10.0 * np.cos(ego_yaw_rad)
                camera_y = ego_transform.location.y - 10.0 * np.sin(ego_yaw_rad)
                camera_z = ego_transform.location.z + 5.0
                spectator.set_transform(carla.Transform(
                    carla.Location(x=camera_x, y=camera_y, z=camera_z),
                    carla.Rotation(pitch=-15, yaw=ego_transform.rotation.yaw)
                ))
                
                # Logging
                if step % 20 == 0:
                    progress = (route_idx / len(raceline)) * 100 if route_idx else 0
                    success_rate = quality_checker.get_success_rate()
                    ref_vel_kmh = ref_traj[3, 0] * 3.6 if ref_traj is not None else -1.0

                    print(f"  Step {step:5d} | "
                          f"Ego: {speed*3.6:5.1f} km/h | "
                          f"Ref: {ref_vel_kmh:5.1f} km/h | "
                          f"Progress: {progress:5.1f}% | "
                          f"Valid: {success_frames:5d} | "
                          f"Rate: {success_rate:.1%}")
                
                # 완주 조건: total_traveled 기반 (스폰 위치 무관)
                traveled_ratio = ego_mpc.tracker.total_traveled / len(raceline)
                if traveled_ratio > max_progress:
                    max_progress = traveled_ratio

                if ego_mpc.tracker.lap_count >= 2:
                    print(f"  ✅ 2 Laps completed!")
                    route_completed = True
                    break
        
        except KeyboardInterrupt:
            print("\n  Interrupted")
        except Exception as e:
            import traceback
            print(f"\n  [UNHANDLED ERROR] step={step}: {type(e).__name__}: {e}")
            traceback.print_exc()
        
        finally:
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            self.world.apply_settings(settings)
            
            if self.collision_sensor:
                self.collision_sensor.destroy()
            if self.lane_invasion_sensor:
                self.lane_invasion_sensor.destroy()

            for pp in npc_controllers:
                try:
                    if pp.vehicle.is_alive:
                        pp.vehicle.destroy()
                except Exception:
                    pass

            if self.vehicle:
                self.vehicle.destroy()
            
            # 완주 판정
            if route_completed:
                final_route_dir = self.save_dir / final_route_name
                if final_route_dir.exists():
                    shutil.rmtree(final_route_dir)
                shutil.move(str(temp_route_dir), str(final_route_dir))
                
                quality_summary = quality_checker.get_summary()
                results = {
                    'scores': {
                        'score_composed': 100.0,
                        'score_route': 100.0,
                    },
                    'status': 'Completed',
                    'progress': max_progress,
                    'timestamp': final_route_name,
                    'total_frames': frame_count,
                    'success_frames': success_frames,
                    'quality_summary': quality_summary,
                    'scenario': scenario,
                }
                
                results_file = final_route_dir / 'results.json.gz'
                with gzip.open(results_file, 'wt', encoding='utf-8') as f:
                    json.dump(results, f, indent=2)
                
                print(f"  ✅ Status: Completed ({max_progress*100:.1f}%)")
                print(f"  ✅ Saved: {success_frames} frames")
                
                return True
            
            else:
                shutil.rmtree(temp_route_dir, ignore_errors=True)
                
                print(f"  ❌ Status: Failed ({max_progress*100:.1f}%)")
                print(f"  ❌ Discarded: {success_frames} frames")
                
                if failure_reason:
                    print(f"  ❌ Reason: {failure_reason}")
                
                return False
    
    def run_all_scenarios(self, raceline_file, num_scenarios=50, base_start_idx=1, start_from=0):
        """Run all scenarios. start_from: 이어서 시작할 시나리오 인덱스"""

        print(f"\n{'='*60}")
        print(f"Quality-Controlled Multi-Scenario Collection")
        print(f"Raceline: {raceline_file}")
        print(f"Target scenarios: {num_scenarios}")
        print(f"Base start index: {base_start_idx}")
        if start_from > 0:
            print(f"Resuming from scenario index: {start_from}")
        print(f"{'='*60}\n")

        raceline = self.load_raceline(raceline_file)
        raceline_name = Path(raceline_file).stem

        scenario_gen = ScenarioGenerator(raceline)
        scenarios = scenario_gen.generate_scenarios(
            num_scenarios=num_scenarios,
            base_start_idx=base_start_idx,
        )

        completed = 0

        for idx, scenario in enumerate(scenarios):
            if idx < start_from:
                print(f"  [SKIP] Scenario {base_start_idx * 1000 + idx}: {scenario['description']}")
                continue
            success = self.run_scenario(
                base_start_idx * 1000 + idx,  # base_start_idx로 고유 번호 부여
                scenario,
                raceline,
                raceline_name,
                max_steps=15000  # 2바퀴 + 여유 (dt=0.05, 저속 회피 포함 커버)
            )
            
            if success:
                completed += 1
            
            time.sleep(1.0)
        
        print(f"\n{'='*60}")
        print(f"Collection Complete!")
        print(f"Completed: {completed}/{len(scenarios)}")
        print(f"Success rate: {100*completed/len(scenarios):.1f}%")
        print(f"Data saved to: {self.save_dir}")
        print(f"{'='*60}\n")


def main():
    """Main entry point"""

    collector = PlanTDataCollector(
        save_dir='./mpc_plant_dataset_track01_object_amg_194KM',
        town='Track01'
    )

    raceline_file = 'routes/track01_centerline_mincurv7.pkl'

    # base_start_idx: raceline waypoint 인덱스 (ego 스폰 위치)
    # v1과 동일: 레이스 컨트롤러 progress=0.5 → 1544 * 0.5 ≈ 772
    collector.run_all_scenarios(
        raceline_file, num_scenarios=200, base_start_idx=772, start_from=0
    )


if __name__ == '__main__':
    main()