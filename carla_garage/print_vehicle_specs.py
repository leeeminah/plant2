#!/usr/bin/env python3
"""
Tesla Model 3 CARLA 차량 제원 출력
Usage: python print_vehicle_specs.py
"""

import carla
import numpy as np

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)

try:
    world = client.load_world('Track01', carla.MapLayer.NONE)
except RuntimeError:
    world = client.get_world()

settings = world.get_settings()
settings.synchronous_mode    = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)

bp_lib     = world.get_blueprint_library()
vehicle_bp = bp_lib.filter('vehicle.tesla.model3')[0]
spawn_tf   = world.get_map().get_spawn_points()[0]

vehicle = world.try_spawn_actor(vehicle_bp, spawn_tf)
if vehicle is None:
    print("❌ Spawn failed")
    exit()

for _ in range(10):
    world.tick()

try:
    p = vehicle.get_physics_control()

    print("=" * 50)
    print("  Tesla Model 3 — CARLA Physics Specs")
    print("=" * 50)

    print(f"\n[기본 제원]")
    print(f"  질량 (mass)              : {p.mass:.1f} kg")
    print(f"  공기저항계수 (Cd)         : {p.drag_coefficient:.4f}")
    print(f"  무게중심 (center_of_mass) : x={p.center_of_mass.x:.3f}  y={p.center_of_mass.y:.3f}  z={p.center_of_mass.z:.3f} m")
    print(f"  최대 RPM                  : {p.max_rpm:.0f}")
    print(f"  MOI (관성모멘트)          : {p.moi:.3f}")
    print(f"  감쇠율 (damping_rate_*)")
    print(f"    full_throttle           : {p.damping_rate_full_throttle:.4f}")
    print(f"    zero_throttle_clutch_in : {p.damping_rate_zero_throttle_clutch_engaged:.4f}")
    print(f"    zero_throttle_no_clutch : {p.damping_rate_zero_throttle_clutch_disengaged:.4f}")

    print(f"\n[토크 곡선 (RPM → Nm)]")
    for pt in p.torque_curve:
        print(f"  RPM={pt.x:7.0f}  torque={pt.y:.1f} Nm")

    print(f"\n[조향 곡선 (속도 → 최대 조향 비율)]")
    for pt in p.steering_curve:
        print(f"  speed={pt.x:6.1f} km/h  max_steer={pt.y:.3f}")

    print(f"\n[휠 제원]")
    labels = ['FL', 'FR', 'RL', 'RR']
    for i, w in enumerate(p.wheels):
        label = labels[i] if i < 4 else str(i)
        print(f"  [{label}]")
        print(f"    radius              : {w.radius:.1f} cm  ({w.radius/100:.3f} m)")
        print(f"    tire_friction       : {w.tire_friction:.4f}")
        print(f"    lat_stiff_value     : {w.lat_stiff_value:.4f}")
        print(f"    lat_stiff_max_load  : {w.lat_stiff_max_load:.4f}")
        print(f"    long_stiff_value    : {w.long_stiff_value:.4f}")
        print(f"    position            : x={w.position.x:.1f}  y={w.position.y:.1f}  z={w.position.z:.1f} cm")

    # 휠베이스 추정
    fl_x = p.wheels[0].position.x
    rl_x = p.wheels[2].position.x
    wheelbase_cm = abs(fl_x - rl_x)
    fl_y = p.wheels[0].position.y
    fr_y = p.wheels[1].position.y
    track_width_cm = abs(fl_y - fr_y)

    print(f"\n[기하 추정]")
    print(f"  휠베이스 (FL-RL)   : {wheelbase_cm:.1f} cm  ({wheelbase_cm/100:.3f} m)")
    print(f"  트랙 폭  (FL-FR)   : {track_width_cm:.1f} cm  ({track_width_cm/100:.3f} m)")

    # 최대 가속도 이론값
    max_torque  = max(pt.y for pt in p.torque_curve)
    wheel_r     = p.wheels[0].radius / 100.0   # cm → m
    max_force   = max_torque / wheel_r
    max_accel   = max_force / p.mass
    print(f"\n[이론 최대 가속도]")
    print(f"  max torque           : {max_torque:.1f} Nm")
    print(f"  wheel radius         : {wheel_r:.3f} m")
    print(f"  max drive force      : {max_force:.1f} N")
    print(f"  max accel (F/m)      : {max_accel:.2f} m/s²")

    print("=" * 50)

finally:
    settings.synchronous_mode    = False
    settings.fixed_delta_seconds = None
    world.apply_settings(settings)
    vehicle.destroy()
