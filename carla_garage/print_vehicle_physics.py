#!/usr/bin/env python3
"""Lincoln MKZ 2020 physics properties 출력"""

import carla

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()

bp_lib = world.get_blueprint_library()
vehicle_bp = bp_lib.filter('vehicle.tesla.model3')[0]

spawn_points = world.get_map().get_spawn_points()
vehicle = world.spawn_actor(vehicle_bp, spawn_points[0])

try:
    physics = vehicle.get_physics_control()

    print(f"mass:             {physics.mass} kg")
    print(f"drag_coefficient: {physics.drag_coefficient}")
    print(f"center_of_mass: {physics.center_of_mass}")

    for i, wheel in enumerate(physics.wheels):
        label = ['FL', 'FR', 'RL', 'RR'][i] if i < 4 else str(i)
        print(f"\nwheel {i} ({label}):")
        print(f"  tire_friction:      {wheel.tire_friction}")
        print(f"  lat_stiff_value:    {wheel.lat_stiff_value}")
        print(f"  lat_stiff_max_load: {wheel.lat_stiff_max_load}")
        print(f"  long_stiff_value:   {wheel.long_stiff_value}")
        print(f"  radius:             {wheel.radius} cm")
        print(f"wheel {i} position: {wheel.position}")

finally:
    vehicle.destroy()
