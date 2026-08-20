"""AMG racecar bounding box extent 1회 측정 → 상수 하드코딩용.
CARLA 서버 실행 중에:  python get_amg_extent.py
(현재 world 사용, 리로드 안 함. 차량 잠깐 스폰→치수 읽기→즉시 제거)
"""
import carla

client = carla.Client('localhost', 3000)
client.set_timeout(20.0)
world = client.get_world()                    # 현재 world (리로드 X)
bp = world.get_blueprint_library().filter('vehicle.amg_racecar.amg_racecar')[0]

v = None
for p in world.get_map().get_spawn_points():
    v = world.try_spawn_actor(bp, p)
    if v is not None:
        break
if v is None:                                 # 스폰포인트 다 막혔으면 원점 위
    v = world.spawn_actor(bp, carla.Transform(carla.Location(x=0.0, y=0.0, z=1.0)))

ext = v.bounding_box.extent                   # half-extents (m)
print("=" * 52)
print("AMG racecar bounding box:")
print(f"  car_half_length (x) = {ext.x:.4f} m")
print(f"  car_half_width  (y) = {ext.y:.4f} m")
print(f"  전장 {2*ext.x:.3f} m, 전폭 {2*ext.y:.3f} m, 전고 {2*ext.z:.3f} m")
loc = v.bounding_box.location                 # transform 원점 → box 중심 offset
print(f"  bbox 중심 offset (원점→중심): x={loc.x:+.4f}  y={loc.y:+.4f}  z={loc.z:+.4f} m")
if abs(loc.x) < 0.10:
    print("  → x≈0: transform 원점 = box 중심 → e1=중심, l_r 불필요 ✓")
else:
    print(f"  → x={loc.x:+.3f}m offset: 원점≠중심 → e1에 이만큼 보정 필요")
print("=" * 52)
v.destroy()
