#!/usr/bin/env python3
"""
Track01 centerline 추출 + 시각화
- generate_waypoints()로 전체 맵 웨이포인트를 받아서
  topology로 연결된 순서대로 정렬
"""

import carla
import numpy as np
import pickle
import time
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from collections import defaultdict


def compute_curvature(waypoints):
    n = len(waypoints)
    for i in range(n):
        p  = waypoints[(i - 1) % n]
        c  = waypoints[i]
        nw = waypoints[(i + 1) % n]
        dx1, dy1 = c['x'] - p['x'],  c['y'] - p['y']
        dx2, dy2 = nw['x'] - c['x'], nw['y'] - c['y']
        cross = dx1 * dy2 - dy1 * dx2
        d1 = np.hypot(dx1, dy1) + 1e-9
        d2 = np.hypot(dx2, dy2) + 1e-9
        waypoints[i]['curvature'] = float(2 * cross / (d1 * d2 * (d1 + d2)))
    return waypoints


def compute_arc_length(waypoints):
    s = 0.0
    for i, wp in enumerate(waypoints):
        wp['s'] = 0.0 if i == 0 else s
        if i > 0:
            prev = waypoints[i - 1]
            s += np.hypot(wp['x'] - prev['x'], wp['y'] - prev['y'])
            wp['s'] = s
    return waypoints


def extract_centerline(world_map, step=2.0):
    """
    topology로 road segment 연결 → 가장 긴 루프를 centerline으로 사용
    """
    # 전체 웨이포인트 생성
    all_wps = world_map.generate_waypoints(step)
    print(f"  전체 웨이포인트 수: {len(all_wps)}")

    # road_id별로 그룹화해서 분포 확인
    road_groups = defaultdict(list)
    for wp in all_wps:
        if wp.lane_type == carla.LaneType.Driving:
            road_groups[(wp.road_id, wp.lane_id)].append(wp)

    print(f"  주행 가능 road+lane 수: {len(road_groups)}")
    for (rid, lid), wps in sorted(road_groups.items(), key=lambda x: -len(x[1]))[:10]:
        print(f"    road_id={rid}, lane_id={lid}: {len(wps)}개 wp")

    # topology로 road segment 연결 순서 파악
    topology = world_map.get_topology()
    print(f"\n  topology segment 수: {len(topology)}")

    # 각 segment를 road_id별로 묶기
    seg_by_road = defaultdict(list)
    for start_wp, end_wp in topology:
        seg_by_road[start_wp.road_id].append((start_wp, end_wp))

    # 가장 긴 연결 루프 따라가기 (topology 기반 DFS)
    # start: spawn point [0]에 가장 가까운 wp
    spawn_loc = world_map.get_spawn_points()[0].location
    driving_wps = [wp for wp in all_wps if wp.lane_type == carla.LaneType.Driving]

    # 메인 트랙(가장 많은 wp를 가진 road_id)의 wp를 s값으로 정렬해서 사용
    main_road_id = max(road_groups, key=lambda k: len(road_groups[k]))[0]
    print(f"\n  메인 road_id: {main_road_id}  ({len(road_groups[(main_road_id, -2)])}개)")
    main_wps = sorted(road_groups[(main_road_id, -2)], key=lambda w: w.s)

    # 스폰포인트[0]에 가장 가까운 wp를 시작점으로 회전
    spawn_loc = world_map.get_spawn_points()[0].location
    start_idx = min(range(len(main_wps)),
                    key=lambda i: np.hypot(main_wps[i].transform.location.x - spawn_loc.x,
                                           main_wps[i].transform.location.y - spawn_loc.y))
    main_wps = main_wps[start_idx:] + main_wps[:start_idx]
    print(f"  시작 idx: {start_idx}  (s={main_wps[0].s:.1f}m)")

    centerline = []
    for wp in main_wps:
        loc = wp.transform.location
        centerline.append({
            'x':       float(loc.x),
            'y':       float(loc.y),
            'z':       float(loc.z),
            'yaw':     float(np.deg2rad(wp.transform.rotation.yaw)),
            'road_id': wp.road_id,
            'lane_id': wp.lane_id,
        })

    return centerline


def visualize(centerline, spawn_points, save_path='routes/track01_centerline.png'):
    xs    = np.array([wp['x'] for wp in centerline])
    ys    = np.array([wp['y'] for wp in centerline])
    curvs = np.array([abs(wp['curvature']) for wp in centerline])
    ss    = np.array([wp['s'] for wp in centerline])

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle('Track01 Centerline', fontsize=16, fontweight='bold')

    # ── 왼쪽: 평면도 ──────────────────────────────────────────────
    ax = axes[0]
    ax.set_title('평면도  (색상 = |곡률|)', fontsize=13)

    norm   = plt.Normalize(vmin=0, vmax=max(curvs.max(), 1e-4))
    colors = cm.plasma(norm(curvs))
    for i in range(len(xs) - 1):
        ax.plot(xs[i:i+2], ys[i:i+2], color=colors[i], linewidth=3)

    # 스폰 포인트
    for idx, sp in enumerate(spawn_points):
        ax.plot(sp.location.x, sp.location.y, 'b^', markersize=8, zorder=4)
        ax.annotate(str(idx),
                    xy=(sp.location.x, sp.location.y),
                    xytext=(4, 4), textcoords='offset points',
                    fontsize=8, color='blue', fontweight='bold')

    # 시작/끝
    ax.plot(xs[0],  ys[0],  'go', markersize=12, label='시작', zorder=5)
    ax.plot(xs[-1], ys[-1], 'rs', markersize=10, label='끝',   zorder=5)

    sm = plt.cm.ScalarMappable(cmap='plasma', norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='|곡률| (1/m)')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_aspect('equal')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # ── 오른쪽: 곡률 프로파일 ────────────────────────────────────
    ax2 = axes[1]
    ax2.set_title('곡률 프로파일', fontsize=13)
    ax2.plot(ss, curvs, 'r-', linewidth=1.5)
    ax2.axhline(y=0.01, color='gray', linestyle='--', alpha=0.6, label='0.01 기준선')
    ax2.set_xlabel('호 길이 s (m)')
    ax2.set_ylabel('|곡률| (1/m)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  이미지 저장: {save_path}")
    plt.show()


def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(15.0)

    print("Track01 로딩 중...")
    world = client.load_world('Track01')
    time.sleep(2.0)

    world_map    = world.get_map()
    spawn_points = world_map.get_spawn_points()

    print("\n[1] Centerline 추출")
    centerline = extract_centerline(world_map, step=2.0)
    print(f"  추출된 웨이포인트: {len(centerline)}개")

    if len(centerline) < 10:
        print("❌ 추출 실패 — road_id 분포를 확인하세요")
        return

    centerline = compute_curvature(centerline)
    centerline = compute_arc_length(centerline)

    total_len = centerline[-1]['s']
    max_curv  = max(abs(wp['curvature']) for wp in centerline)
    print(f"  트랙 길이: {total_len:.1f} m  |  최대 곡률: {max_curv:.4f} 1/m")

    # 저장
    out_pkl = 'routes/track01_centerline.pkl'
    with open(out_pkl, 'wb') as f:
        pickle.dump({
            'raceline': centerline,
            'metadata': {
                'method':          'carla_centerline',
                'map':             'Track01',
                'waypoint_step':   2.0,
                'total_waypoints': len(centerline),
                'total_length_m':  total_len,
            }
        }, f)
    print(f"\n✅ pkl 저장: {out_pkl}")

    print("\n[2] 시각화")
    visualize(centerline, spawn_points)


if __name__ == '__main__':
    main()
