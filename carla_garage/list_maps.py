#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""사용 가능한 CARLA 맵 목록 + 현재 로드된 맵 + spawn point 개수 확인."""

import argparse
import carla


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=3000)
    args = ap.parse_args()

    client = carla.Client('localhost', args.port)
    client.set_timeout(120.0)

    # 서버에 등록된 모든 맵
    maps = client.get_available_maps()
    print("=" * 60)
    print(f"Available maps ({len(maps)}):")
    for m in sorted(maps):
        print(f"  {m}")

    # 현재 로드된 맵 + spawn point 수
    world = client.get_world()
    cur = world.get_map()
    spawn_points = cur.get_spawn_points()
    print("=" * 60)
    print(f"Current map : {cur.name}")
    print(f"Spawn points: {len(spawn_points)}")
    print("=" * 60)


if __name__ == '__main__':
    main()
