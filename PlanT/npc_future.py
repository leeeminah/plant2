#!/usr/bin/env python
"""
NPC 미래궤적 추출 — 각 프레임의 최근접 정면 NPC를, ★현 ego-frame★ 기준 미래 K스텝으로.
  transform: NPC_in_ego(t)(t') = inv(ego_matrix_t) @ box_matrix_npc(t')   (검증됨)
  dt_data=0.05s(20Hz) → stride=2 로 0.1s간격 K=15점 (=후보 horizon 1.5s 일치)
"""
import gzip, json, glob, numpy as np

STRIDE = 2      # 0.05s*2 = 0.1s 간격
K = 15          # 15점 = 1.5s


def _load(p):
    with gzip.open(p, 'rt') as f:
        return json.load(f)


def scenario_frames(sc_dir):
    fs = sorted(glob.glob(sc_dir + '/boxes/*.json.gz'), key=lambda p: int(p.split('/')[-1][:4]))
    ms = sorted(glob.glob(sc_dir + '/measurements/*.json.gz'), key=lambda p: int(p.split('/')[-1][:4]))
    return fs, ms


def npc_future_for_frame(fs, ms, i, x_max=50.0, y_max=8.0):
    """프레임 i의 최근접 정면 NPC 미래궤적 (K,2) ego(i)-frame + valid mask (K,).
       NPC 없거나 미래 프레임 부족하면 None."""
    b = _load(fs[i])
    cars = [bx for bx in b if bx.get('class') == 'car'
            and 0 < bx['position'][0] < x_max and abs(bx['position'][1]) < y_max]
    if not cars:
        return None
    car = min(cars, key=lambda bx: bx['position'][0])   # 가장 가까운 정면
    nid = car['id']
    ego_i = np.array(_load(ms[i])['ego_matrix'])
    inv_ego = np.linalg.inv(ego_i)

    fut = np.zeros((K, 2), dtype=np.float32)
    valid = np.zeros(K, dtype=np.float32)
    last = np.array(car['position'][:2], dtype=np.float32)
    for j in range(K):
        i2 = i + STRIDE * (j + 1)
        if i2 >= len(fs):
            fut[j] = last; continue
        b2 = _load(fs[i2])
        match = [bx for bx in b2 if bx.get('id') == nid and bx.get('class') == 'car']
        if not match:
            fut[j] = last; continue
        bm = np.array(match[0]['matrix'])
        p = (inv_ego @ bm)[:2, 3]          # ★현 ego-frame 기준 미래 위치★
        fut[j] = p; valid[j] = 1.0; last = p
    return fut, valid, car['position'][:2]


if __name__ == '__main__':
    # ── 검증: 미래가 매끄럽고 현재위치서 이어지나 ──
    scs = sorted(glob.glob('/workspace/plant2/carla_garage/mpc_plant_dataset_track01_object_tesla_v3/*/'))
    sc = scs[0]
    fs, ms = scenario_frames(sc)
    got = 0
    for i in range(0, len(fs), 7):
        r = npc_future_for_frame(fs, ms, i)
        if r is None:
            continue
        fut, valid, cur = r
        if valid.sum() < K:
            continue
        got += 1
        if got <= 3:
            print(f'f{i}: 현재 NPC=({cur[0]:.1f},{cur[1]:+.2f})  미래 5점:',
                  '  '.join(f'({fut[k,0]:.1f},{fut[k,1]:+.2f})' for k in range(0, K, 3)))
        if got >= 3:
            break
    print(f'\n검증: 미래가 현재서 이어지고(x 증가/감소 연속) 매끄러우면 OK. valid=K인 프레임 {got}개 확인')
