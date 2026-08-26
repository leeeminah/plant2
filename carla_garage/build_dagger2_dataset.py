"""물리 oversample 데이터셋 mpc_dataset_dagger2 생성. (기존 파일 무수정)
   - 원본 routes = 상대 symlink (원본 그대로 1x)
   - binding 6코너 구간을 (MULT-1)회 추가 route로 복제 (프레임=하드링크, 디스크≈0)
   - 코너 window-start를 보존하려 앞 LEAD=5 / 뒤 window(46) 여유 포함 복사
   결과: DS=mpc_dataset_dagger2 로 스톡 트레이너에 그대로 사용.
사용: python build_dagger2_dataset.py            # 전체 생성
      DRY=1 python build_dagger2_dataset.py      # 앞 3route만 검증출력
"""
import os, gzip, json, shutil, pickle
import numpy as np
from scipy.spatial import cKDTree

BASE = '/workspace/plant2/carla_garage'
SRC = f'{BASE}/mpc_frenet_dataset_diverse_dagger'
DST = f'{BASE}/mpc_dataset_dagger2'
RACELINE = f'{BASE}/routes/track01_centerline_mincurv_0814.pkl'
RANGES = [(186.0, 482.0), (1199.0, 1299.0), (1649.0, 1749.0),
          (1879.0, 1979.0), (2311.0, 2411.0), (2529.0, 2757.0)]
MULT = int(os.environ.get('OVERSAMPLE_MULT', '2'))
LEAD, WINDOW = 5, 46          # 앞 여유 / 샘플 window 길이(seq6+wps20*2)
TAIL = WINDOW + 2             # 뒤 horizon 여유
SUB = ['boxes', 'measurements', 'mpc_gt']
DRY = os.environ.get('DRY') == '1'

rl = pickle.load(open(RACELINE, 'rb'))['raceline']
rxy = np.array([[w['x'], w['y']] for w in rl])
rs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])
tree = cKDTree(rxy)


def frame_s(route):
    """route 각 프레임 → 최근접 raceline s."""
    md = sorted(os.listdir(f'{route}/measurements'))
    s = np.full(len(md), -1.0)
    for k, fn in enumerate(md):
        try:
            m = json.load(gzip.open(f'{route}/measurements/{fn}'))
            p = m.get('pos_global') or m.get('ego_matrix')
            if p:
                s[k] = rs[tree.query(p[:2])[1]]
        except Exception:
            pass
    return s, md


def runs_in_corner(s):
    """binding s범위에 든 프레임의 연속 run [a,b] 목록."""
    inc = np.zeros(len(s), bool)
    for lo, hi in RANGES:
        inc |= (s >= lo) & (s <= hi)
    runs, i = [], 0
    while i < len(inc):
        if inc[i]:
            j = i
            while j + 1 < len(inc) and inc[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def link_seg(route, md, a, b, dst_route):
    """원본 프레임 [a,b] → dst_route에 0000..로 하드링크(실패시 copy)."""
    for sub in SUB:
        os.makedirs(f'{dst_route}/{sub}', exist_ok=True)
    for new_i, src_i in enumerate(range(a, b + 1)):
        fn = md[src_i]                      # 원본 파일명
        new = f'{new_i:04d}.json.gz'
        for sub in SUB:
            sp = f'{route}/{sub}/{fn}'
            dp = f'{dst_route}/{sub}/{new}'
            if not os.path.exists(sp):
                continue
            try:
                os.link(sp, dp)
            except OSError:
                shutil.copy(sp, dp)


def main():
    if not DRY:
        if os.path.exists(DST):
            shutil.rmtree(DST)
        os.makedirs(DST)
    routes = sorted([d for d in os.listdir(SRC) if d.startswith('route_')])
    if DRY:
        routes = routes[:3]
    n_extra, n_extra_frames, n_corner_starts, tot_frames = 0, 0, 0, 0
    for ri, rname in enumerate(routes):
        route = f'{SRC}/{rname}'
        # 1) 원본 symlink (상대경로)
        if not DRY:
            os.symlink(f'../{os.path.basename(SRC)}/{rname}', f'{DST}/{rname}')
        # 2) 코너 run 복제
        s, md = frame_s(route)
        N = len(md); tot_frames += N
        runs = runs_in_corner(s)
        for run_i, (a, b) in enumerate(runs):
            seg_a = max(0, a - LEAD)
            seg_b = min(N - 1, b + TAIL)
            n_corner_starts += (b - a + 1)
            for c in range(MULT - 1):
                n_extra += 1
                n_extra_frames += (seg_b - seg_a + 1)
                if not DRY:
                    link_seg(route, md, seg_a, seg_b, f'{DST}/ov_{ri:04d}_{run_i:02d}_{c}')
        if DRY:
            print(f'  {rname}: N={N}, runs={len(runs)} {[(a,b) for a,b in runs]}')
    orig_starts = max(0, tot_frames - len(routes) * (WINDOW + 2))  # 대략적 원본 window-start 수
    print(f'\n원본 routes {len(routes)} (symlink) + 추가 코너 routes {n_extra}')
    print(f'추가 프레임(하드링크) {n_extra_frames:,} | 코너 window-start {n_corner_starts:,} x(MULT-1={MULT-1})')
    print(f'예상 코너 샘플 비중: 원본에도 코너 {n_corner_starts:,}개 있고 +{n_corner_starts*(MULT-1):,} 추가 '
          f'→ 코너샘플 {MULT}x')
    print(f"DST = {DST}")
    if DRY:
        print('\n[DRY] 실제 생성 안함. 정상이면 DRY 빼고 재실행.')


if __name__ == '__main__':
    main()
