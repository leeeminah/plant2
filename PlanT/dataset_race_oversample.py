"""hard-corner oversample 데이터셋 — region 0/1/2 s구간 프레임을 OVERSAMPLE_MULT배 복제.
   (기존 dataset_race.PlanTDataset 무수정 상속. 합성 아님 = 실제 NMPC 프레임 복제/가중)
   - train만 oversample (val은 자연분포 유지 → val_loss 공정)
   - 각 샘플의 s(위치)를 1회 계산·캐시(_ovs_s_{split}_{n}.npy), 이후 빠름
   - env OVERSAMPLE_MULT (기본 2), 대상 s구간 = region 0/1/2 save_s

사용: lit_train_oversample.py 가 이 클래스를 PlanTDataset로 import."""
import os, gzip, json, pickle
import numpy as np
from dataset_race import PlanTDataset, generate_batch  # noqa: F401

RACELINE = '/workspace/plant2/carla_garage/routes/track01_centerline_mincurv_0814.pkl'
# expert 마찰한계 binding 6코너 (곡률기반 진입-정점-탈출, 브레이킹60/탈출40 여유) — s [m]
# C1 헤어핀복합 / C2 좌상 / C3 우측 / C4 위반이동지점 / C5 중앙 / C6 좌하복합(신규)
RANGES = [(186.0, 482.0), (1199.0, 1299.0), (1649.0, 1749.0),
          (1879.0, 1979.0), (2311.0, 2411.0), (2529.0, 2757.0)]


class PlanTDatasetOversample(PlanTDataset):
    def __init__(self, root, cfg, shared_dict=None, split='train'):
        super().__init__(root, cfg, shared_dict=shared_dict, split=split)
        self._root = root.rstrip('/')
        mult = int(os.environ.get('OVERSAMPLE_MULT', '2'))
        if split != 'train' or mult <= 1:
            self._idx_map = np.arange(len(self.measurements))   # val/비활성 = 그대로
            return
        s = self._sample_s()
        in_t = np.zeros(len(s), bool)
        for lo, hi in RANGES:
            in_t |= (s >= lo) & (s <= hi)
        idx = []
        for i in range(len(self.measurements)):
            idx.extend([i] * (mult if in_t[i] else 1))
        self._idx_map = np.array(idx, dtype=np.int64)
        print(f'  [oversample] split={split} mult={mult} | target {int(in_t.sum())}/{len(s)} 샘플 '
              f'→ len {len(self.measurements)} → {len(self._idx_map)} (target 비중 '
              f'{100*int(in_t.sum())/len(s):.1f}% → {100*mult*int(in_t.sum())/len(self._idx_map):.1f}%)')

    def _sample_s(self):
        """각 샘플 대표 프레임 위치 → 최근접 raceline s. 캐시."""
        n = len(self.measurements)
        cache = os.path.join(self._root, f'_ovs_s_{self.split}_{n}.npy')
        if os.path.exists(cache):
            arr = np.load(cache)
            if len(arr) == n:
                return arr
        from scipy.spatial import cKDTree
        rl = pickle.load(open(RACELINE, 'rb'))['raceline']
        rxy = np.array([[w['x'], w['y']] for w in rl])
        rs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])
        tree = cKDTree(rxy)
        print(f'  [oversample] s 계산 중 ({n} 샘플, 최초 1회)...')
        pos = np.full((n, 2), np.nan)
        for i in range(n):
            p = self.measurements[i][0]
            if isinstance(p, bytes):
                p = p.decode()
            try:
                m = json.load(gzip.open(p))
                pos[i] = m['pos_global'][:2]
            except Exception:
                pass
        ok = ~np.isnan(pos[:, 0])
        s = np.zeros(n)
        s[ok] = rs[tree.query(pos[ok])[1]]
        try:
            np.save(cache, s)
        except Exception:
            pass
        return s

    def __len__(self):
        return len(self._idx_map)

    def __getitem__(self, j):
        return super().__getitem__(int(self._idx_map[j]))
