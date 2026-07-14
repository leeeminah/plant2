#!/usr/bin/env python
"""
NPC 미래궤적 예측 학습 (자립형) — state(pos,vel) + route → 미래 15점, GRU, L2.
  A의 핵심 학습(예측) 검증용. BERT 통합/ cost선택은 다음 단계.
  python npc_pred_train.py --smoke   # 빠른 검증
  python npc_pred_train.py           # 전체 학습
"""
import os, glob, gzip, json, argparse, numpy as np, torch, torch.nn as nn
from npc_future import scenario_frames, STRIDE, K

DS = '/workspace/plant2/carla_garage/mpc_plant_dataset_track01_object_tesla_v3'
CACHE = '/workspace/plant2/PlanT/npc_pred_cache.npz'
NROUTE = 15


def _load(p):
    with gzip.open(p, 'rt') as f:
        return json.load(f)


def sample_for_frame(fs, ms, i, x_max=50.0, y_max=8.0):
    """(state(4), route(NROUTE,2), future(K,2), valid(K)) or None."""
    b = _load(fs[i])
    cars = [bx for bx in b if bx.get('class') == 'car'
            and 0 < bx['position'][0] < x_max and abs(bx['position'][1]) < y_max]
    if not cars:
        return None
    car = min(cars, key=lambda bx: bx['position'][0])
    nid = car['id']
    m = _load(ms[i]); ego = np.array(m['ego_matrix']); inv_ego = np.linalg.inv(ego)
    # NPC state: pos + vel(=speed * forward축) in ego-frame
    T = inv_ego @ np.array(car['matrix'])
    pos = T[:2, 3].astype(np.float32); fwd = T[:2, 0]; fwd /= (np.linalg.norm(fwd) + 1e-6)
    vel = (car['speed'] * fwd).astype(np.float32)
    state = np.concatenate([pos, vel]).astype(np.float32)  # (4,)
    # route → ego-frame (앞 NROUTE점)
    rg = np.array(m['route'], dtype=np.float32)[:NROUTE]
    if len(rg) < NROUTE:
        rg = np.vstack([rg, np.repeat(rg[-1:], NROUTE - len(rg), 0)])
    rh = np.concatenate([rg, np.zeros((NROUTE, 1)), np.ones((NROUTE, 1))], 1)  # (N,4)
    route = (inv_ego @ rh.T).T[:, :2].astype(np.float32)   # (NROUTE,2)
    # future
    fut = np.zeros((K, 2), np.float32); valid = np.zeros(K, np.float32); last = pos
    for j in range(K):
        i2 = i + STRIDE * (j + 1)
        if i2 >= len(fs): fut[j] = last; continue
        mt = [bx for bx in _load(fs[i2]) if bx.get('id') == nid and bx.get('class') == 'car']
        if not mt: fut[j] = last; continue
        p = (inv_ego @ np.array(mt[0]['matrix']))[:2, 3]
        fut[j] = p; valid[j] = 1.0; last = p
    return state, route, fut, valid


def build_cache():
    scs = sorted(glob.glob(DS + '/*/'))
    S, R, F, V = [], [], [], []
    for si, sc in enumerate(scs):
        fs, ms = scenario_frames(sc)
        for i in range(0, len(fs) - STRIDE * K, 3):
            r = sample_for_frame(fs, ms, i)
            if r is None or r[3].sum() < K * 0.8:   # 미래 80%+ valid
                continue
            S.append(r[0]); R.append(r[1]); F.append(r[2]); V.append(r[3])
        if si % 10 == 0:
            print(f'  scenario {si}/{len(scs)}  samples={len(S)}')
    S, R, F, V = map(lambda x: np.array(x, np.float32), (S, R, F, V))
    np.savez(CACHE, state=S, route=R, future=F, valid=V)
    print(f'cache saved: {len(S)} samples → {CACHE}')
    return S, R, F, V


class NPCPredictor(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.route_gru = nn.GRU(2, h, batch_first=True)
        self.state_mlp = nn.Sequential(nn.Linear(4, h), nn.ReLU(), nn.Linear(h, h))
        self.dec = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, K * 2))

    def forward(self, state, route):
        _, hn = self.route_gru(route)
        z = torch.cat([hn[-1], self.state_mlp(state)], -1)
        return self.dec(z).view(-1, K, 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--epochs', type=int, default=100); args = ap.parse_args()

    if os.path.exists(CACHE):
        d = np.load(CACHE); S, R, F, V = d['state'], d['route'], d['future'], d['valid']
        print(f'cache 로드: {len(S)} samples')
    else:
        print('cache 생성 중...'); S, R, F, V = build_cache()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    n = len(S); idx = np.random.RandomState(0).permutation(n); ntr = int(n * 0.85)
    tr, va = idx[:ntr], idx[ntr:]
    to = lambda a, m: torch.tensor(a[m]).to(dev)
    Str, Rtr, Ftr, Vtr = to(S, tr), to(R, tr), to(F, tr), to(V, tr)
    Sva, Rva, Fva, Vva = to(S, va), to(R, va), to(F, va), to(V, va)
    model = NPCPredictor().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    ep = 3 if args.smoke else args.epochs; bs = 256

    def l2(pred, fut, val):
        return (((pred - fut) ** 2).sum(-1) * val).sum() / (val.sum() + 1e-6)

    for e in range(ep):
        model.train(); perm = torch.randperm(len(tr), device=dev)
        for b in range(0, len(tr), bs):
            bi = perm[b:b + bs]
            pred = model(Str[bi], Rtr[bi]); loss = l2(pred, Ftr[bi], Vtr[bi])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = l2(model(Sva, Rva), Fva, Vva).item()
            # baseline: 등속(현재 vel로 외삽) 대비
            t = torch.arange(1, K + 1, device=dev).float()[None, :, None] * 0.1
            cv = Sva[:, None, :2] + Sva[:, None, 2:] * t
            bl = l2(cv, Fva, Vva).item()
        print(f'epoch {e:3d}  train_L2={loss.item():.3f}  val_L2={vl:.3f}  (등속baseline={bl:.3f})')
    torch.save(model.state_dict(), '/workspace/plant2/PlanT/checkpoints/npc_pred.pt')
    print('saved → checkpoints/npc_pred.pt')


if __name__ == '__main__':
    main()
