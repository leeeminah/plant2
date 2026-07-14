#!/usr/bin/env python
"""
[B-CE] Phase-2 = counterfactual offset selector 학습.
  offset 후보 K개(각자 consequence=clearance) → transformer 선택 → WeightedCE.
  consequence cost는 안 씀(안전). use_consequence 토글로 [A] ablation.

precompute는 offset_precompute.py(npc_cross 포함)로 다시 뽑아야 함:
  DS=...object_v2 python offset_precompute.py --ckpt <h0cross> --split {train,val} --out feats_{split}.pt
학습:
  python offset_cf_train.py --train feats_train.pt --val feats_val.pt \
      --out checkpoints/offset_cf.pt --dist 45 --epochs 80
  (--no_consequence 면 [A] ablation: 후보가 offset값만 앎)
"""
import argparse, os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from offset_head_lib import OffsetCFSelector, N_CLASSES, offset_to_class
from offset_train import horizon_target, commit_label   # 라벨 로직 재사용


def load_raw(path):
    d = torch.load(path)
    # npc_cross 없는 옛 캐시 방어 (0으로)
    cross = d.get('npc_cross', torch.zeros_like(d['offset']))
    return d['feat'], d['offset'], d['npc_dist'], cross


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dist', type=float, default=45.0)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--bs', type=int, default=1024)
    ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--no_horizon', action='store_true')
    ap.add_argument('--commit', action='store_true')
    ap.add_argument('--commit_thresh', type=float, default=0.75)
    ap.add_argument('--no_consequence', action='store_true',
                    help='후보가 offset값만 앎 ([A] ablation, clearance 안 봄)')
    ap.add_argument('--no_sampler', action='store_true')
    args = ap.parse_args()
    dev = 'cuda'

    Ftr, Otr, Dtr, Ctr = load_raw(args.train)
    Fva, Ova, Dva, Cva = load_raw(args.val)
    if not args.no_horizon:
        Otr = horizon_target(Otr, Dtr)
        Ova = horizon_target(Ova, Dva)
        print("[HORIZON] 접근 구간 forward-max offset 라벨")
    ktr, kva = Dtr < args.dist, Dva < args.dist
    Ftr, Otr, Dtr, Ctr = Ftr[ktr], Otr[ktr], Dtr[ktr], Ctr[ktr]
    Fva, Ova, Dva, Cva = Fva[kva], Ova[kva], Dva[kva], Cva[kva]

    if args.commit:
        ytr, yva = commit_label(Otr, args.commit_thresh), commit_label(Ova, args.commit_thresh)
    else:
        ytr, yva = offset_to_class(Otr), offset_to_class(Ova)
    print(f"train {len(Ftr)}  val {len(Fva)}  feat {Ftr.shape[1]}  "
          f"consequence={'OFF([A])' if args.no_consequence else 'ON([B])'}")

    binc = torch.bincount(ytr, minlength=N_CLASSES).float()
    print("train class 분포 [-3..+3m]:", binc.long().tolist())

    tr = TensorDataset(Ftr, Ctr, Dtr, ytr)
    if not args.no_sampler:
        sw = (1.0 / (binc + 1))[ytr]
        loader = DataLoader(tr, batch_size=args.bs,
                            sampler=WeightedRandomSampler(sw, len(ytr), replacement=True))
    else:
        loader = DataLoader(tr, batch_size=args.bs, shuffle=True)
    lossf = nn.CrossEntropyLoss()

    model = OffsetCFSelector(n_embd=Ftr.shape[1],
                             use_consequence=not args.no_consequence).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    Fva_d, Cva_d, Dva_d, yva_d = Fva.to(dev), Cva.to(dev), Dva.to(dev), yva.to(dev)
    best_bal, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        for fb, cb, db, yb in loader:
            fb, cb, db, yb = fb.to(dev), cb.to(dev), db.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossf(model(fb, cb, db), yb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pred = model(Fva_d, Cva_d, Dva_d).argmax(1)
            acc = (pred == yva_d).float().mean().item()
            acc1 = (pred - yva_d).abs().le(1).float().mean().item()
            recalls = [(pred[yva_d == c] == c).float().mean().item()
                       for c in range(N_CLASSES) if (yva_d == c).any()]
            bal = sum(recalls) / len(recalls)
        if bal > best_bal:
            best_bal = bal
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == args.epochs - 1:
            pd = torch.bincount(pred, minlength=N_CLASSES).tolist()
            print(f"ep {ep:3d} | loss {loss.item():.3f} | acc {acc:.3f} acc±1 {acc1:.3f} "
                  f"bal {bal:.3f} | pred {pd}", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Fva_d, Cva_d, Dva_d).argmax(1).cpu()
    print("\n혼동행렬 (행=GT, 열=pred) [-3..+3m]:")
    cm = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long)
    for g, p in zip(yva, pred):
        cm[g, p] += 1
    for i, row in enumerate(cm.tolist()):
        print(f"  GT {i-3:+d}m: {str(row):28s} recall {row[i]/max(1,sum(row)):.2f}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save({'state_dict': best_state, 'feat_dim': Ftr.shape[1],
                'use_consequence': not args.no_consequence, 'best_bal_acc': best_bal}, args.out)
    print(f"\n저장 → {args.out}  (best balanced-acc {best_bal:.3f})")


if __name__ == '__main__':
    main()
