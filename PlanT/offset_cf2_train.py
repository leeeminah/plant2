#!/usr/bin/env python
"""
[ii / B-CE] Phase-2 = ★h0cross 상위 4층 재사용★ offset selector 학습.
  [ctrl 토큰(15) + offset 후보 K개(consequence)] → 상위4층 → 후보 score → WeightedCE.
  상위층은 backbone에서 복사 초기화(사전학습 활용). Phase-1(하위층+control)은 안 씀(frozen).

precompute는 'feat_tokens' 포함본 필요 (offset_precompute.py 최신).
사용:
  python offset_cf2_train.py --ckpt <h0cross> --train feats_train.pt --val feats_val.pt \
      --out checkpoints/offset_cf2.pt --dist 45 --epochs 60
  (--no_consequence 면 ablation)
"""
import argparse, os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from lit_module_counterfactual import LitKIST_CF
from offset_head_lib import OffsetCFSelectorV2, N_CLASSES, offset_to_class
from offset_train import horizon_target, commit_label


def load_raw(path):
    d = torch.load(path)
    assert 'feat_tokens' in d, "precompute를 최신(offset_precompute.py)으로 다시 — feat_tokens 없음"
    cross = d.get('npc_cross', torch.zeros_like(d['offset']))
    return d['feat_tokens'], d['offset'], d['npc_dist'], cross


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='h0cross — 상위4층 복사 초기화용')
    ap.add_argument('--train', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dist', type=float, default=45.0)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--lr', type=float, default=3e-4)      # 상위층 큰 모델 → lr 낮게
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--wd', type=float, default=5e-2)      # 과적합 방어 강하게
    ap.add_argument('--no_horizon', action='store_true')
    ap.add_argument('--commit', action='store_true')
    ap.add_argument('--commit_thresh', type=float, default=0.75)
    ap.add_argument('--no_consequence', action='store_true')
    ap.add_argument('--no_sampler', action='store_true')
    args = ap.parse_args()
    dev = 'cuda'

    Ttr, Otr, Dtr, Ctr = load_raw(args.train)
    Tva, Ova, Dva, Cva = load_raw(args.val)
    if not args.no_horizon:
        Otr, Ova = horizon_target(Otr, Dtr), horizon_target(Ova, Dva)
        print("[HORIZON] 접근 구간 forward-max offset 라벨")
    ktr, kva = Dtr < args.dist, Dva < args.dist
    Ttr, Otr, Dtr, Ctr = Ttr[ktr], Otr[ktr], Dtr[ktr], Ctr[ktr]
    Tva, Ova, Dva, Cva = Tva[kva], Ova[kva], Dva[kva], Cva[kva]
    ytr = commit_label(Otr, args.commit_thresh) if args.commit else offset_to_class(Otr)
    yva = commit_label(Ova, args.commit_thresh) if args.commit else offset_to_class(Ova)
    print(f"train {len(Ttr)}  val {len(Tva)}  tokens {tuple(Ttr.shape[1:])}  "
          f"consequence={'OFF' if args.no_consequence else 'ON'}")

    binc = torch.bincount(ytr, minlength=N_CLASSES).float()
    print("train class 분포 [-3..+3m]:", binc.long().tolist())

    tr = TensorDataset(Ttr, Ctr, Dtr, ytr)
    if not args.no_sampler:
        sw = (1.0 / (binc + 1))[ytr]
        loader = DataLoader(tr, batch_size=args.bs,
                            sampler=WeightedRandomSampler(sw, len(ytr), replacement=True))
    else:
        loader = DataLoader(tr, batch_size=args.bs, shuffle=True)
    lossf = nn.CrossEntropyLoss()

    # backbone 로드 → 상위4층 복사 초기화
    lit = LitKIST_CF.load_from_checkpoint(args.ckpt, map_location=dev).eval()
    model = OffsetCFSelectorV2(lit.model, use_consequence=not args.no_consequence).to(dev)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"학습 파라미터: {n_train/1e6:.1f}M (상위4층+후보+score)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    Tva_d, Cva_d, Dva_d, yva_d = Tva.to(dev), Cva.to(dev), Dva.to(dev), yva.to(dev)
    best_bal, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        for tb, cb, db, yb in loader:
            tb, cb, db, yb = tb.to(dev), cb.to(dev), db.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossf(model(tb, cb, db), yb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pred = model(Tva_d, Cva_d, Dva_d).argmax(1)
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
        pred = model(Tva_d, Cva_d, Dva_d).argmax(1).cpu()
    print("\n혼동행렬 (행=GT, 열=pred) [-3..+3m]:")
    cm = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long)
    for g, p in zip(yva, pred):
        cm[g, p] += 1
    for i, row in enumerate(cm.tolist()):
        print(f"  GT {i-3:+d}m: {str(row):28s} recall {row[i]/max(1,sum(row)):.2f}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save({'state_dict': best_state, 'use_consequence': not args.no_consequence,
                'best_bal_acc': best_bal}, args.out)
    print(f"\n저장 → {args.out}  (best balanced-acc {best_bal:.3f})")


if __name__ == '__main__':
    main()
