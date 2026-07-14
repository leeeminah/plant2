"""
Phase-1 입력 민감도 검증.

질문: CF 모델의 Phase-1(u_inter)이 route 곡률/속도에 따라
      acceleration·delta를 바꾸는가? 아니면 입력 무시 상수인가?

방법: 실제 데이터셋에서 '직선 샘플'과 '코너 샘플'을 분리해서
      각각 모델에 넣고 출력(u_inter, u_final)과 GT를 비교한다.
"""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, '/workspace/plant2/PlanT')

from dataset_race_ak import PlanTDataset, generate_batch
from lit_module_counterfactual import LitKIST_CF
from model_race_counterfactual import A_MAX, D_MAX
from torch.utils.data import DataLoader

import sys as _sys
CKPT = _sys.argv[1] if len(_sys.argv) > 1 else '/workspace/plant2/PlanT/checkpoints/epoch=017_0618_val_loss_all=4.6993.ckpt'
DS   = os.environ.get('DS', '/workspace/plant2/carla_garage/mpc_plant_dataset_track01_object_v2')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Loading: {CKPT}")
lit = LitKIST_CF.load_from_checkpoint(CKPT, map_location=device)
lit.eval().to(device)

cfg = lit.cfg
os.environ['DS'] = DS

val_ds = PlanTDataset(DS, cfg, shared_dict=None, split='val')
loader = DataLoader(val_ds, batch_size=256, shuffle=False,
                    collate_fn=generate_batch, num_workers=4)

# 여러 배치 모아서 GT δ 기준으로 직선/코너 분리
straight_samples = []   # |GT δ[0]| < 0.02
corner_samples   = []   # |GT δ[0]| > 0.10

ctrl_scale = torch.tensor([A_MAX, D_MAX], device=device)

with torch.no_grad():
    for bi, batch in enumerate(loader):
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        gt_ak = batch.get('mpc_controls')   # (B, T, 2) 물리 단위
        if gt_ak is None:
            continue

        u_inter, traj_inter, traj_final, u_final, weighted_pert, weights = lit.model(batch)
        # 물리 단위 변환
        u_inter_phys = u_inter.cpu().numpy()   # (B, T, 2) 이미 물리 단위 (정규화 제거됨)
        u_final_phys = u_final.cpu().numpy()
        gt = gt_ak.cpu().numpy()                              # (B, T, 2)
        speed = batch['input_ego_speed'].cpu().numpy()       # (B,)

        for i in range(gt.shape[0]):
            gt_d0 = abs(gt[i, 0, 1])   # 첫 스텝 GT delta
            rec = {
                'gt_a':    gt[i, 0, 0],
                'gt_d':    gt[i, 0, 1],
                'inter_a': u_inter_phys[i, 0, 0],
                'inter_d': u_inter_phys[i, 0, 1],
                'final_a': u_final_phys[i, 0, 0],
                'final_d': u_final_phys[i, 0, 1],
                'speed':   speed[i],
            }
            if gt_d0 < 0.02 and len(straight_samples) < 200:
                straight_samples.append(rec)
            elif gt_d0 > 0.10 and len(corner_samples) < 200:
                corner_samples.append(rec)

        if len(straight_samples) >= 200 and len(corner_samples) >= 200:
            break
        if bi > 30:
            break

def summarize(name, samples):
    if not samples:
        print(f"\n[{name}] 샘플 없음")
        return
    arr = {k: np.array([s[k] for s in samples]) for k in samples[0]}
    print(f"\n[{name}]  n={len(samples)}")
    print(f"  GT     — a: {arr['gt_a'].mean():6.3f}±{arr['gt_a'].std():.3f}   "
          f"δ: {arr['gt_d'].mean():7.4f}±{arr['gt_d'].std():.4f}")
    print(f"  inter  — a: {arr['inter_a'].mean():6.3f}±{arr['inter_a'].std():.3f}   "
          f"δ: {arr['inter_d'].mean():7.4f}±{arr['inter_d'].std():.4f}")
    print(f"  final  — a: {arr['final_a'].mean():6.3f}±{arr['final_a'].std():.3f}   "
          f"δ: {arr['final_d'].mean():7.4f}±{arr['final_d'].std():.4f}")
    print(f"  speed  — {arr['speed'].mean():.1f}±{arr['speed'].std():.1f} m/s")
    return arr

s_arr = summarize("직선 (|GT δ|<0.02)", straight_samples)
c_arr = summarize("코너 (|GT δ|>0.10)", corner_samples)

# 코너에서 GT δ와 모델 δ의 부호/상관 — 같은 방향으로 꺾는가?
if c_arr is not None:
    gt_d   = c_arr['gt_d']
    in_d   = c_arr['inter_d']
    fin_d  = c_arr['final_d']
    corr_inter = np.corrcoef(gt_d, in_d)[0, 1]
    corr_final = np.corrcoef(gt_d, fin_d)[0, 1]
    sign_match = (np.sign(gt_d) == np.sign(in_d)).mean()
    ratio = (np.abs(in_d).mean() / np.abs(gt_d).mean())
    print("\n[코너 방향성 분석]")
    print(f"  corr(GT δ, inter δ): {corr_inter:.3f}   (1=완벽, 0=무관)")
    print(f"  corr(GT δ, final δ): {corr_final:.3f}")
    print(f"  부호 일치율(좌/우 방향): {sign_match*100:.0f}%")
    print(f"  조향 크기 비율 |inter|/|GT|: {ratio*100:.0f}%   (100%=GT만큼, <100=부족)")

print("\n" + "="*60)
print("핵심 판정")
print("="*60)
if s_arr is not None and c_arr is not None:
    # 직선 vs 코너에서 모델 출력이 달라지는가?
    d_inter_diff = abs(c_arr['inter_d'].mean() - s_arr['inter_d'].mean())
    a_inter_diff = abs(c_arr['inter_a'].mean() - s_arr['inter_a'].mean())
    gt_d_diff    = abs(c_arr['gt_d'].mean() - s_arr['gt_d'].mean())
    gt_a_diff    = abs(c_arr['gt_a'].mean() - s_arr['gt_a'].mean())

    print(f"\nδ 변화량 (코너−직선):")
    print(f"   GT:    {gt_d_diff:.4f} rad")
    print(f"   inter: {d_inter_diff:.4f} rad   ({100*d_inter_diff/max(gt_d_diff,1e-6):.0f}% of GT)")
    print(f"\na 변화량 (코너−직선):")
    print(f"   GT:    {gt_a_diff:.4f} m/s²")
    print(f"   inter: {a_inter_diff:.4f} m/s²   ({100*a_inter_diff/max(gt_a_diff,1e-6):.0f}% of GT)")

    print(f"\n판정:")
    if d_inter_diff < 0.02:
        print(f"  ❌ Phase-1이 코너/직선 구분 못 함 (δ 변화 거의 없음) → 입력 무시 의심")
    elif d_inter_diff > 0.5 * gt_d_diff:
        print(f"  ✅ Phase-1이 코너에서 조향함 (GT의 {100*d_inter_diff/max(gt_d_diff,1e-6):.0f}%)")
    else:
        print(f"  ⚠️  Phase-1이 조향하나 부족함 (GT의 {100*d_inter_diff/max(gt_d_diff,1e-6):.0f}%)")
