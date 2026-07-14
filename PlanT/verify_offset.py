"""학습된 CF 모델이 NPC 정면 프레임에서 회피 cross-track offset을 재현하나 측정.
사용: python verify_offset.py <ckpt>"""
import os, sys, torch, numpy as np
os.environ.setdefault('DS','/workspace/plant2/carla_garage/mpc_plant_dataset_track01_object_v2')
from lit_module_counterfactual import LitKIST_CF
from dataset_race_ak import PlanTDataset, generate_batch

CK = sys.argv[1]
lit = LitKIST_CF.load_from_checkpoint(CK, map_location='cuda').eval().cuda()
ds = PlanTDataset(os.environ['DS'], lit.cfg, shared_dict=None, split='val')
print(f"ckpt: {os.path.basename(CK)}  use_crosstrack={lit.use_crosstrack}\n")

def cross_off(traj, route):
    # raceline 접선 기준 cross-track 최대 |거리|
    L=min(traj.shape[1], route.shape[1]); t=traj[0,:L]; r=route[0,:L]
    d=r[1:]-r[:-1]; d=torch.cat([d,d[-1:]],0); tang=d/(d.norm(-1,keepdim=True)+1e-6)
    nrm=torch.stack([-tang[:,1],tang[:,0]],-1)
    return ((t-r)*nrm).sum(-1).abs().max().item()

p_npc,g_npc,p_no,g_no=[],[],[],[]
for i in range(min(len(ds),25000)):
    s=ds[i]
    cars=[o for o in s.get('input',[]) if len(o)>=3 and o[0]==1.0 and 0<o[1]<15 and abs(o[2])<2]
    b=generate_batch([s]); b={k:(v.cuda() if torch.is_tensor(v) else v) for k,v in b.items()}
    with torch.no_grad():
        _,_,traj_final,_,_,_ = lit(b)
    gt = b.get('waypoints', b.get('mpc_trajectory'))
    po=cross_off(traj_final, b['route']); go=cross_off(gt.float(), b['route'])
    if cars: p_npc.append(po); g_npc.append(go)
    elif not [o for o in s.get('input',[]) if len(o)>=3 and o[0]==1.0]: p_no.append(po); g_no.append(go)
    if len(p_npc)>=200: break

import numpy as np
print(f"정면막힘 NPC (n={len(p_npc)}):  모델 offset 평균 {np.mean(p_npc):.2f}m   GT offset 평균 {np.mean(g_npc):.2f}m")
print(f"   → 재현율 = {np.mean(p_npc)/max(np.mean(g_npc),1e-6)*100:.0f}%  (100%면 GT만큼 회피, 0%면 안함)")
print(f"NPC 없음 (n={len(p_no)}):       모델 offset 평균 {np.mean(p_no):.2f}m   GT offset 평균 {np.mean(g_no):.2f}m")
print(f"\n→ NPC프레임 모델 offset이 GT(~2-3m)에 가까우면 = cross-track으로 회피 학습 성공")
