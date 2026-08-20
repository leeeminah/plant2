"""DAgger route 필터: 트랙이탈·ay위반·friction ellipse위반·infeasible 중 하나라도 있으면 route 통째 drop.
   - 트랙이탈 = 4-corner box (e1 ± (hl·|sin e2| + hw·|cos e2|)) 가 벽 밖
   - ay위반  = kinematic ay = |v²·tan(δ)/L| > ay_max
   - ellipse = (a/ax_fric)² + (ay/ay_max)² > 1  (마찰원, NMPC와 동일)
   - infeasible = solve 실패 프레임
   (옵션: 언덕 z변화 --max_dz, 최소이동 --min_travel)
   사용: python filter_dagger_routes.py <dataset> [--max_dz 999] [--delete]
"""
import gzip, json, glob, os, shutil, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('data')
ap.add_argument('--ay_max', type=float, default=20.6)
ap.add_argument('--ax_fric', type=float, default=20.6, help='마찰원 종방향 반경')
ap.add_argument('--tol_ellipse', type=float, default=0.05)
ap.add_argument('--wheelbase', type=float, default=2.6324)
ap.add_argument('--half_length', type=float, default=2.2675, help='차체 반장 (4-corner 트랙이탈)')
ap.add_argument('--half_width', type=float, default=1.0309, help='차체 반폭')
ap.add_argument('--body_tol', type=float, default=0.05, help='트랙이탈 여유(m)')
ap.add_argument('--max_dz', type=float, default=999.0, help='z변화 이 값 초과=언덕 drop (기본 999=OFF)')
ap.add_argument('--min_travel', type=float, default=30.0, help='이동거리 이 값 미만 drop')
ap.add_argument('--delete', action='store_true', help='불량 route 실제 삭제 (없으면 감사만)')
args = ap.parse_args()
L, HL, HW = args.wheelbase, args.half_length, args.half_width

routes = sorted(glob.glob(f'{args.data}/route_*'))
keep = drop = 0
print(f'{"route":<12}{"fr":>4} {"이탈":>4} {"viol":>5} {"ell":>4} {"inf":>4} {"dz":>6} {"travel":>7}  판정')
print('-' * 82)
for r in routes:
    mf = sorted(glob.glob(f'{r}/measurements/*.json.gz'))
    gf = sorted(glob.glob(f'{r}/mpc_gt/*.json.gz'))
    if not mf:
        continue
    M = [json.load(gzip.open(f)) for f in mf]
    G = [json.load(gzip.open(f)) for f in gf]
    n_inf = sum(1 for m in M if not m.get('feasible', True))
    n_viol = n_dep = n_ell = 0
    for m, g in zip(M, G):
        v = float(m['speed']); d = float(g.get('delta', 0.0)); a = float(g.get('acceleration', 0.0))
        ay = v * v * np.tan(d) / L
        if abs(ay) > args.ay_max:
            n_viol += 1
        if (a / args.ax_fric) ** 2 + (ay / args.ay_max) ** 2 > 1.0 + args.tol_ellipse:
            n_ell += 1
        e1, e2 = m.get('e1'), m.get('e2'); dL, dR = m.get('d_left'), m.get('d_right')
        if e1 is not None and dL is not None:
            ext = HL * abs(np.sin(e2)) + HW * abs(np.cos(e2))
            if max((e1 + ext) - dL, (-e1 + ext) - dR) > args.body_tol:
                n_dep += 1
    z = np.array([m['pos_global'][2] for m in M]); dz = float(z.max() - z.min())
    xy = np.array([m['pos_global'][:2] for m in M])
    travel = float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))) if len(xy) > 1 else 0.0
    reasons = []
    if n_dep:  reasons.append(f'이탈{n_dep}')
    if n_viol: reasons.append(f'viol{n_viol}')
    if n_ell:  reasons.append(f'ell{n_ell}')
    if n_inf:  reasons.append(f'inf{n_inf}')
    if dz > args.max_dz:        reasons.append(f'언덕{dz:.1f}')
    if travel < args.min_travel: reasons.append(f'짧음{travel:.0f}')
    ok = not reasons
    mark = '✅' if ok else '❌ ' + ','.join(reasons)
    print(f'{os.path.basename(r):<12}{len(mf):>4} {n_dep:>4} {n_viol:>5} {n_ell:>4} {n_inf:>4} {dz:>6.1f} {travel:>7.0f}  {mark}')
    if ok:
        keep += 1
    else:
        drop += 1
        if args.delete:
            shutil.rmtree(r)
print('-' * 82)
print(f'유지 {keep} / 제외 {drop}' + (' (삭제 완료)' if args.delete else '  ← --delete 로 실제 삭제'))
