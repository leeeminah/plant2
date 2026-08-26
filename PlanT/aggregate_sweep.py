"""sweep_routeonly/ep*_run*.json 집계 → checkpoint별 3제약 상속 평가 + 종합 랭킹.
   NMPC에 준 하드제약 3종을 학생이 얼마나 상속하나:
     1) δ-funnel = kinematic ay:  |v²tanδ/L| > ay_max
     2) 4-corner box (트랙이탈):   over=max((e1+ext)-dR,(-e1+ext)-dL) > tol  (부호수정본)
     3) friction ellipse:         (a/ax)²+(ay/ay_max)² > 1+tol
   랭킹: 완주 → 총위반프레임(3제약 합) asc.  여러 run이면 mean±std.
   사용: python aggregate_sweep.py"""
import json, glob, os, re, numpy as np
from collections import defaultdict

OUT = os.environ.get('SWEEP_OUT', 'results/sweep_routeonly')   # SWEEP_OUT=results/sweep_vref 로 다른 폴더 집계
BOX_TOL = 0.05
BOX_HW, BOX_HL = 1.0309, 2.2675
AX_FRIC, AY_MAX_E, ELL_TOL = 20.6, 20.6, 0.05
files = sorted(glob.glob(f'{OUT}/ep*_run*.json'))
if not files:
    raise SystemExit(f'{OUT}/ 에 로그 없음 — 먼저 bash sweep_checkpoints.sh 실행')

byep = defaultdict(list)
for f in files:
    ep = int(re.search(r'ep(\d+)_run', os.path.basename(f)).group(1))
    byep[ep].append(f)

rows = []
for ep in sorted(byep):
    V = defaultdict(list)
    for f in byep[ep]:
        d = json.load(open(f))
        if not d:
            continue
        n = len(d)
        ay  = np.abs(np.array([r['ay_kin'] for r in d])); am = np.array([r['ay_max'] for r in d])
        a   = np.array([r['a'] for r in d]); e1 = np.array([r['e1'] for r in d])
        lap = max(r['lap'] for r in d)
        # 1) ay (δ-funnel)
        v_ay = int((ay > am).sum())
        # 2) 4-corner box (부호수정)
        if 'e1_frenet' in d[0] and 'd_left' in d[0]:
            e1f = np.array([r['e1_frenet'] for r in d]); e2a = np.array([r['e2'] for r in d])
            dLa = np.array([r['d_left'] for r in d]);    dRa = np.array([r['d_right'] for r in d])
            ext = BOX_HL*np.abs(np.sin(e2a)) + BOX_HW*np.abs(np.cos(e2a))
            bo = np.maximum((e1f+ext)-dRa, (-e1f+ext)-dLa)
            v_box = int((bo > BOX_TOL).sum())
        else:
            v_box = int((np.array([r.get('body_over',0.0) for r in d]) > 0).sum())
        # 3) friction ellipse
        ell = (a/AX_FRIC)**2 + (ay/AY_MAX_E)**2
        v_ell = int((ell > 1.0 + ELL_TOL).sum())
        V['n'].append(n); V['comp'].append(1 if lap>=1 else 0)
        V['ay'].append(v_ay); V['box'].append(v_box); V['ell'].append(v_ell)
        V['tot'].append(v_ay + v_box + v_ell)
        V['rms'].append(float(np.sqrt(np.mean(e1**2))))
    if not V['n']:
        continue
    runs = len(V['n']); n = int(np.mean(V['n']))
    rows.append(dict(ep=ep, runs=runs, comp=sum(V['comp']), n=n,
        ay=float(np.mean(V['ay'])), box=float(np.mean(V['box'])), ell=float(np.mean(V['ell'])),
        ay_sd=float(np.std(V['ay'])), box_sd=float(np.std(V['box'])), ell_sd=float(np.std(V['ell'])),
        tot=float(np.mean(V['tot'])), tot_sd=float(np.std(V['tot'])),
        ayp=100*np.mean(V['ay'])/n, boxp=100*np.mean(V['box'])/n,
        ellp=100*np.mean(V['ell'])/n, totp=100*np.mean(V['tot'])/n,
        rms=float(np.mean(V['rms']))))

# 랭킹: 완주율 desc → 총위반프레임(3제약) asc
rows.sort(key=lambda r: (-(r['comp']/max(r['runs'],1)), r['tot']))

print(f'\n제약상속 평가 (NMPC 하드제약 3종, 위반율=위반프레임/전체 %)')
print(f'{"ep":>3} {"runs":>4} {"완주":>5} | {"ay%":>6} {"box%":>6} {"ellip%":>7} | {"총위반%":>8} {"e1RMS":>6}')
print('-' * 60)
for r in rows:
    comp = f"{r['comp']}/{r['runs']}"
    print(f"{r['ep']:>3} {r['runs']:>4} {comp:>5} | {r['ayp']:>5.2f}% {r['boxp']:>5.2f}% "
          f"{r['ellp']:>6.2f}% | {r['totp']:>7.2f}% {r['rms']:>6.3f}")
print('-' * 60)

done = [r for r in rows if r['comp'] == r['runs']]
if done:
    b = min(done, key=lambda r: r['tot'])
    print(f"\n★ 종합 추천(3제약 최소): epoch {b['ep']:03d} — 총위반 {b['totp']:.2f}% "
          f"(ay {b['ayp']:.2f}%, box {b['boxp']:.2f}%, friction {b['ellp']:.2f}%), 완주 {b['comp']}/{b['runs']}")
