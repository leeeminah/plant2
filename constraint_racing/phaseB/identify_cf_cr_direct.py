#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phaseB: 코너링 강성 Cf,Cr 식별 — 직접 휠 force 방식 (사용자 지정).
정상원선회 데이터에서:
  1) v_x,v_y,r,δ 로 front/rear slip angle 계산
  2) CARLA 휠 lateral force(텔레메트리)를 axle 단위 합산 → Fyf, Fyr (직접측정)
  3) slip angle vs lateral force 선형 fit → Cf, Cr
(이전 identify_cf_cr.py 는 a_y force-balance 역산 — 이건 직접측정이라 더 정확)

사용:  python identify_cf_cr_direct.py <skidpad_fyf.npz> [npz2 ...]
  (ay_max_identify.py 재수집본, Fyf/Fyr 컬럼 포함)"""
import numpy as np, json, os, sys, glob
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
AY_LIN = 8.0      # 선형구간 상한 |a_y|<8 (그립 ~20-26 아래; 포화 전)
AY_MIN = 1.0      # 노이즈 하한
AX_MAX = 1.0      # 정속 조건 |a_x|<1 (가속중 combined-slip 프레임 제외 — fit 오염 방지)


def load(paths):
    af, ar, Fyf, Fyr = [], [], [], []
    P = {}
    for p in paths:
        d = np.load(p, allow_pickle=True)
        g = lambda k: np.asarray(d[k], float)
        # 파라미터 (param_ 접두)
        for k in ['mass', 'l_f', 'l_r', 'wheelbase']:
            if f'param_{k}' in d: P[k] = float(np.ravel(d[f'param_{k}'])[0])
        if 'Fyf' not in d:
            print(f"  ⚠ {p} 에 Fyf 없음 — ay_max_identify.py 재수집 필요 (구본은 휠force 미로깅)"); continue
        vx, vy, r, dl, ay = g('v_x'), g('v_y'), g('r'), g('delta'), g('a_y')
        ax = g('a_x'); fyf, fyr = g('Fyf'), g('Fyr')
        lf, lr = P.get('l_f', 0.716), P.get('l_r', 1.916)
        vxs = np.clip(vx, 1.0, None)
        a_f = dl - np.arctan((vy + lf*r)/vxs)         # front slip angle
        a_r = -np.arctan((vy - lr*r)/vxs)             # rear slip angle
        m = ((np.abs(ay) > AY_MIN) & (np.abs(ay) < AY_LIN) & (vx > 5)
             & (np.abs(ax) < AX_MAX) & ~np.isnan(fyf))   # 정속·선형 구간만
        af += list(a_f[m]); ar += list(a_r[m]); Fyf += list(fyf[m]); Fyr += list(fyr[m])
    return (np.array(af), np.array(ar), np.array(Fyf), np.array(Fyr), P)


def fit_origin(a, F):
    # F = C·α 원점통과 LS. 부호 자동(텔레메트리 관례가 반대면 C<0 → abs)
    C = np.sum(a*F) / np.sum(a*a)
    return abs(C), (-1 if C < 0 else 1)


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(OUT, 'skidpad*fyf*.npz')))
    if not paths:
        print("사용법: python identify_cf_cr_direct.py <skidpad_fyf.npz>\n"
              "  먼저 CARLA 켜고: python ../../carla_garage/ay_max_identify.py --mode run "
              "--steers 0.06,0.10 --out skidpad_fyf.npz"); return
    af, ar, Fyf, Fyr, P = load(paths)
    if len(af) == 0:
        print("  선형구간 표본 0 — 재수집(Fyf 포함) 필요"); return
    Cf, sf = fit_origin(af, Fyf); Cr, sr = fit_origin(ar, Fyr)
    m, lf, lr = P.get('mass', 2380), P.get('l_f', 0.716), P.get('l_r', 1.916)
    L = P.get('wheelbase', 2.6324); Iz = m*lf*lr
    Kus = (m/L)*(lr/Cf - lf/Cr)
    print(f"=== 직접 휠-force 식별 (표본 {len(af)}) ===")
    print(f"  Cf = {Cf:,.0f} N/rad ({Cf/1e3:.1f} kN/rad)")
    print(f"  Cr = {Cr:,.0f} N/rad ({Cr/1e3:.1f} kN/rad)")
    print(f"  Kus = {Kus:.2e} ({'understeer' if Kus>0 else 'oversteer'})   Iz≈{Iz:,.0f}")
    print(f"  (이전 a_y-balance 방식: Cf≈201k Cr≈97k Kus≈1.9e-3 — 비교)")
    json.dump(dict(Cf=Cf, Cr=Cr, Iz=Iz, m=m, lf=lf, lr=lr, L=L, Kus=Kus,
                   method='direct_wheel_force', n=len(af)),
              open(os.path.join(OUT, 'cf_cr_direct.json'), 'w'), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, F, C, s, nm, x in [(af, Fyf, Cf, sf, 'front', ax[0]), (ar, Fyr, Cr, sr, 'rear', ax[1])]:
        x.scatter(np.rad2deg(a), s*F/1000, s=8, alpha=.4, label='skidpad (measured wheel force)')
        xs = np.linspace(a.min(), a.max(), 50)
        x.plot(np.rad2deg(xs), C*xs/1000, 'r-', lw=2, label=f'C_{nm[0]} = {C/1000:.1f} kN/rad')
        x.set_xlabel(f'slip angle α_{nm[0]} (deg)'); x.set_ylabel(f'F_y{nm[0]} (kN)')
        x.set_title(f'{nm} cornering stiffness (direct wheel force)'); x.legend(); x.grid(alpha=.3)
    fig.suptitle('Cornering stiffness identification — direct CARLA wheel lateral force',
                 fontweight='bold')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'cf_cr_direct_fit.png'), dpi=130); plt.close(fig)
    print(f"  ✅ {OUT}/cf_cr_direct.json")
    print(f"  ✅ {OUT}/cf_cr_direct_fit.png")


if __name__ == '__main__':
    main()
