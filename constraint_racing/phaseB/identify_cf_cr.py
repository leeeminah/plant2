#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phaseB: 정상상태 skidpad 데이터로 선형 코너링강성 Cf, Cr 식별 (dynamic 모델용).
skidpad = 고정조향, 속도상승 → a_y 상승. 선형타이어 구간(작은 슬립각)만 회귀.
  슬립각 : αf = δ − atan((vy+lf·r)/vx),  αr = −atan((vy−lr·r)/vx)
  타이어힘(준정상 ṙ≈0, 모멘트평형): Fyf·cosδ = (lr/L)·m·a_y,  Fyr = (lf/L)·m·a_y
  Cα = 원점통과 최소자승 기울기(선형구간).  Iz 는 정상상태론 미식별 → m·lf·lr 근사.
"""
import numpy as np, json, os, glob
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

SKID = sorted(glob.glob('/workspace/plant2/constraint_racing/phaseA/a2_ggv/out_before/skidpad_s*.npz'))
OUT  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
AY_LIN = 8.0     # 선형구간 상한 (|a_y| < 8 m/s²; grip ~20-26 훨씬 아래)
AMIN_LIN = 1.0   # 하한 (조향 인가 후, 노이즈 회피)


def collect():
    af_all, ar_all, Fyf_all, Fyr_all = [], [], [], []
    m = lf = lr = L = None
    for f in SKID:
        d = np.load(f, allow_pickle=True); cols = [str(c) for c in d['cols']]; A = d['data']
        col = {c: A[:, i] for i, c in enumerate(cols)}
        m = float(d['param_mass'][0]); lf = float(d['param_l_f'][0]); lr = float(d['param_l_r'][0])
        L = float(d['param_wheelbase'][0])
        vx, vy, r, dl, ay = col['v_x'], col['v_y'], col['r'], col['delta'], col['a_y']
        vxs = np.clip(vx, 1.0, None)
        af = dl - np.arctan((vy + lf*r)/vxs)
        ar = -np.arctan((vy - lr*r)/vxs)
        Fyf = (lr/L)*m*ay/np.cos(dl)      # 준정상 모멘트평형
        Fyr = (lf/L)*m*ay
        mask = (np.abs(ay) > AMIN_LIN) & (np.abs(ay) < AY_LIN) & (vx > 5)
        af_all += list(af[mask]); ar_all += list(ar[mask])
        Fyf_all += list(Fyf[mask]); Fyr_all += list(Fyr[mask])
    return (np.array(af_all), np.array(ar_all), np.array(Fyf_all), np.array(Fyr_all),
            dict(m=m, lf=lf, lr=lr, L=L))


def fit_origin(a, F):
    return float(np.sum(a*F) / np.sum(a*a))   # F = C·α 원점통과 LS


def main():
    os.makedirs(OUT, exist_ok=True)
    af, ar, Fyf, Fyr, P = collect()
    Cf = fit_origin(af, Fyf); Cr = fit_origin(ar, Fyr)
    Iz = P['m']*P['lf']*P['lr']
    print(f"선형구간 표본 {len(af)}개 (|a_y|<{AY_LIN})")
    print(f"  Cf = {Cf:,.0f} N/rad  ({Cf/1000:.1f} kN/rad, per-axle)")
    print(f"  Cr = {Cr:,.0f} N/rad  ({Cr/1000:.1f} kN/rad, per-axle)")
    print(f"  Iz ≈ m·lf·lr = {Iz:,.0f} kg·m²  (정상상태론 미식별, 근사)")
    Kus = (P['m']/P['L'])*(P['lr']/Cf - P['lf']/Cr)
    print(f"  understeer gradient Kus = {Kus:.5f}  ({'understeer' if Kus>0 else 'oversteer'})")
    json.dump(dict(Cf=Cf, Cr=Cr, Iz=Iz, m=P['m'], lf=P['lf'], lr=P['lr'], L=P['L'],
                   Kus=Kus, ay_lin=AY_LIN, n=len(af)),
              open(os.path.join(OUT, 'cf_cr.json'), 'w'), indent=2)
    print(f"  ✅ {OUT}/cf_cr.json")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, F, C, nm, x in [(af, Fyf, Cf, 'front', ax[0]), (ar, Fyr, Cr, 'rear', ax[1])]:
        x.scatter(np.rad2deg(a), F/1000, s=8, alpha=.4, label='skidpad (linear region)')
        xs = np.linspace(a.min(), a.max(), 50)
        x.plot(np.rad2deg(xs), C*xs/1000, 'r-', lw=2, label=f'C{nm[0]} = {C/1000:.1f} kN/rad')
        x.set_xlabel(f'slip angle α_{nm[0]} (deg)'); x.set_ylabel(f'F_y{nm[0]} (kN)')
        x.set_title(f'{nm} cornering stiffness'); x.legend(); x.grid(alpha=.3)
    fig.suptitle('Linear tire cornering stiffness identification (skidpad)', fontweight='bold')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'cf_cr_fit.png'), dpi=130); plt.close(fig)
    print(f"  ✅ {OUT}/cf_cr_fit.png")


if __name__ == '__main__':
    main()
