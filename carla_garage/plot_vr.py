#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_vr.py — 5-state 모델의 새 제약 |v·r| ≤ ay_max 시각화
  실제 구심가속 v·r 이 제약 안에 머무는가 = 새 ay 제약 만족 확인.
  비교로 kinematic a_y(=v²tanδ/L, 옛 지표)도 그림 — 이건 이제 제약 아니라 넘어도 정상.
  (yaw_rate 로깅된 로그면 정확한 v·r, 아니면 measured a_y로 대체)
사용: python plot_vr.py --log results/mpc_timing_log.json --out results/vr_eval.png
"""
import json, argparse, pickle
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='results/mpc_timing_log.json')
    ap.add_argument('--out', default='results/vr_eval.png')
    ap.add_argument('--ay_max', type=float, default=None, help='미지정시 로그값')
    ap.add_argument('--wheelbase', type=float, default=2.6324)
    ap.add_argument('--boundary', default='routes/track01_boundary_only.pkl')
    args = ap.parse_args()

    d = json.load(open(args.log))
    def c(k): return np.array([r.get(k, np.nan) for r in d], float)
    t = c('sim_time_s'); v = c('speed_kmh') / 3.6; delta = np.deg2rad(c('delta_deg'))
    feas = np.array([r.get('feasible', True) for r in d]); inf = ~feas
    ay_meas = c('ay_ms2'); yr = c('yaw_rate'); vr_model = c('vr_model'); vr_k1 = c('vr_model_k1')
    AY = args.ay_max if args.ay_max else float(np.nanmedian(c('ay_max'))); L = args.wheelbase
    x, y = c('x'), c('y')
    has_model = not np.all(np.isnan(vr_model)) and np.nanmax(np.abs(vr_model)) > 1e-6
    has_k1    = not np.all(np.isnan(vr_k1))    and np.nanmax(np.abs(vr_k1))    > 1e-6

    # ── v·r (새 제약량) : yaw_rate 있으면 v·r, 없으면 measured a_y로 대체 ──
    if not np.all(np.isnan(yr)) and np.nanmax(np.abs(yr)) > 1e-6:
        vr = v * yr;      vr_lab = 'v·r (yaw-rate 실측)'
    else:
        vr = ay_meas;     vr_lab = 'measured a_y (≈v·r; yaw_rate 미로깅→가속도계 대체)'
    ay_kin = v**2 * np.tan(delta) / L    # 옛 지표 (이제 제약 아님)

    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.5])
    axp = fig.add_subplot(gs[:, 0]); a1 = fig.add_subplot(gs[0, 1]); a2 = fig.add_subplot(gs[1, 1])

    # ── BEV: |v·r| 컬러 ──
    try:
        b = pickle.load(open(args.boundary, 'rb'))
        axp.plot(np.asarray(b['left'])[:, 0],  np.asarray(b['left'])[:, 1],  color='0.6', lw=1)
        axp.plot(np.asarray(b['right'])[:, 0], np.asarray(b['right'])[:, 1], color='0.6', lw=1)
    except Exception:
        pass
    sc = axp.scatter(x, y, c=np.abs(vr), cmap='plasma', s=8, vmin=0, vmax=AY, zorder=3)
    plt.colorbar(sc, ax=axp, label='|v·r| (m/s²)', shrink=0.72)
    if inf.any():
        axp.scatter(x[inf], y[inf], c='cyan', s=90, marker='x', lw=2, zorder=5,
                    label=f'infeasible ({int(inf.sum())})')
    axp.set_aspect('equal'); axp.grid(alpha=.3); axp.invert_xaxis()
    axp.set_xlabel('X (m)'); axp.set_ylabel('Y (m)'); axp.set_title('Trajectory (color = |v·r|)')
    axp.legend(fontsize=8, loc='upper right')

    # ── Panel A: v·r (새 제약) vs ±ay_max ──
    #   k1 (빨강 실선)  = 모델 첫 예측스텝 v·r = 실행되는 제어의 결과.
    #                    옛 kinematic ay(실행값)와 apples-to-apples → 이게 20.6에 붙으면 실제 binding.
    #   peak(주황 점선) = horizon 전체 최대. 계획이 한계 닿는지 (시간상 리드, 과장).
    #   measured(회색)  = 실측 yaw(초기상태). 제약 대상 아님, 참고.
    a1.plot(t, vr, color='0.6', lw=0.9, label=f'{vr_lab} — 참고(제약대상 아님)')
    nb = 0
    if has_k1:
        a1.plot(t, vr_k1, 'r', lw=1.4, label='★ 모델 v·r k=1 (실행값 — 옛 kinematic ay와 동급)')
        nb = int(np.sum(np.abs(vr_k1) > AY - 0.5))          # 실행값이 20.6에 붙은(=진짜 binding) 프레임
    if has_model:
        a1.plot(t, vr_model, color='darkorange', ls='--', lw=1.0,
                label='모델 v·r horizon peak (계획, 리드)')
    a1.axhline(AY, color='k', ls='--', lw=1)
    a1.axhline(-AY, color='k', ls='--', lw=1, label=f'±ay_max ({AY:.1f})')
    ref = vr_k1 if has_k1 else (vr_model if has_model else vr)
    nv = int(np.sum(np.abs(ref) > AY + 0.3))
    a1.set_ylabel('v·r (m/s²)'); a1.grid(alpha=.3)
    if has_k1:
        ttl = f'★ |v·r|≤{AY:.1f}: 실행값(k=1) binding {nb}프레임 / 위반 {nv}  (peak는 계획, 참고)'
    elif has_model:
        ttl = f'★ |v·r|≤{AY:.1f}: peak만 로깅 (위반 {nv}) — k=1 재실행 필요'
    else:
        ttl = f'★ 새 제약 |v·r|≤ay_max (위반 {nv}) — vr_model 미로깅→measured만'
    a1.set_title(ttl, fontsize=9)
    a1.legend(fontsize=7, loc='upper right')

    # ── Panel B: kinematic a_y (옛 지표) — 넘어도 정상 ──
    a2.plot(t, ay_kin, 'g', lw=1.0, label='kinematic a_y = v²tanδ/L (옛 지표, 이제 제약 아님)')
    a2.plot(t, vr, 'b', lw=0.8, alpha=.45, label='v·r (참고)')
    a2.axhline(AY, color='k', ls='--', lw=1); a2.axhline(-AY, color='k', ls='--', lw=1)
    nk = int(np.sum(np.abs(ay_kin) > AY))
    a2.set_xlabel('Time (s)'); a2.set_ylabel('a_y (m/s²)'); a2.grid(alpha=.3)
    a2.set_title(f'kinematic a_y (옛): {nk}프레임 초과 — lag로 전이서 조향 더 쓰는 정상')
    a2.legend(fontsize=8, loc='upper right')

    fig.suptitle(f'v·r constraint check (5-state)  |  feasible {100*feas.mean():.1f}%',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(args.out, dpi=125); plt.close(fig)
    print(f"✅ 저장 → {args.out}")
    if has_k1:
        print(f"   모델 v·r k=1(실행값): 최대 {np.nanmax(np.abs(vr_k1)):.1f} m/s², "
              f"binding(≥{AY-0.5:.1f}) {nb}프레임, 위반 {nv}프레임  ← 실제 제약 활성 여부")
    if has_model:
        print(f"   모델 v·r peak(계획): 최대 {np.nanmax(np.abs(vr_model)):.1f} m/s² (참고, 시간 리드)")
    if not has_k1:
        print(f"   ⚠️ vr_model_k1 미로깅 — 컨트롤러 재실행 필요")
    print(f"   measured v·r 위반 {int(np.sum(np.abs(vr) > AY + 0.3))} / kinematic a_y 초과 {nk}프레임 (참고)")


if __name__ == '__main__':
    main()
