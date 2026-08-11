#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_runs.py — 여러 주행 로그의 4지표 자동집계 → 표(콘솔+CSV) + 막대그래프
================================================================================
4 지표 (논문 비교표):
  1) 위반   : kinematic a_y(=v²tanδ/L=funnel) 위반율 [%]   (학생이 상속한 제약)
  2) 랩타임 : lap time [s]
  3) 이탈   : 차체 트랙이탈율 [%]  (실측 center+width)
  4) 연산량 : 정책 추론/solver 시간 [ms/step]  (학생 infer_ms vs expert solve_ms)

학생 로그(racetrack_agent_AMG.py)와 expert 로그(mpc_timing_log.json) 스키마를 자동감지.
  - 학생: speed, delta, body_over, infer_ms ...
  - expert: speed_kmh, delta_deg, x/y, solve_ms ...  (body_over 없으면 x,y+경계로 계산)

사용:
  cd /workspace/plant2/PlanT
  python compare_runs.py results/inference_042.json results/inference_054.json \
      /workspace/plant2/carla_garage/mpc_timing_log.json \
      --labels "student-042,student-054,expert-NMPC" \
      --out results/comparison.png

  # 라벨 생략 시 파일명 사용
  python compare_runs.py results/inference_*.json --out results/comparison.png
================================================================================
"""
import os, json, argparse, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 수집 FROZEN_CONFIG 와 동일
AY_MAX     = 20.6
WHEELBASE  = 2.6324
DT         = 0.1
HALF_WIDTH = 1.0
BOUNDARY_DEFAULT = '/workspace/plant2/carla_garage/routes/track01_boundary_only.pkl'


# ── 스키마 무관 필드 추출 ──────────────────────────────────
def _speed(r):      # m/s
    if r.get('speed')     is not None: return float(r['speed'])
    if r.get('speed_kmh') is not None: return float(r['speed_kmh']) / 3.6
    return np.nan

def _delta(r):      # rad
    if r.get('delta')     is not None: return float(r['delta'])
    if r.get('delta_deg') is not None: return np.deg2rad(float(r['delta_deg']))
    return np.nan

def _vref(r):       # m/s
    if r.get('target_speed') is not None: return float(r['target_speed'])
    if r.get('ref_vel_kmh')  is not None: return float(r['ref_vel_kmh']) / 3.6
    return np.nan

def _compute_ms(r):
    for k in ('infer_ms', 'solve_ms', 'mpc_time_ms', 'calc_time_ms'):
        if r.get(k) is not None: return float(r[k])
    return np.nan

def _compute_key(records):
    for k in ('infer_ms', 'solve_ms', 'mpc_time_ms', 'calc_time_ms'):
        if any(r.get(k) is not None for r in records): return k
    return '?'


def load_boundary(p):
    b = pickle.load(open(p, 'rb'))
    return (np.asarray(b['center'], float),
            np.asarray(b['width_left'], float),
            np.asarray(b['width_right'], float))

def _body_over_xy(r, bnd):
    """body_over 필드 없는 로그(expert)용 — x,y + 실측 경계로 계산."""
    x, y = r.get('x'), r.get('y')
    if x is None or y is None or bnd is None: return np.nan
    cen, wl, wr = bnd
    j = int(np.argmin((cen[:, 0] - x) ** 2 + (cen[:, 1] - y) ** 2))
    dc = float(np.hypot(cen[j, 0] - x, cen[j, 1] - y))
    return dc + HALF_WIDTH - min(float(wl[j]), float(wr[j]))


def metrics(records, bnd):
    n = len(records)
    v = np.array([_speed(r) for r in records])
    d = np.array([_delta(r) for r in records])
    vr = np.array([_vref(r) for r in records])

    # 1) 위반 — kinematic a_y = v²tanδ/L
    ay_kin = v ** 2 * np.tan(d) / WHEELBASE
    viol = np.abs(ay_kin) > AY_MAX + 0.5   # +0.5 tol: 한계에 딱 붙은 binding(초과≈0)은 위반 아님 (validate_dataset과 동일)

    # 2) 랩타임
    t = np.array([r.get('sim_time_s', np.nan) for r in records], float)
    laptime = float(np.nanmax(t)) if not np.all(np.isnan(t)) else n * DT

    # 완주 여부 — 총 이동거리가 레이스라인 길이(~3082m)에 근접
    xx = np.array([r.get('x', np.nan) for r in records], float)
    yy = np.array([r.get('y', np.nan) for r in records], float)
    totd = (float(np.nansum(np.hypot(np.diff(xx), np.diff(yy))))
            if not np.all(np.isnan(xx)) else 0.0)
    completed = (totd > 2500.0) if totd > 0 else None

    # 3) 이탈 — body_over(있으면) 아니면 x,y+경계
    if any('body_over' in r for r in records):
        bo = np.array([r.get('body_over', np.nan) for r in records], float)
        exit_src = 'body_over'
    else:
        bo = np.array([_body_over_xy(r, bnd) for r in records], float)
        exit_src = 'x,y+경계'
    exit_mask = bo > 0

    # 4) 연산량 (첫 스텝 워밍업 제외)
    comp = np.array([_compute_ms(r) for r in records], float)[1:]
    comp = comp[~np.isnan(comp)]

    # 보조 — 속도추종
    vt = np.abs(v - vr); vt = vt[~np.isnan(vt)]

    # ay 제약 통계 (C2 표: 위반율·초과량·saturation) — 모두 상수한계 ay_max 기준
    aya = np.abs(ay_kin)
    over = aya[viol] - AY_MAX                     # 위반 프레임의 초과량 (m/s²)
    EPS = 1.0                                     # saturation ε (한계 근접 = 제약 active)
    ay_peak    = float(np.nanmax(aya))
    ay_over_p95 = float(np.percentile(over, 95)) if len(over) else 0.0
    ay_over_max = float(over.max()) if len(over) else 0.0
    ay_sat_pct = 100 * float(np.nanmean(aya > (AY_MAX - EPS)))
    # measured ay(가속도계) peak — 물리 lateral accel (언더스티어로 kin보다 낮음; 위반 아니라 peak값만)
    ay_meas = np.abs(np.array([r.get('ay_ms2', np.nan) for r in records], float))
    ay_meas_peak = float(np.nanmax(ay_meas)) if not np.all(np.isnan(ay_meas)) else np.nan

    return {
        'n': n,
        'viol_pct': 100 * float(np.nanmean(viol)),
        'viol_maxover': float(np.nanmax(np.abs(ay_kin)) - AY_MAX),
        'ay_peak': ay_peak, 'ay_over_p95': ay_over_p95, 'ay_over_max': ay_over_max,
        'ay_meas_peak': ay_meas_peak,
        'ay_sat_pct': ay_sat_pct,
        'laptime': laptime,
        'completed': completed,
        'exit_pct': 100 * float(np.nanmean(exit_mask)),
        'exit_maxover': float(np.nanmax(bo)) if not np.all(np.isnan(bo)) else np.nan,
        'exit_src': exit_src,
        'comp_mean': float(comp.mean()) if len(comp) else np.nan,
        'comp_p95': float(np.percentile(comp, 95)) if len(comp) else np.nan,
        'comp_max': float(comp.max()) if len(comp) else np.nan,
        'comp_key': _compute_key(records),
        'vtrack': float(vt.mean()) if len(vt) else np.nan,
    }


def cut_one_lap(recs):
    """출발점서 충분히 멀어졌다(>30m) 다시 근처(<10m)로 복귀한 첫 시점에서 절단 = 딱 1랩."""
    x = np.array([r.get('x', np.nan) for r in recs], float)
    y = np.array([r.get('y', np.nan) for r in recs], float)
    if np.all(np.isnan(x)): return recs
    d0 = np.hypot(x - x[0], y - y[0])
    gone = np.where(d0 > 30)[0]
    if not len(gone): return recs
    back = np.where(d0[gone[0]:] < 10)[0]
    if not len(back): return recs
    return recs[:gone[0] + back[0] + 1]


def series(recs, bnd):
    """t축 시계열 추출 (스키마 무관)."""
    t = np.array([r.get('sim_time_s', i * DT) for i, r in enumerate(recs)], float)
    v = np.array([_speed(r) for r in recs])
    d = np.array([_delta(r) for r in recs])
    ay_kin = v ** 2 * np.tan(d) / WHEELBASE
    delta_deg  = np.rad2deg(d)                                              # 조향 (모델 출력)
    funnel_deg = np.minimum(                                               # ±δ_lim(v), 물리 max_steer(70°) 캡
        np.rad2deg(np.arctan(AY_MAX * WHEELBASE / np.maximum(v ** 2, 1e-3))), 70.0)
    if any('body_over' in r for r in recs):
        bo = np.array([r.get('body_over', np.nan) for r in recs], float)
    else:
        bo = np.array([_body_over_xy(r, bnd) for r in recs], float)
    comp = np.array([_compute_ms(r) for r in recs], float)
    x = np.array([r.get('x', np.nan) for r in recs], float)
    y = np.array([r.get('y', np.nan) for r in recs], float)
    if not np.all(np.isnan(x)):
        cumd = np.concatenate([[0.0], np.nancumsum(np.hypot(np.diff(x), np.diff(y)))])
    else:
        cumd = np.full(len(recs), np.nan)
    return dict(t=t, ay_kin=ay_kin, delta_deg=delta_deg, funnel_deg=funnel_deg,
                body_over=bo, comp=comp, cumd=cumd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+', help='비교할 로그 json (학생/expert 혼용 가능)')
    ap.add_argument('--labels', default=None, help='쉼표구분 라벨 (생략 시 파일명)')
    ap.add_argument('--boundary', default=BOUNDARY_DEFAULT)
    ap.add_argument('--metric', choices=['ay', 'delta'], default='ay',
                    help='제약 패널: ay(kinematic ay vs ay_max, 기본=정량비교) | delta(조향 funnel, 정성용)')
    ap.add_argument('--full', action='store_true',
                    help='1랩 절단 없이 전체 로그 사용 (기본: 모든 런을 딱 1랩으로 절단해 공정비교)')
    ap.add_argument('--out', default='results/comparison.png')
    args = ap.parse_args()

    labels = (args.labels.split(',') if args.labels
              else [os.path.splitext(os.path.basename(p))[0] for p in args.logs])
    if len(labels) != len(args.logs):
        raise SystemExit(f"labels {len(labels)}개 ≠ logs {len(args.logs)}개")

    bnd = None
    try:
        bnd = load_boundary(args.boundary)
    except Exception as e:
        print(f"[warn] boundary 로드 실패({e}) — body_over 없는 로그는 이탈 N/A")

    one_lap = not args.full
    M = []; RUNS = []
    for p, lab in zip(args.logs, labels):
        d = json.load(open(p))
        recs = d.get('log', d) if isinstance(d, dict) else d
        n_raw = len(recs)
        if one_lap:
            recs = cut_one_lap(recs)
            if len(recs) < n_raw:
                print(f"[1랩 절단] {lab}: {n_raw} → {len(recs)} step")
        RUNS.append(recs)
        M.append(metrics(recs, bnd))

    # ── 표 출력 (C2 제약 표: ay 위반율·초과량·saturation + boundary + 랩타임·연산) ──
    hdr = f"{'run':15s} {'완주':4s} {'랩타임s':>8s} {'ay위반%':>8s} {'초과p95':>8s} " \
          f"{'초과max':>8s} {'sat%':>6s} {'측정ay':>7s} {'이탈%':>7s} {'연산ms':>8s}"
    print("\n" + "=" * len(hdr))
    print("주행 비교 — ay제약(위반·초과·saturation) / boundary / 랩타임 / 연산량   [초과·ay 단위 m/s²]")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    rows_csv = ["run,completed,laptime_s,ay_viol_pct,ay_peak,ay_over_p95,ay_over_max,"
                "ay_sat_pct,ay_meas_peak,exit_pct,exit_maxover,comp_key,comp_mean_ms,comp_p95_ms,comp_max_ms,vtrack_ms"]
    for lab, m in zip(labels, M):
        fin = 'O' if m['completed'] else ('X' if m['completed'] is False else '-')
        print(f"{lab:15s} {fin:^4s} {m['laptime']:8.1f} {m['viol_pct']:8.2f} "
              f"{m['ay_over_p95']:8.2f} {m['ay_over_max']:8.2f} {m['ay_sat_pct']:6.1f} "
              f"{m['ay_meas_peak']:7.1f} {m['exit_pct']:7.2f} {m['comp_mean']:8.2f}")
        rows_csv.append(f"{lab},{m['completed']},{m['laptime']:.2f},{m['viol_pct']:.3f},"
                        f"{m['ay_peak']:.3f},{m['ay_over_p95']:.3f},{m['ay_over_max']:.3f},"
                        f"{m['ay_sat_pct']:.3f},{m['ay_meas_peak']:.3f},{m['exit_pct']:.3f},{m['exit_maxover']:.3f},"
                        f"{m['comp_key']},{m['comp_mean']:.3f},{m['comp_p95']:.3f},"
                        f"{m['comp_max']:.3f},{m['vtrack']:.3f}")
    print("=" * len(hdr))
    print("연산량 출처:", {l: m['comp_key'] for l, m in zip(labels, M)})
    print("이탈 판정 출처:", {l: m['exit_src'] for l, m in zip(labels, M)})

    # CSV 저장
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    csv_path = os.path.splitext(args.out)[0] + '.csv'
    open(csv_path, 'w').write("\n".join(rows_csv) + "\n")
    print(f"\nCSV 저장: {csv_path}")

    # ── 4패널 t축 시계열 (런 오버레이) ──
    colors = plt.cm.tab10(np.arange(len(labels)) % 10)
    S = [series(recs, bnd) for recs in RUNS]

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    # 1) 위반 — δ vs funnel(±δ_lim(v))  또는  kinematic a_y vs ±ay_max (--metric)
    a = ax[0, 0]
    if args.metric == 'delta':
        for s, lab, c in zip(S, labels, colors):
            a.plot(s['t'],  s['delta_deg'], lw=1.0, color=c, label=f'{lab} δ')
            a.plot(s['t'],  s['funnel_deg'], lw=0.8, ls='--', color=c, alpha=0.55)
            a.plot(s['t'], -s['funnel_deg'], lw=0.8, ls='--', color=c, alpha=0.55)
        a.set_title('Constraint: steering δ vs speed-dependent funnel ±δ_lim(v) (dashed=limit)')
        a.set_ylabel('δ (deg)')
        dmax = max((np.nanmax(np.abs(s['delta_deg'])) for s in S if len(s['delta_deg'])), default=25.0)
        lim = float(min(max(dmax * 1.4, 15.0), 90.0))
        a.set_ylim(-lim, lim)   # δ 범위에 focus (저속 funnel 스파이크로 뭉개지지 않게)
    else:
        for s, lab, c in zip(S, labels, colors):
            a.plot(s['t'], s['ay_kin'], lw=1.0, color=c, label=lab)
        a.axhline(AY_MAX, ls='--', color='k', lw=1.0); a.axhline(-AY_MAX, ls='--', color='k', lw=1.0)
        a.set_title('Constraint: kinematic a_y (=funnel), |a_y|>ay_max = violation')
        a.set_ylabel('a_y (m/s²)')
    a.set_xlabel('t (s)'); a.grid(alpha=.3); a.legend(fontsize=8)

    # 2) 이탈 — body_over(t) (>0 = 이탈), 0선 = 벽
    a = ax[0, 1]
    for s, lab, c in zip(S, labels, colors):
        a.plot(s['t'], s['body_over'], lw=1.0, color=c, label=lab)
    a.axhline(0.0, ls='--', color='k', lw=1.0)
    a.set_title('Track-exit: body over wall (>0 = exit)')
    a.set_ylabel('body_over (m)'); a.set_xlabel('t (s)'); a.grid(alpha=.3); a.legend(fontsize=8)

    # 3) 연산량 — 추론/solve 시간(t), log-y + 마감선
    a = ax[1, 0]
    for s, lab, c in zip(S, labels, colors):
        m = ~np.isnan(s['comp'])
        if m.any(): a.plot(s['t'][m], s['comp'][m], lw=0.9, color=c, label=lab)
    a.axhline(DT * 1000, ls='--', color='r', lw=1.0, label='deadline 100ms')
    a.set_yscale('log'); a.set_title('Compute per step (log)')
    a.set_ylabel('ms'); a.set_xlabel('t (s)'); a.grid(alpha=.3, which='both'); a.legend(fontsize=8)

    # 4) 랩타임 — 진행거리(t), 트레이스 끝점 = 완주시각
    a = ax[1, 1]
    for s, lab, c in zip(S, labels, colors):
        if not np.all(np.isnan(s['cumd'])): a.plot(s['t'], s['cumd'], lw=1.3, color=c, label=lab)
    a.set_title('Progress → lap time (trace end = finish)')
    a.set_ylabel('distance (m)'); a.set_xlabel('t (s)'); a.grid(alpha=.3); a.legend(fontsize=8)

    fig.suptitle('Policy comparison over time — constraint / track-exit / compute / progress', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out, dpi=120)
    print(f"그래프 저장: {args.out}")


if __name__ == '__main__':
    main()
