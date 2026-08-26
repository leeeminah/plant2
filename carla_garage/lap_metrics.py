#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lap_metrics.py — 주행 로그에서 8지표 추출 + 랩별 표 + 10랩 mean±std. (기존 파일 무수정)

8지표:
  1) LAPTIME [s]
  2) LATERAL error (e1) mean / max [m]
  3) LONGITUDINAL error (속도추종 |v-vref|) mean / max [m/s]
  4) KINEMATIC AY 위반 [%]   (|v²tanδ/L| > ay_max)
  5) TRACK 이탈 [%]          (4-corner box, 부호수정: e1±(hl|sin e2|+hw|cos e2|) vs d_left/d_right)
  6) FRICTION circle 위반 [%] ((a/ax_fric)²+(ay/ay_max)² > 1)
  7) MEASURED AY 위반 [%]    (|ay_ms2| > ay_max)
  8) 연산시간 mean / p95 / max [ms]

student(racetrack_agent) / expert(mpc controller) 로그 스키마 자동감지.
4-corner box의 d_left/d_right: 로그에 있으면 사용, 없으면 s→compute_dlr로 계산.

사용:
  python lap_metrics.py results/mpc_timing_log_ellipse_10lap.json          # lap 필드로 자동 랩분리
  python lap_metrics.py lap0.json lap1.json ...                            # 파일별=랩
  python lap_metrics.py <student log> --out results/student_metrics.csv    # 단일 런
옵션: --out CSV경로, --min_frames 엣지랩제외(기본 300), --ay_max, --tol
"""
import os, sys, json, argparse, pickle, csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L, AY_MAX, AX_FRIC, G = 2.6324, 20.6, 20.6, 9.81
HW, HL, BODY_TOL, ELL_TOL, DT = 1.0309, 2.2675, 0.05, 0.05, 0.1
RACELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'routes/track01_centerline_mincurv_0814.pkl')
BOUNDARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'routes/track01_boundary_only.pkl')


# ── 스키마 무관 필드 추출 (compare_runs.py와 동일) ──
def _speed(r):
    if r.get('speed') is not None: return float(r['speed'])
    if r.get('speed_kmh') is not None: return float(r['speed_kmh']) / 3.6
    return np.nan
def _delta(r):
    if r.get('delta') is not None: return float(r['delta'])
    if r.get('delta_deg') is not None: return np.deg2rad(float(r['delta_deg']))
    return np.nan
def _vref(r):
    if r.get('target_speed') is not None: return float(r['target_speed'])
    if r.get('ref_vel_kmh') is not None: return float(r['ref_vel_kmh']) / 3.6
    return np.nan
def _a(r):
    if r.get('a_cmd') is not None: return float(r['a_cmd'])
    if r.get('a') is not None: return float(r['a'])
    return np.nan
def _compute_ms(r):
    # student=infer_ms(모델 forward 전체) / expert=calc_time_ms(제어계산 전체) 우선 → total-to-total 비교
    for k in ('infer_ms', 'calc_time_ms', 'mpc_time_ms', 'solve_ms'):
        if r.get(k) is not None: return float(r[k])
    return np.nan


def load_dlr():
    """raceline 누적 s + compute_dlr(d_left/d_right) — 로그에 d_left 없을 때 s로 매핑."""
    from boundary_dist import compute_dlr
    rl = pickle.load(open(RACELINE, 'rb'))['raceline']
    rxy = np.array([[w['x'], w['y']] for w in rl])
    rs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1])))])
    dL, dR = compute_dlr(rl, BOUNDARY)
    return rs, np.asarray(dL, float), np.asarray(dR, float)


def metrics(recs, rs, dLa, dRa, ay_max):
    n = len(recs)
    v = np.array([_speed(r) for r in recs])
    d = np.array([_delta(r) for r in recs])
    vr = np.array([_vref(r) for r in recs])
    a = np.array([_a(r) for r in recs])
    e1 = np.array([r.get('e1_frenet', r.get('e1', np.nan)) for r in recs], float)
    e2 = np.array([r.get('e2', np.nan) for r in recs], float)
    s = np.array([r.get('s', np.nan) for r in recs], float)
    ay_meas = np.array([r.get('ay_ms2', r.get('ay_meas', np.nan)) for r in recs], float)
    comp = np.array([_compute_ms(r) for r in recs], float)
    comp = comp[1:] if n > 1 else comp
    comp = comp[~np.isnan(comp)]

    ay_kin = v ** 2 * np.tan(d) / L

    # 1 laptime, 2 lateral(e1), 3 longitudinal(속도오차)
    laptime = n * DT
    ae1 = np.abs(e1[~np.isnan(e1)])
    ve = np.abs((v - vr)[~np.isnan(v - vr)])

    # 4 kinematic ay 위반
    viol_ay = 100 * float(np.nanmean(np.abs(ay_kin) > ay_max))

    # 5 4-corner box 이탈 (d_left/d_right: 로그 우선, 없으면 s→compute_dlr)
    if all(r.get('d_left') is not None for r in recs):
        dL = np.array([r['d_left'] for r in recs], float)
        dR = np.array([r['d_right'] for r in recs], float)
    elif not np.all(np.isnan(s)):
        idx = np.array([int(np.argmin(np.abs(rs - ss))) if np.isfinite(ss) else 0 for ss in s])
        dL, dR = dLa[idx], dRa[idx]
    else:
        dL = dR = None
    if dL is not None and not np.all(np.isnan(e2)):
        ext = HL * np.abs(np.sin(e2)) + HW * np.abs(np.cos(e2))
        box_over = np.maximum((e1 + ext) - dR, (-e1 + ext) - dL)   # dL/dR swap(부호수정)
        viol_box = 100 * float(np.nanmean(box_over > BODY_TOL))
        box_max = float(np.nanmax(box_over))
    else:
        viol_box, box_max = np.nan, np.nan

    # 6 friction 위반
    ell = (a / AX_FRIC) ** 2 + (ay_kin / ay_max) ** 2
    viol_ell = 100 * float(np.nanmean(ell > 1.0 + ELL_TOL))

    # 7 measured ay 위반
    viol_aym = (100 * float(np.nanmean(np.abs(ay_meas) > ay_max))
                if not np.all(np.isnan(ay_meas)) else np.nan)

    return dict(n=n, laptime=laptime,
                e1_mean=float(ae1.mean()) if len(ae1) else np.nan,
                e1_max=float(ae1.max()) if len(ae1) else np.nan,
                lon_mean=float(ve.mean()) if len(ve) else np.nan,
                lon_max=float(ve.max()) if len(ve) else np.nan,
                viol_ay=viol_ay, viol_box=viol_box, box_max=box_max,
                viol_ell=viol_ell, viol_aym=viol_aym,
                comp_mean=float(comp.mean()) if len(comp) else np.nan,
                comp_p95=float(np.percentile(comp, 95)) if len(comp) else np.nan,
                comp_max=float(comp.max()) if len(comp) else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--out', default='results/lap_metrics.csv')
    ap.add_argument('--min_frames', type=int, default=300, help='이보다 적은 랩(엣지) 제외')
    ap.add_argument('--ay_max', type=float, default=AY_MAX)
    args = ap.parse_args()

    rs, dLa, dRa = load_dlr()

    # entries: (label, records) — 단일파일+다중lap이면 lap별 분리, 아니면 파일별
    entries = []
    if len(args.logs) == 1:
        d = json.load(open(args.logs[0])); recs = d.get('log', d) if isinstance(d, dict) else d
        laps = sorted(set(int(r.get('lap', 0)) for r in recs))
        if len(laps) > 1:
            for lap in laps:
                entries.append((f'lap{lap}', [r for r in recs if int(r.get('lap', 0)) == lap]))
        else:
            entries.append((os.path.splitext(os.path.basename(args.logs[0]))[0], recs))
    else:
        for f in args.logs:
            d = json.load(open(f)); recs = d.get('log', d) if isinstance(d, dict) else d
            entries.append((os.path.splitext(os.path.basename(f))[0], recs))

    entries = [(l, r) for l, r in entries if len(r) >= args.min_frames]
    if not entries:
        raise SystemExit('유효 랩 없음 (min_frames 확인)')

    rows = []
    for lab, recs in entries:
        m = metrics(recs, rs, dLa, dRa, args.ay_max); m['label'] = lab; rows.append(m)

    hdr = (f'{"lap":>8} {"time":>6} {"e1_m":>6} {"e1_x":>6} {"lon_m":>6} {"lon_x":>6} '
           f'{"ay%":>6} {"box%":>6} {"ell%":>6} {"aym%":>6} {"cmp_m":>6} {"cmp_x":>7}')
    print('\n' + hdr); print('-' * len(hdr))
    for m in rows:
        f = lambda x: f'{x:6.2f}' if np.isfinite(x) else '   nan'
        print(f'{m["label"]:>8} {m["laptime"]:>6.1f} {f(m["e1_mean"])} {f(m["e1_max"])} '
              f'{f(m["lon_mean"])} {f(m["lon_max"])} {f(m["viol_ay"])} {f(m["viol_box"])} '
              f'{f(m["viol_ell"])} {f(m["viol_aym"])} {f(m["comp_mean"])} {m["comp_max"]:>7.1f}')
    print('-' * len(hdr))

    print(f'\n=== {len(rows)}랩 mean ± std ===')
    for key, name, unit in [
            ('laptime', '1. laptime', 's'),
            ('e1_mean', '2. lateral mean', 'm'), ('e1_max', '   lateral max', 'm'),
            ('lon_mean', '3. longitud mean', 'm/s'), ('lon_max', '   longitud max', 'm/s'),
            ('viol_ay', '4. kin ay 위반', '%'), ('viol_box', '5. box 이탈', '%'),
            ('viol_ell', '6. friction 위반', '%'), ('viol_aym', '7. measured ay 위반', '%'),
            ('comp_mean', '8. 연산 mean', 'ms'), ('comp_p95', '   연산 p95', 'ms'),
            ('comp_max', '   연산 max', 'ms')]:
        vals = [m[key] for m in rows if np.isfinite(m[key])]
        if vals:
            print(f'  {name:22}: {np.mean(vals):8.3f} ± {np.std(vals):6.3f} {unit}')
        else:
            print(f'  {name:22}: nan')

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fields = ['label', 'n', 'laptime', 'e1_mean', 'e1_max', 'lon_mean', 'lon_max',
              'viol_ay', 'viol_box', 'box_max', 'viol_ell', 'viol_aym',
              'comp_mean', 'comp_p95', 'comp_max']
    with open(args.out, 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=fields); w.writeheader()
        for m in rows: w.writerow({k: m[k] for k in fields})
    print(f'\nCSV 저장: {args.out}')


if __name__ == '__main__':
    main()
