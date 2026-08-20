#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validate_dataset.py — 수집 데이터셋 유효성(유사도) 판정
================================================================================
"유사한지"를 시나리오 종류별로 다르게 판정:
  • Normal   : gate 로그와 궤적/거동 일치 (수집 파이프라인 재현 충실도)
  • 교란(perturbation): 궤적은 달라도 됨 → ①제약만족 ②라인복귀(e1→0) 판정

공통 핵심 = 제약만족: 모든 저장 프레임이
  ①|kin_ay|≤ay_max  ②|δ|≤funnel(v)  ③e1∈코리도어[-dR,dL]  이면 valid expert 데이터.

사용:  python validate_dataset.py --data test_ds
       python validate_dataset.py --data mpc_frenet_dataset --log mpc_timing_log.json
================================================================================
"""
import json, gzip, argparse, shutil
from pathlib import Path
import numpy as np


def frenet_e1(px, py, rxy, ryaw):
    """ego(px,py) → 최근접 raceline 좌법선 부호거리 e1, idx."""
    j = int(np.argmin((rxy[:, 0] - px) ** 2 + (rxy[:, 1] - py) ** 2))
    dx, dy = px - rxy[j, 0], py - rxy[j, 1]
    e1 = -np.sin(ryaw[j]) * dx + np.cos(ryaw[j]) * dy   # 좌법선=(-sinψ,cosψ)
    return e1, j


def delete_frames(rt, stems):
    """route에서 지정 stem 프레임 파일 삭제 (measurements/mpc_gt/boxes)."""
    for sub in ('measurements', 'mpc_gt', 'boxes'):
        for st in stems:
            fp = rt / sub / f'{st}.json.gz'
            if fp.exists():
                fp.unlink()


def renumber_route(rt):
    """남은 프레임을 0000.. 연속 재번호 (세 하위폴더 동일 stem 유지)."""
    survivors = sorted(p.name.split('.')[0] for p in (rt / 'measurements').glob('*.json.gz'))  # .stem 이중확장자 버그 회피
    for sub in ('measurements', 'mpc_gt', 'boxes'):
        d = rt / sub
        for new_i, st in enumerate(survivors):
            src = d / f'{st}.json.gz'; dst = d / f'{new_i:04d}.json.gz'
            if src.exists() and src != dst:
                src.rename(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='test_ds')
    ap.add_argument('--raceline', default='routes/track01_centerline_mincurv_latest_ggv17.pkl')
    ap.add_argument('--boundary', default='routes/track01_boundary_only.pkl')
    ap.add_argument('--log', default='mpc_timing_log.json', help='Normal 궤적비교용 gate 로그')
    ap.add_argument('--wheelbase', type=float, default=2.6324)
    ap.add_argument('--ay_max', type=float, default=20.6)   # NMPC 정합 (frenet_mpc ay_max=20.6)
    ap.add_argument('--ax_fric', type=float, default=20.6, help='마찰원 종방향 반경 (ellipse 체크, NMPC ax_fric 정합)')
    ap.add_argument('--ellipse_check', action='store_true',
                    help='friction ellipse 체크: (a/ax_fric)²+(ay/ay_max)²≤1 (NMPC ellipse ON 데이터셋용)')
    ap.add_argument('--tol_ellipse', type=float, default=0.05, help='ellipse 위반 여유')
    ap.add_argument('--half_width', type=float, default=1.0309, help='반차폭(hw) — 4-corner 박스 트랙이탈 판정 = 수집 corner MPC 제약과 동일')
    ap.add_argument('--half_length', type=float, default=2.2675, help='반차장 (4-corner box 트랙이탈 판정용)')
    ap.add_argument('--corner_check', action='store_true',
                    help='MPC 4-corner와 동일 트랙체크: box 코너(e1±hl·sin(e2)±hw·cos(e2)) vs raceline→벽. corner expert 데이터셋용')
    ap.add_argument('--body_tol', type=float, default=0.05,
                    help='차체이탈 무시 여유(m) — 정확 e1 저장시 수치오차만 흡수(0.05). 노이즈 재계산시 0.1 권장')
    ap.add_argument('--sat_thresh', type=float, default=0.9,
                    help='δ saturation 판정: util>이 값이면 제약 near-active')
    ap.add_argument('--tol_ay', type=float, default=0.5, help='kin_ay 위반 여유(m/s²)')
    ap.add_argument('--tol_deg', type=float, default=0.5, help='δ funnel 위반 여유(°)')
    ap.add_argument('--settle', type=float, default=0.7, help='복귀 판정 |e1| 목표(m)')
    ap.add_argument('--fc_max', type=float, default=1.0, help='FC>이 값 = 오염(삭제 대상)')
    ap.add_argument('--spawn_keep', type=int, default=40,
                    help='앞 N프레임 트랙이탈은 스폰 교란 아티팩트로 보존(삭제 안 함)')
    ap.add_argument('--delete', action='store_true',
                    help='불량 프레임(infeasible·제약위반·트랙이탈·FC>1) 파일 삭제(후처리 정리)')
    ap.add_argument('--renumber', action='store_true',
                    help='--delete 후 남은 프레임 0000.. 연속 재번호')
    ap.add_argument('--drop_route', action='store_true',
                    help='트랙 밖으로 나간(복구 실패/실주행이탈 과다) 시나리오 route 통째 제거')
    ap.add_argument('--exit_max_frames', type=int, default=5,
                    help='주행 중 트랙이탈이 이 프레임 초과면 route 제외')
    ap.add_argument('--exit_max_over', type=float, default=0.5,
                    help='주행 중 차체가 벽을 이 값(m) 초과로 넘으면 route 제외')
    ap.add_argument('--spawn_exit_max', type=int, default=0,
                    help='스폰이탈이 이 프레임 초과면 route 통째 제외 (0=스폰이탈 있으면 무조건 제외)')
    ap.add_argument('--infeas_max_route', type=int, default=9,
                    help='infeasible이 이 프레임 초과인 route 통째 제외 (fallback 비중 큼→품질↓)')
    ap.add_argument('--min_lap_frac', type=float, default=0.0,
                    help='랩 완주율 하한 (0=끔). 주행거리/트랙길이 < 이 값이면 미완주로 route 드롭 (예: 0.9)')
    args = ap.parse_args()

    L, AY = args.wheelbase, args.ay_max
    from mpc_race_controller_track_AMG import load_raceline
    from boundary_dist import compute_dlr
    import pickle as _pk
    rl, _ = load_raceline(args.raceline, v_max=70.0)
    rxy = np.array([[w['x'], w['y']] for w in rl])
    ryaw = np.array([w['yaw'] for w in rl])
    track_len = float(np.sum(np.hypot(np.diff(rxy[:, 0]), np.diff(rxy[:, 1]))) +
                      np.hypot(rxy[0, 0] - rxy[-1, 0], rxy[0, 1] - rxy[-1, 1]))   # 트랙 총길이(닫힌루프)
    dL, dR = compute_dlr(rl, args.boundary)
    # 실제 트랙(center+width) — 트랙이탈 판정용 (compute_dlr 부정확 → 실제 벽으로)
    _bd = _pk.load(open(args.boundary, 'rb'))
    cen = np.array(_bd['center']); wln = np.array(_bd['width_left']); wrn = np.array(_bd['width_right'])

    log_xy = None
    if Path(args.log).exists():
        lg = json.load(open(args.log))
        log_xy = np.array([[r['x'], r['y']] for r in lg])

    routes = sorted(Path(args.data).glob('route_*'))
    print('=' * 78)
    print(f'  데이터셋 검증: {args.data}  ({len(routes)} routes, ay_max={AY})')
    print('=' * 78)
    hw = args.half_width
    hl_len = args.half_length
    mode = '🗑 삭제모드' if args.delete else '🔍 감사모드'
    print(f'{"route":<11}{"scenario":<15}{"fr":>6} {"제약(ay/δ/el)":>10} '
          f'{"δsat%(>90/max)":>14} {"주행이탈(중심/차체)":>18} {"infeas":>7} {"삭제":>6} '
          f'{"e1시작→정착":>12} {"판정":>5}')
    print('-' * 104)

    n_valid = 0; n_empty = 0; tot_del = 0; n_dropped = 0
    for rt in routes:
        gts = sorted((rt / 'mpc_gt').glob('*.json.gz'))
        mss = sorted((rt / 'measurements').glob('*.json.gz'))
        if not gts:
            print(f'{rt.name:<11}{"(빈 route)":<15}{0:>6}  — 실패/미완주 스킵')
            n_empty += 1; continue

        desc = '?'; e1s = []; Cxy = []
        n_inf = vay = vd = vell = out_c = out_b = out_spawn = n_fcbad = 0
        max_over = 0.0; util = []; bad_stems = []
        for fi, (g, m) in enumerate(zip(gts, mss)):
            G = json.load(gzip.open(g)); M = json.load(gzip.open(m))
            desc = M.get('scenario', '?'); stem = g.name.split('.')[0]   # '.json.gz' 이중확장자: .stem='0005.json'이라 삭제경로 틀림 → 첫 토큰만
            feasible = M.get('feasible', G.get('feasible', True))
            px, py = M['pos_global'][0], M['pos_global'][1]; v = M['speed']
            # 정확 e1/경계: 수집 저장값 우선(컨트롤러 arc-length), 없으면 위치서 재계산(노이즈)
            if M.get('e1') is not None and M.get('d_left') is not None:
                e1 = M['e1']; dLj = M['d_left']; dRj = M['d_right']
            else:
                e1, j = frenet_e1(px, py, rxy, ryaw); dLj = dL[j]; dRj = dR[j]
            e1s.append(e1); Cxy.append((px, py))
            bad = False
            # infeasible(미수렴)은 fallback (a,δ) 라벨 보존 → 카운트만, 삭제 안 함(연속성 유지)
            if not feasible:
                n_inf += 1
            # ①② 제약(ay / δ funnel): 라벨(delta) 있으면 검사(fallback 포함). 라벨 없으면 삭제
            if 'delta' not in G:
                bad = True
            else:
                delta = G['delta']
                flim = np.arctan(AY * L / max(v, 0.1) ** 2)     # 속도의존 δ 한계(funnel)
                util.append(abs(delta) / flim)                  # δ 활용률
                if abs(v ** 2 * np.tan(delta) / L) > AY + args.tol_ay:
                    vay += 1; bad = True
                if abs(delta) > flim + np.radians(args.tol_deg):
                    vd += 1; bad = True
                if args.ellipse_check:      # 마찰원: (a/ax_fric)²+(ay/ay_max)²≤1 (NMPC와 동일)
                    ay_kin = v ** 2 * np.tan(delta) / L
                    a_lab = float(G.get('acceleration', 0.0))
                    if (a_lab / args.ax_fric) ** 2 + (ay_kin / AY) ** 2 > 1.0 + args.tol_ellipse:
                        vell += 1; bad = True
            # ③ 트랙이탈
            if args.corner_check:
                # MPC 4-corner와 동일: box 코너(e1 ± hl·sin(e2) ± hw·cos(e2))가 raceline→벽 안?
                e2v = float(M.get('e2', 0.0))
                ext = hl_len * abs(np.sin(e2v)) + hw * abs(np.cos(e2v))     # box 최대 횡확장(방향 반영)
                over = max((e1 + ext) - dLj, (-e1 + ext) - dRj)            # 바깥 코너가 벽 넘은 양
                exit_b = (over > args.body_tol)                            # box 코너 벽 밖 = MPC 위반과 동일
                exit_c = (e1 > dLj + args.body_tol) or (e1 < -dRj - args.body_tol)  # center가 벽 밖
            else:
                # 기존: 실제 트랙(center+width) pos 기준 (e2·길이 미반영)
                jc = int(np.argmin((cen[:, 0] - px) ** 2 + (cen[:, 1] - py) ** 2))
                dc = float(np.hypot(cen[jc, 0] - px, cen[jc, 1] - py))   # 중심선서 거리
                wmin = min(float(wln[jc]), float(wrn[jc]))
                exit_c = (dc > wmin + args.body_tol)                    # 중심이 실제 벽 밖
                over = dc + hw - wmin                                   # 차체가 벽 넘은 양(음수=여유)
                exit_b = (over > args.body_tol)                         # 차체가 실제 벽 밖
            if exit_c or exit_b:
                bad = True                                     # 트랙 밖 프레임은 삭제 (스폰이든 주행이든)
                if fi >= args.spawn_keep:
                    if exit_c: out_c += 1                       # 주행이탈 → route-drop 판정에 반영
                    if exit_b: out_b += 1; max_over = max(max_over, over)
                else:
                    out_spawn += 1                             # 스폰 이탈(삭제됨, route는 안 drop)
            # ④ FC>1 — 판정 제외 (측정그립 휴리스틱, 실제 제약위반 아님). 정보용 카운트만
            fc = M.get('fc')
            if fc is not None and fc > args.fc_max:
                n_fcbad += 1
            if bad:
                bad_stems.append(stem)

        e1s = np.array(e1s); nfr = len(e1s)
        Cxy_a = np.array(Cxy)                                   # 랩완주 판정용 주행거리
        traveled = float(np.sum(np.hypot(np.diff(Cxy_a[:, 0]), np.diff(Cxy_a[:, 1])))) if len(Cxy_a) > 1 else 0.0
        lap_frac = traveled / track_len if track_len > 0 else 1.0
        lap_incomplete = (args.min_lap_frac > 0) and (lap_frac < args.min_lap_frac)
        e1_start = e1s[0]
        e1_settle = float(np.mean(np.abs(e1s[int(nfr * 0.8):])))
        um = max(util) * 100 if util else 0.0                           # 최대 활용률
        sat = float(np.mean(np.array(util) > args.sat_thresh) * 100) if util else 0.0  # 한계근처 비율

        is_nominal = abs(e1_start) < 0.3
        recover_ok = (e1_settle < args.settle) or (e1_settle < abs(e1_start) * 0.5)
        clean_ok = (len(bad_stems) == 0)

        # ── route 제외 판정: 트랙 밖으로 나간 시나리오 (통째 제거 대상) ──
        driving_exit = out_c + out_b                       # 스폰 이후 실주행 이탈
        route_offtrack = ((driving_exit > args.exit_max_frames) or
                          (max_over > args.exit_max_over) or (not recover_ok) or
                          (out_spawn > args.spawn_exit_max) or       # 스폰이 트랙밖서 시작
                          (n_inf > args.infeas_max_route) or         # infeasible 과다(품질↓)
                          lap_incomplete)                            # 랩 미완주 (중간 실패/stuck)
        # (2026-08 수정) len(bad_stems)>0 조건 제거: 완주+복귀 route가 불량프레임 1개로 통째 삭제되던 것 방지.
        #   불량프레임은 --delete가 프레임단위로 정리(route 보존). route-drop은 진짜 실패(미완주·안복귀·infeasible과다·이탈과다)만.
        # valid = 복구 + 주행중 트랙유지. (infeasible 등 삭제프레임은 정리만, valid 안 막음)
        valid = not route_offtrack

        # ── 후처리: route 통째 제거 우선, 아니면 프레임 삭제 ──
        ndel = len(bad_stems); dropped = False
        if args.drop_route and route_offtrack:
            shutil.rmtree(rt); dropped = True; n_dropped += 1
        elif args.delete and ndel:
            delete_frames(rt, bad_stems)
            if args.renumber:
                renumber_route(rt)
            tot_del += ndel

        extra = ''
        if is_nominal and log_xy is not None:
            C = np.array(Cxy)
            dmin = np.array([np.min((log_xy[:, 0] - cx) ** 2 + (log_xy[:, 1] - cy) ** 2) ** 0.5
                             for cx, cy in C])
            extra = f' 로그차 {dmin.mean():.2f}m'

        if valid:
            n_valid += 1
        mark = '🗑제외' if dropped else ('✅' if valid else '❌')
        inf_str = f'{n_inf}!' if n_inf > args.infeas_max_route else f'{n_inf}'  # ! = 초과(route제외)
        print(f'{rt.name:<11}{desc:<15}{nfr:>6} {f"{vay}/{vd}/{vell}":>10} '
              f'{f"{sat:.0f}%/{um:.0f}":>14} {f"{out_c}/{out_b}":>18} {inf_str:>7} {ndel:>6} '
              f'{e1_start:+.2f}→{e1_settle:.2f} {mark:>4}{extra}')

    print('-' * 104)
    acts = []
    if args.drop_route: acts.append(f'route {n_dropped}개 제외')
    if args.delete: acts.append(f'프레임 {tot_del}개 삭제')
    kept_word = ' + '.join(acts) if acts else f'{mode}(정리 안 함)'
    print(f'  전체: {n_valid}/{len(routes) - n_empty} valid (빈 route {n_empty}개) — {kept_word}')
    if args.drop_route:
        print(f'  route 제외 기준: 주행이탈>{args.exit_max_frames}프레임 or 차체초과>{args.exit_max_over}m or 복구실패')
    print(f'  판정(valid): 복귀(|e1|<{args.settle}m) + 주행이탈0(중심&차체,반폭{hw}m). FC는 판정 제외(정보용)')
    print(f'  삭제프레임 = 트랙이탈(스폰+주행) + 제약위반(ay/δ) + 라벨없음. infeasible은 fallback라벨로 보존, FC 제외')
    print(f'  스폰이탈 = 앞{args.spawn_keep}프레임 트랙이탈 → 프레임 삭제(단 route는 drop 안 함)')
    print(f'  차체이탈 여유 {args.body_tol}m (측정노이즈 흡수 — 트랙 위 스폰은 이탈 아님)')
    print(f'  δsat% = |δ|>funnel한계의 {args.sat_thresh*100:.0f}% 인 프레임 비율 (제약이 얼마나 자주 active)')
    print('=' * 104)


if __name__ == '__main__':
    main()
