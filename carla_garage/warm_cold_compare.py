#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NMPC warm-start 3종 연산시간 비교 (solve_ms 기준).
  A warm      : results/mpc_timing_log.json          (z0 shift + init_point yes; 기본)
  B noinit    : results/mpc_timing_log_noinit*.json  (WARM_INITPOINT=0; z0 shift + init_point no)
  C cold      : results/mpc_timing_log_cold*.json     (WARM_START=0; z0 cold + init_point no)
핵심지표 = median 뿐 아니라 **마감(100ms) 초과 스파이크 수** (spike 원인이 init_point인지 판별)."""
import json, os, sys, glob
import numpy as np

DL = 100.0   # 10Hz 마감


def latest(tag):
    """tag별 최신 로그. tag='' → warm(_noinit/_cold 제외)."""
    allf = sorted(glob.glob('results/mpc_timing_log*.json'), key=os.path.getmtime)
    if tag == '':
        fs = [f for f in allf if '_noinit' not in f and '_cold' not in f]
    else:
        fs = [f for f in allf if tag in f]
    return fs[-1] if fs else None


def stats(path, key='solve_ms'):
    if not path or not os.path.exists(path):
        return None
    d = json.load(open(path))
    a = np.array([r.get(key, r.get('mpc_time_ms', np.nan)) for r in d], float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return None
    return dict(n=len(a), median=float(np.median(a)), mean=float(a.mean()),
                p95=float(np.percentile(a, 95)), max=float(a.max()),
                miss=100.0 * float((a > DL).mean()), missn=int((a > DL).sum()))


def main():
    rows = [('A warm  (z0 shift+init yes)', latest('')),
            ('B noinit(z0 shift+init no )', latest('_noinit')),
            ('C cold  (z0 cold +init no )', latest('_cold'))]
    print("=" * 74)
    print("  NMPC warm-start 비교 (solve_ms)   ※ 핵심 = '마감초과'(스파이크)")
    print("=" * 74)
    print(f"  {'config':28s}{'median':>8s}{'p95':>8s}{'max':>8s}{'마감초과':>14s}")
    W = None
    for nm, p in rows:
        s = stats(p)
        if s is None:
            print(f"  {nm:28s}  (로그 없음)"); continue
        if nm.startswith('A'): W = s
        print(f"  {nm:28s}{s['median']:7.1f} {s['p95']:7.1f} {s['max']:7.1f}   {s['miss']:5.1f}% ({s['missn']}/{s['n']})")
    print("=" * 74)
    print("  해석: B에서 max·마감초과 줄면 → 스파이크는 init_point 탓(near-infeasible warm 신뢰)")
    print("        B에서도 스파이크 남으면 → 최난코너 본질. 둘 다 policy(항상 유계) 정당화.")


if __name__ == '__main__':
    main()
