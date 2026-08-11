#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phaseB: dynamic bicycle 파라미터 확정 — multi-test 식별.
  Cf : skidpad 정상원선회로 식별 (front slip 관측가능, ~200 kN 견고)
  Cr : step-steer 과도기동에 fit (rear slip은 정상원선회서 관측 안 됨 → 정석적으로 과도시험서)
CARLA step-steer yaw rate에 Cr(과 선택적 Iz) 을 맞춰 저장 → cf_cr_calibrated.json"""
import json, os, numpy as np, models

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
CF_SKIDPAD = 200000.0   # skidpad 직접/balance 모두 ~200 (front 관측가능)


def main():
    log = json.load(open(os.path.join(RES, 'step_steer_carla.json')))
    P = models.load_params(RES)
    pre = [r for r in log if r['delta_rad'] == 0.0]
    if len(pre) >= 3:
        P['drag_k'] = max(0.0, -np.mean([r['ax_body'] for r in pre]) / np.mean([r['v'] for r in pre])**2)
    crc = np.array([r['yaw_rate'] for r in log])
    Iz0 = P['m'] * P['lf'] * P['lr']

    best = None                                    # Cr·Iz 2D 그리드 (yaw_rate 전구간 RMSE 최소)
    for Cr in np.arange(50000, 150001, 2000):      #   Cr: 정상상태 understeer
        for Iz in np.arange(600, 4001, 100):       #   Iz: 과도 상승·오버슈트
            Pc = dict(P); Pc['Cf'] = CF_SKIDPAD; Pc['Cr'] = Cr; Pc['Iz'] = Iz
            s = models.sim_dynamic(log, Pc)
            rmse = np.sqrt(np.mean((s['yaw_rate'] - crc)**2))
            if best is None or rmse < best[1]:
                best = (Cr, rmse, Iz)
    Cr, rmse, Iz0 = best
    Kus = (P['m']/P['L']) * (P['lr']/CF_SKIDPAD - P['lf']/Cr)
    out = dict(Cf=CF_SKIDPAD, Cr=float(Cr), Iz=float(Iz0),
               m=P['m'], lf=P['lf'], lr=P['lr'], L=P['L'], Kus=float(Kus),
               method='Cf=skidpad, Cr=calibrated to step-steer', yaw_rmse=float(rmse))
    json.dump(out, open(os.path.join(RES, 'cf_cr_calibrated.json'), 'w'), indent=2)
    print(f"  Cf = {CF_SKIDPAD/1e3:.0f} kN (skidpad, front 관측가능)")
    print(f"  Cr = {Cr/1e3:.0f} kN (step-steer 보정, rear 관측불가)")
    print(f"  Kus = {Kus:.2e}  |  yaw RMSE = {rmse:.4f} rad/s")
    print(f"  ✅ {RES}/cf_cr_calibrated.json  (models.py 가 우선 사용)")


if __name__ == '__main__':
    main()
