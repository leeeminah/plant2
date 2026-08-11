#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""phaseB: 3개 차량모델 순방향(open-loop) 예측 — kinematic / improved / dynamic.
CARLA step-steer 로그의 초기상태 + δ(t) 를 공통입력으로 각 모델을 Euler 적분.
  kinematic : θ̇=v/L·tanδ,  v̇=a               (무슬립; a=0이면 v 일정)
  improved  : 위 + v̇=a − sinδ·Fyf/m           (NMPC 모델; Fyf=CARLA 측정 텔레메트리)
  dynamic   : 선형타이어 (vx,vy,r; Fyf=Cf·αf, Fyr=Cr·αr, slip angle)
각 모델 반환 dict: t,x,y,yaw,v,yaw_rate,ay  (ay=lateral accel, 비교지표)."""
import json, os, numpy as np

DEF = dict(m=2380.0, L=2.63243, lf=0.71622, lr=1.91622, max_steer=1.22173,   # skidpad param(실측 AMG)
           Cf=160000.0, Cr=160000.0, Iz=None,   # Cf/Cr 는 identify_cf_cr.py로 교체, Iz 는 m·lf·lr 근사
           drag_k=0.0)   # 공력+구름 2차저항 v̇=−k·v² (0=off; plot_compare가 직진구간서 식별해 주입)


def load_params(results_dir, cf=None, cr=None, Iz=None):
    """vehicle_params.json(수집 시 덤프) + 식별값 → 모델 파라미터. 파일 없으면 DEF."""
    p = dict(DEF)
    vpath = os.path.join(results_dir, 'vehicle_params.json')
    if os.path.exists(vpath):
        vp = json.load(open(vpath))
        p['m'] = vp['mass']; p['L'] = vp.get('wheelbase_used', p['L'])
        p['max_steer'] = vp['max_steer_rad_front']
        W = vp['wheels']                                    # [FL,FR,RL,RR] world cm
        fr = np.mean([w['pos_cm'][:2] for w in W[:2]], axis=0) / 100.0
        rr = np.mean([w['pos_cm'][:2] for w in W[2:]], axis=0) / 100.0
        Lw = float(np.hypot(*(fr - rr)))
        comx = float(vp['center_of_mass'][0])               # 차량 로컬 전방(m), 원점≈축중앙 가정
        lf, lr = Lw/2 - comx, Lw/2 + comx
        if not (0.2 < lf < Lw and 0.2 < lr < Lw):
            lf = lr = Lw/2
        p['L'], p['lf'], p['lr'] = Lw, lf, lr
    for _fn in ('cf_cr_calibrated.json', 'cf_cr.json'):     # 보정본 우선(Cf=skidpad, Cr=step-steer fit)
        cfp = os.path.join(results_dir, _fn)
        if os.path.exists(cfp):
            c = json.load(open(cfp)); p['Cf'] = c['Cf']; p['Cr'] = c['Cr']
            if c.get('Iz'): p['Iz'] = c['Iz']
            break
    if cf is not None: p['Cf'] = cf
    if cr is not None: p['Cr'] = cr
    if Iz is not None: p['Iz'] = Iz
    if p['Iz'] is None: p['Iz'] = p['m'] * p['lf'] * p['lr']   # 근사
    return p


def _arr(log, k):
    return np.array([r[k] for r in log], float)


def sim_kinematic(log, P, dt=None):
    t = _arr(log, 't'); dt = dt or (t[1]-t[0])
    x, y, th, v = log[0]['x'], log[0]['y'], log[0]['yaw'], log[0]['v']
    L = P['L']; kd = P.get('drag_k', 0.0); out = {k: [] for k in ('t','x','y','yaw','v','yaw_rate','ay')}
    for r in log:
        d = r['delta_rad']; rr = (v/L)*np.tan(d)
        for k, val in zip(out, (r['t'], x, y, th, v, rr, v*rr)): out[k].append(val)
        x += dt*np.cos(th)*v; y += dt*np.sin(th)*v; th += dt*rr
        v += dt*(0.0 - kd*v*v)                                     # a=0, 공력drag만
    return {k: np.array(v_) for k, v_ in out.items()}


def sim_improved(log, P, dt=None):
    """kinematic + v̇ = a − sinδ·Fyf/m (Fyf=측정). a_cmd=0(coast)."""
    t = _arr(log, 't'); dt = dt or (t[1]-t[0])
    x, y, th, v = log[0]['x'], log[0]['y'], log[0]['yaw'], log[0]['v']
    L, m = P['L'], P['m']; kd = P.get('drag_k', 0.0); out = {k: [] for k in ('t','x','y','yaw','v','yaw_rate','ay')}
    for r in log:
        d = r['delta_rad']; rr = (v/L)*np.tan(d)
        for k, val in zip(out, (r['t'], x, y, th, v, rr, v*rr)): out[k].append(val)
        x += dt*np.cos(th)*v; y += dt*np.sin(th)*v; th += dt*rr
        v += dt*(0.0 - np.sin(d)*r['Fyf']/m - kd*v*v)             # improved 핵심항(−sinδ·Fyf/m) + 공력drag
    return {k: np.array(v_) for k, v_ in out.items()}


def sim_dynamic(log, P, dt=None):
    """선형타이어 dynamic bicycle. a_cmd=0(Fx=0)."""
    t = _arr(log, 't'); dt = dt or (t[1]-t[0])
    m, Iz, lf, lr = P['m'], P['Iz'], P['lf'], P['lr']; Cf, Cr = P['Cf'], P['Cr']; kd = P.get('drag_k', 0.0)
    x, y, psi = log[0]['x'], log[0]['y'], log[0]['yaw']
    vx = max(log[0]['v'], 1.0); vy = log[0].get('vy_body', 0.0); r = log[0].get('yaw_rate', 0.0)
    out = {k: [] for k in ('t','x','y','yaw','v','yaw_rate','ay')}
    for rr_ in log:
        d = rr_['delta_rad']; vxs = max(vx, 1.0)
        af = d - np.arctan((vy + lf*r)/vxs); ar = -np.arctan((vy - lr*r)/vxs)
        Fyf, Fyr = Cf*af, Cr*ar
        ay = (Fyr + Fyf*np.cos(d))/m                               # body lateral accel = v̇y + r·vx
        for k, val in zip(out, (rr_['t'], x, y, psi, np.hypot(vx,vy), r, ay)): out[k].append(val)
        vx_d = (0.0 - Fyf*np.sin(d))/m + r*vy - kd*vx*np.hypot(vx, vy)   # Fx=0, 공력drag(−k·vx·v)
        vy_d = ay - r*vx
        r_d  = (lf*Fyf*np.cos(d) - lr*Fyr)/Iz
        x += dt*(vx*np.cos(psi) - vy*np.sin(psi)); y += dt*(vx*np.sin(psi) + vy*np.cos(psi))
        psi += dt*r; vx += dt*vx_d; vy += dt*vy_d; r += dt*r_d
    return {k: np.array(v_) for k, v_ in out.items()}


MODELS = {'kinematic': sim_kinematic, 'improved': sim_improved, 'dynamic': sim_dynamic}


if __name__ == '__main__':
    import sys
    RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    logp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, 'step_steer_carla.json')
    if not os.path.exists(logp):
        print(f"CARLA 로그 없음: {logp}\n  → collect_step_steer.py 먼저 (CARLA 필요). 파라미터 기본값:")
        print(f"  {load_params(RES)}"); sys.exit(0)
    log = json.load(open(logp)); P = load_params(RES)
    print(f"파라미터: m={P['m']:.0f} L={P['L']:.2f} lf={P['lf']:.2f} lr={P['lr']:.2f} "
          f"Cf={P['Cf']:.0f} Cr={P['Cr']:.0f} Iz={P['Iz']:.0f}")
    for nm, fn in MODELS.items():
        s = fn(log, P)
        print(f"  {nm:10s}: 최종 v={s['v'][-1]:.1f} yaw_rate={s['yaw_rate'][-1]:.3f} ay={s['ay'][-1]:.1f}")
