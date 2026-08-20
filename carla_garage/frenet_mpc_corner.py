#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frenet_mpc.py  —  Frenet 오차동역학 kinematic NMPC (정우철 e1/e2 구조)
================================================================================
상태:  x = [s, e1, e2, v]        입력: u = [a, δ]
동역학 (kinematic Frenet, Euler):
    ṡ  = v·cos(e2)                    # 초기 구현은 1/(1−e1·κ) 생략
    ė1 = v·sin(e2)
    ė2 = (v/L)·tan(δ) − κ(s)·ṡ         # = ψ̇ − ψ̇_ref
    v̇  = a
비용:  J = Σ_k [ q1·e1² + q2·e2² + q3·(v − v_ref(s))² ] + u'Ru + Δu 페널티  (+ 종단)
제약:
    δ 깔때기 :  |v²·tan(δ)/L| ≤ ay_max          # ay 제약 = 속도종속 δ 제약 (hard)
    바운더리 :  −(d_right − margin) ≤ e1 ≤ (d_left − margin)
    조향상한 :  |δ| ≤ δ_max
    입력/속도:  a∈[a_min,a_max], v∈[v_min,v_max]

★ 부호 규약 (반드시 고정) ★
    e1 : raceline 기준 횡방향 오차, 진행방향 **좌측 +, 우측 −**
    e2 : heading 오차 ψ − ψ_ref, atan2(sin,cos)로 wrap
    κ(s): raceline 곡률, **좌회전(반시계) +**  (pkl 부호 = CommonRoad 규약, B3에서 실측 검증)
    → e1 좌+ 와 κ 좌+ 가 정합적이어야 ė2 의 −κ·ṡ 항 부호가 맞음.

κ(s), v_ref(s) 는 raceline 에서 CasADi interpolant 로 생성(closed loop → s wrap = fmod).
================================================================================
"""
import numpy as np
import casadi as ca


class FrenetMPCOptimizer:
    def __init__(self, config, raceline):
        # ── 차량/MPC 파라미터 ──
        self.L        = config.get('wheelbase', 2.6324)
        self.N        = config.get('horizon', 10)
        self.dt       = config.get('dt', 0.1)
        self.delta_max = config.get('delta_max', np.deg2rad(70.0))
        self.a_min    = config.get('a_min', -20.0)
        self.a_max    = config.get('a_max', 13.0)
        self.v_min    = config.get('v_min', 0.0)
        self.v_max    = config.get('v_max', 60.0)
        self.ay_max   = config.get('ay_max', 20.6)          # A1 실측 δ깔때기 한계
        self.use_ellipse = config.get('friction_ellipse', False)   # ax-ay 결합(마찰원) 제약 on/off
        self.ax_fric  = config.get('ax_fric', self.ay_max)         # 마찰원 반경(종방향). 기본=ay_max(대칭 원)
        # 바운더리 (대칭 등폭이면 d_left=d_right). margin = 차폭/2 + 여유
        self.d_left   = config.get('d_left', 5.7)
        self.d_right  = config.get('d_right', 5.7)
        self.margin   = config.get('margin', 1.2)           # 차폭2.0/2 + 0.2 여유
        # 바운더리 모드: 'hard'(부등식 제약)｜'off'(제약없음, 이탈 관찰용)
        self.boundary_mode = config.get('boundary_mode', 'hard')
        # ── 4-corner 바운더리: 차량 사각형 4코너를 트랙 안에 (방향 e2 반영, 하드) ──
        #   corner_boundary=False면 기존 center+margin(2제약/step)과 동일
        self.corner_boundary = config.get('corner_boundary', False)
        self.car_hl = config.get('car_half_length', 2.2675)  # 차 길이/2 (AMG racecar 실측, 전장 4.535m)
        self.car_hw = config.get('car_half_width', 1.0309)   # 차 폭/2 (실측, 전폭 2.062m)
        self.corner_buf = config.get('corner_buffer', 0.0)  # 코너 안전여유 (0=풀트랙, 벽 딱 붙는 것까지 허용)
        self.skip_k0 = config.get('skip_k0_boundary', True)  # boundary k=0(측정상태) 스킵=recursive feasibility. False면 k=0 포함(infeasible 비교용)
        # 가중치
        self.q1 = config.get('q_e1', 30.0)     # 횡오차
        self.q2 = config.get('q_e2', 30.0)     # heading오차
        self.q3 = config.get('q_v',  1.0)      # 속도추종
        self.r_a  = config.get('r_a', 0.04)
        self.r_d  = config.get('r_delta', 20.0)   # δ 크기 페널티 (저속 과조향 방지 — 1.0은 발산)
        self.rd_a = config.get('rd_a', 1.0)   # Δa 페널티
        self.rd_d = config.get('rd_delta', 1.0)  # Δδ 페널티 (조향 평활화)
        self.qf_scale = config.get('qf_scale', 10.0)  # 종단 가중 배수
        self.discount = config.get('discount_rate', 1.0)
        self.max_iter = config.get('max_iter', 100)   # IPOPT 반복한도 (미수렴 방지)
        self.solve_tol = config.get('tol', 1e-4)       # 수렴 허용오차 (검증 expert와 동일 1e-4)
        # ── 수렴 가속: 타이트 코너서 optimal 못 찍고 헤매는 것 방지 ──
        #   feasible+acceptable 점 나오면 빨리 받아들임 → "Max_Iter 미수렴 flag" 제거 (해는 이미 존재)
        self.mu_strategy    = config.get('mu_strategy', 'adaptive')  # ill-cond 코너 수렴↑
        self.acceptable_iter = config.get('acceptable_iter', 8)      # 이만큼 acceptable 유지되면 수락
        self.acc_tol        = config.get('acceptable_tol', 1e-3)     # acceptable 최적성 허용
        self.acc_viol       = config.get('acceptable_constr_viol', 1e-4)  # acceptable 제약위반 허용

        self.use_warm_start = config.get('warm_start', True)   # False → cold z0(primal). _setup 전에 설정
        self.use_warm_initpoint = config.get('warm_init_point', self.use_warm_start)  # IPOPT init_point 독립제어(기본=warm_start)
        # ── raceline → κ(s), v_ref(s) interpolant (periodic) ──
        self._build_lookups(raceline, config)
        # ── NLP 구성 ──
        self._setup()
        self.prev_solution = None
        self.last_good = None      # 마지막 성공 해 (infeasible fallback용)

    # ------------------------------------------------------------------
    def _build_lookups(self, raceline, config):
        s   = np.array([wp['s'] for wp in raceline], float)
        kap = np.array([wp['curvature'] for wp in raceline], float)   # signed
        vrf = np.array([wp['velocity'] for wp in raceline], float)

        # ── v_ref 마진: 깔때기(ay_max)보다 보수적으로 캡 → 조향 보정 여유 확보 ──
        # v_ref=√(ay_max/κ)면 그 속도에서 깔때기가 곡선δ만 허용(여유 0) → 코너 infeasible.
        # factor로 코너속도를 낮춰(ay_ref=factor²·ay_max) 깔때기에 보정 여유를 남김.
        # fac = config.get('vref_margin', 0.85)   # 코너속도 안전계수 (0.85 → ay_ref≈0.72·ay_max)
        # v_curve = fac * np.sqrt(self.ay_max / np.maximum(np.abs(kap), 1e-4))
        # vrf = np.minimum(vrf, v_curve)
        # a_brake = 0.7 * abs(self.a_min)   # 캡 후 제동거리 재확보 (backward smoothing)
        # for i in range(len(s) - 2, -1, -1):
        #     ds = max(s[i + 1] - s[i], 1e-3)
        #     vrf[i] = min(vrf[i], np.sqrt(vrf[i + 1]**2 + 2 * a_brake * ds))
        # v_ref 스케일: 키네매틱 유효영역으로 코너속도 낮춤 (고속서 kin 과대 → 실제 언더스티어)
        vrf = vrf * config.get('vref_scale', 1.0)
        vrf = np.clip(vrf, self.v_min, self.v_max)   # GGV17 v_ref × scale
        # 단조 s 보장 + periodic wrap point 추가 (s=L 에 첫 값)
        L_track = float(s[-1] + np.hypot(raceline[0]['x'] - raceline[-1]['x'],
                                         raceline[0]['y'] - raceline[-1]['y']))
        s_ext   = np.concatenate([s, [L_track]])
        kap_ext = np.concatenate([kap, [kap[0]]])
        vrf_ext = np.concatenate([vrf, [vrf[0]]])
        # 중복 s 제거(interpolant는 strictly increasing 필요)
        keep = np.concatenate([[True], np.diff(s_ext) > 1e-6])
        s_ext, kap_ext, vrf_ext = s_ext[keep], kap_ext[keep], vrf_ext[keep]
        self.L_track = L_track
        self.kappa_of_s = ca.interpolant('kappa', 'linear', [s_ext.tolist()], kap_ext.tolist())
        self.vref_of_s  = ca.interpolant('vref',  'linear', [s_ext.tolist()], vrf_ext.tolist())
        # ── 트랙 바운더리 d_left(s)/d_right(s): boundary_pkl 있으면 법선교차 계산, 없으면 상수 ──
        bpkl = config.get('boundary_pkl', None)
        if bpkl:
            from boundary_dist import compute_dlr
            dl, dr = compute_dlr(raceline, bpkl)
            print(f"  [FrenetMPC] boundary d_left {dl.min():.1f}~{dl.max():.1f}, "
                  f"d_right {dr.min():.1f}~{dr.max():.1f} m (raceline→벽, 법선교차)")
        else:
            dl = np.full(len(s), self.d_left); dr = np.full(len(s), self.d_right)
        dl_ext = np.concatenate([dl, [dl[0]]])[keep]
        dr_ext = np.concatenate([dr, [dr[0]]])[keep]
        self.dleft_of_s  = ca.interpolant('dleft',  'linear', [s_ext.tolist()], dl_ext.tolist())
        self.dright_of_s = ca.interpolant('dright', 'linear', [s_ext.tolist()], dr_ext.tolist())
        print(f"  [FrenetMPC] track {L_track:.1f}m, |κ|max={np.max(np.abs(kap)):.4f} "
              f"(R_min={1/max(np.max(np.abs(kap)),1e-6):.1f}m), "
              f"v_ref {vrf.min():.1f}~{vrf.max():.1f} m/s")

    # ------------------------------------------------------------------
    def _dyn(self, x, u):
        s, e1, e2, v = x[0], x[1], x[2], x[3]
        a, delta = u[0], u[1]
        kap = self.kappa_of_s(ca.fmod(s, self.L_track))
        one_minus = ca.fmax(1.0 - e1 * kap, 0.1)     # Frenet 정확항: 곡선서 횡오프셋 보정 (0나눗셈 floor)
        sdot  = v * ca.cos(e2) / one_minus
        e1dot = v * ca.sin(e2)
        e2dot = (v / self.L) * ca.tan(delta) - kap * sdot
        vdot  = a
        return x + self.dt * ca.vertcat(sdot, e1dot, e2dot, vdot)

    def _setup(self):
        N = self.N
        X = ca.SX.sym('X', 4, N + 1)
        U = ca.SX.sym('U', 2, N)
        P = ca.SX.sym('P', 4)                 # 초기상태 [s,e1,e2,v]

        cost = 0
        g = [X[:, 0] - P]                     # 초기조건
        g_funnel = []                         # ay 제약 (부등식)
        g_ell    = []                         # 마찰원 결합제약 (ax-ay, 부등식)
        g_bound  = []                         # 트랙 바운더리 (s-종속 부등식)
        m = self.margin
        for k in range(N):
            s_k, e1_k, e2_k, v_k = X[0, k], X[1, k], X[2, k], X[3, k]
            a_k, d_k = U[0, k], U[1, k]
            sw = ca.fmod(s_k, self.L_track)
            vref_k = self.vref_of_s(sw)
            w = self.discount ** k
            cost += w * (self.q1 * e1_k**2 + self.q2 * e2_k**2
                         + self.q3 * (v_k - vref_k)**2)
            cost += self.r_a * a_k**2 + self.r_d * d_k**2
            # dynamics
            g.append(X[:, k + 1] - self._dyn(X[:, k], U[:, k]))
            # δ 깔때기 = ay 제약: a_lat = v²·tan(δ)/L
            ay_k = v_k**2 * ca.tan(d_k) / self.L
            g_funnel.append(ay_k)
            if self.use_ellipse:                          # 마찰원: (a/ax_fric)² + (ay/ay_max)² ≤ 1
                g_ell.append((a_k/self.ax_fric)**2 + (ay_k/self.ay_max)**2)
            # 트랙 바운더리 (하드) — k=0(현재 측정상태)은 제약 X: recursive feasibility
            #   측정상태가 이미 벽/buffer 넘어도(85%가 코너만 out) 다음 스텝서 복구계획 세우게 → spurious infeasible 제거
            if (not self.skip_k0) or (k >= 1):
                dl_k = self.dleft_of_s(sw); dr_k = self.dright_of_s(sw)
                if self.corner_boundary:
                    # 차량 사각형 4코너 횡위치를 트랙 안에 (방향 e2 반영):
                    #   e1_corner = e1 ± hl·sin(e2) ± hw·cos(e2)
                    hl, hw, b = self.car_hl, self.car_hw, self.corner_buf
                    se, ce = ca.sin(e2_k), ca.cos(e2_k)
                    g_bound.append( e1_k + hl*se + hw*ce - (dl_k - b))   # FL ≤ d_left
                    g_bound.append( e1_k - hl*se + hw*ce - (dl_k - b))   # RL ≤ d_left
                    g_bound.append(-e1_k - hl*se + hw*ce - (dr_k - b))   # FR ≥ −d_right
                    g_bound.append(-e1_k + hl*se + hw*ce - (dr_k - b))   # RR ≥ −d_right
                else:                                         # 기존 center+margin (2제약/step)
                    g_bound.append( e1_k - (dl_k - m))    # e1 ≤ d_left−m
                    g_bound.append(-e1_k - (dr_k - m))    # e1 ≥ −(d_right−m)
        # Δu 페널티
        for k in range(1, N):
            cost += self.rd_a * (U[0, k] - U[0, k-1])**2
            cost += self.rd_d * (U[1, k] - U[1, k-1])**2
        # 종단 비용
        s_N, e1_N, e2_N, v_N = X[0, N], X[1, N], X[2, N], X[3, N]
        vref_N = self.vref_of_s(ca.fmod(s_N, self.L_track))
        cost += self.qf_scale * (self.q1 * e1_N**2 + self.q2 * e2_N**2
                                 + self.q3 * (v_N - vref_N)**2)

        g_eq = ca.vertcat(*g)                 # 등식 (초기 + dynamics)
        g_fn = ca.vertcat(*g_funnel)          # 부등식 (ay)

        # ── 바운더리 모드 ──
        mode = self.boundary_mode
        if mode == 'off':                     # 제약 없음 (이탈 관찰용)
            g_bd = ca.SX.zeros(0); self.n_bd = 0
        else:                                 # 'hard': k=0 스킵 → (N-1)스텝, corner면 4·(N-1), 아니면 2·(N-1)
            g_bd = ca.vertcat(*g_bound)
            self.n_bd = (4 if self.corner_boundary else 2) * ((N - 1) if self.skip_k0 else N)

        g_el = ca.vertcat(*g_ell) if self.use_ellipse else ca.SX.zeros(0)
        self.n_el = N if self.use_ellipse else 0
        G = ca.vertcat(g_eq, g_fn, g_bd, g_el)
        Z = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))

        nlp = {'x': Z, 'f': cost, 'g': G, 'p': P}
        opts = {'ipopt.print_level': 0, 'ipopt.max_iter': self.max_iter,
                'ipopt.warm_start_init_point': ('yes' if self.use_warm_initpoint else 'no'), 'ipopt.tol': self.solve_tol,
                'ipopt.mu_strategy': self.mu_strategy,
                'ipopt.acceptable_iter': self.acceptable_iter,
                'ipopt.acceptable_tol': self.acc_tol,
                'ipopt.acceptable_constr_viol_tol': self.acc_viol,
                'print_time': 0}
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        self.n_eq = 4 * (N + 1)               # 초기(4) + dynamics(4N) = 4(N+1)
        self.n_fn = N                         # ay 부등식 개수

        # ── bounds ──
        # e1은 자유(±inf) — 바운더리는 s-종속 g_bound로 처리 (상수 박스 제거)
        lbx, ubx = [], []
        for _ in range(N + 1):   # states: s free, e1 free, e2 free, v box
            lbx += [-ca.inf, -ca.inf, -ca.inf, self.v_min]
            ubx += [ ca.inf,  ca.inf,  ca.inf, self.v_max]
        for _ in range(N):       # controls: a box, δ box
            lbx += [self.a_min, -self.delta_max]
            ubx += [self.a_max,  self.delta_max]
        self.lbx, self.ubx = lbx, ubx
        # g bounds: 등식 0 | ay 부등식 [-ay_max, ay_max] | 바운더리 부등식 [-inf, 0]
        self.lbg = [0.0]*self.n_eq + [-self.ay_max]*self.n_fn + [-ca.inf]*self.n_bd + [-ca.inf]*self.n_el
        self.ubg = [0.0]*self.n_eq + [ self.ay_max]*self.n_fn + [ 0.0]*self.n_bd + [ 1.0]*self.n_el
        bdesc = (f"4corner(hl={self.car_hl:.2f},hw={self.car_hw:.2f},buf={self.corner_buf} → {self.n_bd}제약)"
                 if self.corner_boundary else f"{mode}(margin={m} → {self.n_bd}제약)")
        print(f"  [FrenetMPC] N={N} dt={self.dt} ay_max={self.ay_max} "
              f"δ_max={np.rad2deg(self.delta_max):.0f}° boundary={bdesc} "
              f"ellipse={'ON(ax_fric=%.1f)' % self.ax_fric if self.use_ellipse else 'off'}")

    # ------------------------------------------------------------------
    def _cold_z0(self, x0):
        """warm start 버린 cold 초기추정: 현재상태 유지 + s 전진 + 0 입력."""
        N = self.N
        X0 = np.tile(x0.reshape(4, 1), (1, N + 1))
        X0[0, :] += np.arange(N + 1) * x0[3] * self.dt   # s 전진 추정 (x0[3]=v)
        return np.concatenate([X0.flatten(order='F'), np.zeros(2 * N)])

    def _solve_once(self, z0, x0):
        """초기추정 z0에서 1회 solve → (z, success, feasible_pt, (eq,fn,bd), status)."""
        sol = self.solver(x0=z0, lbx=self.lbx, ubx=self.ubx,
                          lbg=self.lbg, ubg=self.ubg, p=x0)
        success = bool(self.solver.stats()['success'])
        status  = self.solver.stats().get('return_status', '?')
        z  = np.array(sol['x']).flatten()
        # ── feasibility 판정: IPOPT success(=optimality 인증) 대신 실제 제약만족 검사 ──
        #   Max_Iter로 인증 못해도 dynamics≈0 & |ay|≤ay_max & 바운더리 안이면 채택 (expert엔 충분).
        gv = np.array(sol['g']).flatten()
        eq_res = float(np.max(np.abs(gv[:self.n_eq])))                             # dynamics+초기 잔차
        fn_res = (float(np.max(np.abs(gv[self.n_eq:self.n_eq+self.n_fn]))) - self.ay_max
                  if self.n_fn else -1.0)                                           # |v²tanδ/L|−ay_max
        i_bd = self.n_eq + self.n_fn                                                # g_bd 시작 인덱스
        bd_res = float(np.max(gv[i_bd:i_bd+self.n_bd])) if self.n_bd else -1.0      # 바운더리 (≤0)
        el_res = (float(np.max(gv[i_bd+self.n_bd:])) - 1.0                          # ellipse (≤1) → 잔차=값−1
                  if self.n_el else -1.0)   # ⚠ g_el은 [0,1] 범위라 bd_res 슬라이스에 섞으면 오판(활성시≈1)
        feasible_pt = ((eq_res < 1e-2) and (fn_res < 1e-2)
                       and (bd_res < 1e-2) and (el_res < 1e-2))
        return z, success, feasible_pt, (eq_res, fn_res, bd_res, el_res), status

    def solve(self, x0):
        """x0 = [s, e1, e2, v] (현재 Frenet 상태). return (a, δ, pred_X, ok)."""
        N = self.N
        x0 = np.asarray(x0, float).reshape(4)
        nX = 4 * (N + 1)
        # ── 1) warm start (이전 해 한 칸 시프트) 또는 cold (첫 프레임 / warm off) ──
        if self.prev_solution is None or not self.use_warm_start:
            z0 = self._cold_z0(x0)
        else:
            Xp = self.prev_solution[:nX].reshape(4, N + 1, order='F')
            Up = self.prev_solution[nX:].reshape(2, N, order='F')
            X0 = np.hstack([Xp[:, 1:], Xp[:, -1:]])
            U0 = np.hstack([Up[:, 1:], Up[:, -1:]])
            z0 = np.concatenate([X0.flatten(order='F'), U0.flatten(order='F')])
        z, success, feasible_pt, res, status = self._solve_once(z0, x0)
        # ── 2) warm이 미수렴+infeasible이면 → warm start 버리고 cold로 1회 재시도 ──
        #   급전이 코너(S자·wrap)서 나쁜 warm이 IPOPT를 restoration으로 끌고가 실패 → 편견 없는 cold가 살림.
        self.cold_restarted = False
        if (not (success or feasible_pt)) and self.use_warm_start and (self.prev_solution is not None):
            zc, sc, fc, resc, stc = self._solve_once(self._cold_z0(x0), x0)
            self.cold_restarted = True
            if sc or fc:                                    # cold가 살렸으면 그 해로 교체
                z, success, feasible_pt, res, status = zc, sc, fc, resc, stc
        # prev_solution은 '채택된 좋은 해'로 갱신 (실패한 warm 해로 다음 프레임 오염 방지)
        self.prev_solution = z
        self.last_status   = status
        self.last_feas_res = res
        ok = success or feasible_pt
        if ok:
            self.last_good = z.copy()
            Xopt = z[:nX].reshape(4, N + 1, order='F')
            Uopt = z[nX:].reshape(2, N, order='F')
            return float(Uopt[0, 0]), float(Uopt[1, 0]), Xopt, True
        # ── 둘 다 실패(진짜 infeasible): 이전 성공 해를 한 스텝 시프트해서 사용 ──
        if self.last_good is not None:
            g = self.last_good
            Xg = g[:nX].reshape(4, N + 1, order='F')
            Ug = g[nX:].reshape(2, N, order='F')
            k = min(1, N - 1)
            return float(Ug[0, k]), float(Ug[1, k]), Xg, False
        Xopt = z[:nX].reshape(4, N + 1, order='F')
        Uopt = z[nX:].reshape(2, N, order='F')
        return float(Uopt[0, 0]), float(Uopt[1, 0]), Xopt, False


# ==============================================================================
# Frenet 변환: 글로벌 ego (x, y, ψ, v) → [s, e1, e2, v]
# ==============================================================================
# 부호 규약 (FrenetMPCOptimizer와 반드시 동일):
#   e1 : 진행방향 좌측 +, 우측 −   (좌법선 n=(−sinψ_ref, cosψ_ref)와 (ego−proj) 내적)
#   e2 : ψ − ψ_ref, atan2(sin,cos) wrap
# 방어: 최근접 인덱스는 이전 인덱스 주변 윈도우 국소탐색(+wrap) → 랩경계 index jump 방지.
#       세그먼트 투영으로 정점 스냅이 아닌 연속 e1/s.
class FrenetTransform:
    def __init__(self, raceline):
        self.rx = np.array([wp['x'] for wp in raceline], float)
        self.ry = np.array([wp['y'] for wp in raceline], float)
        self.ryaw = np.array([wp['yaw'] for wp in raceline], float)
        self.rs = np.array([wp['s'] for wp in raceline], float)
        self.n = len(raceline)
        self.L_track = float(self.rs[-1] + np.hypot(self.rx[0] - self.rx[-1],
                                                    self.ry[0] - self.ry[-1]))
        self.prev_idx = None

    def reset(self):
        self.prev_idx = None

    def _nearest_idx(self, x, y, window=40):
        if self.prev_idx is None:                      # 첫 호출: 전역 탐색
            return int(np.argmin((self.rx - x)**2 + (self.ry - y)**2))
        idxs = (self.prev_idx + np.arange(-window, window + 1)) % self.n
        d = (self.rx[idxs] - x)**2 + (self.ry[idxs] - y)**2
        return int(idxs[int(np.argmin(d))])

    def _project(self, x, y, a_idx):
        """세그먼트 [a_idx, a_idx+1]에 (x,y) 투영. return (t, px, py, seg_len)."""
        b_idx = (a_idx + 1) % self.n
        ax, ay = self.rx[a_idx], self.ry[a_idx]
        bx, by = self.rx[b_idx], self.ry[b_idx]
        dx, dy = bx - ax, by - ay
        seg2 = dx*dx + dy*dy
        t = ((x - ax)*dx + (y - ay)*dy) / max(seg2, 1e-9)
        t = min(max(t, 0.0), 1.0)
        return t, ax + t*dx, ay + t*dy, np.sqrt(seg2), a_idx, b_idx

    def transform(self, x, y, psi, v):
        i = self._nearest_idx(x, y)
        self.prev_idx = i
        # 인접 두 세그먼트 [i-1,i], [i,i+1] 중 수직거리 작은 쪽 선택
        cands = [self._project(x, y, (i - 1) % self.n), self._project(x, y, i)]
        best = min(cands, key=lambda c: (x - c[1])**2 + (y - c[2])**2)
        t, px, py, seg_len, a_idx, b_idx = best
        # ref heading (i~i+1 wrap 보간)
        yaw_a, yaw_b = self.ryaw[a_idx], self.ryaw[b_idx]
        dyaw = np.arctan2(np.sin(yaw_b - yaw_a), np.cos(yaw_b - yaw_a))
        psi_ref = yaw_a + t * dyaw
        # s (세그먼트 시작 s + 투영거리; 랩경계는 fmod로 상위에서 처리)
        s = self.rs[a_idx] + t * seg_len
        # e1 좌+/우−
        e1 = -np.sin(psi_ref) * (x - px) + np.cos(psi_ref) * (y - py)
        # e2 wrap
        e2 = float(np.arctan2(np.sin(psi - psi_ref), np.cos(psi - psi_ref)))
        return np.array([s % self.L_track, e1, e2, v]), a_idx
