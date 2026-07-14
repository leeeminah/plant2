#!/usr/bin/env python
"""
offset-후보 [A] 공유 라이브러리 — 기존 코드 안 건드림.

핵심: route-follower(h0cross inter)는 frozen 재사용. ★offset-head만 새로 학습★.
  offset-head: scene(frozen encoder feature) → offset class {-3..+3}m
  추론: offset-head가 고른 offset만큼 route를 normal 따라 shift → frozen follower → control

★부호 일치 보장★: GT offset(라벨)과 agent의 route shift가 '동일한 route normal'을 씀.
  → 학습한 offset이 MPC가 간 쪽(=회피 방향)을 그대로 재현 (좌/우 헷갈릴 일 없음).
"""
import torch
import torch.nn as nn

# offset class: 정수 m {-3,-2,-1,0,+1,+2,+3} (사용자 지정). class i ↔ OFFSET_CLASSES[i]
OFFSET_CLASSES = torch.tensor([-3., -2., -1., 0., 1., 2., 3.])
N_CLASSES = len(OFFSET_CLASSES)
CLASS_ZERO = 3   # offset 0m 의 class index


# ── route normal (GT 라벨 / agent shift 공통 — 부호 일치의 핵심) ──────────────
def route_normal_t(route):
    """route (B,L,2) → 각 점의 unit left-normal (B,L,2). n = [-t_y, t_x]."""
    d = route[:, 1:] - route[:, :-1]
    d = torch.cat([d, d[:, -1:]], dim=1)
    t = d / (d.norm(dim=-1, keepdim=True) + 1e-6)
    return torch.stack([-t[..., 1], t[..., 0]], dim=-1)


def cross_track_t(traj, route):
    """traj (B,T,2)의 route 대비 signed cross-track (B,L). +면 normal(좌) 방향."""
    L = min(traj.shape[1], route.shape[1])
    p = traj[:, :L].float()
    r = route[:, :L].float()
    n = route_normal_t(r)
    return ((p - r) * n).sum(-1)


def signed_peak_offset(traj, route):
    """GT 궤적의 |cross-track| 최대점의 signed 값 (B,). = route에 적용할 offset(m)."""
    c = cross_track_t(traj, route)
    idx = c.abs().argmax(dim=1)
    return c.gather(1, idx[:, None]).squeeze(1)


def offset_to_class(off):
    """signed offset(m) → class 0..6 (round, clamp ±3)."""
    return (off.round().clamp(-3, 3) + CLASS_ZERO).long()


def class_to_offset(cls):
    """class idx (tensor) → offset(m)."""
    return OFFSET_CLASSES.to(cls.device)[cls]


# ── frozen encoder feature 추출 (backbone의 forward step 1-3 재현) ───────────
@torch.no_grad()
def encode_scene(backbone, batch):
    """h0cross backbone(frozen)의 토큰화→BERT(split_layer)→ctrl-token mean-pool (B, n_embd)."""
    bb = backbone
    emb = bb._build_tokens(batch)
    x = bb.model.embeddings(inputs_embeds=emb)
    for layer in bb.model.encoder.layer[:bb.split_layer]:
        x = layer(x, attention_mask=None)[0]
    return x[:, :bb.ctrl_len, :].mean(dim=1)   # (B, n_embd)


# ── offset-head (학습하는 유일한 부품) ──────────────────────────────────────
class OffsetHead(nn.Module):
    """frozen encoder pooled feature → offset class logits."""
    def __init__(self, n_embd, n_classes=N_CLASSES, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd), nn.GELU(), nn.Dropout(p),
            nn.Linear(n_embd, n_embd // 2), nn.GELU(), nn.Dropout(p),
            nn.Linear(n_embd // 2, n_classes),
        )

    def forward(self, feat):
        return self.net(feat)


# ── batch에서 정면 NPC 최근접 x거리 (학습 필터 / agent gate 공통) ────────────
def frontal_npc_dist_t(batch, x_max=45.0, y_max=6.0):
    """각 프레임의 가장 가까운 정면 NPC x거리 (B,). 없으면 +inf."""
    idxs = batch['idxs'].long()       # (B, S)
    if idxs.shape[1] == 0:            # batch 전체에 객체 0개 → 모두 NPC 없음
        return torch.full((idxs.shape[0],), float('inf'), device=idxs.device)
    x_objs = batch['x_objs']          # (M+1, 7)
    objs = x_objs[idxs]               # (B, S, 7)
    is_car = objs[..., 0] == 1.0
    xx = objs[..., 1]
    yy = objs[..., 2]
    frontal = is_car & (xx > 0) & (xx < x_max) & (yy.abs() < y_max)
    big = torch.full_like(xx, float('inf'))
    return torch.where(frontal, xx, big).min(dim=1).values


# ── MPC active_offset 재현 = offset GT (object_v2 NPC박스로 직접, precompute 불필요) ──
def offset_gt_active(batch, det=70.0):
    """수집기 get_reference_trajectory_with_avoidance 의 active_offset 을 per-frame 재현
    → offset class. NPC박스(x,y,speed)만으로 계산 → 학습 중 on-the-fly.
      side  : lateral 부호 (|y|<1.5m 중앙이면 RIGHT 기본; RIGHT=-offset, LEFT=+offset)
      factor: 거리 ramp — 70m내면 max((80-d)/80, MIN_F) ∈[0.6,1] → ★멀어도 ±2.1 (조기커밋)★
      MIN_F : 0.9(정지) / 0.6(주행).  hysteresis(sticky side)는 per-frame이라 생략."""
    idxs = batch['idxs'].long()
    B = idxs.shape[0]
    dev = idxs.device
    if idxs.shape[1] == 0:
        return torch.full((B,), CLASS_ZERO, dtype=torch.long, device=dev)
    objs = batch['x_objs'][idxs]                       # (B,S,7)
    is_car = objs[..., 0] == 1.0
    xx, yy, spd = objs[..., 1], objs[..., 2], objs[..., 4]
    d = torch.sqrt(xx ** 2 + yy ** 2)
    front = is_car & (xx > 0) & (d < det)
    dist = torch.where(front, d, torch.full_like(d, float('inf')))
    dmin, amin = dist.min(dim=1)                       # (B,)
    gy = torch.gather(yy, 1, amin[:, None]).squeeze(1)
    gs = torch.gather(spd, 1, amin[:, None]).squeeze(1)   # km/h
    MAX = 3.5
    min_f = torch.where(gs < 0.18, torch.full_like(gs, 0.9), torch.full_like(gs, 0.6))
    factor = torch.maximum((80.0 - dmin) / 80.0, min_f).clamp(0.0, 1.0)
    side_right = gy > -1.5                              # 중앙/우 → RIGHT(-), 명확한 좌만 LEFT(+)
    target = torch.where(side_right, torch.full_like(gy, -MAX), torch.full_like(gy, MAX))
    active = torch.where(torch.isinf(dmin), torch.zeros_like(gy), target * factor)
    return offset_to_class(active)


# ── ego의 centerline 대비 lateral (boundary cost용; batch['centerline']로) ────
def ego_offset_from_centerline(centerline):
    """centerline(B,L,3 ego-frame) → ego(원점)의 centerline 대비 signed lateral (B,). +=left.
    ego가 raceline 위라 mincurv면 c0≠0 (안쪽으로 치우침)."""
    cl = centerline[..., :2].float()
    amin = (cl ** 2).sum(-1).argmin(1)                         # 원점에 가장 가까운 cl 점
    n = route_normal_t(cl)
    B = cl.shape[0]
    idx = amin[:, None, None].expand(B, 1, 2)
    cp = torch.gather(cl, 1, idx).squeeze(1)                   # (B,2) 그 cl 점
    nn = torch.gather(n, 1, idx).squeeze(1)
    return -(cp * nn).sum(-1)                                  # (0 − cp)·normal = ego lateral


# ── consequence cost: 각 offset 후보의 결과 비용 (낮을수록 좋음) ──────────────
def consequence_cost(npc_cross, npc_dist, ego_c0=None, safe_r=2.5, det=70.0,
                     w_col=1.0, w_dev=0.12, w_bnd=0.5, half_width=6.0):
    """offset 후보별 cost (B,K). active_offset 규칙 대신 ★결과로★ 평가.
      collision: ego@offset과 NPC 횡간격 |o−npc_cross| < safe_r 면 ↑ (NPC 가까울수록 가중)
      deviation: |o| (안전하면 raceline 선호)
      boundary : |c0 + o| > half_width(=±6, centerline 기준) 면 ↑ (트랙 밖). c0=ego의 center오프셋
    → Σ weight·cost 최소화 = ★트랙 안에서 NPC 비끼는 최소 offset★ (항상 ±3 아님)."""
    dev = npc_cross.device
    B = npc_cross.shape[0]
    offs = OFFSET_CLASSES.to(dev).view(1, N_CLASSES)
    nc = npc_cross.view(B, 1)
    nd = npc_dist.view(B, 1)
    no_npc = torch.isinf(nd) | (nd > det)
    gap = (offs - nc).abs()
    prox = torch.exp(-nd.clamp(0.0, det) / 30.0)
    collision = torch.nn.functional.softplus(3.0 * (safe_r - gap)) * prox
    collision = torch.where(no_npc, torch.zeros_like(collision), collision)
    deviation = offs.abs().expand(B, N_CLASSES)
    c0 = ego_c0.view(B, 1) if ego_c0 is not None else torch.zeros(B, 1, device=dev)
    boundary = torch.nn.functional.softplus(3.0 * ((c0 + offs).abs() - half_width))   # |center오프셋+offset|>6
    return w_col * collision + w_dev * deviation + w_bnd * boundary     # (B,K)


# ── route shift (agent용 numpy; GT와 동일한 left-normal 사용) ────────────────
def shift_route_np(route, off_m, ramp=True):
    """route (N,2)를 normal 방향으로 off_m 만큼 shift. ramp=True면 0→off_m 점진."""
    import numpy as np
    r = route.astype(np.float32).copy()
    d = np.diff(r, axis=0)
    d = np.vstack([d, d[-1:]])
    t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)        # left normal (GT와 동일)
    scale = np.linspace(0.0, off_m, len(r))[:, None] if ramp else np.full((len(r), 1), off_m)
    return r + scale * n


# ════════════════════════════════════════════════════════════════════════════
# [B] counterfactual offset selector — Phase-2가 offset 후보 K개를 보고 선택
# ════════════════════════════════════════════════════════════════════════════
def npc_cross_from_route_t(route, npc_xy):
    """NPC 위치(B,2)의 route(B,L,2) 대비 signed cross-track (B,). = NPC가 raceline서 옆으로 얼마나."""
    d = route - npc_xy[:, None, :]              # (B,L,2)
    amin = (d ** 2).sum(-1).argmin(dim=1)       # NPC에 가장 가까운 route 점
    n = route_normal_t(route)                   # (B,L,2) left-normal
    B = route.shape[0]
    idx = amin[:, None, None].expand(B, 1, 2)
    rp = torch.gather(route, 1, idx).squeeze(1)  # (B,2) 그 route 점
    nn_ = torch.gather(n, 1, idx).squeeze(1)     # (B,2) 그 normal
    return ((npc_xy - rp) * nn_).sum(-1)         # (B,) signed


def nearest_frontal_npc_t(batch, x_max=45.0, y_max=6.0):
    """각 프레임 최근접 정면 NPC의 (x거리, route대비 cross-track) (B,),(B,). 없으면 (inf, 0)."""
    idxs = batch['idxs'].long()
    B = idxs.shape[0]
    dev = idxs.device
    route = batch['route'].float()
    if idxs.shape[1] == 0:
        return torch.full((B,), float('inf'), device=dev), torch.zeros(B, device=dev)
    objs = batch['x_objs'][idxs]
    is_car = objs[..., 0] == 1.0
    xx, yy = objs[..., 1], objs[..., 2]
    frontal = is_car & (xx > 0) & (xx < x_max) & (yy.abs() < y_max)
    dist = torch.where(frontal, xx, torch.full_like(xx, float('inf')))
    dmin, amin = dist.min(dim=1)
    npc_x = torch.gather(xx, 1, amin[:, None]).squeeze(1)
    npc_y = torch.gather(yy, 1, amin[:, None]).squeeze(1)
    cross = npc_cross_from_route_t(route, torch.stack([npc_x, npc_y], dim=1))
    no_npc = torch.isinf(dmin)
    return dmin, torch.where(no_npc, torch.zeros_like(cross), cross)


# ── 부채꼴(fan) 후보: target lateral → steering bias 역산 → arc 롤아웃 ────────────
def fan_targets(max_lat=3.5, K=29):
    """부채꼴 목표 횡변위 (K,). 예: ±3.5m, 29개 → 0.25m 간격, 0 포함."""
    return torch.linspace(-max_lat, max_lat, K)


def fan_steering_bias(y_targets, v, L=3.0, T=1.5, v_min=5.0):
    """목표 횡변위 y_k에 도달하는 상수 조향 bias (B,K). bicycle 소각: y(T)=v²δT²/(2L)."""
    vv = v.view(-1, 1).clamp(min=v_min)                       # (B,1) 저속 폭주 방지
    return (2.0 * L * y_targets.to(v.device).view(1, -1)) / (vv ** 2 * T ** 2)


def nearest_frontal_npc_pos(batch, x_max=45.0, y_max=6.0):
    """최근접 정면 NPC의 (x거리, ego-frame (x,y)) (B,),(B,2). 없으면 (inf, far)."""
    idxs = batch['idxs'].long()
    B = idxs.shape[0]
    dev = idxs.device
    if idxs.shape[1] == 0:
        return torch.full((B,), float('inf'), device=dev), torch.full((B, 2), 1e4, device=dev)
    objs = batch['x_objs'][idxs]
    is_car = objs[..., 0] == 1.0
    xx, yy = objs[..., 1], objs[..., 2]
    frontal = is_car & (xx > 0) & (xx < x_max) & (yy.abs() < y_max)
    dist = torch.where(frontal, xx, torch.full_like(xx, float('inf')))
    dmin, amin = dist.min(dim=1)
    npc_x = torch.gather(xx, 1, amin[:, None]).squeeze(1)
    npc_y = torch.gather(yy, 1, amin[:, None]).squeeze(1)
    no_npc = torch.isinf(dmin)
    xy = torch.where(no_npc[:, None], torch.full((B, 2), 1e4, device=dev),
                     torch.stack([npc_x, npc_y], dim=1))
    return dmin, xy


def consequence_cost_abs(offsets, npc_cross, npc_dist, ego_c0,
                         safe_r=2.5, det=70.0, w_col=1.0, w_dev=0.12,
                         w_bnd=0.5, half_width=6.0):
    """★raceline-relative 절대 offset★ cost (B,K). 낮을수록 좋음. (confound 회피 — 검증됨)
      collision: |offset − npc_cross| < safe_r 면 ↑  (offset 0=raceline=NPC면 충돌)
      boundary : |c0 + offset| > half_width 면 ↑ (트랙 밖)
      deviation: |offset| (안전하면 raceline 선호)
    offsets (K,) raceline 대비 절대 offset, npc_cross=NPC의 route대비 cross, ego_c0=ego의 center오프셋."""
    sp = torch.nn.functional.softplus
    dev = npc_cross.device
    B = npc_cross.shape[0]
    K = offsets.shape[0]
    o = offsets.to(dev).view(1, K)
    nc = npc_cross.view(B, 1)
    nd = npc_dist.view(B, 1)
    no_npc = (torch.isinf(nd) | (nd > det))
    gap = (o - nc).abs()
    prox = torch.exp(-nd.clamp(0.0, det) / 30.0)
    collision = torch.where(no_npc, torch.zeros(B, K, device=dev), sp(3.0 * (safe_r - gap)) * prox)
    deviation = o.abs().expand(B, K)
    c0 = ego_c0.view(B, 1) if ego_c0 is not None else torch.zeros(B, 1, device=dev)
    boundary = sp(3.0 * ((c0 + o).abs() - half_width))
    return w_col * collision + w_dev * deviation + w_bnd * boundary


def consequence_cost_traj(cand_traj, nominal, npc_dist, npc_xy, ego_c0,
                          safe_r=2.5, det=70.0, w_col=1.0, w_dev=0.12,
                          w_bnd=0.5, half_width=6.0):
    """부채꼴 후보 ★궤적별★ consequence cost (B,K). 낮을수록 좋음.
      collision: 후보궤적이 NPC에 ★실제로★ 가까우면 ↑ (궤적 위 min거리 — arc라 NPC거리 반영)
      boundary : |c0 + off_k| > half_width 면 ↑ (트랙 밖). off_k=후보의 ★nominal 대비★ offset
      deviation: |off_k| (안전하면 nominal=raceline 선호)
    cand_traj (B,K,T,2), nominal=traj_inter (B,T,2), npc_xy (B,2), npc_dist (B,), ego_c0 (B,).
    ★off=nominal 대비 cross-track★ (코너 무관, 순수 bias 편차; route 대비는 코너 발산이 dominant)."""
    sp = torch.nn.functional.softplus
    B, K, T = cand_traj.shape[0], cand_traj.shape[1], cand_traj.shape[2]
    dev = cand_traj.device
    # 실제 offset = 후보의 ★nominal(traj_inter) 대비★ signed peak cross-track (B,K)
    ct = cross_track_t(cand_traj.reshape(B * K, T, 2),
                       nominal.unsqueeze(1).expand(B, K, T, 2).reshape(B * K, T, 2))
    off = ct.gather(1, ct.abs().argmax(dim=1, keepdim=True)).reshape(B, K)
    no_npc = (torch.isinf(npc_dist) | (npc_dist > det)).view(B, 1)
    d = (cand_traj - npc_xy.view(B, 1, 1, 2)).norm(dim=-1)        # (B,K,T) NPC까지 거리
    min_d = d.min(dim=2)[0]                                       # (B,K) 최근접
    prox = torch.exp(-npc_dist.clamp(0.0, det).view(B, 1) / 30.0)
    collision = torch.where(no_npc, torch.zeros(B, K, device=dev), sp(3.0 * (safe_r - min_d)) * prox)
    c0 = ego_c0.view(B, 1) if ego_c0 is not None else torch.zeros(B, 1, device=dev)
    boundary = sp(3.0 * ((c0 + off).abs() - half_width))         # |center오프셋+실제off|>half
    deviation = off.abs()
    return w_col * collision + w_dev * deviation + w_bnd * boundary


@torch.no_grad()
def encode_scene_tokens(backbone, batch):
    """하위 4층 출력의 ctrl 토큰열 (B, ctrl_len, 512). pool 안 함 — 상위층 selector 입력용."""
    bb = backbone
    emb = bb._build_tokens(batch)
    x = bb.model.embeddings(inputs_embeds=emb)
    for layer in bb.model.encoder.layer[:bb.split_layer]:
        x = layer(x, attention_mask=None)[0]
    return x[:, :bb.ctrl_len, :]                    # (B, ctrl_len, 512)


class OffsetCFSelectorV2(nn.Module):
    """[ii] Phase-2 = ★h0cross 상위 4층 재사용★ (offset selector, 학습).
    입력 [ctrl 토큰 15개 + offset 후보 K개(각자 consequence)] → 상위4층 attention → 후보별 score.
    = 기존 CF Phase-2(control 섭동 선택)를 'offset 후보 선택'으로 재정의."""
    def __init__(self, backbone, use_consequence=True):
        super().__init__()
        import copy
        sl = backbone.split_layer
        self.upper = copy.deepcopy(backbone.model.encoder.layer[sl:])   # 상위층 복사(학습)
        self.ctrl_len = backbone.ctrl_len
        D = backbone.n_embd
        self.K = N_CLASSES
        self.use_consequence = use_consequence
        self.register_buffer('offsets', OFFSET_CLASSES.clone())
        cand_in = 3 if use_consequence else 1
        self.cand_mlp = nn.Sequential(nn.Linear(cand_in, D), nn.GELU(), nn.Linear(D, D))
        self.cand_type = nn.Parameter(torch.randn(D) * 0.02)           # 후보 토큰 표식
        self.score = nn.Linear(D, 1)

    def forward(self, ctrl_tokens, npc_cross=None, npc_dist=None):
        """ctrl_tokens (B,ctrl_len,512), npc_cross/dist (B,) → offset logits (B,K)."""
        B = ctrl_tokens.shape[0]
        dev = ctrl_tokens.device
        offs = self.offsets.to(dev).view(1, self.K).expand(B, self.K)
        if self.use_consequence:
            nc = (npc_cross if npc_cross is not None else torch.zeros(B, device=dev)).view(B, 1)
            nd = (npc_dist if npc_dist is not None else torch.full((B,), 45., device=dev)).view(B, 1)
            feat = torch.stack([offs / 3.0, (offs - nc) / 3.0,
                                (nd / 45.0).clamp(0, 2).expand(B, self.K)], dim=-1)
        else:
            feat = (offs / 3.0).unsqueeze(-1)
        cand = self.cand_mlp(feat) + self.cand_type                    # (B,K,D)
        seq = torch.cat([ctrl_tokens.to(cand.dtype), cand], dim=1)     # (B, ctrl_len+K, D)
        for layer in self.upper:
            seq = layer(seq, attention_mask=None)[0]
        return self.score(seq[:, self.ctrl_len:, :]).squeeze(-1)       # (B,K)


class OffsetCFSelector(nn.Module):
    """Phase-2 = counterfactual offset 후보 selector.
    scene feature(frozen h0cross) + K개 offset 후보(각자 consequence=clearance) →
    transformer로 후보끼리/scene과 attention → 후보별 score → softmax 선택.
    use_consequence=False면 후보가 offset값만 앎 ([A] ablation)."""
    def __init__(self, n_embd=512, d=256, n_layers=2, nhead=4, p=0.1, use_consequence=True):
        super().__init__()
        self.K = N_CLASSES
        self.use_consequence = use_consequence
        self.register_buffer('offsets', OFFSET_CLASSES.clone())      # (K,)
        self.scene_proj = nn.Linear(n_embd, d)
        cand_in = 3 if use_consequence else 1
        self.cand_mlp = nn.Sequential(nn.Linear(cand_in, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)       # 0=scene,1=cand
        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout=p, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.score = nn.Linear(d, 1)

    def forward(self, scene_feat, npc_cross=None, npc_dist=None):
        """scene_feat (B,512), npc_cross/npc_dist (B,) → offset logits (B,K)."""
        B = scene_feat.shape[0]
        dev = scene_feat.device
        scene_tok = self.scene_proj(scene_feat) + self.type_emb[0]       # (B,d)
        offs = self.offsets.to(dev).view(1, self.K).expand(B, self.K)    # (B,K)
        if self.use_consequence:
            nc = (npc_cross if npc_cross is not None else torch.zeros(B, device=dev)).view(B, 1)
            nd = (npc_dist if npc_dist is not None else torch.full((B,), 45., device=dev)).view(B, 1)
            clear = offs - nc                                            # (B,K) ego@offset vs NPC
            feat = torch.stack([offs / 3.0, clear / 3.0,
                                (nd / 45.0).clamp(0, 2).expand(B, self.K)], dim=-1)  # (B,K,3)
        else:
            feat = (offs / 3.0).unsqueeze(-1)                            # (B,K,1)
        cand_tok = self.cand_mlp(feat) + self.type_emb[1]               # (B,K,d)
        seq = torch.cat([scene_tok.unsqueeze(1), cand_tok], dim=1)      # (B,1+K,d)
        out = self.transformer(seq)
        return self.score(out[:, 1:, :]).squeeze(-1)                    # (B,K) logits
