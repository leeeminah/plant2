"""no-route 모델 추론 — 기존 racetrack_agent_AMG.py 무수정 재사용 + build_route만 0으로.
   사용: python infer_noroute.py --checkpoint checkpoints/epoch=NNN_dagger_noroute_..._.ckpt \\
           --log_out results/noroute_epNNN.json
"""
import numpy as np
import racetrack_agent_AMG as A

_orig_build = A.AMGAgent.build_route


def _build_route_zero(self, local_wps):
    route = _orig_build(self, local_wps)   # 원래 route 계산(모양 유지)
    return np.zeros_like(np.asarray(route, dtype=np.float32))   # 경로 정보 제거


A.AMGAgent.build_route = _build_route_zero

if __name__ == "__main__":
    A.main()
