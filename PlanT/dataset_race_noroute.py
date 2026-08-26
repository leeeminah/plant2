"""no-route ablation용 데이터셋 — 기존 dataset_race.PlanTDataset 그대로 쓰되 route만 0으로 마스킹.
   (기존 파일 무수정. __getitem__을 상속해 route 정보만 제거)
   super().__getitem__이 실제 route를 계산/캐시하고, 그 뒤 여기서 0으로 덮음
   → 디스크 캐시(실제 route 저장)와 충돌 없음(route-only 캐시 재사용 가능)."""
from dataset_race import PlanTDataset, generate_batch  # noqa: F401  (generate_batch 재노출)


class PlanTDatasetNoRoute(PlanTDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        # route[x,y(,v_ref)] → 전부 0 (경로 정보 제거, 토큰 슬롯은 유지 = 아키텍처 동일)
        sample["route"] = [[0.0] * len(pt) for pt in sample["route"]]
        return sample
