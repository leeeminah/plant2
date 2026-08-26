"""no-route + oversample 결합 ablation 데이터셋. (기존 파일 무수정)
   - PlanTDatasetOversample(binding 6코너 MULT배 복제) 상속
   - __getitem__에서 route만 0으로 마스킹 (ego_speed·target_speed는 유지)
   → "ego vel + target vel만, route 없음" + 코너 오버샘플 조건.
사용: lit_train_noroute_oversample.py 가 이 클래스를 PlanTDataset로 import."""
from dataset_race import generate_batch  # noqa: F401  (재노출)
from dataset_race_oversample import PlanTDatasetOversample


class PlanTDatasetNoRouteOversample(PlanTDatasetOversample):
    def __getitem__(self, j):
        sample = super().__getitem__(j)          # oversample 인덱스매핑 샘플
        sample["route"] = [[0.0] * len(pt) for pt in sample["route"]]  # route 제거(슬롯 유지)
        return sample
