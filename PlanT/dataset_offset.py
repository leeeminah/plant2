#!/usr/bin/env python
"""
dataset wrapper — 기존 PlanTDataset 그대로 + horizon offset 라벨만 붙임.
  precompute_offset_labels.py 로 만든 {frame_path: offset_class} 를 읽어
  __getitem__ 에서 sample['offset_class'] 추가. (generate_batch가 batch에 실어줌)
기존 dataset_race_ak 는 안 건드림.
"""
import torch
from dataset_race_ak import PlanTDataset


class PlanTOffsetDataset(PlanTDataset):
    def __init__(self, *args, label_file=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._off_labels = torch.load(label_file) if label_file else {}
        self._cur_idx = self.cfg_train.seq_len - 1
        print(f"[OffsetDataset] 라벨 {len(self._off_labels)}개 로드")

    def _key(self, index):
        p = self.measurements[index][self._cur_idx]
        return p.decode() if isinstance(p, (bytes, bytearray)) else str(p)

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        # 캐시된 dict 재사용시에도 매번 덮어써 안전 (class 3 = 0m 기본)
        sample['offset_class'] = self._off_labels.get(self._key(index), 3)
        return sample
