import os
import logging
import json
import pickle
import numpy as np
import random
from pathlib import Path
from beartype import beartype

import torch
from torch.utils.data import Dataset
from PIL import Image
try:
    from torchvision.transforms.functional import pil_to_tensor
except ImportError:
    pil_to_tensor = None   # BEV(input_bev=True)일 때만 필요

import gzip
import glob

from plant_variables import PlanTVariables
from util.static_extents import CAR_EXTENTS, STATIC_EXTENTS

from scipy.spatial import cKDTree

# track01_centerline.pkl 원본은 ① y≈70~100 구간 65m 누락 ② raceline과 진행방향 반대.
# track01_centerline_filled.pkl: 구멍을 선형보간으로 메우고 방향을 raceline과 일치시킨 버전.
CENTERLINE_FILE = '/workspace/plant2/carla_garage/routes/track01_centerline_filled.pkl'

def normalize_angle_degree(x):
  x = x % 360.0
  if isinstance(x, np.ndarray):
      x[x > 180] -= 360
  elif x > 180.0:
    x -= 360.0
  return x

def rad2deg(theta):
    return normalize_angle_degree(np.rad2deg(theta).item())

class PlanTDataset(Dataset):
    @beartype
    def __init__(self, root: str, cfg, shared_dict=None, split='train'):
        self.cfg = cfg
        self.cfg_train = cfg.model.training
        self.split = split
        
        self.plant_vars = PlanTVariables
        self.data_cache = shared_dict
        
        self.MAX_DISTANCE = self.cfg_train.range
        self.MAX_DISTANCE_DOUBLE = 2*self.MAX_DISTANCE
        
        self.bev_colors = torch.tensor(self.plant_vars.bev_colors)
        
        root = root.rstrip("/")
        
        self.aug_rate = 0.5
        if self.cfg_train.augment:
            self.transform = self.aug_sample
        else:
            self.transform = None
        
        if self.cfg_train.augment_parked:
            self.parked_locations = {}
            self.parked_rotations = {}
            self.parked_extents = {}
            self.parked_trees = {}
            parked_cars = np.load("/workspace/plant2/PlanT/car_data.npy", allow_pickle=True).item()
            for town, data in parked_cars.items():
                self.parked_locations[town] = data["locations"]
                self.parked_rotations[town] = data["rotations"]
                self.parked_extents[town] = data["extents"]
                self.parked_trees[town] = cKDTree(self.parked_locations[town])
        
        # Centerline (boundary_loss 기준)
        with open(CENTERLINE_FILE, 'rb') as f:
            cl_data = pickle.load(f)
        cl_raw = cl_data['raceline']
        self.cl_xy  = np.array([[wp['x'], wp['y']] for wp in cl_raw])
        self.cl_yaw = np.array([wp['yaw'] for wp in cl_raw])
        self.cl_tree = cKDTree(self.cl_xy)

        self.speed_cats = self.plant_vars.speed_cats
        self.car_types = self.plant_vars.car_types
        self.type_nums = self.plant_vars.class_nums
        
        if not self.cfg_train.get("input_static_cars", False):
            self.type_nums.pop("static_car", None)
        
        self.BEV = []
        self.labels = []
        self.measurements = []
        
        label_raw_path_all = glob.glob(os.path.join(root, "**/boxes"), recursive=True)
        label_raw_path_all = [p[:-5] for p in label_raw_path_all]
        label_raw_path = label_raw_path_all
        
        logging.info(f"Found {len(label_raw_path)} results jsons.")
        
        # ==================== 1단계: Trainable route 수집 ====================
        total_routes = 0
        skipped_routes = 0
        trainable_routes = 0
        trainable_route_dirs = []
        
        for route_dir in label_raw_path:
            route = os.path.basename(route_dir)
            total_routes += 1
            
            if self.cfg_train.get("filter_routes", True):
                if route.startswith('FAILED_') or not os.path.isfile(route_dir + '/results.json.gz'):
                    skipped_routes += 1
                    continue

                with gzip.open(route_dir + '/results.json.gz', 'rt', encoding='utf-8') as f:
                    results_route = json.load(f)

                # Status check (compatible with both racing and CARLA competition format)
                status = results_route.get('status', 'Completed')
                if status in [
                    "Failed - Agent couldn't be set up",
                    'Failed',
                    'Failed - Simulation crashed',
                    'Failed - Agent crashed',
                ]:
                    continue

                # CARLA competition format: detailed infraction + log file check
                if 'num_infractions' in results_route:
                    score = results_route['scores']['score_composed']
                    if score < 100.0 and not (
                        results_route['num_infractions'] ==
                        len(results_route['infractions']['min_speed_infractions'])
                    ):
                        continue

                    try:
                        if results_route["timestamp"][:4] == "Town":
                            log_file = "qsub_out" + "_".join(results_route["timestamp"].split("_")[:3]) + ".log"
                        else:
                            log_file = "qsub_out" + "_".join(results_route["timestamp"].split("_")[:2]) + ".log"

                        log_file = root.rstrip("/")[:-4]+"/slurm/run_files/logs/"+log_file

                        silentcrash = False
                        with open(log_file, "r", encoding="utf8") as f:
                            lines = f.readlines()
                        for line in lines:
                            if "SKIPPED" in line:
                                vehicle = line.split(" ")[-1].strip()
                                if vehicle[:6] != "walker" and vehicle not in ["vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets"]:
                                    silentcrash = True
                                    print(line)
                                    break
                        if silentcrash:
                            continue
                    except (FileNotFoundError, KeyError):
                        pass  # No log file (racing format) — skip log check
            
            trainable_routes += 1
            trainable_route_dirs.append(route_dir)

         # ✅ Random shuffle (CRITICAL!)
        random.seed(42)  # For reproducibility
        random.shuffle(trainable_route_dirs)

        # ==================== 2단계: Train/Val 분할 ====================
        n = len(trainable_route_dirs)
        split_idx = int(n * 0.8)
        if split == 'train':
            selected_routes = trainable_route_dirs[:split_idx]
            print(f"[TRAIN] Selected {len(selected_routes)}/{n} routes")
        elif split == 'val':
            selected_routes = trainable_route_dirs[split_idx:]
            print(f"[VAL] Selected {len(selected_routes)}/{n} routes")
        else:
            selected_routes = trainable_route_dirs
            print(f"[ALL] Selected {len(selected_routes)}/{n} routes")
        
        # ==================== 3단계: Sample 로드 ====================
        for route_dir in selected_routes:
            route_dir = Path(route_dir)
            num_seq = len(os.listdir(route_dir / "boxes"))
            
            for seq in range(
                5,
                num_seq - self.cfg.model.waypoints.wps_len * 2 - self.cfg_train.seq_len - 2,
            ):
                label = []
                measurement = []
                for idx in range(
                    self.cfg_train.seq_len + self.cfg.model.waypoints.wps_len * 2
                ):
                    labels_file = route_dir / "boxes" / f"{seq + idx:04d}.json.gz"
                    measurements_file = (
                        route_dir / "measurements" / f"{seq + idx:04d}.json.gz"
                    )
                    label.append(labels_file)
                    measurement.append(measurements_file)
                
                self.BEV.append(route_dir / "bev_no_car_semantics" / f"{seq + self.cfg_train.seq_len-1:04d}.png")
                self.labels.append(label)
                self.measurements.append(measurement)
        
        # ==================== 4단계: Numpy byte 변환 ====================
        self.BEV = np.array(self.BEV).astype(np.bytes_)
        self.labels = np.array(self.labels).astype(np.bytes_)
        self.measurements = np.array(self.measurements).astype(np.bytes_)
        
        print(f"[{split.upper()}] Loaded {len(self.labels)} samples")
        print(f"Total routes: {total_routes}")
        print(f"Skipped routes: {skipped_routes}")
        print(f"Trainable routes: {trainable_routes}")

    def __len__(self) -> int: #dataloader가 epoch 크기 계산할 때 사용
        """Returns the length of the dataset."""
        return len(self.measurements)

    # 정차 차량을 일부 샘플에 인위적으로 추가 
    def add_parked_cars(self, sample): 
        if self.cfg_train.augment_parked:
            n = np.random.randint(0, 10)
            if len(sample["parked_cars"]) > n:
                if n > 0:
                    idx = np.random.choice(sample["parked_cars"].shape[0], n, replace=False)  
                    sample["input"] += sample["parked_cars"][idx].tolist()
                    sample["output_floating"] += sample["parked_cars"][idx][:, 1:5].tolist()
                    sample["output"] += sample["parked_cars_quant"][idx].tolist()
            elif len(sample["parked_cars"]) > 0:
                sample["input"] += sample["parked_cars"].tolist()
                sample["output_floating"] += sample["parked_cars"][:, 1:5].tolist()
                sample["output"] += sample["parked_cars_quant"].tolist()
            del sample["parked_cars"]
            del sample["parked_cars_quant"]

    # getitem은 DataLoader가 배치를 만들기 위해 샘플을 하나씩 필요로 할 때 호출되고,한 epoch 동안 샘플 개수만큼 반복된다. 
    def __getitem__(self, index):
        """Returns the item at index idx."""

        labels = self.labels[index]
        measurements = self.measurements[index]

        sample = {"input": []}

        # ================================================================
        # 캐시 확인
        # ================================================================
        augment = self.transform is not None and np.random.rand() < self.aug_rate

        if augment and self.data_cache is not None:
            if labels[0].decode() + "_aug" in self.data_cache:
                return self.data_cache[labels[0].decode() + "_aug"]
            elif labels[0].decode() in self.data_cache:
                sample = self.transform(self.data_cache[labels[0].decode()])
                sample.pop("BEV_aug", None)
                sample.pop("output_floating", None)
                self.data_cache[labels[0].decode() + "_aug"] = sample
                return sample
        elif self.data_cache is not None and labels[0].decode() in self.data_cache:
            sample = self.data_cache[labels[0].decode()]
            sample.pop("BEV_aug", None)
            sample.pop("output_floating", None)
            return sample

        # ================================================================
        # 디스크 I/O
        # ================================================================
        # 속도 최적화: measurements는 전 프레임 필요(위치·a_long_real)지만,
        #   boxes(labels)는 cur_idx와 cur_idx+1(forecasting GT)에서만, mpc_gt는 cur_idx에서만 쓰임.
        #   → 미래 프레임의 boxes·mpc_gt 로딩 생략 (gzip 파싱 108→~38개, ~2.7배 빠름).
        n_frames = self.cfg_train.seq_len + self.cfg.model.waypoints.wps_len * 2
        cur_idx = self.cfg_train.seq_len - 1
        loaded_measurements = [json.load(gzip.open(measurements[i])) for i in range(n_frames)]

        loaded_labels = [None] * n_frames
        for i in {cur_idx, min(cur_idx + 1, n_frames - 1)}:
            loaded_labels[i] = json.load(gzip.open(labels[i]))

        loaded_mpc_gts = [None] * n_frames
        _mpc_file = measurements[cur_idx].decode().replace('/measurements/', '/mpc_gt/')
        try:
            loaded_mpc_gts[cur_idx] = json.load(gzip.open(_mpc_file))
        except FileNotFoundError:
            loaded_mpc_gts[cur_idx] = None

        # ================================================================
        # 현재 timestep 기준 데이터
        # ================================================================
        cur_idx = self.cfg_train.seq_len - 1
        measurements_data = loaded_measurements[cur_idx]
        labels_data_all   = loaded_labels[cur_idx]
        mpc_data          = loaded_mpc_gts[cur_idx]

        # ego frame 변환 기준
        # matrices[0] = 현재 timestep, matrices[1:] = 미래 timestep
        matrices = [x["ego_matrix"] for x in loaded_measurements[cur_idx:]]
        ego_matrix = np.array(matrices[0])
        # ego_matrix 대신 theta + pos_global로 직접 ego frame 구성
        theta = loaded_measurements[cur_idx]["theta"]  # yaw in radians
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        ego_pos = np.array(loaded_measurements[cur_idx]["pos_global"][:2])

        # world positions (N, 2)
        world_pts = np.array(matrices[1:])[:, :2, 3]  # (30, 2)

        # world → ego frame 변환
        dx = world_pts[:, 0] - ego_pos[0]
        dy = world_pts[:, 1] - ego_pos[1]
        local_x =  cos_t * dx + sin_t * dy
        local_y = -sin_t * dx + cos_t * dy
        ego_traj = np.stack([local_x, local_y], axis=1)  # (30, 2)

        ego_traj_10hz = ego_traj[1::2]               # 15개 ✅ 패딩 없음

        target_len = self.cfg.model.waypoints.wps_len  # 15
        sample["waypoints"] = ego_traj_10hz[:target_len].tolist()

        # ── Centerline: boundary_loss 기준 (centerline 기준 ego frame) ─
        _, cl_start_idx = self.cl_tree.query(ego_pos)
        N_cl = len(self.cl_xy)
        cl_pts = []
        for i in range(target_len):
            idx = (cl_start_idx + i) % N_cl
            wx, wy = self.cl_xy[idx]
            wyaw   = self.cl_yaw[idx]
            dx = wx - ego_pos[0]
            dy = wy - ego_pos[1]
            lx   =  cos_t * dx + sin_t * dy
            ly   = -sin_t * dx + cos_t * dy
            lyaw = wyaw - theta
            cl_pts.append([lx, ly, lyaw])
        sample["centerline"] = cl_pts   # (target_len, 3): (x, y, yaw) in ego frame

        # ── Hist token: 과거 K스텝 trajectory (ego-relative) ──────────
        hist_len = self.cfg_train.get("hist_len", 0)
        hist_traj = []
        for k in range(hist_len):
            past = loaded_measurements[k]  # indices 0 ~ cur_idx-1
            past_pos   = np.array(past["pos_global"][:2])
            past_theta = past["theta"]
            past_speed = past["speed"]
            dx = past_pos[0] - ego_pos[0]
            dy = past_pos[1] - ego_pos[1]
            rel_x     =  cos_t * dx + sin_t * dy
            rel_y     = -sin_t * dx + cos_t * dy
            rel_theta = np.arctan2(np.sin(past_theta - theta),
                                   np.cos(past_theta - theta))
            hist_traj.append([rel_x, rel_y, past_speed, rel_theta])
        if hist_len == 0:
            hist_traj = [[0.0, 0.0, 0.0, 0.0]]  # dummy (사용 안 됨)
        sample["hist_traj"] = hist_traj

        # Route: measurement에 저장된 raceline lookahead → ego frame 변환
        # (데이터 수집 시 저장된 raceline 좌표를 ego frame으로 변환)
        route_world = np.array(measurements_data.get("route", []))  # (N, 2) world coords
        if len(route_world) >= target_len:
            dx = route_world[:, 0] - ego_pos[0]
            dy = route_world[:, 1] - ego_pos[1]
            route_local_x =  cos_t * dx + sin_t * dy
            route_local_y = -sin_t * dx + cos_t * dy
            route_ego = np.stack([route_local_x, route_local_y], axis=1)  # (N, 2)
            # 50m 범위로 균일 샘플링
            dists_r = np.cumsum(np.concatenate([[0.0], np.linalg.norm(np.diff(route_ego, axis=0), axis=1)]))
            sample_dists = np.linspace(0.0, min(50.0, dists_r[-1]), target_len)
            route_spatial = np.array([
                [np.interp(d, dists_r, route_ego[:, 0]),
                 np.interp(d, dists_r, route_ego[:, 1])]
                for d in sample_dists
            ])
            sample["route"] = route_spatial.tolist()
        else:
            # fallback: ego 궤적 사용
            dists = np.cumsum(np.concatenate([[0.0], np.linalg.norm(np.diff(ego_traj, axis=0), axis=1)]))
            sample_dists = np.linspace(0.0, min(50.0, dists[-1]), target_len)
            route_spatial = np.array([
                [np.interp(d, dists, ego_traj[:, 0]),
                 np.interp(d, dists, ego_traj[:, 1])]
                for d in sample_dists
            ])
            sample["route"] = route_spatial.tolist()
        # print(f"ego_traj[0]: {ego_traj[0]}")   # 첫 번째 미래 포인트
        # print(f"ego_traj[1]: {ego_traj[1]}")   # 두 번째
        # print(f"ego_traj[2]: {ego_traj[2]}")   # 세 번째
        # print(f"loaded_measurements len: {len(loaded_measurements)}")
        # print(f"matrices len: {len(matrices)}")
        # print(f"ego_traj shape: {ego_traj.shape}")
        # print(f"ego_traj_10hz shape: {ego_traj_10hz.shape}")

        # ================================================================
        # Route input: spatial (추론 raceline과 동일한 98m 범위)
        # ego_traj (20Hz) → 누적거리 기반 균일 샘플링
        # 추론: raceline lookahead=49 * 2m spacing = 98m
        # ================================================================
        # dists = np.cumsum(
        #     np.concatenate([[0.0], np.linalg.norm(np.diff(ego_traj, axis=0), axis=1)])
        # )

        # target_dist  = 98.0
        # sample_dists = np.linspace(0.0, min(target_dist, dists[-1]), target_len)

        # route_spatial = np.array([
        #     [np.interp(d, dists, ego_traj[:, 0]),
        #      np.interp(d, dists, ego_traj[:, 1])]
        #     for d in sample_dists
        # ])
        # sample["route"] = route_spatial.tolist()
        # rt = np.array(sample["route"])
        # print(f"route[0]: {rt[0]}, x>0: {rt[0,0]>0}")
        # print(f"route[-1] dist: {np.linalg.norm(rt[-1]):.1f}m")  # ~98m 나와야 함
        # ================================================================
        # MPC controls (GT supervision)
        # ================================================================
        if mpc_data is not None and mpc_data.get("feasible", False):
            accelerations = mpc_data.get("accelerations", [])
            deltas        = mpc_data.get("deltas", [])

            if len(accelerations) >= target_len and len(deltas) >= target_len:
                indices   = np.linspace(0, len(accelerations) - 1, target_len, dtype=int)
                acc_seq   = [accelerations[i] for i in indices]
                delta_seq = [deltas[i]        for i in indices]
            elif len(accelerations) > 0 and len(deltas) > 0:
                acc_seq   = (list(accelerations) + [accelerations[-1]] * target_len)[:target_len]
                delta_seq = (list(deltas)        + [deltas[-1]]        * target_len)[:target_len]
            else:
                acc_seq   = [mpc_data.get("acceleration", 0.0)] * target_len
                delta_seq = [mpc_data.get("delta",        0.0)] * target_len

            # 제어 GT = MPC optimal control (위 accelerations/deltas 그대로).
            #   a_long_real(실측)은 노이즈+정지lag라 제거. 매끈한 MPC 지령을 모방한다.
            #   속도 폭주는 GT가 아니라 추론 속도 governor가 명시적으로 제어.
            sample["mpc_controls"] = [[a, d] for a, d in zip(acc_seq, delta_seq)]
            sample["input_Fyf"] = float(mpc_data.get("Fyf", 0.0))

            # MPC predicted trajectory → ego frame 변환
            mpc_traj_world = mpc_data.get("trajectory", [])
            if len(mpc_traj_world) >= target_len + 1:
                mpc_traj_world = np.array(mpc_traj_world[1:target_len+1])  # (15, 2) 미래 포인트만
                dx = mpc_traj_world[:, 0] - ego_pos[0]
                dy = mpc_traj_world[:, 1] - ego_pos[1]
                mpc_traj_x =  cos_t * dx + sin_t * dy
                mpc_traj_y = -sin_t * dx + cos_t * dy
                sample["mpc_trajectory"] = np.stack([mpc_traj_x, mpc_traj_y], axis=1).tolist()
            else:
                sample["mpc_trajectory"] = sample["waypoints"]  # fallback
        else:
            sample["mpc_controls"] = [[0.0, 0.0]] * target_len
            sample["mpc_trajectory"] = sample["waypoints"]  # fallback
            sample["input_Fyf"] = 0.0

        # ================================================================
        # 기타 scalar inputs
        # ================================================================
        sample["ego_theta"]     = measurements_data["theta"]
        sample["target_speed"]  = measurements_data["target_speed"]
        sample["input_ego_speed"] = measurements_data["speed"]

        if measurements_data["brake"]:
            sample["target_speed"] = 0.0

        speed_limit = round(measurements_data["speed_limit"])
        sample["speed_limit"] = self.speed_cats[speed_limit]

        sample["ego_pos"] = measurements_data["pos_global"]
        sample["ego_rot"] = measurements_data["theta"]

        sample["augmentation_translation"] = measurements_data["augmentation_translation"]
        sample["augmentation_rotation"]    = measurements_data["augmentation_rotation"]

        # route_original은 aug에서 사용됨 (global coords, 그대로 유지)
        sample["route_original"] = measurements_data["route_original"][:20]

        # ================================================================
        # BEV (optional)
        # ================================================================
        if self.cfg_train.get("input_bev", False):
            bev = Image.open(self.BEV[index].decode())
            bev = pil_to_tensor(bev)
            bev = torch.rot90(bev, dims=(1, 2))
            sample["BEV"] = self.bev_colors[bev[0, 64:-64, 64:-64].to(torch.int)].permute(2, 0, 1)

            if self.cfg_train.augment:
                aug_path = self.BEV[index].decode().replace(
                    "bev_no_car_semantics", "bev_no_car_semantics_augmented"
                )
                bev_aug = Image.open(aug_path)
                bev_aug = pil_to_tensor(bev_aug)
                bev_aug = torch.rot90(bev_aug, dims=(1, 2))
                sample["BEV_aug"] = self.bev_colors[bev_aug[0, 64:-64, 64:-64].to(torch.int)].permute(2, 0, 1)

        # ================================================================
        # Input objects (동적 + 정적 객체 토큰)
        # ================================================================
        ego_yaw    = measurements_data["theta"]
        labels_data = labels_data_all[1:]  # remove ego car

        for x in labels_data:
            if "position" not in x:
                continue
            pos_x, pos_y, pos_z = x["position"]

            if x["class"] in ["traffic_light", "stop_sign"]:
                if pos_x**2 + pos_y**2 > 30**2 or abs(pos_z) > 30:
                    x["class"] = "too far"
            else:
                x_div = self.cfg_train.range_factor_front**2 if pos_x > 0 else 1
                if pos_x**2 / x_div + pos_y**2 > self.MAX_DISTANCE**2 or abs(pos_z) > 30:
                    x["class"] = "too far"

            if x["class"] == "car" and x["type_id"] in [
                "vehicle.dodge.charger_police",
                "vehicle.dodge.charger_police_2020",
                "vehicle.carlamotors.firetruck",
                "vehicle.ford.ambulance",
            ]:
                x["class"] = "emergency"

            elif x["class"] == "static":
                if "type_id" in x and x["type_id"] not in [
                    "static.prop.constructioncone",
                    "static.prop.trafficwarning",
                ]:
                    x["class"] = "irrelevant_static"
                else:
                    if x["type_id"] in STATIC_EXTENTS:
                        x["extent"] = STATIC_EXTENTS[x["type_id"]]
                    else:
                        print(x["type_id"], "was not found in static extents")

            elif x["class"] == "static_car":
                if x["mesh_path"] in CAR_EXTENTS:
                    x["extent"] = CAR_EXTENTS[x["mesh_path"]]
                    if "scale" in x and x["scale"] is not None:
                        scale = float(x["scale"])
                        x["extent"] = [a * scale for a in x["extent"]]
                else:
                    print("missing static car:", x["mesh_path"])

        input_objects = [
            [
                self.type_nums[x["class"].lower()],
                x["position"][0],
                x["position"][1],
                rad2deg(x["yaw"]),
                x["speed"] * 3.6,
                x["extent"][1] * 2 + (0 if "scenario" not in x or "Door" not in x["scenario"] else 1),
                x["extent"][0] * 2,
                x["id"],
            ]
            for x in labels_data
            if x["class"].lower() in self.car_types
        ]

        input_objects += [
            [
                self.type_nums[x["class"].lower()],
                x["position"][0],
                x["position"][1],
                rad2deg(x["yaw"]),
                0.0,
                x["extent"][1] * 2,
                x["extent"][0] * 2,
                -1 if x["class"].lower() != "static_car" else -999,
            ]
            for x in labels_data
            if x["class"].lower() not in self.car_types
            and x["class"].lower() in self.type_nums
            and (
                x["class"].lower() != "traffic_light"
                or (x["state"] in ["Red", "Yellow"] and x["affects_ego"])
            )
            and (x["class"] != "stop_sign" or x["affects_ego"])
        ]

        # ================================================================
        # Output objects (forecasting GT)
        # ================================================================
        offset = 1
        measurements_data_out = loaded_measurements[cur_idx + offset]
        labels_data_all_out   = loaded_labels[cur_idx + offset]

        # output_input_tf  = np.linalg.inv(ego_matrix) @ measurements_data_out["ego_matrix"]
        # next_pos = np.array(measurements_data_out["pos_global"][:2])
        # next_matrix = np.array(measurements_data_out["ego_matrix"])

        # dx = next_matrix[:2, 3] - ego_pos  # (2,)
        # # ego frame으로 변환
        # next_x =  cos_t * dx[0] + sin_t * dx[1]
        # next_y = -sin_t * dx[0] + cos_t * dx[1]

        # output_input_tf는 다음 프레임 차량들의 위치를 현재 ego frame으로 변환할 때 사용
        # 이 부분은 원래 코드 유지하되 ego_inv를 올바르게 구성
        ego_inv_correct = np.eye(4)
        ego_inv_correct[:2, :2] = np.array([[cos_t, sin_t], [-sin_t, cos_t]])
        ego_inv_correct[:2, 3]  = np.array([-cos_t * ego_pos[0] - sin_t * ego_pos[1],
                                            sin_t * ego_pos[0] - cos_t * ego_pos[1]])

        output_input_tf = ego_inv_correct @ np.array(measurements_data_out["ego_matrix"])
        output_input_yaw = ego_yaw - measurements_data_out["theta"]
        
        # print(f"ego_matrix:\n{ego_matrix}")
        # print(f"matrices[1] (다음 프레임):\n{np.array(matrices[1])}")

        output_cars = {
            x["id"]: [
                *(output_input_tf @ np.append(x["position"], [1]))[:2],
                rad2deg(x["yaw"] - output_input_yaw),
                x["speed"] * 3.6,
            ]
            for x in labels_data_all_out
            if "id" in x and "speed" in x
        }

        output_objects_matched = []
        for x in input_objects:
            object_id = x[-1]
            if object_id == -999:
                output_objects_matched.append(x[1:5])
            elif object_id in output_cars:
                output_objects_matched.append(output_cars[object_id])
            else:
                output_objects_matched.append([-999.0, -999.0, -999.0, -999.0])

        sample["output_floating"] = output_objects_matched
        sample["output"]          = self.quantize_box(output_objects_matched)

        # remove id
        input_objects     = [x[:-1] for x in input_objects]
        sample["input"]   = input_objects

        # ================================================================
        # NPC 근접 δ-가중치 + side-balance: 모델이 NPC "좌우(y)"를 쓰게 강제.
        #   진단(npc_sweep2.py): 모델이 NPC 거리는 쓰나 좌우는 무시 → "항상 왼쪽" bias.
        #   원인(gt_dir.py): 데이터 NPC 73% 우측(py<0) → "항상 왼쪽"이 다수결 정답.
        #   해법: 소수쪽(좌측 py>0)을 side_gain배 가중 → 좌우 균형 → y를 봐야만 맞춤.
        #   (lit_module에서 δ loss에만 적용. accel은 가중 안 함.)
        # ================================================================
        ot_range = self.cfg_train.get("overtake_range", 25.0)   # 정면 거리 게이트 (m)
        ot_lat   = self.cfg_train.get("overtake_lat",    6.0)   # 횡 밴드 (m)
        ot_gain  = self.cfg_train.get("overtake_gain",  15.0)   # 최대 δ 가중 = 1 + gain
        ot_side  = self.cfg_train.get("overtake_side_gain", 3.5)  # 좌측(소수 py>0) 추가배수
        # 가장 가까운 정면 NPC의 "좌우"로 가중 (다수 우측 ×1, 소수 좌측 ×side_gain)
        best_px, best_py = None, None
        for x in labels_data:
            if x.get("class", "").lower() in self.car_types and "position" in x:
                px, py = x["position"][0], x["position"][1]
                if 0.0 < px < ot_range and abs(py) < ot_lat:
                    if best_px is None or px < best_px:
                        best_px, best_py = px, py
        if best_px is not None:
            gate = (ot_range - best_px) / ot_range              # 가까울수록 →1
            side = ot_side if best_py > 0.0 else 1.0            # 좌측(소수)만 추가 가중
            sample["overtake_weight"] = float(1.0 + ot_gain * gate * side)
        else:
            sample["overtake_weight"] = 1.0

        # ================================================================
        # Parked cars augmentation (optional)
        # ================================================================
        if self.cfg_train.augment_parked:
            town = labels[0].decode().split("/")[-3].split("_")[0]
            if town == "Town10":
                town = "Town10HD"
            ego_pos   = measurements_data["pos_global"]
            ego_theta = measurements_data["theta"]

            idxs = self.parked_trees[town].query_ball_point(ego_pos, 30)
            if len(idxs) > 0:
                sample["parked_cars"] = np.array([
                    [self.type_nums["car"], x, y, yaw, 0, y_ex * 2, x_ex * 2]
                    for ((x, y), yaw, (x_ex, y_ex, _)) in zip(
                        self.parked_locations[town][idxs],
                        self.parked_rotations[town][idxs],
                        self.parked_extents[town][idxs],
                    )
                ])
                sample["parked_cars"][:, 1:3] -= ego_pos
                c, s = np.cos(ego_theta), np.sin(ego_theta)
                R = np.array([[c, -s], [s, c]])
                sample["parked_cars"][:, 1:3] = (R.T @ sample["parked_cars"][:, 1:3].T).T
                sample["parked_cars"][:, 3]   = normalize_angle_degree(
                    sample["parked_cars"][:, 3] - np.rad2deg(ego_theta)
                )
                sample["parked_cars_quant"] = np.array(
                    self.quantize_box(sample["parked_cars"][:, 1:5])
                )
            else:
                sample["parked_cars"]       = np.array([])
                sample["parked_cars_quant"] = np.array([])

            self.add_parked_cars(sample)

        # ================================================================
        # 캐시 저장 & augmentation
        # ================================================================
        if self.data_cache is not None:
            self.data_cache[labels[0].decode()] = sample

        if augment:
            sample = self.transform(sample)
            if self.data_cache is not None:
                sample.pop("BEV_aug", None)
                sample.pop("output_floating", None)
                self.data_cache[labels[0].decode() + "_aug"] = sample

        sample.pop("BEV_aug", None)
        sample.pop("output_floating", None)

        return sample

    def aug_sample(self, sample): #실제 데이터 증강 (장면 전체를 rigid transform 하는 증강)
        # In transfuser, translation gets subtracted and applied first
        translate = - np.array([0.0, sample["augmentation_translation"]])
        # In transfuser multiplizieren die R von links und transposen beides?
        rot = np.deg2rad(sample["augmentation_rotation"])

        if self.cfg_train.get("input_bev", False):
            sample["BEV"] = sample["BEV_aug"]

        input = np.array(sample["input"])
        if "output" in sample:
            output = np.array(sample["output_floating"])
            dummy_mask = output == -999.
        else:
            output = []
        waypoints = np.array(sample["waypoints"])
        route = np.array(sample["route"])
        route_original = np.array(sample["route_original"])

        # Translation
        if len(input) > 0:
            input[:, 1:3] += translate
        if len(output) > 0:
            output[:, :2] += translate
        waypoints += translate
        route += translate
        route_original += translate

        # Rotation
        c, s = np.cos(rot), np.sin(rot)
        R = np.array([[c, -s], [s, c]])

        if len(input) > 0:
            input[:, 1:3] = (R.T @ input[:, 1:3].T).T
        if len(output) > 0:
            output[:, :2] = (R.T @ output[:, :2].T).T
        waypoints = (R.T @ waypoints.T).T
        route = (R.T @ route.T).T
        route_original = (R.T @ route_original.T).T

        if len(input) > 0:
            input[:, 3] -= np.rad2deg(rot)
        if len(output) > 0:
            output[:, 2] -= np.rad2deg(rot)

        sample["input"] = input.tolist()
        if "output" in sample:
            output[dummy_mask] = -999.
            sample["output"] = self.quantize_box(output.tolist())
        sample["waypoints"] = waypoints.tolist()
        sample["route"] = route.tolist()
        sample["route_original"] = route_original.tolist()

        return sample

    def quantize_box(self, boxes):
        boxes = np.array(boxes)

        if len(boxes)==0:
            return boxes.tolist()

        # range of xy is [-30, 30]
        # range of yaw is [-360, 0]
        # range of speed is [0, 120]
        # range of extent is [0, 30]

        # Dummy mask:
        dummy_mask = boxes==-999

        # quantize xy
        boxes[:, 0] = (boxes[:, 0] + self.MAX_DISTANCE) / self.MAX_DISTANCE_DOUBLE
        boxes[:, 1] = (boxes[:, 1] + self.MAX_DISTANCE) / self.MAX_DISTANCE_DOUBLE

        # quantize yaw
        boxes[:, 2] = (boxes[:, 2] % 360) / 360

        # quantize speed
        boxes[:, 3] = boxes[:, 3] / 120

        boxes[:, 0] = np.clip(boxes[:, 0], 0, (1 + self.cfg.model.training.get("range_factor_front", 1)) / 2)
        boxes[:, 1:] = np.clip(boxes[:, 1:], 0, 1)

        size_pos = pow(2, self.cfg.model.pre_training.precision_pos)
        size_speed = pow(2, self.cfg.model.pre_training.precision_speed)
        size_angle = pow(2, self.cfg.model.pre_training.precision_angle)

        boxes[:, :2] = (boxes[:, :2] * (size_pos - 1)).round()
        boxes[:, 2] = (boxes[:, 2] * (size_angle - 1)).round()
        boxes[:, 3] = (boxes[:, 3] * (size_speed - 1)).round()

        boxes[dummy_mask] = -999

        return boxes.astype(np.int32).tolist()
    
    # This is only used for visualization
    def unquantize_box(self, boxes):
        boxes = np.array(boxes).astype(np.float32)

        if len(boxes)==0:
            return boxes.tolist()
        
        size_pos = pow(2, self.cfg.model.pre_training.precision_pos)
        size_speed = pow(2, self.cfg.model.pre_training.precision_speed)
        size_angle = pow(2, self.cfg.model.pre_training.precision_angle)

        boxes[:, :2] = boxes[:, :2] / (size_pos - 1)
        boxes[:, 2] = boxes[:, 2] / (size_angle - 1)
        boxes[:, 3] = boxes[:, 3] / (size_speed - 1)

        # unquantize xy
        boxes[:, 0] = boxes[:, 0] * self.MAX_DISTANCE_DOUBLE - self.MAX_DISTANCE
        boxes[:, 1] = boxes[:, 1] * self.MAX_DISTANCE_DOUBLE - self.MAX_DISTANCE

        # unquantize yaw
        boxes[:, 2] = normalize_angle_degree(boxes[:, 2] * 360)

        # unquantize speed
        boxes[:, 3] = boxes[:, 3] * 120 #TODO

        return boxes.tolist()


    # def filter_data_by_town(self, label_raw_path_all, split):
    #     # in case we want to train without T2 and T5
    #     label_raw_path = []
    #     if split == "train":
    #         for path in label_raw_path_all:
    #             if "Town02" in path or "Town05" in path:
    #                 continue
    #             label_raw_path.append(path)
    #     elif split == "val":
    #         for path in label_raw_path_all:
    #             if "Town02" in path or "Town05" in path:
    #                 label_raw_path.append(path)
    #     elif split == "all":
    #         label_raw_path = label_raw_path_all
            
    #     return label_raw_path

def interpolate_route(points):
    route = np.concatenate((np.zeros_like(points[:1]),  points)) # Add 0 to front
    shift = np.roll(route, 1, axis=0) # Shift by 1
    shift[0] = shift[1] # Set wraparound value to 0

    dists = np.linalg.norm(route-shift, axis=1)
    dists = np.cumsum(dists)
    dists += np.arange(0, len(dists))*1e-4 # Prevents dists not being strictly increasing

    x = np.arange(0, 20, 1)
    interp_points = np.array([np.interp(x, dists, route[:, 0]), np.interp(x, dists, route[:, 1])]).T

    return interp_points

def generate_batch(data_batch): # PlanT Transfomer가 바로 먹을 수 있는 최종 배치 딕셔너리를 만들어주는 함수 
    maxseq = max([len(sample["input"]) for sample in data_batch])
    B = len(data_batch)

    x_batch_objs = [[0, 0, 0, 0, 0, 0, 0]]  # Padding at idx 0
    y_batch_objs = [[-999, -999, -999, -999]]  # Padding

    batch_idxs = torch.zeros((B, maxseq), dtype=torch.int32)

    keys = [x for x in data_batch[0] if x not in ["input", "output"]]

    if "mpc_controls" not in keys and "mpc_controls" in data_batch[0]:
        keys.append("mpc_controls")

    batches = {key: [] for key in keys}
    n = 1  # Padding is 0

    for i, sample in enumerate(data_batch):
        # Input
        n_sample = len(sample["input"])
        batch_idxs[i, :n_sample] = torch.arange(n, n+n_sample)
        n += n_sample

        x_batch_objs.extend(sample["input"])
        y_batch_objs.extend(sample["output"])

        for key in keys:
            if key == "speed_limit":
                batches[key].append(torch.tensor(sample[key], dtype=torch.int))
            else:
                if torch.is_tensor(sample[key]):
                    batches[key].append(sample[key].type(torch.float32))
                else:
                    batches[key].append(torch.tensor(sample[key], dtype=torch.float32))

    batches = {key: torch.stack(value) for key, value in batches.items()}
    batches["idxs"] = batch_idxs
    batches["x_objs"] = torch.tensor(x_batch_objs, dtype=torch.float32)
    batches["y_objs"] = torch.tensor(y_batch_objs, dtype=torch.long)

    return batches


if __name__=="__main__":
    import yaml
    # Read YAML file
    with open("/workspace/plant2/PlanT/config/config.yaml", 'r') as stream:
        cfg = yaml.safe_load(stream)

    with open("/workspace/plant2/PlanT/config/model/PlanT.yaml", 'r') as stream:
        plnt = yaml.safe_load(stream)

    cfg["model"] = plnt

    cfg["visualize"] = False


    # import warnings
    # while 1:       

    #     warnings.warn("This is a custom warning message.")
    #     print("The program continues to run after the warning.")

    cfg["trainset_size"] = 1
    class DictAsMember(dict):
        def __getattr__(self, name):
            value = self[name]
            if isinstance(value, dict):
                value = DictAsMember(value)
            return value

    cfg = DictAsMember(cfg)

    ds = PlanTDataset("/workspace/plant2/carla_garage/mpc_plant_dataset_completed", cfg)

    print(generate_batch([ds[255], ds[256], ds[257]]).keys())
