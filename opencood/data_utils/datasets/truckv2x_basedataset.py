# -*- coding: utf-8 -*-
"""
TRUCKV2XBaseDataset: Clean-room TruckV2X BaseDataset for official OpenCOOD.

Strictly follows the TruckV2X RA-L 2025 paper protocol:
  - 4 native agent folders per scene: tractor, trailer, cav, roadside
  - Multi-LiDAR fusion per agent (2 LiDARs on tractor/trailer, 1 on cav/roadside)
  - Optional multi-camera (5 on tractor/trailer, 4 on cav, 1 on roadside) & IMU/speed
  - Setting A (Table III): unified Truck (tractor+trailer early-fused), CAV, RSU
  - Setting B (4-agent IoV): Tractor, Trailer, CAV, RSU as 4 independent nodes
  - Setting B-2 (Table IV): Tractor + Trailer (2 independent nodes)
  - Case-insensitive 3-class mapping: 0=Light (car, van), 1=Heavy (truck, bus,
    ego_tractor, ego_trailer), 2=VRU (pedestrian, bicycle, motorcycle)
  - Exact per-agent LiDAR point-count GT filtering (>=5 pts VRU, >=15 pts Vehicle)
  - Exact own-body point masking & ego-only GT exclusion
  - Articulation angle theta & angular rate theta_dot computation
  - Full wild_setting support: async delay, localization noise, articulation yaw noise,
    and Bernoulli link packet drop
"""

import os
import math
import pickle
import hashlib
from collections import OrderedDict

import numpy as np

import opencood.utils.pcd_utils as pcd_utils
from opencood.data_utils.datasets.basedataset import BaseDataset
from opencood.data_utils.augmentor.data_augmentor import DataAugmentor
from opencood.hypes_yaml.yaml_utils import load_yaml_fast
from opencood.utils import box_utils
from opencood.utils.transformation_utils import x1_to_x2


# Official TruckV2X RA-L 2025 3-class taxonomy (case-insensitive)
CLASS_NAME_TO_ID = {
    'car': 0,
    'van': 0,
    'truck': 1,
    'bus': 1,
    'ego_tractor': 1,
    'ego_trailer': 1,
    'pedestrian': 2,
    'bicycle': 2,
    'motorcycle': 2,
}

CLASS_ID_TO_NAME = {
    0: 'Light',
    1: 'Heavy',
    2: 'VRU',
}

# Agent type IDs for heterogeneity-aware fusion (Phase 2 ArticComm)
AGENT_TYPE_ID = {
    'truck': 0,
    'tractor': 0,
    'trailer': 1,
    'cav': 2,
    'roadside': 3,
}

RAW_AGENT_FOLDERS = ('tractor', 'trailer', 'cav', 'roadside')


def wrap_angle_deg(angle_deg):
    """Wrap angle in degrees to [-180, 180]."""
    return float((angle_deg + 180.0) % 360.0 - 180.0)


def map_truckv2x_class(raw_type):
    """Map raw TruckV2X object type string (case-insensitive) to {0, 1, 2} or -1."""
    if raw_type is None:
        return -1
    return CLASS_NAME_TO_ID.get(str(raw_type).strip().lower(), -1)


def get_canonical_pose(raw_agent, yaml_data):
    """
    Return canonical 6-DoF world pose [x, y, z, roll, yaw, pitch] for a raw agent.

    Note: In TruckV2X, roadside YAML `ego_pose[2]` is hardcoded to 4.0 even on elevated
    towns (Town15_0/Town15_1 z~164m, Town3_3 z~12m), whereas `lidar0_pose` always holds
    the true world coordinates. For tractor/trailer/cav, `ego_pose` is the level road-plane
    chassis center (eliminating tractor's +2.5 deg LiDAR pitch tilt).
    """
    if raw_agent == 'roadside':
        return list(yaml_data['lidar0_pose'])
    return list(yaml_data['ego_pose'])


def build_object_corners_in_frame(obj_content, target_pose):
    """
    Project a single TruckV2X YAML object entry into `target_pose` frame as (8, 3) corners.
    Verified geometrically: TruckV2X `center` is already in world orientation, so box
    world center = location + center.
    """
    loc = obj_content['location']
    center = obj_content['center']
    angle = obj_content['angle']
    extent = obj_content['extent']
    obj_pose = [
        loc[0] + center[0],
        loc[1] + center[1],
        loc[2] + center[2],
        angle[0], angle[1], angle[2],
    ]
    obj2target = x1_to_x2(obj_pose, target_pose)
    bbx = box_utils.create_bbx(extent).T  # (3, 8)
    bbx_h = np.vstack((bbx, np.ones((1, 8), dtype=np.float64)))
    corners = (obj2target @ bbx_h)[:3, :].T  # (8, 3)
    return corners.astype(np.float32)


class TRUCKV2XBaseDataset(BaseDataset):
    """
    Base dataset for TruckV2X supporting Early, Late, and Intermediate fusion.
    Inherits collate/augment utilities from official OpenCOOD `BaseDataset` while
    implementing full TruckV2X multi-LiDAR, 3-class, articulation-aware loading.
    """

    def __init__(self, params, visualize=False, train=True):
        # Do NOT call BaseDataset.__init__ because OPV2V folder indexing assumes
        # integer CAV IDs and single `<ts>.pcd` files. Initialize BaseDataset
        # attributes directly and cleanly.
        self.params = params
        self.visualize = visualize
        self.train = train

        self.pre_processor = None
        self.post_processor = None
        self.data_augmentor = DataAugmentor(params.get('data_augment', []), train)

        # TruckV2X specific configuration
        tv2x_cfg = params.get('truckv2x', {})
        self.setting = tv2x_cfg.get('setting', 'setting_a')  # setting_a | setting_b | setting_b_2agent | single_agent
        self.ego_agent_cfg = tv2x_cfg.get('ego_agent', 'truck' if self.setting == 'setting_a' else 'tractor')
        self.comm_range = float(tv2x_cfg.get('comm_range', 300.0))
        self.load_camera = bool(tv2x_cfg.get('load_camera', False))
        self.filter_gt_by_points = bool(tv2x_cfg.get('filter_gt_by_points', True))
        self.min_pts_vru = int(tv2x_cfg.get('min_pts_vru', 5))
        self.min_pts_vehicle = int(tv2x_cfg.get('min_pts_vehicle', 15))
        self.mask_own_body = bool(tv2x_cfg.get('mask_own_body', True))
        self.own_body_margin = float(tv2x_cfg.get('own_body_margin', 0.15))
        self.ground_align = bool(tv2x_cfg.get('ground_align', False))
        self.rsu_nominal_height = float(tv2x_cfg.get('rsu_nominal_height', 4.0))
        self.ego_only = bool(tv2x_cfg.get('ego_only', False))

        # Active logical agents determined by setting
        if 'active_agents' in tv2x_cfg and tv2x_cfg['active_agents'] is not None:
            self.active_agents = list(tv2x_cfg['active_agents'])
        elif self.setting == 'setting_a':
            self.active_agents = ['truck', 'cav', 'roadside']
        elif self.setting == 'setting_b':
            self.active_agents = ['tractor', 'trailer', 'cav', 'roadside']
        elif self.setting == 'setting_b_2agent':
            self.active_agents = ['tractor', 'trailer']
        elif self.setting == 'single_agent':
            assert self.ego_agent_cfg != 'random', 'single_agent requires fixed ego_agent'
            self.active_agents = [self.ego_agent_cfg]
        else:
            raise ValueError(f'Unknown truckv2x setting: {self.setting}')

        # Optional precomputed visibility cache (strictly deterministic raw-data point counts)
        self.use_visibility_cache = bool(tv2x_cfg.get('use_visibility_cache', True))
        self.visibility_cache = None
        cache_path = tv2x_cfg.get('visibility_cache_path', None)
        cache_dir = tv2x_cfg.get('visibility_cache_dir', None)
        if self.use_visibility_cache and cache_path is None and cache_dir:
            split_root = params['root_dir'] if self.train else params['validate_dir']
            split_name = os.path.basename(os.path.normpath(split_root))
            cand = os.path.join(cache_dir, f'visibility_{split_name}.pkl')
            if os.path.exists(cand):
                cache_path = cand
        if self.use_visibility_cache and cache_path and os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                self.visibility_cache = pickle.load(f)

        # Wild setting (delay, localization noise, articulation error, packet drop)
        if 'wild_setting' in params and params['wild_setting'] is not None:
            ws = params['wild_setting']
            self.seed = int(ws.get('seed', 42))
            self.async_flag = bool(ws.get('async', False))
            self.async_mode = ws.get('async_mode', 'sim')
            self.async_overhead = float(ws.get('async_overhead', 0.0))  # ms

            self.loc_err_flag = bool(ws.get('loc_err', False))
            self.xyz_noise_std = float(ws.get('xyz_std', 0.0))
            self.ryp_noise_std = float(ws.get('ryp_std', 0.0))

            self.artic_err_flag = bool(ws.get('artic_err', False))
            self.artic_yaw_std = float(ws.get('artic_yaw_std', 0.0))

            self.packet_drop_prob = float(ws.get('packet_drop_prob', 0.0))

            self.data_size = float(ws.get('data_size', 0.0))
            self.transmission_speed = float(ws.get('transmission_speed', 27.0))
            self.backbone_delay = float(ws.get('backbone_delay', 0.0))
        else:
            self.seed = 42
            self.async_flag = False
            self.async_mode = 'sim'
            self.async_overhead = 0.0
            self.loc_err_flag = False
            self.xyz_noise_std = 0.0
            self.ryp_noise_std = 0.0
            self.artic_err_flag = False
            self.artic_yaw_std = 0.0
            self.packet_drop_prob = 0.0
            self.data_size = 0.0
            self.transmission_speed = 27.0
            self.backbone_delay = 0.0

        # Root directory (train vs validate/test)
        if self.train:
            root_dir = params['root_dir']
        else:
            root_dir = params['validate_dir']
        self.root_dir = root_dir

        if 'train_params' not in params or 'max_cav' not in params['train_params']:
            self.max_cav = max(4, len(self.active_agents))
        else:
            self.max_cav = int(params['train_params']['max_cav'])

        # Scene discovery with optional smoke-test filtering
        all_scene_names = sorted([
            x for x in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, x))
        ])
        scene_whitelist = tv2x_cfg.get('scene_whitelist', None)
        if scene_whitelist is not None:
            allowed = set(scene_whitelist)
            all_scene_names = [s for s in all_scene_names if s in allowed]
        max_scenes = tv2x_cfg.get('max_scenes', None)
        if max_scenes is not None and int(max_scenes) > 0:
            all_scene_names = all_scene_names[:int(max_scenes)]

        assert len(all_scene_names) > 0, f'No TruckV2X scenes found in {root_dir}'

        # Build scenario_database:
        #   {scenario_idx: {'scene_name': str, 'timestamps': list[str],
        #                   'raw_agents': {raw_agent: {ts: {'yaml': ..., 'lidars': ..., 'cameras': ...}}}}}
        self.scenario_database = OrderedDict()
        self.len_record = []

        for sc_idx, scene_name in enumerate(all_scene_names):
            scene_dir = os.path.join(root_dir, scene_name)
            raw_agents_db = OrderedDict()
            common_ts = None

            for raw_agent in RAW_AGENT_FOLDERS:
                agent_dir = os.path.join(scene_dir, raw_agent)
                if not os.path.isdir(agent_dir):
                    raise FileNotFoundError(f'Missing {raw_agent} folder in {scene_dir}')

                files = os.listdir(agent_dir)
                yaml_files = sorted([
                    f for f in files
                    if f.endswith('.yaml') and 'additional' not in f
                ])
                ts_list = [f[:-5] for f in yaml_files]
                ts_set = set(ts_list)
                common_ts = ts_set if common_ts is None else (common_ts & ts_set)

                # Index lidars and cameras per timestamp
                agent_ts_db = OrderedDict()
                file_set = set(files)
                for ts in ts_list:
                    lidars = OrderedDict()
                    for k in range(2):
                        lname = f'{ts}_lidar{k}.pcd'
                        if lname in file_set:
                            lidars[f'lidar{k}'] = os.path.join(agent_dir, lname)

                    cameras = OrderedDict()
                    for k in range(5):
                        cname = f'{ts}_camera{k}.jpg'
                        if cname in file_set:
                            cameras[f'camera{k}'] = os.path.join(agent_dir, cname)

                    agent_ts_db[ts] = {
                        'yaml': os.path.join(agent_dir, f'{ts}.yaml'),
                        'lidars': lidars,
                        'cameras': cameras,
                    }
                raw_agents_db[raw_agent] = agent_ts_db

            timestamps = sorted(common_ts)
            assert len(timestamps) > 0, f'No synchronized timestamps in {scene_dir}'

            self.scenario_database[sc_idx] = {
                'scene_name': scene_name,
                'timestamps': timestamps,
                'raw_agents': raw_agents_db,
            }
            prev_len = self.len_record[-1] if self.len_record else 0
            self.len_record.append(prev_len + len(timestamps))

    def __len__(self):
        return self.len_record[-1]

    def _get_rng(self, idx, tag):
        """
        Return a deterministic RNG during evaluation (per seed, idx, tag) and
        non-deterministic RNG during training. Fixes official OpenCOOD's constant-seed bug.
        """
        if self.train:
            return np.random.default_rng()
        h = hashlib.md5(f'{self.seed}_{idx}_{tag}'.encode('utf-8')).hexdigest()
        sub_seed = int(h[:8], 16)
        return np.random.default_rng(sub_seed)

    def _select_ego_agent(self, idx):
        """Select ego logical agent for frame `idx`."""
        if self.ego_agent_cfg == 'random':
            rng = self._get_rng(idx, 'ego_select')
            return str(self.active_agents[int(rng.integers(0, len(self.active_agents)))])
        assert self.ego_agent_cfg in self.active_agents, (
            f'Configured ego_agent "{self.ego_agent_cfg}" not in active_agents {self.active_agents}'
        )
        return self.ego_agent_cfg

    def _add_loc_noise_rng(self, pose, xyz_std, ryp_std, rng):
        """Add Gaussian localization noise [x, y, z, roll, yaw, pitch] using given RNG."""
        xyz_noise = rng.normal(0.0, xyz_std, size=3) if xyz_std > 0 else np.zeros(3)
        yaw_noise = float(rng.normal(0.0, ryp_std)) if ryp_std > 0 else 0.0
        return [
            pose[0] + float(xyz_noise[0]),
            pose[1] + float(xyz_noise[1]),
            pose[2] + float(xyz_noise[2]),
            pose[3],
            pose[4] + yaw_noise,
            pose[5],
        ]

    def _calc_time_delay_frames(self, is_ego, rng):
        """Compute frame delay (10 Hz -> 100 ms/frame) for collaborator agents."""
        if is_ego or not self.async_flag:
            return 0
        if self.async_mode == 'real':
            overhead_noise = float(rng.uniform(0.0, self.async_overhead))
            tc = self.data_size / max(self.transmission_speed, 1e-6) * 1000.0
            delay_ms = int(overhead_noise + tc + self.backbone_delay)
        else:
            delay_ms = int(abs(self.async_overhead))
        return max(0, delay_ms // 100)

    def _load_raw_agent_lidar_in_pose(self, raw_agent_db, ts, yaml_data, target_pose,
                                      mask_own_ids=None, extra_yaw_noise_deg=0.0):
        """
        Load all LiDAR scans (`lidar0`, `lidar1`) for a raw agent at timestamp `ts`,
        transform them into `target_pose`, and optionally mask points hitting own body.
        """
        ts_entry = raw_agent_db[ts]
        clouds = []
        for lkey, pcd_path in ts_entry['lidars'].items():
            pts = pcd_utils.pcd_to_np(pcd_path)
            if pts.shape[0] == 0:
                continue
            lpose = list(yaml_data[f'{lkey}_pose'])
            if abs(extra_yaw_noise_deg) > 1e-6:
                lpose[4] = lpose[4] + extra_yaw_noise_deg
            T = x1_to_x2(lpose, target_pose)
            xyz = pts[:, :3].astype(np.float64)
            xyz_proj = (xyz @ T[:3, :3].T) + T[:3, 3]
            out = np.empty_like(pts, dtype=np.float32)
            out[:, :3] = xyz_proj.astype(np.float32)
            out[:, 3] = pts[:, 3]
            clouds.append(out)

        if not clouds:
            return np.zeros((0, 4), dtype=np.float32)
        fused = np.vstack(clouds)

        if self.mask_own_body and mask_own_ids:
            obj_dict = yaml_data.get('object', {})
            keep = np.ones((fused.shape[0],), dtype=bool)
            for oid in mask_own_ids:
                oid_str = str(oid)
                if oid_str in obj_dict:
                    corners = build_object_corners_in_frame(obj_dict[oid_str], target_pose)
                    hit = pcd_utils.mask_points_in_box3d(fused, corners, margin=self.own_body_margin)
                    keep &= ~hit
            fused = fused[keep]

        return fused

    def _load_logical_agent_frame(self, raw_agents_db, logical_agent, ts, yaml_cache,
                                  artic_yaw_noise_deg=0.0, load_lidar=True, load_cam=False):
        """
        Load fused LiDAR, canonical pose, raw candidate objects, IMU, speed, and optional
        cameras for a logical agent (`truck`, `tractor`, `trailer`, `cav`, `roadside`) at `ts`.
        """
        def get_yaml(raw_name):
            key = (raw_name, ts)
            if key not in yaml_cache:
                yaml_cache[key] = load_yaml_fast(raw_agents_db[raw_name][ts]['yaml'])
            return yaml_cache[key]

        cameras = OrderedDict()

        if logical_agent == 'truck':
            y_tr = get_yaml('tractor')
            y_tl = get_yaml('trailer')
            ref_pose = get_canonical_pose('tractor', y_tr)
            own_ids = [y_tr.get('id'), y_tl.get('id')]
            own_ids = [x for x in own_ids if x is not None]

            lidar_np = None
            if load_lidar:
                p_tr = self._load_raw_agent_lidar_in_pose(
                    raw_agents_db['tractor'], ts, y_tr, ref_pose, mask_own_ids=own_ids
                )
                p_tl = self._load_raw_agent_lidar_in_pose(
                    raw_agents_db['trailer'], ts, y_tl, ref_pose,
                    mask_own_ids=own_ids, extra_yaw_noise_deg=artic_yaw_noise_deg
                )
                if p_tr.shape[0] > 0 and p_tl.shape[0] > 0:
                    lidar_np = np.vstack((p_tr, p_tl))
                elif p_tr.shape[0] > 0:
                    lidar_np = p_tr
                else:
                    lidar_np = p_tl

            # Merge raw candidate object dicts from tractor & trailer
            raw_objects = {}
            raw_objects.update(y_tl.get('object', {}))
            raw_objects.update(y_tr.get('object', {}))

            speed_vec = list(y_tr.get('ego_speed', [0.0, 0.0, 0.0]))
            imu = y_tr.get('IMU', None)
            sensor_height = float(y_tr['lidar0_pose'][2] - y_tr['ego_pose'][2])

            if load_cam:
                for raw_sub, y_sub in (('tractor', y_tr), ('trailer', y_tl)):
                    for ck, cpath in raw_agents_db[raw_sub][ts]['cameras'].items():
                        cameras[f'{raw_sub}_{ck}'] = {
                            'path': cpath,
                            'meta': y_sub.get(ck, None),
                        }
        else:
            y = get_yaml(logical_agent)
            ref_pose = get_canonical_pose(logical_agent, y)
            own_ids = [y['id']] if 'id' in y and y['id'] is not None else []

            lidar_np = None
            if load_lidar:
                lidar_np = self._load_raw_agent_lidar_in_pose(
                    raw_agents_db[logical_agent], ts, y, ref_pose, mask_own_ids=own_ids
                )

            raw_objects = dict(y.get('object', {}))
            speed_vec = list(y.get('ego_speed', [0.0, 0.0, 0.0]))
            imu = y.get('IMU', None)
            if logical_agent == 'roadside':
                sensor_height = self.rsu_nominal_height
            else:
                sensor_height = float(y['lidar0_pose'][2] - y['ego_pose'][2])

            if load_cam:
                for ck, cpath in raw_agents_db[logical_agent][ts]['cameras'].items():
                    cameras[ck] = {
                        'path': cpath,
                        'meta': y.get(ck, None),
                    }

        # Optional ground alignment for Phase 2 ArticComm (levels RSU height to road plane)
        if self.ground_align and logical_agent == 'roadside':
            # Estimate road elevation offset beneath RSU from near-range p05 z (fallback -4.0m)
            dz_ground = -self.rsu_nominal_height
            if lidar_np is not None and lidar_np.shape[0] > 100:
                r2 = lidar_np[:, 0] ** 2 + lidar_np[:, 1] ** 2
                near = lidar_np[r2 < 900.0]  # within 30m
                if near.shape[0] >= 50:
                    dz_est = float(np.percentile(near[:, 2], 5))
                    if -8.0 <= dz_est <= -1.5:
                        dz_ground = dz_est
            # Shift RSU canonical pose down to road level and shift points upward by -dz_ground
            ref_pose = list(ref_pose)
            ref_pose[2] = ref_pose[2] + dz_ground
            if lidar_np is not None and lidar_np.shape[0] > 0:
                lidar_np = lidar_np.copy()
                lidar_np[:, 2] = lidar_np[:, 2] - dz_ground

        speed_scalar = float(np.linalg.norm(speed_vec))
        return {
            'pose': ref_pose,
            'lidar_np': lidar_np,
            'raw_objects': raw_objects,
            'own_ids': [str(x) for x in own_ids],
            'speed_vec': speed_vec,
            'speed_scalar': speed_scalar,
            'imu': imu,
            'sensor_height': sensor_height,
            'cameras': cameras,
        }

    def _filter_agent_objects(self, scene_name, ts, logical_agent, raw_objects,
                              agent_pose, agent_lidar_np, exclude_ids, exclude_types):
        """
        Apply exact TruckV2X 3-class mapping and per-agent LiDAR point-count filtering:
          - VRU (cls_id=2): >= self.min_pts_vru (5)
          - Light/Heavy (cls_id=0,1): >= self.min_pts_vehicle (15)
        Uses precomputed deterministic cache if available, else computes exact 3D OBB counts.
        """
        # Filter candidates by valid class & exclusion rules first
        cand_ids = []
        cand_objs = []
        cand_cls = []
        for oid, obj in raw_objects.items():
            oid_str = str(oid)
            if oid_str in exclude_ids:
                continue
            raw_type = str(obj.get('type', '')).strip().lower()
            if raw_type in exclude_types:
                continue
            cls_id = map_truckv2x_class(raw_type)
            if cls_id < 0:
                continue
            cand_ids.append(oid_str)
            cand_objs.append(obj)
            cand_cls.append(cls_id)

        if not cand_ids:
            return {}

        if not self.filter_gt_by_points:
            filtered = {}
            for oid_str, obj, cls_id in zip(cand_ids, cand_objs, cand_cls):
                entry = dict(obj)
                entry['cls_id'] = cls_id
                filtered[oid_str] = entry
            return filtered

        # Check visibility cache first
        cached_counts = None
        if self.visibility_cache is not None:
            sc_cache = self.visibility_cache.get(scene_name, None)
            if sc_cache is not None:
                ts_cache = sc_cache.get(ts, None)
                if ts_cache is not None:
                    cached_counts = ts_cache.get(logical_agent, None)

        if cached_counts is not None:
            counts = np.array([cached_counts.get(oid_str, 0) for oid_str in cand_ids], dtype=np.int32)
        else:
            # Exact on-the-fly 3D OBB point counting in agent's own LiDAR frame
            corners_list = [build_object_corners_in_frame(obj, agent_pose) for obj in cand_objs]
            boxes_corners = np.stack(corners_list, axis=0)  # (M, 8, 3)
            counts = pcd_utils.count_points_in_boxes3d(agent_lidar_np, boxes_corners)

        filtered = {}
        for oid_str, obj, cls_id, cnt in zip(cand_ids, cand_objs, cand_cls, counts):
            min_pts = self.min_pts_vru if cls_id == 2 else self.min_pts_vehicle
            if int(cnt) >= min_pts:
                entry = dict(obj)
                entry['cls_id'] = cls_id
                entry['num_pts'] = int(cnt)
                filtered[oid_str] = entry
        return filtered

    def retrieve_base_data(self, idx, cur_ego_pose_flag=True):
        """
        Retrieve synchronized (or delayed/noisy under wild_setting) multi-agent TruckV2X
        frame data strictly following OpenCOOD's `base_data_dict` interface.

        Guarantees:
          1. Ego agent is ALWAYS the first key in the returned OrderedDict.
          2. GT objects ALWAYS come from `timestamp_cur` (uncorrupted current-time GT).
          3. Per-agent GT filtering uses each agent's own current-timestamp LiDAR points.
          4. `ego_visible_ids` records GT objects visible to ego alone (for exact ORR).
        """
        # Locate scenario and timestamp index
        scenario_index = 0
        for i, ele in enumerate(self.len_record):
            if idx < ele:
                scenario_index = i
                break
        sc_db = self.scenario_database[scenario_index]
        scene_name = sc_db['scene_name']
        timestamps = sc_db['timestamps']
        raw_agents_db = sc_db['raw_agents']

        ts_idx = idx if scenario_index == 0 else idx - self.len_record[scenario_index - 1]
        ts_cur = timestamps[ts_idx]
        ts_prev = timestamps[max(0, ts_idx - 1)]

        # Per-call YAML cache so each file is parsed at most once
        yaml_cache = {}

        def get_raw_yaml(raw_name, ts):
            key = (raw_name, ts)
            if key not in yaml_cache:
                yaml_cache[key] = load_yaml_fast(raw_agents_db[raw_name][ts]['yaml'])
            return yaml_cache[key]

        # Compute exact tractor-trailer articulation angle theta(t) & rate theta_dot(t)
        y_tr_cur = get_raw_yaml('tractor', ts_cur)
        y_tl_cur = get_raw_yaml('trailer', ts_cur)
        theta_cur = wrap_angle_deg(y_tl_cur['ego_pose'][4] - y_tr_cur['ego_pose'][4])
        if ts_idx > 0:
            y_tr_prev = get_raw_yaml('tractor', ts_prev)
            y_tl_prev = get_raw_yaml('trailer', ts_prev)
            theta_prev = wrap_angle_deg(y_tl_prev['ego_pose'][4] - y_tr_prev['ego_pose'][4])
            theta_rate = wrap_angle_deg(theta_cur - theta_prev) / 0.1  # deg/s at 10 Hz
        else:
            theta_rate = 0.0

        # Choose ego agent and order agents with ego ALWAYS first
        ego_agent = self._select_ego_agent(idx)
        if self.ego_only:
            ordered_agents = [ego_agent]
        else:
            ordered_agents = [ego_agent] + [a for a in self.active_agents if a != ego_agent]

        # Determine which object IDs / types belong to the ego vehicle's own body
        # (excluded from GT only for ego; external cooperating agents remain valid targets!)
        exclude_ids = set()
        exclude_types = set()
        if ego_agent in ('truck', 'tractor', 'trailer'):
            if 'id' in y_tr_cur:
                exclude_ids.add(str(y_tr_cur['id']))
            if 'id' in y_tl_cur:
                exclude_ids.add(str(y_tl_cur['id']))
            exclude_types.update(('ego_tractor', 'ego_trailer'))
        elif ego_agent == 'cav':
            y_cav_cur = get_raw_yaml('cav', ts_cur)
            if 'id' in y_cav_cur:
                exclude_ids.add(str(y_cav_cur['id']))
        # roadside has no vehicle body -> exclude nothing

        # Load ego frame at ts_cur
        ego_frame_cur = self._load_logical_agent_frame(
            raw_agents_db, ego_agent, ts_cur, yaml_cache,
            load_lidar=True, load_cam=self.load_camera
        )
        cur_ego_pose = ego_frame_cur['pose']

        # Filter ego's own visible GT objects
        ego_filtered_objs = self._filter_agent_objects(
            scene_name, ts_cur, ego_agent,
            ego_frame_cur['raw_objects'], cur_ego_pose, ego_frame_cur['lidar_np'],
            exclude_ids, exclude_types
        )
        ego_visible_ids = set(ego_filtered_objs.keys())

        data = OrderedDict()

        for agent_name in ordered_agents:
            is_ego = (agent_name == ego_agent)
            rng = self._get_rng(idx, agent_name)

            # Packet drop simulation for collaborator links (Exp 4)
            if not is_ego and self.packet_drop_prob > 0.0:
                if float(rng.uniform(0.0, 1.0)) < self.packet_drop_prob:
                    continue

            # Delay calculation (collaborators only)
            delay_frames = self._calc_time_delay_frames(is_ego, rng)
            ts_idx_delay = max(0, ts_idx - delay_frames)
            actual_delay = ts_idx - ts_idx_delay
            ts_delay = timestamps[ts_idx_delay]

            # Articulation yaw error (Exp 4)
            artic_yaw_noise = 0.0
            if self.artic_err_flag and self.artic_yaw_std > 0.0:
                if agent_name in ('trailer', 'truck'):
                    artic_yaw_noise = float(rng.normal(0.0, self.artic_yaw_std))

            if is_ego:
                cur_frame = ego_frame_cur
                delay_frame = ego_frame_cur
                filtered_objs = ego_filtered_objs
            else:
                # Check if we need current-frame LiDAR for on-the-fly GT visibility filtering
                has_cache = (
                    self.visibility_cache is not None and
                    scene_name in self.visibility_cache and
                    ts_cur in self.visibility_cache[scene_name] and
                    agent_name in self.visibility_cache[scene_name][ts_cur]
                )
                need_cur_lidar = (self.filter_gt_by_points and not has_cache) or (actual_delay == 0)
                cur_frame = self._load_logical_agent_frame(
                    raw_agents_db, agent_name, ts_cur, yaml_cache,
                    artic_yaw_noise_deg=(artic_yaw_noise if (actual_delay == 0 and agent_name == 'truck') else 0.0),
                    load_lidar=need_cur_lidar, load_cam=(self.load_camera and actual_delay == 0)
                )
                if actual_delay == 0:
                    delay_frame = cur_frame
                else:
                    delay_frame = self._load_logical_agent_frame(
                        raw_agents_db, agent_name, ts_delay, yaml_cache,
                        artic_yaw_noise_deg=(artic_yaw_noise if agent_name == 'truck' else 0.0),
                        load_lidar=True, load_cam=self.load_camera
                    )
                filtered_objs = self._filter_agent_objects(
                    scene_name, ts_cur, agent_name,
                    cur_frame['raw_objects'], cur_frame['pose'], cur_frame['lidar_np'],
                    exclude_ids, exclude_types
                )

            # Check communication range (at current timestamp)
            cur_agent_pose = list(cur_frame['pose'])
            dist_to_ego = math.hypot(
                cur_agent_pose[0] - cur_ego_pose[0],
                cur_agent_pose[1] - cur_ego_pose[1],
            )
            if not is_ego and dist_to_ego > self.comm_range:
                continue

            # Delayed ego pose (when cur_ego_pose_flag=False)
            if actual_delay == 0:
                delay_ego_pose = cur_ego_pose
            else:
                ego_delay_frame = self._load_logical_agent_frame(
                    raw_agents_db, ego_agent, ts_delay, yaml_cache,
                    load_lidar=False, load_cam=False
                )
                delay_ego_pose = ego_delay_frame['pose']

            delay_agent_pose = list(delay_frame['pose'])
            noisy_delay_pose = list(delay_agent_pose)
            noisy_cur_pose = list(cur_agent_pose)

            # Apply localization noise to collaborators
            if not is_ego and self.loc_err_flag:
                noisy_delay_pose = self._add_loc_noise_rng(
                    noisy_delay_pose, self.xyz_noise_std, self.ryp_noise_std, rng
                )
                noisy_cur_pose = self._add_loc_noise_rng(
                    noisy_cur_pose, self.xyz_noise_std, self.ryp_noise_std, rng
                )

            # Apply articulation yaw noise to trailer pose in Setting B
            if not is_ego and self.artic_err_flag and agent_name == 'trailer' and abs(artic_yaw_noise) > 1e-6:
                noisy_delay_pose[4] += artic_yaw_noise
                noisy_cur_pose[4] += artic_yaw_noise

            if cur_ego_pose_flag:
                transformation_matrix = x1_to_x2(noisy_delay_pose, cur_ego_pose)
                spatial_correction_matrix = np.eye(4, dtype=np.float64)
            else:
                transformation_matrix = x1_to_x2(noisy_delay_pose, delay_ego_pose)
                spatial_correction_matrix = x1_to_x2(delay_ego_pose, cur_ego_pose)

            # True uncorrupted transform for GT projection (e.g. Late Fusion evaluation)
            gt_transformation_matrix = x1_to_x2(cur_agent_pose, cur_ego_pose)

            params_dict = {
                'lidar_pose': noisy_delay_pose,
                'true_ego_pos': cur_agent_pose,
                'ego_speed': delay_frame['speed_scalar'],
                'ego_speed_vec': delay_frame['speed_vec'],
                'IMU': delay_frame['imu'],
                'vehicles': filtered_objs,  # OpenCOOD standard key consumed by Postprocessor
                'transformation_matrix': transformation_matrix,
                'gt_transformation_matrix': gt_transformation_matrix,
                'spatial_correction_matrix': spatial_correction_matrix,
                'cameras': delay_frame['cameras'],
            }

            data[agent_name] = OrderedDict({
                'ego': is_ego,
                'time_delay': actual_delay,
                'distance_to_ego': dist_to_ego,
                'lidar_np': delay_frame['lidar_np'],
                'params': params_dict,
                'meta': {
                    'scene_name': scene_name,
                    'timestamp': ts_cur,
                    'agent_name': agent_name,
                    'ego_agent': ego_agent,
                    'agent_type': AGENT_TYPE_ID.get(agent_name, 0),
                    'sensor_height': delay_frame['sensor_height'],
                    'articulation_angle': theta_cur,
                    'articulation_rate': theta_rate,
                    'ego_visible_ids': ego_visible_ids if is_ego else set(),
                    'is_infra': 1 if agent_name == 'roadside' else 0,
                },
            })

        return data
