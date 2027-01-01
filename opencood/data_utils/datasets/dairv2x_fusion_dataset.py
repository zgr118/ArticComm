# -*- coding: utf-8 -*-
"""
Clean-room DAIR-V2X-C Intermediate Fusion Dataset for Exp 6 Cross-Dataset
Generalization (Vehicle + Infrastructure cooperative 3D object detection).
"""

import json
import math
import os
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from opencood.data_utils.pre_processor import build_preprocessor
from opencood.data_utils.post_processor import build_postprocessor
from opencood.data_utils.datasets.truckv2x_fusion_datasets import (
    _sample_scene_augment_matrix,
    _apply_augment_to_points,
    _apply_augment_to_boxes,
    _filter_boxes_in_range,
)
from opencood.utils import box_utils, pcd_utils
from opencood.utils.pcd_utils import mask_points_by_range, shuffle_points


DAIR_CLASS_MAP = {
    'car': 0,
    'van': 0,
    'truck': 1,
    'bus': 1,
    'pedestrian': 2,
    'cyclist': 2,
    'motorcyclist': 2,
    'tricyclist': 2,
    'barrowlist': 2,
}


def _mat4_from_rt(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


class DAIRV2XIntermediateDataset(Dataset):
    """2-agent Vehicle + Infrastructure cooperative dataset for DAIR-V2X-C."""

    def __init__(self, params, visualize=False, train=True):
        self.params = params
        self.visualize = visualize
        self.train = train
        self.root_dir = params['dair_root']
        self.max_cav = int(params.get('train_params', {}).get('max_cav', 2))
        self.ground_align = bool(params.get('dair_ground_align', False))

        split_json = os.path.join(self.root_dir, 'train.json' if train else 'val.json')
        with open(split_json) as f:
            split_ids = set(json.load(f))

        with open(os.path.join(self.root_dir, 'cooperative', 'data_info.json')) as f:
            data_info = json.load(f)

        self.samples = []
        for item in data_info:
            veh_id = os.path.basename(item['vehicle_pointcloud_path']).replace('.pcd', '')
            if veh_id in split_ids:
                self.samples.append(item)
        assert len(self.samples) > 0, f'No DAIR-V2X samples matched {split_json}'

        self.pre_processor = build_preprocessor(params['preprocess'], train)
        self.post_processor = build_postprocessor(params['postprocess'], train)

    def __len__(self):
        return len(self.samples)

    def _load_transforms(self, item):
        veh_id = os.path.basename(item['vehicle_pointcloud_path']).replace('.pcd', '')
        inf_id = os.path.basename(item['infrastructure_pointcloud_path']).replace('.pcd', '')

        with open(os.path.join(self.root_dir, 'vehicle-side', 'calib', 'lidar_to_novatel', f'{veh_id}.json')) as f:
            l2n = json.load(f)['transform']
        with open(os.path.join(self.root_dir, 'vehicle-side', 'calib', 'novatel_to_world', f'{veh_id}.json')) as f:
            n2w = json.load(f)
        with open(os.path.join(self.root_dir, 'infrastructure-side', 'calib', 'virtuallidar_to_world', f'{inf_id}.json')) as f:
            i2w = json.load(f)

        T_veh_to_world = _mat4_from_rt(n2w['rotation'], n2w['translation']) @ _mat4_from_rt(l2n['rotation'], l2n['translation'])
        T_inf_to_world = _mat4_from_rt(i2w['rotation'], i2w['translation'])

        err = item.get('system_error_offset', None) or i2w.get('relative_error', None)
        if err:
            T_inf_to_world[0, 3] += float(err.get('delta_x', 0.0))
            T_inf_to_world[1, 3] += float(err.get('delta_y', 0.0))

        T_world_to_veh = np.linalg.inv(T_veh_to_world)
        T_inf_to_veh = T_world_to_veh @ T_inf_to_world
        return T_world_to_veh, T_inf_to_veh

    def _load_gt_in_veh_frame(self, item, T_world_to_veh):
        lbl_path = os.path.join(self.root_dir, item['cooperative_label_path'])
        with open(lbl_path) as f:
            annos = json.load(f)

        order = self.params['postprocess']['order']
        boxes_list, cls_list, id_list = [], [], []
        for idx, ann in enumerate(annos):
            raw_t = str(ann.get('type', '')).strip().lower()
            cid = DAIR_CLASS_MAP.get(raw_t, -1)
            if cid < 0:
                continue
            pts8 = np.asarray(ann['world_8_points'], dtype=np.float64)
            pts8_v = (pts8 @ T_world_to_veh[:3, :3].T + T_world_to_veh[:3, 3]).astype(np.float32)
            c_xyz = pts8_v.mean(axis=0)
            dim = ann['3d_dimensions']
            h, w, l = float(dim['h']), float(dim['w']), float(dim['l'])
            yaw_w = float(ann['rotation'])
            vx = np.array([math.cos(yaw_w), math.sin(yaw_w), 0.0], dtype=np.float64)
            vx_v = T_world_to_veh[:3, :3] @ vx
            yaw_v = math.atan2(vx_v[1], vx_v[0])
            if order == 'hwl':
                boxes_list.append([c_xyz[0], c_xyz[1], c_xyz[2], h, w, l, yaw_v])
            else:
                boxes_list.append([c_xyz[0], c_xyz[1], c_xyz[2], l, w, h, yaw_v])
            cls_list.append(cid)
            id_list.append(f'obj_{idx}')

        if not boxes_list:
            return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.int64), []
        return np.asarray(boxes_list, dtype=np.float32), np.asarray(cls_list, dtype=np.int64), id_list

    def __getitem__(self, idx):
        item = self.samples[idx]
        lidar_range = self.params['preprocess']['cav_lidar_range']
        order = self.params['postprocess']['order']
        max_num = self.params['postprocess']['max_num']

        T_world_to_veh, T_inf_to_veh = self._load_transforms(item)
        p_veh = shuffle_points(pcd_utils.pcd_to_np(os.path.join(self.root_dir, item['vehicle_pointcloud_path'])))
        p_inf = shuffle_points(pcd_utils.pcd_to_np(os.path.join(self.root_dir, item['infrastructure_pointcloud_path'])))

        if self.ground_align and p_inf.shape[0] > 50:
            dz_inf = float(np.percentile(p_inf[:, 2], 5))
            if -8.0 <= dz_inf <= -1.0:
                p_inf = p_inf.copy()
                p_inf[:, 2] -= dz_inf
                S_z = np.eye(4, dtype=np.float64)
                S_z[2, 3] = dz_inf
                T_inf_to_veh = T_inf_to_veh @ S_z

        valid_boxes, valid_cls, object_ids = self._load_gt_in_veh_frame(item, T_world_to_veh)

        A, fx, fy, rot, sc = _sample_scene_augment_matrix(self.params.get('data_augment', []), self.train)
        A_inv = np.linalg.inv(A)
        p_veh = mask_points_by_range(_apply_augment_to_points(p_veh, A), lidar_range)
        p_inf = mask_points_by_range(_apply_augment_to_points(p_inf, A), lidar_range)
        if p_veh.shape[0] == 0:
            p_veh = np.zeros((1, 4), dtype=np.float32)
        if p_inf.shape[0] == 0:
            p_inf = np.zeros((1, 4), dtype=np.float32)
        if self.train:
            valid_boxes = _apply_augment_to_boxes(valid_boxes, fx, fy, rot, sc)

        valid_boxes, valid_cls, object_ids = _filter_boxes_in_range(
            valid_boxes, valid_cls, object_ids, lidar_range, order
        )

        T_inf_aug = A @ T_inf_to_veh @ A_inv
        ptm = np.zeros((self.max_cav, self.max_cav, 4, 4), dtype=np.float32)
        ptm[:, :] = np.eye(4, dtype=np.float32)
        ptm[0, 1] = np.linalg.inv(T_inf_aug).astype(np.float32)
        ptm[1, 0] = T_inf_aug.astype(np.float32)

        out_boxes = np.zeros((max_num, 7), dtype=np.float32)
        out_mask = np.zeros((max_num,), dtype=np.float32)
        out_cls = np.full((max_num,), -1, dtype=np.int64)
        n_keep = min(valid_boxes.shape[0], max_num)
        if n_keep > 0:
            out_boxes[:n_keep] = valid_boxes[:n_keep]
            out_mask[:n_keep] = 1.0
            out_cls[:n_keep] = valid_cls[:n_keep]
            object_ids = object_ids[:n_keep]

        feats = [self.pre_processor.preprocess(p_veh), self.pre_processor.preprocess(p_inf)]
        merged = OrderedDict()
        for fd in feats:
            for k, v in fd.items():
                merged.setdefault(k, []).append(v)

        anchor_box = self.post_processor.generate_anchor_box()
        label_dict = self.post_processor.generate_label(
            gt_box_center=out_boxes, anchors=anchor_box, mask=out_mask, gt_box_cls=out_cls
        )

        ego_vis = set()
        if not self.train and n_keep > 0:
            corners = box_utils.boxes_to_corners_3d(out_boxes[:n_keep], order)
            cnts = pcd_utils.count_points_in_boxes3d(p_veh, corners)
            for oid, c_val, cls_val in zip(object_ids, cnts, out_cls[:n_keep]):
                if c_val >= (5 if cls_val == 2 else 10):
                    ego_vis.add(oid)

        return OrderedDict({'ego': {
            'object_bbx_center': out_boxes,
            'object_bbx_mask': out_mask,
            'object_bbx_cls': out_cls,
            'object_ids': object_ids,
            'anchor_box': anchor_box,
            'processed_lidar': merged,
            'label_dict': label_dict,
            'cav_num': 2,
            'velocity': [0.0] * self.max_cav,
            'time_delay': [0.0] * self.max_cav,
            'infra': [0.0, 1.0] + [0.0] * max(0, self.max_cav - 2),
            'agent_types': [2, 3] + [0] * max(0, self.max_cav - 2),
            'sensor_heights': [1.8, 5.0] + [0.0] * max(0, self.max_cav - 2),
            'articulation_angle': 0.0,
            'articulation_rate': 0.0,
            'pairwise_t_matrix': ptm,
            'meta': {
                'scene_name': 'dair_v2x',
                'timestamp': os.path.basename(item['vehicle_pointcloud_path']).replace('.pcd', ''),
                'ego_agent': 'cav',
                'articulation_angle': 0.0,
                'ego_visible_ids': ego_vis,
            },
        }})

    def collate_batch_train(self, batch):
        output_dict = {'ego': {}}
        merged_all = OrderedDict()
        for sample in batch:
            for k, v in sample['ego']['processed_lidar'].items():
                merged_all.setdefault(k, []).extend(v)
        vel = torch.tensor([s['ego']['velocity'] for s in batch], dtype=torch.float32)
        td = torch.tensor([s['ego']['time_delay'] for s in batch], dtype=torch.float32)
        inf = torch.tensor([s['ego']['infra'] for s in batch], dtype=torch.float32)

        output_dict['ego'].update({
            'object_bbx_center': torch.from_numpy(np.array([s['ego']['object_bbx_center'] for s in batch])),
            'object_bbx_mask': torch.from_numpy(np.array([s['ego']['object_bbx_mask'] for s in batch])),
            'object_bbx_cls': torch.from_numpy(np.array([s['ego']['object_bbx_cls'] for s in batch])),
            'object_ids': batch[0]['ego']['object_ids'],
            'processed_lidar': self.pre_processor.collate_batch(merged_all),
            'record_len': torch.tensor([s['ego']['cav_num'] for s in batch], dtype=torch.long),
            'label_dict': self.post_processor.collate_batch([s['ego']['label_dict'] for s in batch]),
            'prior_encoding': torch.stack([vel, td, inf], dim=-1),
            'agent_types': torch.tensor([s['ego']['agent_types'] for s in batch], dtype=torch.long),
            'sensor_heights': torch.tensor([s['ego']['sensor_heights'] for s in batch], dtype=torch.float32),
            'articulation_angle': torch.tensor([s['ego']['articulation_angle'] for s in batch], dtype=torch.float32),
            'articulation_rate': torch.tensor([s['ego']['articulation_rate'] for s in batch], dtype=torch.float32),
            'pairwise_t_matrix': torch.from_numpy(np.array([s['ego']['pairwise_t_matrix'] for s in batch])),
        })
        return output_dict

    def collate_batch_test(self, batch):
        assert len(batch) <= 1
        out = self.collate_batch_train(batch)
        ego = batch[0]['ego']
        out['ego']['anchor_box'] = torch.from_numpy(np.array(ego['anchor_box']))
        out['ego']['transformation_matrix'] = torch.eye(4, dtype=torch.float32)
        out['ego']['gt_transformation_matrix'] = torch.eye(4, dtype=torch.float32)
        out['ego']['meta'] = ego['meta']
        return out

    def post_process(self, data_dict, output_dict):
        pb, ps, pl = self.post_processor.post_process(data_dict, output_dict)
        gb, gl, gids = self.post_processor.generate_gt_bbx_multiclass(data_dict)
        return pb, ps, pl, gb, gl, gids
