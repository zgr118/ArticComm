# -*- coding: utf-8 -*-
"""
TruckV2X Fusion Datasets (Late/Single, Early, Intermediate) built cleanly on
TRUCKV2XBaseDataset inside official OpenCOOD.
"""

import math
from collections import OrderedDict

import numpy as np
import torch

from opencood.data_utils.datasets.truckv2x_basedataset import TRUCKV2XBaseDataset
from opencood.data_utils.pre_processor import build_preprocessor
from opencood.data_utils.post_processor import build_postprocessor
from opencood.utils import box_utils, common_utils
from opencood.utils.pcd_utils import mask_points_by_range, shuffle_points, downsample_lidar_minimum


def _sample_scene_augment_matrix(augment_cfg, train):
    """
    Sample a consistent scene-level 3D augmentation (flip X, flip Y, Z-rotation, scale)
    and return (A_4x4, flip_x, flip_y, rot_rad, scale).
    Note:
      - flip_along_x negates y and yaw -> diag(1, -1, 1, 1)
      - flip_along_y negates x and yaw -> -(yaw + pi) -> diag(-1, 1, 1, 1)
      - rotation rotates (x, y) by rot_rad and yaw += rot_rad
      - scaling multiplies xyz and hwl by scale
    For any agent j whose local cloud is transformed by p'_j = A @ p_j, the
    transformed relative pose matrix is T'_{j->0} = A @ T_{j->0} @ A^{-1}, which is
    100% exact for flip, rotation, and scaling!
    """
    A = np.eye(4, dtype=np.float64)
    flip_x = False
    flip_y = False
    rot_rad = 0.0
    scale = 1.0
    if not train or not augment_cfg:
        return A, flip_x, flip_y, rot_rad, scale

    for cfg in augment_cfg:
        name = cfg['NAME']
        if name == 'random_world_flip':
            for axis in cfg.get('ALONG_AXIS_LIST', []):
                if np.random.rand() < 0.5:
                    if axis == 'x':
                        flip_x = not flip_x
                        F = np.diag([1.0, -1.0, 1.0, 1.0])
                        A = F @ A
                    elif axis == 'y':
                        flip_y = not flip_y
                        F = np.diag([-1.0, 1.0, 1.0, 1.0])
                        A = F @ A
        elif name == 'random_world_rotation':
            rot_range = cfg['WORLD_ROT_ANGLE']
            if not isinstance(rot_range, (list, tuple)):
                rot_range = [-rot_range, rot_range]
            rot_rad = float(np.random.uniform(rot_range[0], rot_range[1]))
            c, s = math.cos(rot_rad), math.sin(rot_rad)
            R = np.array([
                [c, -s, 0.0, 0.0],
                [s,  c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
            A = R @ A
        elif name == 'random_world_scaling':
            sr = cfg['WORLD_SCALE_RANGE']
            if sr[1] - sr[0] >= 1e-3:
                scale = float(np.random.uniform(sr[0], sr[1]))
                S = np.diag([scale, scale, scale, 1.0])
                A = S @ A

    return A, flip_x, flip_y, rot_rad, scale


def _apply_augment_to_points(points, A):
    """Apply 4x4 affine matrix A to (N, 4) points [x, y, z, intensity]."""
    if points.shape[0] == 0 or np.allclose(A, np.eye(4)):
        return points
    out = points.copy()
    xyz = out[:, :3].astype(np.float64)
    out[:, :3] = (xyz @ A[:3, :3].T + A[:3, 3]).astype(np.float32)
    return out


def _apply_augment_to_boxes(gt_boxes, flip_x, flip_y, rot_rad, scale):
    """Apply consistent scene augmentation to (M, 7) boxes [x, y, z, h, w, l, yaw]."""
    if gt_boxes.shape[0] == 0:
        return gt_boxes
    boxes = gt_boxes.copy()
    if flip_x:
        boxes[:, 1] = -boxes[:, 1]
        boxes[:, 6] = -boxes[:, 6]
    if flip_y:
        boxes[:, 0] = -boxes[:, 0]
        boxes[:, 6] = -(boxes[:, 6] + np.pi)
    if abs(rot_rad) > 1e-8:
        c, s = math.cos(rot_rad), math.sin(rot_rad)
        x = boxes[:, 0].copy()
        y = boxes[:, 1].copy()
        boxes[:, 0] = x * c - y * s
        boxes[:, 1] = x * s + y * c
        boxes[:, 6] += rot_rad
    if abs(scale - 1.0) > 1e-6:
        boxes[:, :6] *= scale
    # Wrap yaw to [-pi, pi]
    boxes[:, 6] = (boxes[:, 6] + np.pi) % (2 * np.pi) - np.pi
    return boxes


def _filter_boxes_in_range(boxes, classes, ids, limit_range, order):
    """Keep only boxes whose corners are within `limit_range` (min 4 corners)."""
    if boxes.shape[0] == 0:
        return boxes, classes, ids
    valid_boxes, range_mask = box_utils.mask_boxes_outside_range_numpy(
        boxes, limit_range, order, min_num_corners=4, return_mask=True
    )
    valid_classes = classes[range_mask]
    valid_ids = [ids[i] for i in range(len(ids)) if range_mask[i]]
    return valid_boxes, valid_classes, valid_ids


class TruckV2XLateFusionDataset(TRUCKV2XBaseDataset):
    """
    Late Fusion & Ego-Only Single-Agent dataset for TruckV2X (3-class).
    During training: trains the single-agent detector on ego (or randomly sampled agent
    if `late_train_random_agent: True`).
    During testing: returns ego + all collaborating agents within `comm_range` (or ego
    only if `ego_only: True`), plus exact uncorrupted collaborative GT in ego frame.
    """

    def __init__(self, params, visualize=False, train=True):
        super().__init__(params, visualize, train)
        self.pre_processor = build_preprocessor(params['preprocess'], train)
        self.post_processor = build_postprocessor(params['postprocess'], train)
        tv2x_cfg = params.get('truckv2x', {})
        self.train_random_agent = bool(tv2x_cfg.get('late_train_random_agent', True))

    def __getitem__(self, idx):
        base_data_dict = self.retrieve_base_data(idx, cur_ego_pose_flag=True)
        if self.train:
            return self._get_item_train(base_data_dict)
        return self._get_item_test(base_data_dict)

    def _process_single_agent(self, cav_base, target_pose=None, augment_flag=False):
        lidar_range = self.params['preprocess']['cav_lidar_range']
        order = self.params['postprocess']['order']
        max_num = self.params['postprocess']['max_num']

        if target_pose is None:
            target_pose = cav_base['params']['true_ego_pos']

        lidar_np = shuffle_points(cav_base['lidar_np'])
        object_bbx_center, object_bbx_mask, object_ids, object_bbx_cls = \
            self.post_processor.generate_object_center_multiclass([cav_base], target_pose)

        valid_n = int(object_bbx_mask.sum())
        valid_boxes = object_bbx_center[:valid_n]
        valid_cls = object_bbx_cls[:valid_n]

        if augment_flag and self.train:
            A, fx, fy, rot, sc = _sample_scene_augment_matrix(
                self.params.get('data_augment', []), True
            )
            lidar_np = _apply_augment_to_points(lidar_np, A)
            valid_boxes = _apply_augment_to_boxes(valid_boxes, fx, fy, rot, sc)

        lidar_np = mask_points_by_range(lidar_np, lidar_range)
        valid_boxes, valid_cls, object_ids = _filter_boxes_in_range(
            valid_boxes, valid_cls, object_ids, lidar_range, order
        )

        # Repack to fixed (max_num, ...)
        out_boxes = np.zeros((max_num, 7), dtype=np.float32)
        out_mask = np.zeros((max_num,), dtype=np.float32)
        out_cls = np.full((max_num,), -1, dtype=np.int64)
        n_keep = min(valid_boxes.shape[0], max_num)
        if n_keep > 0:
            out_boxes[:n_keep] = valid_boxes[:n_keep]
            out_mask[:n_keep] = 1.0
            out_cls[:n_keep] = valid_cls[:n_keep]
            object_ids = object_ids[:n_keep]

        processed_lidar = self.pre_processor.preprocess(lidar_np)
        anchor_box = self.post_processor.generate_anchor_box()
        label_dict = self.post_processor.generate_label(
            gt_box_center=out_boxes,
            anchors=anchor_box,
            mask=out_mask,
            gt_box_cls=out_cls,
        )

        res = {
            'processed_lidar': processed_lidar,
            'anchor_box': anchor_box,
            'object_bbx_center': out_boxes,
            'object_bbx_mask': out_mask,
            'object_bbx_cls': out_cls,
            'object_ids': object_ids,
            'label_dict': label_dict,
            'meta': cav_base['meta'],
        }
        if self.visualize:
            res['origin_lidar'] = lidar_np
        return res

    def _get_item_train(self, base_data_dict):
        items = list(base_data_dict.items())
        if self.train_random_agent and not self.visualize and len(items) > 1:
            sel_id, sel_base = items[np.random.randint(0, len(items))]
        else:
            sel_id, sel_base = items[0]
        processed = self._process_single_agent(sel_base, augment_flag=True)
        return OrderedDict({'ego': processed})

    def _get_item_test(self, base_data_dict):
        processed_data_dict = OrderedDict()
        ego_key = list(base_data_dict.keys())[0]
        ego_base = base_data_dict[ego_key]
        assert ego_base['ego'], 'First entry in base_data_dict must be ego'

        for agent_id, cav_base in base_data_dict.items():
            # For Late Fusion, each agent runs detection in its own frame, then transforms
            # predicted boxes to ego using (potentially noisy/delayed) transformation_matrix,
            # while GT uses uncorrupted gt_transformation_matrix!
            sel_proc = self._process_single_agent(cav_base, augment_flag=False)
            sel_proc['transformation_matrix'] = cav_base['params']['transformation_matrix']
            sel_proc['gt_transformation_matrix'] = cav_base['params']['gt_transformation_matrix']
            out_key = 'ego' if agent_id == ego_key else agent_id
            processed_data_dict[out_key] = sel_proc

        return processed_data_dict

    def collate_batch_train(self, batch):
        output_dict = {'ego': {}}
        object_bbx_center, object_bbx_mask, object_bbx_cls = [], [], []
        processed_lidar_list, label_dict_list = [], []
        origin_lidar = []

        for sample in batch:
            ego = sample['ego']
            object_bbx_center.append(ego['object_bbx_center'])
            object_bbx_mask.append(ego['object_bbx_mask'])
            object_bbx_cls.append(ego['object_bbx_cls'])
            processed_lidar_list.append(ego['processed_lidar'])
            label_dict_list.append(ego['label_dict'])
            if self.visualize:
                origin_lidar.append(ego['origin_lidar'])

        output_dict['ego'].update({
            'object_bbx_center': torch.from_numpy(np.array(object_bbx_center)),
            'object_bbx_mask': torch.from_numpy(np.array(object_bbx_mask)),
            'object_bbx_cls': torch.from_numpy(np.array(object_bbx_cls)),
            'processed_lidar': self.pre_processor.collate_batch(processed_lidar_list),
            'label_dict': self.post_processor.collate_batch(label_dict_list),
        })
        if self.visualize:
            origin_lidar = np.array(downsample_lidar_minimum(pcd_np_list=origin_lidar))
            output_dict['ego']['origin_lidar'] = torch.from_numpy(origin_lidar)
        return output_dict

    def collate_batch_test(self, batch):
        assert len(batch) <= 1, 'Batch size 1 is required during testing!'
        sample = batch[0]
        output_dict = OrderedDict()

        projected_lidar_list = []
        for cav_id, cav_content in sample.items():
            entry = {
                'object_bbx_center': torch.from_numpy(np.array([cav_content['object_bbx_center']])),
                'object_bbx_mask': torch.from_numpy(np.array([cav_content['object_bbx_mask']])),
                'object_bbx_cls': torch.from_numpy(np.array([cav_content['object_bbx_cls']])),
                'object_ids': cav_content['object_ids'],
                'processed_lidar': self.pre_processor.collate_batch([cav_content['processed_lidar']]),
                'label_dict': self.post_processor.collate_batch([cav_content['label_dict']]),
                'transformation_matrix': torch.from_numpy(np.array(cav_content['transformation_matrix'])).float(),
                'gt_transformation_matrix': torch.from_numpy(np.array(cav_content['gt_transformation_matrix'])).float(),
                'meta': cav_content['meta'],
            }
            if cav_content['anchor_box'] is not None:
                entry['anchor_box'] = torch.from_numpy(np.array(cav_content['anchor_box']))
            if self.visualize:
                pts = cav_content['origin_lidar'].copy()
                if pts.shape[0] > 0:
                    T = cav_content['transformation_matrix']
                    pts[:, :3] = (pts[:, :3] @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
                projected_lidar_list.append(pts)
                entry['origin_lidar'] = torch.from_numpy(cav_content['origin_lidar'])
            output_dict[cav_id] = entry

        if self.visualize and projected_lidar_list:
            output_dict['ego']['origin_lidar'] = torch.from_numpy(np.vstack(projected_lidar_list))
        return output_dict

    def post_process(self, data_dict, output_dict):
        pred_boxes, pred_scores, pred_labels = self.post_processor.post_process(data_dict, output_dict)
        gt_boxes, gt_labels, gt_ids = self.post_processor.generate_gt_bbx_multiclass(data_dict)
        return pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, gt_ids


class TruckV2XEarlyFusionDataset(TRUCKV2XBaseDataset):
    """
    Early Fusion dataset for TruckV2X (3-class): projects all cooperating agents'
    point clouds to ego's coordinate frame and concatenates them before voxelization.
    """

    def __init__(self, params, visualize=False, train=True):
        super().__init__(params, visualize, train)
        self.pre_processor = build_preprocessor(params['preprocess'], train)
        self.post_processor = build_postprocessor(params['postprocess'], train)

    def __getitem__(self, idx):
        base_data_dict = self.retrieve_base_data(idx, cur_ego_pose_flag=True)
        lidar_range = self.params['preprocess']['cav_lidar_range']
        order = self.params['postprocess']['order']
        max_num = self.params['postprocess']['max_num']

        ego_key = list(base_data_dict.keys())[0]
        ego_base = base_data_dict[ego_key]
        assert ego_base['ego'], 'First entry in base_data_dict must be ego'
        ego_pose = ego_base['params']['true_ego_pos']

        projected_lidar_stack = []
        raw_comm_points = 0

        for agent_id, cav_base in base_data_dict.items():
            pts = shuffle_points(cav_base['lidar_np'])
            if not cav_base['ego']:
                raw_comm_points += pts.shape[0]
            T = cav_base['params']['transformation_matrix']
            if pts.shape[0] > 0:
                pts_proj = pts.copy()
                pts_proj[:, :3] = (pts[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
                projected_lidar_stack.append(pts_proj)

        fused_lidar = np.vstack(projected_lidar_stack) if projected_lidar_stack else np.zeros((0, 4), dtype=np.float32)

        # Collaborative GT in ego's uncorrupted frame
        object_bbx_center, object_bbx_mask, object_ids, object_bbx_cls = \
            self.post_processor.generate_object_center_multiclass(list(base_data_dict.values()), ego_pose)

        valid_n = int(object_bbx_mask.sum())
        valid_boxes = object_bbx_center[:valid_n]
        valid_cls = object_bbx_cls[:valid_n]

        if self.train:
            A, fx, fy, rot, sc = _sample_scene_augment_matrix(
                self.params.get('data_augment', []), True
            )
            fused_lidar = _apply_augment_to_points(fused_lidar, A)
            valid_boxes = _apply_augment_to_boxes(valid_boxes, fx, fy, rot, sc)

        fused_lidar = mask_points_by_range(fused_lidar, lidar_range)
        valid_boxes, valid_cls, object_ids = _filter_boxes_in_range(
            valid_boxes, valid_cls, object_ids, lidar_range, order
        )

        out_boxes = np.zeros((max_num, 7), dtype=np.float32)
        out_mask = np.zeros((max_num,), dtype=np.float32)
        out_cls = np.full((max_num,), -1, dtype=np.int64)
        n_keep = min(valid_boxes.shape[0], max_num)
        if n_keep > 0:
            out_boxes[:n_keep] = valid_boxes[:n_keep]
            out_mask[:n_keep] = 1.0
            out_cls[:n_keep] = valid_cls[:n_keep]
            object_ids = object_ids[:n_keep]

        lidar_dict = self.pre_processor.preprocess(fused_lidar)
        anchor_box = self.post_processor.generate_anchor_box()
        label_dict = self.post_processor.generate_label(
            gt_box_center=out_boxes,
            anchors=anchor_box,
            mask=out_mask,
            gt_box_cls=out_cls,
        )

        meta = dict(ego_base['meta'])
        meta['raw_comm_points'] = raw_comm_points
        meta['num_agents'] = len(base_data_dict)

        ego_out = {
            'object_bbx_center': out_boxes,
            'object_bbx_mask': out_mask,
            'object_bbx_cls': out_cls,
            'object_ids': object_ids,
            'anchor_box': anchor_box,
            'processed_lidar': lidar_dict,
            'label_dict': label_dict,
            'meta': meta,
        }
        if self.visualize:
            ego_out['origin_lidar'] = fused_lidar
        return OrderedDict({'ego': ego_out})

    def collate_batch_train(self, batch):
        output_dict = {'ego': {}}
        object_bbx_center, object_bbx_mask, object_bbx_cls = [], [], []
        processed_lidar_list, label_dict_list = [], []
        origin_lidar = []

        for sample in batch:
            ego = sample['ego']
            object_bbx_center.append(ego['object_bbx_center'])
            object_bbx_mask.append(ego['object_bbx_mask'])
            object_bbx_cls.append(ego['object_bbx_cls'])
            processed_lidar_list.append(ego['processed_lidar'])
            label_dict_list.append(ego['label_dict'])
            if self.visualize:
                origin_lidar.append(ego['origin_lidar'])

        output_dict['ego'].update({
            'object_bbx_center': torch.from_numpy(np.array(object_bbx_center)),
            'object_bbx_mask': torch.from_numpy(np.array(object_bbx_mask)),
            'object_bbx_cls': torch.from_numpy(np.array(object_bbx_cls)),
            'processed_lidar': self.pre_processor.collate_batch(processed_lidar_list),
            'label_dict': self.post_processor.collate_batch(label_dict_list),
        })
        if self.visualize:
            origin_lidar = np.array(downsample_lidar_minimum(pcd_np_list=origin_lidar))
            output_dict['ego']['origin_lidar'] = torch.from_numpy(origin_lidar)
        return output_dict

    def collate_batch_test(self, batch):
        assert len(batch) <= 1, 'Batch size 1 is required during testing!'
        ego = batch[0]['ego']
        entry = {
            'object_bbx_center': torch.from_numpy(np.array([ego['object_bbx_center']])),
            'object_bbx_mask': torch.from_numpy(np.array([ego['object_bbx_mask']])),
            'object_bbx_cls': torch.from_numpy(np.array([ego['object_bbx_cls']])),
            'object_ids': ego['object_ids'],
            'processed_lidar': self.pre_processor.collate_batch([ego['processed_lidar']]),
            'label_dict': self.post_processor.collate_batch([ego['label_dict']]),
            'transformation_matrix': torch.eye(4, dtype=torch.float32),
            'gt_transformation_matrix': torch.eye(4, dtype=torch.float32),
            'meta': ego['meta'],
        }
        if ego['anchor_box'] is not None:
            entry['anchor_box'] = torch.from_numpy(np.array(ego['anchor_box']))
        if self.visualize:
            entry['origin_lidar'] = torch.from_numpy(ego['origin_lidar'])
        return OrderedDict({'ego': entry})

    def post_process(self, data_dict, output_dict):
        pred_boxes, pred_scores, pred_labels = self.post_processor.post_process(data_dict, output_dict)
        gt_boxes, gt_labels, gt_ids = self.post_processor.generate_gt_bbx_multiclass(data_dict)
        return pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, gt_ids


class TruckV2XIntermediateFusionDataset(TRUCKV2XBaseDataset):
    """
    Intermediate Fusion dataset for TruckV2X (3-class): supports both `proj_first=True`
    (projecting LiDAR before feature extraction) and `proj_first=False` (each agent
    extracts features in its own frame, then warps features via `pairwise_t_matrix`),
    with mathematically exact scene-level 3D augmentation in both modes.
    """

    def __init__(self, params, visualize=False, train=True):
        super().__init__(params, visualize, train)
        fusion_args = params.get('fusion', {}).get('args', {})
        self.proj_first = bool(fusion_args.get('proj_first', False))
        self.cur_ego_pose_flag = bool(fusion_args.get('cur_ego_pose_flag', True))
        self.pre_processor = build_preprocessor(params['preprocess'], train)
        self.post_processor = build_postprocessor(params['postprocess'], train)

    def __getitem__(self, idx):
        base_data_dict = self.retrieve_base_data(idx, cur_ego_pose_flag=self.cur_ego_pose_flag)
        lidar_range = self.params['preprocess']['cav_lidar_range']
        order = self.params['postprocess']['order']
        max_num = self.params['postprocess']['max_num']

        ego_key = list(base_data_dict.keys())[0]
        ego_base = base_data_dict[ego_key]
        assert ego_base['ego'], 'First entry in base_data_dict must be ego'
        ego_pose = ego_base['params']['true_ego_pos']

        # Sample consistent scene-level augmentation
        A, fx, fy, rot, sc = _sample_scene_augment_matrix(
            self.params.get('data_augment', []), self.train
        )
        A_inv = np.linalg.inv(A)

        # Pairwise transformation matrices (max_cav, max_cav, 4, 4)
        pairwise_t_matrix = self._compute_pairwise_t_matrix(base_data_dict, A, A_inv)

        processed_features = []
        velocity = []
        time_delay = []
        infra = []
        agent_types = []
        sensor_heights = []
        spatial_correction_matrix = []
        projected_lidar_stack = []

        for agent_id, cav_base in base_data_dict.items():
            pts = shuffle_points(cav_base['lidar_np'])
            T = cav_base['params']['transformation_matrix']

            if self.proj_first:
                if pts.shape[0] > 0:
                    pts = pts.copy()
                    pts[:, :3] = (pts[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
                pts = _apply_augment_to_points(pts, A)
            else:
                pts = _apply_augment_to_points(pts, A)

            pts_in_range = mask_points_by_range(pts, lidar_range)
            # Guard against empty cloud after range masking (e.g. heavily clipped agent)
            if pts_in_range.shape[0] == 0:
                pts_in_range = np.zeros((1, 4), dtype=np.float32)

            processed_features.append(self.pre_processor.preprocess(pts_in_range))
            velocity.append(float(cav_base['params']['ego_speed']) / 30.0)
            time_delay.append(float(cav_base['time_delay']))
            infra.append(float(cav_base['meta']['is_infra']))
            agent_types.append(int(cav_base['meta']['agent_type']))
            sensor_heights.append(float(cav_base['meta']['sensor_height']))
            spatial_correction_matrix.append(cav_base['params']['spatial_correction_matrix'])

            if self.visualize:
                if self.proj_first:
                    projected_lidar_stack.append(pts_in_range)
                else:
                    pts_vis = pts.copy()
                    T_aug = A @ T @ A_inv
                    if pts_vis.shape[0] > 0:
                        pts_vis[:, :3] = (pts_vis[:, :3].astype(np.float64) @ T_aug[:3, :3].T + T_aug[:3, 3]).astype(np.float32)
                    projected_lidar_stack.append(mask_points_by_range(pts_vis, lidar_range))

        # Collaborative GT in ego's uncorrupted frame
        object_bbx_center, object_bbx_mask, object_ids, object_bbx_cls = \
            self.post_processor.generate_object_center_multiclass(list(base_data_dict.values()), ego_pose)

        valid_n = int(object_bbx_mask.sum())
        valid_boxes = object_bbx_center[:valid_n]
        valid_cls = object_bbx_cls[:valid_n]
        if self.train:
            valid_boxes = _apply_augment_to_boxes(valid_boxes, fx, fy, rot, sc)

        valid_boxes, valid_cls, object_ids = _filter_boxes_in_range(
            valid_boxes, valid_cls, object_ids, lidar_range, order
        )

        out_boxes = np.zeros((max_num, 7), dtype=np.float32)
        out_mask = np.zeros((max_num,), dtype=np.float32)
        out_cls = np.full((max_num,), -1, dtype=np.int64)
        n_keep = min(valid_boxes.shape[0], max_num)
        if n_keep > 0:
            out_boxes[:n_keep] = valid_boxes[:n_keep]
            out_mask[:n_keep] = 1.0
            out_cls[:n_keep] = valid_cls[:n_keep]
            object_ids = object_ids[:n_keep]

        cav_num = len(processed_features)
        merged_feature_dict = self.merge_features_to_dict(processed_features)
        anchor_box = self.post_processor.generate_anchor_box()
        label_dict = self.post_processor.generate_label(
            gt_box_center=out_boxes,
            anchors=anchor_box,
            mask=out_mask,
            gt_box_cls=out_cls,
        )

        # Pad agent-level metadata to max_cav
        pad_n = max(0, self.max_cav - cav_num)
        velocity = velocity + pad_n * [0.0]
        time_delay = time_delay + pad_n * [0.0]
        infra = infra + pad_n * [0.0]
        agent_types = agent_types + pad_n * [0]
        sensor_heights = sensor_heights + pad_n * [0.0]
        scm = np.stack(spatial_correction_matrix, axis=0)
        if pad_n > 0:
            scm = np.concatenate([scm, np.tile(np.eye(4)[None], (pad_n, 1, 1))], axis=0)

        meta = dict(ego_base['meta'])
        meta['num_agents'] = cav_num

        ego_out = {
            'object_bbx_center': out_boxes,
            'object_bbx_mask': out_mask,
            'object_bbx_cls': out_cls,
            'object_ids': object_ids,
            'anchor_box': anchor_box,
            'processed_lidar': merged_feature_dict,
            'label_dict': label_dict,
            'cav_num': cav_num,
            'velocity': velocity[:self.max_cav],
            'time_delay': time_delay[:self.max_cav],
            'infra': infra[:self.max_cav],
            'agent_types': agent_types[:self.max_cav],
            'sensor_heights': sensor_heights[:self.max_cav],
            'articulation_angle': float(ego_base['meta']['articulation_angle']),
            'articulation_rate': float(ego_base['meta']['articulation_rate']),
            'spatial_correction_matrix': scm[:self.max_cav],
            'pairwise_t_matrix': pairwise_t_matrix,
            'meta': meta,
        }
        if self.visualize:
            ego_out['origin_lidar'] = np.vstack(projected_lidar_stack) if projected_lidar_stack else np.zeros((0, 4), dtype=np.float32)

        return OrderedDict({'ego': ego_out})

    def _compute_pairwise_t_matrix(self, base_data_dict, A, A_inv):
        """
        Compute pairwise transformation matrix (max_cav, max_cav, 4, 4) where
        entry [i, j] transforms coordinates from agent j to agent i (matching
        OpenCOOD's `coalign_fuse.py` convention: `t_matrix[0, j]` warps agent j -> ego 0).
        Wait: verify OpenCOOD `intermediate_fusion_dataset.py` vs `coalign_fuse.py`!
          In OpenCOOD `intermediate_fusion_dataset.py` line 451:
            pairwise_t_matrix[i, j] = inv(T_j) @ T_i  (maps i -> j!)
          AND in `coalign_fuse.py` line 71:
            `F.affine_grid(M)` takes the INVERSE mapping (from output ego 0 pixel to input source j pixel),
            which IS `0 -> j` = `inv(T_j) @ T_0` = `pairwise_t_matrix[0, j]`!!
        Thus `pairwise_t_matrix[i, j] = inv(T_j) @ T_i` is 100% consistent with `F.affine_grid`!
        """
        pairwise_t_matrix = np.zeros((self.max_cav, self.max_cav, 4, 4), dtype=np.float32)
        pairwise_t_matrix[:, :] = np.eye(4, dtype=np.float32)
        if self.proj_first:
            return pairwise_t_matrix

        t_list = []
        for _, cav_content in base_data_dict.items():
            T = cav_content['params']['transformation_matrix']
            T_aug = A @ T @ A_inv
            t_list.append(T_aug)

        n = min(len(t_list), self.max_cav)
        for i in range(n):
            for j in range(n):
                if i == j:
                    pairwise_t_matrix[i, j] = np.eye(4, dtype=np.float32)
                else:
                    # i -> j: inv(T_j) @ T_i (so [0, j] maps ego 0 -> agent j for affine_grid!)
                    pairwise_t_matrix[i, j] = (np.linalg.inv(t_list[j]) @ t_list[i]).astype(np.float32)
        return pairwise_t_matrix

    @staticmethod
    def merge_features_to_dict(processed_feature_list):
        merged = OrderedDict()
        for feat_dict in processed_feature_list:
            for k, v in feat_dict.items():
                if k not in merged:
                    merged[k] = []
                if isinstance(v, list):
                    merged[k] += v
                else:
                    merged[k].append(v)
        return merged

    def collate_batch_train(self, batch):
        output_dict = {'ego': {}}
        object_bbx_center, object_bbx_mask, object_bbx_cls, object_ids = [], [], [], []
        processed_lidar_list, record_len, label_dict_list = [], [], []
        velocity, time_delay, infra = [], [], []
        agent_types, sensor_heights = [], []
        artic_angle, artic_rate = [], []
        pairwise_t_matrix_list, scm_list = [], []
        origin_lidar = []

        for sample in batch:
            ego = sample['ego']
            object_bbx_center.append(ego['object_bbx_center'])
            object_bbx_mask.append(ego['object_bbx_mask'])
            object_bbx_cls.append(ego['object_bbx_cls'])
            object_ids.append(ego['object_ids'])
            processed_lidar_list.append(ego['processed_lidar'])
            record_len.append(ego['cav_num'])
            label_dict_list.append(ego['label_dict'])
            pairwise_t_matrix_list.append(ego['pairwise_t_matrix'])
            velocity.append(ego['velocity'])
            time_delay.append(ego['time_delay'])
            infra.append(ego['infra'])
            agent_types.append(ego['agent_types'])
            sensor_heights.append(ego['sensor_heights'])
            artic_angle.append(ego['articulation_angle'])
            artic_rate.append(ego['articulation_rate'])
            scm_list.append(ego['spatial_correction_matrix'])
            if self.visualize:
                origin_lidar.append(ego['origin_lidar'])

        merged_feature_dict = self.merge_features_to_dict(processed_lidar_list)
        processed_lidar_torch = self.pre_processor.collate_batch(merged_feature_dict)
        label_torch = self.post_processor.collate_batch(label_dict_list)

        vel_t = torch.from_numpy(np.array(velocity, dtype=np.float32))
        td_t = torch.from_numpy(np.array(time_delay, dtype=np.float32))
        inf_t = torch.from_numpy(np.array(infra, dtype=np.float32))
        prior_encoding = torch.stack([vel_t, td_t, inf_t], dim=-1).float()

        output_dict['ego'].update({
            'object_bbx_center': torch.from_numpy(np.array(object_bbx_center)),
            'object_bbx_mask': torch.from_numpy(np.array(object_bbx_mask)),
            'object_bbx_cls': torch.from_numpy(np.array(object_bbx_cls)),
            'object_ids': object_ids[0],
            'processed_lidar': processed_lidar_torch,
            'record_len': torch.from_numpy(np.array(record_len, dtype=np.int64)),
            'label_dict': label_torch,
            'prior_encoding': prior_encoding,
            'agent_types': torch.from_numpy(np.array(agent_types, dtype=np.int64)),
            'sensor_heights': torch.from_numpy(np.array(sensor_heights, dtype=np.float32)),
            'articulation_angle': torch.from_numpy(np.array(artic_angle, dtype=np.float32)),
            'articulation_rate': torch.from_numpy(np.array(artic_rate, dtype=np.float32)),
            'spatial_correction_matrix': torch.from_numpy(np.array(scm_list, dtype=np.float32)),
            'pairwise_t_matrix': torch.from_numpy(np.array(pairwise_t_matrix_list, dtype=np.float32)),
        })
        if self.visualize:
            origin_lidar = np.array(downsample_lidar_minimum(pcd_np_list=origin_lidar))
            output_dict['ego']['origin_lidar'] = torch.from_numpy(origin_lidar)
        return output_dict

    def collate_batch_test(self, batch):
        assert len(batch) <= 1, 'Batch size 1 is required during testing!'
        output_dict = self.collate_batch_train(batch)
        ego = batch[0]['ego']
        if ego['anchor_box'] is not None:
            output_dict['ego']['anchor_box'] = torch.from_numpy(np.array(ego['anchor_box']))
        output_dict['ego']['transformation_matrix'] = torch.eye(4, dtype=torch.float32)
        output_dict['ego']['gt_transformation_matrix'] = torch.eye(4, dtype=torch.float32)
        output_dict['ego']['meta'] = ego['meta']
        return output_dict

    def post_process(self, data_dict, output_dict):
        pred_boxes, pred_scores, pred_labels = self.post_processor.post_process(data_dict, output_dict)
        gt_boxes, gt_labels, gt_ids = self.post_processor.generate_gt_bbx_multiclass(data_dict)
        return pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, gt_ids
