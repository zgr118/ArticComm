# -*- coding: utf-8 -*-
"""
TruckV2XVoxelPostprocessor: Clean 3-class (Light, Heavy, VRU) anchor-based
postprocessor for official OpenCOOD on TruckV2X.

Features:
  - Per-class multi-size anchors (default 6 anchors = 3 classes x 2 orientations [0, 90])
  - Precomputed & cached anchor boxes, 2D standup boxes, and diagonals (fast DataLoader)
  - Class-matched positive/negative assignment with proper don't-care region handling
  - Direction classification targets & decoding (resolves +/-pi heading ambiguity)
  - AMP-safe fp32 box decoding
  - TruckV2X-safe box size & z-range filters (supports Heavy trailers up to 22m & RSU z~-4m)
  - Per-class rotated NMS and config-driven gt_range filtering
"""

import math
import numpy as np
import torch
import torch.nn.functional as F

from opencood.data_utils.post_processor.base_postprocessor import BasePostprocessor
from opencood.utils import box_utils
from opencood.utils.box_overlaps import bbox_overlaps


def _limit_period(val, offset=0.5, period=np.pi):
    """Wrap angle to [-offset*period, (1-offset)*period]."""
    return val - np.floor(val / period + offset) * period


def _limit_period_torch(val, offset=0.5, period=math.pi):
    return val - torch.floor(val / period + offset) * period


class TruckV2XVoxelPostprocessor(BasePostprocessor):
    def __init__(self, anchor_params, train=True):
        super().__init__(anchor_params, train)
        self.anchor_args = self.params['anchor_args']
        self.target_args = self.params['target_args']
        self.gt_range = list(self.params.get('gt_range', self.anchor_args['cav_lidar_range']))
        self.max_box_dim = float(self.params.get('max_box_dim', 22.0))
        self.z_filter_range = list(self.params.get('z_filter_range', [-10.0, 10.0]))
        self.dir_offset = float(self.params.get('dir_offset', 0.78539))
        self.num_dir_bins = int(self.params.get('num_dir_bins', 2))

        # Per-class anchor specs: list of dicts
        #   [{'name': 'Light', 'l': 4.5, 'w': 2.0, 'h': 1.6, 'cz': 0.0, 'r': [0, 90],
        #     'pos_threshold': 0.60, 'neg_threshold': 0.45}, ...]
        self.class_anchors = self.anchor_args.get('class_anchors', [
            {'name': 'Light', 'l': 4.5, 'w': 2.0, 'h': 1.6, 'cz': 0.0, 'r': [0, 90],
             'pos_threshold': 0.60, 'neg_threshold': 0.45},
            {'name': 'Heavy', 'l': 10.0, 'w': 2.9, 'h': 3.6, 'cz': 0.5, 'r': [0, 90],
             'pos_threshold': 0.55, 'neg_threshold': 0.40},
            {'name': 'VRU', 'l': 1.2, 'w': 0.8, 'h': 1.6, 'cz': 0.0, 'r': [0, 90],
             'pos_threshold': 0.35, 'neg_threshold': 0.20},
        ])
        self.num_classes = len(self.class_anchors)

        # Build anchor -> class mapping
        self.anchor_class_ids = []
        self.class_anchor_slices = []
        cursor = 0
        for cls_idx, spec in enumerate(self.class_anchors):
            n_r = len(spec['r'])
            self.anchor_class_ids.extend([cls_idx] * n_r)
            self.class_anchor_slices.append((cursor, cursor + n_r))
            cursor += n_r
        self.anchor_num = cursor
        self.anchor_class_ids = np.array(self.anchor_class_ids, dtype=np.int64)

        # Precompute static anchors & per-class standup 2D boxes once
        self._cached_anchors = self._build_anchor_box()
        H, W, A, _ = self._cached_anchors.shape
        self._feature_map_shape = (H, W)
        anchors_flat = self._cached_anchors.reshape(-1, 7)
        self._cached_anchors_flat = anchors_flat
        self._cached_anchors_d = np.sqrt(anchors_flat[:, 4] ** 2 + anchors_flat[:, 5] ** 2).astype(np.float32)

        # Precompute per-class standup 2D boxes for fast class-specific matching
        self._class_standup_2d = []
        self._class_anchors_flat = []
        self._class_anchors_d = []
        for c_start, c_end in self.class_anchor_slices:
            c_anc = self._cached_anchors[:, :, c_start:c_end, :].reshape(-1, 7)
            c_corners = box_utils.boxes_to_corners_3d(c_anc, order=self.params['order'])
            c_standup = np.ascontiguousarray(
                box_utils.corner2d_to_standup_box(c_corners), dtype=np.float32
            )
            c_d = np.sqrt(c_anc[:, 4] ** 2 + c_anc[:, 5] ** 2).astype(np.float32)
            self._class_anchors_flat.append(c_anc)
            self._class_standup_2d.append(c_standup)
            self._class_anchors_d.append(c_d)

    def _build_anchor_box(self):
        W = int(self.anchor_args['W'])
        H = int(self.anchor_args['H'])
        vw = float(self.anchor_args['vw'])
        vh = float(self.anchor_args['vh'])
        feature_stride = int(self.anchor_args.get('feature_stride', 2))

        xrange = [self.anchor_args['cav_lidar_range'][0], self.anchor_args['cav_lidar_range'][3]]
        yrange = [self.anchor_args['cav_lidar_range'][1], self.anchor_args['cav_lidar_range'][4]]

        x = np.linspace(xrange[0] + vw, xrange[1] - vw, W // feature_stride)
        y = np.linspace(yrange[0] + vh, yrange[1] - vh, H // feature_stride)
        cx_base, cy_base = np.meshgrid(x, y)  # (H_feat, W_feat)

        anchor_list = []
        for spec in self.class_anchors:
            l_val = float(spec['l'])
            w_val = float(spec['w'])
            h_val = float(spec['h'])
            cz_val = float(spec.get('cz', 0.0))
            for r_deg in spec['r']:
                r_rad = math.radians(float(r_deg))
                cz = np.full_like(cx_base, cz_val)
                h_arr = np.full_like(cx_base, h_val)
                w_arr = np.full_like(cx_base, w_val)
                l_arr = np.full_like(cx_base, l_val)
                r_arr = np.full_like(cx_base, r_rad)
                if self.params['order'] == 'hwl':
                    anc = np.stack([cx_base, cy_base, cz, h_arr, w_arr, l_arr, r_arr], axis=-1)
                else:
                    anc = np.stack([cx_base, cy_base, cz, l_arr, w_arr, h_arr, r_arr], axis=-1)
                anchor_list.append(anc)

        anchors = np.stack(anchor_list, axis=2).astype(np.float32)  # (H_feat, W_feat, anchor_num, 7)
        return anchors

    def generate_anchor_box(self):
        return self._cached_anchors

    def generate_object_center_multiclass(self, cav_contents, reference_lidar_pose):
        """
        Retrieve deduplicated objects across `cav_contents` projected into `reference_lidar_pose`,
        returning (object_np, mask, object_ids, object_cls).
        """
        tmp_object_dict = {}
        for cav_content in cav_contents:
            tmp_object_dict.update(cav_content['params']['vehicles'])

        output_dict = {}
        class_dict = {}
        filter_range = self.anchor_args['cav_lidar_range'] if self.train else self.gt_range

        box_utils.project_world_objects(
            tmp_object_dict,
            output_dict,
            reference_lidar_pose,
            filter_range,
            self.params['order'],
            class_output_dict=class_dict,
        )

        max_num = self.params['max_num']
        object_np = np.zeros((max_num, 7), dtype=np.float32)
        mask = np.zeros((max_num,), dtype=np.float32)
        object_cls = np.full((max_num,), -1, dtype=np.int64)
        object_ids = []

        for i, (object_id, object_bbx) in enumerate(output_dict.items()):
            if i >= max_num:
                break
            object_np[i] = object_bbx[0, :]
            mask[i] = 1.0
            object_cls[i] = class_dict.get(object_id, 0)
            object_ids.append(object_id)

        return object_np, mask, object_ids, object_cls

    def generate_label(self, **kwargs):
        """
        Generate 3-class anchor-specific classification, regression, and direction targets.
        """
        assert self.params['order'] == 'hwl', 'TruckV2XVoxelPostprocessor requires hwl order.'
        gt_box_center = kwargs['gt_box_center']  # (max_num, 7)
        masks = kwargs['mask']                   # (max_num,)
        gt_box_cls = kwargs['gt_box_cls']        # (max_num,)

        H_f, W_f = self._feature_map_shape
        pos_equal_one = np.zeros((H_f, W_f, self.anchor_num), dtype=np.float32)
        neg_equal_one = np.ones((H_f, W_f, self.anchor_num), dtype=np.float32)
        targets = np.zeros((H_f, W_f, self.anchor_num * 7), dtype=np.float32)
        dir_targets = np.zeros((H_f, W_f, self.anchor_num), dtype=np.int64)

        valid_mask = (masks == 1)
        gt_valid = gt_box_center[valid_mask]
        cls_valid = gt_box_cls[valid_mask]

        if gt_valid.shape[0] == 0:
            return {
                'pos_equal_one': pos_equal_one,
                'neg_equal_one': neg_equal_one,
                'targets': targets,
                'dir_targets': dir_targets,
            }

        for cls_idx, spec in enumerate(self.class_anchors):
            c_mask = (cls_valid == cls_idx)
            if not np.any(c_mask):
                continue

            c_gt = gt_valid[c_mask]  # (n_c, 7)
            c_start, c_end = self.class_anchor_slices[cls_idx]
            n_r = c_end - c_start

            pos_thresh = float(spec.get('pos_threshold', self.target_args.get('pos_threshold', 0.6)))
            neg_thresh = float(spec.get('neg_threshold', self.target_args.get('neg_threshold', 0.45)))

            c_gt_corners = box_utils.boxes_to_corners_3d(c_gt, self.params['order'])
            c_gt_standup = np.ascontiguousarray(
                box_utils.corner2d_to_standup_box(c_gt_corners), dtype=np.float32
            )

            # (H_f*W_f*n_r, n_c)
            iou = bbox_overlaps(self._class_standup_2d[cls_idx], c_gt_standup)

            # Highest-IoU anchor per GT (ensures every GT gets at least 1 positive anchor)
            id_highest = np.argmax(iou, axis=0)
            id_highest_gt = np.arange(c_gt.shape[0])
            nz_mask = iou[id_highest, id_highest_gt] > 0.0
            id_highest = id_highest[nz_mask]
            id_highest_gt = id_highest_gt[nz_mask]

            # Max IoU per anchor across all GTs of this class
            anchor_max_iou = iou.max(axis=1)
            anchor_best_gt = iou.argmax(axis=1)

            # Don't-care anchors (between neg_thresh and pos_thresh): set neg_equal_one = 0
            dont_care = (anchor_max_iou >= neg_thresh)
            if np.any(dont_care):
                dc_idx = np.where(dont_care)[0]
                ix, iy, ir = np.unravel_index(dc_idx, (H_f, W_f, n_r))
                neg_equal_one[ix, iy, c_start + ir] = 0.0

            # Positives: iou >= pos_thresh union highest-IoU per GT
            pos_from_thresh = np.where(anchor_max_iou >= pos_thresh)[0]
            pos_gt_from_thresh = anchor_best_gt[pos_from_thresh]

            id_pos = np.concatenate([pos_from_thresh, id_highest])
            id_pos_gt = np.concatenate([pos_gt_from_thresh, id_highest_gt])
            if id_pos.shape[0] == 0:
                continue
            id_pos, uniq_idx = np.unique(id_pos, return_index=True)
            id_pos_gt = id_pos_gt[uniq_idx]

            ix, iy, ir = np.unravel_index(id_pos, (H_f, W_f, n_r))
            a_global = c_start + ir

            pos_equal_one[ix, iy, a_global] = 1.0
            neg_equal_one[ix, iy, a_global] = 0.0

            c_anc = self._class_anchors_flat[cls_idx]
            c_anc_d = self._class_anchors_d[cls_idx]

            matched_gt = c_gt[id_pos_gt]
            matched_anc = c_anc[id_pos]
            matched_d = c_anc_d[id_pos]

            targets[ix, iy, a_global * 7 + 0] = (matched_gt[:, 0] - matched_anc[:, 0]) / matched_d
            targets[ix, iy, a_global * 7 + 1] = (matched_gt[:, 1] - matched_anc[:, 1]) / matched_d
            targets[ix, iy, a_global * 7 + 2] = (matched_gt[:, 2] - matched_anc[:, 2]) / matched_anc[:, 3]
            targets[ix, iy, a_global * 7 + 3] = np.log(np.clip(matched_gt[:, 3], 1e-3, None) / matched_anc[:, 3])
            targets[ix, iy, a_global * 7 + 4] = np.log(np.clip(matched_gt[:, 4], 1e-3, None) / matched_anc[:, 4])
            targets[ix, iy, a_global * 7 + 5] = np.log(np.clip(matched_gt[:, 5], 1e-3, None) / matched_anc[:, 5])
            targets[ix, iy, a_global * 7 + 6] = matched_gt[:, 6] - matched_anc[:, 6]

            # Direction classification target (2 bins)
            rot_val = _limit_period(matched_gt[:, 6] - self.dir_offset, offset=0.0, period=2.0 * np.pi)
            dir_cls = np.floor(rot_val / (2.0 * np.pi / self.num_dir_bins)).astype(np.int64)
            dir_cls = np.clip(dir_cls, 0, self.num_dir_bins - 1)
            dir_targets[ix, iy, a_global] = dir_cls

        return {
            'pos_equal_one': pos_equal_one,
            'neg_equal_one': neg_equal_one,
            'targets': targets,
            'dir_targets': dir_targets,
        }

    @staticmethod
    def collate_batch(label_batch_list):
        return {
            'pos_equal_one': torch.from_numpy(np.array([x['pos_equal_one'] for x in label_batch_list])),
            'neg_equal_one': torch.from_numpy(np.array([x['neg_equal_one'] for x in label_batch_list])),
            'targets': torch.from_numpy(np.array([x['targets'] for x in label_batch_list])),
            'dir_targets': torch.from_numpy(np.array([x['dir_targets'] for x in label_batch_list])),
        }

    def generate_gt_bbx_multiclass(self, data_dict):
        """
        Generate deduplicated 3D GT corners, class labels, and object IDs in ego space.
        Uses uncorrupted `gt_transformation_matrix` when present.
        """
        gt_box3d_list = []
        gt_cls_list = []
        object_id_list = []

        for cav_id, cav_content in data_dict.items():
            T = cav_content.get('gt_transformation_matrix', cav_content['transformation_matrix'])
            object_bbx_center = cav_content['object_bbx_center']
            object_bbx_mask = cav_content['object_bbx_mask']
            object_bbx_cls = cav_content['object_bbx_cls']
            object_ids = cav_content['object_ids']

            valid = (object_bbx_mask == 1)
            centers = object_bbx_center[valid]
            classes = object_bbx_cls[valid]
            if centers.shape[0] == 0:
                continue

            corners = box_utils.boxes_to_corners_3d(centers, self.params['order'])
            proj_corners = box_utils.project_box3d(corners.float(), T.float().to(corners.device))
            gt_box3d_list.append(proj_corners)
            gt_cls_list.append(classes.long())
            object_id_list += list(object_ids[:centers.shape[0]])

        if not gt_box3d_list:
            device = next(iter(data_dict.values()))['object_bbx_center'].device
            return (
                torch.zeros((0, 8, 3), dtype=torch.float32, device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
                [],
            )

        all_boxes = torch.vstack(gt_box3d_list)
        all_cls = torch.cat(gt_cls_list, dim=0)

        # Deduplicate preserving first occurrence
        seen = set()
        sel_indices = []
        sel_ids = []
        for i, oid in enumerate(object_id_list):
            if oid not in seen:
                seen.add(oid)
                sel_indices.append(i)
                sel_ids.append(oid)

        gt_boxes = all_boxes[sel_indices]
        gt_cls = all_cls[sel_indices]

        mask = box_utils.get_mask_for_boxes_within_range_torch(gt_boxes, self.gt_range)
        gt_boxes = gt_boxes[mask]
        gt_cls = gt_cls[mask]
        mask_np = mask.detach().cpu().numpy()
        gt_ids = [sel_ids[i] for i in range(len(sel_ids)) if mask_np[i]]

        return gt_boxes, gt_cls, gt_ids

    def post_process(self, data_dict, output_dict):
        """
        Decode model outputs to 3D bounding boxes, scores, and class labels with
        per-class rotated NMS and config-driven range filtering.
        """
        pred_box3d_list = []
        pred_score_list = []
        pred_label_list = []

        score_thresh = float(self.target_args['score_threshold'])
        anchor_cls_lut = torch.tensor(self.anchor_class_ids, dtype=torch.long)

        for cav_id, cav_content in data_dict.items():
            if cav_id not in output_dict:
                continue
            T = cav_content['transformation_matrix'].float()
            anchor_box = cav_content['anchor_box'].float()

            prob = torch.sigmoid(output_dict[cav_id]['psm'].float().permute(0, 2, 3, 1))
            B, H_f, W_f, A = prob.shape
            assert B == 1, 'Batch size 1 required during post_process'

            # Class ID per spatial anchor
            cls_map = anchor_cls_lut.to(prob.device).view(1, 1, 1, A).expand(1, H_f, W_f, A).reshape(-1)
            prob_flat = prob.reshape(-1)

            reg = output_dict[cav_id]['rm'].float()
            batch_box3d = self.delta_to_boxes3d(reg, anchor_box)  # (1, H_f*W_f*A, 7)

            # Optional direction classification decoding
            if 'dm' in output_dict[cav_id] and output_dict[cav_id]['dm'] is not None:
                dm = output_dict[cav_id]['dm'].float().permute(0, 2, 3, 1).contiguous()
                dm = dm.view(1, -1, self.num_dir_bins)
                dir_labels = torch.max(dm, dim=-1)[1]  # (1, N_anc)
                opp_labels = (
                    (batch_box3d[..., 6] - self.dir_offset) > 0
                ) ^ dir_labels.bool()
                batch_box3d[..., 6] = batch_box3d[..., 6] + torch.where(
                    opp_labels,
                    torch.tensor(math.pi, device=batch_box3d.device, dtype=batch_box3d.dtype),
                    torch.tensor(0.0, device=batch_box3d.device, dtype=batch_box3d.dtype),
                )

            mask = prob_flat > score_thresh
            if not torch.any(mask):
                continue

            boxes3d = batch_box3d[0][mask]
            scores = prob_flat[mask]
            labels = cls_map[mask]

            # Pre-NMS top-K cap per agent to prevent slow shapely NMS on noisy early epochs
            max_pre_nms = int(self.params.get('max_pre_nms', 500))
            if scores.shape[0] > max_pre_nms:
                topk_idx = torch.topk(scores, k=max_pre_nms).indices
                boxes3d = boxes3d[topk_idx]
                scores = scores[topk_idx]
                labels = labels[topk_idx]

            boxes3d_corner = box_utils.boxes_to_corners_3d(boxes3d, order=self.params['order'])
            projected_boxes3d = box_utils.project_box3d(boxes3d_corner, T.to(boxes3d_corner.device))

            pred_box3d_list.append(projected_boxes3d)
            pred_score_list.append(scores)
            pred_label_list.append(labels)

        if not pred_box3d_list:
            return None, None, None

        pred_boxes = torch.vstack(pred_box3d_list)
        pred_scores = torch.cat(pred_score_list, dim=0)
        pred_labels = torch.cat(pred_label_list, dim=0)

        # Size and Z filtering (TruckV2X-safe)
        keep_1 = box_utils.remove_large_pred_bbx(pred_boxes, max_dim=self.max_box_dim)
        keep_2 = box_utils.remove_bbx_abnormal_z(
            pred_boxes, z_min=self.z_filter_range[0], z_max=self.z_filter_range[1]
        )
        keep = torch.logical_and(keep_1, keep_2)
        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]
        pred_labels = pred_labels[keep]

        if pred_boxes.shape[0] == 0:
            return None, None, None

        # Per-class rotated NMS
        nms_thresh = float(self.params['nms_thresh'])
        final_boxes, final_scores, final_labels = [], [], []
        for c in range(self.num_classes):
            c_mask = (pred_labels == c)
            if not torch.any(c_mask):
                continue
            c_boxes = pred_boxes[c_mask]
            c_scores = pred_scores[c_mask]
            keep_idx = box_utils.nms_rotated(c_boxes, c_scores, nms_thresh)
            if len(keep_idx) > 0:
                keep_t = torch.as_tensor(keep_idx, dtype=torch.long, device=c_boxes.device)
                final_boxes.append(c_boxes[keep_t])
                final_scores.append(c_scores[keep_t])
                final_labels.append(torch.full((len(keep_idx),), c, dtype=torch.long, device=c_boxes.device))

        if not final_boxes:
            return None, None, None

        pred_boxes = torch.vstack(final_boxes)
        pred_scores = torch.cat(final_scores, dim=0)
        pred_labels = torch.cat(final_labels, dim=0)

        # Filter to evaluation gt_range
        in_range = box_utils.get_mask_for_boxes_within_range_torch(pred_boxes, self.gt_range)
        pred_boxes = pred_boxes[in_range]
        pred_scores = pred_scores[in_range]
        pred_labels = pred_labels[in_range]

        if pred_boxes.shape[0] == 0:
            return None, None, None

        return pred_boxes, pred_scores, pred_labels

    @staticmethod
    def delta_to_boxes3d(deltas, anchors, channel_swap=True):
        """AMP-safe fp32 decoding of anchor deltas to 3D boxes."""
        deltas = deltas.float()
        anchors = anchors.float()
        N = deltas.shape[0]
        if channel_swap:
            deltas = deltas.permute(0, 2, 3, 1).contiguous().view(N, -1, 7)
        else:
            deltas = deltas.contiguous().view(N, -1, 7)

        boxes3d = torch.zeros_like(deltas)
        anchors = anchors.to(deltas.device)

        anchors_reshaped = anchors.view(-1, 7)
        anchors_d = torch.sqrt(anchors_reshaped[:, 4] ** 2 + anchors_reshaped[:, 5] ** 2)
        anchors_d = anchors_d.unsqueeze(0).unsqueeze(-1).expand(N, -1, 2)
        anchors_reshaped = anchors_reshaped.unsqueeze(0).expand(N, -1, -1)

        boxes3d[..., [0, 1]] = deltas[..., [0, 1]] * anchors_d + anchors_reshaped[..., [0, 1]]
        boxes3d[..., [2]] = deltas[..., [2]] * anchors_reshaped[..., [3]] + anchors_reshaped[..., [2]]
        # Clamp log-size deltas for numerical stability on early training steps
        boxes3d[..., [3, 4, 5]] = torch.exp(torch.clamp(deltas[..., [3, 4, 5]], -4.0, 4.0)) * anchors_reshaped[..., [3, 4, 5]]
        boxes3d[..., 6] = deltas[..., 6] + anchors_reshaped[..., 6]
        return boxes3d
