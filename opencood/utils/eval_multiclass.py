# -*- coding: utf-8 -*-
"""
Exact 3-class TruckV2X evaluator (VOC 2010 AP @ IoU {0.3, 0.5, 0.7}, mAP,
Occluded-Object Recall Rate (ORR), Articulation-Angle Stratification, and
Communication Volume Accounting).
"""

import math
import numpy as np

from opencood.utils import common_utils
from opencood.utils.eval_utils import voc_ap


CLASS_NAMES = ('Light', 'Heavy', 'VRU')
IOU_THRESHOLDS = (0.3, 0.5, 0.7)
ARTIC_BUCKETS = ('Straight', 'Moderate', 'Sharp')


def get_articulation_bucket(theta_deg):
    a = abs(float(theta_deg))
    if a <= 5.0:
        return 'Straight'
    if a <= 20.0:
        return 'Moderate'
    return 'Sharp'


def _empty_bucket_stat():
    return {
        c: {
            iou: {'tp': [], 'fp': [], 'score': [], 'gt': 0}
            for iou in IOU_THRESHOLDS
        }
        for c in range(len(CLASS_NAMES))
    }


def _compute_bev_iou_matrix(det_boxes_np, gt_boxes_np):
    """
    Fast exact BEV rotated polygon IoU matrix (N_det, N_gt) using AABB pre-filter
    + Shapely polygon intersection.
    det_boxes_np: (N, 8, 3), gt_boxes_np: (M, 8, 3)
    """
    N = det_boxes_np.shape[0]
    M = gt_boxes_np.shape[0]
    iou_mat = np.zeros((N, M), dtype=np.float32)
    if N == 0 or M == 0:
        return iou_mat

    det_xy = det_boxes_np[:, :4, :2]
    gt_xy = gt_boxes_np[:, :4, :2]

    det_min = det_xy.min(axis=1)  # (N, 2)
    det_max = det_xy.max(axis=1)
    gt_min = gt_xy.min(axis=1)    # (M, 2)
    gt_max = gt_xy.max(axis=1)

    # AABB overlap mask (N, M)
    overlap = (
        (det_min[:, None, 0] <= gt_max[None, :, 0]) &
        (det_max[:, None, 0] >= gt_min[None, :, 0]) &
        (det_min[:, None, 1] <= gt_max[None, :, 1]) &
        (det_max[:, None, 1] >= gt_min[None, :, 1])
    )
    if not np.any(overlap):
        return iou_mat

    det_polys = common_utils.convert_format(det_boxes_np)
    gt_polys = common_utils.convert_format(gt_boxes_np)

    det_indices, gt_indices = np.where(overlap)
    for i, j in zip(det_indices, gt_indices):
        dp = det_polys[i]
        gp = gt_polys[j]
        inter = dp.intersection(gp).area
        if inter > 0.0:
            union = dp.area + gp.area - inter
            if union > 1e-8:
                iou_mat[i, j] = inter / union
    return iou_mat


class TruckV2XEvaluator:
    """
    Accumulates per-frame predictions & GTs across a validation/test split and
    computes exact TruckV2X RA-L 2025 metrics:
      - AP_Light, AP_Heavy, AP_VRU, mAP @ IoU in {0.3, 0.5, 0.7}
      - ORR (Occluded-Object Recall Rate) @ IoU in {0.3, 0.5, 0.7}
      - Articulation-angle stratified mAP & ORR (Straight / Moderate / Sharp)
      - Mean Communication Volume (KB/frame, Mbps @ 10 Hz, log2 Bytes)
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.overall = _empty_bucket_stat()
        self.by_artic = {b: _empty_bucket_stat() for b in ARTIC_BUCKETS}
        self.orr_overall = {iou: {'tp': 0, 'gt': 0} for iou in IOU_THRESHOLDS}
        self.orr_by_artic = {
            b: {iou: {'tp': 0, 'gt': 0} for iou in IOU_THRESHOLDS}
            for b in ARTIC_BUCKETS
        }
        self.frame_counts = {'overall': 0, 'Straight': 0, 'Moderate': 0, 'Sharp': 0}
        self.comm_bytes_list = []
        self.comm_rate_list = []

    def update(self, pred_boxes, pred_scores, pred_labels,
               gt_boxes, gt_labels, gt_ids=None,
               ego_visible_ids=None, articulation_angle=0.0,
               comm_bytes=0.0, comm_rate=0.0):
        bucket = get_articulation_bucket(articulation_angle)
        self.frame_counts['overall'] += 1
        self.frame_counts[bucket] += 1
        self.comm_bytes_list.append(float(comm_bytes))
        self.comm_rate_list.append(float(comm_rate))

        gt_boxes_np = common_utils.torch_tensor_to_numpy(gt_boxes) if gt_boxes is not None and len(gt_boxes) > 0 else np.zeros((0, 8, 3), dtype=np.float32)
        gt_labels_np = common_utils.torch_tensor_to_numpy(gt_labels).astype(np.int64) if gt_labels is not None and len(gt_labels) > 0 else np.zeros((0,), dtype=np.int64)

        if pred_boxes is not None and len(pred_boxes) > 0:
            det_boxes_np = common_utils.torch_tensor_to_numpy(pred_boxes)
            det_scores_np = common_utils.torch_tensor_to_numpy(pred_scores).astype(np.float32)
            det_labels_np = common_utils.torch_tensor_to_numpy(pred_labels).astype(np.int64)
        else:
            det_boxes_np = np.zeros((0, 8, 3), dtype=np.float32)
            det_scores_np = np.zeros((0,), dtype=np.float32)
            det_labels_np = np.zeros((0,), dtype=np.int64)

        # Determine which GTs are occluded from ego alone (for exact ORR)
        if gt_ids is not None and ego_visible_ids is not None:
            occluded_flags = np.array([str(oid) not in ego_visible_ids for oid in gt_ids], dtype=bool)
        else:
            occluded_flags = np.zeros((gt_boxes_np.shape[0],), dtype=bool)

        for c in range(len(CLASS_NAMES)):
            g_mask = (gt_labels_np == c)
            d_mask = (det_labels_np == c)

            c_gt = gt_boxes_np[g_mask]
            c_occ = occluded_flags[g_mask]
            c_det = det_boxes_np[d_mask]
            c_sc = det_scores_np[d_mask]

            n_gt = c_gt.shape[0]
            n_det = c_det.shape[0]

            # Sort detections descending by score
            if n_det > 0:
                order = np.argsort(-c_sc)
                c_det = c_det[order]
                c_sc = c_sc[order]

            iou_mat = _compute_bev_iou_matrix(c_det, c_gt) if (n_det > 0 and n_gt > 0) else np.zeros((n_det, n_gt), dtype=np.float32)
            n_occ_gt = int(c_occ.sum())

            for iou_th in IOU_THRESHOLDS:
                matched_gt = np.zeros((n_gt,), dtype=bool)
                tp = np.zeros((n_det,), dtype=np.int8)
                fp = np.zeros((n_det,), dtype=np.int8)
                occ_tp = 0

                for i in range(n_det):
                    if n_gt == 0:
                        fp[i] = 1
                        continue
                    ious = iou_mat[i].copy()
                    ious[matched_gt] = -1.0
                    best_j = int(np.argmax(ious))
                    if ious[best_j] >= iou_th:
                        matched_gt[best_j] = True
                        tp[i] = 1
                        if c_occ[best_j]:
                            occ_tp += 1
                    else:
                        fp[i] = 1

                for stat_dict in (self.overall[c][iou_th], self.by_artic[bucket][c][iou_th]):
                    stat_dict['tp'].extend(tp.tolist())
                    stat_dict['fp'].extend(fp.tolist())
                    stat_dict['score'].extend(c_sc.tolist())
                    stat_dict['gt'] += n_gt

                self.orr_overall[iou_th]['tp'] += occ_tp
                self.orr_overall[iou_th]['gt'] += n_occ_gt
                self.orr_by_artic[bucket][iou_th]['tp'] += occ_tp
                self.orr_by_artic[bucket][iou_th]['gt'] += n_occ_gt

    @staticmethod
    def _calc_ap_from_stat(stat):
        gt_total = stat['gt']
        if gt_total == 0:
            return 0.0
        if len(stat['score']) == 0:
            return 0.0
        scores = np.array(stat['score'], dtype=np.float32)
        tp = np.array(stat['tp'], dtype=np.float64)
        fp = np.array(stat['fp'], dtype=np.float64)
        order = np.argsort(-scores)
        tp_cum = np.cumsum(tp[order])
        fp_cum = np.cumsum(fp[order])
        rec = (tp_cum / float(gt_total)).tolist()
        prec = (tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)).tolist()
        ap, _, _ = voc_ap(rec, prec)
        return float(ap)

    def _summarize_stat(self, bucket_stat, orr_stat):
        res = {}
        for iou in IOU_THRESHOLDS:
            tag = f'{int(round(iou * 100)):02d}'
            aps = []
            for c, cname in enumerate(CLASS_NAMES):
                ap = self._calc_ap_from_stat(bucket_stat[c][iou])
                res[f'AP_{cname}@{iou:.1f}'] = round(ap * 100.0, 2)
                aps.append(ap)
            res[f'mAP@{iou:.1f}'] = round(float(np.mean(aps)) * 100.0, 2)
            orr_gt = orr_stat[iou]['gt']
            orr = (orr_stat[iou]['tp'] / float(orr_gt) * 100.0) if orr_gt > 0 else 0.0
            res[f'ORR@{iou:.1f}'] = round(orr, 2)
            res[f'ORR_gt@{iou:.1f}'] = int(orr_gt)
        res['gt_counts'] = {
            cname: int(bucket_stat[c][0.5]['gt']) for c, cname in enumerate(CLASS_NAMES)
        }
        return res

    def compute(self):
        mean_bytes = float(np.mean(self.comm_bytes_list)) if self.comm_bytes_list else 0.0
        mean_kb = mean_bytes / 1024.0
        mean_mbps = (mean_bytes * 8.0 * 10.0) / 1e6  # 10 Hz
        log2_bytes = math.log2(mean_bytes) if mean_bytes > 1.0 else 0.0
        mean_rate = float(np.mean(self.comm_rate_list)) if self.comm_rate_list else 0.0

        summary = {
            'frames': dict(self.frame_counts),
            'overall': self._summarize_stat(self.overall, self.orr_overall),
            'by_articulation': {
                b: self._summarize_stat(self.by_artic[b], self.orr_by_artic[b])
                for b in ARTIC_BUCKETS
            },
            'comm': {
                'bytes_per_frame': round(mean_bytes, 2),
                'kb_per_frame': round(mean_kb, 3),
                'mbps_10hz': round(mean_mbps, 4),
                'log2_bytes': round(log2_bytes, 3),
                'mean_comm_rate': round(mean_rate, 4),
            },
        }
        return summary
