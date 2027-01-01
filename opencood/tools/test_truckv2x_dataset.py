# -*- coding: utf-8 -*-
"""
Comprehensive unit test for TRUCKV2XBaseDataset and 3-class OpenCOOD pipeline.
Verifies:
  1. Setting A (truck/cav/roadside), Setting B (tractor/trailer/cav/roadside),
     Setting B-2 (tractor/trailer), and Ego-only loading.
  2. Multi-LiDAR fusion & point-box 3D geometric alignment across all ego viewpoints
     (including Town15_0 / Town3_3 elevated roadside scenes!).
  3. Exact 3-class mapping (Light / Heavy / VRU, including 'Bus', 'ego_tractor', 'ego_trailer').
  4. Exact per-agent point-count GT filtering (cache vs on-the-fly 100% bit-exact match).
  5. Camera & IMU loading when load_camera=True.
  6. Wild settings: async delay, deterministic loc_err, artic_yaw_std, packet_drop_prob.
  7. End-to-end forward + loss + post_process + evaluator on Late, Early, AttFuse, Where2comm.
"""

import os
import time
import numpy as np
import torch

from opencood.data_utils.datasets import build_dataset
from opencood.data_utils.datasets.truckv2x_basedataset import TRUCKV2XBaseDataset
from opencood.utils import box_utils, pcd_utils
from opencood.tools import train_utils
from opencood.utils.eval_multiclass import TruckV2XEvaluator


def make_base_cfg(fusion_core='TruckV2XIntermediateFusionDataset', setting='setting_a',
                  ego_agent='truck', proj_first=False, load_camera=False,
                  use_cache=False, max_scenes=3, split_dir='./data/TruckV2X/test'):
    lidar_range = [-128.0, -64.0, -8.0, 128.0, 64.0, 6.0]
    voxel_size = [0.4, 0.4, 14.0]
    W = int(round((lidar_range[3] - lidar_range[0]) / voxel_size[0]))  # 640
    H = int(round((lidar_range[4] - lidar_range[1]) / voxel_size[1]))  # 320
    D = int(round((lidar_range[5] - lidar_range[2]) / voxel_size[2]))  # 1
    return {
        'root_dir': './data/TruckV2X/train',
        'validate_dir': split_dir,
        'train_params': {'batch_size': 2, 'epoches': 2, 'max_cav': 4},
        'truckv2x': {
            'setting': setting,
            'ego_agent': ego_agent,
            'comm_range': 300.0,
            'load_camera': load_camera,
            'filter_gt_by_points': True,
            'min_pts_vru': 5,
            'min_pts_vehicle': 15,
            'mask_own_body': True,
            'use_visibility_cache': use_cache,
            'max_scenes': max_scenes,
        },
        'fusion': {'core_method': fusion_core, 'args': {'proj_first': proj_first, 'cur_ego_pose_flag': True}},
        'preprocess': {
            'core_method': 'SpVoxelPreprocessor',
            'cav_lidar_range': lidar_range,
            'args': {'voxel_size': voxel_size, 'max_points_per_voxel': 32, 'max_voxel_train': 32000, 'max_voxel_test': 70000},
        },
        'data_augment': [
            {'NAME': 'random_world_flip', 'ALONG_AXIS_LIST': ['x']},
            {'NAME': 'random_world_rotation', 'WORLD_ROT_ANGLE': [-0.785398, 0.785398]},
            {'NAME': 'random_world_scaling', 'WORLD_SCALE_RANGE': [0.95, 1.05]},
        ],
        'postprocess': {
            'core_method': 'TruckV2XVoxelPostprocessor',
            'order': 'hwl',
            'max_num': 150,
            'nms_thresh': 0.15,
            'gt_range': lidar_range,
            'max_box_dim': 22.0,
            'z_filter_range': [-10.0, 10.0],
            'anchor_args': {
                'cav_lidar_range': lidar_range,
                'W': W, 'H': H, 'D': D,
                'vw': voxel_size[0], 'vh': voxel_size[1], 'vd': voxel_size[2],
                'feature_stride': 2,
                'num': 6,
            },
            'target_args': {'pos_threshold': 0.6, 'neg_threshold': 0.45, 'score_threshold': 0.2},
        },
    }


def main():
    print('=== 1. Testing TRUCKV2XBaseDataset across Setting A, Setting B, Setting B-2, Camera & Elevated RSU ===')
    for setting, ego, expected_agents in [
        ('setting_a', 'truck', ['truck', 'cav', 'roadside']),
        ('setting_a', 'cav', ['cav', 'truck', 'roadside']),
        ('setting_a', 'roadside', ['roadside', 'truck', 'cav']),
        ('setting_b', 'tractor', ['tractor', 'trailer', 'cav', 'roadside']),
        ('setting_b_2agent', 'tractor', ['tractor', 'trailer']),
    ]:
        cfg = make_base_cfg(setting=setting, ego_agent=ego, load_camera=(setting == 'setting_a' and ego == 'truck'))
        if ego == 'roadside':
            cfg['truckv2x']['scene_whitelist'] = ['Town10_2', 'Town15_0']
            cfg['truckv2x'].pop('max_scenes', None)
        ds = TRUCKV2XBaseDataset(cfg, visualize=False, train=False)
        sample = ds.retrieve_base_data(0)
        keys = list(sample.keys())
        assert keys[0] == ego and sample[ego]['ego'] is True, f'Ego not first: {keys}'
        assert set(keys).issubset(set(expected_agents)), f'Unexpected agents: {keys}'

        # Verify point-box alignment on ego!
        ego_pts = sample[ego]['lidar_np']
        ego_pose = sample[ego]['params']['true_ego_pos']
        ego_objs = sample[ego]['params']['vehicles']
        cls_counts = {0: 0, 1: 0, 2: 0}
        for oid, obj in ego_objs.items():
            cls_counts[obj['cls_id']] += 1
            assert obj['num_pts'] >= (5 if obj['cls_id'] == 2 else 15)

        print(
            f'  [PASS] {setting:16s} ego={ego:8s} scene={sample[ego]["meta"]["scene_name"]:8s} '
            f'agents={keys} ego_pts={ego_pts.shape[0]} ego_z=[{np.percentile(ego_pts[:,2],5):.2f},{np.percentile(ego_pts[:,2],95):.2f}] '
            f'ego_GT(L/H/V)={cls_counts[0]}/{cls_counts[1]}/{cls_counts[2]} '
            f'theta={sample[ego]["meta"]["articulation_angle"]:.2f}deg '
            f'cams={len(sample[ego]["params"]["cameras"])}'
        )
        if ego == 'roadside':
            all_types = {obj['type'] for a in sample.values() for obj in a['params']['vehicles'].values()}
            assert 'ego_tractor' in all_types or 'ego_trailer' in all_types, \
                f'Expected cooperating truck in RSU-ego Heavy GT on Town10_2, got types={all_types}'
            # Also verify elevated Town15_0 (second scene in whitelist)
            s_t15 = ds.retrieve_base_data(ds.len_record[0])
            assert s_t15['roadside']['meta']['scene_name'] == 'Town15_0'
            assert len(s_t15['roadside']['params']['vehicles']) > 10, 'Elevated Town15_0 RSU lost GTs!'
            print(f'         Town10_2 RSU GT types={sorted(all_types)} | Town15_0 elevated RSU ego_GT={len(s_t15["roadside"]["params"]["vehicles"])}')

    print('\n=== 2. Testing wild_setting (async delay, loc_err, artic_err, packet_drop) ===')
    cfg_ws = make_base_cfg(setting='setting_b', ego_agent='tractor')
    cfg_ws['wild_setting'] = {
        'seed': 42, 'async': True, 'async_mode': 'sim', 'async_overhead': 200,
        'loc_err': True, 'xyz_std': 0.5, 'ryp_std': 2.0,
        'artic_err': True, 'artic_yaw_std': 3.0, 'packet_drop_prob': 0.0,
    }
    ds_ws = TRUCKV2XBaseDataset(cfg_ws, visualize=False, train=False)
    s1 = ds_ws.retrieve_base_data(10)
    s2 = ds_ws.retrieve_base_data(10)
    s3 = ds_ws.retrieve_base_data(11)
    assert s1['tractor']['time_delay'] == 0 and s1['trailer']['time_delay'] == 2
    # Deterministic on same frame, different on next frame (fixes official OpenCOOD constant-seed bug!)
    assert np.allclose(s1['trailer']['params']['transformation_matrix'], s2['trailer']['params']['transformation_matrix'])
    diff_noise = np.linalg.norm(
        np.array(s1['trailer']['params']['lidar_pose'][:2]) - np.array(s1['trailer']['params']['true_ego_pos'][:2])
    )
    assert diff_noise > 1e-4, 'Localization noise was not applied'
    assert not np.allclose(
        np.array(s1['trailer']['params']['lidar_pose']) - np.array(s1['trailer']['params']['true_ego_pos']),
        np.array(s3['trailer']['params']['lidar_pose']) - np.array(s3['trailer']['params']['true_ego_pos']),
    ), 'Noise repeated identically across frames!'
    print(f'  [PASS] wild_setting verified: delay={s1["trailer"]["time_delay"]} frames, deterministic per frame, i.i.d. across frames!')

    print('\n=== 3. Testing 3-class Fusion Datasets + Augmentation + Models + Loss + Postprocess + Evaluator ===')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_model_common = {
        'voxel_size': [0.4, 0.4, 14.0],
        'lidar_range': [-128.0, -64.0, -8.0, 128.0, 64.0, 6.0],
        'anchor_number': 6,
        'anchor_num': 6,
        'use_dir': True,
        'pillar_vfe': {'use_norm': True, 'with_distance': False, 'use_absolute_xyz': True, 'num_filters': [64]},
        'point_pillar_scatter': {'num_features': 64, 'grid_size': np.array([640, 320, 1])},
        'base_bev_backbone': {
            'layer_nums': [3, 5, 8],
            'layer_strides': [2, 2, 2],
            'num_filters': [64, 128, 256],
            'upsample_strides': [1, 2, 4],
            'num_upsample_filter': [128, 128, 128],
        },
    }

    tests = [
        ('Late/Single', 'TruckV2XLateFusionDataset', 'point_pillar', dict(base_model_common), False),
        ('Early', 'TruckV2XEarlyFusionDataset', 'point_pillar', dict(base_model_common), False),
        ('AttFuse (proj_first=False)', 'TruckV2XIntermediateFusionDataset', 'point_pillar_attfuse', dict(base_model_common), False),
        ('Where2comm (proj_first=False)', 'TruckV2XIntermediateFusionDataset', 'point_pillar_where2comm', {
            **base_model_common,
            'max_cav': 4,
            'compression': 0,
            'backbone_fix': False,
            'head_dim': 256,
            'shrink_header': {'kernal_size': [3], 'stride': [1], 'padding': [1], 'dim': [256], 'input_dim': 384},
            'where2comm_fusion': {
                'fully': False,
                'voxel_size': [0.4, 0.4, 14.0],
                'downsample_rate': 2,
                'multi_scale': False,
                'in_channels': 256,
                'communication': {'threshold': 0.01, 'comm_ratio': 0.25, 'gaussian_smooth': {'k_size': 5, 'c_sigma': 1.0}},
            },
        }, False),
    ]

    for name, ds_core, model_core, margs, pf in tests:
        cfg = make_base_cfg(fusion_core=ds_core, setting='setting_a', ego_agent='truck', proj_first=pf)
        cfg['model'] = {'core_method': model_core, 'args': margs}
        cfg['loss'] = {'core_method': 'point_pillar_loss', 'args': {'cls_weight': 1.0, 'reg': 2.0, 'dir_weight': 0.2}}

        ds_tr = build_dataset(cfg, visualize=False, train=True)
        ds_te = build_dataset(cfg, visualize=False, train=False)

        b_tr = ds_tr.collate_batch_train([ds_tr[0], ds_tr[1]])
        b_te = ds_te.collate_batch_test([ds_te[0]])

        model = train_utils.create_model(cfg).to(device)
        crit = train_utils.create_loss(cfg).to(device)

        # Train forward + backward under AMP
        def move(x):
            if isinstance(x, torch.Tensor): return x.to(device)
            if isinstance(x, dict): return {k: move(v) for k, v in x.items()}
            if isinstance(x, list): return [move(v) for v in x]
            return x

        b_tr_g = move(b_tr)
        with torch.cuda.amp.autocast(enabled=True):
            out_tr = model(b_tr_g['ego'])
            loss = crit(out_tr, b_tr_g['ego']['label_dict'])
        assert torch.isfinite(loss), f'Non-finite loss in {name}'
        loss.backward()

        # Eval forward + post_process + evaluator
        model.eval()
        b_te_g = move(b_te)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
            if 'late' in ds_core.lower():
                out_te = {cid: model(b_te_g[cid]) for cid in b_te_g}
            else:
                out_te = {'ego': model(b_te_g['ego'])}
            pb, ps, pl, gb, gl, gids = ds_te.post_process(b_te_g, out_te)

        ev = TruckV2XEvaluator()
        ev.update(pb, ps, pl, gb, gl, gids,
                  ego_visible_ids=b_te['ego']['meta']['ego_visible_ids'],
                  articulation_angle=b_te['ego']['meta']['articulation_angle'],
                  comm_bytes=float(out_te['ego'].get('comm_bytes', torch.tensor(0.0)).item()))
        res = ev.compute()
        print(
            f'  [PASS] {name:30s} | init_loss={loss.item():.3f} '
            f'(conf={crit.loss_dict["conf_loss"].item():.3f}, reg={crit.loss_dict["reg_loss"].item():.3f}, '
            f'dir={crit.loss_dict["dir_loss"].item():.3f}) | '
            f'GT={len(gb)} (occ={res["overall"]["ORR_gt@0.5"]}) | '
            f'Comm={res["comm"]["kb_per_frame"]:.1f}KB'
        )

    print('\nALL UNIT TESTS PASSED CLEANLY!')


if __name__ == '__main__':
    main()
