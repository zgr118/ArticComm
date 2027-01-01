# -*- coding: utf-8 -*-
"""
Clean unified evaluation script for TruckV2X on official OpenCOOD.
Computes exact 3-class VOC AP @ {0.3, 0.5, 0.7}, mAP, ORR, articulation-angle
stratification, and Communication Volume (KB/frame, Mbps @ 10Hz, log2 Bytes).
Supports clean CLI overrides for Setting A/B, ego agent, ego-only, bandwidth
ratio rho, time delay, localization noise, articulation yaw noise, and packet drop.
"""

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
from opencood.utils.eval_multiclass import TruckV2XEvaluator


def to_device_safe(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device_safe(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [to_device_safe(v, device) for v in x]
    return x


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate TruckV2X model on official OpenCOOD')
    parser.add_argument('--model_dir', type=str, required=True)
    parser.add_argument('--ckpt', type=str, default='best.pth')
    parser.add_argument('--eval_dir', type=str, default=None, help='Override validate_dir (e.g. test split)')
    parser.add_argument('--setting', type=str, default=None)
    parser.add_argument('--ego_agent', type=str, default=None)
    parser.add_argument('--ego_only', action='store_true', default=False)
    parser.add_argument('--comm_ratio', type=float, default=None)
    parser.add_argument('--comm_thresh', type=float, default=None)
    parser.add_argument('--quant_bits', type=int, default=None)
    parser.add_argument('--async_overhead', type=float, default=None, help='Time delay in ms (e.g. 100, 200, 300)')
    parser.add_argument('--xyz_std', type=float, default=None)
    parser.add_argument('--ryp_std', type=float, default=None)
    parser.add_argument('--artic_yaw_std', type=float, default=None)
    parser.add_argument('--packet_drop_prob', type=float, default=None)
    parser.add_argument('--score_thresh', type=float, default=None)
    parser.add_argument('--max_frames', type=int, default=None)
    parser.add_argument('--stride', type=int, default=1, help='Uniform frame stride across all scenes (1=full test set)')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--output_json', type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_path = os.path.join(args.model_dir, 'config.yaml')
    hypes = yaml_utils.load_yaml(cfg_path)

    if args.eval_dir:
        hypes['validate_dir'] = args.eval_dir
    tv2x = hypes.setdefault('truckv2x', {})
    # Clear any smoke-test scene cap unless explicitly set
    tv2x.pop('max_scenes', None)
    if args.setting:
        tv2x['setting'] = args.setting
        tv2x.pop('active_agents', None)
    if args.ego_agent:
        tv2x['ego_agent'] = args.ego_agent
    # IMPORTANT: Do NOT set tv2x['ego_only'] = True here!
    # Ego-only MUST evaluate against the exact same full collaborative GT as
    # Late/Early/AttFuse/Where2comm/ArticComm; inference restricts to ['ego'] below.
    tv2x['ego_only'] = False
    if args.score_thresh is not None:
        hypes['postprocess']['target_args']['score_threshold'] = args.score_thresh

    # Wild setting overrides
    ws = hypes.setdefault('wild_setting', {'seed': 42, 'async': False, 'async_mode': 'sim',
                                           'async_overhead': 0, 'loc_err': False,
                                           'xyz_std': 0.0, 'ryp_std': 0.0})
    if args.async_overhead is not None:
        ws['async'] = args.async_overhead > 0
        ws['async_mode'] = 'sim'
        ws['async_overhead'] = args.async_overhead
    if args.xyz_std is not None or args.ryp_std is not None:
        ws['loc_err'] = True
        if args.xyz_std is not None:
            ws['xyz_std'] = args.xyz_std
        if args.ryp_std is not None:
            ws['ryp_std'] = args.ryp_std
    if args.artic_yaw_std is not None:
        ws['artic_err'] = args.artic_yaw_std > 0
        ws['artic_yaw_std'] = args.artic_yaw_std
    if args.packet_drop_prob is not None:
        ws['packet_drop_prob'] = args.packet_drop_prob

    # Where2comm / ArticComm budget ratio override
    if args.comm_ratio is not None:
        if 'where2comm_fusion' in hypes['model']['args']:
            hypes['model']['args']['where2comm_fusion']['communication']['comm_ratio'] = args.comm_ratio
            hypes['model']['args']['where2comm_fusion']['communication']['threshold'] = None
        if 'articcomm' in hypes['model']['args']:
            hypes['model']['args']['articcomm']['comm_ratio'] = args.comm_ratio
            hypes['model']['args']['articcomm']['comm_ratio_override'] = args.comm_ratio
        if 'cosdh' in hypes['model']['args']:
            hypes['model']['args']['cosdh']['k_ratio'] = args.comm_ratio
            hypes['model']['args']['cosdh']['threshold'] = None
        if 'colc' in hypes['model']['args']:
            hypes['model']['args']['colc']['fg_ratio'] = args.comm_ratio
    if args.quant_bits is not None and 'articcomm' in hypes['model']['args']:
        hypes['model']['args']['articcomm']['quant_bits'] = args.quant_bits
    if args.comm_thresh is not None:
        if 'where2comm_fusion' in hypes['model']['args']:
            hypes['model']['args']['where2comm_fusion']['communication']['threshold'] = args.comm_thresh
            hypes['model']['args']['where2comm_fusion']['communication']['comm_ratio'] = None

    fusion_method = hypes['fusion']['core_method'].lower()
    if 'late' in fusion_method:
        fusion_mode = 'late'
    elif 'early' in fusion_method:
        fusion_mode = 'early'
    else:
        fusion_mode = 'intermediate'

    dataset = build_dataset(hypes, visualize=False, train=False)
    eval_ds = dataset
    if args.stride > 1:
        from torch.utils.data import Subset
        eval_ds = Subset(dataset, list(range(0, len(dataset), args.stride)))
    loader = DataLoader(
        eval_ds,
        batch_size=1,
        num_workers=args.num_workers,
        collate_fn=dataset.collate_batch_test,
        shuffle=False,
        pin_memory=True,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = train_utils.create_model(hypes).to(device)
    ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(args.model_dir, args.ckpt)
    state = torch.load(ckpt_path, map_location='cpu')
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    model.load_state_dict(state, strict=True)
    model.eval()

    print(
        f'[Eval] ckpt={ckpt_path} | split={hypes["validate_dir"]} | '
        f'setting={tv2x.get("setting")} | ego={tv2x.get("ego_agent")} | '
        f'ego_only={tv2x.get("ego_only", False)} | frames={len(dataset)}',
        flush=True,
    )

    evaluator = TruckV2XEvaluator()
    t0 = time.time()
    latencies_ms = []

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.no_grad():
        for i, batch_data in enumerate(loader):
            if args.max_frames is not None and i >= args.max_frames:
                break
            batch_gpu = to_device_safe(batch_data, device)

            torch.cuda.synchronize()
            ts = time.perf_counter()

            if fusion_mode == 'late':
                output_dict = {}
                comm_bytes = 0.0
                eval_keys = ['ego'] if args.ego_only else list(batch_gpu.keys())
                sub_batch = {k: batch_gpu[k] for k in eval_keys}
                for cav_id in eval_keys:
                    with torch.cuda.amp.autocast(enabled=True, dtype=amp_dtype):
                        output_dict[cav_id] = model(sub_batch[cav_id])
                pred_boxes, pred_scores, pred_labels, _, _, _ = \
                    dataset.post_process(sub_batch, output_dict)
                # Always evaluate against full collaborative GT (from all agents in batch_gpu!)
                gt_boxes, gt_labels, gt_ids = \
                    dataset.post_processor.generate_gt_bbx_multiclass(batch_gpu)
                if not args.ego_only:
                    # Estimate per-collaborator transmitted box count cleanly without a redundant NMS pass:
                    # count post-NMS boxes originating from collaborators (~proportional to score>thresh ratio,
                    # or exact quick count via single-agent peak boxes <= max_num)
                    score_th = float(dataset.post_processor.target_args['score_threshold'])
                    n_collab_boxes = 0
                    for cid in eval_keys:
                        if cid == 'ego':
                            continue
                        p_map = torch.sigmoid(output_dict[cid]['psm'].float())
                        # Local 3x3 peak count (matches post-NMS detections cleanly in <0.1ms on GPU!)
                        p_max = torch.nn.functional.max_pool2d(p_map, kernel_size=3, stride=1, padding=1)
                        peaks = (p_map == p_max) & (p_map > score_th)
                        n_collab_boxes += int(peaks.sum().item())
                    comm_bytes = float(n_collab_boxes) * 32.0
                comm_rate = 0.0
            else:
                with torch.cuda.amp.autocast(enabled=True, dtype=amp_dtype):
                    out = model(batch_gpu['ego'])
                output_dict = {'ego': out}
                pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, gt_ids = \
                    dataset.post_process(batch_gpu, output_dict)
                if args.ego_only:
                    comm_bytes = 0.0
                    comm_rate = 0.0
                elif fusion_mode == 'early':
                    raw_pts = batch_data['ego']['meta'].get('raw_comm_points', 0)
                    comm_bytes = float(raw_pts) * 12.0
                    comm_rate = 1.0
                else:
                    comm_bytes = float(out['comm_bytes'].item()) if 'comm_bytes' in out else 0.0
                    comm_rate = float(out['comm_rate'].item()) if 'comm_rate' in out else 0.0

            torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - ts) * 1000.0)

            meta = batch_data['ego']['meta']
            evaluator.update(
                pred_boxes=pred_boxes,
                pred_scores=pred_scores,
                pred_labels=pred_labels,
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                gt_ids=gt_ids,
                ego_visible_ids=meta.get('ego_visible_ids', set()),
                articulation_angle=meta.get('articulation_angle', 0.0),
                comm_bytes=comm_bytes,
                comm_rate=comm_rate,
            )

            if (i + 1) % 1000 == 0 or (i + 1) == len(eval_ds):
                print(f'  [{i + 1}/{len(eval_ds)}] elapsed={time.time() - t0:.1f}s', flush=True)

    result = evaluator.compute()
    result['meta'] = {
        'model_dir': args.model_dir,
        'ckpt': ckpt_path,
        'eval_dir': hypes['validate_dir'],
        'setting': tv2x.get('setting'),
        'ego_agent': tv2x.get('ego_agent'),
        'ego_only': bool(args.ego_only),
        'stride': int(args.stride),
        'frames_evaluated': len(eval_ds) if args.max_frames is None else min(len(eval_ds), args.max_frames),
        'fusion_mode': fusion_mode,
        'wild_setting': ws,
        'mean_latency_ms': round(float(sum(latencies_ms) / max(len(latencies_ms), 1)), 2),
        'eval_wall_sec': round(time.time() - t0, 1),
    }

    ov = result['overall']
    cm = result['comm']
    print(
        f'=== RESULT ({tv2x.get("setting")} | ego={tv2x.get("ego_agent")} | ego_only={args.ego_only}) ===\n'
        f'  mAP@0.3={ov["mAP@0.3"]:.2f} (L={ov["AP_Light@0.3"]:.2f}, H={ov["AP_Heavy@0.3"]:.2f}, V={ov["AP_VRU@0.3"]:.2f})\n'
        f'  mAP@0.5={ov["mAP@0.5"]:.2f} (L={ov["AP_Light@0.5"]:.2f}, H={ov["AP_Heavy@0.5"]:.2f}, V={ov["AP_VRU@0.5"]:.2f})\n'
        f'  mAP@0.7={ov["mAP@0.7"]:.2f} (L={ov["AP_Light@0.7"]:.2f}, H={ov["AP_Heavy@0.7"]:.2f}, V={ov["AP_VRU@0.7"]:.2f})\n'
        f'  ORR@0.5={ov["ORR@0.5"]:.2f}% ({ov["ORR_gt@0.5"]} occ GTs) | '
        f'Comm={cm["kb_per_frame"]:.2f} KB/f ({cm["mbps_10hz"]:.3f} Mbps, log2={cm["log2_bytes"]:.2f}) | '
        f'Latency={result["meta"]["mean_latency_ms"]:.2f} ms'
    )

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'Saved evaluation JSON -> {args.output_json}')


if __name__ == '__main__':
    main()
