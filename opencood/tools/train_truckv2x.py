# -*- coding: utf-8 -*-
"""
Clean unified training script for TruckV2X on official OpenCOOD.
Supports PointPillar (Single/Late & Early), PointPillarAttFuse, PointPillarWhere2comm,
and Phase 2 ArticComm with AMP, cosine warmup, validation mAP checkpointing, and
strict determinism.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils
from opencood.utils.eval_multiclass import TruckV2XEvaluator


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def to_device_safe(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device_safe(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [to_device_safe(v, device) for v in x]
    return x


def run_validation(model, val_loader, val_dataset, device, fusion_mode, max_frames=None, amp_dtype=torch.bfloat16):
    model.eval()
    evaluator = TruckV2XEvaluator()
    with torch.no_grad():
        for i, batch_data in enumerate(val_loader):
            if max_frames is not None and i >= max_frames:
                break
            batch_gpu = to_device_safe(batch_data, device)

            if fusion_mode == 'late':
                output_dict = {}
                comm_bytes = 0.0
                for cav_id, cav_content in batch_gpu.items():
                    with torch.cuda.amp.autocast(enabled=True, dtype=amp_dtype):
                        out = model(cav_content)
                    output_dict[cav_id] = out
                pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, gt_ids = \
                    val_dataset.post_process(batch_gpu, output_dict)
                # Count collaborator box bytes for late fusion
                if len(batch_gpu) > 1:
                    for cid in batch_gpu:
                        if cid == 'ego':
                            continue
                        pb, _, _ = val_dataset.post_processor.post_process(
                            {cid: batch_gpu[cid]}, {cid: output_dict[cid]}
                        )
                        if pb is not None:
                            comm_bytes += pb.shape[0] * 32.0
                comm_rate = 0.0
            else:
                with torch.cuda.amp.autocast(enabled=True, dtype=amp_dtype):
                    out = model(batch_gpu['ego'])
                output_dict = {'ego': out}
                pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, gt_ids = \
                    val_dataset.post_process(batch_gpu, output_dict)
                if fusion_mode == 'early':
                    raw_pts = batch_data['ego']['meta'].get('raw_comm_points', 0)
                    comm_bytes = float(raw_pts) * 12.0  # XYZ float32
                    comm_rate = 1.0
                else:
                    comm_bytes = float(out['comm_bytes'].item()) if 'comm_bytes' in out else 0.0
                    comm_rate = float(out['comm_rate'].item()) if 'comm_rate' in out else 0.0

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

    model.train()
    return evaluator.compute()


def parse_args():
    parser = argparse.ArgumentParser(description='Train TruckV2X model on official OpenCOOD')
    parser.add_argument('--hypes_yaml', type=str, required=True)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--start_epoch', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--amp', action='store_true', default=True)
    parser.add_argument('--no_amp', dest='amp', action='store_false')
    parser.add_argument('--smoke_test', action='store_true', default=False)
    parser.add_argument('--max_scenes', type=int, default=None)
    parser.add_argument('--epoches', type=int, default=None)
    parser.add_argument('--eval_freq', type=int, default=2)
    parser.add_argument('--val_max_frames', type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    hypes = yaml_utils.load_yaml(args.hypes_yaml)
    if args.smoke_test:
        hypes.setdefault('truckv2x', {})['max_scenes'] = 3
        hypes['train_params']['epoches'] = 2
        if 'lr_scheduler' in hypes and 'epoches' in hypes['lr_scheduler']:
            hypes['lr_scheduler']['epoches'] = 2
            hypes['lr_scheduler']['warmup_epoches'] = 1
        args.eval_freq = 1
        args.val_max_frames = 30
    else:
        if args.max_scenes is not None:
            hypes.setdefault('truckv2x', {})['max_scenes'] = args.max_scenes
        if args.epoches is not None:
            hypes['train_params']['epoches'] = args.epoches
            if 'lr_scheduler' in hypes and 'epoches' in hypes['lr_scheduler']:
                hypes['lr_scheduler']['epoches'] = args.epoches

    save_dir = args.save_dir or train_utils.setup_train(hypes)
    os.makedirs(save_dir, exist_ok=True)
    yaml_utils.save_yaml(hypes, os.path.join(save_dir, 'config.yaml'))

    fusion_method = hypes['fusion']['core_method'].lower()
    if 'late' in fusion_method:
        fusion_mode = 'late'
    elif 'early' in fusion_method:
        fusion_mode = 'early'
    else:
        fusion_mode = 'intermediate'

    print(f'[Train] Config: {args.hypes_yaml} | Mode: {fusion_mode} | Save: {save_dir} | AMP: {args.amp}')
    train_dataset = build_dataset(hypes, visualize=False, train=True)
    val_dataset = build_dataset(hypes, visualize=False, train=False)
    print(f'[Train] Train frames: {len(train_dataset)} | Val frames: {len(val_dataset)}')

    batch_size = int(hypes['train_params']['batch_size'])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        collate_fn=train_dataset.collate_batch_train,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        num_workers=min(4, args.num_workers),
        collate_fn=val_dataset.collate_batch_test,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if (args.amp and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = bool(args.amp and amp_dtype == torch.float16)
    print(f'[Train] Device: {device} | AMP dtype: {amp_dtype} | GradScaler: {use_scaler}')

    model = train_utils.create_model(hypes).to(device)
    criterion = train_utils.create_loss(hypes).to(device)
    optimizer = train_utils.setup_optimizer(hypes, model)
    scheduler = train_utils.setup_lr_schedular(hypes, optimizer, len(train_loader))
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    start_epoch = int(args.start_epoch)
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location='cpu')
        if isinstance(ckpt, dict) and 'model' in ckpt:
            model.load_state_dict(ckpt['model'], strict=False)
            if start_epoch == 0:
                start_epoch = int(ckpt.get('epoch', 0))
        else:
            model.load_state_dict(ckpt, strict=False)
        print(f'[Train] Resumed from {args.resume} (start_epoch={start_epoch})')

    epoches = int(hypes['train_params']['epoches'])
    is_step_sched = (hypes['lr_scheduler']['core_method'] == 'cosineannealwarm')
    best_val_map50 = -1.0
    history = []
    grad_nonzero_checked = False

    for epoch in range(start_epoch, epoches):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        conf_sum = 0.0
        reg_sum = 0.0
        dir_sum = 0.0
        n_steps = 0

        for step, batch_data in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            batch_gpu = to_device_safe(batch_data, device)

            with torch.cuda.amp.autocast(enabled=args.amp, dtype=amp_dtype):
                out_dict = model(batch_gpu['ego'])
                loss = criterion(out_dict, batch_gpu['ego']['label_dict'])

            if not torch.isfinite(loss):
                raise RuntimeError(f'NaN/Inf loss detected at epoch {epoch} step {step}: {loss.item()}')

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()

            if not grad_nonzero_checked:
                assert float(grad_norm) > 0.0 and np.isfinite(float(grad_norm)), \
                    f'Abnormal initial grad_norm: {grad_norm}'
                grad_nonzero_checked = True

            if is_step_sched:
                scheduler.step_update(epoch * len(train_loader) + step)

            loss_sum += float(loss.item())
            conf_sum += float(criterion.loss_dict['conf_loss'].item())
            reg_sum += float(criterion.loss_dict['reg_loss'].item())
            dir_sum += float(criterion.loss_dict.get('dir_loss', torch.tensor(0.0)).item())
            n_steps += 1

            if (step + 1) % max(1, len(train_loader) // 5) == 0 or (step + 1) == len(train_loader):
                lr_now = optimizer.param_groups[0]['lr']
                print(
                    f'[Epoch {epoch + 1}/{epoches}][{step + 1}/{len(train_loader)}] '
                    f'loss={loss_sum / n_steps:.4f} (conf={conf_sum / n_steps:.4f}, '
                    f'reg={reg_sum / n_steps:.4f}, dir={dir_sum / n_steps:.4f}) '
                    f'lr={lr_now:.2e} elapsed={time.time() - t0:.1f}s',
                    flush=True,
                )

        if not is_step_sched:
            scheduler.step()

        # Save latest checkpoint
        torch.save(model.state_dict(), os.path.join(save_dir, 'latest.pth'))
        torch.save(model.state_dict(), os.path.join(save_dir, f'net_epoch{epoch + 1}.pth'))

        ep_rec = {
            'epoch': epoch + 1,
            'train_loss': round(loss_sum / max(n_steps, 1), 4),
            'conf_loss': round(conf_sum / max(n_steps, 1), 4),
            'reg_loss': round(reg_sum / max(n_steps, 1), 4),
            'dir_loss': round(dir_sum / max(n_steps, 1), 4),
            'epoch_sec': round(time.time() - t0, 1),
        }

        if (epoch + 1) % args.eval_freq == 0 or (epoch + 1) == epoches:
            vt0 = time.time()
            val_res = run_validation(
                model, val_loader, val_dataset, device, fusion_mode,
                max_frames=args.val_max_frames, amp_dtype=amp_dtype,
            )
            ov = val_res['overall']
            val_map50 = ov['mAP@0.5']
            ep_rec['val'] = ov
            ep_rec['val_comm'] = val_res['comm']
            print(
                f'  >> [Val Epoch {epoch + 1}] mAP@0.3={ov["mAP@0.3"]:.2f} '
                f'mAP@0.5={val_map50:.2f} (L={ov["AP_Light@0.5"]:.2f} '
                f'H={ov["AP_Heavy@0.5"]:.2f} V={ov["AP_VRU@0.5"]:.2f}) '
                f'mAP@0.7={ov["mAP@0.7"]:.2f} ORR@0.5={ov["ORR@0.5"]:.2f} '
                f'Comm={val_res["comm"]["kb_per_frame"]:.1f}KB '
                f'({time.time() - vt0:.1f}s)',
                flush=True,
            )
            if val_map50 >= best_val_map50:
                best_val_map50 = val_map50
                torch.save(model.state_dict(), os.path.join(save_dir, 'best.pth'))

        history.append(ep_rec)
        with open(os.path.join(save_dir, 'train_history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    print(f'[Train Done] Best Val mAP@0.5 = {best_val_map50:.2f} | Checkpoints in {save_dir}')


if __name__ == '__main__':
    main()
