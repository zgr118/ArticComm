# Dataset Preparation Guide

## 1. TruckV2X
Download **TruckV2X** from HuggingFace (`XieTenghu1/TruckV2X`) and organize it as:
```text
data/TruckV2X/
├── train/   # 38 scenes (13,243 frames)
├── val/     #  9 scenes (2,839 frames)
├── test/    # 17 scenes (6,017 frames)
└── cache/   # optional visibility cache generated below
```

### Build Bit-Exact Visibility Cache (Recommended)
TruckV2X requires strict per-agent 3D OBB point-count filtering (`VRU >= 5`, `Light/Heavy >= 15`). Precomputing the visibility cache (~29 MB total) guarantees bit-exact parity with on-the-fly filtering while accelerating training ~5×:
```bash
python opencood/tools/build_truckv2x_visibility_cache.py \
    --data_root ./data/TruckV2X \
    --out_dir ./data/TruckV2X/cache
```

### Key Coordinate & Schema Notes Handled Automatically
- **RSU Elevation Fix**: In hilly scenes (`train/Town15_1`, `test/Town15_0`, `test/Town3_3`), raw `roadside['ego_pose'][2]` is fixed at `4.0 m`. `TRUCKV2XBaseDataset` always uses `roadside['lidar0_pose']` as the canonical RSU pose and `ego_pose` for `tractor`/`trailer`/`cav`.
- **Multi-LiDAR Fusion & Pitch Correction**: Dual LiDARs on `tractor` (`+2.5°` pitch) and `trailer` (`+0.4°` pitch) are fused into each agent's level `ego_pose` frame before ground-height normalization (`z_ground = z_local + h_j`).
- **3-Class Mapping**: Case-insensitive mapping (`car, van -> Light`; `truck, bus/Bus -> Heavy`; `pedestrian, bicycle, motorcycle -> VRU`).

## 2. DAIR-V2X-C (Optional Cross-Dataset Generalization)
Organize the cooperative vehicle-infrastructure split under:
```text
data/DAIR-V2X/cooperative-vehicle-infrastructure/
├── cooperative/data_info.json
├── vehicle-side/
└── infrastructure-side/
```
Then run `bash scripts/run_dairv2x.sh`.
