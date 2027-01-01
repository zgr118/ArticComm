# ArticComm: Articulation-Aware, Communication-Efficient Cooperative 3D Perception for Autonomous Heavy Trucks

<p align="center">
  <img src="https://img.shields.io/badge/Venue-IEEE%20IoTJ%20(Submitted)-00629B?style=flat-square" alt="Venue"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Benchmarks-TruckV2X%20%7C%20DAIR--V2X-2ea44f?style=flat-square" alt="Benchmarks"/>
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="License"/>
</p>

Official PyTorch implementation of **ArticComm**, an articulation-aware and communication-efficient cooperative 3D perception framework for autonomous heavy trucks in heterogeneous Internet of Vehicles (IoV) networks, built on [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD).

<p align="center">
  <img src="assets/fig2_architecture.png" width="98%" alt="ArticComm Overall Architecture"/>
</p>

---

## Overview & Modules

- **Dataset Pipeline (`TRUCKV2XBaseDataset` & `DAIRV2XIntermediateDataset`)**: Full support for TruckV2X multi-LiDAR 6-DoF fusion, Setting A (`Truck/CAV/RSU`), Setting B (`Tractor/Trailer/CAV/RSU`), Setting B-2 (`Tractor+Trailer`), RSU `lidar0_pose` elevation fix in hilly scenes (`Town15_1`, `Town15_0`, `Town3_3`), case-insensitive 3-class mapping (`Light / Heavy / VRU`), strict 3D OBB point-count visibility filtering (`VRU >= 5`, `Vehicle >= 15`), offline visibility caching, own-body masking, and instantaneous articulation kinematics ($\theta, \dot{\theta}$).
- **AOS-Comm (`opencood/models/sub_modules/aos_comm.py`)**: Sub-millisecond ($<0.5\text{ ms}$) GPU vectorized polar ray-casting over the rotated $14.25 \times 2.71\text{ m}$ semi-trailer footprint, VRU-weighted confidence (`w_VRU=3.0`), dynamic per-collaborator occlusion-recovery utility budgeting, channel bottlenecking (`128 -> 48/32`), and STE INT8 sparse coding (**19.2×–76.5× bandwidth reduction**).
- **AD-STA (`opencood/models/sub_modules/ad_sta.py`)**: Kinematic and articulation-rate coarse pose extrapolation followed by zero-initialized deformable residual grid sampling trained with a zero-inference-overhead self-supervised Oracle consistency loss.
- **HDA-MSF (`opencood/models/fuse_modules/hda_msf.py`)**: Ground-aligned dual-scale PointPillars (`stride=2` for VRUs, `stride=4` for heavy vehicles), pre-masked 10-D Agent-Specific FiLM Adapter (ASDA), and dual-scale reliability-gated cross-attention.
- **3GPP TR 37.885 Truck-NLoS Channel Simulator (`opencood/tools/iov_channel_sim.py`)**: Exact 3D-OBB heavy-truck blockage ray-casting and end-to-end C-V2X PC5 latency evaluation (`ArticComm-Lite` attains **79.6 ms < 100 ms** under 10 MHz Truck-NLoS channels).

<p align="center">
  <img src="assets/fig3_aos_comm.png" width="96%" alt="AOS-Comm Module Architecture"/>
</p>

---

## Main Benchmark Results

### TruckV2X Setting A (Full 6,017 Test Frames)

| Method | Truck mAP@.5 / .7 / VRU | CAV mAP@.5 / .7 / VRU | RSU mAP@.5 / .7 / VRU | Comm (KB/f) | 10 MHz NLoS E2E |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ego-only | 59.00 / 37.36 / 48.67 | 34.56 / 20.75 / 28.79 | 33.49 / 20.85 / 26.81 | 0.0 | — |
| Late Fusion | 68.48 / 44.34 / 59.01 | 61.55 / 37.92 / 57.68 | 61.83 / 38.40 / 57.05 | 3.1 | — |
| Early Fusion | 70.77 / 47.85 / 60.01 | 73.44 / 47.77 / 57.00 | 69.51 / 44.09 / 51.88 | 3,095.1 | — |
| V2VNet (ECCV 2020) | 68.64 / 47.78 / 50.16 | 67.80 / 47.49 / 40.13 | 66.99 / 47.59 / 39.55 | 12,734.9 | 1,805.8 ms |
| AttFuse (2022) | 64.33 / 43.39 / 49.16 | 51.51 / 28.46 / 26.60 | 50.74 / 28.97 / 24.71 | 22,285.8 | 3,088.6 ms |
| V2X-ViT (ECCV 2022) | 69.41 / 50.00 / 52.60 | 68.04 / 45.26 / 41.85 | 67.89 / 46.36 / 43.16 | 12,734.9 | 1,837.4 ms |
| Where2comm (2022, `r=0.10`) | 62.32 / 46.05 / 48.73 | 42.11 / 27.65 / 29.57 | 46.88 / 32.04 / 28.53 | 1,276.6 | 220.4 ms |
| CoAlign (ICRA 2023) | 74.76 / 55.95 / 59.87 | 74.74 / 57.02 / 53.28 | 74.20 / 57.24 / 53.77 | 3,183.8 | 472.7 ms |
| CoSDH (CVPR 2025, `r=0.20`, 24ep) | 62.60 / 42.57 / 51.90 | 42.39 / 26.26 / 32.81 | 46.66 / 28.30 / 33.98 | 323.0 | 88.6 ms |
| CoLC (CVPR 2026, `r=0.15`, 24ep) | 67.43 / 48.79 / 54.31 | 59.16 / 42.07 / 37.43 | 59.39 / 43.25 / 36.81 | 597.1 | 92.5 ms |
| **ArticComm-Lite (`r=0.05`, INT8)** | **76.89 / 57.56 / 65.62** | **75.11 / 55.91 / 57.17** | **76.70 / 58.68 / 61.47** | **291.3** | **79.6 ms (10 Hz)** |
| **ArticComm-Full (`r=0.20`, INT8)** | **77.36 / 57.94 / 66.14** | **76.43 / 57.78 / 58.19** | **77.95 / 60.26 / 62.34** | **1,163.3** | 199.5 ms |

### Bandwidth–Accuracy Pareto & Qualitative Visualizations

<p align="center">
  <img src="assets/fig_pareto_setting_a.png" width="96%" alt="Pareto Curves"/>
</p>
<p align="center">
  <img src="assets/fig9_qualitative.png" width="96%" alt="Qualitative Blind-Zone Recovery (Town7_2 & Town10_2)"/>
</p>

<details>
<summary><b>Additional Qualitative Test Scenes (Town1_3 Roundabout Turn &amp; Town2_5 Straight Heavy-Truck Occlusion)</b></summary>
<p align="center">
  <img src="assets/scene2_roundabout_turn_Town1_3_idx2225.png" width="96%" alt="Town1_3 Roundabout Turn"/>
</p>
<p align="center">
  <img src="assets/scene4_straight_truck_occ_Town2_5_idx3450.png" width="96%" alt="Town2_5 Straight Truck Occlusion"/>
</p>
</details>

---

## Installation

```bash
conda create -n articcomm python=3.8 -y
conda activate articcomm

# Install PyTorch (CUDA 11.8 tested on NVIDIA RTX 3090)
pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install dependencies & build Cython rotated-IoU extension
pip install -r requirements.txt
python setup.py develop
python opencood/utils/setup.py build_ext --inplace
```

---

## Dataset Preparation

See [docs/DATASET_PREPARATION.md](docs/DATASET_PREPARATION.md) for full details on downloading and organizing **TruckV2X** (`./data/TruckV2X`) and **DAIR-V2X-C** (`./data/DAIR-V2X`).

To precompute the optional bit-exact 3D OBB visibility cache (accelerates TruckV2X training ~5×):
```bash
python opencood/tools/build_truckv2x_visibility_cache.py \
    --data_root ./data/TruckV2X \
    --out_dir ./data/TruckV2X/cache
```

---

## Training & Evaluation

### 1. Train ArticComm on TruckV2X (Setting A / Setting B)
```bash
# Setting A (3-agent: Truck / CAV / RSU)
python opencood/tools/train_truckv2x.py \
    --hypes_yaml opencood/hypes_yaml/truckv2x/p2_articcomm_setting_a.yaml \
    --save_dir ./checkpoints/articcomm_setting_a \
    --num_workers 8 --eval_freq 2

# Setting B (4-agent: Tractor / Trailer / CAV / RSU)
python opencood/tools/train_truckv2x.py \
    --hypes_yaml opencood/hypes_yaml/truckv2x/p2_articcomm_setting_b.yaml \
    --save_dir ./checkpoints/articcomm_setting_b \
    --num_workers 8 --eval_freq 2
```

Or run the bundled helper script:
```bash
bash scripts/run_train_truckv2x.sh
```

### 2. Evaluate Across Viewpoints, Bandwidths, and IoV Stress Regimes
```bash
# ArticComm-Full (r=0.20, INT8) on Truck-ego
python opencood/tools/eval_truckv2x.py \
    --model_dir ./checkpoints/articcomm_setting_a \
    --eval_dir ./data/TruckV2X/test \
    --setting setting_a --ego_agent truck \
    --comm_ratio 0.20 --quant_bits 8

# ArticComm-Lite (r=0.05, INT8) — 10 Hz real-time under 10 MHz Truck-NLoS
python opencood/tools/eval_truckv2x.py \
    --model_dir ./checkpoints/articcomm_setting_a \
    --eval_dir ./data/TruckV2X/test \
    --setting setting_a --ego_agent roadside \
    --comm_ratio 0.05 --quant_bits 8

# IoV Robustness Stress Test (Pose/Articulation Noise + 200 ms Delay + 20% Packet Drop)
python opencood/tools/eval_truckv2x.py \
    --model_dir ./checkpoints/articcomm_setting_a \
    --eval_dir ./data/TruckV2X/test \
    --setting setting_a --ego_agent truck \
    --comm_ratio 0.20 --quant_bits 8 \
    --xyz_std 0.4 --ryp_std 1.0 --artic_yaw_std 1.0 \
    --async_overhead 200 --packet_drop_prob 0.2
```

### 3. Cross-Dataset Evaluation on DAIR-V2X-C
```bash
bash scripts/run_dairv2x.sh
```

### 4. Baseline & Module Ablation Configs
All baseline configs (`p1_late_setting_a.yaml` [also used with `--ego_only`], `p1_early_setting_a.yaml`, `p1_v2vnet_setting_a.yaml`, `p1_attfuse_setting_a.yaml`, `p1_v2xvit_setting_a.yaml`, `p1_where2comm_setting_a.yaml`, `p1_coalign_setting_a.yaml`, `p1_cosdh_setting_a_24ep.yaml`, `p1_colc_setting_a_24ep.yaml`, `p1_attfuse_setting_b.yaml`, `p1_where2comm_setting_b.yaml`) and progressive ablation YAML files (`p4_ablation_m1.yaml`, `p4_ablation_m2.yaml`, `p4_ablation_m3.yaml`, `p4_ablation_m4_nogeom.yaml`) are provided under `opencood/hypes_yaml/truckv2x/`.

---

## Citation

If you find **ArticComm** or our TruckV2X OpenCOOD toolkit useful in your research, please cite:

```bibtex
@article{zhang2026articcomm,
  title={ArticComm: Articulation-Aware, Communication-Efficient Cooperative 3D Perception for Autonomous Heavy Trucks},
  author={Zhang, Guirong and Cai, Yingfeng and Wang, Hai and Liu, Ze and Liu, Qingchao and Luo, Tong and Shi, Xuanyu and Chen, Long},
  journal={IEEE Internet of Things Journal},
  year={2026}
}
```

## Acknowledgements

This codebase is built on [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) and evaluated on [TruckV2X](https://huggingface.co/datasets/XieTenghu1/TruckV2X) (T. Xie *et al.*, *IEEE Robot. Autom. Lett.*, vol. 10, no. 9, pp. 9312–9319, 2025) and [DAIR-V2X](https://thudair.baai.ac.cn/index).
