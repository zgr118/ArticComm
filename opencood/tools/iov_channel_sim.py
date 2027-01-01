# -*- coding: utf-8 -*-
"""
Phase 3: 3GPP TR 37.885 C-V2X PC5 Wireless Channel & Heavy-Truck 3D-OBB NLoS
Blockage Simulator + End-to-End Latency Breakdown Calculator.

Implements Section 4 of ArticComm_TruckV2X_IoTJ_Agent_Plan.md:
  - 3D ray-OBB intersection test against Tractor + Trailer bounding boxes
  - 3GPP TR 37.885 LoS path loss:
      PL_LoS(d) = 38.77 + 16.7 * log10(d) + 18.2 * log10(f_c)   (f_c = 5.9 GHz)
  - Truck-NLoS metal body blockage loss:
      PL_NLoS(d) = PL_LoS(d) + delta_PL_truck   (default 12.0 dB, configurable 10-15 dB)
  - C-V2X PC5 link capacity (W in {10, 20} MHz, Pt=23 dBm, N0=-174 dBm/Hz, NF=9 dB,
    eta_max=6 bps/Hz for 64-QAM)
  - Exact link transmission delay T_tx,j = Bits_{j->e} / R_{j,e} and end-to-end delay:
      T_e2e = T_encode + T_compress + max_{j != e} T_tx,j + T_align_fuse + T_decode
"""

import math
import numpy as np


def ray_intersects_obb_3d(p0, p1, box_center, box_half_extents, box_rot_mat):
    """
    Exact slab-method 3D line-segment vs Oriented Bounding Box (OBB) intersection test.

    Parameters
    ----------
    p0, p1 : np.ndarray, shape (3,)
        Segment endpoints (Tx and Rx 3D antenna positions in world coordinates).
    box_center : np.ndarray, shape (3,)
        Center of the 3D OBB in world coordinates.
    box_half_extents : np.ndarray, shape (3,)
        Half-sizes [l/2, w/2, h/2] in the OBB's local frame.
    box_rot_mat : np.ndarray, shape (3, 3)
        Rotation matrix from OBB local frame to world frame (columns = local axes).

    Returns
    -------
    intersects : bool
        True iff the open segment (p0, p1) intersects the OBB interior.
    """
    # Transform segment into OBB local coordinates
    R_inv = box_rot_mat.T
    o = R_inv @ (p0 - box_center)
    d = R_inv @ (p1 - p0)

    # Trim tiny endpoint epsilon so an antenna mounted on the truck itself isn't self-blocked
    t_min = 0.02
    t_max = 0.98

    for axis in range(3):
        h = float(box_half_extents[axis])
        if abs(d[axis]) < 1e-9:
            if o[axis] < -h or o[axis] > h:
                return False
        else:
            inv_d = 1.0 / d[axis]
            t1 = (-h - o[axis]) * inv_d
            t2 = (h - o[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def _rot_from_ryp_deg(roll, yaw, pitch):
    """Matches opencood.utils.transformation_utils.x_to_world rotation matrix."""
    c_y, s_y = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    c_r, s_r = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    c_p, s_p = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array([
        [c_p * c_y, c_y * s_p * s_r - s_y * c_r, -c_y * s_p * c_r - s_y * s_r],
        [s_y * c_p, s_y * s_p * s_r + c_y * c_r, -s_y * s_p * c_r + c_y * s_r],
        [s_p,       -c_p * s_r,                  c_p * c_r],
    ], dtype=np.float64)


class CV2XChannelSimulator:
    """
    3GPP TR 37.885 PC5 C-V2X channel model with explicit heavy-truck 3D OBB blockage.
    """

    def __init__(
        self,
        carrier_freq_ghz=5.9,
        bandwidth_mhz=20.0,
        tx_power_dbm=23.0,
        noise_psd_dbm_hz=-174.0,
        noise_figure_db=9.0,
        truck_nlos_loss_db=12.0,
        max_spectral_eff_bps_hz=6.0,
        shadow_fading_std_los_db=3.0,
        shadow_fading_std_nlos_db=4.0,
        use_shadow_fading=False,
        seed=42,
    ):
        self.fc = float(carrier_freq_ghz)
        self.bw_mhz = float(bandwidth_mhz)
        self.bw_hz = self.bw_mhz * 1e6
        self.pt_dbm = float(tx_power_dbm)
        self.n0_dbm_hz = float(noise_psd_dbm_hz)
        self.nf_db = float(noise_figure_db)
        self.truck_nlos_loss_db = float(truck_nlos_loss_db)
        self.eta_max = float(max_spectral_eff_bps_hz)
        self.sf_los = float(shadow_fading_std_los_db)
        self.sf_nlos = float(shadow_fading_std_nlos_db)
        self.use_shadow_fading = bool(use_shadow_fading)
        self.rng = np.random.default_rng(seed)

    def path_loss_db(self, dist_m, is_truck_nlos=False):
        """3GPP TR 37.885 V2V/V2I LoS path loss + optional Truck-NLoS blockage loss."""
        d = max(float(dist_m), 1.0)
        pl = 38.77 + 16.7 * math.log10(d) + 18.2 * math.log10(self.fc)
        if is_truck_nlos:
            pl += self.truck_nlos_loss_db
        if self.use_shadow_fading:
            std = self.sf_nlos if is_truck_nlos else self.sf_los
            pl += float(self.rng.normal(0.0, std))
        return pl

    def link_capacity_mbps(self, dist_m, is_truck_nlos=False, bandwidth_mhz=None):
        """
        Compute instantaneous C-V2X PC5 link data rate (Mbps) via capped Shannon capacity.
        """
        bw_hz = (float(bandwidth_mhz) * 1e6) if bandwidth_mhz is not None else self.bw_hz
        pl_db = self.path_loss_db(dist_m, is_truck_nlos=is_truck_nlos)
        noise_dbm = self.n0_dbm_hz + 10.0 * math.log10(bw_hz) + self.nf_db
        snr_db = self.pt_dbm - pl_db - noise_dbm
        snr_lin = 10.0 ** (snr_db / 10.0)
        spec_eff = min(math.log2(1.0 + snr_lin), self.eta_max)
        rate_mbps = (bw_hz * spec_eff) / 1e6
        return {
            'dist_m': float(dist_m),
            'is_truck_nlos': bool(is_truck_nlos),
            'path_loss_db': round(pl_db, 3),
            'snr_db': round(snr_db, 3),
            'spectral_eff_bps_hz': round(spec_eff, 4),
            'rate_mbps': round(rate_mbps, 4),
        }

    def check_truck_blockage(self, tx_pos, rx_pos, truck_obbs):
        """
        Check whether link (tx_pos, rx_pos) is blocked by any heavy-truck 3D OBB.
        truck_obbs: list of dicts {'center': (3,), 'extent': (3,), 'angle': (roll, yaw, pitch)}
        """
        p0 = np.asarray(tx_pos[:3], dtype=np.float64)
        p1 = np.asarray(rx_pos[:3], dtype=np.float64)
        for obb in truck_obbs:
            c = np.asarray(obb['center'], dtype=np.float64)
            ext = np.asarray(obb['extent'], dtype=np.float64)
            ang = obb['angle']
            R = _rot_from_ryp_deg(ang[0], ang[1], ang[2])
            if ray_intersects_obb_3d(p0, p1, c, ext, R):
                return True
        return False

    def compute_tx_delay_ms(self, payload_bytes, dist_m, is_truck_nlos=False,
                            bandwidth_mhz=None, num_sharing_links=1):
        """
        Compute transmission delay T_tx (ms) for a payload of `payload_bytes`.
        When `num_sharing_links > 1` (FDMA/TDMA shared C-V2X sidelink pool), each link
        receives an equal share W / num_sharing_links.
        """
        eff_bw = (bandwidth_mhz if bandwidth_mhz is not None else self.bw_mhz) / max(1, int(num_sharing_links))
        info = self.link_capacity_mbps(dist_m, is_truck_nlos=is_truck_nlos, bandwidth_mhz=eff_bw)
        bits = float(payload_bytes) * 8.0
        rate_bps = max(info['rate_mbps'] * 1e6, 1.0)
        tx_ms = (bits / rate_bps) * 1000.0
        info['tx_delay_ms'] = round(tx_ms, 3)
        info['payload_kb'] = round(float(payload_bytes) / 1024.0, 3)
        return info

    def compute_e2e_latency(self, t_encode_ms, t_compress_ms, t_align_fuse_ms, t_decode_ms,
                            link_payloads_bytes, link_dists_m, link_nlos_flags,
                            bandwidth_mhz=20.0):
        """
        Compute end-to-end system latency breakdown (ms) and 10 Hz (<100 ms) compliance:
            T_e2e = T_encode + T_compress + max_{j != e} T_tx,j + T_align_fuse + T_decode
        """
        n_links = len(link_payloads_bytes)
        link_results = []
        max_tx_ms = 0.0
        for b, d, nlos in zip(link_payloads_bytes, link_dists_m, link_nlos_flags):
            r = self.compute_tx_delay_ms(
                b, d, is_truck_nlos=nlos, bandwidth_mhz=bandwidth_mhz, num_sharing_links=max(1, n_links)
            )
            link_results.append(r)
            max_tx_ms = max(max_tx_ms, r['tx_delay_ms'])

        t_e2e = float(t_encode_ms + t_compress_ms + max_tx_ms + t_align_fuse_ms + t_decode_ms)
        return {
            'bandwidth_mhz': float(bandwidth_mhz),
            't_encode_ms': round(float(t_encode_ms), 3),
            't_compress_ms': round(float(t_compress_ms), 3),
            't_tx_max_ms': round(float(max_tx_ms), 3),
            't_align_fuse_ms': round(float(t_align_fuse_ms), 3),
            't_decode_ms': round(float(t_decode_ms), 3),
            't_e2e_ms': round(t_e2e, 3),
            'meets_10hz': bool(t_e2e < 100.0),
            'links': link_results,
        }


if __name__ == '__main__':
    sim = CV2XChannelSimulator()
    for bw in (20.0, 10.0):
        for nlos in (False, True):
            r = sim.compute_tx_delay_ms(payload_bytes=512 * 1024, dist_m=100.0, is_truck_nlos=nlos, bandwidth_mhz=bw)
            tag = 'Truck-NLoS' if nlos else 'LoS       '
            print(f'W={bw:4.0f} MHz | {tag} | d=100m | SNR={r["snr_db"]:6.2f} dB | R={r["rate_mbps"]:6.2f} Mbps | 512KB Tx={r["tx_delay_ms"]:6.2f} ms')
