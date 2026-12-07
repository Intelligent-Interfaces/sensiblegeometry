"""
SensibleGeometry: Synthetic Sequence Generator & Multivector Encoding Pipeline

Provides synthetic low-pass filtered noise wind-like sequences with injected
transient-pulse (class 1) and sustained-step (class 2) event windows, temporal-
gradient proxy features, and 8D Cl(3,0) multivector encodings.

Note: This generator does NOT load ERA5 reanalysis data, does NOT implement a
physical Dryden atmospheric turbulence spectrum, and its temporal-gradient proxy
features are NOT spatial vorticity or spatial divergence. Event labels denote
synthetic injected windows only, not verified dynamical bifurcations.
"""

import math
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Dict


class SyntheticWindSequenceGenerator:
    """
    Generates discrete-time synthetic 3D velocity-like sequences using an AR(1)
    low-pass filter over i.i.d. Gaussian noise, with injected synthetic event
    windows:
      - label 0: nominal background noise
      - label 1: injected transient half-sine pulse (30% - 45% of sequence)
      - label 2: injected sustained step offset (70% - 100% of sequence)

    Timestamps use exact uniform step spacing: t[k] = k * dt where dt = 1 / sample_rate.
    """

    def __init__(self, sample_rate: float = 200.0, seed: int = 42):
        self.sample_rate = float(sample_rate)
        self.dt = 1.0 / self.sample_rate
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)

    def generate_sequence(
        self,
        duration_sec: float = 10.0,
        base_wind: Tuple[float, float, float] = (5.0, 2.0, 0.5),
    ) -> Dict[str, np.ndarray]:
        num_steps = int(round(duration_sec * self.sample_rate))
        # Exact uniform dt spacing (replaces endpoint-inclusive linspace)
        time_vec = np.arange(num_steps, dtype=np.float64) * self.dt

        u_noise = self.rng.randn(num_steps)
        v_noise = self.rng.randn(num_steps)
        w_noise = self.rng.randn(num_steps)

        alpha = 0.95
        u_turb = np.zeros(num_steps, dtype=np.float64)
        v_turb = np.zeros(num_steps, dtype=np.float64)
        w_turb = np.zeros(num_steps, dtype=np.float64)

        for t in range(1, num_steps):
            u_turb[t] = alpha * u_turb[t - 1] + (1.0 - alpha) * u_noise[t] * 1.5
            v_turb[t] = alpha * v_turb[t - 1] + (1.0 - alpha) * v_noise[t] * 1.2
            w_turb[t] = alpha * w_turb[t - 1] + (1.0 - alpha) * w_noise[t] * 0.8

        # Labels: 0 = nominal, 1 = transient pulse, 2 = sustained step
        labels = np.zeros(num_steps, dtype=np.int64)

        p_start = int(0.30 * num_steps)
        p_end = int(0.45 * num_steps)
        if p_end > p_start:
            gust_pulse = np.sin(np.pi * np.linspace(0.0, 1.0, p_end - p_start)) * 4.0
            u_turb[p_start:p_end] += gust_pulse
            labels[p_start:p_end] = 1

        d_start = int(0.70 * num_steps)
        u_turb[d_start:] += 6.0
        v_turb[d_start:] += 3.5
        labels[d_start:] = 2

        wind_u = base_wind[0] + u_turb
        wind_v = base_wind[1] + v_turb
        wind_w = base_wind[2] + w_turb

        # Temporal-gradient proxy features (not spatial vorticity or spatial divergence)
        du_dt = np.gradient(wind_u, self.dt)
        dv_dt = np.gradient(wind_v, self.dt)
        dw_dt = np.gradient(wind_w, self.dt)

        proxy_xy = du_dt - dv_dt
        proxy_yz = dv_dt - dw_dt
        proxy_zx = dw_dt - du_dt
        proxy_sum = du_dt + dv_dt + dw_dt

        return {
            "time": time_vec,
            "wind": np.stack([wind_u, wind_v, wind_w], axis=-1),
            "temporal_grad_bivector_proxy": np.stack([proxy_xy, proxy_yz, proxy_zx], axis=-1),
            "temporal_grad_sum_proxy": proxy_sum,
            # Legacy keys retained for backwards compatibility with existing callers
            "vorticity": np.stack([proxy_xy, proxy_yz, proxy_zx], axis=-1),
            "divergence": proxy_sum,
            "labels": labels,
        }


# Backwards-compatible alias (synthetic AR(1) generator; does not load ERA5/Dryden data)
ERA5DrydenWindGenerator = SyntheticWindSequenceGenerator


def encode_drone_multivector(
    pos_error: Tuple[float, float, float],
    bivector_proxy: Tuple[float, float, float],
    trivector_proxy: float,
) -> np.ndarray:
    """
    Encodes synthetic state features into an 8D Cl(3,0) multivector:
    [scalar (||pos_error||), e1, e2, e3, e12, e23, e31, e123]
    """
    ex, ey, ez = pos_error
    w_xy, w_yz, w_zx = bivector_proxy
    alt_err = math.sqrt(ex**2 + ey**2 + ez**2)

    return np.array(
        [alt_err, ex, ey, ez, w_xy, w_yz, w_zx, trivector_proxy],
        dtype=np.float32,
    )


def encode_robot_multivector(
    angle_error: float,
    velocity: float,
    accel: float,
) -> np.ndarray:
    """
    Encodes 7-DOF robot joint phase-space into an 8D Cl(3,0) multivector:
    [scalar (torque_mag), e1 (err), e2 (vel), e3 (accel), e12 (err*vel), e23 (vel*accel), e31 (accel*err), e123 (vib)]
    """
    torque_mag = abs(angle_error * 4.0)
    e12 = angle_error * velocity
    e23 = velocity * accel
    e31 = accel * angle_error
    vib = math.sqrt(velocity**2 + accel**2)

    return np.array(
        [torque_mag, angle_error, velocity, accel, e12, e23, e31, vib],
        dtype=np.float32,
    )


class MultivectorControlDataset(Dataset):
    """PyTorch Dataset yielding (state_multivector, target_action, label) tuples."""

    def __init__(self, multivectors: np.ndarray, actions: np.ndarray, labels: np.ndarray):
        self.multivectors = torch.tensor(multivectors, dtype=torch.float32)
        self.actions = torch.tensor(actions, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.multivectors)

    def __getitem__(self, idx):
        return self.multivectors[idx], self.actions[idx], self.labels[idx]


if __name__ == "__main__":
    generator = SyntheticWindSequenceGenerator(sample_rate=200.0, seed=42)
    data = generator.generate_sequence(duration_sec=5.0)
    diffs = np.diff(data["time"])
    assert np.allclose(diffs, generator.dt, atol=1e-12), "Timestamp spacing must match dt"
    mv_sample = encode_drone_multivector((0.1, -0.2, 0.5), (0.05, 0.01, -0.02), 0.001)
    assert len(mv_sample) == 8, "Multivector must have 8 components"
    print(f"Generated {len(data['time'])} synthetic steps (dt={generator.dt}s); self-test PASSED!")
