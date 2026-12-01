"""Bo mo phong tin hieu rung quat - CHI de chay thu pipeline truoc khi co du lieu that.

KHONG dua ket qua tren du lieu mo phong vao bao cao nhu ket qua Phan D.
Mo hinh vat ly don gian (f_r = rpm/60, B canh):
  binh thuong : thanh phan 1x nho, thanh phan tan so canh B*f_r, nhieu trang
  mat can bang: bien do 1x tang manh tren hai truc huong kinh (x, y), lech pha 90 do
  long chan de: nhieu hai bac 1x..6x va ban hai bac 0.5x, tin hieu bi 'cat' (clipping) mot phia
  co xat     : xung moi vong quay kich thich cong huong tan so cao (tat dan), nhieu dai rong
"""
from __future__ import annotations

import numpy as np


def simulate_fan(condition="normal", rpm=1100, fs=200.0, duration=60.0, blades=3,
                 severity=1.0, rng=None):
    rng = np.random.default_rng(rng)
    t = np.arange(0, duration, 1 / fs)
    fr = rpm / 60 * (1 + 0.003 * np.cumsum(rng.standard_normal(t.size)) / np.sqrt(t.size))
    phase = 2 * np.pi * np.cumsum(fr) / fs
    a1 = 0.05
    x = a1 * np.sin(phase) + 0.03 * np.sin(blades * phase + 0.3)
    y = a1 * np.cos(phase) + 0.03 * np.cos(blades * phase + 0.3)
    z = 0.02 * np.sin(blades * phase)
    if condition == "imbalance":
        A = 0.25 * severity
        x += A * np.sin(phase + 0.2)
        y += A * np.cos(phase + 0.2)
    elif condition == "loose":
        for h in range(2, 7):
            x += 0.05 * severity / h * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
            z += 0.06 * severity / h * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
        z += 0.04 * severity * np.sin(0.5 * phase)
        z = np.minimum(z, 0.6 * z.max())
    elif condition == "rub":
        rev_idx = np.where(np.diff(np.floor(phase / (2 * np.pi))) > 0)[0]
        imp = np.zeros_like(t)
        imp[rev_idx] = 1.0
        h = np.exp(-np.arange(int(0.05 * fs)) / (0.01 * fs)) * np.sin(2 * np.pi * 80 * np.arange(int(0.05 * fs)) / fs)
        burst = np.convolve(imp, h)[: t.size] * 0.3 * severity
        x += burst
        y += 0.7 * burst
        x += 0.02 * severity * rng.standard_normal(t.size)
    noise = 0.03
    acc = np.column_stack([x, y, z]) + noise * rng.standard_normal((t.size, 3))
    acc[:, 2] += 9.81  # trong luc
    return t, acc
