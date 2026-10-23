"""Load the shared 122-electrode cap template in the verified array order."""
from pathlib import Path
import numpy as np


def load_coordinates():
    path = Path(__file__).resolve().parent / 'metadata/electrodes.csv'
    table = np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')
    assert np.array_equal(table['array_channel_index'], np.arange(122))
    xyz = np.column_stack([table[key] for key in ('x_mm', 'y_mm', 'z_mm')]).astype(np.float32)
    centered = xyz - xyz.mean(axis=0)
    scale = float(np.sqrt((centered ** 2).sum(axis=1).mean()))
    assert np.isfinite(xyz).all() and scale > 0
    return centered / scale
