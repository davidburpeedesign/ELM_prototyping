"""Exports: STL mesh of the voxel gel, lattice graph JSON, run summary."""
from __future__ import annotations

import io
import struct

import numpy as np
from scipy import ndimage
from skimage import measure


def gel_to_stl(gel: np.ndarray, voxel_um: float, smooth: float = 0.6) -> bytes:
    vol = ndimage.gaussian_filter(np.pad(gel.astype(np.float32), 2), smooth)
    verts, faces, _, _ = measure.marching_cubes(vol, 0.5, spacing=(voxel_um / 1000,) * 3)
    verts -= 2 * voxel_um / 1000
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    buf = io.BytesIO()
    buf.write(b"ELM lattice prototype, units mm".ljust(80, b" "))
    buf.write(struct.pack("<I", len(faces)))
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    buf.write(rec.tobytes())
    return buf.getvalue()
