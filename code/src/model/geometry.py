import jittor as jt
import numpy as np


def geometry_loss(error, normal, valid, ratio, motion=None, motion_ratio=0):
    """Mean squared error in unit-sphere coordinates, before DSM scaling.

    Vectors have shape [B,M,3]. Invalid normals [B,M,1] use ordinary MSE.
    """
    squared = (error ** 2).sum(dim=-1)
    if ratio == 1 and motion_ratio == 0:
        return squared.mean()
    if ratio <= 0 or motion_ratio < 0:
        raise ValueError('Invalid geometry weights')
    tangent_weight = 3. / (ratio + 2)
    normal_error = (error * normal).sum(dim=-1) ** 2
    weighted = squared + (ratio - 1) * normal_error
    if motion_ratio:
        projected = (motion * normal).sum(dim=-1, keepdims=True) * normal
        weighted += motion_ratio * ((motion - projected) ** 2).sum(dim=-1)
    return jt.where(valid.squeeze(-1) > 0, weighted * tangent_weight, squared).mean()


def paired_errors(prediction, clean, noisy, normal, normal_valid, radius):
    """Paired [N,3] errors in the GT unit sphere. Preserve input order."""
    if prediction.shape != clean.shape or noisy.shape != clean.shape or normal.shape != clean.shape:
        raise ValueError('Paired geometry requires matching shapes')
    mask = normal_valid.reshape(-1).astype(bool)
    if not mask.any() or radius <= 0 or not np.isfinite(prediction).all():
        raise ValueError('Invalid paired geometry')
    n = normal[mask]
    error = (prediction[mask] - clean[mask]) / radius
    motion = (prediction[mask] - noisy[mask]) / radius
    normal_error = (error * n).sum(-1, keepdims=True) * n
    tangent_motion = motion - (motion * n).sum(-1, keepdims=True) * n
    def energy(vectors):
        return float(np.mean(np.sum(vectors ** 2, axis=-1)))
    return dict(E_n=energy(normal_error), E_t=energy(error - normal_error),
                M_t=energy(tangent_motion), valid_fraction=float(mask.mean()))
