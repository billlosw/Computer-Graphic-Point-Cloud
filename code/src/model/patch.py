from math import ceil

import jittor as jt
import numpy as np


def farthest_point_sampling(pcls, num_pnts):
    """
    pcls: (B, N, 3)
    return:
        sampled: (B, num_pnts, 3)
        indices: (B, num_pnts)
    """
    B, N, _ = pcls.shape
    sampled = []
    indices = []
    for b in range(B):
        pts = pcls[b]  # (N, 3)
        selected = []
        dist = jt.ones((N,)) * 1e10
        farthest = 0
        for i in range(num_pnts):
            selected.append(farthest)
            centroid = pts[farthest]  # (3,)
            d = ((pts - centroid) ** 2).sum(dim=1)
            dist = jt.minimum(dist, d)
            farthest, _ = jt.argmax(dist, dim=-1)
            farthest = farthest.item()
        idx = jt.array(selected).int32()
        sampled.append(pts[idx][None, ...])
        indices.append(idx[None, ...])
    sampled = jt.concat(sampled, dim=0)
    indices = jt.concat(indices, dim=0)
    return sampled, indices

def knn_points(x, y, k):
    """
    x: (B, P, 3)
    y: (B, N, 3)
    return:
        dist: (B, P, k)
        idx:  (B, P, k)
        nn:   (B, P, k, 3)
    """
    dist = ((x.unsqueeze(2) - y.unsqueeze(1)) ** 2).sum(-1)
    dist_k, idx = jt.topk(dist, k=k, dim=-1, largest=False)
    B = x.shape[0]
    nn = []
    for b in range(B):
        nn.append(y[b][idx[b]])
    nn = jt.stack(nn, dim=0)
    return dist_k, idx, nn


def merge_patches(points, patches, indices, distances):
    """Closest normalized seed wins, breaking ties in original patch order."""
    result = points.copy()
    best = np.full(len(points), np.inf)
    for patch, ids, dist in zip(patches, indices, distances):
        take = dist < best[ids]
        best[ids[take]] = dist[take]
        result[ids[take]] = patch[take]
    missing = np.isinf(best).sum()
    if missing:
        print(f'Uncovered points: {missing}')
    return result


def patch_based_denoise(model, pcl_noisy, patch_size=1000, seed_k=6,
                        seed_k_alpha=1, patch_batch_size=None):
    n = pcl_noisy.shape[0]
    patch_size = min(patch_size, n)
    count = min(n, int(seed_k * n / patch_size))
    batch = patch_batch_size or ceil(n / (seed_k_alpha * patch_size))
    cloud = pcl_noisy.unsqueeze(0)
    seeds, _ = farthest_point_sampling(cloud, count)
    distances, indices, patches = knn_points(seeds, cloud, patch_size)
    centers = seeds[0].unsqueeze(1)
    local = patches[0] - centers
    distances = distances[0] / (distances[0, :, -1:] + 1e-8)
    outputs = []
    for start in range(0, count, batch):
        stop = start + batch
        denoised, _ = model.denoise_langevin_dynamics(local[start:stop])
        outputs.append((denoised + centers[start:stop]).numpy())
    return jt.array(merge_patches(pcl_noisy.numpy(), np.concatenate(outputs),
                                  indices[0].numpy(), distances.numpy()))
