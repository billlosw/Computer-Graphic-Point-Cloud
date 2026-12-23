"""Build paired validation clouds from the course validation meshes."""
import argparse
from pathlib import Path

import numpy as np

from evaluate import load_mesh_vf, normalize_to_unit_sphere
from src.data.utils import sample_vertex_groups


def prepare_model(root, key, noise_rng):
    vertices, faces = load_mesh_vf(str(Path('dataset_train', key, 'models/model_normalized.obj')))
    clean, _, _, params = sample_vertex_groups(vertices, faces, 50000)
    clean = clean.astype(np.float32)
    _, center, radius = normalize_to_unit_sphere(clean)
    if not np.isfinite(radius) or radius < 1e-12:
        raise ValueError(f'Invalid validation radius: {key}')

    # Validation samples lie on faces. Preserve their order for paired diagnostics.
    triangles = vertices[faces[params['original_face_index']]]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normal, axis=1, keepdims=True)
    valid = np.isfinite(lengths) & (lengths > 0)
    normal = np.divide(normal, lengths, out=np.zeros_like(normal), where=valid)
    meta = root / 'geometry' / key
    meta.mkdir(parents=True, exist_ok=True)
    np.savez(meta / 'geometry.npz', normal=normal.astype(np.float32), normal_valid=valid,
             center=center, radius=radius)

    for distribution in ('gaussian', 'laplace'):
        if distribution == 'gaussian':
            noise = noise_rng.standard_normal(clean.shape)
        else:
            noise = noise_rng.laplace(scale=1 / np.sqrt(2), size=clean.shape)
        for sigma in (0.005, 0.010, 0.020):
            folder = root / distribution / f'{sigma:.3f}' / key
            folder.mkdir(parents=True, exist_ok=True)
            # Applying the inverse unit-sphere map scales displacement by radius.
            noisy = clean + noise * (sigma * radius)
            np.save(folder / 'clean.npy', clean)
            np.save(folder / 'noisy.npy', noisy.astype(np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    root = Path('validation')
    root.mkdir(exist_ok=True)
    seed_path = root / 'seed.txt'
    if seed_path.exists() and int(seed_path.read_text()) != args.seed:
        raise ValueError('Existing validation data uses a different seed')
    seed_path.write_text(str(args.seed))
    keys = sorted(Path('datalist/validate.txt').read_text().splitlines())
    groups = {}
    for key in keys:
        groups.setdefault(Path(key).parent, []).append(key)
    selection = np.random.default_rng(args.seed)
    quick = []
    for group in groups.values():
        quick.extend(sorted(selection.choice(group, 5, replace=False)))
    np.random.seed(args.seed)  # sample_vertex_groups uses NumPy global state.
    noise_rng = np.random.default_rng(args.seed + 1)
    for key in keys:
        prepare_model(root, key, noise_rng)
    for name, subset in [('full', keys), ('quick', quick), ('smoke', quick[::5])]:
        (root / f'{name}.txt').write_text(''.join(f'{key}\n' for key in subset))


if __name__ == '__main__':
    main()
