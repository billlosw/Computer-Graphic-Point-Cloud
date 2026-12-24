"""Precompute static mesh normals using the training OBJ loader and transform."""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import yaml
from tqdm import tqdm

from src.data.datapath import ObjLazyAsset
from src.data.normal_cache import cached_normals


def prepare(key, angle, root):
    path = Path('dataset_train') / key / 'models/model_normalized.obj'
    asset = ObjLazyAsset(str(path)).load()
    cached_normals(asset.vertices, asset.faces, angle, root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--transform', type=Path, default=Path('configs/transform/vm_gaussian.yaml'))
    args = parser.parse_args()
    augments = yaml.safe_load(args.transform.read_text())['train_transform']['augments']
    sample = next(a for a in augments if a['__target__'] == 'sample')
    worker = partial(prepare, angle=sample['normal_angle'], root=sample['normal_cache'])
    keys = Path('datalist/train.txt').read_text().splitlines()
    with Pool(args.workers) as pool:
        for _ in tqdm(pool.imap_unordered(worker, keys, chunksize=4), total=len(keys)):
            pass
