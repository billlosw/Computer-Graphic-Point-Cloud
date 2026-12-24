from typing import List, Dict, Optional
from pathlib import Path
import json
import jittor as jt

import numpy as np
import os

from .spec import DummySystem, DummyWriter
from ..data.asset import Asset, Exporter

class VMWriter(DummyWriter):
    
    def __init__(self, save_dir: str="tmp_predict", save_name: str="predict", output_format: str="npy"):
        super().__init__()
        self.save_dir = save_dir
        self.save_name = save_name
        self.output_format = output_format
    
    def write(self, batch, prediction: List[Dict], dataset_module=None):
        pc_noisy_batch = batch['pc_noisy']
        for i, asset in enumerate(batch['asset']):
            path = asset.path
            assert path is not None, "asset path is None"
            dirname = os.path.join(self.save_dir, os.path.dirname(path))
            os.makedirs(dirname, exist_ok=True)
            denoised = prediction[i]['pc_denoised']
            if isinstance(denoised, np.ndarray):
                denoised_np = denoised
            else:
                denoised_np = denoised.numpy()
            if self.output_format == 'npy':
                np.save(os.path.join(dirname, f"{self.save_name}.npy"), denoised_np.astype(np.float32))
            else:
                Exporter.export_obj(denoised_np, os.path.join(dirname, f"{self.save_name}.obj"))

class VMSystem(DummySystem):
    
    def __init__(
        self,
        dataset_module,
        model,
        loss_config=None,
        optimizer_config=None,
        trainer_config=None,
        writer: Optional[DummyWriter]=None,
        
        ckpt_save_dir: str="experiments",
        ckpt_save_name: str="checkpoint",
    ):
        super().__init__(
            dataset_module=dataset_module,
            model=model,
            loss_config=loss_config,
            optimizer_config=optimizer_config,
            trainer_config=trainer_config,
            writer=writer,
            ckpt_save_dir=ckpt_save_dir,
            ckpt_save_name=ckpt_save_name,
        )
    
    def quick_validate(self, epoch):
        from evaluate import HAS_PCU, evaluate_single
        from ..model.geometry import paired_errors

        if not HAS_PCU:
            raise RuntimeError('Quick validation requires point-cloud-utils')
        base = self.writer.save_dir
        folder = Path(base) / f'epoch_{epoch + 1:03d}'
        self.writer.save_dir = str(folder)
        try:
            with jt.no_grad():
                self.predict()
        finally:
            self.model.set_predict(False)
            self.writer.save_dir = base

        rows = []
        geometry = {}
        for dataset in self.dataset_module.predict_datapath.values():
            for key in dataset.filepaths:
                source = Path(dataset.input_dataset_dir) / key
                prediction = folder / source / f'{self.writer.save_name}.npy'
                mesh = Path('dataset_train') / key / 'models/model_normalized.obj'
                row = evaluate_single((key, str(prediction), str(source / 'clean.npy'),
                                       str(source / 'noisy.npy'), str(mesh)))
                if any(v is None or not np.isfinite(v) for v in row[1:]):
                    raise ValueError(f'Invalid validation metrics for {key}')
                rows.append(row)
                meta = Path('validation/geometry') / key / 'geometry.npz'
                if meta.exists():
                    with np.load(meta) as data:
                        geometry[str(key)] = paired_errors(
                            np.load(prediction), np.load(source / 'clean.npy'),
                            np.load(source / 'noisy.npy'), data['normal'],
                            data['normal_valid'], data['radius'],
                        )
        if not rows or len({r[0] for r in rows}) != len(rows):
            raise ValueError('Empty validation set or duplicate keys')
        score = float(np.mean([(r[3] + r[6]) / 2 for r in rows]))
        metrics = {'epoch': epoch + 1, 'updates': self.updates, 'score': score,
                   'columns': ['key', 'cd', 'cd_noisy', 'cd_score', 'p2s', 'p2s_noisy', 'p2s_score'],
                   'samples': rows, 'geometry': geometry}
        (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2, default=float))
        print(f'quick epoch={epoch + 1} score={score:.4f}', flush=True)
        return score
