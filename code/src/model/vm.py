from .geometry import geometry_loss
from .solver import integrate
from .patch import patch_based_denoise
from typing import Dict, List

import jittor as jt
import numpy as np

from .feature import FeatureExtraction, Decoder
from .spec import ModelSpec

from ..data.asset import Asset

def get_random_indices(n, m):
    assert m < n
    idx = np.random.permutation(n)[:m]
    return jt.array(idx).int32()

class VelocityModule(ModelSpec):
    
    def __init__(self, model_config, transform_config):
        super().__init__(model_config, transform_config)
        
        cfg = self.model_config
        # geometry
        self.frame_knn = cfg['frame_knn']
        self.num_train_points = cfg['num_train_points']
        
        # score-matching
        self.dsm_sigma = cfg['dsm_sigma']
        
        # networks
        self.encoder = FeatureExtraction(
            k=self.frame_knn,
            input_dim=3,
            embedding_dim=cfg['feat_embedding_dim']
        )
        
        self.decoder = Decoder(
            z_dim=self.encoder.embedding_dim,
            dim=3,
            out_dim=3,
            hidden_size=cfg['decoder_hidden_dim'],
        )
    
    def get_supervised_loss(self, pc_noisy, pc_mix, pc_clean, normal=None, normal_valid=None):
        """
        pcl_noisy: (B, N, 3)
        pcl_clean: (B, N, 3)
        """
        B, N_noisy, d = pc_mix.shape
        
        pnt_idx = get_random_indices(N_noisy, self.num_train_points)
        
        # Feature extraction
        feat = self.encoder(pc_mix)  # (B, N, F)
        F_dim = feat.shape[2]
        
        # gather
        feat = feat[:, pnt_idx, :]
        pc_noisy = pc_noisy[:, pnt_idx, :]
        pc_mix = pc_mix[:, pnt_idx, :]
        pc_clean = pc_clean[:, pnt_idx, :]
        
        # target
        grad_dir_t_target = pc_clean - pc_noisy
        
        # decoder
        pred_dir = self.decoder(
            c=feat.reshape(-1, F_dim)
        ).reshape(B, len(pnt_idx), d) # type: ignore
        
        error = pred_dir - grad_dir_t_target
        if 'normal_ratio' not in self.model_config:
            return ((error ** 2.0) / self.dsm_sigma).sum(dim=-1).mean()
        if normal is None or normal_valid is None:
            raise ValueError('Geometry loss needs aligned normals and validity masks')
        loss = geometry_loss(
            error, normal.reshape(B, N_noisy, 3)[:, pnt_idx, :],
            normal_valid.reshape(B, N_noisy, 1)[:, pnt_idx, :],
            self.model_config['normal_ratio'], pred_dir,
            self.model_config.get('motion_ratio', 0),
        )
        return loss / self.dsm_sigma

    def velocity(self, points):
        features = self.encoder(points)
        return self.decoder(c=features.reshape(-1, features.shape[-1])).reshape(points.shape)

    def denoise_langevin_dynamics(self, pcl_noisy, num_steps=4):
        weights = self.model_config.get('step_weights') or [1 / num_steps] * num_steps
        method = self.model_config.get('solver', 'euler')
        with jt.no_grad():
            return integrate(pcl_noisy, [self.velocity], 1., method, weights), None

    def training_step(self, batch: Dict) -> Dict:
        patch_size = batch['pc_noisy'].shape[-2]
        pc_noisy = batch['pc_noisy'].reshape(-1, patch_size, 3)
        pc_mix = batch['pc_mix'].reshape(-1, patch_size, 3)
        pc_clean = batch['pc_clean'].reshape(-1, patch_size, 3)
        loss = self.get_supervised_loss(
            pc_noisy=pc_noisy,
            pc_mix=pc_mix,
            pc_clean=pc_clean,
            normal=batch.get('normal'),
            normal_valid=batch.get('normal_valid'),
        )
        return {"loss": loss}
    
    def execute(self, **kwargs) -> Dict: # type: ignore
        return self.training_step(**kwargs)
    
    @jt.no_grad()
    def predict_step(self, batch: Dict) -> List[Dict]:
        pc_noisy_batch = batch['pc_noisy']
        assert pc_noisy_batch.ndim == 3
        
        num_steps = 1
        res = []
        for i, pc_noisy in enumerate(pc_noisy_batch):
            pc_next = pc_noisy
            normalize = self.transform_config.get('normalize_prediction', False)
            if normalize:
                # 只使用含噪整云的包围盒与半径。局部 patch 平移在此之后执行。
                center = (pc_noisy.max(dim=0) + pc_noisy.min(dim=0)) * 0.5
                centered = pc_noisy - center
                radius = jt.maximum((centered ** 2).sum(dim=-1).max().sqrt(), 1e-12)
                pc_next = centered / radius
            for it in range(num_steps):
                pc_next = patch_based_denoise(
                    model=self,
                    pcl_noisy=pc_next,
                    patch_size=1000,
                    seed_k=6,
                    patch_batch_size=self.model_config.get('patch_batch_size'),
                )
            if normalize:
                pc_next = pc_next * radius + center
            pc_denoised = pc_next.detach().numpy()
            res.append({"pc_denoised": pc_denoised})
        return res
    
    def process_fn(self, batch: List[Asset]) -> List[Dict]:
        res = []
        for b in batch:
            if not self.is_predict():
                assert b.meta is not None
                res.append({
                    **{k: b.meta[k] for k in ('normal', 'normal_valid', 't') if k in b.meta},
                    "pc_noisy": b.meta['pc_noisy'], # (num_patches, patch_size, 3)
                    "pc_clean": b.meta['pc_clean'],
                    "pc_mix": b.meta['pc_mix'],
                })
            else:
                d = {
                    "pc_noisy": b.sampled_vertices_noisy, # (N, 3)
                }
                if b.sampled_vertices is not None:
                    d["pc_clean"] = b.sampled_vertices
                res.append(d)
        return res
