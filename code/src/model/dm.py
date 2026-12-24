import jittor as jt
from jittor import nn

from .cvm import CoupledVelocityModule
from .feature import FeatureExtraction
from .geometry import geometry_loss
from .spec import ModelSpec
from .vm import VelocityModule


def distance_loss(distance, t, error, normal, valid, ratio, endpoint_weight, distance_weight=1.):
    regression = ((distance - (1 - t)) ** 2).mean()
    return distance_weight * regression + endpoint_weight * geometry_loss(error, normal, valid, ratio)


class DistanceModule(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg['feat_embedding_dim']
        # Keep absolute patch scale in unit-sphere coordinates.
        self.encoder = FeatureExtraction(k=cfg['frame_knn'], input_dim=3, embedding_dim=width)
        self.head = nn.Sequential(nn.Linear(2 * width, cfg['decoder_hidden_dim']),
                                  nn.ReLU(), nn.Linear(cfg['decoder_hidden_dim'], 1), nn.Sigmoid())

    def execute(self, points):
        features = self.encoder(points)
        pooled = jt.concat([features.mean(dim=1), features.max(dim=1)], dim=1)
        return self.head(pooled).reshape(-1, 1, 1)


class DistanceCoupledModule(VelocityModule):
    def __init__(self, model_config, transform_config):
        ModelSpec.__init__(self, model_config, transform_config)
        self.cvm = CoupledVelocityModule(model_config, transform_config)
        if model_config.get('cvm_checkpoint'):
            self.cvm.load(model_config['cvm_checkpoint'])
        self.cvm.eval()
        self.dm = DistanceModule(model_config)

    def optimizer_parameters(self):
        return self.dm.parameters()

    def train(self):
        super().train()
        self.cvm.eval()
        return self

    def training_step(self, batch):
        size = batch['pc_mix'].shape[-2]
        points = batch['pc_mix'].reshape(-1, size, 3)
        distance = self.dm(points)
        # Frozen fields still propagate derivatives to the predicted distance.
        end = self.cvm.endpoint(points, distance)
        error = end - batch['pc_clean'].reshape(-1, size, 3)
        cfg = self.model_config
        loss = distance_loss(distance, batch['t'].reshape(-1, 1, 1), error,
                             batch['normal'].reshape(-1, size, 3),
                             batch['normal_valid'].reshape(-1, size, 1),
                             cfg['endpoint_ratio'], cfg['endpoint_weight'])
        return {'loss': loss}

    @jt.no_grad()
    def denoise_langevin_dynamics(self, pcl_noisy, num_steps=4):
        distance = self.dm(pcl_noisy)
        return self.cvm.endpoint(pcl_noisy, distance, num_steps), distance
