import jittor as jt

from .geometry import geometry_loss
from .solver import integrate
from .spec import ModelSpec
from .vm import VelocityModule


def rollout(points, fields, distance):
    """Two half intervals, two Euler steps per interval. Keep the graph intact."""
    velocities = []
    def advance(start, field):
        def record(x):
            velocity = field(x)
            velocities.append(velocity)
            return velocity
        return integrate(start, [record], distance * .5, 'euler', [.5, .5])

    mid = advance(points, fields[0])
    end = advance(mid, fields[1])
    return end, mid, velocities


class CoupledVelocityModule(VelocityModule):
    def __init__(self, model_config, transform_config):
        # Reuse VM patch processing, with separate parameters per segment.
        ModelSpec.__init__(self, model_config, transform_config)
        self.first = VelocityModule(model_config, transform_config)
        self.second = None if model_config['shared'] else VelocityModule(model_config, transform_config)
        parent = model_config.get('vm_checkpoint')
        if parent:
            self.first.load(parent)
            if self.second is not None:
                self.second.load(parent)

    def fields(self):
        second = self.first if self.second is None else self.second
        return [self.first.velocity, second.velocity]

    def endpoint(self, points, distance, num_steps=4):
        weights = self.model_config.get('step_weights') or [1 / num_steps] * num_steps
        return integrate(points, self.fields(), distance, self.model_config['solver'], weights)

    @jt.no_grad()
    def denoise_langevin_dynamics(self, pcl_noisy, num_steps=4):
        return self.endpoint(pcl_noisy, 1., num_steps), None

    def training_step(self, batch):
        size = batch['pc_mix'].shape[-2]
        points = batch['pc_mix'].reshape(-1, size, 3)
        target = (batch['pc_clean'] - batch['pc_noisy']).reshape(-1, size, 3)
        distance = 1 - batch['t'].reshape(-1, 1, 1)
        _, mid, velocities = rollout(points, self.fields(), distance)
        normal = batch['normal'].reshape(-1, size, 3)
        valid = batch['normal_valid'].reshape(-1, size, 1)
        cfg = self.model_config
        losses = [geometry_loss(v - target, normal, valid, cfg['normal_ratio'],
                                v, cfg['motion_ratio']) for v in velocities]
        expected = points + .5 * distance * target
        handoff = ((mid - expected) ** 2).sum(-1).mean()
        loss = sum(losses) / len(losses) + cfg['handoff_weight'] * handoff
        if cfg.get('log_components', False):
            values = jt.stack(losses + [handoff]).numpy().reshape(-1).tolist()
            print(f'entry_losses={values[:4]} handoff={values[4]}', flush=True)
        return {'loss': loss / cfg['dsm_sigma']}
