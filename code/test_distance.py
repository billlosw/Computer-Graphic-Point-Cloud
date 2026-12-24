import unittest
import jittor as jt
import numpy as np
from src.model.dm import distance_loss


class DistanceTest(unittest.TestCase):
    def test_endpoint_gradient(self):
        t = jt.array([0., .5, 1.]).reshape(3, 1, 1)
        d = jt.array([.2, .4, .8]).reshape(3, 1, 1)
        target = jt.ones((3, 4, 3)) * (1 - t)
        estimate = jt.ones_like(target) * d
        loss = distance_loss(d, t, estimate - target, None, None, 1, 200., 0.)
        grad = jt.grad(loss, d).numpy()
        self.assertTrue(np.isfinite(grad).all())
        np.testing.assert_allclose(grad.reshape(-1), [-320, -40, 320], rtol=1e-5)

    def test_patch_distance(self):
        from src.model.dm import DistanceModule
        model = DistanceModule(dict(feat_embedding_dim=16, frame_knn=3, decoder_hidden_dim=8))
        model.eval()
        d = model(jt.randn((3, 12, 3))).numpy()
        self.assertEqual(d.shape, (3, 1, 1))
        self.assertTrue(((d > 0) & (d < 1)).all())
