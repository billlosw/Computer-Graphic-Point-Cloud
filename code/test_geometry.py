import unittest
import numpy as np
import jittor as jt
from src.model.geometry import geometry_loss


class GeometryTest(unittest.TestCase):
    def test_components(self):
        error = jt.array([[[3., 4., 2.]]])
        normal = jt.array([[[0., 0., 1.]]])
        valid = jt.ones((1, 1, 1))
        mse = geometry_loss(error, normal, valid, 1)
        self.assertAlmostEqual(mse.item(), 29)
        np.testing.assert_allclose(jt.grad(mse, error).numpy(), 2 * error.numpy())
        for n in [normal, -normal]:
            self.assertAlmostEqual(geometry_loss(error, n, valid, 4).item(), 20.5)
            self.assertAlmostEqual(geometry_loss(error, n, valid, 4, error, .25).item(), 23.625)
            self.assertAlmostEqual(geometry_loss(error, n, valid * 0, 4, error, .25).item(), 29)
