import unittest
import jittor as jt
import numpy as np

from src.model.solver import integrate
from src.model.patch import merge_patches, patch_based_denoise


class SolverTest(unittest.TestCase):
    def test_fields(self):
        x = jt.ones((2, 3, 3))
        for method, expected in [('euler', 2), ('heun', 2.5), ('midpoint', 2.5)]:
            result = integrate(x, [lambda p: p], 1, method, [1])
            np.testing.assert_allclose(result.numpy(), expected)
            calls = []
            def field(index):
                def velocity(p):
                    calls.append(index)
                    return jt.ones_like(p) * index
                return velocity
            y = integrate(x, [field(0), field(1)], 1, method, [.5, .5])
            self.assertEqual(calls, [0, 1] if method == 'euler' else [0, 0, 1, 1])
            np.testing.assert_allclose(y.numpy(), 1.5)
        with self.assertRaises(ValueError):
            integrate(x, [field(0), field(1)], 1, 'euler', [.4, .6])

    def test_merge(self):
        points = np.zeros((4, 3), np.float32)
        patches = np.repeat(np.array([[1, 2], [3, 4]])[:, :, None], 3, axis=2)
        out = merge_patches(points, patches, np.array([[0, 1], [1, 2]]), np.array([[0, .2], [.2, 1]]))
        np.testing.assert_equal(out[:, 0], [1, 2, 4, 0])

    def test_tail_and_zero_velocity(self):
        sizes = []
        class Identity:
            def denoise_langevin_dynamics(self, points):
                sizes.append(points.shape[0])
                return points, None

        cloud = np.random.default_rng(123).normal(size=(23, 3)).astype('float32') * 3 + 5
        result = patch_based_denoise(Identity(), jt.array(cloud), patch_size=8,
                                     seed_k=2, patch_batch_size=3)
        self.assertEqual(sizes, [3, 2])
        np.testing.assert_allclose(result.numpy(), cloud, atol=1e-5)
