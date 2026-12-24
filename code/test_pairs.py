import unittest
import numpy as np
from src.data.asset import Asset
from src.data.utils import mesh_normals
from src.data.augment import AugmentAddNoise, AugmentPatch


class PairTest(unittest.TestCase):
    def test_fold(self):
        vertices = np.eye(4, 3)
        faces = np.array([[3, 0, 1], [3, 2, 0], [1, 1, 1]])
        n, f = mesh_normals(vertices, faces, 45)
        np.testing.assert_equal(n[[0, 3]], 0)
        np.testing.assert_equal(f[2], 0)
        np.testing.assert_equal(f[0], [0, 0, 1])
        n, _ = mesh_normals(vertices, faces, 95)
        np.testing.assert_allclose(n[0], [0, 2**-.5, 2**-.5])

    def test_pair(self):
        for distribution in ('gaussian', 'laplace'):
            np.random.seed(123)
            asset = Asset(sampled_vertices=np.zeros((50000, 3)))
            AugmentAddNoise(.02, .02, distribution).apply(asset)
            self.assertAlmostEqual(asset.sampled_vertices_noisy.std(), .02, delta=.0002)
            AugmentPatch(1000, 1, False, shared_time=True).apply(asset)
            m = asset.meta
            self.assertEqual(m['t'].shape, (1, 1, 1))
            np.testing.assert_allclose(m['pc_mix'], m['pc_clean'] * m['t'] +
                                       (1 - m['t']) * m['pc_noisy'], atol=1e-7)

    def test_normal_transform(self):
        asset = Asset(sampled_vertices=np.zeros((1, 3)),
                      sampled_vertices_noisy=np.array([[1., -1., 0.]]),
                      sampled_normals=np.array([[1., 1., 0.]]) / np.sqrt(2))
        matrix = np.array([[0., -3., 0., 1.], [2., 0., 0., 3.],
                           [0., 0., 1., 0.], [0., 0., 0., 1.]])
        asset.transform(matrix, sync_samples=True)
        delta = asset.sampled_vertices_noisy - asset.sampled_vertices
        np.testing.assert_allclose(delta, [[3., 2., 0.]])
        self.assertAlmostEqual(float((delta * asset.sampled_normals).sum()), 0.)
        self.assertAlmostEqual(np.linalg.norm(asset.sampled_normals), 1.)

    def test_shared_endpoints(self):
        from unittest.mock import patch
        points = np.arange(12, dtype=float).reshape(4, 3)
        for t in (0., .5, 1.):
            asset = Asset(sampled_vertices=points, sampled_vertices_noisy=points + 1,
                          sampled_normals=np.eye(4, 3))
            with patch('numpy.random.rand', return_value=np.full((1, 1, 1), t)):
                AugmentPatch(4, 1, False, shared_time=True).apply(asset)
            m = asset.meta
            np.testing.assert_allclose(m['pc_mix'] - m['pc_clean'], 1-t, atol=2e-8)
            np.testing.assert_allclose(m['pc_mix'][0, 0], 0, atol=1e-8)
            self.assertEqual(m['normal_valid'].sum(), 3)
