import unittest
import numpy as np
import jittor as jt

from src.model.cvm import rollout


class CoupledTest(unittest.TestCase):
    def test_handoff(self):
        t = jt.array([0., .5, 1.]).reshape(3, 1, 1)
        initial = jt.ones((3, 4, 3)) * t
        speed = jt.array([1.])
        final, mid, velocities = rollout(initial, [lambda p: jt.ones_like(p) * speed,
                                                   lambda p: jt.ones_like(p)], 1 - t)
        self.assertEqual(len(velocities), 4)
        np.testing.assert_allclose(mid.numpy()[:, 0, 0], [.5, .75, 1])
        np.testing.assert_allclose(final.numpy(), 1)
        self.assertGreater(jt.grad(final.sum(), speed).item(), 0)
