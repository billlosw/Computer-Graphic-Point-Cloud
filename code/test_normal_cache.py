import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.data.utils import mesh_normals
from src.data.normal_cache import cached_normals


class NormalCacheTest(unittest.TestCase):
    def test_hit_invalidation_and_repair(self):
        vertices = np.eye(4, 3)
        faces = np.array([[3, 0, 1], [3, 2, 0]])
        with tempfile.TemporaryDirectory() as root, patch(
            'src.data.normal_cache.mesh_normals', wraps=mesh_normals
        ) as compute:
            expected = mesh_normals(vertices, faces, 45)
            for _ in range(2):
                actual = cached_normals(vertices, faces, 45, root)
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)
            self.assertEqual(compute.call_count, 1)
            next(Path(root).rglob('*.npz')).write_bytes(b'broken')
            cached_normals(vertices, faces, 45, root)
            cached_normals(vertices, faces, 95, root)
            cached_normals(vertices * 2, faces, 95, root)
            self.assertEqual(compute.call_count, 4)
