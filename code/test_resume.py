import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import jittor as jt
import numpy as np

from src.system.spec import DummySystem


class ResumeTest(unittest.TestCase):
    def test_adam_next_update(self):
        with tempfile.TemporaryDirectory() as folder:
            def make_system():
                return DummySystem(
                    dataset_module=SimpleNamespace(train_datapath=None),
                    model=jt.nn.Linear(2, 1),
                    optimizer_config={"__target__": "adam", "lr": 0.001},
                    ckpt_save_dir=folder,
                )

            original = make_system()
            original.optimizer.step(original.model(jt.array([[1., 2.]])).sum())
            original.updates = 1
            original.model.eval()
            original._save_state(0)
            resumed = make_system()
            resumed.resume_from = str(Path(folder) / "training_state.pkl")
            self.assertEqual(resumed._restore_state(), 1)
            self.assertEqual(resumed.optimizer.n_step, 1)
            before = resumed.model.weight.numpy().copy()
            for system in (original, resumed):
                system.model.train()
                system.optimizer.step(system.model(jt.array([[3., -1.]])).sum())
            self.assertFalse(np.array_equal(before, resumed.model.weight.numpy()))
            for expected, actual in zip(original.model.parameters(), resumed.model.parameters()):
                np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-7)
