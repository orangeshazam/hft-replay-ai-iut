"""Regression checks for the packaged offline demonstration."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DemoTests(unittest.TestCase):
    def test_demo_is_labeled_and_has_projection_for_all_classes(self):
        manifest = json.loads((ROOT / "data/demo/demo-manifest.json").read_text())
        model = json.loads((ROOT / "artifacts/demo/3s/softmax.json").read_text())
        results = json.loads((ROOT / "artifacts/demo/3s/results.json").read_text())
        self.assertTrue(manifest["synthetic"])
        self.assertEqual(len(model["training_class_moves_bps"]), 3)
        classes = results["test"][results["selected_model"]]["classes"]
        self.assertTrue(all(classes[name]["support"] > 0 for name in ("down", "flat", "up")))


if __name__ == "__main__":
    unittest.main()
