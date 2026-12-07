"""Tests de structure indépendants des bibliothèques lourdes du projet."""
from __future__ import annotations
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class Phase28ArchitectureTests(unittest.TestCase):
    def test_unique_dashboard_and_packages(self):
        self.assertTrue((ROOT / "dashboard.py").is_file())
        self.assertTrue((ROOT / "cafevision" / "__init__.py").is_file())
        self.assertTrue((ROOT / "cafevision_dataset_studio" / "core.py").is_file())
        self.assertEqual([p.name for p in ROOT.iterdir() if p.is_dir() and p.name.casefold() == "cafevision_dataset_studio"], ["cafevision_dataset_studio"])

    def test_dashboard_imports_studio_without_parent_path_hack(self):
        code = (ROOT / "dashboard.py").read_text(encoding="utf-8")
        self.assertNotIn("CafeVision_Dataset_Studio", code)
        self.assertNotIn("sys.path.insert", code)
        self.assertIn("from dataset_studio_app import render_dataset_studio", code)

    def test_single_page_config_in_dashboard(self):
        tree = ast.parse((ROOT / "dashboard.py").read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "set_page_config"]
        self.assertEqual(len(calls), 1)
        studio = ast.parse((ROOT / "dataset_studio_app.py").read_text(encoding="utf-8"))
        direct = [n for n in studio.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                  and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "set_page_config"]
        self.assertEqual(direct, [])

    def test_source_separation_and_standard_tests(self):
        for name in ("test_poc.py", "test_model_benchmark.py", "test_studio.py",
                     "test_phase27_regressions.py", "test_dataset_studio_integration.py"):
            self.assertTrue((ROOT / "tests" / name).exists(), name)

if __name__ == "__main__":
    unittest.main()
