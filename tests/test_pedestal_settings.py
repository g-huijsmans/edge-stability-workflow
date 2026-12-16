"""Pedestal coordinate configuration without running HELENA or MISHKA."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import edge_mhd as driver


class PedestalSettingsTests(unittest.TestCase):
    def load(self, settings):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "scan_config.json"
            path.write_text(json.dumps(settings))
            return driver.load_config(path)

    def test_s_psi_and_unset_configurations_are_distinct(self):
        scenarios = (
            ({"s_ped_top": 0.95}, 0.95, None),
            ({"psi_ped_top": 0.925}, None, 0.925),
            ({"s_ped_top": None, "psi_ped_top": None}, None, None),
        )
        for settings, expected_s, expected_psi in scenarios:
            with self.subTest(settings=settings):
                config = self.load(settings)
                self.assertEqual(config["s_ped_top"], expected_s)
                self.assertEqual(config["psi_ped_top"], expected_psi)
        sample = json.loads((PROJECT / "scan_config.json").read_text())
        sample.update(s_ped_top=0.95, psi_ped_top=None)
        self.assertEqual(self.load(sample)["s_ped_top"], 0.95)

    def test_invalid_coordinate_values_are_rejected(self):
        for key in ("s_ped_top", "psi_ped_top"):
            for value in (0, 1, -0.1, 1.1, float("nan"), float("inf"),
                          True, False, "0.95", [], {}):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        self.load({key: value})

    def test_simultaneous_coordinates_are_rejected_even_when_consistent(self):
        with self.assertRaisesRegex(ValueError, "only one of psi_ped_top and s_ped_top"):
            self.load({"s_ped_top": 0.95, "psi_ped_top": 0.95 ** 2})

    def test_prepared_coordinate_is_metadata_and_does_not_change_solver_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            hashes = []
            for name, location in (("s", {"s_ped_top": 0.95}),
                                   ("psi", {"psi_ped_top": 0.9025}),
                                   ("unset", {})):
                config = {
                    "n_pressure": 1, "n_current": 1,
                    "helena_template": str(PROJECT / "helena_namelist"),
                    "mishka_template": str(PROJECT / "mishka_namelist"),
                    **location,
                }
                path = parent / (name + ".json")
                path.write_text(json.dumps(config))
                root = parent / name
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(driver.prepare(argparse.Namespace(config=path, root=root)), 0)
                manifest = json.loads((root / "manifest.json").read_text())
                self.assertEqual(manifest["config"]["s_ped_top"], location.get("s_ped_top"))
                self.assertEqual(manifest["config"]["psi_ped_top"], location.get("psi_ped_top"))
                case = manifest["cases"][0]
                hashes.append((case["helena_input_sha256"], case["mishka_input_sha256"]))
                if name == "unset":
                    self.assertIn("--s-ped-top or --psi-ped-top", output.getvalue())
                else:
                    self.assertNotIn("Pedestal top is unset", output.getvalue())
            self.assertEqual(hashes[0], hashes[1])
            self.assertEqual(hashes[0], hashes[2])


if __name__ == "__main__":
    unittest.main()
