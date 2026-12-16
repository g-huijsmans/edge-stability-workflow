"""Configuration checks for HELENA's generated and explicit retry schedules."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import edge_mhd as driver


class RetrySettingsTests(unittest.TestCase):
    def load(self, **settings):
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "scan_config.json"
            config_path.write_text(json.dumps(settings))
            return driver.load_config(config_path)

    def test_generated_schedule_uses_step_and_additional_attempt_count(self):
        cases = (
            ({}, [-2, 2]),
            ({"helena_nrmap_step": 3, "helena_max_retries": 5}, [-3, 3, -6, 6, -9]),
            ({"helena_nrmap_step": 4, "helena_max_retries": 6}, [-4, 4, -8, 8, -12, 12]),
            ({"helena_nrmap_step": 2, "helena_max_retries": 0}, []),
        )
        for settings, expected in cases:
            with self.subTest(settings=settings):
                config = self.load(**settings)
                self.assertIsNone(config["helena_mapping_retry_offsets"])
                self.assertEqual(driver.resolve_mapping_retry_offsets(config),
                                 [{"nrmap": offset, "npmap": 0} for offset in expected])

    def test_generated_schedule_is_not_frozen_into_saved_configuration(self):
        config = self.load(helena_nrmap_step=2, helena_max_retries=2,
                           helena_mapping_retry_offsets=None)
        self.assertIsNone(config["helena_mapping_retry_offsets"])
        config = json.loads(json.dumps(config))
        config.update(helena_nrmap_step=3, helena_max_retries=5)
        driver.validate_mapping_retry_settings(config)
        self.assertIsNone(config["helena_mapping_retry_offsets"])
        self.assertEqual(driver.resolve_mapping_retry_offsets(config),
                         [{"nrmap": offset, "npmap": 0} for offset in (-3, 3, -6, 6, -9)])
        self.assertIsNone(config["helena_mapping_retry_offsets"])

    def test_explicit_schedule_remains_compatible_and_takes_precedence(self):
        for explicit, expected in (
            ([{"nrmap": -7}, {"npmap": -256}],
             [{"nrmap": -7, "npmap": 0}, {"nrmap": 0, "npmap": -256}]),
            ([], []),
        ):
            with self.subTest(explicit=explicit):
                config = self.load(helena_nrmap_step=4, helena_max_retries=6,
                                   helena_mapping_retry_offsets=explicit)
                self.assertEqual(driver.resolve_mapping_retry_offsets(config), expected)
                self.assertEqual(config["helena_mapping_retry_offsets"], expected)

    def test_step_and_count_validation_rejects_invalid_values(self):
        invalid = {
            "helena_nrmap_step": (0, -2, True, 2.0, "2", None),
            "helena_max_retries": (-1, True, 2.0, "2", None),
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        self.load(**{key: value})


if __name__ == "__main__":
    unittest.main()
