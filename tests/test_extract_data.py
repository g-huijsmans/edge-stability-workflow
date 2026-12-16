"""Parser tests use synthetic HELENA/MISHKA output, not physics solver results."""

import csv
import contextlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extract_data as extract


PRESSURE_HEADER = "R[m], S,P [Pa], Ne [10^19m^-3], Te [eV], Ti [eV]"
PHYSICAL_PRESSURE = f"""* {PRESSURE_HEADER} *
*******************************
2.0 1.0D0  1.0D0                0.0D0 2.0 10.0 10.0
2.1 9.5D-1 9.746794344808963D-1 5.0D4 4.0 500.0 500.0
2.2 9.0D-1 9.486832980505138D-1 1.0D5 6.0 800.0 800.0
*******************************
"""

HELENA = f"""
FINAL ITERATION, NR=201 NP=256
REST = 1.0D-9
* I PSI S A B C D E BUSSAC *
*****************************************
1 9.0D-1 9.486832980505138D-1 0 0 0 0 0 6.0D0
2 9.5D-1 9.746794344808963D-1 0 0 0 0 0 8.0D0
3 1.0D0  1.0D0                0 0 0 0 0 1.0D1
*****************************************
* I, X, PSI, P, Q *
*******************************
1 -1.0 1.0D0  0.0D0 4
2 -0.5 9.5D-1 5.0D-4 4
3 -0.3 9.0D-1 1.0D-3 4
*******************************
{PHYSICAL_PRESSURE}UNRELATED NUMERIC TABLE
1 0.925 0.925 999999 999
* I S Q FMARG, BALLOONING *
*******************************
1 0.97 4 2 STABLE
2 0.99 4 2 UNSTABLE
*******************************
"""

# Deliberately unusable PSI decoys prove that direct-S extraction never reads
# that adjacent column or relies on its values. These are parser test data.
DIRECT_S_HELENA = """
FINAL ITERATION
* I PSI S A B C D E BUSSAC *
1 7.0 0.90 0 0 0 0 0 6.0
2 8.0 0.95 0 0 0 0 0 8.0
3 9.0 1.00 0 0 0 0 0 10.0
* R[m], S,P [Pa], Ne [10^19m^-3], Te [eV], Ti [eV] *
2.2 7.0 0.90 100000.0 6.0 800.0 800.0
2.1 8.0 0.95 50000.0 4.0 500.0 500.0
2.0 9.0 1.00 0.0 2.0 10.0 10.0
END PROFILES
"""


def root_line(n, real="4.0D-4", imag="0.0D0", iterations=4):
    return f"INSTABILITY FOUND : {-n} {iterations} AUX AUX {real} {imag}\n"


class ExtractionTests(unittest.TestCase):
    def test_interpolated_axes_use_same_pedestal_surface(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text(root_line(1))
            result = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertTrue(result["axes_valid"])
            self.assertAlmostEqual(result["p_ped"], 75000.0)
            self.assertAlmostEqual(result["i_ped"], 3.0)
            self.assertAlmostEqual(result["i_p"], 10.0)
            self.assertAlmostEqual(result["i_ped_fraction"], 0.3)
            self.assertEqual(result["status"], "unstable")
            self.assertEqual(result["pressure_unit"], "Pa")

    def test_physical_pressure_headers_with_or_without_printed_psi(self):
        headers = (
            PRESSURE_HEADER,
            "R[m], PSI, S,P [Pa], Ne [10^19m^-3], Te [eV], Ti [eV]",
            "r [ m ]  psi  s  p [ pa ]  ne [10^19m^-3]  te [eV]  ti [eV]",
        )
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "mishka_output").write_text(root_line(1))
            for header in headers:
                with self.subTest(header=header):
                    (case / "helena_output").write_text(HELENA.replace(PRESSURE_HEADER, header))
                    result = extract.extract_case(case, 0.925, expected_modes=[1])
                    # The explicit legacy PSI request retains interpolation in
                    # PSI even though the default table coordinate is now S.
                    self.assertTrue(result["axes_valid"], result["errors"])
                    self.assertAlmostEqual(result["p_ped"], 75000.0)
                    self.assertAlmostEqual(result["i_ped_fraction"], 0.3)
                    self.assertEqual(result["pressure_unit"], "Pa")
                    extract.write_results(case, [result])
                    with (case / "data.csv").open() as handle:
                        row = next(csv.DictReader(handle))
                    self.assertAlmostEqual(float(row["p_ped"]), 75000.0)
                    self.assertEqual(row["pressure_unit"], "Pa")

    def test_missing_physical_pressure_does_not_fall_back_to_legacy_table(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA.replace(PHYSICAL_PRESSURE, ""))
            (case / "mishka_output").write_text(root_line(1))
            result = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertFalse(result["axes_valid"])
            self.assertIsNone(result["p_ped"])
            self.assertTrue(any("table header not found" in error for error in result["errors"]))
            self.assertEqual(result["status"], "unstable")

    def test_explicit_legacy_pressure_settings_remain_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text(root_line(1))
            settings = {
                "pressure_header_regex": r"\bI\s*,?\s+X\s*,?\s+PSI\s*,?\s+P\b",
                "pressure_coordinate_column": 2,
                "pressure_value_column": 3,
                "pressure_coordinate": "psi",
                "pressure_scale": 1.0,
                "pressure_unit": "HELENA output units",
            }
            result = extract.extract_case(case, 0.925, settings=settings, expected_modes=[1])
            self.assertTrue(result["axes_valid"], result["errors"])
            self.assertAlmostEqual(result["p_ped"], 0.00075)
            self.assertEqual(result["pressure_unit"], "HELENA output units")

    def test_pressure_patch_selects_s_and_corrects_old_settings_without_changing_outputs(self):
        patch_path = Path(extract.__file__).with_name("pressure_extraction_patch.json")
        patch = json.loads(patch_path.read_text())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / "case_p000_j000"
            case.mkdir()
            (case / "helena_output").write_text(HELENA.replace("BUSSAC", "CURRENT_PROFILE"))
            (case / "mishka_output").write_text(root_line(1))
            (case / "status.json").write_text('{"status":"complete"}')
            manifest = {
                "config": {
                    # The old scan mistakenly used s=0.95 as a PSI value.
                    "psi_ped_top": 0.95,
                    "extraction": {
                        "pressure_header_regex": r"\bI\s*,?\s+X\s*,?\s+PSI\s*,?\s+P\b",
                        "pressure_coordinate_column": 2,
                        "pressure_value_column": 3,
                        "pressure_coordinate": "psi",
                        "pressure_scale": 100.0,
                        "pressure_unit": "HELENA output units",
                        "current_header_regex": "CURRENT_PROFILE",
                    },
                },
                "expected_modes": [1],
                "cases": [{"id": case.name, "directory": case.name, "fpi": 1.0, "fcur": 1.0}],
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            original = {path: path.read_bytes() for path in (
                root / "manifest.json", case / "helena_output",
                case / "mishka_output", case / "status.json")}
            result = extract.collect_scan(root, config=patch)[0]
            fraction = (0.95 - math.sqrt(0.9)) / (math.sqrt(0.95) - math.sqrt(0.9))
            expected_pressure = 100000.0 + fraction * (50000.0 - 100000.0)
            expected_fraction = (10.0 - (6.0 + fraction * (8.0 - 6.0))) / 10.0
            self.assertTrue(result["axes_valid"], result["errors"])
            self.assertIsNone(result["psi_ped_top"])
            self.assertAlmostEqual(result["s_ped_top"], 0.95)
            self.assertAlmostEqual(result["p_ped"], expected_pressure)
            self.assertAlmostEqual(result["i_ped_fraction"], expected_fraction)
            self.assertEqual(result["pressure_unit"], "Pa")
            self.assertEqual(result["status"], "unstable")
            with (root / "data.csv").open() as handle:
                row = next(csv.DictReader(handle))
            self.assertAlmostEqual(float(row["p_ped"]), expected_pressure)
            self.assertEqual(row["pressure_unit"], "Pa")
            self.assertEqual(row["psi_ped_top"], "")
            self.assertAlmostEqual(float(row["s_ped_top"]), 0.95)
            for path, before in original.items():
                self.assertEqual(path.read_bytes(), before, str(path))

    def test_direct_s_extraction_ignores_psi_column_and_interpolates_in_s(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(DIRECT_S_HELENA)
            (case / "mishka_output").write_text(root_line(1))
            result = extract.extract_case(case, s_ped_top=0.925, expected_modes=[1])
            self.assertTrue(result["axes_valid"], result["errors"])
            self.assertAlmostEqual(result["p_ped"], 75000.0)
            self.assertAlmostEqual(result["i_ped_fraction"], 0.3)
            self.assertEqual(result["pressure_unit"], "Pa")
            self.assertIsNone(result["psi_ped_top"])
            self.assertAlmostEqual(result["s_ped_top"], 0.925)
            # Squaring both S samples and the query would give a different
            # interpolation at this midpoint; direct-S must retain the midpoint.
            points = extract.read_profile_table(
                "HEADER\n7 .90 100000\n8 .95 50000\nEND\n",
                "HEADER", 1, 2, "s", output_coordinate="s")
            self.assertEqual(points, [(0.90, 100000.0), (0.95, 50000.0)])
            self.assertAlmostEqual(extract.interpolate(points, 0.925), 75000.0)

    def test_pedestal_coordinate_choices_are_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            extract.extract_case(".", psi_ped_top=0.9, s_ped_top=0.95)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / "case_p000_j000"
            case.mkdir()
            (case / "helena_output").write_text(DIRECT_S_HELENA)
            (case / "mishka_output").write_text(root_line(1))
            with self.assertRaises(ValueError):
                extract.collect_scan(root, config={"psi_ped_top": 0.9, "s_ped_top": 0.95})
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as stopped:
                extract.main(["--psi-ped-top", "0.9", "--s-ped-top", "0.95"])
        self.assertEqual(stopped.exception.code, 2)

    def test_cli_s_coordinate_overrides_old_manifest_psi_coordinate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / "case_p000_j000"
            case.mkdir()
            (case / "helena_output").write_text(DIRECT_S_HELENA)
            (case / "mishka_output").write_text(root_line(1))
            manifest = {
                "config": {"psi_ped_top": 0.98},
                "expected_modes": [1],
                "cases": [{"id": case.name, "directory": case.name}],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            original = manifest_path.read_bytes()
            completed = subprocess.run(
                [sys.executable, str(Path(extract.__file__)), "--root", str(root),
                 "--s-ped-top", "0.925"],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            with (root / "data.csv").open() as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["axes_valid"], "True")
            self.assertAlmostEqual(float(row["p_ped"]), 75000.0)
            self.assertAlmostEqual(float(row["i_ped_fraction"]), 0.3)
            self.assertEqual(row["psi_ped_top"], "")
            self.assertAlmostEqual(float(row["s_ped_top"]), 0.925)
            self.assertEqual(manifest_path.read_bytes(), original)

    def test_coordinate_conversion_and_no_extrapolation(self):
        points = extract.read_profile_table(
            "HEADER\n1 0.9 100\n2 0.95 50\n3 1 0\nEND\n",
            "HEADER", 1, 2, "s",
        )
        self.assertAlmostEqual(extract.interpolate(points, 0.95 ** 2), 50)
        with self.assertRaises(extract.ParseError):
            extract.interpolate(points, 0.5)

    def test_profile_overflow_is_not_silently_truncated(self):
        with self.assertRaises(extract.ParseError):
            extract.read_profile_table("HEADER\n1 .9 100\n2 .95 *****\n3 1 0\n", "HEADER", 1, 2)

    def test_missing_and_fatal_data_never_stable(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            missing = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertFalse(missing["axes_valid"])
            self.assertEqual(missing["status"], "incomplete")
            self.assertEqual(missing["ballooning"]["status"], "unknown")
            (case / "helena_output").write_text(HELENA + "FATAL NODE NOT FOUND\n")
            (case / "mishka_output").write_text(root_line(1))
            failed = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertFalse(failed["axes_valid"])
            self.assertEqual(failed["status"], "failed")

    def test_intermediate_mapping_fatal_allows_clean_final_equilibrium(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "mishka_output").write_text(root_line(1))
            for warning in ("FATAL NODE NOT FOUND", "FATAL NODE MISSED",
                            "fatal missed node", "FATAL NODE  NOT  FOUND",
                            "FATAL ERROR: NODE MISSED", "FATAL: ERROR - NODE NOT FOUND"):
                with self.subTest(warning=warning):
                    (case / "helena_output").write_text("ITERATION 2\n" + warning + "\n" + HELENA)
                    result = extract.extract_case(case, 0.925, expected_modes=[1])
                    self.assertTrue(result["axes_valid"])
                    self.assertAlmostEqual(result["p_ped"], 75000.0)
                    self.assertAlmostEqual(result["i_ped_fraction"], 0.3)
                    self.assertEqual(result["status"], "unstable")
                    self.assertFalse(any("fatal error" in error for error in result["errors"]))

    def test_final_or_unrelated_fatal_diagnostics_keep_failure_and_location(self):
        messages = (
            HELENA + "FATAL NODE NOT FOUND\n",
            "NODE MISSED\nFATAL other problem\n" + HELENA,
            "NODE MISSED; FATAL other problem\n" + HELENA,
            "FATAL other problem; NODE MISSED\n" + HELENA,
            "FATAL NODE NOT FOUND; FATAL other problem\n" + HELENA,
            "FATAL NODE NOT FOUND; forrtl: severe (174)\n" + HELENA,
            "NODE MISSED; Fortran runtime error: invalid bounds\n" + HELENA,
            "FATAL NODE NOT FOUND; Segmentation fault\n" + HELENA,
            "FATAL ERROR\nNODE NOT FOUND\n" + HELENA,
            "FATAL NODE NOT FOUND\n" + HELENA.replace("FINAL ITERATION", "INTERMEDIATE ITERATION"),
        )
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "mishka_output").write_text(root_line(1))
            for text in messages:
                with self.subTest(output=text):
                    (case / "helena_output").write_text(text)
                    result = extract.extract_case(case, 0.925, expected_modes=[1])
                    self.assertFalse(result["axes_valid"])
                    self.assertEqual(result["status"], "failed")
                    found = extract.find_helena_fatal(text)
                    self.assertIsNotNone(found)
                    self.assertEqual(text.splitlines()[found["line"] - 1], found["text"])
                    self.assertTrue(any(
                        f"helena_output:{found['line']}: {found['text']}" in error
                        for error in result["errors"]))

    def test_helena_fatal_policy_uses_last_marker_without_crossing_lines(self):
        clean = "FINAL ITERATION\nFATAL NODE NOT FOUND\nfinal\titeration\nClean mapping\n"
        self.assertEqual(extract.helena_final_start(clean), clean.index("Clean mapping") - 1)
        self.assertIsNone(extract.find_helena_fatal(clean))
        final_error = clean + "FATAL NODE NOT FOUND\n"
        match = extract.find_helena_fatal(final_error)
        self.assertEqual(match, {"line": 5, "text": "FATAL NODE NOT FOUND", "matched": "FATAL"})
        # A separate generic banner is deliberately not attached to its next line.
        separate_banner = "FATAL ERROR\nNODE NOT FOUND\nFINAL ITERATION\n"
        self.assertEqual(extract.find_helena_fatal(separate_banner)["line"], 1)
        # The mapping phrase must also precede the marker, even on one line.
        same_line = "FATAL other error FINAL ITERATION NODE NOT FOUND\n"
        self.assertIsNotNone(extract.find_helena_fatal(same_line))

    def test_helena_fatal_policy_custom_patterns_and_unmarked_streams(self):
        text = "FATAL NODE NOT FOUND\n"
        self.assertIsNotNone(extract.find_helena_fatal(text))
        self.assertIsNone(extract.find_helena_fatal(text, ignore_unmarked_mapping=True))
        self.assertIsNone(extract.find_helena_fatal(text, fatal_pattern=None))
        self.assertIsNotNone(extract.find_helena_fatal(
            "FATAL NODE NOT FOUND; Fortran runtime error\n", ignore_unmarked_mapping=True))
        # The built-in mapping forms remain recognised with an older custom regex.
        self.assertIsNone(extract.find_helena_fatal(
            text + "FINAL ITERATION\n", missed_node_pattern=r"NODE MISSED"))
        self.assertIsNone(extract.find_helena_fatal(
            "NODE MISSED\nFINAL ITERATION\n", fatal_pattern=r"NODE MISSED"))
        custom = "FATAL MAPFAIL\nFINAL ITERATION\n"
        for pattern in (r"(?i)fatal", re.compile(r"fatal", re.IGNORECASE)):
            with self.subTest(pattern=pattern):
                self.assertIsNone(extract.find_helena_fatal(
                    custom, fatal_pattern=pattern, missed_node_pattern=r"MAPFAIL"))
        multiline = "FATAL ERROR\nNODE NOT FOUND\nFINAL ITERATION\n"
        found = extract.find_helena_fatal(multiline, fatal_pattern=r"(?s)FATAL.*?NODE NOT FOUND")
        self.assertIsNotNone(found)
        self.assertEqual(found["line"], 1)
        self.assertEqual(found["text"], "FATAL ERROR")

    def test_early_mapping_fatal_does_not_promote_failed_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text("FATAL NODE NOT FOUND\n" + HELENA)
            (case / "mishka_output").write_text("MISHKA output\nNO INSTABILITY FOUND\n")
            checkpoint = {
                "status": "failed", "stages": {
                    "helena": {"state": "complete", "returncode": 0},
                    "mishka": {"state": "complete", "returncode": 0},
                },
            }
            (case / "status.json").write_text(json.dumps(checkpoint))
            result = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertTrue(result["axes_valid"])
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["execution_status"], "failed")
            self.assertEqual(json.loads((case / "status.json").read_text()), checkpoint)

    def test_rejected_roots_and_unreported_mode_are_stable_after_completed_run(self):
        result = extract.parse_mishka(root_line(1, iterations=20) + root_line(2, imag="1"), [1, 2, 3])
        self.assertEqual(result["status"], "stable")
        self.assertTrue(result["complete"])
        self.assertEqual(result["missing_modes"], [])
        self.assertEqual(result["modes_without_records"], [3])
        self.assertEqual([m["n"] for m in result["modes"]], [1, 2, 3])
        self.assertEqual([m["status"] for m in result["modes"]], ["stable"] * 3)
        self.assertEqual([m["gamma"] for m in result["modes"]], [0.0] * 3)
        self.assertEqual(result["modes"][0]["records"][0]["reason"], "iteration_limit")
        self.assertEqual(result["modes"][1]["records"][0]["reason"], "complex_eigenvalue")

    def test_completed_run_without_instability_records_is_stable(self):
        for text in ("MISHKA output\n", "NO INSTABILITY FOUND : -1\n"):
            with self.subTest(text=text):
                result = extract.parse_mishka(text, [1, 2])
                self.assertEqual(result["status"], "stable")
                self.assertTrue(result["complete"])
                self.assertEqual(result["gamma_max"], 0.0)
                self.assertEqual(result["missing_modes"], [])
                self.assertEqual([m["status"] for m in result["modes"]], ["stable"] * 2)
                self.assertEqual([m["gamma"] for m in result["modes"]], [0.0] * 2)

    def test_unreported_modes_do_not_invalidate_found_instability(self):
        result = extract.parse_mishka(root_line(1), [1, 2, 3])
        self.assertEqual(result["status"], "unstable")
        self.assertTrue(result["complete"])
        self.assertAlmostEqual(result["gamma_max"], 0.02)
        self.assertEqual([m["status"] for m in result["modes"]], ["unstable", "stable", "stable"])

    def test_iteration_limit_with_undefined_eigenvalues_is_stable(self):
        for text in (root_line(1, real="NaN", imag="NaN", iterations=20),
                     root_line(1, real="*****", imag="*****", iterations=20),
                     "INSTABILITY FOUND : -1 20\n"):
            with self.subTest(text=text):
                result = extract.parse_mishka(text, [1])
                self.assertEqual(result["status"], "stable")
                self.assertTrue(result["complete"])
                self.assertEqual(result["gamma_max"], 0.0)
                self.assertEqual(result["modes"][0]["records"][0]["reason"], "iteration_limit")

    def test_unfinished_run_does_not_imply_stability(self):
        result = extract.parse_mishka("MISHKA output\n", [1, 2], run_completed=False)
        self.assertEqual(result["status"], "unresolved")
        self.assertFalse(result["complete"])
        self.assertIsNone(result["gamma_max"])
        self.assertEqual(result["missing_modes"], [1, 2])
        self.assertTrue(all(m["status"] == "unresolved" for m in result["modes"]))

    def test_missing_mode_inventory_does_not_prevent_stable_classification(self):
        result = extract.parse_mishka("MISHKA output\n", None)
        self.assertEqual(result["status"], "stable")
        self.assertEqual(result["gamma_max"], 0.0)
        self.assertFalse(result["complete"])
        self.assertTrue(result["warnings"])

    def test_completed_search_without_converged_positive_root_is_stable(self):
        text = root_line(1, iterations=20) + root_line(1, imag="1") + root_line(2, real="0")
        result = extract.parse_mishka(text, [1, 2])
        self.assertEqual(result["status"], "stable")
        self.assertTrue(result["complete"])
        self.assertEqual(result["gamma_max"], 0.0)
        self.assertIsNone(result["gamma_max_found"])
        self.assertTrue(all(m["status"] == "stable" and m["gamma"] == 0.0 for m in result["modes"]))
        self.assertFalse(result["modes"][0]["records"][0]["valid"])
        self.assertFalse(result["modes"][0]["records"][1]["valid"])

    def test_malformed_or_fatal_search_is_not_stable(self):
        for text in (
            "INSTABILITY FOUND : -1 4 AUX AUX ***** 0\n",
            root_line(1, real="-1e-4") + "FATAL ERROR\n",
            "",
        ):
            with self.subTest(text=text):
                result = extract.parse_mishka(text, [1])
                self.assertEqual(result["status"], "unresolved")
                self.assertFalse(result["complete"])
                self.assertEqual(result["modes"][0]["status"], "unresolved")
                self.assertIsNone(result["gamma_max"])

    def test_partial_unstable_spectrum_retains_accepted_maximum(self):
        result = extract.parse_mishka(root_line(1), [1, 2], run_completed=False)
        self.assertEqual(result["status"], "unstable")
        self.assertFalse(result["complete"])
        self.assertAlmostEqual(result["gamma_max"], 0.02)
        self.assertEqual(result["n_max"], 1)
        self.assertAlmostEqual(result["gamma_max_found"], 0.02)
        self.assertEqual(result["n_max_found"], 1)

    def test_completed_legacy_or_old_incomplete_checkpoint_extracts_stable(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text("MISHKA output\nNO INSTABILITY FOUND\n")
            for checkpoint in (None, {"status": "incomplete", "stages": {
                "mishka": {"state": "complete", "returncode": 0},
            }}):
                with self.subTest(checkpoint=checkpoint):
                    if checkpoint is not None:
                        (case / "status.json").write_text(json.dumps(checkpoint))
                    result = extract.extract_case(case, 0.925, expected_modes=[1, 2])
                    self.assertTrue(result["axes_valid"])
                    self.assertEqual(result["status"], "stable")
                    self.assertEqual(result["mishka"]["gamma_max"], 0.0)
                    extract.write_results(case, [result])
                    with (case / "data.csv").open() as handle:
                        row = next(csv.DictReader(handle))
                    self.assertEqual(row["status"], "stable")
                    self.assertEqual(float(row["gamma_max"]), 0.0)

    def test_axes_error_does_not_replace_mishka_stability_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text("HELENA output without profile tables\n")
            (case / "mishka_output").write_text("MISHKA output\n")
            result = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertFalse(result["axes_valid"])
            self.assertTrue(result["errors"])
            self.assertEqual(result["status"], "stable")

    def test_completed_stages_correct_old_execution_label_without_rewriting_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text("MISHKA output\nNO INSTABILITY FOUND\n")
            checkpoint = case / "status.json"
            checkpoint.write_text(json.dumps({
                "status": "incomplete", "stages": {
                    "helena": {"state": "complete", "returncode": 0},
                    "mishka": {"state": "complete", "returncode": 0},
                },
            }, indent=2))
            before = checkpoint.read_bytes()
            result = extract.extract_case(case, 0.925, expected_modes=[1, 2])
            self.assertEqual(result["checkpoint_status"], "incomplete")
            self.assertEqual(result["execution_status"], "complete")
            self.assertEqual(result["status"], "stable")
            self.assertEqual(result["mishka"]["gamma_max"], 0.0)
            extract.write_results(case, [result])
            with (case / "data.csv").open() as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["checkpoint_status"], "incomplete")
            self.assertEqual(row["execution_status"], "complete")
            self.assertEqual(row["status"], "stable")
            self.assertEqual(checkpoint.read_bytes(), before)

    def test_incomplete_execution_label_needs_both_successful_stages_to_be_corrected(self):
        complete = {"state": "complete", "returncode": 0}
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text("MISHKA output\n")
            for stages in (
                {},
                {"mishka": complete},
                {"helena": complete, "mishka": {"state": "complete"}},
                {"helena": complete, "mishka": {"state": "running"}},
            ):
                with self.subTest(stages=stages):
                    (case / "status.json").write_text(json.dumps({"status": "incomplete", "stages": stages}))
                    result = extract.extract_case(case, 0.925, expected_modes=[1])
                    self.assertEqual(result["checkpoint_status"], "incomplete")
                    self.assertNotEqual(result["execution_status"], "complete")

    def test_stage_evidence_does_not_override_failures_or_unfinished_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text("MISHKA output\n")
            stages = {name: {"state": "complete", "returncode": 0} for name in ("helena", "mishka")}
            for status in ("failed", "pending", "running", "cancelled", "interrupted"):
                with self.subTest(checkpoint_status=status):
                    (case / "status.json").write_text(json.dumps({"status": status, "stages": stages}))
                    result = extract.extract_case(case, 0.925, expected_modes=[1])
                    self.assertEqual(result["checkpoint_status"], status)
                    self.assertEqual(result["execution_status"], status)
                    self.assertNotEqual(result["status"], "stable")
            for code in ("helena", "mishka"):
                for stage_state in ("failed", "complete"):
                    with self.subTest(failed_stage=code, stage_state=stage_state):
                        failed_stages = {name: dict(stage) for name, stage in stages.items()}
                        failed_stages[code] = {"state": stage_state, "returncode": 9}
                        (case / "status.json").write_text(json.dumps({"status": "complete", "stages": failed_stages}))
                        result = extract.extract_case(case, 0.925, expected_modes=[1])
                        self.assertEqual(result["checkpoint_status"], "complete")
                        self.assertEqual(result["execution_status"], "failed")
                        self.assertEqual(result["status"], "failed")

    def test_fatal_mishka_output_is_failed_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text("MISHKA output\nFATAL ERROR\n")
            result = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertEqual(result["status"], "failed")

    def test_accepted_maximum_survives_rejected_alternate_shift(self):
        text = root_line(1) + root_line(1, real="1e-2", iterations=20)
        result = extract.parse_mishka(text, [1])
        self.assertEqual(result["status"], "unstable")
        self.assertTrue(result["complete"])
        self.assertAlmostEqual(result["gamma_max"], 0.02)
        self.assertEqual(result["n_max"], 1)
        self.assertEqual(result["gamma_max"], result["gamma_max_found"])
        self.assertEqual(result["n_max"], result["n_max_found"])
        self.assertEqual(len(result["modes"][0]["records"]), 2)
        self.assertEqual(result["modes"][0]["records"][1]["reason"], "iteration_limit")
        failed = extract.parse_mishka(text + "FATAL ERROR\n", [1])
        self.assertEqual(failed["status"], "unresolved")
        self.assertFalse(failed["complete"])
        self.assertAlmostEqual(failed["gamma_max"], 0.02)

    def test_nonpositive_root_is_stable_with_old_or_new_configuration(self):
        text = root_line(1, real="-1.0D-4")
        for settings in (None, {"mishka_accept_nonpositive_as_stable": False},
                         {"mishka_accept_nonpositive_as_stable": True}):
            with self.subTest(settings=settings):
                result = extract.parse_mishka(text, [1], settings)
                self.assertEqual(result["status"], "stable")
                self.assertTrue(result["complete"])
                self.assertEqual(result["gamma_max"], 0.0)
                self.assertEqual(result["modes"][0]["gamma"], 0.0)
        marker = extract.parse_mishka("NO INSTABILITY FOUND : -1\n", [1], {
            "mishka_stable_mode_regex": r"NO INSTABILITY FOUND\s*:\s*(?P<n>[+-]?\d+)",
        })
        self.assertTrue(marker["complete"])
        self.assertEqual(marker["status"], "stable")

    def test_configured_growth_tolerance_is_honoured(self):
        result = extract.parse_mishka(root_line(1), [1], {"mishka_gamma_tolerance": 0.03})
        self.assertTrue(result["complete"])
        self.assertEqual(result["status"], "stable")
        self.assertEqual(result["gamma_max"], 0.0)
        self.assertAlmostEqual(result["modes"][0]["gamma_found"], 0.02)
        self.assertIn("below_growth_tolerance", result["modes"][0]["reasons"])

    def test_alternate_columns_are_explicit(self):
        text = "INSTABILITY FOUND : -10 3 0.0009 0.0\n"
        self.assertFalse(extract.parse_mishka(text, [10])["complete"])
        result = extract.parse_mishka(text, [10], {"mishka_eigenvalue_columns": [5, 6]})
        self.assertTrue(result["complete"])
        self.assertAlmostEqual(result["gamma_max"], 0.03)
        with self.assertRaisesRegex(ValueError, "unknown extraction settings"):
            extract.parse_mishka(text, [10], {"mishka_eigenvalue_column": [5, 6]})

    def test_stale_outputs_do_not_override_execution_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text(root_line(1))
            (case / "status.json").write_text('{"status":"failed"}')
            result = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertEqual(result["status"], "failed")
            extract.write_results(case, [result])
            with (case / "modes.csv").open() as handle:
                mode = next(csv.DictReader(handle))
            self.assertEqual(mode["execution_status"], "failed")
            self.assertEqual(mode["case_status"], "failed")

    def test_existing_invalid_checkpoint_blocks_stale_classification(self):
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary)
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text(root_line(1))
            checkpoint = case / "status.json"
            for content in ('{', '[]', 'null', '{}', '{"status":[]}'):
                with self.subTest(content=content):
                    checkpoint.write_text(content)
                    result = extract.extract_case(case, 0.925, expected_modes=[1])
                    self.assertEqual(result["execution_status"], "invalid_checkpoint")
                    self.assertEqual(result["checkpoint_status"], "invalid_checkpoint")
                    self.assertEqual(result["status"], "incomplete")
                    self.assertTrue(any("cannot read status.json" in error for error in result["errors"]))
            checkpoint.unlink()
            checkpoint.mkdir()  # Existing path that cannot be read as a file.
            result = extract.extract_case(case, 0.925, expected_modes=[1])
            self.assertEqual(result["execution_status"], "invalid_checkpoint")
            self.assertEqual(result["status"], "incomplete")

    def test_collect_preserves_each_root_and_missing_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / "case_000000"
            case.mkdir()
            (case / "helena_output").write_text(HELENA)
            (case / "mishka_output").write_text(root_line(1) + root_line(1, real="1e-4"))
            manifest = {
                "config": {"psi_ped_top": 0.925}, "expected_modes": [1],
                "cases": [{"id": "case_000000", "directory": "case_000000", "fpi": 1, "fcur": 1},
                          {"id": "case_000001", "directory": "case_000001", "fpi": 1, "fcur": 0.9}],
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            result = extract.collect_scan(root)
            self.assertEqual(len(result), 2)
            self.assertEqual(result[1]["status"], "incomplete")
            with (root / "modes.csv").open() as handle:
                modes = list(csv.DictReader(handle))
            self.assertEqual(len(modes), 3)  # two roots, one missing-mode placeholder
            data = json.loads((root / "data.json").read_text())
            self.assertEqual(len(data["cases"][0]["mishka"]["modes"][0]["records"]), 2)

    def test_top_position_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "pedestal-top position is not guessed"):
                extract.collect_scan(root)
        for value in (0, 1, float("nan"), True):
            with self.assertRaises(ValueError):
                extract.extract_case(".", value)


if __name__ == "__main__":
    unittest.main()
