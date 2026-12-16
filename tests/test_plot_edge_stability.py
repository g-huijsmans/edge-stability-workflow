"""Scientific plotting checks with synthetic scans, not HELENA/MISHKA results."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import plot_edge_stability as plotter


FIELDS = [
    "case", "fpi", "fcur", "p_ped", "i_ped_fraction", "pressure_unit",
    "gamma_max", "n_max", "status", "execution_status", "checkpoint_status",
    "axes_valid", "spectrum_complete",
]


def point(ip, ij, **updates):
    row = {
        "case": f"case_p{ip:03d}_j{ij:03d}",
        "fpi": 0.4 + 0.1 * ip,
        "fcur": 0.4 + 0.1 * ij,
        "p_ped": 60000 + 10000 * ip + 700 * ij,
        "i_ped_fraction": 0.04 + 0.01 * ij + 0.001 * ip,
        "pressure_unit": "Pa",
        "gamma_max": 0.01 + 0.002 * ip + 0.001 * ij,
        "n_max": 2 + 2 * ip + ij,
        "status": "unstable",
        "execution_status": "complete",
        "checkpoint_status": "complete",
        "axes_valid": True,
        "spectrum_complete": True,
    }
    row.update(updates)
    return row


class EdgeStabilityPlotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="edge plot tests ")
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(plt.close, "all")
        self.work = Path(self.temporary.name)
        self.csv_path = self.work / "data.csv"

    def write_scan(self, rows, fields=None):
        with self.csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS if fields is None else fields)
            writer.writeheader()
            writer.writerows(rows)
        return plotter.load_scan(self.csv_path)

    def test_current_stability_values_survive_old_checkpoint_labels(self):
        rows = [
            point(0, 0, status="stable", gamma_max=0.0, n_max="",
                  execution_status="incomplete", checkpoint_status="incomplete"),
            point(0, 1, gamma_max=0.03, n_max=12, spectrum_complete=False,
                  execution_status="incomplete", checkpoint_status="incomplete"),
            point(0, 2),
            point(0, 3, status="failed", execution_status="failed"),
            point(0, 4, status="unresolved", gamma_max="", n_max=""),
            point(0, 5, axes_valid=False),
            point(0, 6, gamma_max=""),
            point(0, 7, p_ped=""),
            point(0, 8, execution_status="running"),
            point(0, 9, gamma_max=-0.1),
        ]
        data = self.write_scan(rows)
        self.assertEqual(list(np.flatnonzero(data.usable)), [0, 1, 2])
        self.assertEqual(list(np.flatnonzero(data.stable)), [0])
        self.assertEqual(list(np.flatnonzero(data.unstable)), [1, 2])
        self.assertEqual(data.gamma[0], 0.0)
        self.assertAlmostEqual(data.gamma[1], 0.03)
        self.assertEqual(data.mode[1], 12)
        self.assertEqual(data.pressure_unit, "Pa")

    def test_structured_contours_leave_failed_and_missing_cells_blank(self):
        for absent in (False, True):
            with self.subTest(absent=absent):
                rows = [point(ip, ij) for ip in range(4) for ij in range(4)]
                if absent:
                    rows = [row for row in rows if row["case"] != "case_p001_j001"]
                else:
                    rows[5].update(status="failed", execution_status="failed")
                data = self.write_scan(rows)
                mesh = plotter.build_triangulation(data)
                self.assertIsNotNone(mesh.triangulation)
                triangles = mesh.triangulation.get_masked_triangles()
                # Nine original cells minus the four touching (1,1); two
                # triangles per remaining cell, with no interpolation bridge.
                self.assertEqual(len(triangles), 10)
                for vertices in triangles:
                    rows_in_triangle = mesh.indices[vertices]
                    self.assertTrue(np.all(data.usable[rows_in_triangle]))
                    keys = data.grid_keys[rows_in_triangle]
                    low, high = keys.min(axis=0), keys.max(axis=0)
                    self.assertTrue(np.all(high - low <= 1))
                    self.assertFalse(np.all(low <= (1, 1)) and np.all(high >= (1, 1)))

    def test_unstructured_failed_point_is_not_filled_by_interpolation(self):
        coordinates = ((0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5))
        rows = []
        for index, (x, y) in enumerate(coordinates):
            rows.append(point(0, index, case=f"sample_{index}", fpi="", fcur="",
                              p_ped=60000 + 10000 * x, i_ped_fraction=0.04 + 0.02 * y))
        rows[-1].update(status="failed", execution_status="failed")
        data = self.write_scan(rows)
        mesh = plotter.build_triangulation(data)
        if mesh.triangulation is not None:
            self.assertEqual(len(mesh.triangulation.get_masked_triangles()), 0)

    def test_mode_labels_use_actual_points_with_scaling_and_axis_swap(self):
        rows = [point(ip, ij) for ip in range(4) for ij in range(4)]
        rows[0].update(status="stable", gamma_max=0.0, n_max="")
        data = self.write_scan(rows)
        options = plotter.PlotOptions(style="modes", swap_axes=True,
                                      pressure_scale=0.001, pressure_unit="kPa",
                                      label_every=1, max_labels=3)
        figure, diagnostics = plotter.plot_scan(data, options)
        axes = figure.axes[0]
        self.assertIn("I", axes.get_xlabel())
        self.assertIn("kPa", axes.get_ylabel())
        colored = [collection for collection in axes.collections
                   if collection.get_array() is not None]
        self.assertTrue(colored)
        shown = np.asarray(colored[0].get_offsets())
        shown_modes = np.asarray(colored[0].get_array())
        actual_points = sorted((float(x), float(y), int(n))
                               for (x, y), n in zip(shown, shown_modes))
        expected_points = sorted((float(data.current_fraction[i]),
                                  float(data.pressure[i] * 0.001), int(data.mode[i]))
                                 for i in np.flatnonzero(data.unstable))
        np.testing.assert_allclose(actual_points, expected_points)
        labels = diagnostics["label_artists"]
        self.assertGreater(len(labels), 0)
        self.assertLessEqual(len(labels), 3)
        expected_labels = {
            (round(float(data.current_fraction[i]), 10),
             round(float(data.pressure[i] * 0.001), 10), int(data.mode[i]))
            for i in np.flatnonzero(data.unstable)
        }
        for label in labels:
            x, y = label.xy
            number = int(label.get_text().strip("$"))
            self.assertGreater(number, 0)
            self.assertIn((round(float(x), 10), round(float(y), 10), number), expected_labels)

    def test_all_stable_constant_and_degenerate_scans_render(self):
        scans = {
            "all_stable": [point(ip, ij, status="stable", gamma_max=0.0, n_max="")
                           for ip in range(3) for ij in range(3)],
            "constant_positive": [point(ip, ij, gamma_max=0.02, n_max=10)
                                  for ip in range(3) for ij in range(3)],
            "collinear": [point(0, ij) for ij in range(3)],
            "one_point": [point(0, 0)],
        }
        for name, rows in scans.items():
            with self.subTest(name=name):
                data = self.write_scan(rows)
                figure, diagnostics = plotter.plot_scan(data, plotter.PlotOptions(style="both"))
                figure.canvas.draw()
                self.assertGreaterEqual(len(figure.axes), 2)
                if name == "all_stable":
                    self.assertEqual(len(diagnostics["label_artists"]), 0)
                plt.close(figure)

    def test_experimental_star_uses_reference_case_physical_coordinates(self):
        for stable, swap, scale in ((False, False, 1.0), (True, False, 1.0),
                                    (False, True, 0.001)):
            with self.subTest(stable=stable, swap=swap, scale=scale):
                rows = [point(ip, ij) for ip in range(3) for ij in range(3)]
                # A baseline represented with floating-point roundoff must
                # still match; (1,1) denotes its input controls, not plot axes.
                rows[4].update(fpi=1.0000000000000002, fcur=0.9999999999999999,
                               p_ped=84500.0, i_ped_fraction=0.057)
                if stable:
                    rows[4].update(status="stable", gamma_max=0.0, n_max="")
                data = self.write_scan(rows)
                options = plotter.PlotOptions(style="both", swap_axes=swap,
                                              pressure_scale=scale, max_labels=0)
                figure, diagnostics = plotter.plot_scan(data, options)
                self.assertEqual(diagnostics["experimental_index"], 4)
                self.assertEqual(diagnostics["experimental_case"], rows[4]["case"])
                stars = diagnostics["experimental_artists"]
                self.assertEqual(len(stars), 2)
                expected = (0.057, 84500.0 * scale) if swap else (84500.0 * scale, 0.057)
                for star in stars:
                    np.testing.assert_allclose(star.get_offsets(), [expected])
                    self.assertIsNone(star.get_array())
                self.assertIsNot(stars[0].axes, stars[1].axes)
                legend_text = " ".join(text.get_text() for legend in figure.legends
                                       for text in legend.get_texts())
                self.assertIn("Experimental", legend_text)
                self.assertEqual(bool(data.stable[4]), stable)
                plt.close(figure)

    def test_experimental_controls_can_be_selected_or_hidden(self):
        rows = [point(ip, ij) for ip in range(3) for ij in range(3)]
        rows[0].update(fpi=1.0, fcur=1.0)
        rows[8].update(fpi=0.75, fcur=1.25)
        data = self.write_scan(rows)
        custom = plotter.PlotOptions(style="modes", experimental_fpi=0.75,
                                      experimental_fcur=1.25, max_labels=0)
        figure, diagnostics = plotter.plot_scan(data, custom)
        self.assertEqual(diagnostics["experimental_index"], 8)
        self.assertEqual(diagnostics["experimental_case"], rows[8]["case"])
        self.assertEqual(len(diagnostics["experimental_artists"]), 1)
        np.testing.assert_allclose(diagnostics["experimental_artists"][0].get_offsets(),
                                   [[rows[8]["p_ped"], rows[8]["i_ped_fraction"]]])
        plt.close(figure)
        hidden = plotter.PlotOptions(style="modes", show_experimental=False, max_labels=0)
        figure, diagnostics = plotter.plot_scan(data, hidden)
        self.assertIsNone(diagnostics["experimental_index"])
        self.assertIsNone(diagnostics["experimental_case"])
        self.assertEqual(diagnostics["experimental_artists"], [])
        self.assertFalse(any("experimental" in warning.lower()
                             for warning in diagnostics["warnings"]))
        self.assertFalse(any("Experimental" in text.get_text()
                             for legend in figure.legends for text in legend.get_texts()))
        # The CLI must expose the same controls as the programmatic API.
        args = plotter.make_parser().parse_args([
            "--experimental-fpi", "0.75", "--experimental-fcur", "1.25",
            "--no-experimental",
        ])
        self.assertEqual((args.experimental_fpi, args.experimental_fcur), (0.75, 1.25))
        self.assertFalse(args.show_experimental)

    def test_experimental_marker_does_not_guess_missing_or_ambiguous_cases(self):
        baseline = point(0, 0, fpi=1.0, fcur=1.0)
        other = point(1, 1, fpi=1.1, fcur=1.1)
        missing_fields = [field for field in FIELDS if field not in {"fpi", "fcur"}]
        no_controls = [{key: value for key, value in row.items() if key in missing_fields}
                       for row in (baseline, other)]
        scenarios = {
            "nearby_only": ([point(0, 0, fpi=0.999, fcur=1.0),
                             point(1, 1, fpi=1.0, fcur=1.001)], None),
            "control_columns_absent": (no_controls, missing_fields),
            "invalid_axes": ([dict(baseline, axes_valid=False), other], None),
            "missing_pressure": ([dict(baseline, p_ped=""), other], None),
            "duplicate_matches": ([baseline, dict(other, fpi=1.0, fcur=1.0)], None),
        }
        for name, (rows, fields) in scenarios.items():
            with self.subTest(name=name):
                data = self.write_scan(rows, fields)
                figure, diagnostics = plotter.plot_scan(
                    data, plotter.PlotOptions(style="modes", max_labels=0))
                self.assertIsNone(diagnostics["experimental_index"])
                self.assertIsNone(diagnostics["experimental_case"])
                self.assertEqual(diagnostics["experimental_artists"], [])
                self.assertTrue(any("experimental" in warning.lower()
                                    for warning in diagnostics["warnings"]))
                plt.close(figure)

    def test_experimental_equilibrium_is_marked_when_stability_is_unavailable(self):
        rows = [point(0, 0), point(1, 1, fpi=1.0, fcur=1.0, status="failed",
                                  execution_status="failed", gamma_max="", n_max="")]
        data = self.write_scan(rows)
        figure, diagnostics = plotter.plot_scan(
            data, plotter.PlotOptions(style="both", max_labels=0))
        self.assertEqual(diagnostics["experimental_index"], 1)
        self.assertEqual(len(diagnostics["experimental_artists"]), 2)
        self.assertFalse(data.usable[1])
        self.assertFalse(data.stable[1])
        self.assertTrue(np.isnan(data.gamma[1]))
        self.assertTrue(any("stability" in warning.lower()
                            for warning in diagnostics["warnings"]))
        experimental_legend = [text.get_text() for legend in figure.legends
                               for text in legend.get_texts()
                               if "Experimental" in text.get_text()]
        self.assertEqual(len(experimental_legend), 1)
        self.assertIn("unavailable", experimental_legend[0].lower())

    def test_cli_writes_png_and_pdf_without_display(self):
        rows = [point(ip, ij) for ip in range(4) for ij in range(4)]
        rows[0].update(status="stable", gamma_max=0.0, n_max="")
        rows[5].update(status="failed", execution_status="failed")
        self.write_scan(rows)
        output = self.work / "plots" / "edge diagram"
        result = subprocess.run(
            [sys.executable, str(PROJECT / "plot_edge_stability.py"),
             "--root", str(self.work), "--output", str(output),
             "--formats", "png", "pdf", "--dpi", "60", "--max-labels", "4",
             "--experimental-fpi", "0.6", "--experimental-fcur", "0.6"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("case_p002_j002", result.stdout)
        png = output.with_suffix(".png").read_bytes()
        pdf = output.with_suffix(".pdf").read_bytes()
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertGreater(len(png), 1000)
        self.assertGreater(len(pdf), 1000)


if __name__ == "__main__":
    unittest.main()
