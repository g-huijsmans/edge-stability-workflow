"""Integration checks for the pooled HELENA--MISHKA driver.

These tests run small stand-in executables, not the scientific codes.  Their
purpose is to exercise process isolation, real concurrency, failure handling,
and restart behaviour through the public command-line interface.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]
DRIVER = PROJECT / "edge_mhd.py"

FAKE_PROGRAM = r'''
import json
import os
from pathlib import Path
import re
import sys
import time

phase = "helena" if "helena" in Path(sys.argv[0]).name else "mishka"
if phase == "helena":
    text = Path("fort.10").read_text()
    values = {}
    for key in ("FPI", "FCUR", "NRMAP", "NPMAP"):
        value = re.search(r"\b" + key + r"\s*=\s*([+\-\d.eEdD]+)", text, re.I)
        if value is None:
            raise RuntimeError("missing input parameter " + key)
        values[key.lower()] = float(value.group(1).replace("D", "E").replace("d", "e"))
else:
    values = json.loads(Path("fort.12").read_text())

def event(kind):
    payload = dict(values, phase=phase, kind=kind, pid=os.getpid(),
                   timestamp=time.monotonic(), cwd=str(Path.cwd()))
    descriptor = os.open(os.environ["FAKE_EVENT_FILE"],
                         os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, (json.dumps(payload) + "\n").encode())
    finally:
        os.close(descriptor)

event("start")
time.sleep(float(os.environ.get("FAKE_DELAY", "0.10")))
if phase == "helena":
    Path("fort.20").write_text(
        "HELENA TEST EXECUTABLE\n"
        + os.environ.get("FAKE_HELENA_PREFIX", "")
        + os.environ.get("FAKE_FINAL_MARKER", "FINAL ITERATION, NR=201 NP=256\n")
        + " REST = " + os.environ.get("FAKE_REST", "1.0E-08") + " ITERATIONS : 5\n"
        "* I PSI S A B C D E BUSSAC *\n"
        "1 0.9 0.9486832980505138 0 0 0 0 0 6.0\n"
        "2 1.0 1.0 0 0 0 0 0 10.0\n"
        "* I, X, PSI, P, Q *\n"
        "1 -0.5 0.9 1.0E-3 4\n"
        "2 -1.0 1.0 0.0 4\n"
        "* R[m], S,P [Pa], Ne [10^19m^-3], Te [eV], Ti [eV] *\n"
        "2.2 0.9 0.9486832980505138 100000.0 6.0 800.0 800.0\n"
        "2.0 1.0 1.0 0.0 2.0 10.0 10.0\n"
        "END PROFILES\n")
    for channel, stream in (("STDOUT", sys.stdout), ("STDERR", sys.stderr)):
        print(os.environ.get("FAKE_HELENA_" + channel, ""),
              file=stream, end="", flush=True)
    if os.environ.get("FAKE_NO_FORT12") != "1":
        Path("fort.12").write_text(json.dumps(values))
    Path("fort.21").write_text("optional equilibrium data\n")
    missed = os.environ.get("FAKE_MISSED_MAPPINGS", "[]")
    missed_fpi = os.environ.get("FAKE_MISSED_FPI")
    affected = missed_fpi is None or abs(values["fpi"] - float(missed_fpi)) < 1e-10
    if affected and (missed == "all" or [int(values["nrmap"]), int(values["npmap"])] in json.loads(missed)):
        message = os.environ.get("FAKE_MISSED_MESSAGE", "NODE MISSED") + "\n"
        channel = os.environ.get("FAKE_MISSED_CHANNEL", "fort.20")
        if channel == "fort.20":
            with Path("fort.20").open("a") as output:
                output.write(message)
        elif channel == "stdout":
            print("FINAL ITERATION\n" + message, end="", flush=True)
        else:
            print("FINAL ITERATION\n" + message, file=sys.stderr, end="", flush=True)
        event("missed")
        time.sleep(float(os.environ.get("FAKE_MISSED_SLEEP", "0")))
        code = int(os.environ.get("FAKE_MISSED_RETURN_CODE", "0"))
        if code:
            event("failed")
            sys.exit(code)
    code = int(os.environ.get("FAKE_HELENA_RETURN_CODE", "0"))
    if code:
        event("failed")
        sys.exit(code)
else:
    namelist = Path("fort.10").read_text()
    modes = [abs(int(n)) for n in re.findall(r"\bNTOR\s*=\s*(-?\d+)", namelist, re.I)]
    iterations = os.environ.get("FAKE_MISHKA_ITERATIONS", "4")
    output = "".join(
        "INSTABILITY FOUND : -{} {} A B 1.0D-4 0.0\n".format(n, iterations)
        for n in modes)
    if os.environ.get("FAKE_MISHKA_NO_ROOTS") == "1":
        output = "MISHKA TEST EXECUTABLE\nFINISHED MODE SCAN\n"
    Path("fort.20").write_text(output)
    fail_fpi = os.environ.get("FAKE_FAIL_FPI")
    if fail_fpi is not None and abs(values["fpi"] - float(fail_fpi)) < 1e-10:
        flag = Path(os.environ["FAKE_FAIL_ONCE_FLAG"])
        try:
            descriptor = os.open(str(flag), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
            # A plausible output exists, but this execution failed.  It must
            # never be accepted as a completed numerical calculation.
            event("failed")
            sys.exit(9)
event("end")
'''


class PoolIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="edge pool tests ")
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.scan = self.work / "scan with spaces"
        self.events_path = self.work / "events.jsonl"
        self.helena = self.work / "fake_helena"
        self.mishka = self.work / "fake_mishka"
        for executable in (self.helena, self.mishka):
            executable.write_text("#!" + sys.executable + "\n" + FAKE_PROGRAM)
            executable.chmod(0o755)
        self.helena_template = self.work / "helena template"
        self.helena_template.write_text(
            "&PROFILE\n FPI = 1.0,\n FCUR = 1.0,\n&END\n"
            "&NUM NR=201, NP=256, NRMAP=401, NPMAP=513, NCHI=512, ERRCUR=1.e-6 &END\n"
            "&BALL NQB=1 &END\n")
        self.mishka_template = self.work / "mishka template"
        self.mishka_template.write_text(
            "&NEWRUN MODE=4, NTOR=-1, NSHIFT=1 &END\n&NEWLAN &END\n"
            "&NEWRUN MODE=4, NTOR=-2, NSHIFT=1 &END\n&NEWLAN &END\n"
            "&NEWRUN MODE=0 &END\n&NEWLAN &END\n")
        self.config = {
            "n_pressure": 2,
            "n_current": 2,
            "fpi_start": 1.4,
            "fpi_end": 0.4,
            "fcur_start": 1.4,
            "fcur_end": 0.4,
            "helena_template": str(self.helena_template),
            "mishka_template": str(self.mishka_template),
            "helena_executable": str(self.helena),
            "mishka_executable": str(self.mishka),
            "psi_ped_top": None,
            "extraction": {},
            "helena_success_pattern": "(?i)FINAL ITERATION",
            "helena_residual_tolerance": 1e-6,
            "case_timeout_seconds": None,
        }
        self.config_path = self.work / "scan_config.json"
        self.environment = dict(os.environ)
        # A developer may run the tests from inside a batch allocation.  The
        # integration fixture is deliberately an ordinary local execution.
        for key in tuple(self.environment):
            if key.startswith("SLURM_"):
                self.environment.pop(key)
        self.environment["FAKE_EVENT_FILE"] = str(self.events_path)
        self.environment["FAKE_DELAY"] = "0.10"

    def invoke(self, *arguments, success=True):
        result = subprocess.run(
            [sys.executable, str(DRIVER), *map(str, arguments)],
            cwd=self.work,
            env=self.environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def prepare(self):
        self.config_path.write_text(json.dumps(self.config))
        self.invoke("prepare", "--config", self.config_path, "--root", self.scan)

    def run_pool(self, *arguments, success=True):
        return self.invoke(
            "run", "--root", self.scan, "--workers", "2", *arguments,
            success=success,
        )

    def events(self):
        if not self.events_path.exists():
            return []
        return [json.loads(line) for line in self.events_path.read_text().splitlines()]

    def cases(self):
        return json.loads((self.scan / "manifest.json").read_text())["cases"]

    def statuses(self):
        result = []
        for case in self.cases():
            filename = self.scan / case["directory"] / "status.json"
            result.append(json.loads(filename.read_text()) if filename.exists() else None)
        return result

    def count_starts(self, phase):
        return sum(event["kind"] == "start" and event["phase"] == phase
                   for event in self.events())

    def test_pool_is_concurrent_bounded_and_isolated_and_resume_skips(self):
        self.prepare()
        self.run_pool()
        self.assertEqual([status["status"] for status in self.statuses()], ["complete"] * 4)
        self.assertEqual(self.count_starts("helena"), 4)
        self.assertEqual(self.count_starts("mishka"), 4)

        active = set()
        peak = 0
        active_directories = set()
        for event in sorted(self.events(), key=lambda event: event["timestamp"]):
            if event["kind"] == "start":
                self.assertNotIn(event["cwd"], active_directories)
                active.add(event["pid"])
                active_directories.add(event["cwd"])
                peak = max(peak, len(active))
            else:
                active.remove(event["pid"])
                active_directories.remove(event["cwd"])
        self.assertFalse(active)
        self.assertEqual(peak, 2, "Expected two concurrent, never oversubscribed workers")

        # The two stages must have used the same case's equilibrium.
        for phase in ("helena", "mishka"):
            pairs = {(round(event["fpi"], 10), round(event["fcur"], 10)) for event in self.events()
                     if event["phase"] == phase and event["kind"] == "start"}
            self.assertEqual(pairs, {(1.4, 1.4), (1.4, 0.4), (0.4, 1.4), (0.4, 0.4)})
        before = self.events_path.read_bytes()
        self.run_pool()
        self.assertEqual(self.events_path.read_bytes(), before)

    def test_failed_mishka_does_not_stop_neighbour_and_reuses_helena(self):
        self.config["n_current"] = 1
        self.environment["FAKE_FAIL_FPI"] = "1.4"
        self.environment["FAKE_FAIL_ONCE_FLAG"] = str(self.work / "failed once")
        self.prepare()
        self.run_pool(success=False)
        self.assertEqual(sorted(status["status"] for status in self.statuses()),
                         ["complete", "failed"])
        self.assertEqual(self.count_starts("helena"), 2)
        self.assertEqual(self.count_starts("mishka"), 2)
        self.run_pool()
        self.assertEqual([status["status"] for status in self.statuses()], ["complete"] * 2)
        self.assertEqual(self.count_starts("helena"), 2, "Completed equilibria should be reused")
        self.assertEqual(self.count_starts("mishka"), 3, "Only the failed spectrum should rerun")

    def test_helena_without_mapping_does_not_launch_mishka(self):
        self.config.update(n_pressure=1, n_current=1)
        self.environment["FAKE_NO_FORT12"] = "1"
        self.prepare()
        self.run_pool(success=False)
        self.assertEqual(self.statuses()[0]["status"], "failed")
        self.assertEqual(self.count_starts("helena"), 1)
        self.assertEqual(self.count_starts("mishka"), 0)

    def test_prepare_protects_existing_scan_when_template_changes(self):
        self.prepare()
        manifest_before = (self.scan / "manifest.json").read_bytes()
        self.helena_template.write_text(
            self.helena_template.read_text().replace("NR=201", "NR=401"))
        self.invoke("prepare", "--config", self.config_path, "--root", self.scan, success=False)
        self.assertEqual((self.scan / "manifest.json").read_bytes(), manifest_before)

    def test_parser_configuration_can_be_corrected_without_repeating_codes(self):
        self.config.update(n_pressure=1, n_current=1)
        self.prepare()
        self.run_pool()
        before = self.events_path.read_bytes()
        self.config["extraction"] = {"mishka_eigenvalue_columns": [5, 6]}
        self.config_path.write_text(json.dumps(self.config))
        self.run_pool("--config", self.config_path, success=False)
        self.assertEqual(self.statuses()[0]["status"], "incomplete")
        self.config["extraction"] = {"mishka_eigenvalue_columns": [7, 8]}
        self.config_path.write_text(json.dumps(self.config))
        self.run_pool("--config", self.config_path)
        self.assertEqual(self.statuses()[0]["status"], "complete")
        self.assertEqual(self.events_path.read_bytes(), before)

        # Selecting the pedestal directly in S is an extraction setting; the
        # existing equilibrium and mode calculations must remain reusable.
        manifest_before = (self.scan / "manifest.json").read_bytes()
        self.config.update(s_ped_top=0.95, psi_ped_top=None)
        self.config_path.write_text(json.dumps(self.config))
        self.run_pool("--config", self.config_path)
        self.assertEqual(self.statuses()[0]["status"], "complete")
        self.assertEqual(self.events_path.read_bytes(), before)
        self.assertEqual((self.scan / "manifest.json").read_bytes(), manifest_before)

    def test_no_converged_positive_roots_are_stable_with_old_configuration(self):
        self.config.update(n_pressure=1, n_current=1)
        self.config["extraction"] = {"mishka_accept_nonpositive_as_stable": False}
        self.environment["FAKE_MISHKA_ITERATIONS"] = "20"
        self.prepare()
        self.run_pool()
        state = self.statuses()[0]
        self.assertEqual(state["status"], "complete")
        spectrum = state["mishka_result"]
        self.assertEqual(spectrum["status"], "stable")
        self.assertTrue(spectrum["complete"])
        self.assertEqual(spectrum["gamma_max"], 0.0)
        self.assertEqual([mode["status"] for mode in spectrum["modes"]], ["stable"] * 2)
        self.assertEqual([mode["gamma"] for mode in spectrum["modes"]], [0.0] * 2)
        self.assertTrue(all(record["reason"] == "iteration_limit"
                            for mode in spectrum["modes"] for record in mode["records"]))

        # A previous extractor marked this completed executable run incomplete.
        # Reclassification must use its cached output without repeating either code.
        before = self.events_path.read_bytes()
        state["status"] = "incomplete"
        status_path = self.scan / self.cases()[0]["directory"] / "status.json"
        status_path.write_text(json.dumps(state))
        self.run_pool()
        updated = self.statuses()[0]
        self.assertEqual(updated["status"], "complete")
        self.assertEqual(updated["mishka_result"]["status"], "stable")
        self.assertEqual(updated["reused_stages"], ["helena", "mishka"])
        self.assertEqual(self.events_path.read_bytes(), before)

    def test_unconverged_helena_blocks_mishka_despite_success_exit(self):
        self.config.update(n_pressure=1, n_current=1)
        self.environment["FAKE_REST"] = "1.0E-02"
        self.prepare()
        self.run_pool(success=False)
        self.assertEqual(self.statuses()[0]["status"], "failed")
        self.assertEqual(self.count_starts("helena"), 1)
        self.assertEqual(self.count_starts("mishka"), 0)

    def test_no_instability_records_are_stable_and_cached_outputs_reextract(self):
        self.config.update(n_pressure=1, n_current=1, psi_ped_top=0.925)
        self.config["extraction"] = {"mishka_accept_nonpositive_as_stable": False}
        self.environment["FAKE_MISHKA_NO_ROOTS"] = "1"
        self.prepare()
        self.run_pool()
        state = self.statuses()[0]
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["mishka_result"]["status"], "stable")
        self.assertEqual(state["mishka_result"]["gamma_max"], 0.0)
        self.assertEqual(state["mishka_result"]["missing_modes"], [])
        before = self.events_path.read_bytes()

        # Reproduce a v3 checkpoint: both executable stages succeeded, but the
        # parser called the case incomplete because no positive-root lines exist.
        state["status"] = "incomplete"
        status_path = self.scan / self.cases()[0]["directory"] / "status.json"
        status_path.write_text(json.dumps(state))
        saved_checkpoint = status_path.read_bytes()
        collected = subprocess.run(
            [sys.executable, str(PROJECT / "extract_data.py"), "--root", str(self.scan)],
            cwd=self.work, env=self.environment, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertEqual(collected.returncode, 0, collected.stdout + collected.stderr)
        case = json.loads((self.scan / "data.json").read_text())["cases"][0]
        self.assertTrue(case["axes_valid"])
        self.assertEqual(case["status"], "stable")
        self.assertEqual(case["execution_status"], "complete")
        self.assertEqual(case["checkpoint_status"], "incomplete")
        self.assertEqual(case["mishka"]["gamma_max"], 0.0)
        self.assertEqual(self.events_path.read_bytes(), before)
        self.assertEqual(status_path.read_bytes(), saved_checkpoint)

        self.run_pool()
        self.assertEqual(self.statuses()[0]["status"], "complete")
        self.assertEqual(self.statuses()[0]["reused_stages"], ["helena", "mishka"])
        self.assertEqual(self.events_path.read_bytes(), before)

    def test_run_rejects_modified_prepared_input(self):
        self.config.update(n_pressure=1, n_current=1)
        self.prepare()
        case_input = self.scan / self.cases()[0]["directory"] / "helena_namelist"
        case_input.write_text(case_input.read_text().replace("NR=201", "NR=401"))
        self.run_pool(success=False)
        self.assertEqual(self.count_starts("helena"), 0)
        self.assertEqual(self.count_starts("mishka"), 0)

    def test_chunks_cover_every_case_exactly_once(self):
        self.config.update(n_pressure=3, n_current=2)
        self.prepare()
        for chunk in range(3):
            self.run_pool("--chunk-count", "3", "--chunk-index", str(chunk))
            self.assertEqual(self.count_starts("helena"), 2 * (chunk + 1))
        self.assertEqual(self.count_starts("mishka"), 6)
        self.assertEqual([status["status"] for status in self.statuses()], ["complete"] * 6)
        self.assertEqual(len({(event["fpi"], event["fcur"]) for event in self.events()
                              if event["phase"] == "helena" and event["kind"] == "start"}), 6)

    def test_missed_node_retries_relative_grid_and_reuses_accepted_mapping(self):
        self.config.update(n_pressure=1, n_current=1)
        self.environment["FAKE_MISSED_MAPPINGS"] = "[[401,513],[399,513]]"
        self.prepare()
        # A scan prepared by the preceding driver has no retry configuration.
        manifest_path = self.scan / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for key in ("helena_missed_node_pattern", "helena_mapping_retry_offsets"):
            manifest["config"].pop(key, None)
        manifest_path.write_text(json.dumps(manifest))
        case_dir = self.scan / self.cases()[0]["directory"]
        prepared = (case_dir / "helena_namelist").read_bytes()
        self.run_pool()
        stage = self.statuses()[0]["stages"]["helena"]
        self.assertEqual(stage["state"], "complete")
        self.assertEqual(stage["returncode"], 0)
        self.assertEqual(stage["mapping_values"], {"nrmap": 403, "npmap": 513})
        attempts = stage["attempts"]
        self.assertEqual([attempt["mapping_values"]["nrmap"] for attempt in attempts], [401, 399, 403])
        self.assertEqual([attempt["state"] for attempt in attempts], ["failed", "failed", "complete"])
        self.assertEqual(len({attempt["run_directory"] for attempt in attempts}), 3)
        for attempt in attempts:
            run_dir = case_dir / attempt["run_directory"]
            actual_input = (run_dir / "fort.10").read_bytes()
            expected_input = prepared.replace(b"NRMAP=401", b"NRMAP=" + str(attempt["mapping_values"]["nrmap"]).encode())
            self.assertEqual(actual_input, expected_input)
            self.assertEqual(attempt["input_sha256"], hashlib.sha256(actual_input).hexdigest())
            self.assertTrue((run_dir / "stdout.log").exists())
            self.assertTrue((run_dir / "stderr.log").exists())
        self.assertEqual((case_dir / "helena_namelist").read_bytes(), prepared)
        self.assertEqual(self.count_starts("helena"), 3)
        self.assertEqual(self.count_starts("mishka"), 1)
        mishka_start = next(event for event in self.events()
                            if event["phase"] == "mishka" and event["kind"] == "start")
        self.assertEqual((mishka_start["nrmap"], mishka_start["npmap"]), (403, 513))

        before = self.events_path.read_bytes()
        self.run_pool()
        self.assertEqual(self.events_path.read_bytes(), before)
        # Retry policy is not a physics-input change and must not invalidate an
        # already accepted mapping, including one obtained through a retry.
        self.config["helena_mapping_retry_offsets"] = []
        self.config_path.write_text(json.dumps(self.config))
        self.run_pool("--config", self.config_path)
        self.assertEqual(self.events_path.read_bytes(), before)

        # The actual modified input is part of the accepted attempt's identity.
        selected_input = case_dir / stage["run_directory"] / "fort.10"
        selected_input.write_text(selected_input.read_text() + "! changed after checkpoint\n")
        self.run_pool()
        self.assertEqual(self.count_starts("helena"), 6)
        self.assertEqual(self.count_starts("mishka"), 2)

    def test_missed_node_in_stdout_or_stderr_is_detected(self):
        self.config.update(n_pressure=1, n_current=1)
        self.environment["FAKE_MISSED_MAPPINGS"] = "[[401,513]]"
        for channel, message, returncode in (("stdout", "missed node", "0"),
                                            ("stderr", "Node Missed", "9")):
            with self.subTest(channel=channel):
                self.scan = self.work / ("scan " + channel)
                self.environment.update(FAKE_MISSED_CHANNEL=channel,
                                        FAKE_MISSED_MESSAGE=message,
                                        FAKE_MISSED_RETURN_CODE=returncode)
                before = self.count_starts("helena")
                self.prepare()
                self.run_pool()
                stage = self.statuses()[0]["stages"]["helena"]
                self.assertEqual(self.count_starts("helena") - before, 2)
                self.assertEqual(stage["mapping_values"], {"nrmap": 399, "npmap": 513})
                self.assertEqual(stage["attempts"][0]["returncode"], int(returncode))

    def test_early_missed_nodes_accept_and_reuse_clean_final_equilibrium(self):
        self.config.update(n_pressure=1, n_current=1)
        self.environment.update(
            FAKE_HELENA_PREFIX="ITERATION 2\nNODE MISSED\n",
            FAKE_HELENA_STDOUT="ITERATION 2\nmissed node\nFINAL ITERATION\nMapping complete\n",
            FAKE_HELENA_STDERR="ITERATION 2\nNode Missed\nfinal iteration\nMapping complete\n",
        )
        self.prepare()
        self.run_pool()
        state = self.statuses()[0]
        stage = state["stages"]["helena"]
        self.assertEqual(state["status"], "complete")
        self.assertEqual(stage["mapping_values"], {"nrmap": 401, "npmap": 513})
        self.assertEqual(len(stage["attempts"]), 1)
        self.assertFalse(stage["attempts"][0].get("missed_node", False))
        self.assertEqual(self.count_starts("helena"), 1)
        self.assertEqual(self.count_starts("mishka"), 1)
        case_dir = self.scan / self.cases()[0]["directory"]
        run_dir = case_dir / stage["run_directory"]
        self.assertIn("NODE MISSED", (run_dir / "fort.20").read_text())
        self.assertIn("missed node", (run_dir / "stdout.log").read_text())
        self.assertIn("Node Missed", (run_dir / "stderr.log").read_text())

        # Cached-stage validation must apply the same final-equilibrium rule.
        before = self.events_path.read_bytes()
        self.run_pool()
        updated = self.statuses()[0]
        self.assertEqual(updated["reused_stages"], ["helena", "mishka"])
        self.assertEqual(updated["stages"]["helena"]["run_directory"], stage["run_directory"])
        self.assertEqual(self.events_path.read_bytes(), before)

    def test_markerless_streams_do_not_inherit_fort20_final_marker(self):
        self.config.update(n_pressure=1, n_current=1)
        for channel in ("STDOUT", "STDERR"):
            with self.subTest(channel=channel):
                self.scan = self.work / ("scan markerless " + channel)
                for key in ("FAKE_HELENA_STDOUT", "FAKE_HELENA_STDERR"):
                    self.environment.pop(key, None)
                self.environment["FAKE_HELENA_" + channel] = "ITERATION 2\nNODE MISSED\n"
                helena_before = self.count_starts("helena")
                mishka_before = self.count_starts("mishka")
                self.prepare()
                self.run_pool()
                self.assertEqual(self.statuses()[0]["status"], "complete")
                self.assertEqual(self.count_starts("helena") - helena_before, 1)
                self.assertEqual(self.count_starts("mishka") - mishka_before, 1)

    def test_last_final_iteration_section_controls_mapping_retry(self):
        self.config.update(n_pressure=1, n_current=1)
        self.environment.update(
            FAKE_HELENA_PREFIX="FINAL ITERATION (earlier pass)\nNODE MISSED\n",
            FAKE_FINAL_MARKER="final iteration, NR=201 NP=256\n",
            FAKE_HELENA_STDOUT="FINAL ITERATION\nmissed node\nfinal iteration\nMapping complete\n",
            FAKE_HELENA_STDERR="FINAL ITERATION\nNode Missed\nfinal iteration\nMapping complete\n",
        )
        for name, failing_mappings, expected_attempts, expected_nrmap in (
            ("clean final section", "[]", 1, 401),
            ("final section missed node", "[[401,513]]", 2, 399),
        ):
            with self.subTest(case=name):
                self.scan = self.work / name
                self.environment["FAKE_MISSED_MAPPINGS"] = failing_mappings
                before = self.count_starts("helena")
                self.prepare()
                self.run_pool()
                stage = self.statuses()[0]["stages"]["helena"]
                self.assertEqual(stage["state"], "complete")
                self.assertEqual(len(stage["attempts"]), expected_attempts)
                self.assertEqual(stage["mapping_values"]["nrmap"], expected_nrmap)
                self.assertEqual(self.count_starts("helena") - before, expected_attempts)

    def test_early_missed_nodes_do_not_override_other_helena_failures(self):
        self.config.update(n_pressure=1, n_current=1)
        scenarios = (
            ("missing final header", {"FAKE_FINAL_MARKER": ""}, "success marker"),
            ("nonzero exit", {"FAKE_HELENA_RETURN_CODE": "9"}, "exited with status 9"),
            ("unconverged residual", {"FAKE_REST": "1.0E-02"}, "does not meet tolerance"),
            ("fatal diagnostic", {"FAKE_HELENA_PREFIX": "NODE MISSED\nFATAL other problem\n"},
             "reported a fatal error"),
        )
        for name, settings, expected_error in scenarios:
            with self.subTest(failure=name):
                self.scan = self.work / name
                for key in ("FAKE_FINAL_MARKER", "FAKE_HELENA_RETURN_CODE", "FAKE_REST"):
                    self.environment.pop(key, None)
                self.environment["FAKE_HELENA_PREFIX"] = "ITERATION 2\nNODE MISSED\n"
                self.environment.update(settings)
                before = self.count_starts("helena")
                self.prepare()
                self.run_pool(success=False)
                state = self.statuses()[0]
                self.assertEqual(state["status"], "failed")
                self.assertIn(expected_error, state["message"])
                attempts = state["stages"]["helena"]["attempts"]
                self.assertEqual(len(attempts), 1)
                self.assertFalse(attempts[0].get("missed_node", False))
                self.assertEqual(self.count_starts("helena") - before, 1)
                self.assertEqual(self.count_starts("mishka"), 0)

    def test_early_fatal_mapping_banner_accepts_extracts_and_reuses(self):
        self.config.update(n_pressure=1, n_current=1, psi_ped_top=0.925)
        self.environment["FAKE_HELENA_PREFIX"] = (
            "ITERATION 2\n FATAL NODE NOT FOUND : 9 10 0.9 1.2\n")
        self.prepare()
        self.run_pool()
        state = self.statuses()[0]
        stage = state["stages"]["helena"]
        self.assertEqual(state["status"], "complete")
        self.assertEqual(len(stage["attempts"]), 1)
        self.assertFalse(stage["attempts"][0].get("missed_node", False))
        self.assertEqual(self.count_starts("helena"), 1)
        self.assertEqual(self.count_starts("mishka"), 1)
        case_dir = self.scan / self.cases()[0]["directory"]
        self.assertIn("FATAL NODE NOT FOUND", (case_dir / "helena_output").read_text())

        # The independent extractor must use the same HELENA rule; otherwise
        # a successful pool run would still become a failed row in data.csv.
        collected = subprocess.run(
            [sys.executable, str(PROJECT / "extract_data.py"), "--root", str(self.scan)],
            cwd=self.work, env=self.environment, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertEqual(collected.returncode, 0, collected.stdout + collected.stderr)
        case = json.loads((self.scan / "data.json").read_text())["cases"][0]
        self.assertEqual(case["status"], "unstable")
        self.assertEqual(case["execution_status"], "complete")
        self.assertTrue(case["axes_valid"])
        self.assertAlmostEqual(case["p_ped"], 75000.0)
        self.assertEqual(case["pressure_unit"], "Pa")
        self.assertAlmostEqual(case["i_ped_fraction"], 0.3)
        self.assertFalse(any("fatal" in message.lower() for message in case["errors"]))

        before = self.events_path.read_bytes()
        self.run_pool()
        updated = self.statuses()[0]
        self.assertEqual(updated["reused_stages"], ["helena", "mishka"])
        self.assertEqual(updated["stages"]["helena"]["run_directory"], stage["run_directory"])
        self.assertEqual(self.events_path.read_bytes(), before)

    def test_secondary_fatal_mapping_banners_do_not_override_clean_equilibrium(self):
        self.config.update(n_pressure=1, n_current=1)
        for channel in ("STDOUT", "STDERR"):
            for own_marker in (False, True):
                with self.subTest(channel=channel, own_marker=own_marker):
                    self.scan = self.work / ("fatal banner " + channel + str(own_marker))
                    for key in ("FAKE_HELENA_STDOUT", "FAKE_HELENA_STDERR"):
                        self.environment.pop(key, None)
                    text = "ITERATION 2\nFATAL NODE NOT FOUND : 9 10 0.9 1.2\n"
                    if own_marker:
                        text += "FINAL ITERATION\nMapping complete\n"
                    self.environment["FAKE_HELENA_" + channel] = text
                    helena_before = self.count_starts("helena")
                    mishka_before = self.count_starts("mishka")
                    self.prepare()
                    self.run_pool()
                    self.assertEqual(self.statuses()[0]["status"], "complete")
                    self.assertEqual(self.count_starts("helena") - helena_before, 1)
                    self.assertEqual(self.count_starts("mishka") - mishka_before, 1)
                    before = self.events_path.read_bytes()
                    self.run_pool()
                    self.assertEqual(self.statuses()[0]["reused_stages"], ["helena", "mishka"])
                    self.assertEqual(self.events_path.read_bytes(), before)

        # Without a final section in the authoritative output, an unmarked
        # secondary FATAL mapping message cannot be waived. Disable the usual
        # success-marker requirement to isolate this diagnostic safeguard.
        self.scan = self.work / "secondary fatal without final equilibrium"
        self.config["helena_success_pattern"] = None
        self.environment.pop("FAKE_HELENA_STDERR", None)
        self.environment.update(
            FAKE_FINAL_MARKER="",
            FAKE_HELENA_STDOUT="FATAL NODE NOT FOUND : 9 10 0.9 1.2\n",
        )
        helena_before = self.count_starts("helena")
        mishka_before = self.count_starts("mishka")
        self.prepare()
        self.run_pool(success=False)
        state = self.statuses()[0]
        self.assertIn("reported a fatal error", state["message"])
        self.assertIn("stdout.log:1", state["message"])
        self.assertEqual(self.count_starts("helena") - helena_before, 1)
        self.assertEqual(self.count_starts("mishka"), mishka_before)

    def test_final_node_not_found_retries_with_legacy_configured_pattern(self):
        self.config.update(
            n_pressure=1, n_current=1,
            helena_missed_node_pattern=r"(?i)\b(?:node\s+missed|missed\s+node)\b",
        )
        self.environment.update(
            FAKE_MISSED_MAPPINGS="[[401,513]]",
            FAKE_MISSED_MESSAGE="FATAL NODE NOT FOUND : 9 10 0.9 1.2",
        )
        for channel in ("fort.20", "stdout", "stderr"):
            with self.subTest(channel=channel):
                self.scan = self.work / ("node not found " + channel)
                self.environment["FAKE_MISSED_CHANNEL"] = channel
                before = self.count_starts("helena")
                self.prepare()
                self.run_pool()
                state = self.statuses()[0]
                stage = state["stages"]["helena"]
                self.assertEqual(state["status"], "complete")
                self.assertEqual(self.count_starts("helena") - before, 2)
                self.assertEqual([attempt["mapping_values"]["nrmap"]
                                  for attempt in stage["attempts"]], [401, 399])
                self.assertTrue(stage["attempts"][0]["missed_node"])
                self.assertEqual(stage["attempts"][0]["returncode"], 0)
                self.assertEqual(stage["mapping_values"], {"nrmap": 399, "npmap": 513})

    def test_real_fatal_diagnostics_report_file_line_and_text(self):
        self.config.update(n_pressure=1, n_current=1)
        cases = (
            ("unrelated early fatal", "FAKE_HELENA_PREFIX",
             "NODE MISSED\nFATAL other problem\n", "fort.20", 3, "FATAL other problem"),
            ("stdout fatal", "FAKE_HELENA_STDOUT",
             "ordinary log line\nFATAL other problem\n", "stdout.log", 2, "FATAL other problem"),
            ("stderr runtime", "FAKE_HELENA_STDERR",
             "ordinary log line\nFortran runtime error: invalid bounds\n", "stderr.log", 2,
             "Fortran runtime error: invalid bounds"),
            ("mapping and runtime same line", "FAKE_HELENA_PREFIX",
             "NODE MISSED; Fortran runtime error: invalid bounds\n", "fort.20", 2,
             "NODE MISSED; Fortran runtime error: invalid bounds"),
            ("two fatal messages same line", "FAKE_HELENA_PREFIX",
             "FATAL NODE NOT FOUND; FATAL other problem\n", "fort.20", 2,
             "FATAL NODE NOT FOUND; FATAL other problem"),
            ("unrelated fatal coexists with mapping warning", "FAKE_HELENA_PREFIX",
             "FATAL unrelated solver error; NODE MISSED\n", "fort.20", 2,
             "FATAL unrelated solver error; NODE MISSED"),
        )
        for name, key, text, filename, line_number, diagnostic in cases:
            with self.subTest(case=name):
                self.scan = self.work / name
                for setting in ("FAKE_HELENA_PREFIX", "FAKE_HELENA_STDOUT", "FAKE_HELENA_STDERR"):
                    self.environment.pop(setting, None)
                self.environment[key] = text
                before = self.count_starts("helena")
                self.prepare()
                self.run_pool(success=False)
                state = self.statuses()[0]
                self.assertEqual(state["status"], "failed")
                self.assertIn("reported a fatal error", state["message"])
                self.assertIn(filename + ":" + str(line_number), state["message"])
                self.assertIn(diagnostic, state["message"])
                self.assertEqual(self.count_starts("helena") - before, 1)
                self.assertEqual(self.count_starts("mishka"), 0)
                self.assertFalse(state["stages"]["helena"]["attempts"][0].get("missed_node", False))

    def test_custom_fatal_pattern_cannot_reject_early_mapping_warning(self):
        self.config.update(
            n_pressure=1, n_current=1,
            fatal_pattern=r"(?i)\bFATAL\b|NODE\s+MISSED|forrtl:\s*severe|Fortran runtime error|Segmentation fault",
        )
        self.environment.update(
            FAKE_HELENA_PREFIX="ITERATION 2\nNODE MISSED\n",
            FAKE_HELENA_STDOUT="ITERATION 2\nNODE MISSED\n",
            FAKE_HELENA_STDERR="NODE MISSED\nFINAL ITERATION\nMapping complete\n",
        )
        self.prepare()
        self.run_pool()
        self.assertEqual(self.statuses()[0]["status"], "complete")
        self.assertEqual(self.count_starts("helena"), 1)
        self.assertEqual(self.count_starts("mishka"), 1)
        before = self.events_path.read_bytes()
        self.run_pool()
        self.assertEqual(self.statuses()[0]["reused_stages"], ["helena", "mishka"])
        self.assertEqual(self.events_path.read_bytes(), before)

    def test_missed_node_retry_is_bounded_and_can_be_disabled(self):
        self.config.update(n_pressure=1, n_current=1)
        self.environment["FAKE_MISSED_MAPPINGS"] = "all"
        policies = (
            ("bounded", {}, 3),
            ("empty list", {"helena_mapping_retry_offsets": []}, 1),
            ("zero count", {"helena_mapping_retry_offsets": None, "helena_max_retries": 0}, 1),
        )
        for name, settings, expected_attempts in policies:
            with self.subTest(policy=name):
                self.scan = self.work / ("scan " + name)
                self.config.update(settings)
                before = self.count_starts("helena")
                self.prepare()
                self.run_pool(success=False)
                state = self.statuses()[0]
                self.assertEqual(state["status"], "failed")
                self.assertEqual(state["stages"]["helena"]["state"], "failed")
                self.assertEqual(len(state["stages"]["helena"]["attempts"]), expected_attempts)
                self.assertEqual(self.count_starts("helena") - before, expected_attempts)
                self.assertEqual(self.count_starts("mishka"), 0)

    def test_retry_step_and_count_override_old_scan_without_repeating_good_cases(self):
        self.config.update(n_pressure=2, n_current=1,
                           helena_mapping_retry_offsets=[{"nrmap": -2, "npmap": 0},
                                                         {"nrmap": 2, "npmap": 0}])
        self.environment.update(
            FAKE_MISSED_FPI="1.4",
            FAKE_MISSED_MAPPINGS="[[401,513],[399,513],[403,513],[397,513],[405,513],[395,513]]",
        )
        self.prepare()
        # Model a v5.0 manifest with its explicit two-retry policy and no simple
        # step/count controls. Changing runtime policy must not need preparation.
        manifest_path = self.scan / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for key in ("helena_nrmap_step", "helena_max_retries"):
            manifest["config"].pop(key, None)
        manifest_path.write_text(json.dumps(manifest))
        manifest_bytes = manifest_path.read_bytes()
        prepared = {case["id"]: (self.scan / case["directory"] / "helena_namelist").read_bytes()
                    for case in self.cases()}

        self.run_pool(success=False)
        self.assertEqual([state["status"] for state in self.statuses()], ["failed", "complete"])
        self.assertEqual(self.count_starts("helena"), 4)
        self.assertEqual(self.count_starts("mishka"), 1)
        previous_good = self.statuses()[1]["stages"]

        self.config.update(helena_nrmap_step=2, helena_max_retries=6,
                           helena_mapping_retry_offsets=None)
        self.config_path.write_text(json.dumps(self.config))
        self.run_pool("--config", self.config_path)
        states = self.statuses()
        self.assertEqual([state["status"] for state in states], ["complete", "complete"])
        self.assertEqual(states[0]["stages"]["helena"]["mapping_values"], {"nrmap": 407, "npmap": 513})
        for code in ("helena", "mishka"):
            self.assertEqual(states[1]["stages"][code]["run_directory"], previous_good[code]["run_directory"])
        affected_starts = [int(event["nrmap"]) for event in self.events()
                           if event["kind"] == "start" and event["phase"] == "helena"
                           and abs(event["fpi"] - 1.4) < 1e-10]
        self.assertEqual(affected_starts, [401, 399, 403, 401, 399, 403, 397, 405, 395, 407])
        self.assertEqual(self.count_starts("helena"), 11)
        self.assertEqual(self.count_starts("mishka"), 2)
        last_mishka = [event for event in self.events()
                       if event["kind"] == "start" and event["phase"] == "mishka"][-1]
        self.assertEqual(last_mishka["nrmap"], 407)
        self.assertEqual(manifest_path.read_bytes(), manifest_bytes)
        for case in self.cases():
            self.assertEqual((self.scan / case["directory"] / "helena_namelist").read_bytes(),
                             prepared[case["id"]])

        # A later policy change must also preserve the newly recovered case.
        before = self.events_path.read_bytes()
        self.config.update(helena_nrmap_step=4, helena_max_retries=0)
        self.config_path.write_text(json.dumps(self.config))
        self.run_pool("--config", self.config_path)
        self.assertEqual(self.events_path.read_bytes(), before)

    def test_configured_npmap_retry_changes_only_selected_parameter(self):
        self.config.update(n_pressure=1, n_current=1,
                           helena_mapping_retry_offsets=[{"nrmap": 0, "npmap": -256}])
        self.environment["FAKE_MISSED_MAPPINGS"] = "[[401,513]]"
        self.prepare()
        case_dir = self.scan / self.cases()[0]["directory"]
        prepared = (case_dir / "helena_namelist").read_bytes()
        self.run_pool()
        stage = self.statuses()[0]["stages"]["helena"]
        self.assertEqual(stage["mapping_values"], {"nrmap": 401, "npmap": 257})
        actual = (case_dir / stage["run_directory"] / "fort.10").read_bytes()
        self.assertEqual(actual, prepared.replace(b"NPMAP=513", b"NPMAP=257"))
        self.assertEqual((case_dir / "helena_namelist").read_bytes(), prepared)
        mishka_start = next(event for event in self.events()
                            if event["phase"] == "mishka" and event["kind"] == "start")
        self.assertEqual((mishka_start["nrmap"], mishka_start["npmap"]), (401, 257))

    def test_timeout_with_missed_node_marker_is_not_retried(self):
        self.config.update(n_pressure=1, n_current=1)
        self.environment.update(FAKE_MISSED_MAPPINGS="all", FAKE_DELAY="0",
                                FAKE_MISSED_SLEEP="5")
        self.prepare()
        self.run_pool("--timeout-seconds", "0.25", success=False)
        self.assertEqual(self.statuses()[0]["status"], "failed")
        self.assertEqual(self.count_starts("helena"), 1)
        self.assertEqual(self.count_starts("mishka"), 0)
        self.assertTrue(any(event["kind"] == "missed" for event in self.events()))

    def test_legacy_cached_missed_mapping_is_rejected(self):
        self.config.update(n_pressure=1, n_current=1)
        self.prepare()
        self.run_pool()
        case_dir = self.scan / self.cases()[0]["directory"]
        status_path = case_dir / "status.json"
        state = self.statuses()[0]
        stage = state["stages"]["helena"]
        # Reconstruct the cache identity produced by the pre-retry driver.
        frozen = json.loads((self.scan / "manifest.json").read_text())["config"]
        old_recipe = {"input_sha256": self.cases()[0]["helena_input_sha256"],
                      "executable": stage["executable"], "equilibrium_files": None,
                      "validation": {key: frozen.get(key) for key in (
                          "helena_success_pattern", "helena_residual_tolerance",
                          "fatal_pattern", "helena_mapping_files")}}
        stage["signature"] = hashlib.sha256(json.dumps(old_recipe, sort_keys=True).encode()).hexdigest()
        for key in ("input_sha256", "mapping_values", "attempts"):
            stage.pop(key, None)
        status_path.write_text(json.dumps(state))
        before = self.events_path.read_bytes()
        self.run_pool()
        self.assertEqual(self.events_path.read_bytes(), before, "Valid legacy cache should be reused")

        # An older runner could accept a mapping despite this diagnostic.
        state = self.statuses()[0]
        stage = state["stages"]["helena"]
        output = case_dir / stage["run_directory"] / "fort.20"
        output.write_text(output.read_text() + "NODE MISSED\n")
        stage["outputs"]["fort.20"] = hashlib.sha256(output.read_bytes()).hexdigest()
        status_path.write_text(json.dumps(state))
        self.environment["FAKE_MISSED_MAPPINGS"] = "[[401,513]]"
        self.run_pool()
        updated = self.statuses()[0]
        self.assertEqual(updated["status"], "complete")
        self.assertEqual(updated["stages"]["helena"]["mapping_values"], {"nrmap": 399, "npmap": 513})
        self.assertEqual(self.count_starts("mishka"), 2)
        last_mishka = [event for event in self.events()
                       if event["phase"] == "mishka" and event["kind"] == "start"][-1]
        self.assertEqual(last_mishka["nrmap"], 399)


if __name__ == "__main__":
    unittest.main()
