#!/usr/bin/env python3
"""Prepare and run independent HELENA -> MISHKA cases in a local worker pool.

Original scan: Guido Huijsmans, ITER Organization, 11 November 2011.
Python 3 pool implementation, December 2026. Standard library only, Linux/POSIX.
This program launches no batch jobs. Run its pool inside an allocated Slurm job.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
if str(SCRIPT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIRECTORY))

SCHEMA_VERSION = 1
DRIVER_VERSION = "5.4"
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?"
DEFAULTS = {
    "n_pressure": 21, "n_current": 21,
    "fpi_start": 1.4, "fpi_end": 0.4,
    "fcur_start": 1.4, "fcur_end": 0.4,
    "helena_template": "helena_namelist",
    "mishka_template": "mishka_namelist",
    "helena_executable": "$HOME/helena/hel12a/hel12a",
    "mishka_executable": "$HOME/mishka/mishka1_fast",
    "psi_ped_top": None,
    "s_ped_top": None,
    "case_timeout_seconds": None,
    "helena_success_pattern": r"(?i)FINAL ITERATION",
    "helena_residual_tolerance": 1e-6,
    "fatal_pattern": r"(?i)\bFATAL\b|forrtl:\s*severe|Fortran runtime error|Segmentation fault",
    "helena_mapping_files": ["fort.12", "fort.21"],
    "helena_missed_node_pattern": r"(?i)\b(?:node\s+missed|missed\s+node)\b",
    "helena_nrmap_step": 2,
    "helena_max_retries": 2,
    # None generates offsets from step/count. A list retains the version-5.0
    # explicit-offset interface; [] disables retries in that mode.
    "helena_mapping_retry_offsets": None,
    "extraction": {},
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_unix_text(path, text):
    # Path.write_text(newline=...) is unavailable on Python 3.9.
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".json_", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@contextmanager
def lock_file(path):
    """Advisory lock, released by the OS even when a batch job is killed."""
    with Path(path).open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return result


def validate_mapping_retry_settings(config):
    pattern = config["helena_missed_node_pattern"]
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("helena_missed_node_pattern must be a nonempty regular expression.")
    re.compile(pattern)
    step = config["helena_nrmap_step"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("helena_nrmap_step must be a positive integer.")
    count = config["helena_max_retries"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("helena_max_retries must be a nonnegative integer (excluding the original attempt).")
    offsets = config["helena_mapping_retry_offsets"]
    if offsets is None:
        # Preserve None in saved configurations so changing the step/count on
        # resume cannot be masked by a previously generated explicit list.
        return
    if not isinstance(offsets, list):
        raise ValueError("helena_mapping_retry_offsets must be null or a list of nrmap/npmap offset objects.")
    normalised, seen = [], set()
    for offset in offsets:
        if not isinstance(offset, dict) or set(offset) - {"nrmap", "npmap"}:
            raise ValueError("Each HELENA retry offset must contain only nrmap and/or npmap.")
        pair = tuple(offset.get(name, 0) for name in ("nrmap", "npmap"))
        if any(isinstance(value, bool) or not isinstance(value, int) for value in pair):
            raise ValueError("HELENA nrmap and npmap retry offsets must be integers.")
        if pair == (0, 0) or pair in seen:
            raise ValueError("HELENA retry offsets must be nonzero and distinct; the original input runs first.")
        seen.add(pair)
        normalised.append(dict(zip(("nrmap", "npmap"), pair)))
    config["helena_mapping_retry_offsets"] = normalised


def resolve_mapping_retry_offsets(config):
    """Return the finite retry schedule, with every offset relative to the original input."""
    explicit = config.get("helena_mapping_retry_offsets")
    if explicit is not None:
        return explicit
    step = config.get("helena_nrmap_step", DEFAULTS["helena_nrmap_step"])
    count = config.get("helena_max_retries", DEFAULTS["helena_max_retries"])
    return [
        {"nrmap": (-1 if index % 2 == 0 else 1) * (index // 2 + 1) * step, "npmap": 0}
        for index in range(count)
    ]


def load_config(path):
    supplied = read_json(path)
    if not isinstance(supplied, dict):
        raise ValueError("The scan configuration must be a JSON object.")
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(unknown)))
    config = dict(DEFAULTS, **supplied)
    for key in ("n_pressure", "n_current"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(key + " must be a positive integer.")
    for key in ("fpi_start", "fpi_end", "fcur_start", "fcur_end"):
        if not math.isfinite(float(config[key])):
            raise ValueError(key + " must be finite.")
    for key in ("psi_ped_top", "s_ped_top"):
        top = config[key]
        if top is not None and (
                isinstance(top, bool) or not isinstance(top, (int, float))
                or not math.isfinite(top) or not 0 < top < 1):
            raise ValueError(key + " must be null or a finite number strictly between 0 and 1.")
    if config["psi_ped_top"] is not None and config["s_ped_top"] is not None:
        raise ValueError("Set only one of psi_ped_top and s_ped_top; leave the other null.")
    for key in ("case_timeout_seconds", "helena_residual_tolerance"):
        if config[key] is not None:
            positive_float(config[key])
    for key in ("fatal_pattern", "helena_success_pattern"):
        if config[key]:
            re.compile(config[key])
    files = config["helena_mapping_files"]
    if (not isinstance(files, list) or "fort.12" not in files
            or any(not isinstance(s, str) or Path(s).name != s or s in ("", ".", "..") for s in files)):
        raise ValueError("helena_mapping_files must contain simple filenames, including fort.12.")
    if not isinstance(config["extraction"], dict):
        raise ValueError("extraction must be a JSON object.")
    validate_mapping_retry_settings(config)
    return config


def resolve_input(value, base):
    path = Path(os.path.expandvars(value)).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def replace_scalar(text, name, value):
    """Replace exactly one active scalar assignment; preserve comments and tables."""
    pattern = re.compile(r"(?i)(?<![A-Za-z0-9_])(" + re.escape(name)
                         + r"\s*=\s*)" + NUMBER + r"(?![A-Za-z0-9_.])")
    count = 0
    lines = []
    for line in text.splitlines(keepends=True):
        code, separator, comment = line.partition("!")
        code, found = pattern.subn(lambda m: m.group(1) + format(value, ".12g"), code)
        count += found
        lines.append(code + separator + comment)
    if count != 1:
        raise ValueError("Expected exactly one active %s assignment; found %d." % (name, count))
    return "".join(lines)


def read_positive_integer_scalar(text, name):
    code = "\n".join(line.split("!", 1)[0] for line in text.splitlines())
    pattern = re.compile(r"(?i)(?<![A-Za-z0-9_])" + re.escape(name)
                         + r"\s*=\s*(" + NUMBER + r")(?![A-Za-z0-9_.])")
    matches = pattern.findall(code)
    if len(matches) != 1:
        raise ValueError("Expected exactly one active %s assignment for a mapping retry; found %d."
                         % (name, len(matches)))
    value = float(matches[0].replace("D", "E").replace("d", "e"))
    if not math.isfinite(value) or value < 1 or value != int(value):
        raise ValueError(name + " must be a positive integer for a mapping retry.")
    return int(value)


def mapping_values(text):
    values = {}
    for name in ("nrmap", "npmap"):
        try:
            values[name] = read_positive_integer_scalar(text, name.upper())
        except ValueError:
            # Missing optional metadata must not prevent the original run.
            values[name] = None
    return values


def mapping_retry_input(original, offset):
    text = original
    for name in ("nrmap", "npmap"):
        delta = offset.get(name, 0)
        if delta:
            value = read_positive_integer_scalar(original, name.upper()) + delta
            if value < 1:
                raise ValueError("HELENA mapping retry would set %s to %d; it must stay positive."
                                 % (name.upper(), value))
            text = replace_scalar(text, name.upper(), value)
    return text


def toroidal_modes(text):
    code = "\n".join(line.split("!", 1)[0] for line in text.splitlines())
    modes = list(dict.fromkeys(abs(int(n)) for n in re.findall(r"(?i)\bNTOR\s*=\s*([+-]?\d+)", code)))
    if not modes or 0 in modes:
        raise ValueError("MISHKA namelist must contain nonzero integer NTOR assignments.")
    return modes


def sequence(start, end, size):
    return [float(start) if size == 1 else float(start) + (float(end) - float(start)) * i / (size - 1)
            for i in range(size)]


def safe_case_dir(root, case):
    directory = (root / case["directory"]).resolve()
    if not directory.is_relative_to(root) or directory == root:
        raise ValueError("Case directory escapes the scan root: " + case["directory"])
    return directory


def check_inputs(root, manifest):
    for case in manifest["cases"]:
        directory = safe_case_dir(root, case)
        for code in ("helena", "mishka"):
            path = directory / (code + "_namelist")
            if not path.is_file() or digest(path) != case[code + "_input_sha256"]:
                raise ValueError("Prepared input changed or is missing: %s. Prepare a new scan root for changed physics inputs." % path)


def prepare(args):
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    originals = {code: resolve_input(config[code + "_template"], config_path.parent)
                 for code in ("helena", "mishka")}
    texts = {code: path.read_text(encoding="utf-8") for code, path in originals.items()}
    modes = toroidal_modes(texts["mishka"])
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    setup_signature = signature({"config": config, "templates": texts})
    with lock_file(root / ".prepare.lock"):
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            old = read_json(manifest_path)
            if old.get("setup_signature") != setup_signature:
                raise ValueError("This scan root already contains a different scan. Use a new --root; existing results were preserved.")
            check_inputs(root, old)
            print("Already prepared: %d cases in %s" % (len(old["cases"]), root))
            return 0
        (root / "templates").mkdir(exist_ok=True)
        for code, text in texts.items():
            write_unix_text(root / "templates" / (code + "_namelist"), text)
        cases = []
        for ip, fpi in enumerate(sequence(config["fpi_start"], config["fpi_end"], config["n_pressure"])):
            for ij, fcur in enumerate(sequence(config["fcur_start"], config["fcur_end"], config["n_current"])):
                case_id = "case_p%03d_j%03d" % (ip, ij)
                directory = root / case_id
                directory.mkdir(exist_ok=True)
                helena = replace_scalar(replace_scalar(texts["helena"], "FPI", fpi), "FCUR", fcur)
                generated = {"helena": helena, "mishka": texts["mishka"]}
                case = {"id": case_id, "directory": case_id, "fpi": fpi, "fcur": fcur, "expected_modes": modes}
                for code, text in generated.items():
                    path = directory / (code + "_namelist")
                    if path.exists() and path.read_text(encoding="utf-8") != text:
                        raise ValueError("Refusing to overwrite an existing different input: " + str(path))
                    write_unix_text(path, text)
                    case[code + "_input_sha256"] = digest(path)
                cases.append(case)
        # Relative executable paths in the configuration are relative to its file.
        runtime_config = dict(config)
        for key in ("helena_executable", "mishka_executable"):
            value = config[key]
            if "/" in value and not value.startswith(("/", "~", "$")):
                runtime_config[key] = str((config_path.parent / value).resolve())
        manifest = {"schema_version": SCHEMA_VERSION, "created_at": now(),
                    "setup_signature": setup_signature, "config": runtime_config,
                    "expected_modes": modes, "cases": cases}
        atomic_json(manifest_path, manifest)
        atomic_json(root / "scan_config.json", runtime_config)
    print("Prepared %d equilibria x %d requested modes in %s" % (len(cases), len(modes), root))
    print("No jobs submitted. Next: sbatch job_master %s" % args.root)
    if config["psi_ped_top"] is None and config["s_ped_top"] is None:
        print("Pedestal top is unset. Supply --s-ped-top or --psi-ped-top to extract_data.py before extracting axes.")
    return 0


def executable_info(value):
    expanded = os.path.expandvars(os.path.expanduser(value))
    path = Path(expanded).resolve() if "/" in expanded else Path(shutil.which(expanded) or expanded).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("Executable not found or not executable: " + str(path))
    return {"path": str(path), "sha256": digest(path)}


def publish_output(source, target):
    """Publish a copy while retaining the complete attempt directory."""
    source, target = Path(source), Path(target)
    temporary = target.with_name("." + target.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def remove_aliases(directory, names):
    for name in names:
        path = directory / name
        if path.is_file() or path.is_symlink():
            path.unlink()


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def execute(executable, directory, timeout, stop):
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["MKL_DYNAMIC"] = "FALSE"
    start = time.monotonic()
    with (directory / "stdout.log").open("wb") as stdout, (directory / "stderr.log").open("wb") as stderr:
        process = subprocess.Popen([executable], cwd=directory, env=env, stdout=stdout,
                                   stderr=stderr, start_new_session=True)
        while True:
            try:
                code = process.wait(timeout=0.2)
                return code, time.monotonic() - start
            except subprocess.TimeoutExpired:
                if stop.is_set():
                    stop_process(process)
                    raise RuntimeError("Interrupted; this stage can be resumed.")
                if timeout is not None and time.monotonic() - start >= timeout:
                    stop_process(process)
                    raise RuntimeError("Executable exceeded timeout of %g seconds." % timeout)


def stage_texts(directory):
    """Yield separate output streams with their paths, preserving provenance."""
    for name in ("fort.20", "stdout.log", "stderr.log"):
        path = directory / name
        if path.is_file():
            yield path, path.read_text(encoding="utf-8", errors="replace")


class HelenaMissedNodeError(ValueError):
    """HELENA reported a missed node in its final equilibrium mapping."""


class HelenaFatalError(ValueError):
    """A HELENA fatal diagnostic remains after filtering early mapping messages."""


def diagnostic_line(text, position):
    """Return a one-based line number and its text for an output match."""
    start = text.rfind("\n", 0, position) + 1
    end = text.find("\n", position)
    return text.count("\n", 0, position) + 1, text[start:end if end >= 0 else None].strip()


def reject_missed_node(directory, config):
    """Reject missed nodes only after the last FINAL ITERATION in the same log.

    Intermediate-iteration messages do not invalidate a clean final mapping.
    The three files are independent streams: their concatenation is not a time
    sequence, so a marker in fort.20 cannot establish when stdout/stderr text
    was emitted. Streams without their own final marker are excluded from this
    diagnostic check; ordinary execution and convergence checks still apply.
    """
    from extract_data import HELENA_MAPPING_NODE_PATTERN, helena_final_start

    # Keep built-in mapping diagnostics active with older configurations whose
    # custom regex mentions only NODE MISSED and omits FATAL NODE NOT FOUND.
    pattern = re.compile(config.get("helena_missed_node_pattern", DEFAULTS["helena_missed_node_pattern"]))
    for path, text in stage_texts(directory):
        final_start = helena_final_start(text)
        if final_start is None:
            continue
        final_text = text[final_start:]
        matches = [match for regex in (HELENA_MAPPING_NODE_PATTERN, pattern)
                   if (match := regex.search(final_text)) is not None]
        if matches:
            match = min(matches, key=lambda item: item.start())
            line, detail = diagnostic_line(text, final_start + match.start())
            raise HelenaMissedNodeError(
                "HELENA reported a missed node after the last FINAL ITERATION; "
                "mapping rejected at %s:%d: %s" % (path, line, detail))


def reject_fatal(directory, config, code):
    """Check fatal diagnostics per stream and report the exact matching line."""
    pattern = config.get("fatal_pattern")
    if not pattern:
        return
    streams = list(stage_texts(directory))
    if code == "helena":
        from extract_data import find_helena_fatal, helena_final_start

        final_equilibrium = any(path.name == "fort.20" and helena_final_start(text) is not None
                                for path, text in streams)
        for path, text in streams:
            issue = find_helena_fatal(
                text, fatal_pattern=pattern,
                missed_node_pattern=config.get("helena_missed_node_pattern"),
                ignore_unmarked_mapping=path.name != "fort.20" and final_equilibrium)
            if issue is not None:
                raise HelenaFatalError("HELENA reported a fatal error in %s:%d: %s"
                                       % (path, issue["line"], issue["text"]))
    else:
        for path, text in streams:
            match = re.search(pattern, text)
            if match is not None:
                line, detail = diagnostic_line(text, match.start())
                raise ValueError("%s reported a fatal error in %s:%d: %s"
                                 % (code.upper(), path, line, detail))


def validate_helena(directory, config):
    reject_missed_node(directory, config)
    reject_fatal(directory, config, "helena")
    output = directory / "fort.20"
    mapping = directory / "fort.12"
    if not output.is_file() or not output.stat().st_size:
        raise ValueError("HELENA did not produce a nonempty fort.20.")
    if not mapping.is_file() or not mapping.stat().st_size:
        raise ValueError("HELENA did not produce a nonempty fort.12 mapping.")
    text = output.read_text(encoding="utf-8", errors="replace")
    pattern = config.get("helena_success_pattern")
    if pattern and not re.search(pattern, text):
        raise ValueError("HELENA success marker was not found. Check the actual output and helena_success_pattern.")
    matches = re.findall(r"(?i)\bREST\s*=\s*(" + NUMBER + ")", text)
    residual = float(matches[-1].replace("D", "E").replace("d", "e")) if matches else None
    tolerance = config.get("helena_residual_tolerance")
    if tolerance is not None and (residual is None or not math.isfinite(residual) or abs(residual) > tolerance):
        raise ValueError("HELENA final REST %r does not meet tolerance %g; check version-specific convergence output." % (residual, tolerance))
    return {"residual": residual, "residual_tolerance": tolerance}


def cached_stage(case_dir, entry, wanted_signature):
    if not isinstance(entry, dict) or entry.get("state") != "complete" or entry.get("signature") != wanted_signature:
        return None
    run_dir = (case_dir / entry["run_directory"]).resolve()
    if not run_dir.is_relative_to(case_dir) or not run_dir.is_dir():
        return None
    if entry.get("input_sha256"):
        actual_input = run_dir / "fort.10"
        if not actual_input.is_file() or digest(actual_input) != entry["input_sha256"]:
            return None
    for name, saved_hash in entry.get("outputs", {}).items():
        path = run_dir / name
        if not path.is_file() or digest(path) != saved_hash:
            return None
    if "fort.20" not in entry.get("outputs", {}):
        return None
    return run_dir


def run_new_stage(directory, code, input_path, config, executable, wanted_signature,
                  state, stop, timeout, helena_files):
    """Run one stage, with a finite HELENA-only missed-node retry sequence."""
    status_path = directory / "status.json"
    previous = state["stages"].get(code)
    history = []
    if code == "helena" and isinstance(previous, dict):
        if isinstance(previous.get("attempts"), list):
            history = [dict(item) for item in previous["attempts"] if isinstance(item, dict)]
        elif previous.get("run_directory"):
            history = [{key: value for key, value in previous.items() if key != "attempts"}]
    original = input_path.read_text(encoding="utf-8") if code == "helena" else None
    offsets = [None] + (resolve_mapping_retry_offsets(config) if code == "helena" else [])
    (directory / "attempts").mkdir(exist_ok=True)
    for retry_index, offset in enumerate(offsets):
        if stop.is_set():
            raise RuntimeError("Interrupted before " + code + ".")
        candidate = mapping_retry_input(original, offset) if offset is not None else original
        run_dir = Path(tempfile.mkdtemp(prefix=code + "_", dir=directory / "attempts"))
        remove_aliases(directory, [code + "_output"])
        if code == "helena":
            write_unix_text(run_dir / "fort.10", candidate)
        else:
            shutil.copyfile(input_path, run_dir / "fort.10")
            for name in helena_files:
                shutil.copyfile(directory / name, run_dir / name)
        attempt = {"state": "running", "started_at": now(),
                   "run_directory": str(run_dir.relative_to(directory)),
                   "input_sha256": digest(run_dir / "fort.10"),
                   "executable": executable, "outputs": {}}
        if code == "helena":
            attempt.update(mapping_values=mapping_values(candidate), retry_index=retry_index,
                           mapping_offset=offset or {"nrmap": 0, "npmap": 0})
            history.append(attempt)
        entry = dict(attempt, signature=wanted_signature, executable=executable)
        if code == "helena":
            entry["attempts"] = history
        state["stages"][code] = entry
        atomic_json(status_path, state)
        failure = None
        try:
            returncode, elapsed = execute(executable["path"], run_dir, timeout, stop)
            attempt.update(returncode=returncode, elapsed_seconds=elapsed)
            if stop.is_set():
                raise RuntimeError("Interrupted during " + code + ".")
            # Signals and hard timeouts are execution failures, not mapping retries.
            if returncode < 0:
                raise ValueError("%s was terminated by signal %d; see %s." % (code.upper(), -returncode, run_dir))
            if code == "helena":
                reject_missed_node(run_dir, config)
            if returncode != 0:
                raise ValueError("%s exited with status %d; see %s." % (code.upper(), returncode, run_dir))
            if code != "helena":
                reject_fatal(run_dir, config, code)
            output = run_dir / "fort.20"
            if not output.is_file() or not output.stat().st_size:
                raise ValueError(code.upper() + " produced no nonempty fort.20.")
            if code == "helena":
                attempt["validation"] = validate_helena(run_dir, config)
            keep = ["fort.20"] + (config["helena_mapping_files"] if code == "helena" else [])
            attempt["outputs"] = {name: digest(run_dir / name) for name in keep if (run_dir / name).is_file()}
            attempt.update(state="complete", finished_at=now())
        except Exception as error:
            failure = error
            attempt.update(state="failed", finished_at=now(), error=str(error))
            if isinstance(error, HelenaMissedNodeError):
                attempt["missed_node"] = True
        finally:
            entry.update(attempt)
            # Keep each raw attempt and publish only that attempt's output.
            if (run_dir / "fort.20").is_file():
                publish_output(run_dir / "fort.20", directory / (code + "_output"))
            atomic_json(status_path, state)
        if failure is None:
            return run_dir
        if not isinstance(failure, HelenaMissedNodeError) or retry_index + 1 == len(offsets) or stop.is_set():
            raise failure
        next_offset = offsets[retry_index + 1]
        next_values = mapping_values(mapping_retry_input(original, next_offset))
        print("%s: HELENA missed node after FINAL ITERATION; retry %d/%d with NRMAP=%s, NPMAP=%s (offsets %+d, %+d)."
              % (directory.name, retry_index + 1, len(offsets) - 1,
                 next_values["nrmap"], next_values["npmap"],
                 next_offset.get("nrmap", 0), next_offset.get("npmap", 0)), flush=True)


def run_case(root, case, config, executables, stop, timeout, retry_incomplete):
    directory = safe_case_dir(root, case)
    try:
        with lock_file(directory / ".run.lock"):
            return run_locked_case(directory, case, config, executables, stop, timeout, retry_incomplete)
    except BlockingIOError:
        return {"id": case["id"], "status": "locked", "message": "Another worker owns this case."}
    except Exception as error:
        # Isolate a corrupted checkpoint or filesystem failure from other cases.
        return {"id": case["id"], "status": "failed", "message": str(error)}


def run_locked_case(directory, case, config, executables, stop, timeout, retry_incomplete):
    status_path = directory / "status.json"
    state = read_json(status_path) if status_path.exists() else {}
    previous_status = state.get("status")
    state.update({"id": case["id"], "status": "running", "updated_at": now(), "message": ""})
    state.pop("mishka_result", None)
    state.setdefault("stages", {})
    atomic_json(status_path, state)
    helena_files = None
    reused = []
    try:
        for code in ("helena", "mishka"):
            if stop.is_set():
                raise RuntimeError("Interrupted before " + code + ".")
            input_path = directory / (code + "_namelist")
            if digest(input_path) != case[code + "_input_sha256"]:
                raise ValueError("Prepared input changed: " + str(input_path))
            recipe = {"input_sha256": digest(input_path), "executable": executables[code],
                      "equilibrium_files": helena_files if code == "mishka" else None}
            if code == "helena":
                recipe["validation"] = {key: config.get(key) for key in
                                          ("helena_success_pattern", "helena_residual_tolerance", "fatal_pattern", "helena_mapping_files")}
            else:
                recipe["fatal_pattern"] = config.get("fatal_pattern")
            wanted_signature = signature(recipe)
            entry = state["stages"].get(code)
            run_dir = cached_stage(directory, entry, wanted_signature)
            if code == "mishka" and previous_status == "incomplete" and retry_incomplete:
                run_dir = None
            if run_dir is not None and code == "helena":
                try:
                    validate_helena(run_dir, config)
                except (HelenaMissedNodeError, HelenaFatalError) as error:
                    # Revalidate cached diagnostic content with the same policy
                    # as a new run, without invalidating good cache signatures.
                    missed_node = isinstance(error, HelenaMissedNodeError)
                    entry.update(state="failed", error=str(error), missed_node=missed_node, finished_at=now())
                    attempts = entry.get("attempts", [])
                    if attempts and attempts[-1].get("run_directory") == entry["run_directory"]:
                        attempts[-1].update(state="failed", error=str(error), missed_node=missed_node)
                    atomic_json(status_path, state)
                    run_dir = None
            if run_dir is not None:
                reused.append(code)
            else:
                if code == "helena":
                    remove_aliases(directory, ["helena_output", "mishka_output"] + config["helena_mapping_files"])
                    state["stages"].pop("mishka", None)
                else:
                    remove_aliases(directory, ["mishka_output"])
                run_dir = run_new_stage(directory, code, input_path, config, executables[code],
                                        wanted_signature, state, stop, timeout, helena_files)
            publish_output(run_dir / "fort.20", directory / (code + "_output"))
            if code == "helena":
                helena_files = {name: digest(run_dir / name) for name in config["helena_mapping_files"]
                                if (run_dir / name).is_file()}
                for name in helena_files:
                    publish_output(run_dir / name, directory / name)
        # Import only on the compute node; preparation has no parser dependency.
        from extract_data import parse_mishka
        spectrum = parse_mishka((directory / "mishka_output").read_text(encoding="utf-8", errors="replace"),
                               case["expected_modes"], config.get("extraction", {}))
        state["mishka_result"] = spectrum
        state["status"] = "complete" if spectrum["complete"] else "incomplete"
        state["message"] = "All requested modes have usable results." if spectrum["complete"] else "MISHKA ran, but some searches remain unresolved; inspect mishka_result and raw output."
    except Exception as error:
        state["status"] = "failed"
        state["message"] = str(error)
    state.update(updated_at=now(), reused_stages=reused)
    atomic_json(status_path, state)
    return {"id": case["id"], "status": state["status"], "message": state["message"], "reused_stages": reused}


def choose_workers(requested):
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", affinity))
    limit = min(affinity, allocated)
    workers = requested or (limit if "SLURM_JOB_ID" in os.environ else 1)
    if workers > limit:
        raise ValueError("Requested %d workers but only %d CPUs are available to this process. Check --cpus-per-task and CPU affinity." % (workers, limit))
    return workers


def run(args):
    # Check the companion parser before any case status or numerical work is
    # changed. Version 5.3 shares HELENA diagnostic handling with extractor 4.2.
    try:
        from extract_data import find_helena_fatal, helena_final_start, HELENA_MAPPING_NODE_PATTERN
    except ImportError as error:
        raise ValueError("Update extract_data.py alongside edge_mhd.py; this driver requires "
                         "the HELENA diagnostic helpers from extractor version 4.2 or newer.") from error
    root = Path(args.root).resolve()
    manifest = read_json(root / "manifest.json")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema.")
    config = dict(DEFAULTS, **manifest["config"])
    if args.config:
        updated = load_config(Path(args.config).resolve())
        for key in ("n_pressure", "n_current", "fpi_start", "fpi_end", "fcur_start", "fcur_end",
                    "helena_template", "mishka_template"):
            if updated[key] != config[key]:
                raise ValueError("--config changes prepared scan setting %s; prepare a new scan root for changed physics inputs." % key)
        for key in ("helena_executable", "mishka_executable"):
            value = updated[key]
            if "/" in value and not value.startswith(("/", "~", "$")):
                updated[key] = str((Path(args.config).resolve().parent / value).resolve())
        config.update(updated)
    validate_mapping_retry_settings(config)
    check_inputs(root, manifest)
    workers = choose_workers(args.workers)
    if not 0 <= args.chunk_index < args.chunk_count:
        raise ValueError("chunk-index must be between zero and chunk-count minus one.")
    cases = [case for i, case in enumerate(manifest["cases"]) if i % args.chunk_count == args.chunk_index]
    executables = {code: executable_info(getattr(args, code + "_exe") or config[code + "_executable"])
                   for code in ("helena", "mishka")}
    timeout = args.timeout_seconds if args.timeout_seconds is not None else config.get("case_timeout_seconds")
    stop, drain = threading.Event(), threading.Event()
    old_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        old_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, lambda signum, frame: drain.set() if signum == signal.SIGUSR1 else stop.set())
    deadline = time.monotonic() + args.time_budget_seconds if args.time_budget_seconds else None
    results = []
    cursor = 0
    print("Running %d cases with %d workers; chunk %d/%d." % (len(cases), workers, args.chunk_index + 1, args.chunk_count), flush=True)
    retry_count = len(resolve_mapping_retry_offsets(config))
    if config["helena_mapping_retry_offsets"] is None:
        print("HELENA missed-node retries: %d after the original attempt; NRMAP step %d, alternating below/above the original."
              % (retry_count, config["helena_nrmap_step"]), flush=True)
    else:
        print("HELENA missed-node retries: %d from the explicit offset list (step/count settings are not used)."
              % retry_count, flush=True)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            active = {}
            while active or cursor < len(cases):
                can_start = not stop.is_set() and not drain.is_set() and (deadline is None or time.monotonic() < deadline)
                while can_start and len(active) < workers and cursor < len(cases):
                    case = cases[cursor]
                    cursor += 1
                    future = pool.submit(run_case, root, case, config, executables, stop, timeout, args.retry_incomplete)
                    active[future] = case["id"]
                if not active:
                    break
                done, _ = wait(active, timeout=0.25, return_when=FIRST_COMPLETED)
                for future in done:
                    result = future.result()
                    results.append(result)
                    del active[future]
                    suffix = " (reused %s)" % ", ".join(result.get("reused_stages", [])) if result.get("reused_stages") else ""
                    print("[%d/%d] %s: %s%s" % (len(results), len(cases), result["id"], result["status"], suffix), flush=True)
                    if result["status"] not in ("complete", "locked"):
                        print("  " + result["message"], flush=True)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    counts = {name: sum(item["status"] == name for item in results) for name in ("complete", "failed", "incomplete", "locked")}
    summary = {"finished_at": now(), "workers": workers, "chunk_index": args.chunk_index,
               "chunk_count": args.chunk_count, "counts": counts, "not_started": len(cases) - cursor,
               "executables": executables, "config": config, "results": results}
    atomic_json(root / ("run_summary_%03d.json" % args.chunk_index), summary)
    print("Summary: " + json.dumps(counts) + "; not started: %d" % summary["not_started"], flush=True)
    if stop.is_set():
        return 130
    if counts["failed"]:
        return 1
    return 2 if counts["incomplete"] or counts["locked"] or summary["not_started"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="edge_mhd.py " + DRIVER_VERSION)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Create immutable case inputs and a manifest; submit nothing.")
    prep.add_argument("--config", default="scan_config.json")
    prep.add_argument("--root", default="scan")
    prep.set_defaults(func=prepare)
    execute_parser = commands.add_parser("run", help="Run/resume a pool in the current allocation.")
    execute_parser.add_argument("--root", default="scan")
    execute_parser.add_argument("--config", help="Optional full configuration with updated runtime/parser settings; prepared grid/templates must match.")
    execute_parser.add_argument("--workers", type=positive_int)
    execute_parser.add_argument("--helena-exe")
    execute_parser.add_argument("--mishka-exe")
    execute_parser.add_argument("--chunk-count", type=positive_int, default=1)
    execute_parser.add_argument("--chunk-index", type=int, default=0)
    execute_parser.add_argument("--timeout-seconds", type=positive_float, help="Hard timeout for each executable invocation.")
    execute_parser.add_argument("--time-budget-seconds", type=positive_float, help="Stop starting cases after this duration; active cases finish.")
    execute_parser.add_argument("--retry-incomplete", action="store_true", help="Rerun previously executed but unresolved MISHKA stages.")
    execute_parser.set_defaults(func=run)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
