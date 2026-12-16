#!/usr/bin/env python3
"""Extract a pedestal stability scan using the no-positive-solution convention.

No third-party packages are required. Pressure defaults to the physical HELENA
R[m], PSI, S, P[Pa] profile table; its printed header may omit the PSI label.
Column indices refer to data fields, including that unlabelled PSI column.
Pressure is kept in pascals unless pressure_scale and pressure_unit are changed.
Use s_ped_top or --s-ped-top to interpolate directly in S; psi_ped_top and
--psi-ped-top remain available for scans specified in normalized poloidal flux.
MISHKA record columns retain the supplied legacy script's defaults.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Iterable


VERSION = "4.4"


DEFAULT_SETTINGS = {
    # The physical profile contains PSI even when HELENA's printed labels omit
    # it. Match both headers, and read S from the third data field.
    # Do not fall back to the separate I,X,PSI,P table and relabel its P as Pa.
    "pressure_header_regex": r"\bR\s*\[\s*m\s*\]\s*,?\s*(?:PSI\s*,?\s*)?S\s*,?\s*P\s*\[\s*Pa\s*\]",
    "pressure_coordinate_column": 2,
    "pressure_value_column": 3,
    "pressure_coordinate": "s",
    "pressure_scale": 1.0,
    "pressure_unit": "Pa",
    "current_header_regex": r"\bBUSSAC\b",
    "current_coordinate_column": 2,
    "current_value_column": 8,
    "current_coordinate": "s",
    "ballooning_header_regex": r"FMARG\s*,?\s+BALLOONING",
    "ballooning_coordinate_column": 1,
    "ballooning_coordinate": "s",
    "mishka_mode_column": 3,
    "mishka_iteration_column": 4,
    "mishka_eigenvalue_columns": [7, 8],
    "mishka_max_iterations": 20,
    "mishka_imag_relative_tolerance": 0.1,
    "mishka_imag_absolute_tolerance": 1e-12,
    "mishka_gamma_tolerance": 0.0,
    "mishka_stable_mode_regex": None,
    # Deprecated compatibility key: completed searches without an accepted
    # positive root are always stable, regardless of this old setting.
    "mishka_accept_nonpositive_as_stable": True,
}

FATAL_PATTERN = re.compile(
    r"\bFATAL\b|forrtl:\s*severe|segmentation fault|fortran runtime error",
    re.IGNORECASE,
)
HELENA_FINAL_ITERATION = re.compile(r"\bFINAL\s+ITERATION\b", re.IGNORECASE)
HELENA_MAPPING_NODE_PATTERN = re.compile(
    r"\b(?:node\s+missed|missed\s+node|node\s+not\s+found)\b",
    re.IGNORECASE,
)
_HELENA_RUNTIME_ERROR = re.compile(
    r"forrtl:\s*severe|fortran runtime error|segmentation fault", re.IGNORECASE,
)
_FATAL_WORD = re.compile(r"\bFATAL\b", re.IGNORECASE)
_FATAL_DESCRIPTION_PREFIX = re.compile(r"[^\w]*(?:ERROR\b[^\w]*)?", re.IGNORECASE)


def helena_final_start(text: str) -> int | None:
    """Return the offset after this stream's last final-iteration marker."""
    final_start = None
    for marker in HELENA_FINAL_ITERATION.finditer(text):
        final_start = marker.end()
    return final_start


def find_helena_fatal(
    text: str, fatal_pattern=FATAL_PATTERN, missed_node_pattern=None, *,
    ignore_unmarked_mapping: bool = False,
) -> dict[str, Any] | None:
    """Find a fatal diagnostic, excluding only identifiable earlier mapping errors.

    HELENA can print ``FATAL NODE NOT FOUND`` during an intermediate remesh and
    subsequently produce a clean final equilibrium. Ignore that diagnostic only
    before the last FINAL ITERATION in the same stream. A caller may explicitly
    allow mapping-only diagnostics in an unmarked secondary stream when a final
    equilibrium has been established separately; authoritative output must keep
    the default. Runtime errors and unrelated fatal diagnostics remain fatal.

    Exceptions are deliberately confined to one output line. Multiline custom
    matches and separate generic FATAL banners are not inferred to be mapping
    diagnostics. When FATAL is present, the mapping phrase must begin its error
    description (allowing ERROR and punctuation); merely sharing the line with
    a mapping phrase is insufficient. Lines with several FATAL tokens are kept
    conservatively so a mapping phrase cannot hide a second, unrelated error.
    """
    if not fatal_pattern:
        return None
    final_start = helena_final_start(text)
    for match in re.finditer(fatal_pattern, text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.start())
        if line_end < 0:
            line_end = len(text)
        line = text[line_start:line_end].rstrip("\r")
        before_final = final_start is not None and match.end() <= final_start
        may_ignore_mapping = before_final or (final_start is None and ignore_unmarked_mapping)
        single_line = match.end() <= line_end and match.end() > match.start()
        fatal_words = list(_FATAL_WORD.finditer(line))
        if (may_ignore_mapping and single_line
                and not _HELENA_RUNTIME_ERROR.search(line)
                and len(fatal_words) <= 1):
            diagnostic_end = len(line)
            if final_start is not None:
                diagnostic_end = min(diagnostic_end, final_start - line_start)
            diagnostic = line[:diagnostic_end]
            if fatal_words:
                description = diagnostic[fatal_words[0].end():]
                prefix = _FATAL_DESCRIPTION_PREFIX.match(description)
                description = description[prefix.end():]
                mapping = HELENA_MAPPING_NODE_PATTERN.match(description)
                if mapping is None and missed_node_pattern:
                    mapping = re.match(missed_node_pattern, description)
            else:
                # Preserve a configured fatal regex that directly matches a
                # plain mapping warning, without a generic FATAL heading.
                mapping = HELENA_MAPPING_NODE_PATTERN.search(diagnostic)
                if mapping is None and missed_node_pattern:
                    mapping = re.search(missed_node_pattern, diagnostic)
            if mapping is not None:
                continue
        return {
            "line": text.count("\n", 0, match.start()) + 1,
            "text": line,
            "matched": match.group(0),
        }
    return None


class ParseError(ValueError):
    """The output cannot establish the requested physical quantity."""


def _settings(overrides: dict[str, Any] | None) -> dict[str, Any]:
    result = dict(DEFAULT_SETTINGS)
    if overrides:
        unknown = set(overrides) - set(DEFAULT_SETTINGS)
        if unknown:
            raise ValueError(f"unknown extraction settings: {', '.join(sorted(unknown))}")
        result.update(overrides)
    for key in (
        "pressure_coordinate_column", "pressure_value_column",
        "current_coordinate_column", "current_value_column",
        "ballooning_coordinate_column", "mishka_mode_column",
        "mishka_iteration_column",
    ):
        if not isinstance(result[key], int) or isinstance(result[key], bool) or result[key] < 0:
            raise ValueError(f"{key} must be a nonnegative, zero-based column index")
    columns = result["mishka_eigenvalue_columns"]
    if not isinstance(columns, (list, tuple)) or len(columns) != 2 or any(
        not isinstance(c, int) or isinstance(c, bool) or c < 0 for c in columns
    ):
        raise ValueError("mishka_eigenvalue_columns must contain two zero-based column indices")
    for key in ("pressure_coordinate", "current_coordinate", "ballooning_coordinate"):
        if result[key] not in {"psi", "s"}:
            raise ValueError(f"{key} must be 'psi' or 's' (s = sqrt(psi_N))")
    for key in ("pressure_scale", "mishka_imag_relative_tolerance", "mishka_imag_absolute_tolerance", "mishka_gamma_tolerance"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
    if result["pressure_scale"] == 0:
        raise ValueError("pressure_scale must be positive")
    limit = result["mishka_max_iterations"]
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("mishka_max_iterations must be a positive integer")
    if not isinstance(result["mishka_accept_nonpositive_as_stable"], bool):
        raise ValueError("mishka_accept_nonpositive_as_stable must be a boolean")
    for key in ("pressure_header_regex", "current_header_regex", "ballooning_header_regex"):
        re.compile(result[key], re.IGNORECASE)
    if result["mishka_stable_mode_regex"]:
        expression = re.compile(result["mishka_stable_mode_regex"], re.IGNORECASE)
        if "n" not in expression.groupindex:
            raise ValueError("mishka_stable_mode_regex needs a named mode group: (?P<n>...)")
    return result


def fortran_float(token: str) -> float:
    value = float(token.strip().strip(",()").replace("D", "E").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError("non-finite output value")
    return value


def _integer(token: str) -> int:
    value = fortran_float(token)
    if value != int(value):
        raise ValueError("expected an integer")
    return int(value)


def _coordinate_value(value: float, coordinate: str, output_coordinate: str) -> float:
    """Keep the chosen coordinate unchanged; convert only for a mixed format."""
    if coordinate not in {"psi", "s"} or output_coordinate not in {"psi", "s"}:
        raise ValueError("profile coordinate must be 'psi' or 's'")
    if not 0 <= value <= 1.0 + 1e-8:
        raise ParseError(f"profile coordinate {value:g} is outside [0, 1]")
    if coordinate == output_coordinate:
        return value
    return value * value if coordinate == "s" else math.sqrt(value)


def _psi(value: float, coordinate: str) -> float:
    """Compatibility helper for callers explicitly working in poloidal flux."""
    return _coordinate_value(value, coordinate, "psi")


def _pedestal_top(psi_ped_top: float | None = None, s_ped_top: float | None = None) -> tuple[str, float]:
    if psi_ped_top is not None and s_ped_top is not None:
        raise ValueError("set only one of s_ped_top and psi_ped_top")
    if psi_ped_top is None and s_ped_top is None:
        raise ValueError("set s_ped_top or psi_ped_top, or pass --s-ped-top or --psi-ped-top; "
                         "the pedestal-top position is not guessed")
    coordinate, value = ("s", s_ped_top) if s_ped_top is not None else ("psi", psi_ped_top)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError(f"{coordinate}_ped_top must be a finite number strictly between 0 and 1")
    return coordinate, float(value)


def _select_pedestal_top(*sources: dict[str, Any]) -> tuple[str, float]:
    """Select a coordinate and value together, from highest to lowest priority."""
    for source in sources:
        psi_top, s_top = source.get("psi_ped_top"), source.get("s_ped_top")
        if psi_top is not None or s_top is not None:
            return _pedestal_top(psi_top, s_top)
    return _pedestal_top()


def read_profile_table(
    text: str, header_regex: str, coordinate_column: int, value_column: int,
    coordinate: str = "psi", *, output_coordinate: str = "psi",
) -> list[tuple[float, float]]:
    """Read the final matching contiguous table, stopping at its first footer.

    Header decoration and empty lines are allowed before the first row. Numeric
    data in later unrelated tables cannot be consumed after this table ends.
    Duplicate coordinate points (e.g. HFS/LFS pressure rows) must agree.
    Set output_coordinate to the selected pedestal coordinate. S input and S
    output preserve the printed S values directly, without squaring them.
    """
    lines = text.splitlines()
    header = re.compile(header_regex, re.IGNORECASE)
    starts = [i for i, line in enumerate(lines) if header.search(line)]
    if not starts:
        raise ParseError(f"table header not found: {header_regex}")
    start = starts[-1]
    rows = []
    for line in lines[start + 1:]:
        tokens = line.split()
        numeric_row = False
        try:
            if tokens:
                fortran_float(tokens[0])
                numeric_row = True
            if len(tokens) <= max(coordinate_column, value_column):
                raise ValueError("short row")
            # A table row starts with a numeric index or coordinate.
            fortran_float(tokens[0])
            x = _coordinate_value(fortran_float(tokens[coordinate_column]), coordinate, output_coordinate)
            y = fortran_float(tokens[value_column])
        except (ValueError, IndexError) as exc:
            if numeric_row:
                raise ParseError(f"invalid numeric profile row: {line.strip()}") from exc
            if rows:
                break
            stripped = line.strip()
            if not stripped or not stripped.strip("*-=+| "):
                continue
            # Do not wander into another named section while seeking rows.
            raise ParseError(f"non-numeric row after table header: {line.strip()}")
        rows.append((x, y))
    if not rows:
        raise ParseError(f"no rows after table header: {header_regex}")
    points = {}
    for x, y in rows:
        if x in points and not math.isclose(points[x], y, rel_tol=1e-6, abs_tol=1e-12):
            raise ParseError(f"inconsistent values at duplicate flux coordinate {x:g}")
        points[x] = y
    return sorted(points.items())


def interpolate(points: list[tuple[float, float]], location: float) -> float:
    """Piecewise linear interpolation in the selected coordinate; no extrapolation."""
    if not points or location < points[0][0] - 1e-8 or location > points[-1][0] + 1e-8:
        raise ParseError(f"requested coordinate {location:g} is outside the available profile")
    for x, value in points:
        if math.isclose(x, location, rel_tol=0.0, abs_tol=1e-8):
            return value
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 < location < x1:
            return y0 + (y1 - y0) * (location - x0) / (x1 - x0)
    raise ParseError(f"cannot bracket requested coordinate {location:g}")


def parse_mishka(
    text: str, expected_modes: Iterable[int] | None, settings: dict[str, Any] | None = None,
    *, run_completed: bool = True,
) -> dict[str, Any]:
    """Parse returned roots using the scan's no-positive-solution convention.

    A valid positive eigenvalue is interpreted as gamma**2, as in the original
    script. For a completed run, each requested mode without a converged positive
    root above the growth tolerance is stable with gamma = 0, including modes
    with no root record. Iteration-limit and complex candidate roots are retained
    as diagnostics, but do not prevent this classification. Empty output,
    malformed potentially converged roots and fatal errors remain incomplete.
    By default the caller supplies output from a completed run; pass
    run_completed=False for a failed or unfinished execution. Legacy nonempty
    output without an execution checkpoint uses the completed-run assumption.
    The old mishka_accept_nonpositive_as_stable setting
    is accepted for configuration compatibility and no longer changes this rule.
    gamma_max and n_max retain the largest accepted returned growth rate and its
    mode even when other searches are incomplete. Status and complete qualify
    that diagnostic independently. The *_found fields are compatibility aliases
    when an accepted unstable root exists.
    """
    cfg = _settings(settings)
    if not isinstance(run_completed, bool):
        raise ValueError("run_completed must be a boolean")
    expected = sorted(set(abs(int(n)) for n in (expected_modes or [])))
    if any(n <= 0 for n in expected):
        raise ValueError("expected toroidal mode numbers must be positive")
    by_mode: dict[int, list[dict[str, Any]]] = {}
    stable_markers: set[int] = set()
    warnings = []
    malformed = False
    stable_regex = (
        re.compile(cfg["mishka_stable_mode_regex"], re.IGNORECASE)
        if cfg["mishka_stable_mode_regex"] else None
    )
    for lineno, line in enumerate(text.splitlines(), 1):
        if stable_regex:
            match = stable_regex.search(line)
            if match:
                try:
                    n = abs(_integer(match.group("n")))
                    if n == 0:
                        raise ValueError("zero toroidal mode")
                    stable_markers.add(n)
                except ValueError:
                    warnings.append(f"line {lineno}: invalid stable-mode marker")
                    malformed = True
        if not re.search(r"\bINSTABILITY\s+FOUND\b", line, re.IGNORECASE):
            continue
        if re.search(r"\bNO\s+INSTABILITY\b", line, re.IGNORECASE):
            continue
        tokens = line.split()
        n = None
        try:
            n = abs(_integer(tokens[cfg["mishka_mode_column"]]))
            if n == 0:
                raise ValueError("zero toroidal mode")
            iteration = _integer(tokens[cfg["mishka_iteration_column"]])
            if iteration < 0:
                raise ValueError("negative iteration count")
            if iteration >= cfg["mishka_max_iterations"]:
                # This attempt is already known not to have converged. Its
                # eigenvalue fields may legitimately be undefined or absent.
                values = []
                for column in cfg["mishka_eigenvalue_columns"]:
                    try:
                        values.append(fortran_float(tokens[column]))
                    except (IndexError, ValueError):
                        values.append(None)
                real, imag = values
            else:
                real = fortran_float(tokens[cfg["mishka_eigenvalue_columns"][0]])
                imag = fortran_float(tokens[cfg["mishka_eigenvalue_columns"][1]])
        except (IndexError, ValueError) as exc:
            warnings.append(f"line {lineno}: cannot parse MISHKA root ({exc})")
            malformed = True
            if n:
                by_mode.setdefault(n, []).append({"line": lineno, "valid": False, "reason": "parse_error"})
            continue
        reason = None
        if iteration >= cfg["mishka_max_iterations"]:
            reason = "iteration_limit"
        elif abs(imag) > max(
            cfg["mishka_imag_absolute_tolerance"],
            cfg["mishka_imag_relative_tolerance"] * abs(real),
        ):
            reason = "complex_eigenvalue"
        gamma = math.sqrt(real) if reason is None and real > 0 else None
        record = {
            "line": lineno, "iterations": iteration,
            "eigenvalue_real": real, "eigenvalue_imag": imag,
            "gamma": gamma, "valid": reason is None, "reason": reason,
        }
        if real is None or imag is None:
            record["raw_line"] = line
        by_mode.setdefault(n, []).append(record)
    fatal = bool(FATAL_PATTERN.search(text))
    if fatal:
        warnings.append("MISHKA output contains a fatal error marker")
    if not expected:
        warnings.append("requested mode list is unavailable; per-mode coverage cannot be enumerated")
    output_available = bool(text.strip())
    if not output_available:
        warnings.append("MISHKA output is empty or unavailable")
    if not run_completed:
        warnings.append("MISHKA execution did not complete successfully")
    finished_output = run_completed and output_available and not fatal
    seen = set(by_mode) | stable_markers
    unexpected = sorted(seen - set(expected)) if expected else []
    if unexpected:
        warnings.append(f"output contains unrequested modes: {unexpected}")
    modes = []
    for n in sorted(set(expected) | seen):
        records = by_mode.get(n, [])
        positive = [r["gamma"] for r in records if r.get("valid") and r.get("gamma") is not None]
        positive_resolved = [g for g in positive if g > cfg["mishka_gamma_tolerance"]]
        parse_error = any(r.get("reason") == "parse_error" for r in records)
        rejected = any(not r.get("valid", False) for r in records)
        reasons = []
        if positive_resolved:
            status, gamma = "unstable", max(positive_resolved)
        elif finished_output and not parse_error:
            status, gamma = "stable", 0.0
            reasons.append("below_growth_tolerance" if positive else "no_converged_positive_solution")
            if n not in seen:
                reasons.append("no_root_record")
        else:
            status, gamma = "unresolved", None
            if n not in seen:
                reasons.append("missing_mode")
            if parse_error:
                reasons.append("parse_error")
            if fatal:
                reasons.append("fatal_error")
            if not run_completed:
                reasons.append("run_incomplete")
            if not output_available:
                reasons.append("missing_output")
        if rejected:
            reasons.append("rejected_root")
        modes.append({
            "n": n, "requested": n in expected, "status": status, "gamma": gamma,
            "gamma_found": max(positive) if positive else None,
            "records": records, "stable_marker": n in stable_markers, "reasons": reasons,
        })
    requested_records = [m for m in modes if m["requested"]]
    complete = bool(expected) and finished_output and not malformed and all(
        m["status"] != "unresolved" for m in requested_records
    )
    unstable = [m for m in requested_records if m["status"] == "unstable"]
    # With no supplied mode list, positive roots can still establish instability.
    if not expected:
        unstable = [m for m in modes if m["status"] == "unstable"]
    best = max(unstable, key=lambda m: m["gamma"]) if unstable else None
    # Stability is a search result, not a requirement for a printed root at
    # every n. A missing mode inventory affects coverage metadata, not this rule.
    status = "unstable" if best and not fatal else "stable" if finished_output and not malformed else "unresolved"
    return {
        "status": status, "complete": complete,
        "missing_modes": sorted(set(expected) - seen) if not finished_output or malformed else [],
        "modes_without_records": sorted(set(expected) - seen),
        "expected_modes": expected, "seen_modes": sorted(seen), "modes": modes,
        "gamma_max": best["gamma"] if best else 0.0 if status == "stable" else None,
        "n_max": best["n"] if best else None,
        "gamma_max_found": best["gamma"] if best else None,
        "n_max_found": best["n"] if best else None,
        "warnings": warnings,
    }


def parse_ballooning(
    text: str, psi_top: float, settings: dict[str, Any] | None = None, *, output_coordinate: str = "psi",
) -> dict[str, Any]:
    """Use a threshold in output_coordinate; retain psi_top as a legacy argument name."""
    cfg = _settings(settings)
    lines = text.splitlines()
    headers = [i for i, line in enumerate(lines) if re.search(cfg["ballooning_header_regex"], line, re.IGNORECASE)]
    if not headers:
        return {"status": "unknown", "samples": [], "reason": "ballooning section missing"}
    samples = []
    started = False
    for line in lines[headers[-1] + 1:]:
        tokens = line.split()
        matches = re.findall(r"\b(?:UNSTABLE|STABLE)\b", line, re.IGNORECASE)
        if not matches:
            if started:
                break
            if not line.strip() or not line.strip().strip("*-=+| "):
                continue
            break
        started = True
        try:
            value = _coordinate_value(fortran_float(tokens[cfg["ballooning_coordinate_column"]]),
                                      cfg["ballooning_coordinate"], output_coordinate)
        except (IndexError, ValueError) as exc:
            return {"status": "unknown", "samples": samples, "reason": f"unreadable ballooning row: {exc}"}
        if value >= psi_top:
            samples.append({output_coordinate: value, "status": matches[-1].lower()})
    if not samples:
        return {"status": "unknown", "samples": [], "reason": "no ballooning samples in the pedestal"}
    return {
        "status": "unstable" if any(s["status"] == "unstable" for s in samples) else "stable",
        "samples": samples, "reason": "classification applies only to the sampled pedestal surfaces",
    }


def extract_case(
    case_dir: str | Path, psi_ped_top: float | None = None,
    settings: dict[str, Any] | None = None, expected_modes: Iterable[int] | None = None,
    *, s_ped_top: float | None = None,
) -> dict[str, Any]:
    """Extract one case; failed or unavailable data are returned explicitly."""
    coordinate, pedestal_top = _pedestal_top(psi_ped_top, s_ped_top)
    cfg = _settings(settings)
    case_dir = Path(case_dir)
    result: dict[str, Any] = {
        "case": case_dir.name,
        "psi_ped_top": pedestal_top if coordinate == "psi" else None,
        "s_ped_top": pedestal_top if coordinate == "s" else None,
        "p_ped": None, "i_ped": None, "i_p": None, "i_ped_fraction": None,
        "pressure_unit": cfg["pressure_unit"], "axes_valid": False,
        "status": "incomplete", "execution_status": "unknown",
        "checkpoint_status": "unknown", "errors": [],
    }
    status_path = case_dir / "status.json"
    state: dict[str, Any] = {}
    if os.path.lexists(status_path):
        try:
            state = json.loads(status_path.read_text())
            if not isinstance(state, dict):
                raise ValueError("checkpoint must be a JSON object")
            status = state.get("status")
            if not isinstance(status, str) or status not in {
                "complete", "incomplete", "failed", "cancelled", "interrupted", "running", "pending",
            }:
                raise ValueError("checkpoint has no recognised execution status")
            result["execution_status"] = status
            result["checkpoint_status"] = status
        except (OSError, ValueError) as exc:
            result["execution_status"] = "invalid_checkpoint"
            result["checkpoint_status"] = "invalid_checkpoint"
            result["errors"].append(f"cannot read status.json: {exc}")
    texts = {}
    for filename in ("helena_output", "mishka_output"):
        try:
            texts[filename] = (case_dir / filename).read_text(errors="replace")
            if not texts[filename].strip():
                result["errors"].append(f"empty {filename}")
        except OSError as exc:
            texts[filename] = ""
            result["errors"].append(f"cannot read {filename}: {exc.strerror}")
    helena = texts["helena_output"]
    helena_fatal_match = find_helena_fatal(helena)
    helena_fatal = helena_fatal_match is not None
    if helena_fatal:
        result["errors"].append(
            "HELENA output contains a fatal error marker at helena_output:%d: %s"
            % (helena_fatal_match["line"], helena_fatal_match["text"]))
    elif helena:
        try:
            pressure = read_profile_table(
                helena, cfg["pressure_header_regex"], cfg["pressure_coordinate_column"],
                cfg["pressure_value_column"], cfg["pressure_coordinate"],
                output_coordinate=coordinate,
            )
            current = read_profile_table(
                helena, cfg["current_header_regex"], cfg["current_coordinate_column"],
                cfg["current_value_column"], cfg["current_coordinate"],
                output_coordinate=coordinate,
            )
            p_ped = interpolate(pressure, pedestal_top) * cfg["pressure_scale"]
            i_p = interpolate(current, 1.0)
            if i_p == 0:
                raise ParseError("total plasma current is zero")
            i_ped = i_p - interpolate(current, pedestal_top)
            result.update(p_ped=p_ped, i_ped=i_ped, i_p=i_p,
                          i_ped_fraction=i_ped / i_p, axes_valid=True)
        except (ParseError, ValueError) as exc:
            result["errors"].append(str(exc))
    # An old top-level 'incomplete' may have been produced solely by the former
    # root-record requirement. Execution completion is established by the saved
    # stage results, independently of that historical parsing classification.
    stages = state.get("stages", {}) if isinstance(state, dict) else {}
    stage_records = [stages.get(code) for code in ("helena", "mishka")] if isinstance(stages, dict) else []
    stage_failed = any(
        isinstance(entry, dict) and (
            entry.get("state") == "failed" or entry.get("returncode") not in (None, 0)
        ) for entry in stage_records
    )
    stage_unfinished = any(
        isinstance(entry, dict) and entry.get("state") != "complete"
        for entry in stage_records
    )
    blocking_statuses = {"failed", "cancelled", "interrupted", "running", "pending", "invalid_checkpoint"}
    if result["execution_status"] not in blocking_statuses:
        if stage_failed:
            result["execution_status"] = "failed"
        elif stage_unfinished:
            result["execution_status"] = "incomplete"
        elif result["execution_status"] == "incomplete" and len(stage_records) == 2 and all(
            isinstance(entry, dict) and entry.get("state") == "complete" and entry.get("returncode") == 0
            for entry in stage_records
        ):
            result["execution_status"] = "complete"
    bad_execution = result["execution_status"] in blocking_statuses or stage_unfinished or stage_failed
    mishka_fatal = bool(FATAL_PATTERN.search(texts["mishka_output"]))
    result["mishka"] = parse_mishka(
        texts["mishka_output"], expected_modes, cfg,
        run_completed=not bad_execution and not helena_fatal,
    )
    result["ballooning"] = parse_ballooning(helena, pedestal_top, cfg, output_coordinate=coordinate) if not helena_fatal else {
        "status": "unknown", "samples": [], "reason": "HELENA failed",
    }
    if helena_fatal or mishka_fatal or stage_failed or result["execution_status"] == "failed":
        result["status"] = "failed"
    elif bad_execution or not texts["helena_output"].strip() or not texts["mishka_output"].strip():
        result["status"] = "incomplete"
    else:
        # Axis extraction errors are reported through axes_valid/errors; they do
        # not change the independently available MISHKA stability classification.
        result["status"] = result["mishka"]["status"]
    if bad_execution:
        result["errors"].append("execution status prevents classification from possibly stale output")
    return result


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _csv_text(rows: list[dict[str, Any]], fields: list[str]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


SUMMARY_FIELDS = [
    "case", "fpi", "fcur", "psi_ped_top", "s_ped_top", "p_ped", "pressure_unit",
    "i_ped_fraction", "i_ped", "i_p", "status", "execution_status", "checkpoint_status", "axes_valid",
    "spectrum_complete", "gamma_max", "n_max", "gamma_max_found", "n_max_found",
    "ballooning_status", "missing_modes", "modes_without_records", "errors",
]


def write_results(root: Path, results: list[dict[str, Any]]) -> None:
    summary, mode_rows = [], []
    for result in results:
        row = dict(result)
        spectrum = result["mishka"]
        row.update(
            spectrum_complete=spectrum["complete"], gamma_max=spectrum["gamma_max"],
            n_max=spectrum["n_max"], gamma_max_found=spectrum["gamma_max_found"],
            n_max_found=spectrum["n_max_found"], ballooning_status=result["ballooning"]["status"],
            missing_modes=";".join(map(str, spectrum["missing_modes"])),
            modes_without_records=";".join(map(str, spectrum["modes_without_records"])),
            errors="; ".join(result["errors"] + spectrum["warnings"]),
        )
        summary.append(row)
        for mode in spectrum["modes"]:
            for record in mode["records"] or [{}]:
                mode_rows.append({
                    "case": result["case"], "n": mode["n"], "requested": mode["requested"],
                    "execution_status": result["execution_status"],
                    "checkpoint_status": result["checkpoint_status"], "case_status": result["status"],
                    "mode_status": mode["status"], "mode_gamma": mode["gamma"],
                    "stable_marker": mode["stable_marker"], "mode_reasons": ";".join(mode["reasons"]),
                    **record,
                })
    _atomic_text(root / "data.csv", _csv_text(summary, SUMMARY_FIELDS))
    _atomic_text(root / "modes.csv", _csv_text(mode_rows, [
        "case", "n", "requested", "execution_status", "checkpoint_status", "case_status",
        "mode_status", "mode_gamma", "stable_marker", "mode_reasons",
        "line", "iterations", "eigenvalue_real", "eigenvalue_imag", "gamma", "valid", "reason",
    ]))
    _atomic_text(root / "data.json", json.dumps({"schema_version": 1, "cases": results}, indent=2, allow_nan=False) + "\n")
    fields = ["case", "p_ped", "i_ped_fraction", "i_ped", "i_p", "n_max", "gamma_max", "ballooning_status", "status"]
    def format_value(value: Any) -> str:
        if value is None:
            return "nan"
        return f"{value:.12g}" if isinstance(value, float) else str(value)
    lines = ["# " + " ".join(fields)]
    lines.extend(" ".join(format_value(row[field]) for field in fields) for row in summary)
    _atomic_text(root / "data.txt", "\n".join(lines) + "\n")


def collect_scan(
    root: str | Path, *, config: dict[str, Any] | None = None, psi_ped_top: float | None = None,
    s_ped_top: float | None = None,
) -> list[dict[str, Any]]:
    """Collect a prepared scan, or legacy case_* directories with explicit settings."""
    root = Path(root).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    merged = dict(manifest.get("config", {}))
    if config:
        merged.update({key: value for key, value in config.items() if key != "extraction"})
        merged["extraction"] = {**manifest.get("config", {}).get("extraction", {}), **config.get("extraction", {})}
    coordinate, pedestal_top = _select_pedestal_top(
        {"psi_ped_top": psi_ped_top, "s_ped_top": s_ped_top},
        config or {}, manifest.get("config", {}),
    )
    cases = manifest.get("cases")
    if cases is None:
        cases = [{"directory": p.name, "id": p.name} for p in sorted(root.glob("case_*")) if p.is_dir()]
    if not cases:
        raise ValueError(f"no cases found under {root}")
    results = []
    for case in cases:
        directory = (root / case["directory"]).resolve()
        if root not in directory.parents:
            raise ValueError("case directory must be beneath the scan root")
        modes = case.get("expected_modes", manifest.get("expected_modes", merged.get("modes")))
        if not modes:
            input_path = directory / "mishka_namelist"
            if input_path.is_file():
                modes = [abs(int(n)) for n in re.findall(r"\bNTOR\s*=\s*([+-]?\d+)", input_path.read_text(), re.IGNORECASE)]
        result = extract_case(directory, settings=merged.get("extraction"), expected_modes=modes,
                              **{f"{coordinate}_ped_top": pedestal_top})
        result.update(case=case.get("id", directory.name), fpi=case.get("fpi"), fcur=case.get("fcur"))
        results.append(result)
    write_results(root, results)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"extract_data.py {VERSION}")
    parser.add_argument("--root", type=Path, default=Path("scan"), help="prepared scan root (default: scan)")
    parser.add_argument("--config", type=Path, help="JSON overrides for extraction settings and pedestal location")
    pedestal = parser.add_mutually_exclusive_group()
    pedestal.add_argument("--s-ped-top", type=float, help="pedestal-top S; interpolate directly in S (overrides config)")
    pedestal.add_argument("--psi-ped-top", type=float, help="pedestal-top normalized poloidal flux (overrides config)")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text()) if args.config else None
        results = collect_scan(args.root, config=config, psi_ped_top=args.psi_ped_top, s_ped_top=args.s_ped_top)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")
    counts: dict[str, int] = {}
    for result in results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    print(f"extract_data.py {VERSION}: Extracted {len(results)} cases: " + ", ".join(f"{n} {state}" for state, n in sorted(counts.items())))
    coordinate = "s" if results[0]["s_ped_top"] is not None else "psi"
    print(f"Pedestal top: {coordinate}={results[0][coordinate + '_ped_top']:g}; "
          f"profiles interpolated in {coordinate}.")
    print(f"Wrote data.csv, modes.csv, data.json and data.txt in {args.root.resolve()}")
    if any(not result["axes_valid"] for result in results):
        print("Some axes could not be extracted; see data.json errors and verify table settings.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
