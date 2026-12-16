#!/usr/bin/env python3
"""Plot a pedestal edge stability scan from extract_data.py's data.csv.

Requires NumPy and Matplotlib, but not SciPy or pandas. By default writes a
two-panel PNG and PDF beside the input CSV: maximum growth rate with selected
mode-number labels, and measured points coloured by their dominant mode.
Pressure is horizontal, as in the reference figure; --swap-axes reverses this.
The FPI=1, FCUR=1 case is marked with a star when its physical coordinates
are available. Use --experimental-fpi and --experimental-fcur to change it.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import sys
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib import patheffects
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib.transforms import Bbox

VERSION = "1.2"
BLOCKED_EXECUTION = {"failed", "cancelled", "interrupted", "running", "pending", "invalid_checkpoint"}
EXPERIMENTAL_COLOUR = "#00d5ff"
EXPERIMENTAL_SIZE = 230


@dataclass
class ScanData:
    case: list[str]
    pressure: np.ndarray
    current_fraction: np.ndarray
    gamma: np.ndarray
    mode: np.ndarray
    usable: np.ndarray
    finite_axes: np.ndarray
    grid_keys: Optional[np.ndarray]
    pressure_unit: str
    warnings: list[str] = field(default_factory=list)
    fpi: Optional[np.ndarray] = None
    fcur: Optional[np.ndarray] = None
    valid_axes: Optional[np.ndarray] = None

    @property
    def stable(self):
        return self.usable & (self.gamma == 0)

    @property
    def unstable(self):
        return self.usable & (self.gamma > 0)


@dataclass
class Mesh:
    triangulation: Optional[mtri.Triangulation]
    indices: np.ndarray
    method: str
    notes: list[str] = field(default_factory=list)


@dataclass
class PlotOptions:
    style: str = "both"
    swap_axes: bool = False
    pressure_scale: float = 1.0
    pressure_unit: Optional[str] = None
    gamma_label: str = r"$\gamma_{\max}$"
    levels: int = 16
    label_every: int = 2
    max_labels: int = 50
    title: Optional[str] = None
    dpi: int = 300
    show: bool = False
    show_experimental: bool = True
    experimental_fpi: float = 1.0
    experimental_fcur: float = 1.0


def _number(value):
    try:
        result = float(str(value).strip().replace("D", "E").replace("d", "e"))
        return result if math.isfinite(result) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def _grid_keys(rows):
    """Keep the original logical grid, including unavailable cases and gaps."""
    matches = [re.fullmatch(r"case_p(\d+)_j(\d+)", row.get("case", "").strip()) for row in rows]
    if all(matches):
        return np.array([[int(match[1]), int(match[2])] for match in matches], dtype=int)
    controls = np.array([[_number(row.get("fpi")), _number(row.get("fcur"))] for row in rows])
    if np.isfinite(controls).all():
        # Derive the axes from all rows, never just the successful subset.
        first = {value: index for index, value in enumerate(np.unique(controls[:, 0]))}
        second = {value: index for index, value in enumerate(np.unique(controls[:, 1]))}
        return np.array([[first[a], second[b]] for a, b in controls], dtype=int)
    return None


def load_scan(path):
    """Read classifications and measured coordinates without filtering out grid holes."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {"p_ped", "i_ped_fraction", "gamma_max"}
        missing = required - fields
        if missing:
            raise ValueError("CSV is missing columns: " + ", ".join(sorted(missing)))
        rows = list(reader)
    if not rows:
        raise ValueError("CSV contains no cases.")
    pressure = np.array([_number(row.get("p_ped")) for row in rows])
    current = np.array([_number(row.get("i_ped_fraction")) for row in rows])
    gamma = np.array([_number(row.get("gamma_max")) for row in rows])
    mode = np.array([_number(row.get("n_max")) for row in rows])
    finite_axes = np.isfinite(pressure) & np.isfinite(current)
    valid_axes = finite_axes & np.array([
        row.get("axes_valid", "").strip().lower() not in {"false", "0", "no"}
        for row in rows
    ])
    usable = np.zeros(len(rows), dtype=bool)
    warnings = []
    if "status" not in fields:
        warnings.append("CSV has no status column; finite nonnegative growth rates are treated as results.")
    inconsistent = 0
    for index, row in enumerate(rows):
        status = row.get("status", "").strip().lower()
        execution = row.get("execution_status", "").strip().lower()
        # The former CSV could retain an accepted maximum in *_found only.
        if status == "unstable" and not np.isfinite(gamma[index]):
            gamma[index] = _number(row.get("gamma_max_found"))
            mode[index] = _number(row.get("n_max_found"))
        if "status" not in fields:
            status = "stable" if gamma[index] == 0 else "unstable" if gamma[index] > 0 else "unresolved"
        if status == "stable":
            # A stable result has zero growth and no fastest-growing mode.
            if not np.isfinite(gamma[index]):
                gamma[index] = 0.0
            mode[index] = np.nan
            valid_result = gamma[index] == 0
        elif status == "unstable":
            valid_result = np.isfinite(gamma[index]) and gamma[index] > 0
        else:
            valid_result = False
        if status in {"stable", "unstable"} and not valid_result:
            inconsistent += 1
        usable[index] = valid_axes[index] and valid_result and execution not in BLOCKED_EXECUTION
        if not (np.isfinite(mode[index]) and mode[index] > 0 and mode[index] == int(mode[index])):
            mode[index] = np.nan
    if inconsistent:
        warnings.append(f"{inconsistent} cases have inconsistent stability/growth fields and are excluded.")
    # Historical checkpoint_status and spectrum_complete do not replace the
    # current classification or hide an accepted positive growth rate.
    units = {row.get("pressure_unit", "").strip() for row in rows} - {""}
    if len(units) > 1:
        raise ValueError("CSV mixes pressure units; convert the data to one unit before plotting.")
    return ScanData(
        case=[row.get("case", "").strip() or f"row_{index}" for index, row in enumerate(rows)],
        pressure=pressure, current_fraction=current, gamma=gamma, mode=mode,
        usable=usable, finite_axes=finite_axes, grid_keys=_grid_keys(rows),
        pressure_unit=next(iter(units)) if units else "HELENA output units",
        warnings=warnings,
        fpi=np.array([_number(row.get("fpi")) for row in rows]),
        fcur=np.array([_number(row.get("fcur")) for row in rows]),
        valid_axes=valid_axes,
    )


def _experimental_case(data, options):
    """Find the reference equilibrium without guessing its physical coordinates."""
    if not options.show_experimental:
        return None, []
    fpi, fcur = options.experimental_fpi, options.experimental_fcur
    if not (math.isfinite(fpi) and math.isfinite(fcur)):
        raise ValueError("experimental_fpi and experimental_fcur must be finite")
    reference = f"FPI={fpi:g}, FCUR={fcur:g}"
    if (data.fpi is None or data.fcur is None
            or not np.any(np.isfinite(data.fpi) & np.isfinite(data.fcur))):
        return None, ["Experimental marker omitted: CSV has no usable fpi/fcur values."]
    # Allow roundoff from grid generation and CSV serialization, not a nearby
    # scan point. In particular, never infer (1,1) from the centre of a grid.
    matches = np.flatnonzero(
        np.isclose(data.fpi, fpi, rtol=1e-9, atol=1e-12)
        & np.isclose(data.fcur, fcur, rtol=1e-9, atol=1e-12))
    if not len(matches):
        return None, [f"Experimental marker omitted: no case matches {reference}; no nearest point is substituted."]
    if len(matches) > 1:
        return None, [f"Experimental marker omitted: {len(matches)} cases match {reference}; the reference is ambiguous."]
    index = int(matches[0])
    valid_axes = data.valid_axes if data.valid_axes is not None else data.finite_axes
    if not (data.finite_axes[index] and valid_axes[index]):
        return None, [f"Experimental marker omitted: {data.case[index]} ({reference}) has no valid physical coordinates."]
    notes = []
    if not data.usable[index]:
        notes.append(f"Experimental case {data.case[index]} ({reference}) has valid equilibrium coordinates "
                     "but stability is unavailable; the star marks its position only.")
    return index, notes


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def build_triangulation(data):
    """Build cells in scan order, or a normalized Delaunay mesh for unstructured CSVs.

    Structured cells touching an unavailable corner are omitted in their
    entirety. Delaunay uses every finite coordinate, then masks unavailable
    vertices. Neither path extrapolates outside its triangles.
    """
    indices = np.flatnonzero(data.finite_axes)
    if len(indices) < 3:
        return Mesh(None, indices, "points", ["Fewer than three finite coordinate pairs; showing points."])
    points = np.column_stack((data.pressure[indices], data.current_fraction[indices]))
    spans = np.ptp(points, axis=0)
    if np.any(spans == 0):
        return Mesh(None, indices, "points", ["Coordinates span only one dimension; showing points."])
    normal = (points - points.min(axis=0)) / spans
    _, first, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    notes = []
    if len(first) != len(indices):
        # A two-coordinate projection need not define a unique eigenvalue.
        # Never choose a different case's mode or average conflicting results.
        for group in range(len(first)):
            members = indices[inverse == group]
            if len(members) < 2:
                continue
            if not np.all(data.usable[members] == data.usable[members[0]]):
                return Mesh(None, indices, "points", ["Conflicting results at identical coordinates; showing points."])
            if data.usable[members[0]]:
                if not np.allclose(data.gamma[members], data.gamma[members[0]], rtol=1e-12, atol=0):
                    return Mesh(None, indices, "points", ["Different growth rates at identical coordinates; showing points."])
                modes = data.mode[members]
                if not (np.isnan(modes).all() or np.all(modes == modes[0])):
                    return Mesh(None, indices, "points", ["Different mode numbers at identical coordinates; showing points."])
        notes.append(f"{len(indices) - len(first)} duplicate coordinate pairs share the same results.")
    # Keep one representative for geometric triangulation, while scatter and
    # annotations retain the original measured rows.
    order = np.argsort(first)
    first = first[order]
    group_to_local = np.empty(len(first), dtype=int)
    group_to_local[order] = np.arange(len(first))
    global_to_local = {int(row): int(group_to_local[inverse[local]]) for local, row in enumerate(indices)}
    indices = indices[first]
    normal = normal[first]
    triangles = []
    if data.grid_keys is not None:
        logical = {}
        for row, key in enumerate(data.grid_keys):
            pair = tuple(map(int, key))
            if pair in logical:
                return Mesh(None, indices, "points", notes + ["Duplicate logical grid entries; showing points."])
            logical[pair] = row
        skipped = 0
        degenerate = 0
        for (i, j), row in sorted(logical.items()):
            keys = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            corners = [logical.get(key) for key in keys]
            if any(value is None for value in corners):
                continue
            if not all(data.usable[value] for value in corners):
                skipped += 1
                continue
            local = [global_to_local[value] for value in corners]
            quad = normal[local]
            turns = np.array([_cross(quad[k], quad[(k + 1) % 4], quad[(k + 2) % 4]) for k in range(4)])
            if len(set(local)) != 4 or not (np.all(turns > 1e-12) or np.all(turns < -1e-12)):
                degenerate += 1
                continue
            a, b, c, d = local
            for triangle in ((a, b, c), (a, c, d)):
                if _cross(*normal[list(triangle)]) < 0:
                    triangle = (triangle[0], triangle[2], triangle[1])
                triangles.append(triangle)
        if skipped:
            notes.append(f"{skipped} grid cells touch unavailable cases and are left blank.")
        if degenerate:
            notes.append(f"{degenerate} degenerate or folded grid cells are left blank.")
        if not triangles:
            return Mesh(None, indices, "structured", notes + ["No complete usable grid cells; showing points."])
        triangulation = mtri.Triangulation(
            data.pressure[indices], data.current_fraction[indices], np.asarray(triangles, dtype=int))
        return Mesh(triangulation, indices, "structured", notes)
    if np.linalg.matrix_rank(normal - normal[0], tol=1e-12) < 2:
        return Mesh(None, indices, "points", notes + ["Coordinates are collinear; showing points."])
    try:
        # Normalize both physical axes before choosing Delaunay connectivity.
        # Pa and a dimensionless current fraction must not set its metric.
        delaunay = mtri.Triangulation(normal[:, 0], normal[:, 1])
        triangles = delaunay.triangles
        mask = np.any(~data.usable[indices][triangles], axis=1)
        if mask.all():
            return Mesh(None, indices, "delaunay", notes + ["No usable triangles; showing points."])
        triangulation = mtri.Triangulation(
            data.pressure[indices], data.current_fraction[indices], triangles, mask=mask)
        notes.append("Unstructured coordinates: interpolation follows their convex hull; missing coordinates cannot locate a hole.")
        return Mesh(triangulation, indices, "delaunay", notes)
    except (RuntimeError, ValueError) as error:
        return Mesh(None, indices, "points", notes + [f"Triangulation unavailable; showing points ({error})."])


def _coordinates(data, options):
    pressure = data.pressure * options.pressure_scale
    return (data.current_fraction, pressure) if options.swap_axes else (pressure, data.current_fraction)


def _drawing_mesh(mesh, data, options):
    if mesh.triangulation is None:
        return None
    x, y = _coordinates(data, options)
    triangles = mesh.triangulation.triangles.copy()
    if options.swap_axes:
        triangles[:, [1, 2]] = triangles[:, [2, 1]]
    return mtri.Triangulation(x[mesh.indices], y[mesh.indices], triangles,
                             mask=mesh.triangulation.mask)


def _colour_mapping(values, cmap, integer=False):
    low, high = float(np.min(values)), float(np.max(values))
    if low == high:
        half = 0.5 if integer else max(abs(low) * 0.05, 1e-12)
        single = ListedColormap([cmap(0.5)])
        return single, BoundaryNorm([low - half, high + half], 1), [low]
    return cmap, Normalize(low if integer else 0.0, high), None


def _colourbar(fig, artist, ax, label, ticks=None, integer=False):
    bar = fig.colorbar(artist, ax=ax, pad=0.025, fraction=0.046, aspect=26)
    bar.set_label(label, fontsize=11, labelpad=9)
    if ticks is not None:
        bar.set_ticks(ticks)
    elif integer:
        bar.locator = MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10])
        bar.update_ticks()
    else:
        bar.locator = MaxNLocator(nbins=6)
        bar.update_ticks()
    bar.ax.tick_params(labelsize=9)
    return bar


def _label_modes(ax, data, x, y, options, fig, experimental_index=None):
    if options.label_every == 0 or options.max_labels == 0:
        return []
    indices = np.flatnonzero(data.unstable & np.isfinite(data.mode))
    if experimental_index is not None:
        indices = indices[indices != experimental_index]
    if data.grid_keys is not None:
        keys = data.grid_keys[indices]
        keep = np.all((keys - data.grid_keys.min(axis=0)) % options.label_every == 0, axis=1)
        indices = indices[keep]
    else:
        indices = indices[::options.label_every]
    if not len(indices):
        return []
    locations = ax.transData.transform(np.column_stack((x[indices], y[indices])))
    # Start near the centre, then choose spatially separated points. A cap must
    # not fill only the first few rows of the scan.
    centre = locations.mean(axis=0)
    chosen = [int(np.argmin(np.sum((locations - centre) ** 2, axis=1)))]
    minimum = np.sum((locations - locations[chosen[0]]) ** 2, axis=1)
    spacing = 23.0 * fig.dpi / 72.0
    while len(chosen) < min(options.max_labels, len(indices)):
        minimum[chosen] = -1
        candidate = int(np.argmax(minimum))
        if minimum[candidate] < spacing ** 2:
            break
        chosen.append(candidate)
        minimum = np.minimum(minimum, np.sum((locations - locations[candidate]) ** 2, axis=1))
    labels = []
    bounds = ax.get_window_extent()
    points_to_pixels = fig.dpi / 72.0
    renderer = fig.canvas.get_renderer()
    label_boxes = []
    if experimental_index is not None:
        # Leave space for the star and its outline on either background.
        centre_x, centre_y = ax.transData.transform((x[experimental_index], y[experimental_index]))
        half = 10.0 * points_to_pixels
        label_boxes.append(Bbox.from_extents(centre_x - half, centre_y - half,
                                            centre_x + half, centre_y + half))
    for selected in chosen:
        row = indices[selected]
        # Keep edge labels inside the axes while retaining the exact measured
        # position as their anchor. The margin is expressed in display points,
        # independent of either physical unit and of the export resolution.
        near_right = locations[selected, 0] > bounds.x1 - 25.0 * points_to_pixels
        near_top = locations[selected, 1] > bounds.y1 - 14.0 * points_to_pixels
        artist = ax.annotate(
            str(int(data.mode[row])), xy=(x[row], y[row]),
            xytext=(-3 if near_right else 3, -3 if near_top else 3),
            textcoords="offset points", ha="right" if near_right else "left",
            va="top" if near_top else "bottom", fontsize=7.5,
            color="#161b22", zorder=7, clip_on=True,
            path_effects=[patheffects.withStroke(linewidth=2.3, foreground="white", alpha=0.95)])
        # Inward-facing edge labels can meet their neighbours even when their
        # anchors are well separated. Check the actual rendered text boxes.
        box = artist.get_window_extent(renderer).padded(1.5 * points_to_pixels)
        if any(box.overlaps(previous) for previous in label_boxes):
            artist.remove()
            continue
        label_boxes.append(box)
        labels.append(artist)
    return labels


def plot_scan(data, options=None):
    """Return (figure, diagnostics); mode labels always refer to actual data rows."""
    options = options or PlotOptions()
    if options.style not in {"both", "growth", "modes"}:
        raise ValueError("style must be both, growth, or modes")
    if not math.isfinite(options.pressure_scale) or options.pressure_scale <= 0:
        raise ValueError("pressure_scale must be finite and positive")
    if options.levels < 2 or options.label_every < 0 or options.max_labels < 0:
        raise ValueError("levels must be at least 2; label controls must be nonnegative")
    if not data.finite_axes.any():
        raise ValueError("No cases have finite pedestal pressure and current fraction.")
    experimental_index, experimental_notes = _experimental_case(data, options)
    if not getattr(options, "show", False):
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    styles = ["growth", "modes"] if options.style == "both" else [options.style]
    settings = {
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 11,
        "axes.titlesize": 12, "axes.linewidth": 0.8, "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, len(styles), figsize=(12.8 if len(styles) == 2 else 7.2, 6.4),
                                 squeeze=False)
        axes = axes[0]
        x, y = _coordinates(data, options)
        mesh = build_triangulation(data)
        notes = list(data.warnings) + mesh.notes + experimental_notes
        experimental_artists = []
        drawing_mesh = _drawing_mesh(mesh, data, options)
        pressure_unit = options.pressure_unit or data.pressure_unit
        pressure_label = r"$P_{\mathrm{ped}}$" + (f" ({pressure_unit})" if pressure_unit else "")
        current_label = r"$I_{\mathrm{ped}}/I_p$"
        missing = data.finite_axes & ~data.usable
        mode_known = data.unstable & np.isfinite(data.mode)
        mode_unknown = data.unstable & ~np.isfinite(data.mode)
        actual_method = mesh.method if drawing_mesh is not None and "growth" in styles and data.unstable.any() else "points"
        for ax, style in zip(axes, styles):
            ax.set_box_aspect(1)
            ax.set_facecolor("white")
            ax.set_xlabel(current_label if options.swap_axes else pressure_label, labelpad=8)
            ax.set_ylabel(pressure_label if options.swap_axes else current_label, labelpad=8)
            ax.set_title("Maximum growth rate" if style == "growth" else "Dominant toroidal mode", pad=12)
            ax.set_axisbelow(True)
            ax.grid(True, color="#dce1e8", linestyle=":", linewidth=0.7)
            ax.tick_params(direction="in", top=True, right=True, labelsize=10)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            formatter = ScalarFormatter(useOffset=False, useMathText=True)
            formatter.set_powerlimits((-3, 4))
            (ax.yaxis if options.swap_axes else ax.xaxis).set_major_formatter(formatter)
            if style == "growth":
                if data.unstable.any():
                    values = data.gamma[data.usable]
                    cmap, norm, ticks = _colour_mapping(values, plt.get_cmap("viridis"))
                    artist = None
                    growth_mesh = drawing_mesh
                    if growth_mesh is not None:
                        # Linear interpolation is identically zero only when
                        # all three vertices are stable. Leave those triangles
                        # white, preserving the existing unavailable-data mask.
                        # Whitening the lowest contour band instead would also
                        # hide a finite range of weak positive growth rates.
                        zero_triangles = np.all(data.stable[mesh.indices][growth_mesh.triangles], axis=1)
                        contour_mask = zero_triangles.copy()
                        if growth_mesh.mask is not None:
                            contour_mask |= growth_mesh.mask
                        if contour_mask.all():
                            growth_mesh = None
                            actual_method = "points"
                        else:
                            growth_mesh.set_mask(contour_mask)
                    if growth_mesh is not None:
                        high = float(np.max(values))
                        if np.min(values) == high:
                            half = max(high * 0.05, 1e-12)
                            levels = [high - half, high + half]
                        else:
                            levels = np.linspace(0.0, high, options.levels + 1)
                        # Dummy values are confined to masked/unused vertices.
                        # Cells containing an unavailable result are never drawn.
                        z = np.where(data.usable[mesh.indices], data.gamma[mesh.indices], 0.0)
                        try:
                            artist = ax.tricontourf(growth_mesh, z, levels=levels, cmap=cmap, norm=norm)
                        except (RuntimeError, ValueError) as error:
                            notes.append(f"Contour interpolation failed; showing measured points ({error}).")
                            actual_method = "points"
                    if artist is None:
                        artist = ax.scatter(x[data.unstable], y[data.unstable], c=data.gamma[data.unstable], cmap=cmap,
                                            norm=norm, s=31, edgecolors="#27303d", linewidths=0.25, zorder=3)
                    else:
                        ax.scatter(x[data.unstable], y[data.unstable], s=7, color="#263442", alpha=0.65, zorder=3)
                    _colourbar(fig, artist, ax, options.gamma_label, ticks=ticks)
                else:
                    ax.text(0.5, 0.97, "All usable cases stable" if data.stable.any() else "No usable growth rates",
                            transform=ax.transAxes, ha="center", va="top", fontsize=9, color="#475569")
            elif mode_known.any():
                cmap = LinearSegmentedColormap.from_list("dominant_mode", ["#fff033", "#f54020", "#171717"])
                cmap, norm, ticks = _colour_mapping(data.mode[mode_known], cmap, integer=True)
                artist = ax.scatter(x[mode_known], y[mode_known], c=data.mode[mode_known],
                                    cmap=cmap, norm=norm, marker="s", s=27, edgecolors="#303030",
                                    linewidths=0.35, zorder=3)
                _colourbar(fig, artist, ax, r"$n_{\max}$", ticks=ticks, integer=True)
            else:
                ax.text(0.5, 0.97, "No unstable modes found" if data.stable.any() else "No mode numbers available",
                        transform=ax.transAxes, ha="center", va="top", fontsize=9, color="#475569")
            if data.stable.any():
                ax.scatter(x[data.stable], y[data.stable], s=24, marker="o", facecolors="white",
                           edgecolors="#64748b", linewidths=0.8, zorder=4)
            if missing.any():
                ax.scatter(x[missing], y[missing], s=24, marker="x", color="#7b8490", linewidths=0.85, zorder=5)
            if style == "modes" and mode_unknown.any():
                ax.scatter(x[mode_unknown], y[mode_unknown], s=27, marker="D", facecolors="none",
                           edgecolors="#64748b", linewidths=0.8, zorder=4)
            if experimental_index is not None:
                star = ax.scatter([x[experimental_index]], [y[experimental_index]],
                                  marker="*", s=EXPERIMENTAL_SIZE, facecolors=EXPERIMENTAL_COLOUR,
                                  edgecolors="#111827", linewidths=1.0, zorder=8,
                                  path_effects=[patheffects.withStroke(linewidth=3.0, foreground="white")])
                experimental_artists.append(star)
            # Failed points with coordinates remain within the plotted domain.
            finite_x, finite_y = x[data.finite_axes], y[data.finite_axes]
            for setter, values in ((ax.set_xlim, finite_x), (ax.set_ylim, finite_y)):
                low, high = float(values.min()), float(values.max())
                margin = 0.045 * (high - low) if high > low else max(abs(low) * 0.05, 0.01)
                setter(low - margin, high + margin)
        handles = []
        if experimental_index is not None:
            label = (f"Experimental (FPI={options.experimental_fpi:g}, "
                     f"FCUR={options.experimental_fcur:g})")
            if not data.usable[experimental_index]:
                label += "; stability unavailable"
            handles.append(Line2D([], [], linestyle="none", marker="*", markersize=13,
                                  markerfacecolor=EXPERIMENTAL_COLOUR, markeredgecolor="#111827",
                                  markeredgewidth=1.0, label=label))
        if data.stable.any():
            handles.append(Line2D([], [], linestyle="none", marker="o", markersize=5,
                                  markerfacecolor="white", markeredgecolor="#64748b",
                                  label=r"Stable ($\gamma_{\max}=0$)" if "growth" in styles else "Stable"))
        if missing.any():
            handles.append(Line2D([], [], linestyle="none", marker="x", markersize=5,
                                  color="#7b8490", label="Failed / unavailable"))
        if mode_unknown.any() and "modes" in styles:
            handles.append(Line2D([], [], linestyle="none", marker="D", markersize=5,
                                  markerfacecolor="none", markeredgecolor="#64748b", label="Mode number unavailable"))
        fig.suptitle(options.title or "Pedestal edge stability", fontsize=14, y=0.975)
        legend_bottom = 0.045
        if handles:
            columns = min(len(handles), 3 if len(styles) == 2 else 2)
            rows = math.ceil(len(handles) / columns)
            legend_bottom = 0.10 + 0.035 * (rows - 1)
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025),
                       ncol=columns, frameon=False, fontsize=9, handletextpad=0.45, columnspacing=1.5)
        fig.tight_layout(rect=(0.015, legend_bottom, 0.99, 0.92), w_pad=3.0)
        # Final axes/colorbar positions are needed for meaningful label spacing.
        fig.canvas.draw()
        labels = []
        for ax in axes:
            labels.extend(_label_modes(ax, data, x, y, options, fig, experimental_index))
        if data.unstable.any() and mode_unknown.any():
            notes.append(f"{int(mode_unknown.sum())} unstable cases have no usable dominant mode number.")
        if (~data.finite_axes).any():
            notes.append(f"{int((~data.finite_axes).sum())} cases have no finite coordinates and cannot be placed.")
        return fig, {
            "method": actual_method, "used": int(data.usable.sum()),
            "excluded": int((~data.usable).sum()), "labels": len(labels),
            "label_artists": labels, "warnings": list(dict.fromkeys(notes)),
            "experimental_index": experimental_index,
            "experimental_case": data.case[experimental_index] if experimental_index is not None else None,
            "experimental_artists": experimental_artists,
        }


def _nonnegative(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return result


def _positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"plot_edge_stability.py {VERSION}")
    parser.add_argument("--root", type=Path, default=Path("scan"), help="scan directory (default: scan)")
    parser.add_argument("--csv", type=Path, help="input CSV instead of ROOT/data.csv")
    parser.add_argument("--style", choices=("both", "growth", "modes"), default="both")
    parser.add_argument("--output", type=Path, help="output prefix; a .png/.pdf/.svg suffix selects one file")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"])
    parser.add_argument("--swap-axes", action="store_true", help="put current fraction horizontally and pressure vertically")
    parser.add_argument("--pressure-scale", type=float, default=1.0, help="multiply CSV pressure by this factor")
    parser.add_argument("--pressure-unit", help="pressure axis unit label (default: CSV pressure_unit)")
    parser.add_argument("--gamma-label", default=r"$\gamma_{\max}$", help="growth-rate colourbar label; no unit conversion")
    parser.add_argument("--levels", type=_positive, default=16, help="number of filled growth intervals (at least 2)")
    parser.add_argument("--label-every", type=_nonnegative, default=2, help="logical grid stride for n labels; 0 disables")
    parser.add_argument("--max-labels", type=_nonnegative, default=50, help="maximum n labels per panel")
    parser.add_argument("--experimental-fpi", type=float, default=1.0,
                        help="FPI of the experimental case (default: 1)")
    parser.add_argument("--experimental-fcur", type=float, default=1.0,
                        help="FCUR of the experimental case (default: 1)")
    parser.add_argument("--no-experimental", dest="show_experimental", action="store_false",
                        help="omit the experimental-case star")
    parser.add_argument("--title", help="figure title")
    parser.add_argument("--dpi", type=_positive, default=300, help="PNG resolution (default: 300)")
    parser.add_argument("--show", action="store_true", help="also open a window if an interactive Matplotlib backend is available")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    source = args.csv if args.csv is not None else args.root / "data.csv"
    try:
        data = load_scan(source)
        figure, diagnostic = plot_scan(data, args)
        basename = "edge_stability" if args.style == "both" else f"edge_stability_{args.style}"
        prefix = args.output if args.output is not None else source.parent / basename
        if prefix.suffix.lower() in {".png", ".pdf", ".svg"}:
            outputs = [prefix]
        else:
            outputs = [Path(str(prefix) + "." + extension) for extension in dict.fromkeys(args.formats)]
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output, dpi=args.dpi, facecolor="white")
            print("Wrote " + str(output.resolve()))
        print(f"Used {diagnostic['used']} cases; excluded {diagnostic['excluded']}; "
              f"interpolation: {diagnostic['method']}; mode labels: {diagnostic['labels']}.")
        index = diagnostic["experimental_index"]
        if index is not None:
            unit = args.pressure_unit or data.pressure_unit
            print(f"Experimental case: {data.case[index]} "
                  f"(FPI={args.experimental_fpi:g}, FCUR={args.experimental_fcur:g}); "
                  f"P_ped={data.pressure[index] * args.pressure_scale:.8g} {unit}; "
                  f"I_ped/I_p={data.current_fraction[index]:.8g}.")
        for warning in diagnostic["warnings"]:
            print("Note: " + warning, file=sys.stderr)
        from matplotlib import pyplot as plt
        if args.show:
            plt.show()
        plt.close(figure)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
