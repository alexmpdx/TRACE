"""TRACE pipeline — preprocessing + identifyFeatures vein analysis.

Stage 1: preprocessing (landmarks, hinge chop, segmentation).
Stage 2: identifyFeatures (landmark-anchored vein ID, measurements, overlays).
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from identify_features.config import PipelineConfig

# Landmarks-only measurement groups that qualify for the fast-CSV path
# (identify_wing skipped entirely — no segmentation needed). Imported at
# module top so _run()'s fast_csv_path calculation can reference it without
# a lazy import. See measurement_maker.csv_augment.
from measurement_maker.csv_augment import LANDMARK_ONLY_MEASUREMENT_GROUPS  # noqa: E402

logger = logging.getLogger("TRACE")

# User-selectable Stage 2 outputs. Keys are internal IDs; values are GUI labels.
# vein_overlay and intervein_overlay together produce a single overlay PNG; the
# checkbox combination controls what gets drawn:
#   both selected  → combined vein + intervein overlay
#   vein only      → vein-only overlay (intervein pipeline skipped for speed)
#   intervein only → intervein-only overlay (no vein layers)
#   neither        → no overlay PNG written
OUTPUT_TYPES = OrderedDict(
    [
        ("wing_isolated_image", "Isolated wing image"),
        ("chopped_image", "Wing after hinge removal"),
        ("landmarks_overlay", "Landmark points overlay"),
        ("landmarks_geojson", "Landmark predictions GeoJSON"),
        ("boundary_polygon_overlay", "Boundary landmark polygon overlay"),
        ("segmentation_overlay", "Vein/intervein segmentation overlay"),
        ("segmentation_geojson", "Vein/intervein segmentation GeoJSON"),
        ("geojson", "Named vein and/or intervein GeoJSON"),
        ("vein_overlay", "Vein overlay"),
        ("intervein_overlay", "Intervein region overlay"),
        ("ap_overlay", "A/P compartment overlay"),
        ("cv_ratio_overlay", "CV ratio overlay"),
        ("csv", "Measurements CSV"),
    ]
)

# Per-output tooltips for the GUI checkboxes. Keys match OUTPUT_TYPES.
OUTPUT_TOOLTIPS = {
    "wing_isolated_image": (
        "Save the masked single-wing image produced by wingIsolator. "
        "Requires the wing isolation step to be enabled and a wing-isolation "
        "model to be configured in the Models tab."
    ),
    "chopped_image": ("Save the hinge-removed image written by HingeChopper before segmentation."),
    "landmarks_overlay": ("Render predicted landmark points on a PNG copy of the input image."),
    "landmarks_geojson": (
        "Save the raw per-image landmark predictions as GeoJSON points "
        "(post-rotation, so coordinates align with the final overlays)."
    ),
    "boundary_polygon_overlay": (
        "Render the ring the boundary-polygon quality filter tests (subcostal break → L2.d → L3.d → "
        "L4.d → L5.d → alula notch → L4-L5 → L1-Rs) on a PNG copy of the input image: green when the "
        "ring is simple, red when it self-intersects (the wing is aborted), amber when too few "
        "boundary landmarks were found to test. Written for aborted wings too."
    ),
    "segmentation_overlay": ("Render the raw vein/intervein semantic-segmentation classes on top of the image."),
    "segmentation_geojson": (
        "Save the raw vein/intervein semantic-segmentation polygons as GeoJSON, "
        "before identifyFeatures names veins and regions."
    ),
    "geojson": (
        "Per-wing GeoJSON file with named vein centerlines and intervein region polygons "
        "(consumable by QuPath, napari, etc.)."
    ),
    "vein_overlay": ("Render labeled vein centerlines (L1–L5, ACV, PCV, costa, …) on a PNG copy of the image."),
    "intervein_overlay": (
        "Render named intervein regions (marginal, submarginal, discal, …) on a PNG copy of the image."
    ),
    "ap_overlay": ("Render the anterior/posterior compartments split by the L3-L4 axis."),
    "cv_ratio_overlay": ("Render the cv-ratio (anterior crossvein vs. posterior crossvein position) visualization."),
    "csv": (
        "Single batch-level CSV with one row per image: vein lengths, region areas, "
        "wing dimensions, and any configured custom landmark distances."
    ),
}

# Back-compat: legacy "overlay" key is rewritten to the pair below at the
# entry to trace_folder() / _run(). Anything reading OUTPUT_TYPES sees the
# new keys only.
_LEGACY_OVERLAY_ALIASES = {"overlay": ("vein_overlay", "intervein_overlay")}

# Re-export so GUI/CLI can import groups + labels from a single module.
from identify_features.views.csv_export import (  # noqa: E402
    ALL_MEASUREMENT_GROUPS,
    MEASUREMENT_GROUP_TOOLTIPS,
    MEASUREMENT_GROUPS,
)

# Outputs that require Step 6.1/6.2 (intervein polygon splitting + region naming).
# Used to decide whether to set PipelineConfig.skip_intervein_regions = True
# when nothing requested actually needs the intervein output.
# Note: csv and geojson are content-gated (csv via csv_measurement_groups,
# geojson via _geojson_content_wanted()) so they only contribute to the
# intervein requirement when their respective content flags are on.
_INTERVEIN_DEPENDENT_OUTPUTS = frozenset({"intervein_overlay", "geojson", "csv"})

# Outputs that require Steps 2-6 of identify_wing (skeleton, landmark anchor,
# vein tracing, tissue assignment, intervein). Used to set
# PipelineConfig.skip_vein_tracing when the requested outputs only need Step 1
# artifacts (wing outline + landmarks + wing_solidity).
#
# csv / geojson are content-gated (csv via csv_measurement_groups, geojson via
# _geojson_content_wanted()); they only need vein tracing when their content
# does. Anything else in this set forces the full pipeline.
_VEIN_TRACING_DEPENDENT_OUTPUTS = frozenset({"vein_overlay", "intervein_overlay", "ap_overlay", "geojson", "csv"})
# CSV measurement groups whose columns require vein tracing. wing_area /
# wing_shape read only wing_outline + wing_solidity; cv_ratio reads only
# landmarks. Everything else needs traced veins.
_VEIN_TRACING_DEPENDENT_CSV_GROUPS = frozenset({"vein_lengths", "intervein_areas", "ap_areas"})

# Number of images processed as one preprocess → analyze → wipe cycle.
# Each image's Stage-1 pass writes intermediate OME-TIFFs (rescaled,
# wing-isolated, hinge-chopped, rotated) + segmentation/landmarks
# GeoJSONs to a shared TemporaryDirectory (see _run below). Before this
# constant existed, that dir was written by every image up-front and
# only cleaned up in the finally block, so a 4000+ image batch filled
# the disk mid-run (reported at ~1700 images in the 2026-08-17 log).
#
# Chunking caps peak intermediate disk usage at roughly
# CHUNK_SIZE × per-image-intermediates. With a conservative estimate of
# ~15-30 MB per image (rescaled + isolated + chopped + rotated OME-TIFFs
# for a typical wing), a size of 100 caps peak at ~1.5-3 GB — safe on
# every desktop / laptop TRACE ships to. Landmark GPU batching still
# fires within each chunk; the batching benefit is retained.
_INTERMEDIATE_CHUNK_SIZE = 100


# Files the per-chunk wipe must NOT delete. The landmark GeoJSONs are read
# AFTER the chunk loop finishes — the batch CSV block (both the identifyFeatures
# augmentation path and the landmarks-only fast path) resolves
# ``user_dist_landmark_paths`` at that point, and every one of those paths
# points into ``preproc_dir``. Wiping them left the writers with paths whose
# ``.exists()`` was False, and both writers treat "file gone" exactly like
# "landmark absent": every cell blank, one WARNING per wing per pair, no error.
# That was bug report #37 (v0.2.30, every measurement column empty for a
# 97-image run) — introduced by the chunking refactor (13ea8fb0), which added
# the wipe without noticing the cross-chunk read.
#
# Keeping them costs nothing against the disk-full problem the wipe exists to
# solve: a landmarks GeoJSON is ~13 points (a couple of KB), versus the
# multi-MB OME-TIFFs that actually filled the disk. Even a 5000-image batch
# retains only a few MB, and the run-end TemporaryDirectory.cleanup() (or the
# user's own intermediates folder, when keep_intermediates is on) removes them.
#
# Covers both Stage-3 output (``<stem>_landmarks.geojson``) and Stage-6's
# rotated rewrite (``<stem>_rotated_landmarks.geojson``); PipelineResult
# rebinds ``landmarks_geojson_path`` to the latter when rotation runs.
_WIPE_KEEP_SUFFIXES = ("_landmarks.geojson",)

# Second net, under the containment check in _wipe_preproc_dir. Nothing the
# pipeline writes into preproc_dir uses any of these names or extensions —
# every final artifact goes to `output_dir` directly (the CSV at
# `output_dir / csv_filename`, overlays at `output_dir / f"{stem}_*.png"`,
# GeoJSONs copied out of preproc_dir into `output_dir`), and the GUI's run
# bookkeeping (`run.log`, `settings.yaml`, `_run_state.json`) sits in the run
# folder alongside them. So these entries can only ever fire if preproc_dir
# has come to point somewhere it shouldn't, in which case not deleting is
# strictly the right answer. `.csv.append_source` is the resume/append staging
# copy — the one file whose loss silently destroys prior-slice rows (the
# v0.2.25 / bug #36 data-loss guard exists for exactly that).
_WIPE_NEVER_DELETE_SUFFIXES = (".csv", ".csv.append_source", ".log", ".yaml")
_WIPE_NEVER_DELETE_NAMES = ("_run_state.json",)


def _stage_csv_append_source(
    csv_path: Path,
    *,
    merging_slice: bool,
    append_from_csv: Optional[Path],
    csv_filename_override: Optional[str],
) -> Optional[Path]:
    """Move an existing CSV aside so its rows can be folded into this run's CSV.

    Returns the ``.csv.append_source`` path the old rows now live at, or None
    when there is nothing to fold in. ``_finish_csv_append`` merges it back.

    In-place merge (the existing ``csv_path`` is moved aside): a resume slice
    (``merging_slice``), or ``append_from_csv`` naming ``csv_path`` itself — the
    rerun-failed "Append to existing CSV" branch. The latter must not depend on
    the skip set: a rerun whose skip set happens to be empty would otherwise
    overwrite the CSV it was asked to append to.

    Cross-file append: ``append_from_csv`` names a different file (a prior
    run's CSV picked at output-folder selection); it is moved into this run's
    append-source slot.
    """
    if csv_filename_override:
        return None
    staged = csv_path.with_suffix(".csv.append_source")
    same_file = append_from_csv is not None and append_from_csv.resolve() == csv_path.resolve()
    if (merging_slice or same_file) and csv_path.is_file():
        source = csv_path
    elif append_from_csv is not None and not same_file and append_from_csv.is_file():
        source = append_from_csv
    else:
        return None
    try:
        source.replace(staged)
    except OSError as exc:
        logger.warning("CSV append: cannot move %s to %s: %s", source, staged, exc)
        return None
    return staged


def _finish_csv_append(csv_path: Path, csv_append_source: Optional[Path]) -> None:
    """Fold the rows staged by ``_stage_csv_append_source`` back into ``csv_path``.

    DATA-LOSS GUARD (v0.2.25 fix, bug report #36): the staged file is only
    deleted AFTER a successful merge. ``merge_resume_csv`` swallows its own
    exceptions and returns 0, so deleting unconditionally destroyed every
    un-re-processed row whenever the read failed.

    If this run wrote no CSV at all (every image failed again), the staged file
    is moved back to ``csv_path`` so the prior rows stay where the user expects
    them instead of hiding under a ``.append_source`` name.
    """
    if csv_append_source is None or not csv_append_source.is_file():
        return
    from TRACE.run_state import count_csv_rows, merge_resume_csv

    if not csv_path.is_file():
        try:
            csv_append_source.replace(csv_path)
            logger.info("CSV append: this run produced no rows; kept the existing rows in %s", csv_path)
        except OSError as exc:
            logger.warning("CSV append: cannot restore %s to %s: %s", csv_append_source, csv_path, exc)
        return

    source_had_rows = count_csv_rows(csv_append_source) > 0
    try:
        appended = merge_resume_csv(csv_path, csv_append_source)
    except Exception:
        appended = 0
        logger.exception("CSV resume: merge raised")
    if appended:
        logger.info("CSV resume: folded %d row(s) from prior slice into %s", appended, csv_path)
        csv_append_source.unlink(missing_ok=True)
    elif source_had_rows:
        logger.warning(
            "CSV resume: merge appended 0 rows despite the prior-slice CSV having data "
            "(this can happen if every specimen in the prior CSV was also re-processed "
            "this slice, OR if the merger silently dropped rows for a reason logged by "
            "TRACE.run_state above). PRESERVING %s so no prior data is lost — you can "
            "inspect it directly, or rename it back to .csv to recover.",
            csv_append_source,
        )
    else:
        # Empty source (header-only or missing) — safe to delete.
        csv_append_source.unlink(missing_ok=True)


def _wipe_preproc_dir(preproc_dir: Path, output_dir: Optional[Path] = None) -> None:
    """Delete every direct child of `preproc_dir` (files + subfolders).

    Used between chunks to keep intermediate disk usage bounded. The
    dir itself is preserved so the next chunk can write into it
    without re-creating. Errors are logged and swallowed — a leaked
    intermediate file will get cleaned up by the finally block's
    TemporaryDirectory.cleanup() anyway; nothing about a cleanup
    failure should abort the run.

    Only DIRECT children are touched — never `preproc_dir` itself, and
    the iteration never walks upward — so nothing outside the
    intermediates dir is reachable in the first place.

    Args:
        preproc_dir: The intermediates dir to empty.
        output_dir: The run's final-output dir, when known. Passing it
            enables the containment check below; omitting it (tests,
            older callers) only skips that check.

    Safety, in three layers:

      1. Containment. `preproc_dir` must be strictly INSIDE `output_dir`
         (the keep_intermediates case, `output_dir / "intermediates"`) or
         entirely outside it (the TemporaryDirectory case). If it ever
         resolves to `output_dir` itself or to one of its parents, this
         wipe would take the run's own CSV, overlays and manifest with it,
         so we log an error and delete nothing. That can't happen today —
         `preproc_dir` is assigned in exactly one place — but it is the
         failure mode that would cost a user their whole run, and a
         refactor is all it would take.
      2. `_WIPE_KEEP_SUFFIXES` — files a later stage of THIS run still
         needs to read (see that constant).
      3. `_WIPE_NEVER_DELETE_*` — final-output / run-bookkeeping names
         that must never be deleted by a cleanup pass (see above).
    """
    import shutil

    if not preproc_dir.is_dir():
        return

    if output_dir is not None:
        try:
            resolved_preproc = preproc_dir.resolve()
            resolved_output = output_dir.resolve()
            if resolved_preproc == resolved_output or resolved_preproc in resolved_output.parents:
                logger.error(
                    "chunk cleanup: refusing to wipe %s — it is the output dir %s (or a parent of it). "
                    "Wiping would delete this run's CSV, overlays and manifest. Intermediates will "
                    "accumulate for the rest of this run instead.",
                    resolved_preproc,
                    resolved_output,
                )
                return
        except OSError as exc:
            logger.warning("chunk cleanup: cannot resolve %s / %s: %s", preproc_dir, output_dir, exc)
            return

    for child in preproc_dir.iterdir():
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            elif child.name.endswith(_WIPE_KEEP_SUFFIXES):
                continue
            elif child.name.endswith(_WIPE_NEVER_DELETE_SUFFIXES) or child.name in _WIPE_NEVER_DELETE_NAMES:
                logger.warning(
                    "chunk cleanup: not deleting %s — it looks like a final output, not an intermediate",
                    child,
                )
            else:
                child.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("chunk cleanup: could not remove %s: %s", child, exc)


def _geojson_content_wanted(
    outputs: set[str],
    csv_measurement_groups: set[str],
) -> tuple[bool, bool]:
    """Decide which GeoJSON content to write to mirror the user's other choices.

    The GeoJSON intermediate output should reflect whatever the user actually
    asked for in the main Outputs panel:
      - vein_overlay or csv-with-vein_lengths   → write veins
      - intervein_overlay or csv-with-intervein_areas → write regions
      - both flavors → write both
      - neither (user picked nothing or only outputs that don't speak to
        vein vs. intervein) → write both (the safe full-content default)

    Returns ``(write_veins, write_regions)``.
    """
    wants_veins = "vein_overlay" in outputs or ("csv" in outputs and "vein_lengths" in csv_measurement_groups)
    wants_intervein = "intervein_overlay" in outputs or (
        "csv" in outputs and "intervein_areas" in csv_measurement_groups
    )
    if not (wants_veins or wants_intervein):
        # Nothing explicit — default geojson to full content (and let the
        # caller decide whether to run the full pipeline).
        return True, True
    return wants_veins, wants_intervein


# Outputs that are upstream/intermediate artifacts (preprocessing or raw analysis files).
# In the GUI these live in the Settings dialog → General tab. The remaining keys are
# "final" outputs (overlays + CSV) shown in the main-window Outputs group.
INTERMEDIATE_OUTPUTS = frozenset(
    {
        "wing_isolated_image",
        "chopped_image",
        "landmarks_overlay",
        "landmarks_geojson",
        "boundary_polygon_overlay",
        "segmentation_overlay",
        "segmentation_geojson",
        "geojson",
    }
)


@dataclass
class TraceResult:
    """Result of the TRACE pipeline for a single image."""

    image_path: Path
    output_geojson_path: Optional[Path] = None
    overlay_path: Optional[Path] = None
    ap_overlay_path: Optional[Path] = None
    cv_ratio_overlay_path: Optional[Path] = None
    chopped_image_path: Optional[Path] = None
    wing_isolated_image_path: Optional[Path] = None
    landmarks_overlay_path: Optional[Path] = None
    landmarks_geojson_path: Optional[Path] = None
    # Written even when Stage 2 aborted the wing (quality-gate rejection), since the
    # self-intersecting ring is exactly what the user wants to look at in that case.
    boundary_polygon_overlay_path: Optional[Path] = None
    segmentation_overlay_path: Optional[Path] = None
    segmentation_geojson_path: Optional[Path] = None
    error: Optional[str] = None
    # "preprocessing", "analysis", "wing_isolation", or — for a garbage-filter abort — the
    # specific filter label (e.g. "solidity", "fragmentation", "uncalled vein tissue",
    # "missing veins"; see garbage_detector.FILTER_LABELS).
    error_stage: Optional[str] = None


DEFAULT_MAX_WORKERS = 1

# Per-output preprocessing requirements: (needs_landmarks, needs_hinge, needs_segmentation).
# Used by _required_stages() to skip upstream work the requested outputs don't depend on.
# Note: Stage 2 (wing isolation) is gated by the presence of a wing-isolation model dir,
# not by this table. The "wing_isolated_image" output is produced as a side effect of
# Stage 2 having run; selecting it without a wing-isolation model just yields nothing.
_OUTPUT_STAGE_REQUIREMENTS = {
    "wing_isolated_image": (False, False, False),
    "chopped_image": (True, True, False),
    "landmarks_overlay": (True, False, False),
    "landmarks_geojson": (True, False, False),
    "boundary_polygon_overlay": (True, False, False),  # drawn straight from the Stage-1 landmarks
    "segmentation_overlay": (True, True, True),
    "segmentation_geojson": (True, True, True),
    "geojson": (True, True, True),
    "vein_overlay": (True, True, True),
    "intervein_overlay": (True, True, True),
    "ap_overlay": (True, True, True),
    "cv_ratio_overlay": (
        True,
        False,
        False,
    ),  # only landmarks — see fast-path in _analyze_one and 2026-08-19 plan Phase 1
    "csv": (True, True, True),
}

# Outputs that require running Stage 2 (identifyFeatures analysis), as
# opposed to just copying / rendering preprocessing artifacts.
#
# NOTE: cv_ratio_overlay used to be listed here but was moved out
# (2026-08-19 pipeline-efficiency plan, Phase 1). Its render function
# in identify_features/views/overlay.py:render_cv_ratio_overlay only
# reads four landmark points (L1-Rs, L3.d, ACV.p, PCV.a) off
# wing_result.landmarks — no veins, no tissue, no intervein regions.
# So it can render directly from the Stage-1 landmarks GeoJSON without
# invoking identify_wing. The _analyze_one branch that renders the
# overlay handles the fast-path construction of a landmarks-only
# WingResult when the wing_result argument is None.
_STAGE2_ANALYSIS_OUTPUTS = {
    "geojson",
    "vein_overlay",
    "intervein_overlay",
    "ap_overlay",
    "csv",
}


def _required_stages(outputs: set[str]) -> tuple[bool, bool, bool]:
    """Compute the minimal set of preprocessing stages needed to produce `outputs`.

    Returns (needs_landmarks, needs_hinge, needs_segmentation).
    """
    needs_lm = needs_hinge = needs_seg = False
    for key in outputs:
        lm, hinge, seg = _OUTPUT_STAGE_REQUIREMENTS.get(key, (True, True, True))
        needs_lm = needs_lm or lm
        needs_hinge = needs_hinge or hinge
        needs_seg = needs_seg or seg
    return (needs_lm, needs_hinge, needs_seg)


def resolve_skip_intervein_regions(
    outputs: set[str],
    csv_measurement_groups: set[str],
) -> bool:
    """Return True when the pipeline can skip §6.1/§6.2 intervein passes.

    Shared between _run() (which sets `config.skip_intervein_regions` from
    this at run start) and the GUI (which needs the SAME value to pick
    the right Stage-2 wall-time share for progress-weight math). Before
    this helper existed the two paths computed the flag independently and
    the GUI always used the dataclass default (False) — inflating Stage 2's
    share to 83% for csv-with-cv_ratio-only runs and blowing up the ETA
    display by ~3× (spec'd 2026-08-20). Any change here MUST match what
    the pipeline itself would do.

    Skip logic:
      - csv is intervein-dependent only when its "intervein_areas" group
        is on.
      - geojson is intervein-dependent only when its content — mirrored
        from the user's other choices — actually wants regions.
      - Any other _INTERVEIN_DEPENDENT_OUTPUTS member forces intervein on.
    """
    csv_needs_intervein = "csv" in outputs and "intervein_areas" in csv_measurement_groups
    _, gj_writes_regions = _geojson_content_wanted(outputs, csv_measurement_groups)
    geojson_needs_intervein = "geojson" in outputs and gj_writes_regions
    always_intervein = outputs & (_INTERVEIN_DEPENDENT_OUTPUTS - {"csv", "geojson"})
    return not (always_intervein or csv_needs_intervein or geojson_needs_intervein)


def resolve_skip_vein_tracing(
    outputs: set[str],
    csv_measurement_groups: set[str],
) -> bool:
    """Return True when identify_wing can stop after Step 1 (Tier-2 fast path).

    Steps 2-6 (skeleton graph, landmark anchor, wing axis, vein tracing, tissue
    assignment, intervein splitting/naming) become pure waste when the requested
    outputs only consume wing outline + landmarks + wing_solidity — e.g. a
    CSV containing only wing_area / wing_shape / cv_ratio columns.

    Shared between _run() (which sets config.skip_vein_tracing from this at
    run start) and the GUI (which needs the same value to pick the right
    Stage-2 wall-time share for progress-weight math). Must stay in sync with
    the identify_wing Step-1 guard.

    Skip logic:
      - csv is vein-tracing-dependent only when at least one selected
        measurement group needs traced veins (vein_lengths / intervein_areas /
        ap_areas). wing_area / wing_shape / cv_ratio are Step-1-only.
      - geojson is vein-tracing-dependent only when its content (mirrored from
        the user's other choices) actually wants veins or regions.
      - Any other _VEIN_TRACING_DEPENDENT_OUTPUTS member forces the full pipeline.
    """
    csv_needs_veins = "csv" in outputs and bool(csv_measurement_groups & _VEIN_TRACING_DEPENDENT_CSV_GROUPS)
    gj_writes_veins, gj_writes_regions = _geojson_content_wanted(outputs, csv_measurement_groups)
    geojson_needs_veins = "geojson" in outputs and (gj_writes_veins or gj_writes_regions)
    always_veins = outputs & (_VEIN_TRACING_DEPENDENT_OUTPUTS - {"csv", "geojson"})
    return not (always_veins or csv_needs_veins or geojson_needs_veins)


# ---------------------------------------------------------------------------
# Progress-bar weight model
# ---------------------------------------------------------------------------
# Baseline wall-time shares for a "default" all-outputs run, measured on a
# 133-image / 47-min reference (Workers=5). The progress bar uses these to map
# Stage 1 and Stage 2 image-count events onto a single 0–100 scale, so the bar
# fills monotonically across the whole pipeline instead of restarting at 0%
# when Stage 2 begins.
#
# Within-stage component shares (also from the reference run):
#   Stage 1 (≈17% of total):
#     wing_isolation ≈ 7.5% of total
#     segmentation   ≈ 6.7% of total
#     everything else ≈ 2.8% of total
#   Stage 2 (≈83% of total):
#     intervein splitter ≈ 70% of total
#     everything else    ≈ 13% of total
#
# When the user turns off wing isolation or skips the intervein steps, we
# subtract that component's slice and renormalize. The shares are approximate
# (per-image timing varies wildly with image content), but they're far more
# accurate than treating Stage 1 and Stage 2 as equal-weight bars.
_PROGRESS_STAGE1_TOTAL_SHARE = 17.0
_PROGRESS_STAGE2_TOTAL_SHARE = 83.0
_PROGRESS_S1_WING_ISO_SHARE = 7.5
_PROGRESS_S2_INTERVEIN_SHARE = 70.0


def compute_progress_weights(
    outputs: set[str],
    *,
    wing_isolation_enabled: bool,
    skip_intervein_regions: bool,
    skip_vein_tracing: bool = False,
) -> tuple[float, float]:
    """Return (stage1_share, stage2_share) summing to 1.0.

    Used by the GUI progress bar to place Stage 1 and Stage 2 events on a
    unified 0–100 scale that reflects their relative wall-time cost. Falls
    back to (1.0, 0.0) when no Stage 2 outputs are selected — or when Stage 2
    is running in the Tier-2 fast path (skip_vein_tracing=True), whose Step-1-
    only cost is a rounding error compared to Stage 1.
    """
    has_stage2 = bool(_STAGE2_ANALYSIS_OUTPUTS & outputs)
    # Tier-2 fast path: identify_wing returns after Step 1 (a few ms per
    # image). Treat it like no-Stage-2 for progress purposes — the ETA math
    # otherwise inflates the remaining time by assigning Stage 2 a share it
    # won't actually consume.
    if not has_stage2 or skip_vein_tracing:
        return (1.0, 0.0)

    s1 = _PROGRESS_STAGE1_TOTAL_SHARE
    s2 = _PROGRESS_STAGE2_TOTAL_SHARE
    if not wing_isolation_enabled:
        s1 -= _PROGRESS_S1_WING_ISO_SHARE
    # The intervein splitter is gated by `skip_intervein_regions` (set
    # automatically when no intervein-dependent outputs are requested).
    needs_intervein = bool(_INTERVEIN_DEPENDENT_OUTPUTS & outputs)
    if skip_intervein_regions or not needs_intervein:
        s2 -= _PROGRESS_S2_INTERVEIN_SHARE

    total = s1 + s2
    if total <= 0:
        # Defensive — shouldn't happen but avoid div-by-zero.
        return (1.0, 0.0)
    return (s1 / total, s2 / total)


# BGR fallback colors for segmentation classes if the GeoJSON feature has no color.
_SEG_FALLBACK_COLORS = {
    "vein": (0, 0, 200),
    "intervein": (200, 120, 0),
}


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' to an OpenCV BGR tuple. Returns (128,128,128) on bad input."""
    try:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (b, g, r)
    except (ValueError, IndexError, TypeError):
        return (128, 128, 128)


def _iter_polygon_rings(geometry: dict):
    """Yield numpy int32 arrays for each polygon ring in a GeoJSON geometry."""
    import numpy as np

    if geometry is None:
        return
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if gtype == "Polygon":
        polys = [coords]
    elif gtype == "MultiPolygon":
        polys = coords
    else:
        return
    for poly in polys:
        for ring in poly:
            pts = np.array(ring, dtype=np.float32)
            if pts.shape[0] < 3:
                continue
            yield pts.astype(np.int32).reshape(-1, 1, 2)


def _render_segmentation_overlay(
    base_bgr,
    seg_geojson_path: Path,
    out_path: Path,
    alpha: float = 0.45,
    inverse_scale: float = 1.0,
) -> bool:
    """Render vein/intervein polygons from a segmentation GeoJSON over the base image.

    Returns True on success, False if the GeoJSON is missing or has no drawable
    features.

    `inverse_scale` is applied to every coordinate before drawing — used when
    the GeoJSON is in rescaled-pixel space (Stage 1 resolutionAdjust active)
    but the base image has already been resized back to original resolution.
    """
    import cv2

    try:
        with open(seg_geojson_path) as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("segmentation_overlay: cannot read %s: %s", seg_geojson_path, exc)
        return False

    if inverse_scale != 1.0:
        from resolutionAdjust import inverse_transform_geojson

        # `inverse_transform_geojson` takes scale_factor; pass 1/inverse_scale so
        # coords get multiplied by inverse_scale.
        data = inverse_transform_geojson(data, 1.0 / inverse_scale)

    features = data.get("features", []) if isinstance(data, dict) else []
    if not features:
        return False

    fill = base_bgr.copy()
    drew_any = False
    for feat in features:
        props = feat.get("properties", {}) or {}
        cls = props.get("class") or props.get("classification", {}).get("name")
        if cls not in ("vein", "intervein"):
            continue
        color = (
            _hex_to_bgr(props.get("color", ""))
            if props.get("color")
            else _SEG_FALLBACK_COLORS.get(cls, (180, 180, 180))
        )
        rings = list(_iter_polygon_rings(feat.get("geometry")))
        if not rings:
            continue
        cv2.fillPoly(fill, rings, color)
        drew_any = True

    if not drew_any:
        return False

    blended = cv2.addWeighted(fill, alpha, base_bgr, 1.0 - alpha, 0)
    # Re-draw crisp outlines on the blended image.
    for feat in features:
        props = feat.get("properties", {}) or {}
        cls = props.get("class") or props.get("classification", {}).get("name")
        if cls not in ("vein", "intervein"):
            continue
        color = (
            _hex_to_bgr(props.get("color", ""))
            if props.get("color")
            else _SEG_FALLBACK_COLORS.get(cls, (180, 180, 180))
        )
        rings = list(_iter_polygon_rings(feat.get("geometry")))
        if rings:
            cv2.polylines(blended, rings, True, color, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), blended))


def _render_landmarks_overlay(
    base_bgr,
    landmarks_geojson_path: Path,
    out_path: Path,
    inverse_scale: float = 1.0,
    landmark_size_scale: float = 1.0,
    show_landmark_labels: bool = True,
) -> bool:
    """Render landmark points from a landmarks GeoJSON over the base image.

    `inverse_scale` multiplies every point coordinate before drawing — used when
    the GeoJSON is in rescaled-pixel space and the base image has already been
    resized back to original resolution.

    `landmark_size_scale` multiplies the auto-derived dot radius / font
    size / halo thickness in ``draw_landmarks_on_image``; the same value is
    used by the CV-ratio overlay so a single "Landmark point size" spinbox
    in the GUI drives every landmark-drawing output.

    `show_landmark_labels` — when False, dots are drawn without their name
    labels. Toggled by the "Show landmark point labels" checkbox in
    More output options.
    """
    import cv2

    from landmark_locator.names import canonical_landmark_name

    try:
        with open(landmarks_geojson_path) as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("landmarks_overlay: cannot read %s: %s", landmarks_geojson_path, exc)
        return False

    predictions: dict[str, tuple[float, float]] = {}
    for feat in data.get("features", []) if isinstance(data, dict) else []:
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        coords = geom.get("coordinates")
        if not coords or len(coords) < 2:
            continue
        props = feat.get("properties", {}) or {}
        name = props.get("classification", {}).get("name") if isinstance(props.get("classification"), dict) else None
        name = canonical_landmark_name(name or props.get("name") or props.get("class") or f"lm_{len(predictions)}")
        predictions[name] = (float(coords[0]) * inverse_scale, float(coords[1]) * inverse_scale)

    if not predictions:
        return False

    try:
        from landmark_locator.scripts.visualize import draw_landmarks_on_image

        rendered = draw_landmarks_on_image(
            base_bgr,
            predictions,
            size_scale=landmark_size_scale,
            show_labels=show_landmark_labels,
        )
    except Exception:
        logger.exception("landmarks_overlay: draw_landmarks_on_image failed")
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), rendered))


def _render_boundary_polygon_overlay(
    base_bgr,
    landmarks_geojson_path: Path,
    out_path: Path,
    inverse_scale: float = 1.0,
    landmark_size_scale: float = 1.0,
    show_landmark_labels: bool = True,
) -> bool:
    """Render the boundary-landmark ring from a landmarks GeoJSON over the base image.

    Reads the Stage-1 GeoJSON directly (not a ``WingResult``) so the overlay can be
    produced for wings that ``identify_wing`` never returned — the quality-gate
    rejections — and on the landmarks-only CSV fast path where ``identify_wing`` never
    runs. The ring's colour is decided by recomputing the boundary-polygon test on the
    loaded points, so it reflects the geometry even when the filter itself was disabled.

    ``inverse_scale`` multiplies every coordinate before drawing (rescaled-pixel GeoJSON
    over an original-resolution base), same contract as ``_render_landmarks_overlay``.
    """
    from shapely.geometry import Point as _Point

    from identify_features.models.datatypes import Landmark as _Landmark
    from identify_features.models.geojson_io import load_landmarks_geojson as _load_lm
    from identify_features.views.overlay import render_boundary_polygon_overlay_to_file

    try:
        landmarks = _load_lm(Path(landmarks_geojson_path))
    except Exception as exc:
        logger.warning("boundary_polygon_overlay: cannot read %s: %s", landmarks_geojson_path, exc)
        return False
    if inverse_scale != 1.0:
        landmarks = {
            name: _Landmark(name=name, point=_Point(lm.x * inverse_scale, lm.y * inverse_scale), reliable=lm.reliable)
            for name, lm in landmarks.items()
        }
    try:
        return render_boundary_polygon_overlay_to_file(
            base_bgr,
            landmarks,
            out_path,
            landmark_size_scale=landmark_size_scale,
            show_landmark_labels=show_landmark_labels,
        )
    except Exception:
        logger.exception("boundary_polygon_overlay: render failed for %s", landmarks_geojson_path)
        return False


def build_cv_ratio_wing_result(
    landmarks_geojson_path: Path,
    specimen_id: str,
    rescale_factor: float = 1.0,
    um_per_px: Optional[float] = None,
):
    """Build a landmarks-only ``WingResult`` for the CV-ratio overlay fast path.

    When ``cv_ratio_overlay`` is the only Stage-2 output selected, ``identify_wing``
    never runs and there is no ``WingResult`` to draw from. ``render_cv_ratio_overlay``
    only reads four landmark points (L1-Rs, L3.d, ACV.p, PCV.a), so the Stage-1
    landmarks GeoJSON alone is enough — no skeleton, tracing, tissue or intervein
    work needed.

    **Coordinate-space contract.** The Stage-1 GeoJSON is written in RESCALED-pixel
    space, but the overlay base image is inverse-resized back to ORIGINAL-pixel space
    before drawing. So the landmarks must be mapped back too, via the same
    ``inverse_rescale_wing_result`` the normal path applies to its ``WingResult``.
    Skipping that draws every point and line off-canvas, leaving an overlay that
    shows only the fixed-position "CV ratio" readout — the v0.2.16 regression fixed
    in v0.2.29. ``tests/test_cv_ratio_fast_path.py`` pins this.

    Returns the WingResult, or None if the GeoJSON is missing or unreadable.
    """
    from identify_features.models.datatypes import WingResult as _WingResult
    from identify_features.models.geojson_io import load_landmarks_geojson as _load_lm

    if not landmarks_geojson_path or not Path(landmarks_geojson_path).exists():
        return None
    try:
        wing_result = _WingResult(
            specimen_id=specimen_id,
            landmarks=_load_lm(Path(landmarks_geojson_path)),
        )
        if rescale_factor and rescale_factor != 1.0:
            from resolutionAdjust import inverse_rescale_wing_result

            inverse_rescale_wing_result(wing_result, rescale_factor, um_per_px=um_per_px)
        return wing_result
    except Exception:
        logger.exception(
            "cv_ratio_overlay: could not build landmarks-only WingResult from %s",
            landmarks_geojson_path,
        )
        return None


def group_batch_gate_configs(preproc_results) -> list[tuple[list[str], dict]]:
    """Group a chunk's preprocessing results by the batch gate config they share.

    ``PipelineResult.gate_config_resolved`` is the same dict object for every
    image a ``process_folder`` call gated together, and None in fixed mode, so
    the grouping is by identity. Returns ``[(basenames, gate_config), ...]`` —
    normally one entry per chunk, empty when the batch gate was off.
    """
    groups: dict[int, tuple[list[str], dict]] = {}
    for r in preproc_results:
        cfg = getattr(r, "gate_config_resolved", None)
        if cfg is None:
            continue
        names, _ = groups.setdefault(id(cfg), ([], cfg))
        names.append(Path(r.image_path).name)
    return list(groups.values())


def trace_folder(
    input_dir: Path,
    output_dir: Path,
    landmark_checkpoint: Path,
    segmentation_model_dir: Path,
    config: Optional["PipelineConfig"] = None,
    device=None,
    keep_intermediates: bool = False,
    outputs: Optional[set[str]] = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    show_vein_tissue: bool = False,
    progress_callback=None,
    include_unreliable_landmarks: bool = False,
    landmark_batch_size: Optional[int] = None,
    gate_override: Optional[dict] = None,
    wing_isolation_model_dir: Optional[Path] = None,
    wing_expand_fraction: float = 0.05,
    recursive: bool = False,
    do_rotation: bool = True,
    rotation_mirror_correct: bool = False,
    user_landmark_distances: Optional[list[dict]] = None,
    csv_measurement_groups: Optional[set[str]] = None,
    target_um_per_px: Optional[float] = None,
    rescale_tolerance_low: float = 0.85,
    rescale_tolerance_high: float = 1.15,
    skip_image_basenames: Optional[set[str]] = None,
    csv_filename_override: Optional[str] = None,
    csv_filename: Optional[str] = None,
    append_from_csv: Optional[Path] = None,
    pause_event: Optional["threading.Event"] = None,
    on_image_complete=None,
    on_image_failed_preproc=None,
    on_image_failed_analysis=None,
    on_batch_gate_resolved=None,
    show_color_key: bool = True,
    show_ectopic_labels: bool = True,
    show_region_labels: bool = True,
    show_landmark_labels: bool = True,
    vein_simplify_tolerance_px: float = 0.0,
    ectopic_label_font_scale: float = 1.0,
    landmark_size_scale: float = 1.0,
    show_compartment_labels: bool = True,
) -> list[TraceResult]:
    """Run the TRACE pipeline on a folder of wing images.

    Args:
        input_dir: Folder containing wing images (.tif, .bmp, .png, .jpg, .psd).
        output_dir: Where to write results.
        landmark_checkpoint: Path to landmark model .pt file.
        segmentation_model_dir: Path to segmentation model directory.
        config: identifyFeatures PipelineConfig. None means use defaults.
            Scale (µm/px) is read from config.um_per_px.
        device: Torch device (None for auto-detect).
        keep_intermediates: If True, keep preprocessing files in output/intermediates/.
        outputs: Which Stage 2 outputs to produce. Keys from OUTPUT_TYPES.
            None means all outputs. Empty set skips Stage 2 entirely.
        max_workers: Number of wings to process in parallel. Applies to BOTH
            Stage 1 (preprocessing — hinge chop and segmentation per image)
            and Stage 2 (identifyFeatures analysis). The landmark forward pass
            is still GPU-batched in one call upfront via landmark_batch_size.
            Values <=1 run everything sequentially.
        show_vein_tissue: If True, the per-wing overlay PNG fills buffered vein
            tissue polygons. Default False draws skeleton centerlines only.
        progress_callback: callable(image_index, total, image_name, stage, detail).
        include_unreliable_landmarks: If True, landmarks that fail the LandmarkLocator
            confidence gate are still written to downstream stages (marked reliable=false).
            Core-landmark failures always abort the image regardless of this flag.
        landmark_batch_size: Batch size for the landmark forward pass. None defaults to
            `max_workers` so the GUI's Workers spinbox controls both Stage 2 parallelism
            and Stage 1 batching. 1 disables batching, larger values trade memory for
            throughput.
        gate_override: Optional confidence-gate override applied at predictor construction
            time. Same shape as the `confidence:` block in `configs/default.yaml` —
            populated by the GUI's Landmarks tab or by `--gate-override-yaml` on the CLI.
        wing_isolation_model_dir: Optional Stage 2 — when set, a modelTOjson wing-id
            model produces a wing/background segmentation, wingIsolator masks all but
            the main wing, and the masked image becomes the input to LandmarkLocator
            and downstream stages. None disables Stage 2 entirely.
        wing_expand_fraction: Stage 2 buffer (fraction of sqrt(wing area)). Default 0.05.

    Returns:
        List of TraceResult, one per input image.
    """
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if outputs is None:
        outputs = set(OUTPUT_TYPES.keys())
    else:
        # Migrate legacy "overlay" → both new keys so old configs/CLI invocations
        # keep producing the combined overlay.
        outputs = set(outputs)
        for legacy_key, replacements in _LEGACY_OVERLAY_ALIASES.items():
            if legacy_key in outputs:
                outputs.discard(legacy_key)
                outputs.update(replacements)

    if config is None:
        from identify_features.config import PipelineConfig

        config = PipelineConfig()

    # Default measurement groups: all of them.
    if csv_measurement_groups is None:
        csv_measurement_groups = set(ALL_MEASUREMENT_GROUPS)
    else:
        csv_measurement_groups = set(csv_measurement_groups)

    # Skip §6.1/§6.2 (the resource-heavy intervein passes) when no requested
    # output depends on intervein region data. §6.3 vein tissue assignment
    # still runs because vein_overlay / overlay rendering needs tissue polygons.
    # CSV is intervein-dependent only when its "intervein_areas" group is on.
    # GeoJSON is intervein-dependent only when its content (mirrored from the
    # user's other choices) actually wants regions.
    #
    # The output-driven decision is authoritative: we always write True or False
    # here (rather than only writing True when nothing needs intervein) so that
    # a config passed in with skip_intervein_regions=True from a preset or
    # saved-settings JSON can't silently kill intervein_overlay output.
    config.skip_intervein_regions = resolve_skip_intervein_regions(outputs, csv_measurement_groups)
    # Tier-2 fast path: skip identify_wing Steps 2-6 when nothing selected
    # actually needs traced veins. See resolve_skip_vein_tracing docstring —
    # it must stay in sync with the guard at
    # identifyFeatures/identify_features/controllers/pipeline.py:identify_wing.
    # The GUI computes the same value at run start via the shared resolver so
    # its progress-weight math matches what the pipeline will actually do.
    config.skip_vein_tracing = resolve_skip_vein_tracing(outputs, csv_measurement_groups)

    if keep_intermediates:
        preproc_dir = output_dir / "intermediates"
        preproc_dir.mkdir(parents=True, exist_ok=True)
        temp_dir_obj = None
    else:
        temp_dir_obj = tempfile.TemporaryDirectory(prefix="trace_preproc_")
        preproc_dir = Path(temp_dir_obj.name)

    # Default landmark batch size to max_workers if the caller didn't specify.
    effective_workers = max(1, int(max_workers))
    effective_batch = landmark_batch_size if (landmark_batch_size and landmark_batch_size > 0) else effective_workers

    try:
        return _run(
            input_dir=input_dir,
            output_dir=output_dir,
            preproc_dir=preproc_dir,
            landmark_checkpoint=landmark_checkpoint.resolve(),
            segmentation_model_dir=segmentation_model_dir.resolve(),
            config=config,
            device=device,
            outputs=outputs,
            max_workers=effective_workers,
            show_vein_tissue=show_vein_tissue,
            progress_callback=progress_callback,
            include_unreliable_landmarks=include_unreliable_landmarks,
            landmark_batch_size=effective_batch,
            gate_override=gate_override,
            wing_isolation_model_dir=wing_isolation_model_dir.resolve() if wing_isolation_model_dir else None,
            wing_expand_fraction=wing_expand_fraction,
            keep_intermediates=keep_intermediates,
            recursive=recursive,
            do_rotation=do_rotation,
            rotation_mirror_correct=rotation_mirror_correct,
            user_landmark_distances=user_landmark_distances,
            csv_measurement_groups=csv_measurement_groups,
            target_um_per_px=target_um_per_px,
            rescale_tolerance_low=rescale_tolerance_low,
            rescale_tolerance_high=rescale_tolerance_high,
            skip_image_basenames=skip_image_basenames,
            csv_filename_override=csv_filename_override,
            csv_filename=csv_filename,
            append_from_csv=append_from_csv,
            pause_event=pause_event,
            on_image_complete=on_image_complete,
            on_image_failed_preproc=on_image_failed_preproc,
            on_image_failed_analysis=on_image_failed_analysis,
            on_batch_gate_resolved=on_batch_gate_resolved,
            show_color_key=show_color_key,
            show_ectopic_labels=show_ectopic_labels,
            show_region_labels=show_region_labels,
            show_landmark_labels=show_landmark_labels,
            vein_simplify_tolerance_px=vein_simplify_tolerance_px,
            ectopic_label_font_scale=ectopic_label_font_scale,
            landmark_size_scale=landmark_size_scale,
            show_compartment_labels=show_compartment_labels,
        )
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()


def _apply_deferred_quality_fences(
    config,
    wing_results: list[tuple[str, object]],
    stage2_by_stem: dict[str, tuple[TraceResult, str]],
    on_image_failed_analysis=None,
) -> set[str]:
    """Judge batch-mode garbage filters now that the whole run has completed.

    Resolves every deferred fence (``garbage_detector.apply_deferred_batch_fences``) over
    the completed wings, then for each rejected wing: deletes the Stage-2 outputs it
    wrote (all but the boundary-polygon overlay, which is kept for rejected wings on the
    inline path too), rewrites its ``TraceResult`` in place into the same shape an
    inline ``GarbageRejection`` produces, and notifies the host so the GUI row flips to
    failed and the manifest records the Stage-2 failure. Returns the rejected stems.
    """
    from identify_features.garbage_detector import apply_deferred_batch_fences, filter_label

    outcome = apply_deferred_batch_fences(config, wing_results)
    for fence in outcome.fences:
        logger.info("Batch quality threshold — %s", fence.describe())
    if not outcome.rejections:
        return set()

    _OUTPUT_PATH_FIELDS = (
        "output_geojson_path",
        "overlay_path",
        "ap_overlay_path",
        "cv_ratio_overlay_path",
        "chopped_image_path",
        "wing_isolated_image_path",
        "landmarks_overlay_path",
        "landmarks_geojson_path",
        "segmentation_overlay_path",
        "segmentation_geojson_path",
    )
    rejected: set[str] = set()
    for stem, verdict in outcome.rejections.items():
        entry = stage2_by_stem.get(stem)
        if entry is None:
            logger.warning("deferred quality fence rejected %s but no Stage-2 result is recorded for it", stem)
            continue
        trace_result, basename = entry
        stage = filter_label(verdict.filter_name)
        error_text = f"Aborted by quality gate ({stage}): {verdict.reason}"
        logger.info("Analysis aborted for %s (batch threshold) [%s]: %s", stem, stage, verdict.reason)
        for field_name in _OUTPUT_PATH_FIELDS:
            path = getattr(trace_result, field_name, None)
            if path is not None:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("%s: could not remove %s after batch rejection: %s", stem, path, exc)
                setattr(trace_result, field_name, None)
        trace_result.error = error_text
        trace_result.error_stage = stage
        rejected.add(stem)
        if on_image_failed_analysis is not None:
            try:
                on_image_failed_analysis(basename, error_text)
            except Exception:
                logger.exception("image-failed callback raised for %s", basename)
    return rejected


def _run(
    input_dir: Path,
    output_dir: Path,
    preproc_dir: Path,
    landmark_checkpoint: Path,
    segmentation_model_dir: Path,
    config: "PipelineConfig",
    device,
    outputs: set[str],
    max_workers: int,
    show_vein_tissue: bool,
    progress_callback,
    include_unreliable_landmarks: bool = False,
    landmark_batch_size: Optional[int] = None,
    gate_override: Optional[dict] = None,
    wing_isolation_model_dir: Optional[Path] = None,
    wing_expand_fraction: float = 0.05,
    keep_intermediates: bool = False,
    recursive: bool = False,
    do_rotation: bool = True,
    rotation_mirror_correct: bool = False,
    user_landmark_distances: Optional[list[dict]] = None,
    csv_measurement_groups: Optional[set[str]] = None,
    target_um_per_px: Optional[float] = None,
    rescale_tolerance_low: float = 0.85,
    rescale_tolerance_high: float = 1.15,
    skip_image_basenames: Optional[set[str]] = None,
    csv_filename_override: Optional[str] = None,
    csv_filename: Optional[str] = None,
    append_from_csv: Optional[Path] = None,
    pause_event: Optional["threading.Event"] = None,
    on_image_complete=None,
    on_image_failed_preproc=None,
    on_image_failed_analysis=None,
    on_batch_gate_resolved=None,
    show_color_key: bool = True,
    show_ectopic_labels: bool = True,
    show_region_labels: bool = True,
    show_landmark_labels: bool = True,
    vein_simplify_tolerance_px: float = 0.0,
    ectopic_label_font_scale: float = 1.0,
    landmark_size_scale: float = 1.0,
    show_compartment_labels: bool = True,
) -> list[TraceResult]:
    """Internal implementation — separated so temp dir cleanup is in the caller."""
    from preprocessing.pipeline import PipelineResult as _PreprocResult
    from preprocessing.pipeline import discover_images, process_folder

    # Fast path: only the batch CSV is requested and every selected column is
    # derivable from landmarks alone — either user-configured landmark-distance
    # pairs, or landmark-only measurement groups (cv_ratio). We can skip
    # identifyFeatures entirely AND skip hinge chopping + segmentation, since
    # measurementMaker only needs the landmark GeoJSONs to compute distances.
    #
    # wing_area / wing_shape don't qualify — they need the wing outline
    # (segmentation-derived). Those cases go through Phase B's Tier-2 fast
    # path inside identify_wing instead (skip_vein_tracing=True; identify_wing
    # returns after Step 1, still needing segmentation to build the outline).
    requested_analysis_outputs = _STAGE2_ANALYSIS_OUTPUTS & outputs
    _landmark_only_groups_selected = bool(
        csv_measurement_groups and csv_measurement_groups.issubset(LANDMARK_ONLY_MEASUREMENT_GROUPS)
    )
    fast_csv_path = requested_analysis_outputs == {"csv"} and (
        bool(user_landmark_distances) or _landmark_only_groups_selected
    )

    if fast_csv_path:
        # Landmarks only — measurementMaker doesn't need vein tissue or hinge masks.
        # If the user also requested intermediate artifacts that need other
        # stages (chopped_image, segmentation_overlay), promote those stages.
        needs_lm = True
        needs_hinge = "chopped_image" in outputs
        needs_seg = "segmentation_overlay" in outputs
        stages = (needs_lm, needs_hinge, needs_seg)
    else:
        stages = _required_stages(outputs)
        needs_lm, needs_hinge, needs_seg = stages

    # --- Stage 1: Preprocessing ---
    logger.info("=== Stage 1: Preprocessing (stages=%s) ===", stages)

    if not any(stages):
        # Nothing to preprocess and nothing to analyze — emit empty TraceResults per image.
        return [TraceResult(image_path=img) for img in discover_images(input_dir, recursive=recursive)]

    # -- Discover the full image list once so chunk slicing is stable and
    #    progress numbering can span the whole batch instead of per-chunk. --
    all_images = discover_images(input_dir, recursive=recursive)
    if skip_image_basenames:
        active_images = [im for im in all_images if im.name not in skip_image_basenames]
    else:
        active_images = list(all_images)
    grand_total_active = len(active_images)

    # OUTER accumulators — populated across chunks so the CSV block at the
    # end of _run sees the whole batch, not just the last chunk.
    results: list[TraceResult] = []
    batch_results: list[tuple[str, object]] = []
    # stem -> (TraceResult, original basename) for every wing that completed Stage 2.
    # Read by the deferred batch-threshold pass after the chunk loop (see
    # _apply_deferred_quality_fences), which needs to flip a completed wing to
    # rejected and tell the host which image row that is.
    stage2_by_stem: dict[str, tuple[TraceResult, str]] = {}
    # specimen stem → path to its landmarks geojson, for post-CSV
    # user-distance augmentation. Written from within _analyze_one; read
    # by the CSV block after the chunk loop finishes.
    user_dist_landmark_paths: dict[str, Path] = {}
    # (stem, WingResult) for every wing that completed Stage 2 — superset of batch_results
    # (which only fills when a CSV is requested). Input to the deferred batch-threshold pass.
    all_wing_results: list[tuple[str, object]] = []
    failed_preproc_lock = threading.Lock()

    def _signal_failed_preproc(image_basename: str, error_text: str) -> None:
        """Thread-safe wrapper around the host's on_image_failed_preproc
        callback. Called for each image whose Stage 1 errored out so the
        host (GUI) can mark it in the manifest. On resume with unchanged
        settings, the host adds these to skip_image_basenames so Stage 1
        doesn't re-attempt them — see run_state.RunManifest.

        ``error_text`` carries the human-readable error so the GUI can
        surface it next to the failed image in the list. May be the
        empty string when no upstream error message was provided.
        """
        if on_image_failed_preproc is None:
            return
        with failed_preproc_lock:
            try:
                on_image_failed_preproc(image_basename, error_text)
            except Exception:
                logger.exception("on_image_failed_preproc callback raised")

    # Damp both size-slider deltas by 1/4 before handing them to the render
    # functions. The raw formulas (quadratic on landmark dot radius, linear
    # on ectopic font) grew far too fast per spinbox step — a bump from 1.0
    # → 2.0 quadrupled the dot area, which felt "way too quickly". The
    # transform keeps 1.0 as the identity value (no change) and shrinks
    # every displacement from 1.0 to 25% of its raw magnitude:
    #    effective = 1 + (raw - 1) * 0.25
    # so spin=2.0 → 1.25, spin=5.0 → 2.0, spin=10.0 → 3.25, spin=0.1 → 0.775.
    # Applied ONCE outside the chunk loop so the damping doesn't compound
    # across chunks (which would silently shrink the effect on each chunk).
    _SIZE_SLIDER_DAMPING = 0.25
    landmark_size_scale = 1.0 + (landmark_size_scale - 1.0) * _SIZE_SLIDER_DAMPING
    ectopic_label_font_scale = 1.0 + (ectopic_label_font_scale - 1.0) * _SIZE_SLIDER_DAMPING

    interrupted = False
    paused = False
    chunk_offset = 0
    # Cross-chunk offset for Stage-2 (analysis) progress emission. Each
    # chunk's _emit_progress reads this value and adds its per-chunk idx,
    # so the GUI sees a continuous 1..grand_total counter across chunks
    # rather than the counter resetting to 1 at every chunk boundary
    # (which broke the ETA math after the chunking refactor). Advanced
    # by len(successful_preproc) at the end of each chunk's Stage 2.
    analysis_index_offset = 0
    _total_chunks = max(1, (grand_total_active + _INTERMEDIATE_CHUNK_SIZE - 1) // _INTERMEDIATE_CHUNK_SIZE)

    # Cross-chunk model caches. process_folder used to init these as
    # function-local dicts, meaning every chunk paid a full torch.load
    # for the landmark predictor + segmentation model + optional
    # wing-isolation model. On a 4843-image batch that's 49 reloads
    # of each model (~25-50 s wasted per model). Hoisting the dicts
    # here amortizes the load to once per run. See 2026-08-20 plan
    # Phase 1.
    landmark_predictor_cache: dict = {}
    dl_model_cache: dict = {}

    # ==================================================================
    # Chunked preprocess → analyze → wipe cycle. See
    # _INTERMEDIATE_CHUNK_SIZE (module-level constant) for the sizing
    # derivation. Fixes the disk-full mid-run bug where every image's
    # Stage-1 intermediates accumulated in a single TemporaryDirectory
    # from run start to run end.
    # ==================================================================
    for _chunk_start in range(0, grand_total_active, _INTERMEDIATE_CHUNK_SIZE):
        if interrupted:
            break
        if pause_event is not None and pause_event.is_set():
            paused = True
            break
        _chunk_num = _chunk_start // _INTERMEDIATE_CHUNK_SIZE + 1
        _chunk_images = active_images[_chunk_start : _chunk_start + _INTERMEDIATE_CHUNK_SIZE]
        # Skip everything OUTSIDE this chunk (plus the caller's pre-existing
        # skip set from resume / user unchecks). Reuses process_folder's
        # existing skip filter, so no signature change was needed.
        _chunk_names = {p.name for p in _chunk_images}
        _inverted_skip = {p.name for p in all_images if p.name not in _chunk_names}
        if skip_image_basenames:
            _inverted_skip |= set(skip_image_basenames)

        def _preproc_progress(idx, total, name, status, _offset=chunk_offset):
            # Emit against the batch-wide total so the GUI progress bar
            # doesn't reset each chunk. process_folder passes its own
            # per-chunk `total` which we ignore in favor of grand_total_active.
            if progress_callback:
                progress_callback(_offset + idx, grand_total_active, name, "preprocessing", status)

        logger.info(
            "=== Chunk %d/%d: preprocessing %d image(s) ===",
            _chunk_num,
            _total_chunks,
            len(_chunk_images),
        )

        chunk_preproc = process_folder(
            input_dir=input_dir,
            output_dir=preproc_dir,
            landmark_checkpoint=landmark_checkpoint,
            segmentation_model_dir=segmentation_model_dir,
            stages=stages,
            device=device,
            keep_chopped=("chopped_image" in outputs),
            progress_callback=_preproc_progress,
            include_unreliable_landmarks=include_unreliable_landmarks,
            landmark_batch_size=landmark_batch_size,
            gate_override=gate_override,
            max_workers=max_workers,
            wing_model_dir=wing_isolation_model_dir,
            wing_expand_fraction=wing_expand_fraction,
            keep_intermediates=keep_intermediates,
            recursive=recursive,
            do_rotation=do_rotation,
            rotation_mirror_correct=rotation_mirror_correct,
            input_um_per_px=config.um_per_px,
            target_um_per_px=target_um_per_px,
            rescale_tolerance_low=rescale_tolerance_low,
            rescale_tolerance_high=rescale_tolerance_high,
            auto_detect_um_per_px=getattr(config, "auto_detect_um_per_px", False),
            skip_image_basenames=_inverted_skip,
            pause_event=pause_event,
            predictor_cache=landmark_predictor_cache,
            model_cache=dl_model_cache,
        )

        # Batch landmark gate: hand the host the gate config this chunk actually
        # applied (per_landmark thresholds derived from the chunk) with the
        # images it covered, so the landmark inspector can re-gate with the same
        # fences instead of the fixed values a single image falls back to.
        if on_batch_gate_resolved is not None:
            for _names, _cfg in group_batch_gate_configs(chunk_preproc):
                try:
                    on_batch_gate_resolved(_names, _cfg)
                except Exception:
                    logger.exception("on_batch_gate_resolved callback raised")

        successful_preproc: list[_PreprocResult] = []
        for r in chunk_preproc:
            missing_seg = needs_seg and not r.segmentation_geojson_path
            if r.error is not None or missing_seg:
                err_stage = r.error_stage or "preprocessing"
                results.append(
                    TraceResult(
                        image_path=r.image_path,
                        error=r.error or "No segmentation output produced",
                        error_stage=err_stage,
                    )
                )
                # Record the Stage-1 failure so the host's manifest grows a
                # failed_preproc_images entry. On a same-settings resume the
                # host adds this to the next Stage 1's skip set — gate
                # failures aren't going to change without a settings change.
                error_text = r.error or "No segmentation output produced"
                _signal_failed_preproc(r.image_path.name, error_text)
            else:
                successful_preproc.append(r)

        logger.info(
            "Chunk %d/%d: preprocessed %d/%d image(s) successfully",
            _chunk_num,
            _total_chunks,
            len(successful_preproc),
            len(chunk_preproc),
        )

        # Stage 1 → Stage 2 boundary: if pause caught us inside or right after
        # Stage 1, do NOT start identifyFeatures. The successful_preproc list
        # may already be short (Stage 1 paused partway), but even the images
        # that did finish Stage 1 here will be re-discovered on resume — they
        # aren't in the manifest's completed_images yet, so the next run will
        # re-preprocess them and analyze them in one pass. Honor the pause
        # straight away so the user sees the button flip to "Resume" within
        # seconds rather than after a Stage 2 sweep over whatever happened to
        # finish Stage 1.
        if pause_event is not None and pause_event.is_set():
            logger.info(
                "Pipeline paused after Stage 1: %d image(s) finished preprocessing this slice "
                "but Stage 2 was skipped; they will be re-processed on resume",
                len(successful_preproc),
            )
            paused = True
            _wipe_preproc_dir(preproc_dir, output_dir)
            break

        if not successful_preproc:
            _wipe_preproc_dir(preproc_dir, output_dir)
            continue

        if not outputs:
            logger.info("=== Stage 2: skipped (no outputs selected) ===")
            for preproc_result in successful_preproc:
                results.append(TraceResult(image_path=preproc_result.image_path))
            _wipe_preproc_dir(preproc_dir, output_dir)
            continue

        # --- Stage 2: identifyFeatures ---
        logger.info(
            "=== Stage 2: identifyFeatures (outputs=%s, workers=%d) ===",
            sorted(outputs),
            max_workers,
        )

        import cv2

        from identify_features.controllers.pipeline import identify_wing
        from identify_features.garbage_detector import GarbageRejection
        from identify_features.views.csv_export import export_csv_batch
        from identify_features.views.geojson_export import export_geojson
        from identify_features.views.overlay import (
            render_ap_overlay_to_file,
            render_cv_ratio_overlay_to_file,
            render_overlay_to_file,
        )

        # `fast_csv_path` was computed at the top of _run and already trimmed the
        # preprocessing stages. Here it just disables Stage 2 analysis.
        needs_analysis = bool(requested_analysis_outputs) and not fast_csv_path
        if fast_csv_path:
            _fp_pairs = len(user_landmark_distances) if user_landmark_distances else 0
            _fp_groups = sorted((csv_measurement_groups or set()) & LANDMARK_ONLY_MEASUREMENT_GROUPS)
            logger.info(
                "=== Stage 2 fast path: writing landmarks-only CSV without identifyFeatures "
                "(%d pair(s), groups=%s) ===",
                _fp_pairs,
                _fp_groups,
            )

        scale = config.um_per_px
        total = len(successful_preproc)
        stage2_slots: list[Optional[TraceResult]] = [None] * total
        csv_slots: list[Optional[tuple[str, object]]] = [None] * total
        # stem -> WingResult for this chunk (filled whether or not CSV is requested).
        stage2_wing_results: dict[str, object] = {}
        # user_dist_landmark_paths is initialized ONCE before the chunk loop
        # so it accumulates across chunks. The CSV block (fires once after
        # all chunks) needs paths from every image, not just the last chunk.

        progress_lock = threading.Lock()
        cancel_event = threading.Event()
        completion_lock = threading.Lock()

        def _emit_progress(idx: int, stem: str, detail: str):
            # Emit against the batch-wide counter, not the per-chunk one,
            # so the GUI's stage-throughput math sees a continuous count
            # across chunks. grand_total_active is an upper bound (some
            # images may fail Stage 1 and never reach Stage 2), which is
            # fine — the counter simply asymptotes below 100% at the end
            # of the run, and the CSV block still fires as usual.
            if progress_callback is None:
                return
            with progress_lock:
                progress_callback(
                    analysis_index_offset + idx,
                    grand_total_active,
                    stem,
                    "analysis",
                    detail,
                )

        def _signal_complete(image_basename: str, success: bool, error_text: str = "") -> None:
            """Thread-safe wrapper around the per-image-completion callbacks.

            Called once per image after Stage 2 attempt. Dispatches based on
            outcome:
              - success=True  → on_image_complete (resume bookkeeping + GUI
                "Succeeded" status).
              - success=False → on_image_failed_analysis (GUI "Failed"
                status, with error_text) AND on_image_complete (the manifest
                still records failed Stage 2 images as "done" so they're
                not retried on resume without an explicit settings change).

            ``error_text`` carries the human-readable error for the GUI to
            surface next to the failed row. Ignored on success.
            """
            with completion_lock:
                try:
                    if not success and on_image_failed_analysis is not None:
                        on_image_failed_analysis(image_basename, error_text)
                    if on_image_complete is not None:
                        on_image_complete(image_basename)
                except Exception:
                    logger.exception("image-completion callback raised")

        def _analyze_one(i: int, preproc_result) -> None:
            if cancel_event.is_set():
                return
            # Pause: between images only — running images finish cleanly so
            # the per-image artifacts aren't half-written. The Stage 2 caller
            # below also checks the event before submitting more work, so
            # ThreadPool workers stop being scheduled after the pause click.
            if pause_event is not None and pause_event.is_set():
                return
            # When recursive discovery flattened the input path into a unique basename,
            # `processed_image_path` points at the renamed copy in preproc_dir; otherwise
            # we fall back to the original input basename for both stem and lookup.
            if preproc_result.processed_image_path is not None:
                stem = preproc_result.processed_image_path.stem
                image_in_preproc = preproc_result.processed_image_path
            else:
                stem = preproc_result.image_path.stem
                image_in_preproc = preproc_dir / preproc_result.image_path.name

            # Per-image log context — handlers prefix records with [<image>].
            # Keep the user's original basename so the log identifies the source file.
            from preprocessing.pipeline import current_image as _current_image

            _current_image.set(preproc_result.image_path.name)

            _emit_progress(i, stem, "starting")
            t0 = time.time()
            # Per-image µm/px. Preprocessing stamps ``effective_um_per_px`` on
            # the result: metadata-derived value when auto-detect was on and the
            # image carried readable metadata, otherwise the caller's fallback
            # (config.um_per_px). Every downstream converter uses this per-image
            # value instead of the shared batch ``scale`` so measurements are
            # accurate even when images came from different microscope sessions.
            per_image_scale = getattr(preproc_result, "effective_um_per_px", None)
            if per_image_scale is None or per_image_scale <= 0:
                per_image_scale = scale

            def _load_overlay_base():
                """Read the overlay base image in ORIGINAL-pixel space, or None.

                Shared by the normal output block and the quality-gate rejection
                handler (which still draws the boundary-polygon overlay). When Stage 1
                rescaled, geometries are mapped back to original pixels, so the base
                follows; rotation (Stage 6) stays baked in — only resolution is undone.
                """
                img_path = image_in_preproc if image_in_preproc.exists() else preproc_result.image_path
                from TRACE.psd_loader import imread_any

                img = imread_any(img_path)
                if img is None:
                    logger.warning("%s: could not read image for overlays, skipping PNG outputs", stem)
                    return None
                sf = getattr(preproc_result, "rescale_factor", 1.0)
                if sf and sf != 1.0:
                    from resolutionAdjust import inverse_resize_image

                    img = inverse_resize_image(img, sf)
                return img

            def _write_boundary_polygon_overlay(base_img) -> Optional[Path]:
                """Render ``<stem>_boundary_polygon_overlay.png`` from the Stage-1 landmarks."""
                lm_gj = preproc_result.landmarks_geojson_path
                if base_img is None or not lm_gj or not Path(lm_gj).exists():
                    return None
                sf = getattr(preproc_result, "rescale_factor", 1.0)
                bp_path = output_dir / f"{stem}_boundary_polygon_overlay.png"
                ok = _render_boundary_polygon_overlay(
                    base_img,
                    Path(lm_gj),
                    bp_path,
                    inverse_scale=(1.0 / sf) if sf and sf != 1.0 else 1.0,
                    landmark_size_scale=landmark_size_scale,
                    show_landmark_labels=show_landmark_labels,
                )
                return bp_path if ok else None

            try:
                wing_result = None
                if needs_analysis:
                    # Build a config carrying this image's scale so identify_wing's
                    # µm-based thresholds (snap radius, sample distances, ectopic
                    # length cutoff, measurements) all convert through the right
                    # µm/px. Cheap dataclass replace; no downstream cache churn.
                    per_image_config = config
                    if per_image_scale is not None and per_image_scale != config.um_per_px:
                        from dataclasses import replace as _replace

                        per_image_config = _replace(config, um_per_px=per_image_scale)
                    wing_result = identify_wing(
                        detection_geojson=preproc_result.segmentation_geojson_path,
                        landmarks_geojson=preproc_result.landmarks_geojson_path,
                        image_path=image_in_preproc if image_in_preproc.exists() else preproc_result.image_path,
                        config=per_image_config,
                        specimen_id=stem,
                    )
                    if wing_result is not None:
                        # Stamp the effective µm/px so batch CSV export uses THIS
                        # specimen's scale on its row instead of a shared batch value.
                        wing_result.um_per_px = per_image_scale

                # Stage 1 inverse: when preprocessing rescaled this image, identify_wing's
                # outputs are in rescaled-pixel space. Map every geometry back to original
                # pixels and recompute cached length/area so CSV + GeoJSON exporters can use
                # this image's µm/px directly.
                rescale_factor = getattr(preproc_result, "rescale_factor", 1.0)
                if wing_result is not None and rescale_factor and rescale_factor != 1.0:
                    from resolutionAdjust import inverse_rescale_wing_result

                    inverse_rescale_wing_result(wing_result, rescale_factor, um_per_px=per_image_scale)

                trace_result = TraceResult(image_path=preproc_result.image_path)

                if "geojson" in outputs and wing_result is not None:
                    gj_path = output_dir / f"{stem}_output.geojson"
                    gj_write_veins, gj_write_regions = _geojson_content_wanted(outputs, csv_measurement_groups)
                    export_geojson(
                        wing_result.veins if gj_write_veins else [],
                        wing_result.intervein_regions if gj_write_regions else [],
                        gj_path,
                        um_per_px=per_image_scale,
                        show_vein_tissue=show_vein_tissue,
                    )
                    trace_result.output_geojson_path = gj_path

                needs_base = bool(
                    {
                        "vein_overlay",
                        "intervein_overlay",
                        "ap_overlay",
                        "cv_ratio_overlay",
                        "landmarks_overlay",
                        "boundary_polygon_overlay",
                        "segmentation_overlay",
                    }
                    & outputs
                )
                base = _load_overlay_base() if needs_base else None

                want_vein = "vein_overlay" in outputs
                want_intervein = "intervein_overlay" in outputs
                if (want_vein or want_intervein) and base is not None and wing_result is not None:
                    ov_path = output_dir / f"{stem}_overlay.png"
                    render_overlay_to_file(
                        base,
                        wing_result.veins,
                        wing_result.intervein_regions,
                        ov_path,
                        show_vein_tissue=show_vein_tissue,
                        show_veins=want_vein,
                        show_regions=want_intervein,
                        vein_color_overrides=config.vein_colors,
                        region_color_overrides=config.region_colors,
                        vein_opacity=config.vein_opacity,
                        intervein_opacity=config.intervein_opacity,
                        show_color_key=show_color_key,
                        show_ectopic_labels=show_ectopic_labels,
                        show_region_labels=show_region_labels,
                        vein_simplify_tolerance_px=vein_simplify_tolerance_px,
                        ectopic_label_font_scale=ectopic_label_font_scale,
                    )
                    trace_result.overlay_path = ov_path

                if "ap_overlay" in outputs and base is not None and wing_result is not None:
                    ap_path = output_dir / f"{stem}_ap_overlay.png"
                    if render_ap_overlay_to_file(
                        base,
                        wing_result,
                        ap_path,
                        show_compartment_labels=show_compartment_labels,
                    ):
                        trace_result.ap_overlay_path = ap_path

                if "cv_ratio_overlay" in outputs and base is not None:
                    # Fast path: when cv_ratio_overlay is selected but no
                    # other Stage-2 output is, identify_wing was never
                    # called and wing_result is None. Since
                    # render_cv_ratio_overlay only reads four landmark
                    # points off wing_result.landmarks (L1-Rs, L3.d,
                    # ACV.p, PCV.a), a WingResult constructed from just
                    # the Stage-1 landmarks GeoJSON is sufficient — no
                    # skeleton, tracing, tissue, or intervein work
                    # needed. Saves minutes per image on batches where
                    # CV-ratio is the only requested overlay. See the
                    # 2026-08-19 pipeline-efficiency plan Phase 1.
                    cv_wing_result = wing_result
                    if cv_wing_result is None:
                        # See build_cv_ratio_wing_result for the coordinate-space
                        # contract — the Stage-1 GeoJSON is in rescaled-pixel space
                        # and has to be mapped back to match `base`.
                        cv_wing_result = build_cv_ratio_wing_result(
                            preproc_result.landmarks_geojson_path,
                            stem,
                            rescale_factor=rescale_factor,
                            um_per_px=per_image_scale,
                        )
                    if cv_wing_result is not None:
                        cv_path = output_dir / f"{stem}_cv_ratio_overlay.png"
                        if render_cv_ratio_overlay_to_file(
                            base,
                            cv_wing_result,
                            cv_path,
                            um_per_px=per_image_scale,
                            landmark_size_scale=landmark_size_scale,
                            show_landmark_labels=show_landmark_labels,
                        ):
                            trace_result.cv_ratio_overlay_path = cv_path

                # When Stage 1 rescaled, the saved GeoJSONs are in rescaled-pixel
                # space; pass `inverse_scale = 1/sf` so coords match the resized
                # original-resolution base.
                overlay_inverse_scale = (1.0 / rescale_factor) if rescale_factor and rescale_factor != 1.0 else 1.0

                if "landmarks_overlay" in outputs and base is not None:
                    lm_gj = preproc_result.landmarks_geojson_path
                    if lm_gj and Path(lm_gj).exists():
                        lm_ov_path = output_dir / f"{stem}_landmarks_overlay.png"
                        if _render_landmarks_overlay(
                            base,
                            Path(lm_gj),
                            lm_ov_path,
                            inverse_scale=overlay_inverse_scale,
                            landmark_size_scale=landmark_size_scale,
                            show_landmark_labels=show_landmark_labels,
                        ):
                            trace_result.landmarks_overlay_path = lm_ov_path

                if "boundary_polygon_overlay" in outputs:
                    trace_result.boundary_polygon_overlay_path = _write_boundary_polygon_overlay(base)

                if "segmentation_overlay" in outputs and base is not None:
                    seg_gj = preproc_result.segmentation_geojson_path
                    if seg_gj and Path(seg_gj).exists():
                        seg_ov_path = output_dir / f"{stem}_segmentation_overlay.png"
                        if _render_segmentation_overlay(
                            base, Path(seg_gj), seg_ov_path, inverse_scale=overlay_inverse_scale
                        ):
                            trace_result.segmentation_overlay_path = seg_ov_path

                if "chopped_image" in outputs:
                    chopped_src = getattr(preproc_result, "chopped_image_path", None)
                    if chopped_src and Path(chopped_src).exists():
                        chopped_dst = output_dir / Path(chopped_src).name
                        try:
                            shutil.copy2(chopped_src, chopped_dst)
                            trace_result.chopped_image_path = chopped_dst
                        except OSError as exc:
                            logger.warning("%s: failed to copy chopped image: %s", stem, exc)
                    else:
                        logger.warning("%s: chopped_image requested but no chopped file found", stem)

                if "landmarks_geojson" in outputs:
                    # When Stage 6 rotation runs it writes a separate
                    # ``<stem>_rotated_landmarks.geojson`` and rebinds
                    # ``landmarks_geojson_path`` to it, so this copy picks up the
                    # post-rotation coordinates that align with the landmarks
                    # overlay PNG (the non-rotated ``<stem>_landmarks.geojson``
                    # stays behind in the preproc dir). Copied under the source
                    # name, so a rotated run emits ``_rotated_landmarks.geojson``.
                    lm_src = getattr(preproc_result, "landmarks_geojson_path", None)
                    if lm_src and Path(lm_src).exists():
                        lm_dst = output_dir / Path(lm_src).name
                        try:
                            shutil.copy2(lm_src, lm_dst)
                            trace_result.landmarks_geojson_path = lm_dst
                        except OSError as exc:
                            logger.warning("%s: failed to copy landmarks GeoJSON: %s", stem, exc)
                    else:
                        logger.warning("%s: landmarks_geojson requested but no source file found", stem)

                if "segmentation_geojson" in outputs:
                    # The temp file is bare "<stem>.geojson"; rename on copy so the
                    # user's folder doesn't end up with an ambiguous name next to
                    # the analyzed "<stem>_output.geojson".
                    seg_src = getattr(preproc_result, "segmentation_geojson_path", None)
                    if seg_src and Path(seg_src).exists():
                        seg_dst = output_dir / f"{stem}_segmentation.geojson"
                        try:
                            shutil.copy2(seg_src, seg_dst)
                            trace_result.segmentation_geojson_path = seg_dst
                        except OSError as exc:
                            logger.warning("%s: failed to copy segmentation GeoJSON: %s", stem, exc)
                    else:
                        logger.warning("%s: segmentation_geojson requested but no source file found", stem)

                if "wing_isolated_image" in outputs:
                    wi_src = getattr(preproc_result, "wing_isolated_image_path", None)
                    if wi_src and Path(wi_src).exists():
                        wi_dst = output_dir / Path(wi_src).name
                        try:
                            shutil.copy2(wi_src, wi_dst)
                            trace_result.wing_isolated_image_path = wi_dst
                        except OSError as exc:
                            logger.warning("%s: failed to copy wing-isolated image: %s", stem, exc)
                    else:
                        # Quietly skip — Stage 2 simply wasn't enabled for this run.
                        pass

                stage2_slots[i] = trace_result
                if wing_result is not None:
                    stage2_by_stem[stem] = (trace_result, preproc_result.image_path.name)
                    stage2_wing_results[stem] = wing_result
                if "csv" in outputs:
                    if wing_result is not None:
                        csv_slots[i] = (stem, wing_result)
                    # Always record the landmark path when CSV is requested — both
                    # the augmenter (post-export_csv_batch) and the fast-path
                    # writer rely on it. wing_result may be None on the fast path.
                    lm_gj_path = preproc_result.landmarks_geojson_path
                    if lm_gj_path is not None:
                        user_dist_landmark_paths[stem] = Path(lm_gj_path)

                elapsed = time.time() - t0
                _emit_progress(i, stem, f"done ({elapsed:.1f}s)")

            except InterruptedError:
                cancel_event.set()
                raise
            except GarbageRejection as e:
                # Quality filter aborted this wing — a clean, expected rejection, not a crash.
                # Record just the one-line reason (no traceback) and tag the failure with the
                # specific filter (solidity / fragmentation / uncalled vein tissue / missing
                # veins) so the GUI/log names what failed rather than a generic "quality".
                # The "Aborted by quality gate" prefix is what the GUI's
                # _classify_analysis_failure pattern-matches on to tag the failure as
                # category="gate" — same bucket as landmark confidence-gate aborts, so the
                # "Rerun failed (no quality gates)" button picks them up too.
                from identify_features.garbage_detector import filter_label

                elapsed = time.time() - t0
                stage = filter_label(e.verdict.filter_name)
                logger.info("Analysis aborted for %s (%.1fs) [%s]: %s", stem, elapsed, stage, e)
                rejected = TraceResult(
                    image_path=preproc_result.image_path,
                    error=f"Aborted by quality gate ({stage}): {e}",
                    error_stage=stage,
                )
                # The boundary-polygon overlay is a diagnostic for exactly these wings, so
                # it is written even though every other Stage-2 output is skipped. It only
                # needs the Stage-1 landmarks + the image; never let a render problem mask
                # the (expected) rejection.
                if "boundary_polygon_overlay" in outputs:
                    try:
                        rejected.boundary_polygon_overlay_path = _write_boundary_polygon_overlay(_load_overlay_base())
                    except Exception:
                        logger.exception("%s: boundary-polygon overlay failed after quality-gate abort", stem)
                stage2_slots[i] = rejected
            except Exception as e:
                elapsed = time.time() - t0
                logger.exception("Analysis failed for %s (%.1fs)", stem, elapsed)
                stage2_slots[i] = TraceResult(
                    image_path=preproc_result.image_path,
                    error=f"{e}\n{traceback.format_exc()}",
                    error_stage="analysis",
                )
            finally:
                # Stage 2 attempt finished (success or per-image error) — tell
                # the host this image is "done" for resume bookkeeping.
                #
                # Gate: signal only when stage2_slots[i] was populated. A None
                # slot means either (a) the pause-event short-circuit at the
                # top of _analyze_one fired before any work started, or (b) an
                # InterruptedError unwound through the cancel path (in which
                # case the manifest gets discarded anyway). Either way there's
                # nothing to record. Notably this is NOT gated on pause_event
                # itself — if the user clicked Pause mid-image, the image
                # still finishes cleanly and its artifacts are on disk, so
                # the manifest needs the completion entry to avoid
                # re-processing on resume.
                slot = stage2_slots[i]
                if slot is not None:
                    success = slot.error is None
                    error_text = "" if success else (slot.error or "Stage 2 failed")
                    _signal_complete(preproc_result.image_path.name, success, error_text)

        interrupted = False
        paused = False
        if max_workers <= 1:
            for i, preproc_result in enumerate(successful_preproc):
                if pause_event is not None and pause_event.is_set():
                    paused = True
                    break
                try:
                    _analyze_one(i, preproc_result)
                except InterruptedError:
                    interrupted = True
                    break
        else:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="trace-stage2") as executor:
                futures = {executor.submit(_analyze_one, i, pr): i for i, pr in enumerate(successful_preproc)}
                for fut in as_completed(futures):
                    try:
                        fut.result()
                    except InterruptedError:
                        interrupted = True
                        cancel_event.set()
                    except Exception:
                        logger.exception("Unexpected error in Stage 2 worker")
                    if pause_event is not None and pause_event.is_set():
                        paused = True
                        # Don't cancel — let the in-flight workers finish their
                        # current images cleanly. _analyze_one's own pause check
                        # stops any not-yet-started worker from doing real work.

        for tr in stage2_slots:
            if tr is not None:
                results.append(tr)

        batch_results.extend(entry for entry in csv_slots if entry is not None)
        # Every completed WingResult, whether or not a CSV was requested — the deferred
        # batch-threshold pass judges all of them (an overlay-only run still rejects).
        all_wing_results.extend(stage2_wing_results.items())

        # THE FIX: wipe intermediates so next chunk starts on a clean disk.
        # Bounds peak intermediate usage at CHUNK_SIZE × per-image (a few GB max),
        # instead of the whole batch's worth (which filled disk mid-run on 4000+ image runs).
        _wipe_preproc_dir(preproc_dir, output_dir)

        # Advance both cross-chunk offsets so the next chunk's progress
        # events (both preproc and analysis) continue the batch-wide
        # counter instead of restarting from 1.
        chunk_offset += len(_chunk_images)
        analysis_index_offset += total

    if interrupted:
        raise InterruptedError("Cancelled by user")

    # --- Deferred batch quality thresholds ---
    # Garbage filters in batch_mad mode could not judge any wing until every wing's
    # metric was known (TRACE's chunked Stage 1 → Stage 2 loop never holds the whole
    # batch's GeoJSONs at once, and the association metrics only exist after tracing).
    # They recorded their metric and passed; resolve the fences over the whole run now
    # and flip out-of-fence wings to "aborted by quality gate", exactly as an inline
    # rejection would have. On a paused or resumed run the fence is derived from the
    # wings that completed in THIS slice only.
    if all_wing_results:
        rejected_stems = _apply_deferred_quality_fences(
            config, all_wing_results, stage2_by_stem, on_image_failed_analysis
        )
        if rejected_stems:
            batch_results = [entry for entry in batch_results if entry[0] not in rejected_stems]
            for _stem in rejected_stems:
                user_dist_landmark_paths.pop(_stem, None)

    # Pause is a clean stop — return whatever images finished without
    # raising. The caller (GUI worker) sees a normal return and knows to
    # write/update the manifest with status=paused. CSV is still written
    # below for the images that did complete in this slice; resume merges
    # via Phase 3's append-only logic (until then a resume run replaces
    # rather than merges, so the consolidated CSV reflects only the latest
    # slice — per-image GeoJSONs / overlays are preserved either way).
    if paused:
        logger.info("Pipeline paused: %d image(s) completed in this slice", len(batch_results))

    # --- Batch CSV ---
    if "csv" in outputs:
        # Filename precedence:
        #   1. csv_filename_override — rerun-failed "Write to new CSV"
        #      branch: skip resume-merge entirely, user explicitly wants
        #      a fresh standalone CSV.
        #   2. csv_filename — normal per-run naming (GUI passes
        #      "measurements_<run_folder_name>.csv" so each run's CSV is
        #      uniquely tied to its run folder / manifest / run.log).
        #      Still participates in the resume-merge path below because
        #      a resumed run reuses the same run_folder → same filename.
        #   3. "measurements.csv" fallback for CLI / older callers that
        #      don't compute a run-specific name.
        csv_path = output_dir / (csv_filename_override or csv_filename or "measurements.csv")
        # Two paths can pre-stage an existing CSV as `.append_source` so
        # the merge step at the end of this block folds its rows in:
        #
        #   A) Resume: skipping previously-completed images, move THIS
        #      run's own csv_path aside so the new slice can write fresh
        #      then merge the prior slice's rows back in.
        #
        #   B) Append-to-existing (append_from_csv): user explicitly asked
        #      at output-folder-selection time to append the new run's
        #      rows into an existing measurements CSV from a prior run.
        #      Source CSV lives at a DIFFERENT path (the previous run's
        #      filename); move it TO the current csv_path's append_source
        #      sibling so the merge picks it up. When it points at
        #      csv_path itself (rerun-failed "Append to existing CSV"),
        #      it is an in-place merge handled like A.
        #
        # csv_filename_override deliberately skips both — it's writing a
        # new standalone CSV by name, so there's nothing to fold in.
        csv_append_source = _stage_csv_append_source(
            csv_path,
            merging_slice=bool(skip_image_basenames),
            append_from_csv=append_from_csv,
            csv_filename_override=csv_filename_override,
        )
        # Both CSV writers below read the landmark GeoJSONs lazily, here, long
        # after Stage 2 recorded their paths — and both degrade silently when a
        # path no longer resolves (blank cells + a per-pair "missing landmark(s)"
        # warning that reads like a detection failure, not a missing file).
        # Bug #37 was exactly that, so name the real cause loudly instead.
        if user_dist_landmark_paths:
            _lm_missing = [_stem for _stem, _lm_p in user_dist_landmark_paths.items() if not Path(_lm_p).exists()]
            if _lm_missing:
                logger.error(
                    "CSV: %d of %d landmark GeoJSON(s) no longer exist at CSV-writing time "
                    "(e.g. %s) — every measurement column for those wings will be blank. "
                    "The intermediates they live in were deleted before the CSV was written.",
                    len(_lm_missing),
                    len(user_dist_landmark_paths),
                    user_dist_landmark_paths[_lm_missing[0]],
                )

        if fast_csv_path:
            # Fast path: identifyFeatures did not run, so there is no
            # measurements.csv to augment. Write one from scratch using only
            # the landmark coordinates + configured pairs and/or the
            # cv_ratio measurement group (both landmarks-only). Any other
            # selection wouldn't reach this branch (fast_csv_path guard
            # requires either user pairs or a fully landmark-only group set).
            try:
                from measurement_maker import pairs_from_dicts, write_landmark_csv_batch

                pairs = pairs_from_dicts(user_landmark_distances) if user_landmark_distances else []
                write_landmark_csv_batch(
                    csv_path,
                    user_dist_landmark_paths,
                    pairs,
                    measurement_groups=(
                        (csv_measurement_groups & LANDMARK_ONLY_MEASUREMENT_GROUPS) if csv_measurement_groups else None
                    ),
                    um_per_px=scale,
                )
            except Exception:
                logger.exception("Fast-path: failed to write landmarks-only CSV")
        elif batch_results:
            try:
                export_csv_batch(batch_results, csv_path, um_per_px=scale, groups=csv_measurement_groups)
                logger.info("Batch CSV: %s (%d wings)", csv_path, len(batch_results))
            except Exception:
                logger.exception("Failed to write batch CSV")
            else:
                if user_landmark_distances:
                    try:
                        from measurement_maker import augment_csv_with_user_distances, pairs_from_dicts

                        pairs = pairs_from_dicts(user_landmark_distances)
                        if pairs:
                            augment_csv_with_user_distances(
                                csv_path,
                                user_dist_landmark_paths,
                                pairs,
                                um_per_px=scale,
                            )
                    except Exception:
                        logger.exception("Failed to add user-defined distance columns to CSV")

        # Fold prior-slice rows back in for resume cases. Done after any
        # post-processing (user-distance augmentation) so the appended rows
        # are matched against the final column set written by this slice.
        #
        # DATA-LOSS GUARD (v0.2.25 fix, bug report #36): only unlink the
        # .append_source AFTER a successful merge. Pre-v0.2.25 code
        # unlinked unconditionally inside the try block; merge_resume_csv
        # swallows its own exceptions and returns 0, so on ANY read
        # failure (e.g. Windows-cp1252 CSV vs UTF-8 reader — the reported
        # 0xba/º-in-"29ºC" case), the source got deleted with the merge
        # having done nothing, destroying every un-re-processed row.
        _finish_csv_append(csv_path, csv_append_source)

    return results
