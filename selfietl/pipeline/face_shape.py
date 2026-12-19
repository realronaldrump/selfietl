from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import t as student_t

from selfietl.db import Database
from selfietl.pipeline import face_matching as matching
from selfietl.pipeline.face_correction import adjacent_day_correction


ALGORITHM_VERSION = "face-shape-v5"
CROSS_FORMAT_ALLOWANCE = 0.12
FULLNESS_FEATURE_NAMES = (
    "face_width_height",
    "jaw_cheek_ratio",
    "lower_face_width",
    "lower_face_area",
    "outline_roundness",
    "chin_cheek_ratio",
)
INSIGHT_FEATURE_NAMES = (
    "temple_cheek_ratio",
    "lower_face_height",
    "jaw_angle",
    "outline_asymmetry",
)
FEATURE_NAMES = FULLNESS_FEATURE_NAMES + INSIGHT_FEATURE_NAMES
FULLNESS_INDICES = np.array([FEATURE_NAMES.index(name) for name in FULLNESS_FEATURE_NAMES])
FEATURE_LABELS = {
    "face_width_height": "cheek width relative to eye-to-chin length",
    "jaw_cheek_ratio": "jaw breadth",
    "lower_face_width": "lower-cheek width",
    "lower_face_area": "lower-face area",
    "outline_roundness": "lower-face roundness",
    "chin_cheek_ratio": "chin breadth",
    "temple_cheek_ratio": "temple-to-cheek balance",
    "lower_face_height": "lower-face length",
    "jaw_angle": "jaw angle",
    "outline_asymmetry": "outline asymmetry",
}
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
)
LOWER_FACE = (
    454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
    150, 136, 172, 58, 132, 93, 234,
)
POSE_NAMES = ("yaw", "pitch", "roll", "mouth_open_ratio")
NUISANCE_NAMES = (*POSE_NAMES, "log_framing")

Progress = Callable[[str, int, int, str], None]
CancelCheck = Callable[[], None]


@dataclass
class ScoredObservation:
    hash: str
    captured_at: str
    day: date
    index: float
    components: np.ndarray
    contour: np.ndarray
    capture_profile: str
    quality: float
    yaw: float
    pitch: float
    roll: float
    mouth_open_ratio: float
    observation_weight: float
    log_framing: float
    geometry: tuple[float, ...]


def measure_photo(db: Database, photo_hash: str) -> dict[str, Any]:
    row = db.fetchone("SELECT * FROM photos WHERE hash = ?", (photo_hash,))
    if row is None:
        raise ValueError(f"Photo not found: {photo_hash}")

    with db.connect() as connection:
        return _measure_photo(connection, row)


def _measure_photo(connection: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    photo_hash = row["hash"]
    landmark_path = Path(row["landmarks_path"]) if row["landmarks_path"] else None
    signature = _landmark_signature(landmark_path)
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    capture_metrics = {}
    contour: list[list[float]] | None = None

    if landmark_path is None or not landmark_path.exists():
        reasons.append("missing_landmarks")
    else:
        try:
            with np.load(landmark_path) as payload:
                landmarks = np.asarray(payload["landmarks"], dtype=np.float64)
                image_size = np.asarray(payload["image_size"] if "image_size" in payload else [row["width"], row["height"]], dtype=float)
            metrics, contour_array = extract_features(landmarks, image_size=image_size)
            contour = np.round(contour_array, 6).tolist()
            # Eye spacing relative to image height is a proxy for framing
            # within one capture profile. It is not a physical distance.
            eyes = landmarks[[33, 133, 263, 362], :2] * image_size
            spacing = np.linalg.norm(eyes[:2].mean(axis=0) - eyes[2:].mean(axis=0))
            capture_metrics["log_framing"] = math.log(float(spacing / image_size[1]))
            pixels = landmarks[:, :2] * image_size
            # Additional checks on pose and expression. No cheek, chin or
            # jaw landmarks are used to decide which dates are comparable.
            for name, a, b in (("eye_span", 33, 263), ("nose_width", 98, 327), ("mouth_width", 61, 291)):
                capture_metrics[name] = float(np.linalg.norm(pixels[a] - pixels[b]) / spacing)
            lower = landmarks[list(LOWER_FACE), :2]
            if np.any((lower < 0) | (lower > 1)):
                reasons.append("cropped_lower_face")
        except Exception as exc:
            reasons.append(f"invalid_landmarks:{exc.__class__.__name__}")

    for name in (*POSE_NAMES, "quality_score"):
        if not math.isfinite(_number(row[name], math.nan)):
            reasons.append(f"invalid_{name}")
    yaw = _number(row["yaw"])
    pitch = _number(row["pitch"])
    roll = _number(row["roll"])
    mouth = _number(row["mouth_open_ratio"])
    quality = _number(row["quality_score"], default=0.0)
    if abs(yaw) > 10:
        reasons.append("yaw_too_large")
    # This score has a nonzero, subject-specific center. Apply the
    # narrower, frozen project gate after screen-out of gross extremes.
    if abs(pitch) > 16:
        reasons.append("pitch_too_large")
    if abs(roll) > 8:
        reasons.append("roll_too_large")
    if mouth < 0 or mouth > 0.12:
        reasons.append("mouth_too_open")
    if not 0.45 <= quality <= 1:
        reasons.append("low_landmark_quality")

    capture_profile = _capture_profile(row)
    now = datetime.now().isoformat(sep=" ")
    connection.execute(
        """
        INSERT INTO face_shape_measurements (
            photo_hash, algorithm_version, source_signature, metrics_json, contour_json,
            eligible, reasons_json, capture_profile, computed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(photo_hash) DO UPDATE SET
            algorithm_version = excluded.algorithm_version,
            source_signature = excluded.source_signature,
            metrics_json = excluded.metrics_json,
            contour_json = excluded.contour_json,
            eligible = excluded.eligible,
            reasons_json = excluded.reasons_json,
            capture_profile = excluded.capture_profile,
            computed_at = excluded.computed_at
        """,
        (
            photo_hash,
            ALGORITHM_VERSION,
            signature,
            json.dumps({**metrics, **capture_metrics}, separators=(",", ":")),
            json.dumps(contour, separators=(",", ":")) if contour is not None else None,
            0 if reasons else 1,
            json.dumps(reasons, separators=(",", ":")),
            capture_profile,
            now,
        ),
    )
    return {"hash": photo_hash, "eligible": not reasons, "reasons": reasons, "metrics": metrics}


def extract_features(
    landmarks: np.ndarray, image_size: Any = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Measure in isotropic image coordinates, then normalize by eye distance.

    image_size is mandatory for normalized detector output; omitted only for
    callers already supplying isotropic coordinates (e.g. geometry tests).
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) <= max(FACE_OVAL):
        raise ValueError("MediaPipe face landmarks are incomplete")
    pts = pts[:, :2].copy()
    if not np.isfinite(pts).all():
        raise ValueError("Face landmarks must be finite")
    if image_size is not None:
        size = np.asarray(image_size, dtype=float)
        if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("Image dimensions are missing or invalid")
        pts *= size / size[0]

    left_eye = (pts[33] + pts[133]) / 2
    right_eye = (pts[263] + pts[362]) / 2
    eye_vector = right_eye - left_eye
    interocular = float(np.linalg.norm(eye_vector))
    if interocular <= 1e-8:
        raise ValueError("Eye landmarks are degenerate")

    angle = math.atan2(float(eye_vector[1]), float(eye_vector[0]))
    rotation = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=np.float64,
    )
    eye_mid = (left_eye + right_eye) / 2
    aligned = (pts - eye_mid) @ rotation / interocular
    oval = aligned[list(FACE_OVAL)]
    lower = aligned[list(LOWER_FACE)]

    # The forehead is particularly vulnerable to hair occlusion. It is retained
    # in the display contour, but never contributes to the fullness index.
    face_height = abs(float(aligned[152, 1]))
    temple_width = _distance(aligned[127], aligned[356])
    cheek_width = _distance(aligned[234], aligned[454])
    jaw_width = _distance(aligned[172], aligned[397])
    lower_width = _distance(aligned[58], aligned[288])
    chin_width = _distance(aligned[176], aligned[400])
    oval_area = _polygon_area(oval)
    lower_area = _polygon_area(lower)
    perimeter = float(np.sum(np.linalg.norm(lower - np.roll(lower, 1, axis=0), axis=1)))
    lower_face_height = abs(float(aligned[152, 1] - (aligned[234, 1] + aligned[454, 1]) / 2))
    jaw_angle = (_vertex_angle(aligned[136], aligned[172], aligned[132]) + _vertex_angle(aligned[365], aligned[397], aligned[361])) / (2 * math.pi)
    outline_asymmetry = _outline_asymmetry(aligned, cheek_width)
    if min(face_height, temple_width, cheek_width, jaw_width, lower_width, chin_width, oval_area, lower_area, perimeter) <= 1e-8:
        raise ValueError("Face contour is degenerate")

    metrics = {
        "face_width_height": cheek_width / face_height,
        "jaw_cheek_ratio": jaw_width / cheek_width,
        "lower_face_width": lower_width,
        "lower_face_area": lower_area,
        "outline_roundness": 4 * math.pi * lower_area / (perimeter * perimeter),
        "chin_cheek_ratio": chin_width / cheek_width,
        "temple_cheek_ratio": temple_width / cheek_width,
        "lower_face_height": lower_face_height / face_height,
        "jaw_angle": jaw_angle,
        "outline_asymmetry": outline_asymmetry,
    }
    if not np.isfinite(oval).all() or not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Face features are not finite")
    return metrics, oval


def recompute_project(
    db: Database,
    project_id: int,
    progress: Progress | None = None,
    cancel_check: CancelCheck | None = None,
    rebuild_baseline: bool = False,
) -> dict[str, Any]:
    inputs = project_source_revision(db, project_id, inputs_only=True)
    # A cancelled pass must not leave a half-migrated archive. One transaction
    # also avoids opening two SQLite connections for every photograph.
    with db.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        rows = connection.execute(
            """SELECT p.* FROM photos p JOIN project_photos pp ON pp.photo_hash=p.hash
               WHERE pp.project_id=? ORDER BY p.captured_at, p.hash""", (project_id,),
        ).fetchall()
        for index, row in enumerate(rows):
            if cancel_check:
                cancel_check()
            _measure_photo(connection, row)
            if progress:
                progress("face_shape", index + 1, len(rows), "Measuring face shape")

    current_profile = _load_profile(db, project_id)
    candidates = _candidate_rows(db, project_id)
    if current_profile is None or rebuild_baseline:
        pitch_center = _pitch_reference(candidates)
    else:
        pitch_center = current_profile["correction"]["pitch_reference"]
    active = _filter_pitch(candidates, pitch_center)
    source_revision = project_source_revision(db, project_id)
    if inputs != project_source_revision(db, project_id, inputs_only=True):
        raise ValueError("Photos changed during analysis. Recompute the updated archive.")
    eligible_days = len({str(row["captured_at"])[:10] for row in active})
    if eligible_days < 6:
        # Keep a previously frozen baseline but retire its stale ready report.
        if current_profile:
            db.execute(
                """UPDATE face_shape_profiles SET source_revision=?, updated_at=?,
                   trend_json=NULL, trend_cache_key=NULL WHERE project_id=?""",
                (source_revision, datetime.now().isoformat(sep=" "), project_id),
            )
        return {"status": "insufficient", "measured": len(rows), "eligible": len(active),
                "eligible_days": eligible_days, "required": 6, "required_unit": "distinct_days"}

    if current_profile is None or rebuild_baseline:
        baseline, correction = _build_profile(active)
        correction["pitch_reference"] = pitch_center
        calibration = None
        computed_at = datetime.now().isoformat(sep=" ")
    else:
        baseline = current_profile["baseline"]
        correction = current_profile["correction"]
        calibration = current_profile["calibration"]
        computed_at = current_profile["computed_at"]

    updated_at = datetime.now().isoformat(sep=" ")
    db.execute(
        """
        INSERT INTO face_shape_profiles (
            project_id, algorithm_version, baseline_json, correction_json,
            calibration_json, source_revision, computed_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(project_id) DO UPDATE SET
            algorithm_version = excluded.algorithm_version,
            baseline_json = excluded.baseline_json,
            correction_json = excluded.correction_json,
            calibration_json = excluded.calibration_json,
            source_revision = excluded.source_revision,
            computed_at = excluded.computed_at,
            updated_at = excluded.updated_at,
            trend_json = NULL,
            trend_cache_key = NULL
        """,
        (
            project_id,
            ALGORITHM_VERSION,
            json.dumps(baseline, separators=(",", ":")),
            json.dumps(correction, separators=(",", ":")),
            json.dumps(calibration, separators=(",", ":")) if calibration else None,
            source_revision,
            computed_at,
            updated_at,
        ),
    )
    # Build the public report once as part of the explicit analysis job. Reads
    # can then serve the persisted result without repeating the trend math.
    report = get_project_trend(db, project_id)
    if report["status"] != "ready" or project_source_revision(db, project_id) != source_revision:
        raise ValueError("Photos changed during analysis. Recompute the updated archive.")
    return {
        "status": "ready",
        "measured": len(rows),
        "eligible": len(active),
        "baseline_rebuilt": current_profile is None or rebuild_baseline,
        "source_revision": source_revision,
    }


def get_project_trend(db: Database, project_id: int) -> dict[str, Any]:
    profile = _load_profile(db, project_id)
    landmark_count = int(
        db.fetchone(
            """
            SELECT COUNT(*) AS total
            FROM photos p JOIN project_photos pp ON pp.photo_hash = p.hash
            WHERE pp.project_id = ? AND p.landmarks_path IS NOT NULL
            """,
            (project_id,),
        )["total"]
    )
    measurement_count = int(
        db.fetchone(
            """
            SELECT COUNT(*) AS total
            FROM face_shape_measurements m
            JOIN project_photos pp ON pp.photo_hash = m.photo_hash
            WHERE pp.project_id = ? AND m.algorithm_version = ?
            """,
            (project_id, ALGORITHM_VERSION),
        )["total"]
    )
    if profile is None:
        eligible_days = len({str(row["captured_at"])[:10] for row in _measurement_rows(db, project_id)})
        unmeasured = db.fetchone(
            """SELECT COUNT(*) FROM project_photos pp JOIN photos p ON p.hash=pp.photo_hash
               LEFT JOIN face_shape_measurements m ON m.photo_hash=p.hash AND m.algorithm_version=?
               WHERE pp.project_id=? AND p.landmarks_path IS NOT NULL AND m.photo_hash IS NULL""",
            (ALGORITHM_VERSION, project_id),
        )[0]
        status = "insufficient" if not unmeasured and eligible_days < 6 else "not_ready"
        return _empty_trend(status, landmark_count, measurement_count, eligible_days=eligible_days)

    current_revision = project_source_revision(db, project_id)
    if (
        profile["cached_trend"] is not None
        and profile["trend_cache_key"] == _trend_cache_key(profile)
    ):
        if current_revision != profile["source_revision"]:
            return _stale_cached_trend(profile["cached_trend"], current_revision)
        return profile["cached_trend"]

    return _build_project_trend(
        db,
        project_id,
        profile,
        current_revision,
        landmark_count,
        measurement_count,
    )


def _build_project_trend(
    db: Database,
    project_id: int,
    profile: dict[str, Any],
    current_revision: str,
    landmark_count: int,
    measurement_count: int,
) -> dict[str, Any]:
    if profile["source_revision"] != current_revision or measurement_count < landmark_count:
        # Never score old measurements under the new archive revision.
        return {**_empty_trend("not_ready", landmark_count, measurement_count), "source_revision": current_revision}
    observations = _score_rows(_measurement_rows(db, project_id), profile)
    if len({item.day for item in observations}) < 6:
        trend = _empty_trend("insufficient", landmark_count, measurement_count, len({item.day for item in observations}))
        _store_trend_cache(db, project_id, profile, trend)
        return trend

    daily = _daily_observations(observations)
    points, events = _trend_points(daily)
    # A previous camera's last usable estimate must never stand in for today.
    latest = points[-1] if points[-1].get("trend_index") is not None else None
    repeatability = _repeatability_by_profile(daily)
    isolated = {d["day"] for d in daily if d["context_only"]}
    recent = [_recent_comparison(observations, daily[-1]["day"], span, repeatability, isolated)
              for span in (30, 90, 365)]
    ninety = recent[1]
    statistics = _trend_statistics(daily, points)
    possible_shift = _possible_change_point(daily)
    insights = _shape_insights(recent, statistics, possible_shift)
    variation = _recent_variation(daily)
    if variation:
        insights.insert(0, variation)
    excluded = measurement_count - len(observations)
    quality_checks = _quality_diagnostics(db, project_id, profile)
    baseline = profile["baseline"]
    trend = {
        "status": "ready",
        "analysis_version": ALGORITHM_VERSION,
        "analysis_revision": current_revision,
        "generated_at": profile["updated_at"],
        "metric": {
            "unit": "personal_robust_sd",
            "baseline_value": 0,
            "interval_method": "approximate_robust_with_dependence_adjustment",
            "feature_scope": "lower_face_excluding_forehead",
            "higher_means": "fuller_like",
            "disclaimer": "This personal visual trend cannot measure weight or diagnose a condition.",
        },
        "baseline": {
            "start": baseline["start"],
            "end": baseline["end"],
            "observation_count": baseline["observation_count"],
            "distinct_days": baseline["distinct_days"],
            "frozen": True,
        },
        "calibration": profile["calibration"] or {"status": "automatic"},
        "summary": {
            "latest_date": latest["date"] if latest else None,
            "latest_index": latest["trend_index"] if latest else None,
            "change_90d": ninety["change"],
            "direction_90d": ninety["direction"],
            "recent": recent,
            "latest_days": latest["sample_count"] if latest else None,
            "latest_lower": latest["lower"] if latest else None,
            "latest_upper": latest["upper"] if latest else None,
            "confidence": latest["confidence"] if latest else "unavailable",
        },
        "insights": insights,
        "statistics": statistics,
        "possible_change_point": possible_shift,
        "coverage": {
            "eligible_photos": len(observations),
            "eligible_days": len(daily),
            "excluded_photos": excluded,
            "first_date": daily[0]["date"] if daily else None,
            "last_date": daily[-1]["date"] if daily else None,
        },
        "quality_checks": quality_checks,
        "points": points,
        "events": events,
    }
    _store_trend_cache(db, project_id, profile, trend)
    return trend


def _store_trend_cache(
    db: Database,
    project_id: int,
    profile: dict[str, Any],
    trend: dict[str, Any],
) -> None:
    db.execute(
        """
        UPDATE face_shape_profiles
        SET trend_json = ?, trend_cache_key = ?
        WHERE project_id = ? AND source_revision = ? AND updated_at = ?
        """,
        (
            json.dumps(trend, separators=(",", ":")),
            _trend_cache_key(profile),
            project_id, profile["source_revision"], profile["updated_at"],
        ),
    )


def _trend_cache_key(profile: dict[str, Any]) -> str:
    return f"{profile['source_revision']}:{profile['updated_at']}"


def _stale_cached_trend(cached_trend: dict[str, Any], current_revision: str) -> dict[str, Any]:
    stale_trend = json.loads(json.dumps(cached_trend))
    stale_trend["status"] = "stale"
    stale_trend["source_revision"] = current_revision
    return stale_trend


def export_project_analysis(db: Database, project_id: int, format: str = "csv") -> tuple[str, str, str]:
    trend = get_project_trend(db, project_id)
    if trend["status"] != "ready":
        raise ValueError("Face-shape analysis is not ready to export")
    project = db.fetchone("SELECT name FROM projects WHERE id = ?", (project_id,))
    project_name = project["name"] if project else None
    safe_name = "".join(
        character if character.isascii() and (character.isalnum() or character in "-_") else "-"
        for character in str(project_name or f"project-{project_id}")
    )
    stamp = datetime.now().date().isoformat()
    if format == "json":
        payload = {
            "schema_version": 1,
            "exported_at": datetime.now().isoformat(sep=" "),
            "project": {"id": project_id, "name": project_name},
            "analysis": trend,
        }
        return json.dumps(payload, indent=2), "application/json", f"{safe_name}-face-change-{stamp}.json"
    if format != "csv":
        raise ValueError("Export format must be csv or json")

    output = io.StringIO(newline="")
    fieldnames = [
        "date", "raw_index", "trend_index", "lower_95", "upper_95", "confidence",
        "context_only", "matched_window",
        "sample_count", "capture_profile", "representative_hash", *FEATURE_NAMES,
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for point in trend["points"]:
        if point.get("is_break"):
            continue
        components = point.get("components", {})
        writer.writerow(
            {
                "date": point["date"],
                "raw_index": point.get("raw_index"),
                "trend_index": point.get("trend_index"),
                "lower_95": point.get("lower"),
                "upper_95": point.get("upper"),
                "confidence": point.get("confidence"),
                "context_only": point.get("context_only", False),
                "matched_window": point.get("matched_window", False),
                "sample_count": point.get("sample_count"),
                "capture_profile": point.get("capture_profile"),
                "representative_hash": (point.get("representative") or {}).get("hash"),
                **{name: components.get(name) for name in FEATURE_NAMES},
            }
        )
    return output.getvalue(), "text/csv; charset=utf-8", f"{safe_name}-face-change-{stamp}.csv"


def compare_periods(
    db: Database,
    project_id: int,
    a: dict[str, str],
    b: dict[str, str],
) -> dict[str, Any]:
    profile = _load_profile(db, project_id)
    if profile is None:
        raise ValueError("Face-shape analysis is not ready")
    if project_source_revision(db, project_id) != profile["source_revision"]:
        raise ValueError("Recompute face-shape analysis before comparing changed inputs")
    observations = _score_rows(_measurement_rows(db, project_id), profile)
    daily = _daily_observations(observations)
    matching.chart_boundaries(daily)
    isolated = {d["day"] for d in daily if d["context_only"]}
    return _compare_observations(observations, a, b, _repeatability_by_profile(daily), isolated)


def _compare_observations(
    observations: list[ScoredObservation], a: dict[str, str], b: dict[str, str], repeatability: dict,
    isolated: set[date] | None = None,
) -> dict[str, Any]:
    def period_summary(period):
        result = _period_summary(observations, period)
        if isolated:
            # Keep isolated alternate-resolution exports as raw dots only
            # when the rest of the window has sufficient date support.
            days = result["daily"]
            kept = [d for d in days if d["day"] not in isolated]
            if max(5, .8 * len(days)) <= len(kept) < len(days):
                result = _period_summary(observations, period, kept)
        return result

    period_a, period_b = period_summary(a), period_summary(b)
    full_delta = float(period_b["index"] - period_a["index"])
    days_a, days_b = period_a["daily"], period_b["daily"]
    photo_profiles = set(period_a["capture_profiles"] + period_b["capture_profiles"])
    same_profile = len(photo_profiles) == 1
    limitations = []
    if max(period_a["start"], period_b["start"]) <= min(period_a["end"], period_b["end"]):
        limitations.append("overlapping_periods")
    if min(len(days_a), len(days_b)) < 3:
        limitations.append("insufficient_distinct_days")
    if not _compatible_pose(days_a, days_b):
        limitations.append("pose_or_expression_mismatch")
    if _framing_mismatch(days_a, days_b):
        limitations.append("framing_mismatch")
    if any((right["day"] - left["day"]).days > 120 for period in (days_a, days_b)
           for left, right in zip(period, period[1:])):
        limitations.append("archive_gap")
    if min(np.median([d["confidence_score"] for d in days]) for days in (days_a, days_b)) < .35:
        limitations.append("low_quality")

    match = None
    if not same_profile:
        if not matching.compatible_formats(photo_profiles):
            limitations.insert(0, "incompatible_capture_profiles")
        elif not limitations:
            match = matching.match_days(days_a, days_b)
            if match is None:
                limitations.extend(["insufficient_matched_days", "incompatible_capture_profiles"])
            else:
                days_a, days_b = match.a, match.b
                period_a = _period_summary(observations, a, days_a)
                period_b = _period_summary(observations, b, days_b)
                # Show an actual matched pair close to both medians. The
                # scores play no role until after matching is complete.
                left, right = min(match.pairs, key=lambda pair:
                                  abs(pair[0]["index"] - period_a["index"])
                                  + abs(pair[1]["index"] - period_b["index"]))
                by_hash = {obs.hash: obs for obs in observations}
                period_a["representative"] = by_hash[left["hash"]]
                period_b["representative"] = by_hash[right["hash"]]

    delta = float(period_b["index"] - period_a["index"])
    spread, component_width = _difference_uncertainty(days_a, days_b)
    margin = np.full(len(FEATURE_NAMES), component_width)
    for name in photo_profiles:
        if name in repeatability:
            floors = _comparison_floors(repeatability[name], len(days_a), len(days_b))
            spread = max(spread, float(floors[0]))
            margin = np.maximum(margin, floors[1:])
    if match:
        # Account for selection sensitivity and residual detector differences.
        # The crop allowance is systematic and does not shrink with sample size.
        spread += abs(delta - full_delta) + CROSS_FORMAT_ALLOWANCE
    threshold = max(.2, spread)
    if limitations or abs(delta) <= threshold:
        conclusion = "no_clear_change"
    else:
        conclusion = "fuller" if delta > 0 else "leaner"
    confidence = _combined_confidence(period_a["confidence"], period_b["confidence"], not limitations)
    if match and confidence == "high":
        confidence = "medium"
    if spread > .90:
        confidence = "low"
    elif spread > .45 and confidence == "high":
        confidence = "medium"
    if match and confidence == "low":
        conclusion = "no_clear_change"
    contributions = []
    if same_profile and not limitations and min(len(days_a), len(days_b)) >= 5:
        for index, name in enumerate(FEATURE_NAMES):
            diff = float(period_b["components"][index] - period_a["components"][index])
            if abs(diff) <= max(.45, margin[index]):
                continue
            contributions.append({
                "region": _region_label(name),
                "feature": name,
                "delta": round(diff, 2),
                "kind": "fullness" if name in FULLNESS_FEATURE_NAMES else "proportion",
                "observation": _component_insight(name, diff)["title"],
            })
    return {
        "a": _public_period(period_a),
        "b": _public_period(period_b),
        "delta": round(delta, 2),
        "uncertainty": round(spread, 2),
        "change_lower": round(delta - spread, 2) if not limitations else None,
        "change_upper": round(delta + spread, 2) if not limitations else None,
        "explanation": _limitation_message(limitations),
        "conclusion": conclusion,
        "confidence": confidence,
        "same_capture_profile": same_profile,
        "comparison_method": "unavailable" if limitations else "matched_days" if match else "same_profile",
        "matched_days": match.count if match else None,
        "match_note": _match_note(photo_profiles, match) if match else None,
        "limitations": limitations,
        "contributions": sorted(contributions, key=lambda item: abs(item["delta"]), reverse=True),
        "disclaimer": "Face Shape Index describes appearance in photos. It cannot measure weight.",
    }


def _repeatability_by_profile(daily: list[dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Estimate ordinary variation on the same camera, outside any one window.

    Compare one-day and roughly two-week differences. Persistent noise makes
    the first much smaller than the second. Remove median drift at each lag.
    """
    by_profile = defaultdict(dict)
    for day in daily:
        by_profile[day["capture_profile"]][day["day"].toordinal()] = np.array([day["index"], *day["components"]])
    estimates = {}
    for profile, by_date in by_profile.items():
        if len(by_date) < 30:
            continue
        short, long = [], []
        lags = sorted(range(7, 22), key=lambda days: abs(days - 14))
        for day, values in by_date.items():
            if day - 1 in by_date:
                short.append(values - by_date[day - 1])
            for lag in lags:
                if day - lag in by_date:
                    long.append(values - by_date[day - lag])
                    break
        if len(long) < 20:
            continue

        def scale(differences):
            arr = np.stack(differences)
            return 1.4826 * np.median(np.abs(arr - np.median(arr, axis=0)), axis=0) / math.sqrt(2)

        sigma = scale(long)
        rho = np.zeros_like(sigma)
        if len(short) >= 15:
            rho = np.clip(1 - (scale(short) / np.maximum(sigma, 1e-8)) ** 2, 0, .85)
        estimates[profile] = (sigma, rho)
    return estimates


def _comparison_floors(reference: tuple[np.ndarray, np.ndarray], n_a: int, n_b: int) -> np.ndarray:
    sigma, rho = reference

    def variance_factor(n):
        # Finite window AR(1) adjustment, using consecutive dates as the
        # conservative case for sparse periods. The tail at lag 64 is tiny.
        lag = np.arange(1, min(n, 65))[:, None]
        return (1 + 2 * np.sum((1 - lag / n) * rho**lag, axis=0)) / n

    # Normal-reference median SE with a wider threshold for the family of
    # ten regional measurements. This is a lower bound on reported error.
    se = sigma * np.sqrt((math.pi / 2) * (variance_factor(n_a) + variance_factor(n_b)))
    return se * np.array([1.96] + [2.81] * len(FEATURE_NAMES))


def _difference_uncertainty(before: list, after: list) -> tuple[float, float]:
    # Canonical order makes swapping A/B exactly symmetric, even for small n.
    first, second = sorted((before, after), key=lambda items: items[0]["day"])
    rng = np.random.default_rng(20261219)
    errors = []
    for period in (first, second):
        values = np.stack([[d["index"], *d["components"]] for d in period])
        draws = _block_indices(len(period), rng, 1200)
        # Bound temporary arrays for multi-year comparisons.
        medians = np.concatenate([
            np.median(values[chunk], axis=1) for chunk in np.array_split(draws, 12)
        ])
        errors.append(medians - np.median(values, axis=0))
    changes = errors[1] - errors[0]
    # Use a simultaneous envelope across features, since the largest change
    # is selected for display after searching all regions.
    widths = np.quantile(np.abs(changes[:, 1:]).max(axis=1), .95)
    low, high = np.quantile(changes[:, 0], [.025, .975])
    return max(.12, abs(float(low)), abs(float(high))), float(widths)


def _match_note(profiles: set[str], match: matching.Match) -> str:
    formats = [matching.capture(name) for name in profiles]
    sizes = sorted({fmt.dimensions for fmt in formats}, reverse=True)
    setup = f"Image sizes {' and '.join(sizes)}." if len(sizes) > 1 else "Camera tags changed."
    caveat = " The lens could not be verified." if any(fmt.model == "unknown" for fmt in formats) else ""
    framing_gap = np.median([abs(math.exp(a["pose"][4]) - math.exp(b["pose"][4])) for a, b in match.pairs])
    return (f"{match.count} pairs matched on pose, expression and framing. {setup} "
            f"Typical eye spacing differed by {framing_gap * 100:.2f}% of image height."
            f"{caveat} The range includes extra uncertainty.")


def _limitation_message(limitations: list[str]) -> str | None:
    messages = {
        "incompatible_capture_profiles": "The recorded cameras or image heights differ too much to compare these periods.",
        "insufficient_matched_days": "Too few days match in pose, expression and framing across these capture settings.",
        "overlapping_periods": "These dates share selfies. Choose two separate windows.",
        "insufficient_distinct_days": "Each period needs more distinct selfie days.",
        "pose_or_expression_mismatch": "Head angle or expression differs between periods. Keep your head level and expression relaxed.",
        "framing_mismatch": "Face size in the frame changed. Try the same distance and crop.",
        "archive_gap": "A long gap splits one of these periods. Choose a shorter window.",
        "low_quality": "Too few clear, front-facing selfies support this comparison.",
    }
    return messages[limitations[0]] if limitations else None


def _recent_comparison(
    observations: list[ScoredObservation], end: date, span: int, repeatability: dict, isolated: set[date],
) -> dict:
    def window(last: date) -> dict:
        first = last - timedelta(days=20)
        days = {item.day for item in observations if first <= item.day <= last}
        return {"start": first.isoformat(), "end": last.isoformat(), "days": len(days),
                "span": (max(days) - min(days)).days if days else 0}

    a, b = window(end - timedelta(days=span)), window(end)
    result = {
        "days": span, "a": a, "b": b, "direction": "unknown", "change": None,
        "lower": None, "upper": None, "confidence": "unavailable", "feature": None,
    }
    if min(a["days"], b["days"]) < 5 or min(a["span"], b["span"]) < 7:
        return {**result, "reason": "Each 21-day window needs five clear dates spanning at least a week."}
    report = _compare_observations(observations, a, b, repeatability, isolated)
    if report["limitations"]:
        return {**result, "reason": report["explanation"]}
    for key in ("a", "b"):
        result[key]["used_days"] = report[key]["distinct_days"]
    return {
        **result,
        "change": report["delta"], "lower": report["change_lower"], "upper": report["change_upper"],
        "confidence": report["confidence"], "reason": None,
        "comparison_method": report["comparison_method"], "matched_days": report["matched_days"],
        "match_note": report["match_note"],
        "direction": "steady" if report["conclusion"] == "no_clear_change" else report["conclusion"],
        "feature": report["contributions"][0]["observation"] if report["contributions"] else None,
    }


def update_calibration(
    db: Database,
    project_id: int,
    lighter: dict[str, str] | None,
    fuller: dict[str, str] | None,
) -> dict[str, Any]:
    profile = _load_profile(db, project_id)
    if profile is None:
        raise ValueError("Run face-shape analysis before calibration")
    if project_source_revision(db, project_id) != profile["source_revision"]:
        raise ValueError("Recompute face-shape analysis before calibrating changed inputs")
    if lighter is None and fuller is None:
        calibration = None
    elif lighter is None or fuller is None:
        raise ValueError("Both lighter and fuller periods are required")
    else:
        lighter_range = _validated_period(lighter)
        fuller_range = _validated_period(fuller)
        if not (lighter_range[1] < fuller_range[0] or fuller_range[1] < lighter_range[0]):
            raise ValueError("Lighter and fuller periods must not overlap")
        observations = _score_rows(_measurement_rows(db, project_id), profile, ignore_calibration=True)
        light = [item for item in observations if lighter_range[0] <= item.day <= lighter_range[1]]
        full = [item for item in observations if fuller_range[0] <= item.day <= fuller_range[1]]
        _validate_anchor_samples(light, "lighter")
        _validate_anchor_samples(full, "fuller")
        shared_profiles = set(item.capture_profile for item in light) & set(item.capture_profile for item in full)
        if not shared_profiles:
            raise ValueError("Anchor periods use incompatible capture profiles")
        _validate_anchor_pose(light, full)
        if {item.capture_profile for item in light} != {item.capture_profile for item in full} or len(shared_profiles) != 1:
            raise ValueError("Anchor periods must use one matching capture profile")
        light_components = np.median(np.stack([item["components"][FULLNESS_INDICES] for item in _daily_observations(light)]), axis=0)
        full_components = np.median(np.stack([item["components"][FULLNESS_INDICES] for item in _daily_observations(full)]), axis=0)
        difference = full_components - light_components
        orientation = 1.0 if float(np.median(difference)) >= 0 else -1.0
        strengths = np.maximum(orientation * difference, 0.0)
        if float(np.median(strengths)) < 0.2:
            raise ValueError("The selected periods are not separated enough for reliable calibration")
        personalized = strengths / max(float(strengths.sum()), 1e-9)
        automatic = np.asarray(
            profile["baseline"].get("default_weights", np.ones(len(FULLNESS_FEATURE_NAMES)) / len(FULLNESS_FEATURE_NAMES)),
            dtype=np.float64,
        )
        weights = (0.5 * personalized + 0.5 * automatic) * (strengths > 0)
        weights /= weights.sum()
        reference = [item for item in _daily_observations(observations)
                     if profile["baseline"]["start"] <= item["date"] <= profile["baseline"]["end"]]
        if not reference:
            raise ValueError("Rebuild the missing baseline before calibrating")
        calibration = {
            "status": "calibrated",
            "index_center": float(np.median([item["components"][FULLNESS_INDICES] @ weights for item in reference])),
            "lighter": {**lighter, "used": len(light)},
            "fuller": {**fuller, "used": len(full)},
            "weights": np.round(weights, 8).tolist(),
            "orientation": orientation,
            "separation": round(float(abs(np.dot(difference, weights))), 3),
            "updated_at": datetime.now().isoformat(sep=" "),
        }

    now = datetime.now().isoformat(sep=" ")
    db.execute(
        """
        UPDATE face_shape_profiles
        SET calibration_json = ?, updated_at = ?, trend_json = NULL, trend_cache_key = NULL
        WHERE project_id = ?
        """,
        (json.dumps(calibration, separators=(",", ":")) if calibration else None, now, project_id),
    )
    return calibration or {"status": "automatic"}


def project_source_revision(db: Database, project_id: int, *, inputs_only: bool = False) -> str:
    rows = db.fetchall(
        """
        SELECT p.hash, p.captured_at, p.skipped, p.landmarks_path,
               COALESCE(m.algorithm_version, ''), COALESCE(m.source_signature, ''),
               p.quality_score, p.yaw, p.pitch, p.roll, p.mouth_open_ratio,
               p.camera_make, p.camera_model, p.width, p.height, m.eligible,
               m.metrics_json, m.contour_json, m.capture_profile, m.reasons_json
        FROM photos p
        JOIN project_photos pp ON pp.photo_hash = p.hash
        LEFT JOIN face_shape_measurements m ON m.photo_hash = p.hash
        WHERE pp.project_id = ?
        ORDER BY p.hash
        """,
        (project_id,),
    )
    digest = hashlib.sha256()
    for row in rows:
        values = (*row[:4], *row[6:15]) if inputs_only else tuple(row)
        digest.update(json.dumps(values, default=str, separators=(",", ":")).encode())
        digest.update(_landmark_signature(Path(row["landmarks_path"]) if row["landmarks_path"] else None).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _build_profile(rows: list[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    # Prefer same-day retakes, then independently evaluated adjacent pairs.
    # Archive-wide regression confounds actual time trends with camera habits.
    grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["captured_at"])[:10], row["capture_profile"])].append(row)
    daily_rows, matrix, nuisance = [], [], []
    x_residual, y_residual = [], []
    paired_dates = set()
    for key in sorted(grouped):
        # Identical repeats must not create additional correction evidence.
        unique = {tuple(_row_features(row) + _row_nuisance(row)): row for row in grouped[key]}
        items = list(unique.values())
        features = np.asarray([_row_features(row) for row in items])
        poses = np.asarray([_row_nuisance(row) for row in items])
        matrix.append(np.median(features, axis=0))
        nuisance.append(np.median(poses, axis=0))
        daily_rows.append(items[0])
        if len(items) >= 2:
            # One contrast per date/profile keeps large bursts from dominating.
            first, last = sorted(range(len(items)), key=lambda i: tuple(poses[i]))[::len(items)-1]
            if np.allclose(poses[last], poses[first]) or key[0] in paired_dates:
                continue
            paired_dates.add(key[0])
            x_residual.append(poses[last] - poses[first])
            y_residual.append(features[last] - features[first])
    matrix = np.asarray(matrix)
    nuisance = np.asarray(nuisance)
    capture_profiles = [str(row["capture_profile"]) for row in daily_rows]
    framing_centers = matching.framing_centers(capture_profiles, nuisance[:, -1])
    nuisance[:, -1] -= [framing_centers[name] for name in capture_profiles]
    nuisance_center = np.median(nuisance, axis=0)
    nuisance_center[-1] = 0.0
    slopes = np.zeros((len(FEATURE_NAMES), len(NUISANCE_NAMES)))
    correction_days = len(paired_dates)
    adjacent_pairs = 0
    if correction_days >= 8:
        x = np.asarray(x_residual)
        y = np.asarray(y_residual)
        for feature_index in range(len(FEATURE_NAMES)):
            slopes[feature_index] = _robust_slopes(np.vstack([x, -x]), np.concatenate([y[:, feature_index], -y[:, feature_index]]))
        method = "within_day"
    else:
        slopes, adjacent_pairs = adjacent_day_correction(
            [_parse_date(str(row["captured_at"])) for row in daily_rows],
            capture_profiles, nuisance, matrix,
        )
        method = "validated_adjacent_days"
    raw_poses = np.array([_row_nuisance(row) for row in rows])
    raw_poses[:, -1] -= [framing_centers[row["capture_profile"]] for row in rows]
    limits = np.array([3.0, 3.0, 3.0, 0.04, 0.04])
    minimum = np.maximum(raw_poses.min(axis=0), nuisance_center - limits)
    maximum = np.minimum(raw_poses.max(axis=0), nuisance_center + limits)
    corrected = matrix - (np.clip(nuisance, minimum, maximum) - nuisance_center) @ slopes.T
    capture_offsets = _overlapping_capture_offsets(daily_rows, corrected, capture_profiles)
    for row_index, capture_profile in enumerate(capture_profiles):
        corrected[row_index] -= np.asarray(capture_offsets.get(capture_profile, np.zeros(len(FEATURE_NAMES))))
    # Each calendar day gets one baseline vote, even with multiple cameras.
    by_day: dict[str, list[np.ndarray]] = defaultdict(list)
    for row, values in zip(daily_rows, corrected):
        by_day[str(row["captured_at"])[:10]].append(values)
    balanced = np.stack([np.median(by_day[day], axis=0) for day in sorted(by_day)])
    center = np.median(balanced, axis=0)
    scale = 1.4826 * np.median(np.abs(balanced - center), axis=0)
    # Numerical/landmark noise must not become enormous standardized changes
    # when a baseline feature is effectively constant. These are conservative
    # engineering floors, not empirically measured clinical precision.
    scale_floor = np.maximum(0.01, np.abs(center) * 0.01)
    scale = np.maximum(scale, scale_floor)
    default_weights = _default_fullness_weights(balanced, center, scale)
    # Component-wise medians do not in general give a median composite of zero.
    standardized = (balanced - center) / scale
    index_center = float(np.median(standardized[:, FULLNESS_INDICES] @ default_weights))
    dates = sorted(by_day)
    baseline = {
        "feature_names": list(FEATURE_NAMES),
        "index_center": index_center,
        "center": np.round(center, 10).tolist(),
        "scale": np.round(scale, 10).tolist(),
        "scale_floor": np.round(scale_floor, 10).tolist(),
        "start": dates[0], "end": dates[-1],
        "observation_count": len(rows), "distinct_days": len(dates),
        "default_weights": np.round(default_weights, 8).tolist(),
    }
    correction = {
        "nuisance_names": list(NUISANCE_NAMES),
        "nuisance_center": np.round(nuisance_center, 10).tolist(),
        "slopes": np.round(slopes, 10).tolist(),
        "capture_offsets": capture_offsets,
        "method": method if np.any(slopes) else "eligibility_filters_only",
        "paired_days": correction_days,
        "adjacent_pairs": adjacent_pairs,
        "framing_centers": framing_centers,
        "nuisance_min": minimum.tolist(),
        "nuisance_max": maximum.tolist(),
    }
    return baseline, correction


def _robust_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(x) < 8:
        return np.zeros(x.shape[1], dtype=np.float64)
    predictor_scale = 1.4826 * np.median(np.abs(x - np.median(x, axis=0)), axis=0)
    fallback = np.std(x, axis=0)
    predictor_scale = np.where(predictor_scale > 1e-8, predictor_scale, np.where(fallback > 1e-8, fallback, 1.0))
    standardized = x / predictor_scale
    design = np.column_stack([np.ones(len(x)), standardized])
    weights = np.ones(len(y), dtype=np.float64)
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    ridge = np.diag([0.0, *([max(0.5, 8.0 / len(x))] * x.shape[1])])
    for _ in range(8):
        weighted_design = design * weights[:, None]
        coefficients = np.linalg.solve(design.T @ weighted_design + ridge, design.T @ (weights * y))
        residual = y - design @ coefficients
        scale = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        scale = max(scale, 1e-6)
        normalized = np.abs(residual) / (1.345 * scale)
        weights = np.where(normalized <= 1, 1.0, 1.0 / np.maximum(normalized, 1e-9))
    return coefficients[1:] / predictor_scale


def _default_fullness_weights(corrected: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    count = len(FULLNESS_FEATURE_NAMES)
    if len(corrected) < 8:
        return np.ones(count, dtype=np.float64) / count
    standardized = (corrected[:, FULLNESS_INDICES] - center[FULLNESS_INDICES]) / scale[FULLNESS_INDICES]
    standardized = np.clip(standardized, -4, 4)
    centered = standardized - standardized.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    unit = centered / np.maximum(norms, 1e-12)
    correlation = unit.T @ unit
    redundancy = np.sum(np.abs(correlation), axis=1) - np.abs(np.diag(correlation))
    weights = 1.0 / (1.0 + np.maximum(redundancy, 0.0))
    weights = np.clip(weights, 0.5 / count, 2.0 / count)
    return weights / weights.sum()


def _overlapping_capture_offsets(rows: list[Any], corrected: np.ndarray, profiles: list[str]) -> dict[str, list[float]]:
    counts = {profile: profiles.count(profile) for profile in sorted(set(profiles))}
    reference = max(counts, key=counts.get)
    by_profile: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for row, values, profile in zip(rows, corrected, profiles):
        by_profile[profile][str(row["captured_at"])[:10]] = values
    offsets = {reference: [0.0] * len(FEATURE_NAMES)}
    for profile in counts:
        if profile == reference:
            continue
        # Date-range overlap alone is not matched evidence: different sampling
        # within that range can mistake real change for a camera offset.
        shared = sorted(set(by_profile[reference]) & set(by_profile[profile]))
        if len(shared) >= 3:
            differences = [by_profile[profile][day] - by_profile[reference][day] for day in shared]
            offsets[profile] = np.round(np.median(differences, axis=0), 10).tolist()
    return offsets


def _score_rows(rows: list[Any], profile: dict[str, Any], ignore_calibration: bool = False) -> list[ScoredObservation]:
    baseline = profile["baseline"]
    correction = profile["correction"]
    center = np.asarray(baseline["center"], dtype=np.float64)
    scale = np.asarray(baseline["scale"], dtype=np.float64)
    nuisance_center = np.asarray(correction["nuisance_center"], dtype=np.float64)
    slopes = np.asarray(correction["slopes"], dtype=np.float64)
    capture_offsets = correction.get("capture_offsets", {})
    calibration = None if ignore_calibration else profile.get("calibration")
    weights = np.asarray(
        (calibration or {}).get("weights", baseline.get("default_weights", np.ones(len(FULLNESS_FEATURE_NAMES)) / len(FULLNESS_FEATURE_NAMES))),
        dtype=np.float64,
    )
    orientation = float((calibration or {}).get("orientation", 1.0))
    result: list[ScoredObservation] = []
    for row in rows:
        raw = np.asarray(_row_features(row), dtype=np.float64)
        nuisance = np.asarray(_row_nuisance(row), dtype=np.float64)
        log_framing = float(nuisance[-1])
        frame_centers = correction["framing_centers"]
        frame_center = frame_centers.get(row["capture_profile"])
        if frame_center is None:
            # New side crop after baseline freeze. Reuse the existing common
            # reference only when the known formats do not conflict.
            related = {name for name in frame_centers
                       if matching.capture(name).height == matching.capture(row["capture_profile"]).height}
            frame_center = (float(np.median([frame_centers[name] for name in related]))
                            if related and matching.compatible_formats(related | {row["capture_profile"]})
                            else log_framing)
        nuisance[-1] -= frame_center
        metrics = json.loads(row["metrics_json"])
        supported_nuisance = np.clip(nuisance, correction.get("nuisance_min", nuisance), correction.get("nuisance_max", nuisance))
        corrected = raw - slopes @ (supported_nuisance - nuisance_center)
        corrected -= np.asarray(capture_offsets.get(row["capture_profile"], [0.0] * len(FEATURE_NAMES)), dtype=np.float64)
        components = (corrected - center) / scale
        origin = (calibration or baseline)["index_center"]
        index = orientation * (float(np.dot(components[FULLNESS_INDICES], weights)) - origin)
        contour = np.asarray(json.loads(row["contour_json"]), dtype=np.float64)
        result.append(
            ScoredObservation(
                hash=row["hash"],
                captured_at=str(row["captured_at"]),
                day=_parse_date(str(row["captured_at"])[:10]),
                index=index,
                components=components,
                contour=contour,
                capture_profile=row["capture_profile"],
                quality=_number(row["quality_score"], default=0.0),
                yaw=_number(row["yaw"]),
                pitch=_number(row["pitch"]),
                roll=_number(row["roll"]),
                mouth_open_ratio=_number(row["mouth_open_ratio"]),
                observation_weight=_observation_weight(row, nuisance_center),
                log_framing=log_framing,
                geometry=tuple(metrics.get(key, 0.0) for key in ("eye_span", "nose_width", "mouth_width")),
            )
        )
    return result


def _daily_observations(observations: list[ScoredObservation]) -> list[dict[str, Any]]:
    grouped: dict[date, list[ScoredObservation]] = defaultdict(list)
    for observation in observations:
        grouped[observation.day].append(observation)
    result = []
    for day in sorted(grouped):
        # Identical landmark repeats cannot win the median or increase support.
        unique = {}
        for item in sorted(grouped[day], key=lambda x: (x.observation_weight, x.hash)):
            unique[(item.capture_profile, *item.components, item.yaw, item.pitch, item.roll,
                    item.mouth_open_ratio, item.log_framing)] = item
        items = list(unique.values())
        # Never blend unidentifiable camera differences into one daily reading.
        profiles = sorted({item.capture_profile for item in items})
        best_profile = max(profiles, key=lambda name: np.median([item.observation_weight for item in items if item.capture_profile == name]))
        items = [item for item in items if item.capture_profile == best_profile]
        weights = np.asarray([item.observation_weight for item in items], dtype=np.float64)
        index = _weighted_median(np.asarray([item.index for item in items]), weights)
        representative = min(items, key=lambda item: (abs(item.index - index), -item.quality))
        component_matrix = np.stack([item.components for item in items])
        components = np.asarray([_weighted_median(component_matrix[:, index], weights) for index in range(len(FEATURE_NAMES))])
        agreement = float(np.median(np.std(component_matrix, axis=0))) if len(items) > 1 else 0.0
        confidence_score = max(0.15, min(1.0, representative.observation_weight * (1.0 - min(agreement, 2.5) / 4)))
        geometry = np.median([item.geometry for item in items], axis=0)
        result.append(
            {
                "geometry_valid": bool(np.all(np.isfinite(geometry)) and np.all(geometry > 0)),
                "geometry": np.log(np.maximum(geometry, 1e-8)),
                "date": day.isoformat(),
                "day": day,
                "index": index,
                "hash": representative.hash,
                "quality": representative.quality,
                "confidence_score": confidence_score,
                "components": components,
                "capture_profile": representative.capture_profile,
                "pose": np.median([[getattr(entry, name) for name in NUISANCE_NAMES] for entry in items], axis=0),
            }
        )
    return result


def _trend_points(daily: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    points: list[dict[str, Any]] = []
    events = matching.chart_boundaries(daily)
    segments = defaultdict(list)
    for item in daily:
        if not item["context_only"]:
            segments[item["chart_segment"]].append(item)
    previous = None
    for item in daily:
        if previous and previous["chart_segment"] != item["chart_segment"]:
            gap_days = (item["day"] - previous["day"]).days
            midpoint = previous["day"] + timedelta(days=max(1, gap_days // 2))
            points.append({"date": midpoint.isoformat(), "is_break": True, "trend_index": None, "lower": None, "upper": None})
        segment_daily = segments[item["chart_segment"]]
        local = [candidate for candidate in segment_daily if abs((candidate["day"] - item["day"]).days) <= 45]
        if len(local) < 4:
            nearby = sorted(segment_daily, key=lambda candidate: abs((candidate["day"] - item["day"]).days))
            local = sorted(
                [candidate for candidate in nearby[: min(8, len(nearby))] if abs((candidate["day"] - item["day"]).days) <= 90],
                key=lambda candidate: candidate["day"],
            )
        trend = uncertainty = lower = upper = None
        component_trends: dict[str, float] = {}
        confidence = "low"
        window_start = window_end = item["date"]
        if len(local) >= 3 and _effective_sample_size(_temporal_weights(local, item["day"])) >= 2.5:
            trend, uncertainty = _local_robust_estimate(local, item["day"])
            if len({d["capture_profile"] for d in local}) > 1:
                uncertainty += CROSS_FORMAT_ALLOWANCE
            if uncertainty > 1.5:
                # An interval wider than three index units is too diffuse for
                # a sustained reading. Keep the raw point and its date.
                trend = uncertainty = None
        if trend is not None:
            lower = trend - uncertainty
            upper = trend + uncertainty
            local_weights = _temporal_weights(local, item["day"])
            component_matrix = np.stack([candidate["components"] for candidate in local])
            component_trends = {
                name: round(_weighted_median(component_matrix[:, index], local_weights), 3)
                for index, name in enumerate(FEATURE_NAMES)
            }
            profile_count = len({candidate["capture_profile"] for candidate in local})
            if _effective_sample_size(local_weights) >= 6 and uncertainty <= 0.45 and profile_count == 1 and np.median([c["confidence_score"] for c in local]) >= 0.65:
                confidence = "high"
            elif _effective_sample_size(local_weights) >= 3 and uncertainty <= 0.9 and np.median([c["confidence_score"] for c in local]) >= 0.35:
                confidence = "medium"
            window_start = local[0]["date"]
            window_end = local[-1]["date"]
        points.append(
            {
                "date": item["date"],
                "raw_index": round(float(item["index"]), 3),
                "trend_index": round(trend, 3) if trend is not None else None,
                "lower": round(lower, 3) if lower is not None else None,
                "upper": round(upper, 3) if upper is not None else None,
                "uncertainty": round(uncertainty, 3) if uncertainty is not None else None,
                "interval_level": 0.95 if uncertainty is not None else None,
                "confidence": confidence,
                "sample_count": len(local),
                "window_start": window_start,
                "window_end": window_end,
                "representative": {
                    "hash": item["hash"],
                    "thumb_url": f"/api/photos/{item['hash']}/thumb",
                    "image_url": f"/api/photos/{item['hash']}/image",
                    "aligned_url": f"/api/photos/{item['hash']}/aligned",
                },
                "capture_profile": item["capture_profile"],
                "segment": item["chart_segment"],
                "context_only": item["context_only"],
                "matched_window": len({d["capture_profile"] for d in local}) > 1,
                "components": component_trends,
            }
        )
        previous = item
    return points, events


def _local_robust_estimate(local: list[dict[str, Any]], target: date) -> tuple[float, float]:
    x = np.asarray([(candidate["day"] - target).days for candidate in local], dtype=np.float64)
    y = np.asarray([candidate["index"] for candidate in local], dtype=np.float64)
    base_weights = _temporal_weights(local, target)
    design = np.column_stack([np.ones(len(x)), x])
    # A distant, isolated point can have nearly unit leverage in least
    # squares. Start with a resistant line and bound its residual influence.
    initial_slope = _theil_sen_slope(x, y)
    initial_residual = y - initial_slope * x
    deviation = np.abs(initial_residual - np.median(initial_residual))
    cutoff = 4.5 * max(.04, 1.4826 * np.median(deviation))
    base_weights *= np.minimum(1.0, cutoff / np.maximum(deviation, 1e-10)) ** 2
    weights = base_weights.copy()
    for _ in range(8):
        root = np.sqrt(np.maximum(weights, 1e-9))
        coefficients, *_ = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)
        residual = y - design @ coefficients
        scale = 1.4826 * _weighted_median(np.abs(residual - _weighted_median(residual, weights)), weights)
        # A zero MAD can mean a perfect inlier line plus a gross outlier.
        # Do not accept the contaminated least-squares fit in that case.
        scale = max(scale, 0.04)
        normalized = np.abs(residual) / (1.345 * scale)
        robust = np.where(normalized <= 1, 1.0, 1.0 / np.maximum(normalized, 1e-9))
        weights = base_weights * robust
    residual = y - design @ coefficients
    spread = 1.4826 * _weighted_median(np.abs(residual - _weighted_median(residual, weights)), weights)
    # Avoid collapsing to a near-zero spread when a few points carry most
    # of the local weight. A perfect inlier line still retains the floor.
    spread = max(spread, .75 * 1.4826 * float(np.median(np.abs(residual - np.median(residual)))))
    effective_n = max(_effective_sample_size(weights), 1.0)
    # Intercept leverage grows near a window edge; sqrt(n) alone understates it.
    normalized_weights = weights / max(weights.sum(), 1e-12)
    mean_x = float(np.dot(normalized_weights, x))
    variance_x = float(np.dot(normalized_weights, (x - mean_x) ** 2))
    leverage = (1.0 + mean_x * mean_x / max(variance_x, 1e-9)) / effective_n
    # Adjacent residuals need not be independent (lighting/pose habits persist).
    inflation = _serial_inflation(residual)
    critical = float(student_t.ppf(0.975, max(1.0, effective_n - 2)))
    half_width_95 = max(0.08, critical * max(spread, 0.04) * math.sqrt(leverage * inflation))
    return float(coefficients[0]), float(half_width_95)


def _temporal_weights(local: list[dict[str, Any]], target: date) -> np.ndarray:
    distances = np.asarray([abs((candidate["day"] - target).days) for candidate in local], dtype=np.float64)
    bandwidth = max(46.0, float(distances.max(initial=0.0)) * 1.2)
    temporal = np.maximum(0.0, 1.0 - (distances / bandwidth) ** 3) ** 3
    quality = np.asarray([candidate.get("confidence_score", 0.5) for candidate in local], dtype=np.float64)
    return np.maximum(temporal * quality, 1e-6)


def _effective_sample_size(weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    squared = float(np.sum(np.square(weights)))
    return total * total / squared if squared > 1e-12 else 0.0


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(values)
    ordered_values = values[order]
    ordered_weights = np.maximum(weights[order], 0.0)
    total = float(ordered_weights.sum())
    if total <= 1e-12:
        return float(np.median(values))
    position = int(np.searchsorted(np.cumsum(ordered_weights), total / 2, side="left"))
    if position + 1 < len(ordered_values) and math.isclose(float(np.cumsum(ordered_weights)[position]), total / 2, rel_tol=1e-12):
        return float((ordered_values[position] + ordered_values[position + 1]) / 2)
    return float(ordered_values[min(position, len(ordered_values) - 1)])


def _serial_inflation(values: np.ndarray) -> float:
    """Conservative AR(1) effective-sample adjustment; never shrink intervals."""
    values = np.asarray(values, dtype=float)
    if len(values) < 5 or min(np.std(values[:-1]), np.std(values[1:])) < 1e-9:
        return 1.0
    rho = float(np.clip(np.corrcoef(values[:-1], values[1:])[0, 1], 0, 0.8))
    return min(len(values) / 2, (1 + rho) / (1 - rho))


def _block_indices(n: int, rng: np.random.Generator, repeats: int) -> np.ndarray:
    """Circular moving blocks preserve short-range dependence between days."""
    length = max(1, min(n // 2, math.ceil(n ** (1 / 3))))
    starts = rng.integers(0, n, size=(repeats, math.ceil(n / length)))
    return ((starts[:, :, None] + np.arange(length)) % n).reshape(repeats, -1)[:, :n]


def _median_interval_half_width(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return 0.25
    rng = np.random.default_rng(20_240_610 + len(values))
    medians = np.median(values[_block_indices(len(values), rng, 400)], axis=1)
    low, high = np.quantile(medians, [0.025, 0.975])
    center = float(np.median(values))
    return max(0.08, float(max(center - low, high - center)))


def _trend_statistics(daily: list[dict[str, Any]], points: list[dict[str, Any]]) -> dict[str, Any]:
    daily = _recent_continuous_segment(daily)
    if len(daily) < 6 or (daily[-1]["day"] - daily[0]["day"]).days < 60:
        return {"status": "insufficient", "method": "Theil-Sen slope with Kendall trend evidence"}
    x = np.asarray([(item["day"] - daily[0]["day"]).days for item in daily], dtype=np.float64)
    y = np.asarray([item["index"] for item in daily], dtype=np.float64)
    slope = _theil_sen_slope(x, y) * 365.25
    rng = np.random.default_rng(20_240_611)
    bootstrap: list[float] = []
    for chosen in _block_indices(len(x), rng, 300):
        candidate = _theil_sen_slope(x[chosen], y[chosen])
        if math.isfinite(candidate):
            bootstrap.append(candidate * 365.25)
    slope_low, slope_high = (np.quantile(bootstrap, [0.025, 0.975]).tolist() if bootstrap else [slope, slope])
    # Kendall's independent-observation p-value is too optimistic when adjacent
    # residuals remain correlated. Inflate its null variance, conservatively.
    residual = y - slope / 365.25 * x
    inflation = _serial_inflation(residual)
    tau, p_value = _kendall_trend(y, variance_inflation=inflation)
    span = int(x[-1])
    comparable = _comparable_segment_ends(daily)
    # An unrounded, tiny slope can be statistically detectable yet smaller
    # than the minimum reportable visual change across the entire segment.
    if not comparable or abs(slope) * span / 365.25 < .2:
        direction = "no_clear_trend"
    elif slope > 0 and slope_low > 0 and p_value < 0.05:
        direction = "increasing"
    elif slope < 0 and slope_high < 0 and p_value < 0.05:
        direction = "decreasing"
    else:
        direction = "no_clear_trend"
    trend_by_date = {point["date"]: point.get("trend_index") for point in points if not point.get("is_break")}
    residuals = np.asarray([item["index"] - trend_by_date[item["date"]] for item in daily
                            if trend_by_date.get(item["date"]) is not None])
    if len(residuals) < len(daily) / 2:
        residuals = residual
    variability = 1.4826 * float(np.median(np.abs(residuals - np.median(residuals))))
    stability = "stable" if variability < 0.35 else "variable" if variability > 0.8 else "typical"
    return {
        "status": "ready",
        "method": "Theil-Sen slope with moving-block interval and dependence-adjusted Kendall evidence",
        "start": daily[0]["date"],
        "end": daily[-1]["date"],
        "comparable": comparable,
        "annual_change": round(float(slope), 3),
        "annual_change_lower": round(float(slope_low), 3),
        "annual_change_upper": round(float(slope_high), 3),
        "kendall_tau": round(float(tau), 3),
        "p_value": round(float(p_value), 5),
        "direction": direction,
        "variability": round(variability, 3),
        "stability": stability,
        "observation_days": len(daily),
        "span_days": int(x[-1] - x[0]),
    }


def _theil_sen_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) <= 200:
        left, right = np.triu_indices(len(x), 1)
    else:
        rng = np.random.default_rng(20240916)
        left = rng.integers(0, len(x), 20000)
        right = rng.integers(0, len(x), 20000)
    differences = x[right] - x[left]
    valid = differences != 0
    slopes = (y[right[valid]] - y[left[valid]]) / differences[valid]
    return float(np.median(slopes)) if len(slopes) else math.nan


def _kendall_trend(values: np.ndarray, variance_inflation: float = 1.0) -> tuple[float, float]:
    concordance = 0
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            difference = float(values[right] - values[left])
            if difference:
                concordance += 1 if difference > 0 else -1
    n = len(values)
    total_pairs = n * (n - 1) / 2
    tie_counts = np.unique(values, return_counts=True)[1]
    tied_pairs = float(np.sum(tie_counts * (tie_counts - 1) / 2))
    denominator = math.sqrt(total_pairs * max(total_pairs - tied_pairs, 0.0))
    tau = concordance / denominator if denominator else 0.0
    tie_adjustment = float(np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5)))
    variance = (n * (n - 1) * (2 * n + 5) - tie_adjustment) / 18
    corrected_score = math.copysign(max(0, abs(concordance) - 1), concordance)
    z = corrected_score / math.sqrt(variance * variance_inflation) if variance > 0 else 0.0
    return tau, math.erfc(abs(z) / math.sqrt(2))


def _possible_change_point(daily: list[dict[str, Any]]) -> dict[str, Any] | None:
    daily = _recent_continuous_segment(daily)
    if len(daily) < 10 or (daily[-1]["day"] - daily[0]["day"]).days < 90 or not _comparable_segment_ends(daily):
        return None
    values = np.asarray([item["index"] for item in daily], dtype=np.float64)
    scale = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    if scale <= 1e-8:
        return None
    candidates: list[tuple[float, int, float]] = []
    splits = np.unique(np.linspace(4, len(values) - 4, min(128, len(values) - 7), dtype=int))
    for split in splits:
        delta = float(np.median(values[split:]) - np.median(values[:split]))
        balance = math.sqrt(split * (len(values) - split) / len(values))
        candidates.append((abs(delta) / scale * balance, split, delta))
    best_score, split, delta = max(candidates)
    # A gradual slope is not a step. Require a local contrast at the
    # proposed boundary with similar camera framing and pose on both sides.
    count = min(14, split, len(daily) - split)
    left_window, right_window = daily[split-count:split], daily[split:split+count]
    local_delta = np.median(values[split:split+count]) - np.median(values[split-count:split])
    if local_delta * np.sign(delta) < max(.2, .5 * abs(delta)):
        return None
    if "pose" in daily[0] and (not _compatible_pose(left_window, right_window)
                               or _framing_mismatch(left_window, right_window)):
        return None
    effect = abs(delta) / scale
    if abs(delta) < 0.35 or effect < 0.8:
        return None
    # The split was selected after searching many dates. Compare the maximum
    # statistic against block permutations of the entire scan, not a test that
    # pretends the selected date was specified in advance.
    rng = np.random.default_rng(20_240_612)
    block_size = max(2, math.ceil(len(values) ** (1 / 3)))
    blocks = [values[i:i + block_size] for i in range(0, len(values), block_size)]
    exceedances = 0
    for _ in range(199):
        shuffled = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        maximum = max(abs(float(np.median(shuffled[k:]) - np.median(shuffled[:k]))) / scale
                      * math.sqrt(k * (len(values) - k) / len(values))
                      for k in splits)
        exceedances += maximum >= best_score
    scan_p = (1 + exceedances) / 200
    if scan_p >= .05:
        return None
    left = values[:split]
    right = values[split:]
    rng = np.random.default_rng(20_240_612)
    differences = np.median(right[_block_indices(len(right), rng, 300)], axis=1) - np.median(left[_block_indices(len(left), rng, 300)], axis=1)
    low, high = np.quantile(differences, [0.025, 0.975])
    if low <= 0 <= high:
        return None
    return {
        "date": daily[split]["date"],
        "direction": "higher" if delta > 0 else "lower",
        "delta": round(delta, 2),
        "effect_size": round(effect, 2),
        "confidence": "moderate",
        "scan_adjusted_p_value": round(scan_p, 4),
        "label": "Possible sustained shift",
    }


def _recent_continuous_segment(daily: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in daily:
        grouped[int(item.get("segment", 0))].append(item)
    return next((group for group in reversed(grouped.values())
                 if len(group) >= 6 and (group[-1]["day"] - group[0]["day"]).days >= 60), [])


def _comparable_segment_ends(daily: list) -> bool:
    if "pose" not in daily[0]:
        return True
    n = min(30, len(daily) // 2)
    a, b = daily[:n], daily[-n:]
    return bool(_compatible_pose(a, b) and not _framing_mismatch(a, b)
            and min(np.median([d["confidence_score"] for d in window]) for window in (a, b)) >= .35)


def _recent_variation(daily: list[dict]) -> dict[str, str] | None:
    latest = daily[-1]
    start = latest["day"] - timedelta(days=89)
    pairs = [(a, b) for a, b in zip(daily, daily[1:])
             if start <= a["day"] and (b["day"] - a["day"]).days == 1
             and a["capture_profile"] == b["capture_profile"] == latest["capture_profile"]]
    if len(pairs) < 7:
        return None
    step = float(np.median([abs(b["index"] - a["index"]) for a, b in pairs]))
    return {
        "kind": "variation",
        "title": f"Typical daily difference of {step:.2f} index points",
        "detail": (f"Median absolute change across {len(pairs)} consecutive-day pairs with matching "
                   f"capture settings from {pairs[0][0]['date']} to {pairs[-1][1]['date']}."),
    }


def _shape_insights(recent: list, statistics: dict, possible_shift: dict | None) -> list[dict[str, str]]:
    insights: list[dict[str, str]] = []
    for period in recent:
        if period["feature"]:
            insights.append({
                "kind": "shape", "title": period["feature"],
                "detail": f"Compared 21-day windows ending {period['a']['end']} and {period['b']['end']}.",
            })
            break
    if statistics.get("status") == "ready":
        direction = statistics["direction"]
        detail = (f"{statistics['observation_days']} comparable days from {statistics['start']} "
                  f"to {statistics['end']}.")
        if not statistics["comparable"]:
            title = "Capture conditions shifted"
            detail = (f"From {statistics['start']} to {statistics['end']}, differences in framing, "
                      "pose or photo quality limit the longer comparison.")
        elif direction == "no_clear_trend":
            title = "No clear longer-term direction"
        else:
            title = "Fuller-looking over this period" if direction == "increasing" else "Leaner-looking over this period"
            detail += (f" Estimated change per year {statistics['annual_change']:+.2f} "
                       f"({statistics['annual_change_lower']:+.2f} to {statistics['annual_change_upper']:+.2f}).")
        insights.append({"kind": "trend", "title": title, "detail": detail})
    if possible_shift:
        insights.append({"kind": "shift", "title": "A possible sustained shift",
                         "detail": f"Readings moved {possible_shift['direction']} around {possible_shift['date']}."})
    return insights


def _component_insight(feature: str, delta: float) -> dict[str, str]:
    increasing = delta > 0
    descriptions = {
        "face_width_height": ("Overall outline looks wider", "Overall outline looks narrower"),
        "jaw_cheek_ratio": ("Jaw looks broader relative to cheeks", "Jaw looks more tapered relative to cheeks"),
        "lower_face_width": ("Lower face looks broader", "Lower face looks narrower"),
        "lower_face_area": ("Lower-face outline looks fuller", "Lower-face outline looks leaner"),
        "outline_roundness": ("Outline looks rounder", "Outline looks more angular"),
        "chin_cheek_ratio": ("Chin area looks broader", "Chin area looks more tapered"),
        "temple_cheek_ratio": ("Temple-to-cheek balance has widened", "Cheeks look wider relative to temples"),
        "lower_face_height": ("Lower face looks longer", "Lower face looks shorter"),
        "jaw_angle": ("Jaw angle looks more open", "Jaw angle looks sharper"),
        "outline_asymmetry": ("Outline asymmetry is more visible", "Outline looks more balanced"),
    }
    title = descriptions[feature][0 if increasing else 1]
    return {"kind": "shape", "title": title, "detail": FEATURE_LABELS[feature]}


def _period_summary(
    observations: list[ScoredObservation], period: dict[str, str], matched: list[dict] | None = None,
) -> dict[str, Any]:
    start, end = _validated_period(period)
    items = [item for item in observations if start <= item.day <= end]
    if not items:
        raise ValueError(f"No eligible selfies between {start.isoformat()} and {end.isoformat()}")
    if matched is not None:
        dates = {d["day"] for d in matched}
        items = [item for item in items if item.day in dates]
    daily = matched if matched is not None else _daily_observations(items)
    values = np.asarray([item["index"] for item in daily], dtype=np.float64)
    index = float(np.median(values))
    uncertainty = _median_interval_half_width(values)
    by_hash = {item.hash: item for item in items}
    representative = min((by_hash[d["hash"]] for d in daily),
                         key=lambda item: (abs(item.index - index), -item.observation_weight))
    contour = np.median(np.stack([by_hash[item["hash"]].contour for item in daily]), axis=0)
    components = np.median(np.stack([item["components"] for item in daily]), axis=0)
    profiles = sorted({d["capture_profile"] for d in daily})
    median_quality = float(np.median([item["confidence_score"] for item in daily]))
    confidence = "low"
    if len(daily) >= 8 and uncertainty <= 0.45 and len(profiles) == 1 and median_quality >= .65:
        confidence = "high"
    elif len(daily) >= 4 and uncertainty <= .9 and median_quality >= .35:
        confidence = "medium"
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "index": index,
        "uncertainty": uncertainty,
        "count": len(items),
        "daily": daily,
        "distinct_days": len(daily),
        "confidence": confidence,
        "capture_profiles": profiles,
        "components": components,
        "contour": contour,
        "representative": representative,
    }


def _public_period(period: dict[str, Any]) -> dict[str, Any]:
    representative: ScoredObservation = period["representative"]
    return {
        "start": period["start"],
        "end": period["end"],
        "index": round(float(period["index"]), 2),
        "uncertainty": round(float(period["uncertainty"]), 2),
        "count": period["count"],
        "distinct_days": period["distinct_days"],
        "confidence": period["confidence"],
        "capture_profiles": period["capture_profiles"],
        "contour": np.round(period["contour"], 5).tolist(),
        "representative": {
            "hash": representative.hash,
            "captured_at": representative.captured_at,
            "thumb_url": f"/api/photos/{representative.hash}/thumb",
            "image_url": f"/api/photos/{representative.hash}/image",
            "aligned_url": f"/api/photos/{representative.hash}/aligned",
        },
    }


def _pitch_reference(rows: list[Any]) -> float | None:
    by_day = defaultdict(list)
    for row in rows:
        by_day[str(row["captured_at"])[:10]].append(float(row["pitch"]))
    if len(by_day) < 30:
        return None
    center = np.median([np.median(values) for values in by_day.values()])
    return float(np.clip(center, -10, 10))


def _filter_pitch(rows: list[Any], center: float | None) -> list[Any]:
    if center is None:
        return [row for row in rows if abs(row["pitch"]) <= 12]
    return [row for row in rows if abs(row["pitch"] - center) <= 6]


def _measurement_rows(db: Database, project_id: int) -> list[Any]:
    rows = _candidate_rows(db, project_id)
    profile = db.fetchone(
        "SELECT correction_json FROM face_shape_profiles WHERE project_id=? AND algorithm_version=?",
        (project_id, ALGORITHM_VERSION),
    )
    center = json.loads(profile[0])["pitch_reference"] if profile else _pitch_reference(rows)
    return _filter_pitch(rows, center)


def _candidate_rows(db: Database, project_id: int) -> list[Any]:
    return db.fetchall(
        """
        SELECT p.hash, p.captured_at, p.quality_score, p.yaw, p.pitch, p.roll,
               p.mouth_open_ratio, m.metrics_json, m.contour_json, m.capture_profile, m.reasons_json
        FROM photos p
        JOIN project_photos pp ON pp.photo_hash = p.hash
        JOIN face_shape_measurements m ON m.photo_hash = p.hash
        WHERE pp.project_id = ? AND p.skipped = 0 AND m.eligible = 1
              AND m.algorithm_version = ? AND m.contour_json IS NOT NULL
        ORDER BY p.captured_at
        """,
        (project_id, ALGORITHM_VERSION),
    )


def _quality_diagnostics(db: Database, project_id: int, profile: dict[str, Any]) -> dict[str, Any]:
    rows = db.fetchall(
        """
        SELECT m.eligible, m.reasons_json, m.capture_profile, p.skipped, p.pitch
        FROM face_shape_measurements m JOIN photos p ON p.hash=m.photo_hash
        JOIN project_photos pp ON pp.photo_hash = m.photo_hash
        WHERE pp.project_id = ? AND m.algorithm_version = ?
        """,
        (project_id, ALGORITHM_VERSION),
    )
    reason_counts: dict[str, int] = defaultdict(int)
    profiles: dict[str, int] = defaultdict(int)
    for row in rows:
        profiles[str(row["capture_profile"])] += 1
        if row["skipped"]:
            reason_counts["skipped"] += 1
        elif row["eligible"] and not _filter_pitch([row], profile["correction"]["pitch_reference"]):
            reason_counts["pitch_outside_personal_range"] += 1
        elif not row["eligible"]:
            for reason in json.loads(row["reasons_json"] or "[]"):
                reason_counts[str(reason).split(":", 1)[0]] += 1
    corrected_profiles = set(profile["correction"].get("capture_offsets", {}))
    return {
        "exclusion_reasons": dict(sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))),
        "capture_profiles": dict(sorted(profiles.items(), key=lambda item: (-item[1], item[0]))),
        "uncorrected_capture_profiles": sorted(set(profiles) - corrected_profiles),
        "nuisance_correction": profile["correction"]["method"],
        "paired_days": profile["correction"]["paired_days"],
        "adjacent_pairs": profile["correction"]["adjacent_pairs"],
        "pitch_reference": profile["correction"]["pitch_reference"],
        "corrected_features": {
            name: [predictor for predictor, slope in zip(NUISANCE_NAMES, slopes) if slope]
            for name, slopes in zip(FEATURE_NAMES, profile["correction"]["slopes"]) if any(slopes)
        },
        "hair_handling": "forehead_excluded_from_index; no_beard_or_occlusion_model",
        "baseline_distinct_days": profile["baseline"].get("distinct_days"),
        "daily_deduplication": True,
    }


def _load_profile(db: Database, project_id: int) -> dict[str, Any] | None:
    row = db.fetchone("SELECT * FROM face_shape_profiles WHERE project_id = ?", (project_id,))
    if row is None or row["algorithm_version"] != ALGORITHM_VERSION:
        return None
    cached_trend = None
    if row["trend_json"]:
        try:
            cached_trend = json.loads(row["trend_json"])
        except json.JSONDecodeError:
            cached_trend = None
    return {
        "baseline": json.loads(row["baseline_json"]),
        "correction": json.loads(row["correction_json"]),
        "calibration": json.loads(row["calibration_json"]) if row["calibration_json"] else None,
        "source_revision": row["source_revision"],
        "computed_at": str(row["computed_at"]),
        "updated_at": str(row["updated_at"]),
        "cached_trend": cached_trend,
        "trend_cache_key": row["trend_cache_key"],
    }


def _row_features(row: Any) -> list[float]:
    metrics = json.loads(row["metrics_json"])
    return [float(metrics[name]) for name in FEATURE_NAMES]


def _row_nuisance(row: Any) -> list[float]:
    return [*(_number(row[name]) for name in POSE_NAMES), json.loads(row["metrics_json"]).get("log_framing", 0.0)]


def _empty_trend(status: str, landmark_count: int, measurement_count: int, eligible_days: int = 0) -> dict[str, Any]:
    return {
        "status": status,
        "analysis_version": ALGORITHM_VERSION,
        "coverage": {
            "eligible_days": eligible_days,
            "landmark_photos": landmark_count,
            "measured_photos": measurement_count,
            "required": 6,
            "required_unit": "distinct_days",
        },
        "points": [],
        "events": [],
        "metric": {
            "unit": "personal_robust_sd",
            "baseline_value": 0,
            "interval_method": "approximate_robust_with_dependence_adjustment",
            "feature_scope": "lower_face_excluding_forehead",
            "higher_means": "fuller_like",
            "disclaimer": "This personal visual trend cannot measure weight or diagnose a condition.",
        },
    }


def _capture_profile(row: Any) -> str:
    make = str(row["camera_make"] or "unknown").strip().lower().replace(" ", "-")
    model = str(row["camera_model"] or "unknown").strip().lower().replace(" ", "-")
    return f"{make}:{model}:{int(row['width'] or 0)}x{int(row['height'] or 0)}"


def _landmark_signature(path: Path | None) -> str:
    if path is None or not path.exists():
        return "missing"
    stat = path.stat()
    return f"{path}:{stat.st_size}:{stat.st_mtime_ns}"


def _validated_period(period: dict[str, str]) -> tuple[date, date]:
    start = _parse_date(period["start"])
    end = _parse_date(period["end"])
    if start > end:
        raise ValueError("Period start must be on or before its end")
    return start, end


def _validate_anchor_samples(items: list[ScoredObservation], label: str) -> None:
    if len({item.day for item in items}) < 5:
        raise ValueError(f"The {label} period needs at least 5 distinct eligible dates")


def _validate_anchor_pose(a: list[ScoredObservation], b: list[ScoredObservation]) -> None:
    first, second = _daily_observations(a), _daily_observations(b)
    if not _compatible_pose(first, second) or _framing_mismatch(first, second):
        raise ValueError("Anchor periods differ too much in pose, expression or framing")


def _median_pose(days: list) -> np.ndarray:
    return np.median(np.stack([item["pose"] for item in days]), axis=0)


def _compatible_pose(a: list, b: list) -> bool:
    return bool(np.all(np.abs(_median_pose(a) - _median_pose(b))[:4] <= [3.0, 3.0, 3.0, 0.04]))


def _framing_mismatch(a: list, b: list) -> bool:
    return bool(abs(_median_pose(a)[4] - _median_pose(b)[4]) > math.log(1.10))


def _combined_confidence(a: str, b: str, same_profile: bool) -> str:
    rank = min({"low": 0, "medium": 1, "high": 2}.get(a, 0), {"low": 0, "medium": 1, "high": 2}.get(b, 0))
    if not same_profile:
        rank = min(rank, 0)
    return ("low", "medium", "high")[rank]


def _region_label(feature: str) -> str:
    return FEATURE_LABELS[feature]


def _observation_weight(row: Any, center: np.ndarray) -> float:
    quality = max(0.15, min(1.0, _number(row["quality_score"], default=0.45)))
    pose_penalty = math.exp(
        -0.5
        * (
            (_number(row["yaw"]) / 8.0) ** 2
            + ((_number(row["pitch"]) - center[1]) / 5.0) ** 2
            + (_number(row["roll"]) / 8.0) ** 2
            + (_number(row["mouth_open_ratio"]) / 0.10) ** 2
        )
    )
    return max(0.05, quality * pose_penalty)


def _vertex_angle(a: np.ndarray, vertex: np.ndarray, c: np.ndarray) -> float:
    left = np.asarray(a, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    right = np.asarray(c, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return 0.0
    cosine = float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))
    return math.acos(cosine)


def _outline_asymmetry(aligned: np.ndarray, cheek_width: float) -> float:
    midline_x = float(np.median(aligned[[10, 152], 0]))
    pairs = ((338, 109), (297, 67), (332, 103), (284, 54), (251, 21), (389, 162), (356, 127), (454, 234), (323, 93), (361, 132), (288, 58), (397, 172), (365, 136), (379, 150), (378, 149), (400, 176), (377, 148))
    imbalances = [abs(abs(float(aligned[left, 0] - midline_x)) - abs(float(aligned[right, 0] - midline_x))) for left, right in pairs]
    return float(np.median(imbalances) / cheek_width)


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _polygon_area(points: np.ndarray) -> float:
    return 0.5 * abs(float(np.dot(points[:, 0], np.roll(points[:, 1], 1)) - np.dot(points[:, 1], np.roll(points[:, 0], 1))))


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _parse_date(value: str) -> date:
    return date.fromisoformat(value[:10])
