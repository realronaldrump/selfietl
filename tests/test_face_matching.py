"""Same subjects across side crops, missing tags and genuine source changes."""

from datetime import date, timedelta

import numpy as np
import pytest

from selfietl.pipeline import face_matching as matching, face_shape as shape
from test_face_shape import create_project_with_landmarks, synthetic_landmarks


def archive(tmp_path, fullness=1.0):
    db, project = create_project_with_landmarks(tmp_path, [1.0] * 60)
    with db.connect() as connection:
        for i in range(60):
            day = date(2023, 1, 1) + timedelta(days=i)
            width = 3024 if i < 30 else 2268
            pts = synthetic_landmarks(1.0 if i < 30 else fullness)
            pts[61, 0], pts[291, 0] = 0.42, 0.58
            pts[98, 0], pts[327, 0] = 0.445, 0.555
            # Preserve the exact face in pixels while removing side columns.
            pts[:, 0] = 0.5 + (pts[:, 0] - 0.5) * 3024 / width
            key = f"shape-{i}"
            path = connection.execute("SELECT landmarks_path FROM photos WHERE hash=?", (key,)).fetchone()[0]
            np.savez_compressed(path, landmarks=pts, image_size=[width, 4032])
            connection.execute(
                """UPDATE photos SET captured_at=?, width=?, camera_make=?, camera_model=?, pitch=?
                   WHERE hash=?""",
                (
                    f"{day} 10:00:00",
                    width,
                    "Apple" if i < 30 else None,
                    "Example" if i < 30 else None,
                    8 + (i % 5) * 0.25,
                    key,
                ),
            )
    shape.recompute_project(db, project)
    return db, project


def test_missing_tags_and_side_crop_do_not_create_a_change_or_a_break(tmp_path):
    db, project = archive(tmp_path)
    trend = shape.get_project_trend(db, project)
    recent = trend["summary"]["recent"][0]
    assert recent["comparison_method"] == "matched_days"
    assert recent["matched_days"] == 21
    assert recent["change"] == 0
    assert recent["lower"] < 0 < recent["upper"]
    assert recent["confidence"] != "high"
    assert {p["segment"] for p in trend["points"]} == {0}
    assert trend["events"][0]["type"] == "matched_transition"
    assert "3024×4032" in recent["match_note"]
    assert "2268×4032" in recent["match_note"]
    assert shape.compare_periods(db, project, recent["a"], recent["b"])["same_capture_profile"] is False


def test_matched_change_retains_real_signal_and_swap_is_exact(tmp_path):
    db, project = archive(tmp_path, 1.06)
    recent = shape.get_project_trend(db, project)["summary"]["recent"][0]
    a, b = recent["a"], recent["b"]
    forward = shape.compare_periods(db, project, a, b)
    reverse = shape.compare_periods(db, project, b, a)
    assert recent["direction"] == "fuller" and recent["lower"] > 0
    assert recent["change"] == forward["delta"] == -reverse["delta"]
    assert forward["change_upper"] == -reverse["change_lower"]
    assert forward["a"]["representative"] == reverse["b"]["representative"]
    assert not forward["contributions"]


def _day(i, profile, pitch=9.0, frame=0.12, value=0.0):
    day = date(2026, 1, 1) + timedelta(days=i)
    return {
        "day": day,
        "date": day.isoformat(),
        "index": value,
        "capture_profile": profile,
        "geometry": np.log([1.45, 0.54, 0.78]),
        "geometry_valid": True,
        "confidence_score": 0.9,
        "pose": np.array([0, pitch, 0, 0.01, np.log(frame)]),
    }


FULL = "apple:phone:3024x4032"
CROP = "unknown:unknown:2268x4032"


@pytest.mark.parametrize(
    "other", ["apple:different:2268x4032", "unknown:unknown:1080x1920", "unknown:unknown:4032x2268"]
)
def test_conflicting_camera_height_or_orientation_stays_separate(other):
    a = [_day(i, FULL) for i in range(20)]
    b = [_day(i + 20, other) for i in range(20)]
    assert matching.match_days(a, b) is None
    assert matching.chart_boundaries(a + b)[0]["type"] == "capture_profile_change"
    assert a[-1]["chart_segment"] != b[0]["chart_segment"]


def test_each_day_matches_only_once_without_using_shape_or_favoring_a_direction():
    a = [_day(i, FULL, pitch=10.0) for i in range(20)]
    b = [_day(i + 20, CROP, pitch=9 if i % 2 else 6) for i in range(20)]
    first = matching.match_days(a, b)
    assert first.count == 10
    assert len({left["day"] for left, _ in first.pairs}) == len({right["day"] for _, right in first.pairs}) == 10
    for i, d in enumerate(b):
        d["index"] = (-1) ** i * 100
    second = matching.match_days(a, b)
    assert [(left["day"], right["day"]) for left, right in first.pairs] == [
        (left["day"], right["day"]) for left, right in second.pairs
    ]
    for d in b:
        d["pose"][4] += np.log(1.15)
    assert matching.match_days(a, b) is None


def test_short_alternate_resolution_does_not_reset_fitting_or_add_evidence():
    days = [_day(i, CROP) for i in range(60)]
    for i in (30, 31):
        days[i] = _day(i, "unknown:unknown:1080x1920", value=10.0)
    for day in days:
        day.update(hash=day["date"], components=np.zeros(len(shape.FEATURE_NAMES)))
    points, events = shape._trend_points(days)
    assert all(p["trend_index"] == 0 for p in points)
    assert points[30]["raw_index"] == 10 and points[30]["context_only"]
    assert [event["type"] for event in events] == ["alternate_resolution"]
    assert points[30]["sample_count"] == 58


def test_matched_windows_require_overlap_in_conditions_and_real_date_coverage():
    a = [_day(i, FULL) for i in range(20)]
    b = [_day(i + 20, CROP) for i in range(20)]
    for d in b[:13]:
        d["geometry_valid"] = False
    assert matching.match_days(a, b) is None
    for d in b:
        d["geometry_valid"] = True
        d["geometry"][1] += np.log(1.20)
    assert matching.match_days(a, b) is None


def test_framing_adjustment_has_a_single_origin_for_matching_heights():
    centers = matching.framing_centers([FULL, CROP, CROP], np.log([0.14, 0.12, 0.11]))
    assert centers[FULL] == centers[CROP] == pytest.approx(np.log(0.12))
