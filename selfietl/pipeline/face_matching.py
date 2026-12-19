"""Match independent selfie dates on capture conditions, never on the outcome."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Capture:
    make: str
    model: str
    width: int
    height: int

    @property
    def portrait(self) -> bool:
        # Supported full-height portrait crops, including 3:4 and 9:16.
        return self.height > 0 and 0.55 <= self.width / self.height <= 0.76

    @property
    def dimensions(self) -> str:
        return f"{self.width}×{self.height}"


def capture(name: str) -> Capture:
    try:
        make, model, size = name.split(":")
        width, height = map(int, size.split("x"))
        return Capture(make, model, width, height)
    except ValueError:
        return Capture("unknown", "unknown", 0, 0)


def compatible_formats(profiles: set[str]) -> bool:
    formats = [capture(name) for name in profiles]
    if not formats or not all(item.portrait for item in formats):
        return False
    # Unknown metadata is not evidence of a switch. Never cross conflicting
    # known identities, even via a third, untagged intermediate format.
    return all(
        len({getattr(item, key) for item in formats if getattr(item, key) != "unknown"}) <= 1
        for key in ("height", "make", "model")
    )


def framing_centers(profiles: list[str], log_spacing: np.ndarray) -> dict[str, float]:
    # Removing side columns does not change eye spacing / picture height.
    # A separate center per width or metadata tag creates a spurious step.
    by_height = defaultdict(set)
    for profile in profiles:
        by_height[capture(profile).height].add(profile)
    centers = {}
    for names in by_height.values():
        groups = [names] if compatible_formats(names) else [{name} for name in names]
        for group in groups:
            center = float(np.median([v for name, v in zip(profiles, log_spacing) if name in group]))
            centers.update(dict.fromkeys(group, center))
    return centers


@dataclass
class Match:
    a: list[dict]
    b: list[dict]
    pairs: list[tuple[dict, dict]]

    @property
    def count(self) -> int:
        return len(self.a)


def match_days(a: list[dict], b: list[dict]) -> Match | None:
    """Maximum-cardinality, minimum-distance assignment under hard calipers."""
    profiles = {item["capture_profile"] for item in a + b}
    if not compatible_formats(profiles) or min(len(a), len(b)) < 6:
        return None
    # Stable tie breaking and identical selected dates when a comparison flips.
    if a[0]["day"] > b[0]["day"]:
        match = match_days(b, a)
        return Match(match.b, match.a, [(y, x) for x, y in match.pairs]) if match else None

    def inputs(days):
        return np.array([[*day["pose"], *day["geometry"]] for day in days])

    # Geometric yaw and pitch scores, roll in degrees, mouth opening, then
    # log ratios for framing, outer eye span, nose width and relaxed mouth width.
    limits = np.array([1.75, 2.0, 1.75, 0.025, math.log(1.05), math.log(1.04), math.log(1.08), math.log(1.08)])
    x, y = inputs(a), inputs(b)
    distances = (x[:, None, :] - y[None, :, :]) / limits
    allowed = np.all(np.abs(distances) <= 1, axis=2)
    for i, days in enumerate((a, b)):
        usable = np.array([d["geometry_valid"] and d["confidence_score"] >= 0.35 for d in days])
        allowed &= usable[:, None] if i == 0 else usable[None, :]
    # Each real edge costs at most len(limits). One forbidden edge must
    # cost more than the cost of all possible real edges combined.
    penalty = len(limits) * (min(len(a), len(b)) + 1)
    left, right = linear_sum_assignment(np.where(allowed, np.sum(distances**2, axis=2), penalty))
    paired = allowed[left, right]
    if paired.sum() < max(6, math.ceil(0.40 * max(len(a), len(b)))):
        return None
    days_a = [a[i] for i in sorted(left[paired])]
    days_b = [b[i] for i in sorted(right[paired])]
    if min((days[-1]["day"] - days[0]["day"]).days for days in (days_a, days_b)) < 7:
        return None
    return Match(days_a, days_b, [(a[i], b[j]) for i, j in zip(left[paired], right[paired])])


def transition_label(left: str, right: str) -> str:
    a, b = capture(left), capture(right)
    if a.dimensions != b.dimensions:
        return f"Image size changed from {a.dimensions} to {b.dimensions}"
    if a.model != b.model:
        if b.model == "unknown":
            return "Camera tags stopped appearing"
        if a.model == "unknown":
            return "Camera tags began appearing"
    return "Capture source changed"


def chart_boundaries(daily: list[dict]) -> list[dict]:
    """Keep exact-profile segments for inference, and link supported chart runs."""
    events = []
    for item in daily:
        item["chart_profile"] = item["capture_profile"]
        item["context_only"] = False
    # An isolated export at a different resolution should not reset two
    # surrounding runs. Show its dot, excluding it from the local fit.
    for i in range(1, len(daily) - 1):
        previous, item = daily[i - 1], daily[i]
        source = previous["capture_profile"]
        other = capture(item["capture_profile"])
        if previous["context_only"] or item["context_only"]:
            continue
        if source == item["capture_profile"] or other.model != "unknown" or other.make != "unknown":
            continue
        if not other.portrait or other.height == capture(source).height:
            continue
        for j in range(i + 1, min(i + 3, len(daily))):
            if daily[j]["capture_profile"] != source:
                continue
            if (daily[j]["day"] - previous["day"]).days > 7:
                break
            if any(d["capture_profile"] != item["capture_profile"] for d in daily[i:j]):
                break
            for d in daily[i:j]:
                d.update(chart_profile=source, context_only=True)
            noun = "reading" if j - i == 1 else "readings"
            events.append(
                {
                    "date": item["date"],
                    "type": "alternate_resolution",
                    "label": f"{j - i} {noun} at {other.dimensions} shown as dots only",
                }
            )
            break

    exact_segment = chart_segment = 0
    names = {daily[0]["chart_profile"]} if daily else set()
    for i, item in enumerate(daily):
        if i:
            previous = daily[i - 1]
            gap = (item["day"] - previous["day"]).days
            previous_name, name = previous["chart_profile"], item["chart_profile"]
            if gap > 120 or previous["capture_profile"] != item["capture_profile"]:
                exact_segment += 1
            if gap > 120:
                events.append(
                    {
                        "date": item["date"],
                        "type": "archive_gap",
                        "label": f"No reliable observations for {gap - 1} days",
                    }
                )
                chart_segment += 1
                names = {name}
            elif previous_name != name:
                match = None
                if gap <= 7 and compatible_formats(names | {name}):
                    left = [
                        d
                        for d in daily[max(0, i - 21) : i]
                        if d["capture_profile"] == previous_name and (previous["day"] - d["day"]).days < 21
                    ]
                    right = [
                        d
                        for d in daily[i : i + 21]
                        if d["capture_profile"] == name and (d["day"] - item["day"]).days < 21
                    ]
                    match = match_days(left, right)
                label = transition_label(previous_name, name)
                if match:
                    names.add(name)
                    label += f" · {match.count} pairs matched across the change"
                else:
                    chart_segment += 1
                    names = {name}
                events.append(
                    {
                        "date": item["date"],
                        "label": label,
                        "type": "matched_transition" if match else "capture_profile_change",
                    }
                )
        item["segment"] = exact_segment
        item["chart_segment"] = chart_segment
    return sorted(events, key=lambda event: event["date"])
