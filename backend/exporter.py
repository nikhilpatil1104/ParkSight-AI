"""
exporter.py
Converts analysis results to CSV-ready strings / bytes.
"""

from __future__ import annotations
import csv
import io


def spaces_to_csv(spaces: list[dict], frame_label: str = "") -> bytes:
    """Per-space occupancy report as CSV bytes."""
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["frame", "space_id", "row", "zone", "status",
                    "confidence", "persistent_violation"],
        extrasaction="ignore",
    )
    writer.writeheader()
    for sp in spaces:
        writer.writerow({
            "frame":               frame_label,
            "space_id":            sp.get("id", ""),
            "row":                 sp.get("row", ""),
            "zone":                sp.get("zone", ""),
            "status":              sp.get("status", ""),
            "confidence":          round(sp.get("confidence", 0.0), 3),
            "persistent_violation": sp.get("persistent_violation", False),
        })
    return buf.getvalue().encode()


def violations_to_csv(violations: list[dict]) -> bytes:
    """Violation log as CSV bytes."""
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["timestamp", "space_id", "zone", "type", "persistent"],
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(violations)
    return buf.getvalue().encode()


def batch_summary_to_csv(frames: list[dict]) -> bytes:
    """Aggregate per-frame summary as CSV bytes."""
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["frame", "timestamp", "total", "occupied",
                    "vacant", "occupancy_pct", "violations", "lot_full"],
        extrasaction="ignore",
    )
    writer.writeheader()
    for f in frames:
        s = f["summary"]
        writer.writerow({
            "frame":         f["label"],
            "timestamp":     s.get("timestamp", ""),
            "total":         s["total"],
            "occupied":      s["occupied"],
            "vacant":        s["vacant"],
            "occupancy_pct": s["occupancy_pct"],
            "violations":    len(s["violations"]),
            "lot_full":      s["lot_full"],
        })
    return buf.getvalue().encode()
