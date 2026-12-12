import argparse
import hashlib
import json

from bench_native import cases
from bench_report import Report, add_reports, metrics


def test_synthetic_frames_repeat():
    def frame():
        return bytes(next(cases(67, 45))[3][0])

    assert frame() == frame()


def test_report_timing_units(tmp_path):
    parser = argparse.ArgumentParser()
    add_reports(parser)
    args = parser.parse_args(["--json", str(tmp_path / "run.json"),
                              "--markdown", str(tmp_path / "run.md")])
    args.library = tmp_path / "library"
    args.library.write_bytes(b"test")
    args.baseline = None
    args.runs = 4
    report = Report("native", args)
    report.frame(None, 1000, 500)
    report.record("example", [5, 1, 3, 7], "current", 2)
    report.save()
    data = json.loads(args.json.read_text(encoding="utf8"))
    assert data["builds"]["current"]["sha256"] == hashlib.sha256(b"test").hexdigest()
    row = data["frames"][0]["rows"][0]
    assert row["median_ms"] == 4 and row["p95_ms"] == 7
    assert row["fps"] == 250 and row["mpix_s"] == 125
    assert "4.000 | 7.000 | 250.00 | 125.00" in args.markdown.read_text(encoding="utf8")
    assert metrics(list(range(100, 0, -1)), 1)["p95_ms"] == 95
