#!/usr/bin/env python3
"""Compare regenerated active pgfplots tables with the supplied manuscript data."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_table(path):
    lines = path.read_text().splitlines()
    header = lines[0].split()
    rows = [line.split() for line in lines[1:] if line.strip()]
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"{path}: inconsistent row widths")
    return header, rows


def compare(name, actual_dir, rtol, atol):
    header, expected = read_table(ROOT / "revision" / "reference" / name)
    result = {"file": name, "status": "FAIL"}
    path = actual_dir / name
    if not path.exists():
        return dict(result, reason="missing generated file")
    try:
        actual_header, actual = read_table(path)
        if header != actual_header or len(actual) != len(expected):
            return dict(result, reason="header or row count differs", expected_rows=len(expected), actual_rows=len(actual))
        # Wall-clock measurements are deliberately checked structurally, never numerically.
        if name == "rev_08_times.dat":
            if [r[0] for r in actual] != [r[0] for r in expected]:
                return dict(result, reason="timing method order differs")
            values = [float(v) for row in actual for v in row[1:]]
            if not all(math.isfinite(v) and v >= 0 for v in values):
                return dict(result, reason="invalid timing measurement")
            for row in actual:
                mean = float(row[1])
                total = sum(float(v) for v in row[4:])
                if not math.isclose(mean, total, rel_tol=1e-6, abs_tol=1e-8):
                    return dict(result, reason="timing components do not sum to mean")
            return dict(result, status="MEASURED", rows=len(actual), reason="wall-clock times vary by hardware and run")
        mismatches = 0
        max_abs = max_rel = 0.0
        worst = None
        for i, (a, e) in enumerate(zip(actual, expected), 1):
            for label, av, ev in zip(header, a, e):
                av, ev = float(av), float(ev)
                delta = abs(av - ev)
                relative = delta / abs(ev) if ev else (0.0 if delta == 0 else math.inf)
                if delta > max_abs:
                    max_abs = delta
                    worst = {"row": i, "column": label, "actual": av, "reference": ev}
                max_rel = max(max_rel, relative)
                if not (math.isfinite(av) and math.isfinite(ev) and math.isclose(av, ev, rel_tol=rtol, abs_tol=atol)):
                    mismatches += 1
        return dict(result, status="PASS" if mismatches == 0 else "FAIL", rows=len(actual),
                    mismatches=mismatches, max_abs=max_abs, max_rel=max_rel, worst=worst)
    except (ValueError, IndexError) as error:
        return dict(result, reason=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--report", type=Path, help="write a JSON comparison report")
    parser.add_argument("files", nargs="*", help="table basenames; default: all active revision tables")
    args = parser.parse_args()
    active = {p.name for p in (ROOT / "revision" / "reference").glob("*.dat")}
    names = args.files or sorted(active)
    if set(names) - active:
        parser.error("only active revision table basenames are accepted")
    results = [compare(n, args.data.resolve(), args.rtol, args.atol) for n in names]
    report = {"rtol": args.rtol, "atol": args.atol, "results": results}
    for row in results:
        print(f"{row['status']:8s} {row['file']}: " +
              (f"max absolute difference {row['max_abs']:.3e}; {row['mismatches']} mismatches" if "max_abs" in row else row["reason"]))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    return int(any(r["status"] == "FAIL" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
