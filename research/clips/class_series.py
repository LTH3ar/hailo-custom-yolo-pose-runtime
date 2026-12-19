"""Export the teacher-facing class share over time from an `hcpose analyze` output.

Writes one row per second: time, the shown class distracted % (the smoothed, zone-weighted
estimate), its 95% Wilson range, the students counted and the inferred class size. Use it to
plot what the teacher sees during a lesson.

usage: python research/clips/class_series.py analysis.jsonl[.xz] -o series.csv [--step 1.0]
"""
import argparse
import csv
import json
import lzma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--step", type=float, default=1.0)
    a = ap.parse_args()
    op = lzma.open if a.analysis.endswith(".xz") else open
    last_t = None
    with op(a.analysis, "rt") as fh, open(a.out, "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["t", "class_pct", "lo", "hi", "counted", "class_size"])
        for line in fh:
            d = json.loads(line)
            if d.get("type") != "frame":
                continue
            c = d.get("class") or {}
            if c.get("class_pct_distracted") is None:
                continue
            if last_t is not None and d["t"] - last_t < a.step:
                continue
            last_t = d["t"]
            ci = c.get("class_ci") or [None, None]
            w.writerow([round(d["t"], 2), c["class_pct_distracted"], ci[0], ci[1], c.get("class_counted"), c.get("class_size")])


if __name__ == "__main__":
    main()
