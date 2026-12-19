"""Threshold-free scores of `hcpose analyze` outputs against the blind human labels.

score_labels.py scores the final focused/distracted state, which depends on each decision's
threshold. This script scores the continuous per-student score instead (the smoothed
engagement score that the state is switched from: the noisy-OR score for the rules, the
smoothed probability for a classifier), so a decision with a badly placed threshold is not
penalised for the threshold alone. It reports, per file:

  * ROC-AUC (probability that a distracted moment scores higher than a focused one)
  * PR-AUC (average precision; chance level = the share of distracted moments)
  * recall at a matched specificity (--spec, default 0.95 and 0.89: the deployed rules'
    specificity on the two label sets)

each as sampled and re-weighted from the labelling strata to the whole clip, with a 95%
bootstrap interval over labelled moments, and the paired difference to a reference file
(--ref, default the first file) with its own interval. Moments are matched as in
score_labels.py: nearest frame within 0.25 s, then the detection with the highest IoU
(at least 0.3). An unmatched moment gets the lowest score (it is never flagged); the
number unmatched is reported.

Caveat: the moments were sampled so that disagreements between the rules and a learned
model are over-represented. The "as sampled" figures describe that sample; the re-weighted
ones estimate the whole clip.

usage:
  python research/labels/threshold_free.py --labels research/labels/student_labels_v1.json \
      [--labels research/labels/student_labels_clip5.json] [NAME@][CLIP=]analysis.jsonl ... [--ref NAME] [--out table.md]
Files may be plain or .xz; CLIP= is optional when the clip name can be read from the file.
Files given the same NAME@ are pooled into one row (e.g. rules@lecture.jsonl rules@exam.jsonl).
"""
from __future__ import annotations

import argparse
import json
import lzma
from collections import defaultdict
from pathlib import Path

import numpy as np


def open_text(path):
    return lzma.open(path, "rt") if str(path).endswith(".xz") else open(path)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def clip_of(path, header):
    src = (header or {}).get("source")
    if src and src not in ("usb", "rpi"):
        return Path(src).stem
    stem = Path(str(path).replace(".xz", "")).stem
    for m in ("_n_", "_s_", "_m_"):
        if m in stem:
            return stem.split(m)[0]
    return stem


def load_items(label_files):
    items = []
    for lf in label_files:
        for x in json.load(open(lf))["items"]:
            if x["label"] in ("focused", "distracted"):
                x = dict(x)
                x["set"] = Path(lf).stem
                items.append(x)
    n_by = defaultdict(int)
    for x in items:
        n_by[(x["clip"], x["stratum"])] += 1
    for x in items:
        x["w"] = x["stratum_size"] / n_by[(x["clip"], x["stratum"])]
    return items


def scores_for(path, clip_forced, items):
    header, frames = None, []
    with open_text(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("type") == "header":
                header = d
            elif d.get("type") == "frame":
                frames.append(d)
    clip = clip_forced or clip_of(path, header)
    ts = np.array([fr["t"] for fr in frames]) if frames else np.array([])
    out = {}
    for i, x in enumerate(items):
        if x["clip"] != clip or not len(ts):
            continue
        k = int(np.argmin(np.abs(ts - x["t"])))
        s = None
        if abs(ts[k] - x["t"]) <= 0.25:
            cands = [(iou(x["box"], q["box"]), q) for q in frames[k]["persons"]]
            cands = [c for c in cands if c[0] >= 0.3]
            if cands:
                eng = max(cands, key=lambda c: c[0])[1].get("engagement") or {}
                if eng.get("score") is not None:
                    s = float(eng["score"])
        out[i] = s
    return clip, out


def roc_auc(y, s, w):
    """Weighted Mann-Whitney AUC; ties count one half."""
    pos, neg = s[y], s[~y]
    wp, wn = w[y], w[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(neg)
    neg, wn = neg[order], wn[order]
    cw = np.concatenate([[0.0], np.cumsum(wn)])
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    below = cw[lo]
    tied = cw[hi] - cw[lo]
    return float(np.sum(wp * (below + 0.5 * tied)) / (wp.sum() * wn.sum()))


def pr_auc(y, s, w):
    """Weighted average precision (step-wise, ties broken pessimistically)."""
    if not y.any():
        return float("nan")
    order = np.lexsort((y.astype(int), -s))  # within ties, negatives first
    y, w = y[order], w[order]
    tp = np.cumsum(w * y)
    fp = np.cumsum(w * ~y)
    prec = tp / np.maximum(tp + fp, 1e-12)
    total = (w * y).sum()
    return float(np.sum(prec * (w * y)) / total)


def recall_at_spec(y, s, w, spec):
    """Recall at the lowest threshold whose (weighted) specificity is at least `spec`."""
    neg, wn = s[~y], w[~y]
    pos, wp = s[y], w[y]
    if not len(neg) or not len(pos):
        return float("nan")
    best = 0.0
    for t in np.unique(np.concatenate([s, [np.inf]])):
        sp = wn[neg < t].sum() / wn.sum()
        if sp >= spec:
            best = max(best, wp[pos >= t].sum() / wp.sum())
    return float(best)


def metrics(y, s, w, specs):
    return [roc_auc(y, s, w), pr_auc(y, s, w)] + [recall_at_spec(y, s, w, sp) for sp in specs]


def boot(y, s, w, specs, ref=None, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if not y[b].any() or y[b].all():
            continue
        m = np.array(metrics(y[b], s[b], w[b], specs))
        if ref is not None:
            m = m - np.array(metrics(y[b], ref[b], w[b], specs))
        vals.append(m)
    vals = np.array(vals)
    return np.nanpercentile(vals, 2.5, axis=0), np.nanpercentile(vals, 97.5, axis=0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", action="append", required=True)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--spec", type=float, action="append", help="specificities for recall (default 0.95, 0.89)")
    ap.add_argument("--ref", help="file name (as given) to compare against; default the first")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    specs = args.spec or [0.95, 0.89]

    items = load_items(args.labels)
    y_all = np.array([x["label"] == "distracted" for x in items])
    w_all = np.array([x["w"] for x in items])

    # NAME@[CLIP=]path pools several files (e.g. the lecture and exam runs of one decision) into one row
    groups = {}
    for f in args.files:
        name, rest = (f.split("@", 1) if "@" in f else (None, f))
        forced, path = (rest.split("=", 1) if "=" in rest and not Path(rest).exists() else (None, rest))
        name = name or Path(path).name
        _, sc = scores_for(path, forced, items)
        groups.setdefault(name, {}).update(sc)

    rows = []
    names = list(groups)
    ref_name = args.ref or names[0]
    for name in names:
        sc = groups[name]
        idx = sorted(sc)
        if not idx:
            continue
        y = y_all[idx]
        w = w_all[idx]
        miss = sum(sc[i] is None for i in idx)
        s = np.array([(-1.0 if sc[i] is None else sc[i]) for i in idx])
        ref = None
        if name != ref_name and set(groups[ref_name]) >= set(idx):
            r = groups[ref_name]
            ref = np.array([(-1.0 if r[i] is None else r[i]) for i in idx])
        for label, ww in (("as sampled", np.ones(len(y))), ("re-weighted", w)):
            m = metrics(y, s, ww, specs)
            lo, hi = boot(y, s, ww, specs, n=args.boot)
            d = dl = dh = None
            if ref is not None:
                d = np.array(m) - np.array(metrics(y, ref, ww, specs))
                dl, dh = boot(y, s, ww, specs, ref=ref, n=args.boot)
            rows.append((name, len(idx), int(y.sum()), miss, label, m, lo, hi, d, dl, dh))

    f3 = lambda v: "–" if v != v else f"{v:.3f}"  # noqa: E731
    head = ["File", "Items", "Distracted", "Not matched", "Weights", "ROC-AUC (95% CI)", "PR-AUC (95% CI)"] + \
        [f"Recall at spec. {sp:.2f} (95% CI)" for sp in specs] + [f"Diff. vs {ref_name}: ROC-AUC, PR-AUC"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, n, npos, miss, label, m, lo, hi, d, dl, dh in rows:
        cells = [name, str(n), str(npos), str(miss), label] + \
            [f"{f3(m[k])} ({f3(lo[k])}-{f3(hi[k])})" for k in range(len(m))]
        cells.append("–" if d is None else
                     f"{d[0]:+.3f} ({dl[0]:+.3f} to {dh[0]:+.3f}); {d[1]:+.3f} ({dl[1]:+.3f} to {dh[1]:+.3f})")
        lines.append("| " + " | ".join(cells) + " |")
    pos_share = y_all.mean()
    text = (f"{len(items)} focused/distracted moments from {', '.join(args.labels)}; "
            f"{int(y_all.sum())} distracted ({pos_share:.1%} as sampled). PR-AUC chance level = the distracted share "
            f"of each row.\n\n" + "\n".join(lines))
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
