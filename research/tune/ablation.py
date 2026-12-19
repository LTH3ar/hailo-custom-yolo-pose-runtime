"""Sensitivity of the calibrated rules to their hand-set values (weights, calibration window, threshold).

Replays saved INT8 skeleton files (no model is run) with the rules, changing one setting at a
time from configs/engagement.yaml, and scores every variant on all the real evidence:

  * human labels on the lecture + exam clips (student_labels_v1.json) and on the held-out
    class (student_labels_clip5.json): false alarms on focused moments, distracted moments
    caught, and the threshold-free ROC-AUC of the smoothed score (re-weighted to the clips)
  * the lecture's class distracted % after 2:30 (truth near 0) and the exam's over the clip
  * the scripted clip_4: recall and precision per second, false alarms on attentive and
    writing seconds, events missed

Variants: the default; calibration_seconds 30 / 60 / 240; each cue weight halved and raised by
half (capped at 1.0), and switched off; on_threshold 0.5 / 0.7 (off_threshold = on - 0.2).

usage:
  python research/tune/ablation.py --clips DIR --staged DIR [--model n] [--tiles auto] [--jobs 4]
      [--work ~/.cache/hcpose_ablation] [--out ablation.md]
DIR holds the skeleton files (<clip>_<model>_<tiles>.skeleton.jsonl[.xz]), e.g.
research/results/v1.1/h02_clips and research/results/v1.1/h02_staged.
"""
from __future__ import annotations

import argparse
import copy
import json
import lzma
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "staged"))
sys.path.insert(0, str(ROOT / "research" / "labels"))
import score as staged  # noqa: E402
import threshold_free as tf  # noqa: E402

CUES = ["head_turned", "face_hidden", "head_down", "body_turned", "hand_at_face"]


def variants(base):
    out = [("default", {})]
    for s in (30, 60, 240):
        out.append((f"calibration {s} s", {"calibration_seconds": s}))
    for c in CUES:
        w = base["weights"][c]
        for f in (0.5, 1.5):
            nw = round(min(1.0, w * f), 3)
            if nw != w:
                out.append((f"{c} x{f} ({w} -> {nw})", {f"weights.{c}": nw}))
        out.append((f"{c} off", {f"weights.{c}": 0.0}))
    for on in (0.5, 0.7):
        out.append((f"on threshold {on}", {"on_threshold": on, "off_threshold": round(on - 0.2, 2)}))
    return out


def apply(cfg, changes):
    cfg = copy.deepcopy(cfg)
    for k, v in changes.items():
        d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = v
    return cfg


def plain(path: Path, work: Path) -> Path:
    if path.suffix != ".xz":
        return path
    out = work / "skeletons" / path.stem
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with lzma.open(path, "rb") as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return out


def run_one(job):
    sk, yml, pos, out = job
    if Path(out).exists() and Path(out).stat().st_size > 0:
        return out
    cmd = [str(ROOT / "hcpose.sh"), "analyze", str(sk), "--engagement", str(yml), "--classifier", "none",
           "--camera-position", pos, "-o", str(out)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=ROOT)
    return out


def class_mean(path, t0=0.0):
    vals = []
    with tf.open_text(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("type") != "frame" or d["t"] < t0:
                continue
            v = (d.get("class") or {}).get("class_pct_distracted")
            if v is not None:
                vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def label_scores(label_file, files):
    items = tf.load_items([label_file])
    y = np.array([x["label"] == "distracted" for x in items])
    w = np.array([x["w"] for x in items])
    sc, st = {}, {}
    for f in files:
        _, s = tf.scores_for(f, None, items)
        sc.update(s)
        # final state, as score_labels.py
        header, frames = None, []
        with tf.open_text(f) as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("type") == "frame":
                    frames.append(d)
                elif d.get("type") == "header":
                    header = d
        clip = tf.clip_of(f, header)
        ts = np.array([fr["t"] for fr in frames])
        for i, x in enumerate(items):
            if x["clip"] != clip:
                continue
            k = int(np.argmin(np.abs(ts - x["t"])))
            state = None
            if abs(ts[k] - x["t"]) <= 0.25:
                c = [(tf.iou(x["box"], q["box"]), q) for q in frames[k]["persons"]]
                c = [q for q in c if q[0] >= 0.3]
                if c:
                    state = (max(c, key=lambda q: q[0])[1].get("engagement") or {}).get("state")
            st[i] = state == "distracted"
    idx = sorted(sc)
    yy, ww = y[idx], w[idx]
    s = np.array([-1.0 if sc[i] is None else sc[i] for i in idx])
    flag = np.array([st.get(i, False) for i in idx])
    return {"fa": int((flag & ~yy).sum()), "neg": int((~yy).sum()), "tp": int((flag & yy).sum()), "pos": int(yy.sum()),
            "auc": tf.roc_auc(yy, s, ww)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--staged", required=True)
    ap.add_argument("--model", default="n")
    ap.add_argument("--tiles", default="auto")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--work", default=str(Path.home() / ".cache" / "hcpose_ablation"))
    ap.add_argument("--out", default="ablation.md")
    ap.add_argument("--only", help="comma-separated variant numbers to run (for a quick test)")
    args = ap.parse_args()

    work = Path(args.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    m, t = args.model, args.tiles
    sk = {
        "clip_3": (Path(args.clips) / f"clip_3_{m}_{t}.skeleton.jsonl", "center"),
        "clip": (Path(args.clips) / f"clip_{m}_{t}.skeleton.jsonl", "auto"),
        "clip_5_720p": (Path(args.clips) / f"clip_5_720p_{m}_{t}.skeleton.jsonl", "center"),
        "clip_4_720p": (Path(args.staged) / f"clip_4_720p_{m}_{t}.skeleton.jsonl", "center"),
    }
    for k, (p, pos) in list(sk.items()):
        if not p.exists() and Path(str(p) + ".xz").exists():
            p = Path(str(p) + ".xz")
        sk[k] = (plain(p, work), pos)

    base = yaml.safe_load((ROOT / "configs" / "engagement.yaml").read_text())
    vs = variants(base)
    if args.only:
        keep = {int(x) for x in args.only.split(",")}
        vs = [v for i, v in enumerate(vs) if i in keep]

    jobs, plan = [], []
    for i, (name, ch) in enumerate(vs):
        d = work / f"v{i:02d}"
        d.mkdir(exist_ok=True)
        yml = d / "engagement.yaml"
        yml.write_text(yaml.safe_dump(apply(base, ch), sort_keys=False))
        outs = {}
        for clip, (p, pos) in sk.items():
            o = d / f"{clip}.jsonl"
            outs[clip] = o
            jobs.append((p, yml, pos, o))
        plan.append((name, ch, outs))
    with ProcessPoolExecutor(args.jobs) as ex:
        list(ex.map(run_one, jobs))

    events = staged.load_script(str(ROOT / "research/staged/script_clip4.csv"), ["S1", "S2"])
    rows = []
    for name, ch, o in plan:
        v1 = label_scores(str(ROOT / "research/labels/student_labels_v1.json"), [str(o["clip_3"]), str(o["clip"])])
        c5 = label_scores(str(ROOT / "research/labels/student_labels_clip5.json"), [str(o["clip_5_720p"])])
        st = staged.score(str(o["clip_4_720p"]), events, [2], "auto", 58.0, 900.0, 5.0)
        rows.append((name, v1, c5, class_mean(o["clip_3"], 150.0), class_mean(o["clip"]), st))

    pc = lambda v: "–" if v != v else f"{100 * v:.0f}%"  # noqa: E731
    lines = ["| Variant | Lecture+exam: FA / focused | caught | ROC-AUC | Held-out: FA / focused | caught | ROC-AUC | "
             "Lecture % | Exam % | clip_4 recall | precision | FA attentive | FA writing | events missed |",
             "|" + "---|" * 15]
    for name, v1, c5, lec, ex, st in rows:
        lines.append(f"| {name} | {v1['fa']} / {v1['neg']} | {v1['tp']} / {v1['pos']} | {v1['auc']:.3f} | "
                     f"{c5['fa']} / {c5['neg']} | {c5['tp']} / {c5['pos']} | {c5['auc']:.3f} | {lec:.1f} | {ex:.1f} | "
                     f"{pc(st['recall'])} | {pc(st['precision'])} | {pc(st['fa_attentive'])} | {pc(st['fa_hard'])} | "
                     f"{st['missed']} of {st['events']} |")
    text = (f"Rules on {m} with tiles {t}; one setting changed at a time from configs/engagement.yaml. "
            "ROC-AUC: smoothed score, re-weighted to the clips. Lecture % after 2:30; exam % over the whole clip "
            "(72 s, shorter than any calibration window).\n\n" + "\n".join(lines))
    print(text)
    Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
