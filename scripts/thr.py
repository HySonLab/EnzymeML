#!/usr/bin/env python3
"""Throughput reader for enzymeforge_v2 training logs, restart-aware.

Rate is measured over the TRAILING segment only: everything after the most
recent `resumed from epoch` / `training epochs` line. Measuring first-to-last
across a log that spans a walltime gap averages the idle time into the rate
and reports a number several times too slow.

Usage:  python thr.py ~/cofdelta_logs/*.log
"""
import re, sys, datetime

STEP = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO\s+enzymeforge_v2\.train: step=(\d+)")
SEG  = re.compile(r"INFO\s+__main__: row (\S+): (?:resumed from epoch (\d+)|training epochs )")
TOT  = re.compile(r"total_optim_steps=(\d+)")


def read(path):
    seg_start, row, tot = 0, None, None
    pts = []
    for i, line in enumerate(open(path, errors="ignore")):
        m = TOT.search(line)
        if m:
            tot = int(m.group(1))
        m = SEG.search(line)
        if m:
            seg_start, row = i, m.group(1)
            pts = []                       # drop everything before this segment
        m = STEP.match(line)
        if m:
            pts.append((datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"),
                        int(m.group(2))))
    return row, tot, pts


def report(path):
    name = path.split("/")[-1]
    row, tot, pts = read(path)
    if tot is None or len(pts) < 2:
        print(f"{name}: NOT ENOUGH DATA IN CURRENT SEGMENT tot={tot} step_lines={len(pts)}")
        return
    (t0, s0), (t1, s1) = pts[0], pts[-1]
    dt, ds = (t1 - t0).total_seconds(), s1 - s0
    if ds <= 0 or dt <= 0:
        print(f"{name}: NO PROGRESS IN CURRENT SEGMENT (ds={ds} dt={dt:.0f}s)")
        return
    sps = dt / ds
    left = tot - s1
    print(f"{name}: row={row} step {s1}/{tot} | {ds} steps in {dt:.0f}s = {sps:.2f} s/step "
          f"| this run {left*sps/3600:.1f} h left of {tot*sps/3600:.1f} h "
          f"| 6 runs {6*tot*sps/3600:.0f} h compute")


for p in sys.argv[1:]:
    report(p)
