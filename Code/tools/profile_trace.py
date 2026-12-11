#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
profile_trace.py - analyze a SPIDER2 'trace-dump.csv' produced by api::enableTraceDump().

STREAMING / bounded-memory: the dump is written iteration-by-iteration (rows for
iteration N are contiguous), so this reads the file ONCE, line by line, and never
holds the whole file in memory. It works on multi-GB dumps that would OOM a naive
loader.

Memory model:
  * Sections 1/2/3/6 (event-type split, per-kernel stats, per-PE utilization,
    across-iteration trends) use running accumulators -> O(#actors + #PEs + #iters).
  * Sections 4/5 (idle-gap + concurrency) need per-iteration timelines, so ONE
    iteration's events are held at a time, then released. Use --low-memory to skip
    these two sections and stay O(#actors) regardless of how large a single
    iteration is.

Input CSV columns (one row per trace event):
    iteration,pe,type,name,task_ix,start_ns,end_ns,duration_ns

Event types:
    TRACE_TASK     -> actor (user kernel) execution            [the application compute]
    TRACE_MEMORY   -> per-actor buffer alloc (pre) / free (post)   } Spider
    TRACE_SYNC     -> post-actor job-stamp signalling + param send } runtime
    TRACE_SCHEDULE -> scheduling/dispatch (GRT only)               } overhead
    TRACE_TRANSFO  -> dynamic-parameter wait/apply (GRT only)      }

Timestamps are nanoseconds measured *from the start of each iteration*.

Usage:
    python3 profile_trace.py trace-dump.csv [--warmup 1] [--top 20] [--unit auto]
                                            [--decimals 3] [--low-memory] [--json out.json]
                                            [--scenario scenario.xml]
"""

import argparse
import csv
import gzip
import heapq
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

SPIDER_TYPES = ("TRACE_SCHEDULE", "TRACE_TRANSFO", "TRACE_PARAM", "TRACE_MEMORY", "TRACE_SYNC")
SPIDER_SET = frozenset(SPIDER_TYPES)
TASK_TYPE = "TRACE_TASK"
ALL_TYPES = (TASK_TYPE,) + SPIDER_TYPES


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def kernel_key(name):
    """Collapse a scheduled task name to its actor identity by stripping trailing
    ':<int>' firing indices, e.g. 'topgraph:0:conv:3' -> 'topgraph:0:conv'."""
    parts = name.split(":")
    while len(parts) > 1 and parts[-1].isdigit():
        parts.pop()
    return ":".join(parts) if parts else name


def short_name(key):
    """Readable label: drop the leading '<topgraph>:<firing>' prefix but keep
    'init::'/'end::' markers and sub-graph path so distinct actors stay distinct."""
    key = kernel_key(key)
    parts = key.split(":")
    tail = parts[2:] if len(parts) > 2 else parts
    s = ":".join(tail).strip(":")
    return s if s else key


class Acc:
    """Welford online accumulator: count/total/mean/std/min/max in O(1) memory."""
    __slots__ = ("n", "total", "mean", "M2", "mn", "mx")

    def __init__(self):
        self.n = 0
        self.total = 0
        self.mean = 0.0
        self.M2 = 0.0
        self.mn = None
        self.mx = None

    def add(self, x):
        self.n += 1
        self.total += x
        d = x - self.mean
        self.mean += d / self.n
        self.M2 += d * (x - self.mean)
        if self.mn is None or x < self.mn:
            self.mn = x
        if self.mx is None or x > self.mx:
            self.mx = x

    @property
    def std(self):
        return math.sqrt(self.M2 / self.n) if self.n else 0.0


def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


class Fmt:
    DIV = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}

    def __init__(self, unit, decimals=3):
        # unit == "auto" -> pick a unit PER VALUE so a 15us schedule and a 28s
        # makespan are both legible; a fixed unit applies one scale to all values.
        self.fixed = None if unit == "auto" else unit
        self.decimals = decimals

    def _unit_for(self, ax):
        return ("ns" if ax < 1e3 else "us" if ax < 1e6 else "ms" if ax < 1e9 else "s")

    def __call__(self, x):
        unit = self.fixed if self.fixed is not None else self._unit_for(abs(x))
        if unit == "ns":
            return "%s ns" % format(int(round(x)), ",")
        return "%s %s" % (format(x / self.DIV[unit], ",.%df" % self.decimals), unit)


def pct(part, whole):
    return (100.0 * part / whole) if whole else 0.0


def bar(fraction, width=24):
    fraction = max(0.0, min(1.0, fraction))
    full = int(round(fraction * width))
    return "#" * full + "." * (width - full)


def describe(vals):
    """Std stats for a plain list (used only on small per-iteration scalar lists)."""
    n = len(vals)
    if n == 0:
        return dict(n=0, total=0, mean=0.0, std=0.0, mn=0, mx=0)
    total = sum(vals)
    mean = total / n
    var = sum((v - mean) ** 2 for v in vals) / n if n > 1 else 0.0
    return dict(n=n, total=total, mean=mean, std=math.sqrt(var), mn=min(vals), mx=max(vals))


# --------------------------------------------------------------------------- #
# Per-iteration finalization (timeline analyses: gaps + concurrency)
# --------------------------------------------------------------------------- #
def finalize_timeline(it, wmin, wmax, events, gap_heap, conc_time, top, exposed_box):
    """events: list of (pe, type, start, end, name). Updates gap_heap (bounded),
    conc_time (accumulated), and exposed_box[0] (accumulated exposed-Spider ns)."""
    # --- idle gaps per PE ---
    by_pe = defaultdict(list)
    for (pe, _t, s, e, nm) in events:
        by_pe[pe].append((s, e, nm))
    for pe, evs in by_pe.items():
        merged = merge_intervals([(s, e) for (s, e, _n) in evs])
        start_name = {}
        for (s, e, nm) in sorted(evs):
            start_name.setdefault(s, nm)
        gaps = []
        if merged:
            if merged[0][0] > wmin:
                gaps.append((wmin, merged[0][0], merged[0][0]))
            for i in range(len(merged) - 1):
                g0, g1 = merged[i][1], merged[i + 1][0]
                if g1 > g0:
                    gaps.append((g0, g1, g1))
        for (g0, g1, at) in gaps:
            gd = g1 - g0
            nm = start_name.get(at, "?")
            item = (gd, it, pe, g0, nm)
            if len(gap_heap) < top:
                heapq.heappush(gap_heap, item)
            elif gd > gap_heap[0][0]:
                heapq.heapreplace(gap_heap, item)
    # --- combined sweep: TASK concurrency + "exposed" Spider time ---
    # exposed = wall time during which Spider runtime work is active but NO actor
    # (TASK) is running on any core. That is the runtime cost which cannot hide
    # behind compute and therefore lands on the makespan critical path. On a
    # single core (task/spider can never overlap) it equals the full Spider sum.
    pts = []
    for (pe, t, s, e, nm) in events:
        if t == TASK_TYPE:
            pts.append((s, 0, 1)); pts.append((e, 0, -1))   # cat 0 = task
        elif t in SPIDER_SET:
            pts.append((s, 1, 1)); pts.append((e, 1, -1))   # cat 1 = spider
    if pts:
        pts.sort()
        task_cur = spider_cur = 0
        prev = pts[0][0]
        for (tt, cat, d) in pts:
            if tt > prev:
                width = tt - prev
                conc_time[task_cur] += width
                if spider_cur > 0 and task_cur == 0:
                    exposed_box[0] += width
            if cat == 0:
                task_cur += d
            else:
                spider_cur += d
            prev = tt


# --------------------------------------------------------------------------- #
# Streaming pass
# --------------------------------------------------------------------------- #
def stream(path, warmup, top, hold_events, progress=True):
    f = gzip.open(path, "rt", newline="") if path.endswith(".gz") else open(path, newline="")
    reader = csv.reader(f)
    header = next(reader, None)
    if not header:
        sys.exit("ERROR: empty file")
    idx = {name: i for i, name in enumerate(header)}
    need = ("iteration", "pe", "type", "name", "start_ns", "end_ns")
    for c in need:
        if c not in idx:
            sys.exit("ERROR: CSV missing column '%s' (have: %s)" % (c, ",".join(header)))
    i_it, i_pe, i_ty, i_nm = idx["iteration"], idx["pe"], idx["type"], idx["name"]
    i_s, i_e = idx["start_ns"], idx["end_ns"]

    # global accumulators
    iter_summaries = []                  # one small dict per iteration
    kernels = defaultdict(Acc)           # kernel_key -> Acc (steady only)
    conc_time = defaultdict(float)       # concurrency level -> accumulated ns (steady)
    exposed_box = [0.0]                  # accumulated exposed-Spider ns (steady, single cell)
    gap_heap = []                        # bounded min-heap of largest gaps (steady)
    pes = set()
    n_steady = 0
    n_rows = 0

    # current-iteration state
    cur_it = None
    cw_min = cw_max = None
    ctype = None
    cocc = None
    cpe_type = None
    cuser = 0
    cevents = None

    def finalize(it):
        nonlocal n_steady
        wall = (cw_max - cw_min) if (cw_min is not None and cw_max is not None and cw_max >= cw_min) else 0
        spider = sum(ctype.get(t, 0) for t in SPIDER_TYPES)
        iter_summaries.append(dict(it=it, wall=wall, user=cuser, spider=spider,
                                   type_total=dict(ctype),
                                   occ=dict(cocc), pe_type={p: dict(d) for p, d in cpe_type.items()}))
        if it >= warmup:
            n_steady += 1
            if hold_events and cevents:
                finalize_timeline(it, cw_min, cw_max, cevents, gap_heap, conc_time, top, exposed_box)

    for row in reader:
        if not row or len(row) <= i_e:
            continue
        try:
            it = int(row[i_it]); pe = int(row[i_pe])
            ty = row[i_ty]; nm = row[i_nm]
            s = int(row[i_s]); e = int(row[i_e])
        except (ValueError, IndexError):
            continue
        dur = e - s
        n_rows += 1
        if progress and (n_rows % 5_000_000 == 0):
            sys.stderr.write("  ...%d M rows\n" % (n_rows // 1_000_000))
            sys.stderr.flush()

        if it != cur_it:
            if cur_it is not None:
                finalize(cur_it)
            cur_it = it
            cw_min = s; cw_max = e
            ctype = defaultdict(int)
            cocc = defaultdict(int)
            cpe_type = defaultdict(lambda: defaultdict(int))
            cuser = 0
            cevents = [] if hold_events else None
        # accumulate current iteration
        if s < cw_min:
            cw_min = s
        if e > cw_max:
            cw_max = e
        ctype[ty] += dur
        cocc[pe] += dur                  # exact: a PE executes sequentially
        cpe_type[pe][ty] += dur
        pes.add(pe)
        steady = it >= warmup
        if ty == TASK_TYPE:
            cuser += dur
            if steady:
                kernels[kernel_key(nm)].add(dur)
        if hold_events and steady:
            cevents.append((pe, ty, s, e, nm))

    if cur_it is not None:
        finalize(cur_it)
    f.close()

    return dict(iter_summaries=iter_summaries, kernels=kernels, conc_time=conc_time,
                exposed_spider_ns=exposed_box[0],
                gap_heap=gap_heap, pes=sorted(pes), n_steady=n_steady, n_rows=n_rows)


# --------------------------------------------------------------------------- #
# Scenario update  (ported from gantt_report.py / profile_trace_original.py)
# --------------------------------------------------------------------------- #
def trace_key_to_vertex(key):
    """Convert a kernel_key (firing-stripped trace name) to a PREESM scenario
    vertex path.

    Trace names have the form  app:firing:ACTOR:firing[:SUB:firing...]
    Scenario names expect      APP/ACTOR[/SUB]

    Example:
        r101_inet:0:CONV2D_0:3:conv2d_bias  ->  R101_INET/CONV2D_0/conv2d_bias
    """
    parts = key.split(":")
    # Even-indexed parts are names; odd-indexed parts are firing numbers.
    name_parts = [parts[i] for i in range(0, len(parts), 2)]
    if not name_parts:
        return None
    name_parts[0] = name_parts[0].upper()
    return "/".join(name_parts)


def aggregate_trace_by_vertex(kernels):
    """Map {kernel_key: Acc} to {vertex_name: stats_dict}.

    Multiple kernel_keys that resolve to the same scenario vertex (e.g. different
    firing-index strips of the same actor) are merged. Reads the streaming Acc
    accumulators (total/n/max) rather than raw duration lists.
    """
    merged = defaultdict(lambda: {"total": 0, "count": 0, "max": 0})
    for key, a in kernels.items():
        vname = trace_key_to_vertex(key)
        if not vname:
            continue
        m = merged[vname]
        m["total"] += a.total
        m["count"] += a.n
        if a.mx is not None and a.mx > m["max"]:
            m["max"] = a.mx
    result = {}
    for vname, m in merged.items():
        if m["count"] == 0:
            continue
        result[vname] = dict(
            avg=int(m["total"] / m["count"]),
            max=m["max"],
            total=m["total"],
            count=m["count"],
        )
    return result


def _build_lookup_with_parent_fallback(vertex_times, scenario_vertices):
    """If a Gantt sub-actor (e.g. CONV2D_0/conv2d_bias) has no direct scenario
    entry, aggregate its time into the parent vertex (CONV2D_0) when that parent
    IS in the scenario but has no direct trace data."""
    lookup = dict(vertex_times)
    unmatched = set(vertex_times.keys()) - scenario_vertices
    parent_agg = defaultdict(lambda: {"durations": [], "children": []})
    for vname in unmatched:
        parts = vname.rsplit("/", 1)
        if len(parts) == 2:
            parent = parts[0]
            if parent in scenario_vertices and parent not in vertex_times:
                vt = vertex_times[vname]
                parent_agg[parent]["durations"].extend([vt["avg"]] * vt["count"])
                parent_agg[parent]["children"].append(vname)
    for parent, data in parent_agg.items():
        durs = data["durations"]
        lookup[parent] = dict(
            avg=int(sum(durs) / len(durs)),
            max=max(durs),
            total=sum(durs),
            count=len(durs),
            from_children=data["children"],
        )
    return lookup


def update_scenario(scenario_path, vertex_times, output_path=None):
    """Update <timing> elements in a PREESM scenario XML with measured trace
    averages.  Writes a new file with '_updated' appended to the base name.

    Matching is case-insensitive: the trace may produce e.g. R101_IMGNET_STATIC
    while the scenario uses R101_ImgNet_STATIC — both normalise to the same
    lowercase key so they still match.
    """
    tree = ET.parse(scenario_path)
    root = tree.getroot()

    # Build case-insensitive index: lower(vertexname) -> (original_name, element)
    scenario_index = {}
    for timing in root.iter("timing"):
        vname = timing.get("vertexname", "")
        scenario_index[vname.lower()] = (vname, timing)

    scenario_vertices_lower = set(scenario_index.keys())
    vertex_times_lower = {k.lower(): v for k, v in vertex_times.items()}

    lookup = _build_lookup_with_parent_fallback(vertex_times_lower, scenario_vertices_lower)

    updated = 0
    unchanged = []
    for lower_key, (orig_name, timing) in scenario_index.items():
        if timing.get("timingtype") != "EXECUTION_TIME":
            continue
        if lower_key in lookup:
            vt = lookup[lower_key]
            old_time = timing.get("time")
            timing.set("time", str(vt["avg"]))
            updated += 1
            source = ""
            if "from_children" in vt:
                source = "  [aggregated from: %s]" % ", ".join(
                    c.rsplit("/", 1)[-1] for c in vt["from_children"])
            print("    %s: %s -> %d  (%d firing(s), max=%d)%s"
                  % (orig_name, old_time, vt["avg"], vt["count"], vt["max"], source))
        else:
            unchanged.append(orig_name)

    resolved = {c for vt in lookup.values()
                for c in vt.get("from_children", [])}
    truly_unmatched = set(vertex_times_lower.keys()) - scenario_vertices_lower - resolved
    if truly_unmatched:
        print("\n  Trace vertices with no scenario match (%d):" % len(truly_unmatched))
        for v in sorted(truly_unmatched):
            print("    - %s" % v)
    if unchanged:
        print("\n  Scenario vertices unchanged (no trace data): %d" % len(unchanged))

    if output_path is None:
        base, ext = os.path.splitext(scenario_path)
        output_path = base + "_updated" + ext
    ET.indent(tree, space="    ")
    tree.write(output_path, encoding="UTF-8", xml_declaration=True)
    print("\n  Updated scenario written to: %s" % output_path)
    print("  Total timings updated: %d" % updated)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Analyze a (possibly multi-GB) SPIDER2 trace-dump.csv")
    ap.add_argument("csv", help="path to trace-dump.csv")
    ap.add_argument("--warmup", type=int, default=1, help="leading iterations to exclude from steady stats (default 1)")
    ap.add_argument("--top", type=int, default=20, help="rows in ranked tables (default 20)")
    ap.add_argument("--unit", choices=["auto", "ns", "us", "ms", "s"], default="auto", help="time unit (default auto, per-value)")
    ap.add_argument("--decimals", type=int, default=3, help="decimal places for time values (default 3)")
    ap.add_argument("--low-memory", action="store_true",
                    help="skip idle-gap + concurrency sections; never hold a whole iteration in RAM")
    ap.add_argument("--json", metavar="FILE", help="also write machine-readable summary JSON")
    ap.add_argument("--scenario", metavar="FILE",
                    help="PREESM scenario XML to update with measured TASK execution times")
    args = ap.parse_args()

    sys.stderr.write("Streaming %s ...\n" % args.csv)
    R = stream(args.csv, args.warmup, args.top, hold_events=not args.low_memory)
    summaries = R["iter_summaries"]
    if not summaries:
        sys.exit("ERROR: no usable rows parsed.")
    pes = R["pes"]
    kernels = R["kernels"]
    n_iters = len(summaries)
    all_ids = [s["it"] for s in summaries]

    steady = [s for s in summaries if s["it"] >= args.warmup]
    warm_note = ""
    if not steady:
        sys.exit("ERROR: every iteration (<= %d) was treated as warm-up. Re-run with --warmup 0." % max(all_ids))

    fmt = Fmt(args.unit, args.decimals)
    n_pes = len(pes)

    def smean(key):
        return sum(s[key] for s in steady) / len(steady)

    print("=" * 78)
    print("SPIDER2 TRACE PROFILE  —  %s" % args.csv)
    print("=" * 78)
    print("iterations: %d   |   PEs seen: %d   |   events: %d   |   steady iters: %d%s   %s"
          % (n_iters, n_pes, R["n_rows"], len(steady), warm_note,
             "[low-memory: gap/concurrency skipped]" if args.low_memory else ""))
    print("NOTE: 'wall' = makespan span (incl. Spider phases); 'TASK sum' = summed actor")
    print("      time across cores (can exceed wall). Detail pools STEADY iterations.")

    # ---- 1) event-type split ----
    print("\n" + "-" * 78)
    print("1) EVENT-TYPE TIME SPLIT  (mean per steady iteration)")
    print("-" * 78)
    type_mean = {}
    for t in ALL_TYPES:
        type_mean[t] = sum(s["type_total"].get(t, 0) for s in steady) / len(steady)
    grand = sum(type_mean.values())
    mean_wall = smean("wall")
    mean_user = type_mean[TASK_TYPE]
    mean_spider = sum(type_mean[t] for t in SPIDER_TYPES)
    # exposed Spider time: runtime work with no actor overlapping (critical-path
    # overhead). Needs the per-iteration timeline, so unavailable in low-memory.
    mean_exposed = (R["exposed_spider_ns"] / len(steady)) if not args.low_memory else None
    print("  %-16s %18s  %7s  %s" % ("event type", "sum/iter", "% busy", "share"))
    for t in ALL_TYPES:
        v = type_mean[t]
        if v == 0 and t == "TRACE_PARAM":
            continue
        print("  %-16s %18s  %6.1f%%  %s" % (t.replace("TRACE_", ""), fmt(v), pct(v, grand), bar(pct(v, grand) / 100)))
    print("  " + "-" * 60)
    print("  %-16s %18s" % ("wall (makespan)", fmt(mean_wall)))
    print("  %-16s %18s   (summed actor compute = TASK)" % ("TASK sum", fmt(mean_user)))
    print("  %-16s %18s   (MEMORY+SYNC+SCHEDULE+TRANSFO, summed over cores)" % ("Spider sum", fmt(mean_spider)))
    if mean_exposed is not None:
        print("  %-16s %18s   (runtime active with NO actor in parallel -> on critical path)"
              % ("Spider exposed", fmt(mean_exposed)))
        print("  overhead vs wall-clock : %6.1f%%   (Spider exposed / wall)" % pct(mean_exposed, mean_wall))
    else:
        print("  overhead vs wall-clock : %6.1f%%   (raw Spider sum / wall; run without --low-memory for exposed)"
              % pct(mean_spider, mean_wall))
    print("  overhead vs actor time : %6.1f%%   (Spider sum / TASK sum; >100%% means runtime dwarfs tiny kernels)"
          % pct(mean_spider, mean_user))
    print("  speedup (TASKsum/wall) : %6.2fx of %d PEs  ->  parallel efficiency %5.1f%%"
          % (mean_user / mean_wall if mean_wall else 0, n_pes, pct(mean_user / mean_wall if mean_wall else 0, n_pes)))

    # ---- 2) per-kernel ----
    print("\n" + "-" * 78)
    print("2) PER-KERNEL-TYPE AGGREGATION  (TASK events pooled over steady iters)")
    print("-" * 78)
    ktot = sum(a.total for a in kernels.values())
    ranked = sorted(kernels.items(), key=lambda kv: kv[1].total, reverse=True)
    print("  %-28s %7s %14s %6s %12s %12s %12s"
          % ("kernel", "count", "total", "%task", "mean", "std", "max"))
    for key, a in ranked[:args.top]:
        print("  %-28s %7d %14s %5.1f%% %12s %12s %12s"
              % (short_name(key)[:28], a.n, fmt(a.total), pct(a.total, ktot),
                 fmt(a.mean), fmt(a.std), fmt(a.mx)))
    if len(ranked) > args.top:
        rest = ranked[args.top:]
        rtot = sum(a.total for _, a in rest)
        rn = sum(a.n for _, a in rest)
        print("  %-28s %7d %14s %5.1f%%" % ("... (%d more kernels)" % len(rest), rn, fmt(rtot), pct(rtot, ktot)))
    print("  -> top kernel by total time is the prime optimization target; high std/mean = jittery.")

    # ---- 3) per-PE utilization ----
    print("\n" + "-" * 78)
    print("3) PER-PE UTILIZATION  (occupied vs idle, mean per steady iteration)")
    print("-" * 78)
    pe_occ = {pe: sum(s["occ"].get(pe, 0) for s in steady) / len(steady) for pe in pes}
    pe_typ = {pe: {t: sum(s["pe_type"].get(pe, {}).get(t, 0) for s in steady) / len(steady) for t in ALL_TYPES}
              for pe in pes}
    print("  %-6s %14s %7s   %s" % ("PE", "occupied", "util%", "util bar  (T=task M=mem Y=sync S=sched X=transfo)"))
    for pe in pes:
        occ = pe_occ[pe]
        util = pct(occ, mean_wall)
        comp = []
        for t, lab in ((TASK_TYPE, "T"), ("TRACE_MEMORY", "M"), ("TRACE_SYNC", "Y"),
                       ("TRACE_SCHEDULE", "S"), ("TRACE_TRANSFO", "X")):
            v = pe_typ[pe][t]
            if v:
                comp.append("%s=%.0f%%" % (lab, pct(v, mean_wall)))
        print("  %-6d %14s %6.1f%%  %s  %s" % (pe, fmt(occ), util, bar(util / 100), " ".join(comp)))
    occs = [pe_occ[pe] for pe in pes]
    busiest = None
    imbalance = 0.0
    if occs and max(occs) > 0:
        imbalance = pct(max(occs) - min(occs), max(occs))
        busiest = max(pes, key=lambda pe: pe_occ[pe])
        print("  load imbalance (max-min)/max = %5.1f%%   |  busiest PE = #%d  <- mapping bottleneck"
              % (imbalance, busiest))

    # ---- 4) idle-gap / bottleneck ----
    print("\n" + "-" * 78)
    print("4) IDLE-GAP / BOTTLENECK ANALYSIS  (largest stalls across steady iters)")
    print("-" * 78)
    if args.low_memory:
        print("  (skipped in --low-memory mode)")
        all_gaps = []
    else:
        print("  per-PE idle (mean per iter, within makespan window):")
        for pe in pes:
            idle = max(0, mean_wall - pe_occ[pe])
            print("    PE #%-3d  idle %14s  (%5.1f%% of wall)" % (pe, fmt(idle), pct(idle, mean_wall)))
        all_gaps = sorted(R["gap_heap"], reverse=True)
        print("  largest idle gaps (core starved, then resumed with):")
        print("    %12s %4s %4s %14s -> next activity" % ("idle", "it", "pe", "at"))
        for (gd, it, pe, g0, nm) in all_gaps[:args.top]:
            print("    %12s  %3d  %3d  %14s -> %s" % (fmt(gd), it, pe, fmt(g0), short_name(nm)))
        if not all_gaps:
            print("    (none)")

    # ---- 5) concurrency ----
    print("\n" + "-" * 78)
    print("5) CONCURRENCY PROFILE  (how many cores run actors simultaneously)")
    print("-" * 78)
    if args.low_memory:
        print("  (skipped in --low-memory mode)")
    else:
        conc_mean = {lvl: t / len(steady) for lvl, t in R["conc_time"].items()}
        total_conc = sum(conc_mean.values())
        print("  %-12s %16s  %7s  %s" % ("cores busy", "time/iter", "% wall", "share"))
        for lvl in sorted(conc_mean):
            v = conc_mean[lvl]
            label = "0 (idle)" if lvl == 0 else "%d core%s" % (lvl, "" if lvl == 1 else "s")
            print("  %-12s %16s  %6.1f%%  %s" % (label, fmt(v), pct(v, total_conc), bar(pct(v, total_conc) / 100)))
        avg_par = (sum(lvl * t for lvl, t in conc_mean.items()) / total_conc) if total_conc else 0
        print("  average concurrency (time-weighted incl. idle) = %.2f / %d" % (avg_par, n_pes))

    # ---- 6) trends ----
    print("\n" + "-" * 78)
    print("6) ACROSS-ITERATION TRENDS")
    print("-" * 78)
    print("    %4s %14s %14s %14s %8s" % ("it", "wall", "TASK sum", "Spider", "ovhd%"))
    show = summaries if n_iters <= 24 else (summaries[:8] + [None] + summaries[-8:])
    for s in show:
        if s is None:
            print("     ...")
            continue
        print("    %4d %14s %14s %14s %7.1f%%"
              % (s["it"], fmt(s["wall"]), fmt(s["user"]), fmt(s["spider"]), pct(s["spider"], s["wall"])))
    ws = describe([s["wall"] for s in steady])
    print("  steady wall: mean %s  std %s  (cv %4.1f%%)  min %s  max %s"
          % (fmt(ws["mean"]), fmt(ws["std"]), pct(ws["std"], ws["mean"]), fmt(ws["mn"]), fmt(ws["mx"])))
    if all_ids and all_ids[0] < args.warmup:
        cold = summaries[0]["wall"]
        print("  cold/warm: iter %d wall = %s  vs steady mean %s  ->  %.2fx warmup cost"
              % (all_ids[0], fmt(cold), fmt(ws["mean"]), (cold / ws["mean"]) if ws["mean"] else 0))
    if len(steady) >= 3:
        xs = [s["it"] for s in steady]
        ys = [s["wall"] for s in steady]
        n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
        denom = sum((x - mx) ** 2 for x in xs)
        slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom) if denom else 0
        direction = "rising" if slope > 0 else "falling" if slope < 0 else "flat"
        print("  drift: wall %s by ~%s per iteration%s"
              % (direction, fmt(abs(slope)), "  <- possible leak/fragmentation/throttling" if slope > 0 else ""))

    # ---- bottleneck summary ----
    print("\n" + "=" * 78)
    print("BOTTLENECK SUMMARY")
    print("=" * 78)
    if ranked:
        k0, a0 = ranked[0]
        print("  * hottest kernel : %s  (%.1f%% of actor time, %d firings/steady)"
              % (short_name(k0), pct(a0.total, ktot), a0.n))
    if busiest is not None:
        print("  * busiest core   : PE #%d  (%.1f%% utilized; imbalance %.1f%%)"
              % (busiest, pct(pe_occ[busiest], mean_wall), imbalance))
    if mean_exposed is not None:
        print("  * runtime overhead: %.1f%% of wall exposed (Spider with no actor in parallel)  |  raw Spider sum %.1f%% of wall"
              % (pct(mean_exposed, mean_wall), pct(mean_spider, mean_wall)))
    else:
        print("  * runtime overhead: %.1f%% of wall (raw Spider sum; exposed metric needs full-memory mode)"
              % pct(mean_spider, mean_wall))
    if not args.low_memory and all_gaps:
        gd, it, pe, g0, nm = all_gaps[0]
        print("  * worst stall    : %s idle on PE #%d (iter %d) before %s" % (fmt(gd), pe, it, short_name(nm)))

    # ---- JSON ----
    if args.json:
        out = dict(
            file=args.csv, iterations=n_iters, pes=n_pes, events=R["n_rows"], steady_iters=len(steady),
            event_type_mean_ns={t: type_mean[t] for t in ALL_TYPES},
            wall_mean_ns=mean_wall, task_sum_mean_ns=mean_user, spider_sum_mean_ns=mean_spider,
            # overhead_vs_wall_pct now = exposed Spider (critical-path) / wall.
            # spider_sum_vs_wall_pct keeps the old raw summed-over-cores ratio.
            overhead_vs_wall_pct=pct(mean_exposed if mean_exposed is not None else mean_spider, mean_wall),
            overhead_vs_actor_pct=pct(mean_spider, mean_user),
            spider_exposed_mean_ns=mean_exposed,
            spider_sum_vs_wall_pct=pct(mean_spider, mean_wall),
            # concurrency histogram: level -> mean ns/iter at that many busy cores.
            # Empty in --low-memory mode (sweep skipped); downstream tooling then
            # falls back to task_sum/wall, which is the same time-weighted average.
            concurrency_mean_ns={str(lvl): t / len(steady) for lvl, t in R["conc_time"].items()},
            per_kernel=[dict(kernel=short_name(k), full=k, count=a.n, total_ns=a.total, mean_ns=a.mean,
                             std_ns=a.std, min_ns=a.mn, max_ns=a.mx, pct_task=pct(a.total, ktot))
                        for k, a in ranked],
            per_pe=[dict(pe=pe, occupied_mean_ns=pe_occ[pe], util_pct=pct(pe_occ[pe], mean_wall),
                         by_type={t: pe_typ[pe][t] for t in ALL_TYPES}) for pe in pes],
            per_iteration=[dict(it=s["it"], wall_ns=s["wall"], task_sum_ns=s["user"], spider_ns=s["spider"])
                           for s in summaries],
            largest_gaps=([dict(idle_ns=gd, iteration=it, pe=pe, at_ns=g0, next=short_name(nm))
                           for (gd, it, pe, g0, nm) in sorted(R["gap_heap"], reverse=True)[:args.top]]
                          if not args.low_memory else []),
        )
        with open(args.json, "w") as jf:
            json.dump(out, jf, indent=2)
        print("\n[wrote JSON summary -> %s]" % args.json)

    # ---- scenario update ----
    if args.scenario:
        print("\n" + "-" * 78)
        print("SCENARIO UPDATE  —  %s" % args.scenario)
        print("-" * 78)
        vertex_times = aggregate_trace_by_vertex(kernels)
        print("  Mapped %d unique vertices from trace." % len(vertex_times))
        update_scenario(args.scenario, vertex_times)


if __name__ == "__main__":
    main()
