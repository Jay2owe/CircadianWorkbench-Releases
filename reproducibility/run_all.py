"""Rerun every comparison in README.md with the installed Circadian Workbench and the pinned references.

    python run_all.py                       # everything this folder can rerun
    python run_all.py --skip-fft-nlls       # keep the FFT-NLLS refits as stored; rerun the rest
    python run_all.py --real-traces PATH    # also refit the lab's unpublished real recordings (or set CW_REAL_TRACES)
    python run_all.py --workers 4

Reads data/, writes one CSV per comparison to results/ and one figure (PNG + SVG) per comparison to figures/,
and prints one PASS/DIFF line per comparison: PASS means the rerun reproduced the number in README.md.
Without the real recordings, the real-trace rows in results/ are kept as stored and checked as they are.
The R references (zeitgebr, MetaCycle, CircaCompare, nparACT, rain, WaveletComp) run reference_libraries.R through
Rscript (on PATH or in RSCRIPT); without R those rows keep their stored values. The eJTK program needs Python 2.7, so
its outputs are stored in data/ (as BioDare2's are).
"""
from __future__ import annotations

import os
import platform

# Identical floating-point results on every machine: one BLAS thread per worker, and on x86-64 the AVX2 code paths
# the reference results were computed with (AVX-512 kernels change the last bits of some FFT-NLLS fits).
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"
if platform.machine().lower() in ("amd64", "x86_64"):
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
    os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL")
os.environ["MPLBACKEND"] = "Agg"

import argparse
import re
import math
import shutil
import subprocess
import sys
import tempfile
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib import metadata as _lib_metadata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA, RESULTS, FIGURES = HERE / "data", HERE / "results", HERE / "figures"
#: The lab's unpublished real recordings are not in this folder. Their stored results in results/ are checked as they
#: are; refitting them needs the recordings: --real-traces PATH or the CW_REAL_TRACES environment variable.
REAL: Path | None = None
HAVE_REAL = False
LINES: list[str] = []
POINTS_PER_TRACE = 10  #: detrend figure: a fixed seeded sample of values per trace

#: The BioDare2-compatible preset, as listed in Circadian Workbench's tests/test_biodare_compatible_preset.py.
#: The stored BioDare2 period jobs were run on already-detrended inputs, so period_detrend is "none" here.
#: Every preset call below takes its settings from this one dict.
PRESET = {"period_detrend": "none", "period_detrend_end_points": "biodare", "nlls_biodare_long_components": "biodare",
          "lomb_period_rule": "biodare2", "chi_square_period_rule": "biodare2", "mesa_order_rule": "biodare2",
          "lomb_average_peaks": "biodare", "mfourfit_period_rule": "biodare2"}


def pinned_version() -> str:
    """The Circadian Workbench version requirements.txt pins (the one place the version is set)."""
    for line in (HERE / "requirements.txt").read_text().splitlines():
        if line.lower().replace("_", "-").startswith("circadian-workbench=="):
            return line.split("==", 1)[1].strip()
    return "?"


# ---------------------------------------------------------------------------------------------------- helpers

def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=True)


def real(name: str) -> Path | None:
    """A file among the unpublished real recordings, when their folder was given."""
    return REAL / name if HAVE_REAL else None


def series(*paths: Path | None, key: str) -> dict[str, tuple[np.ndarray, ...]]:
    frames = [read(p) for p in paths if p is not None and p.exists()]
    df = pd.concat(frames, ignore_index=True)
    cols = [c for c in df.columns if c != key]
    return {k: tuple(g[c].to_numpy(float) for c in cols) for k, g in df.groupby(key, sort=True)}


def save(df: pd.DataFrame, name: str, keep_real: bool) -> pd.DataFrame:
    """Write results/<name>; when real traces are absent, keep the stored real rows."""
    path = RESULTS / name
    if keep_real and not HAVE_REAL and path.exists():
        stored = read(path)
        df = pd.concat([stored[stored["set"] == "real"], df], ignore_index=True)
    df = df.sort_values([c for c in ("set", "trace", "series", "method", "fit", "mode", "kind", "component", "hours")
                            if c in df.columns], kind="stable")
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    return df


def report(name: str, measured: str, expected: str) -> None:
    line = f"{'PASS' if measured == expected else 'DIFF'}  {name}: {measured}" + ("" if measured == expected else f"  (README: {expected})")
    LINES.append(line)
    print(line, flush=True)


def frac(s: pd.Series) -> str:
    s = s.dropna().astype(bool)
    return f"{int(s.sum())}/{len(s)}"


def pool_map(fn, jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


def recording(hours, values):
    """A Workbench recording on the elapsed-hours route, as an elapsed-hours file or BioDare2 export loads: time zero
    is the record's own hour 0, not the midnight before its first sample (nanosecond timestamps, so the hours survive
    the round trip)."""
    from circadian_workbench.io import ELAPSED_ORIGIN
    from circadian_workbench.models import Recording
    stamps = pd.Timestamp(ELAPSED_ORIGIN) + pd.to_timedelta(np.asarray(hours, float), unit="h")
    step = float(np.median(np.diff(hours)))
    return Recording("trace", pd.DataFrame({"timestamp": stamps, "activity": values}), step * 60, "biodare", "file",
                     elapsed_origin_synthetic=True)


def estimate(hours, values, method, **settings):
    """The user route: estimate_period on the selected window, with a config normalised by the Workbench."""
    from circadian_workbench import analysis, period_methods
    rec = recording(hours, values)
    cfg = analysis.normalized_config({"bin_minutes": int(round(rec.sample_interval_minutes)) or 1, **settings})
    return period_methods.estimate_period(analysis.select_frame(rec, cfg), cfg, method)


# ------------------------------------------------------------------------------------- 1. FFT-NLLS vs BioDare2

def _export_width(v: float) -> float:
    """BioDare2's export rounding width for a value of this size."""
    v = abs(v)
    return next((w for bound, w in ((500, 1.0), (100, 0.1), (10, 0.01), (1, 0.001), (0.001, 1e-6)) if v > bound), 0.0)


def _same_after_rounding(ours: float, exported: float, width: float) -> bool:
    """Ours rounds to BioDare2's exported value (a value exactly on a rounding tie may go either way)."""
    slack = 32 * np.finfo(float).eps * max(1.0, abs(ours), abs(exported))
    if width == 0:
        return abs(ours - exported) <= slack
    return abs(exported - np.rint(exported / width) * width) <= slack and abs(ours - exported) <= width / 2 + slack


def _components(raw_state) -> list[tuple[float, float, float]] | None:
    """A fit's (period, amplitude, phase) per component, in period order, phase as BioDare2 exports it."""
    from circadian_workbench.biodare_nlls import export_phase
    q = np.asarray(raw_state, float)
    if not np.isfinite(q).all() or np.any(q[2::3] == 0):
        return None
    out = []
    for i in np.argsort(np.abs(q[2::3])):
        a, p, peak = q[1 + 3 * i: 4 + 3 * i]
        p = abs(p)
        out.append((p, abs(a), export_phase(peak + (p / 2 if a < 0 else 0.0), p)))
    return out


def _component_rows(group, trace, fit_name, fit, targets, auto_n):
    """One row per fitted component, paired in period order with BioDare2's when the counts agree."""
    n = len(targets)
    comps = None if fit is None else _components(fit.raw_state)
    base = dict(set=group, trace=trace, fit=fit_name, biodare2_components=n, workbench_components=auto_n)
    if not comps:
        return [dict(base, component=0, trace_exact=False)]
    paired = len(comps) == n
    rows = []
    for i, (p, a, ph) in enumerate(comps, 1):
        row = dict(base, component=i, workbench_period_h=p, workbench_amplitude=a, workbench_phase_h=ph)
        if paired:
            bp, ba, bph = targets[i - 1]
            row.update(biodare2_period_h=bp, biodare2_amplitude=ba, biodare2_phase_h=bph,
                       period_exact=_same_after_rounding(p, bp, _export_width(p)),
                       amplitude_exact=_same_after_rounding(a, ba, _export_width(a)),
                       phase_exact=_same_after_rounding(ph, bph, _export_width(p)))
        rows.append(row)
    exact = paired and all(r["period_exact"] and r["amplitude_exact"] and r["phase_exact"] for r in rows)
    return [dict(r, trace_exact=exact) for r in rows]


def _fft_nlls_one(job):
    group, trace, hours, values, targets = job
    from circadian_workbench import biodare_nlls as B
    n = len(targets)
    auto = B.fit_trace(hours, values, B.BIODARE_PRESET)["fit"]
    given = B.fit_trace(hours, values, replace(B.BIODARE_PRESET, components=n))["fit"]
    auto_n = 0 if auto is None else auto.n_components
    return (_component_rows(group, trace, "at_biodare2_count", given, targets, auto_n)
            + _component_rows(group, trace, "automatic_count", auto, targets, auto_n))


def fft_nlls_traces(df: pd.DataFrame) -> pd.DataFrame:
    """Per-trace view of the component table: count agreement and exactness of each fit."""
    t = df.groupby(["set", "trace", "fit"], sort=False).first().trace_exact.unstack("fit")
    counts = df.groupby(["set", "trace"]).first()[["biodare2_components", "workbench_components"]]
    t = counts.join(t).reset_index()
    t["count_matches"] = t.biodare2_components == t.workbench_components
    return t.rename(columns={"at_biodare2_count": "exact_at_biodare2_count", "automatic_count": "exact_end_to_end"})


def fft_nlls(workers: int, skip: bool) -> pd.DataFrame:
    name = "fft_nlls_vs_biodare2.csv"
    if skip and (RESULTS / name).exists():
        print(f"FFT-NLLS refits skipped (--skip-fft-nlls): results/{name} checked as stored")
        df = read(RESULTS / name)
    else:
        comps = read(DATA / "fft_nlls_biodare2_components.csv")
        targets = {k: [tuple(r) for r in g[["period_h", "amplitude", "phase_h"]].to_numpy()] for k, g in comps.groupby("trace")}
        group = dict(zip(comps.trace, comps.set))
        traces = series(DATA / "fft_nlls_synthetic_traces.csv.gz", real("fft_nlls_real_traces.csv.gz"), key="trace")
        jobs = [(group[k], k, h, v, targets[k]) for k, (h, v) in traces.items()]
        jobs.sort(key=lambda j: -(len(j[4]) * len(j[2])))  # longest fits first
        print(f"FFT-NLLS: fitting {len(jobs)} traces on {workers} workers (about 6-13 CPU-seconds each) ...", flush=True)
        rows = [r for rs in pool_map(_fft_nlls_one, jobs, workers) for r in rs]
        df = save(pd.DataFrame(rows), name, keep_real=True)
    t = fft_nlls_traces(df)
    for s, n_given, n_auto, n_count in (("real", "420/432", "415/432", "421/432"),
                                        ("synthetic", "213/236", "195/236", "215/236")):
        d = t[t.set == s]
        report(f"FFT-NLLS, {s}, exact at BioDare2's count", frac(d.exact_at_biodare2_count), n_given)
        report(f"FFT-NLLS, {s}, automatic count = BioDare2's", frac(d.count_matches), n_count)
        report(f"FFT-NLLS, {s}, exact end to end", frac(d.exact_end_to_end), n_auto)
    return df


# --------------------------------------------------------------------------- 2. period methods vs BioDare2

METHODS = {"LSPR": ("lomb", "Lomb-Scargle"), "EPR": ("chi_square", "Enright chi-square"), "MESA": ("mesa", "MESA"),
           "MFourFit": ("mfourfit", "MFourFit")}


def _period_one(job):
    row, hours, values = job
    warnings.filterwarnings("ignore")
    method = METHODS[row["method"]][0]
    # MFourFit: the preset's mfourfit_period_rule="biodare2", on BioDare2's 0.02 h period grid.
    extra = {"mfourfit_step_hours": 0.02} if method == "mfourfit" else {}
    e = estimate(hours, values, method, **PRESET, **extra,
                 period_min_hours=row["period_min_h"], period_max_hours=row["period_max_h"])
    period = e.period_hours
    rejected = period is None or e.significant is False
    out = dict(row, workbench_period_h=period, workbench_rejected=int(rejected), workbench_p=e.p_value)
    bd = row["biodare2_period_h"]
    out["period_exact"] = None if pd.isna(bd) else bool(period is not None and abs(round(period + 1e-9, 2) - bd) < 1e-6)
    out["call_exact"] = bool(rejected == bool(row["biodare2_rejected"]))
    p = row["biodare2_p"]
    if pd.isna(p) or row["method"] not in ("LSPR", "EPR"):
        out["p_exact"] = None
    elif e.p_value is None:
        out["p_exact"] = False
    else:  # Enright p-values are table buckets (equal); Lomb-Scargle's are computed (relative 1e-9)
        out["p_exact"] = bool(e.p_value == p if row["method"] == "EPR" else abs(e.p_value - p) <= 1e-9 * max(1.0, p))
    if method == "mesa":  # the same MESA called on BioDare2's own hours, without the trip through timestamps
        from circadian_workbench import biodare_mesa
        direct = biodare_mesa.mesa_period(hours, values, row["period_min_h"], row["period_max_h"], order_rule="biodare2")
        out["direct_call_period_h"] = direct["period"]
        out["direct_call_period_exact"] = None if pd.isna(bd) or direct["period"] is None else             bool(abs(round(direct["period"] + 1e-9, 2) - bd) < 1e-6)
    return out


def period_methods(workers: int) -> pd.DataFrame:
    rows = read(DATA / "period_methods_biodare2_results.csv")
    data = series(DATA / "period_methods_synthetic_series.csv.gz", real("period_methods_real_series.csv.gz"), key="series")
    rows = rows[rows.series.isin(data)]
    jobs = [(r, *data[r["series"]]) for r in rows.to_dict("records")]
    jobs.sort(key=lambda j: -len(j[1]))
    df = save(pd.DataFrame(pool_map(_period_one, jobs, workers)), "period_methods_vs_biodare2.csv", keep_real=True)
    expected = {"LSPR": ("1073/1073", "1079/1079", "285/285"), "EPR": ("541/541", "547/547", "160/160"),
                "MESA": ("667/669", "675/675", None), "MFourFit": ("547/547", "547/547", None)}
    for code, (period, call, p) in expected.items():
        d = df[df.method == code]
        name = METHODS[code][1]
        report(f"{name} vs BioDare2, period", frac(d.period_exact), period)
        report(f"{name} vs BioDare2, rejected or not", frac(d.call_exact), call)
        if p:
            report(f"{name} vs BioDare2, p-value", frac(d.p_exact), p)
        if code == "MESA":
            report("MESA vs BioDare2, period, called on BioDare2's own hours", frac(d.direct_call_period_exact), "669/669")
    return df


# ------------------------------------------------------------------------------ 3. detrending vs BioDare2

def _end_point_forecaster(hours, values, pads):
    """Feed BioDare2's own end points (recovered from its output) to the Workbench in place of the forecast."""
    from circadian_workbench import biodare_detrend as D
    grid_h, grid_v = D.hourly_grid(hours, values)
    slope, intercept = np.polyfit(grid_h, grid_v, 1)
    right_h = grid_h[-1] + np.arange(1.0, 11)
    left_h = grid_h[0] - np.arange(10, 0, -1.0)
    answers = [pads["end"] - (slope * right_h + intercept), (pads["start"] - (slope * left_h + intercept))[::-1]]
    return lambda residual, order: answers.pop(0)  # the Workbench asks for the end first, then the start


def _detrend_one(job):
    trace, group, hours, x, bd_base, bd_amp, truth_base, truth_amp, pads = job
    from circadian_workbench import biodare_detrend as D
    span = float(np.ptp(x))
    out = dict(set=group, trace=trace, length_h=float(hours[-1] - hours[0]))
    outputs, points = {}, []
    for name, amplitude, bd in (("baseline", False, bd_base), ("amp_baseline", True, bd_amp)):
        for rule in ("biodare", "forecast"):
            outputs[(name, rule)] = D.detrend(hours, x, amplitude=amplitude, end_points=rule)["values"]
        diff = np.abs(outputs[(name, "biodare")] - bd)
        out[f"{name}_max_diff_pct_range"] = float(100 * diff.max() / span) if span > 0 else np.nan
        out[f"{name}_within_1pct_share"] = float(np.mean(diff <= 0.01 * span)) if span > 0 else np.nan
        given = None
        tol = 1e-6 * np.abs(bd).max()
        if pads is not None:
            given = D.detrend(hours, x, amplitude=amplitude, end_points="biodare",
                              forecaster=_end_point_forecaster(hours, x, pads))["values"]
            out[f"{name}_given_biodare2_end_points_within_1e-6"] = bool(np.abs(given - bd).max() <= tol)
        scale, centre = float(np.ptp(bd)), float(np.mean(bd))
        if scale > 0:  # a fixed seeded sample, centred on and scaled by BioDare2's output for the trace
            pick = np.sort(np.random.default_rng(zlib.crc32(trace.encode())).choice(len(hours), min(POINTS_PER_TRACE, len(hours)), replace=False))
            for i in pick:
                points.append(dict(set=group, trace=trace, mode=name, kind="sample", hours=hours[i], biodare2=(bd[i] - centre) / scale,
                                   workbench_preset=(outputs[(name, "biodare")][i] - centre) / scale,
                                   workbench_preset_exact=bool(abs(outputs[(name, "biodare")][i] - bd[i]) <= tol),
                                   workbench_given=np.nan if given is None else (given[i] - centre) / scale,
                                   workbench_given_exact=None if given is None else bool(abs(given[i] - bd[i]) <= tol)))
        if truth_base is not None and np.isfinite(truth_base).all():  # known truth: RMSE of the first/last 12 h
            truth = truth_base if name == "baseline" else truth_amp
            ends = None
            for label, y in (("workbench_default", outputs[(name, "forecast")]),
                             ("workbench_biodare2_preset", outputs[(name, "biodare")]), ("biodare2", bd)):
                out[f"{name}_end_rmse_{label}"], out[f"{name}_interior_rmse_{label}"] = _truth_rmse(hours, y, truth, name)
                h, tc, yc = _truth_end_values(hours, y, truth, name)
                if ends is None:
                    ends = [dict(set=group, trace=trace, mode=name, kind="truth_end", hours=hi, truth=ti) for hi, ti in zip(h, tc)]
                for row, v in zip(ends, yc):
                    row[label.replace("_biodare2_preset", "_preset")] = v
            points.extend(ends)
    return out, points


def _truth_end_values(hours, y, truth, name):
    """The first/last 12 h of truth and of one output, centred (amp&baseline: scaled) exactly as _truth_rmse scores them."""
    ends = (hours < hours[0] + 12) | (hours > hours[-1] - 12)
    yc, tc = y[ends] - y[ends].mean(), truth[ends] - truth[ends].mean()
    if name == "amp_baseline" and yc @ yc > 0:
        yc = yc * (yc @ tc) / (yc @ yc)
    return hours[ends], tc, yc


def _truth_rmse(hours, y, truth, name):
    """RMSE against truth in the first/last 12 h and in the interior, each region centred on its own mean
    (amp&baseline: its scale fitted too), in rhythm-amplitude units."""
    ends = (hours < hours[0] + 12) | (hours > hours[-1] - 12)
    out = []
    for region in (ends, ~ends):
        yc, tc = y[region] - y[region].mean(), truth[region] - truth[region].mean()
        if name == "amp_baseline" and yc @ yc > 0:
            yc = yc * (yc @ tc) / (yc @ yc)
        out.append(float(np.sqrt(np.mean((yc - tc) ** 2))))
    return tuple(out)


def detrend(workers: int) -> pd.DataFrame:
    data = series(DATA / "detrend_synthetic_traces.csv.gz", real("detrend_real_traces.csv.gz"), key="trace")
    pad_rows = pd.concat([read(p) for p in (DATA / "detrend_biodare2_end_points_synthetic.csv",
                                            real("detrend_biodare2_end_points_real.csv")) if p is not None and p.exists()])
    pads = {}
    for r in pad_rows.itertuples(index=False):
        pads.setdefault(r.trace, {})[r.end] = np.array(r[2:], float)
    jobs = []
    for trace, (hours, x, base, amp, tb, ta) in data.items():
        group = "real" if trace.startswith("real") else "synthetic"
        jobs.append((trace, group, hours, x, base, amp, tb if np.isfinite(tb).all() else None, ta, pads.get(trace)))
    done = pool_map(_detrend_one, jobs, workers)
    df = save(pd.DataFrame([d for d, _ in done]), "detrend_vs_biodare2.csv", keep_real=True)
    save(pd.DataFrame([r for _, pts in done for r in pts]), "detrend_vs_biodare2_points.csv", keep_real=True)
    for s in ("real", "synthetic"):
        d = df[df.set == s]
        for name, label, expected in (("baseline", "baseline", "1.3"), ("amp_baseline", "amp&baseline", "3.5")):
            med = d[f"{name}_max_diff_pct_range"].median()
            report(f"Detrend {label} vs BioDare2, {s}, median largest difference (% of range)",
                   f"{med:.1f}", expected if s == "real" else {"baseline": "0.8", "amp_baseline": "2.1"}[name])
            col = f"{name}_given_biodare2_end_points_within_1e-6"
            report(f"Detrend {label} vs BioDare2, {s}, given BioDare2's own end points, within 1e-6",
                   frac(d[col]), {("real", "baseline"): "186/186", ("real", "amp_baseline"): "184/186",
                                  ("synthetic", "baseline"): "44/44", ("synthetic", "amp_baseline"): "36/44"}[(s, name)])
    return df


# ------------------------------------------------------------------------- 4. known truth: default vs preset

def _truth_one(job):
    trace, hours, values = job
    warnings.filterwarnings("ignore")
    base = dict(period_min_hours=18, period_max_hours=34)
    out = dict(series=trace)
    out["mesa_default_period_h"] = estimate(hours, values, "mesa", **base).period_hours
    out["mesa_biodare2_preset_period_h"] = estimate(hours, values, "mesa", **base, mesa_order_rule="biodare2").period_hours
    out["mesa_burg_period_h"] = estimate(hours, values, "mesa_burg", **base).period_hours
    for rule in ("paired", "biodare"):
        d = estimate(hours, values, "lomb", **base, lomb_average_peaks=rule).diagnostics
        out[f"lomb_{rule}_peak_phase_h"] = d.get("average_peak_phase_hours")
        out[f"lomb_{rule}_peak_amplitude"] = d.get("average_peak_amplitude")
    return out


def known_truth(workers: int, detrend_df: pd.DataFrame) -> pd.DataFrame:
    truth = read(DATA / "known_truth_answers.csv")
    data = series(DATA / "known_truth_series.csv.gz", key="series")
    jobs = sorted(((k, h, v) for k, (h, v) in data.items()), key=lambda j: -len(j[1]))
    df = truth.merge(pd.DataFrame(pool_map(_truth_one, jobs, workers)), on="series")
    for m in ("mesa_default", "mesa_biodare2_preset", "mesa_burg"):
        df[f"{m}_error_h"] = (df[f"{m}_period_h"] - df.true_period_h).abs()
    for rule in ("paired", "biodare"):
        df[f"lomb_{rule}_amplitude_error"] = (df[f"lomb_{rule}_peak_amplitude"] / df.true_average_peak_amplitude - 1).abs()
        gap = (df[f"lomb_{rule}_peak_phase_h"] - df.true_average_peak_phase_h).abs() % df.true_period_h
        df[f"lomb_{rule}_phase_error_h"] = np.minimum(gap, df.true_period_h - gap)
    df = save(df, "known_truth_periods.csv", keep_real=False)
    report("Known truth, MESA median period error (h): default / BioDare2 preset / Burg",
           " / ".join(f"{df[f'{m}_error_h'].median():.2f}" for m in ("mesa_default", "mesa_biodare2_preset", "mesa_burg")),
           "0.15 / 0.19 / 0.86")
    report("Known truth, Lomb-Scargle average-peak amplitude median error (%): paired default / BioDare2 rule",
           " / ".join(f"{100 * df[f'lomb_{r}_amplitude_error'].median():.1f}" for r in ("paired", "biodare")),
           "29.5 / 86.6")
    t = detrend_df[detrend_df.trace.str.startswith("truth60")]
    for name, label, rmse, closer in (("baseline", "baseline", "0.104 / 0.114 / 0.118", "42/60"),
                                      ("amp_baseline", "amp&baseline", "0.111 / 0.145 / 0.149", "37/60")):
        cols = [f"{name}_end_rmse_{k}" for k in ("workbench_default", "workbench_biodare2_preset", "biodare2")]
        report(f"Known truth, detrend {label}, median RMSE in the first/last 12 h: default / preset / BioDare2",
               " / ".join(f"{t[c].median():.3f}" for c in cols), rmse)
        report(f"Known truth, detrend {label}, default closer to truth than BioDare2 in the first/last 12 h",
               frac(t[cols[0]] < t[cols[2]]), closer)
    return df


# ------------------------------------------------------------------------------------ other libraries
#
# Five comparisons on the fixed synthetic set DATA/library_traces.csv.gz
# (written by make_set.py), one RESULTS/library_<name>.csv each:
#
#   lomb_scargle  period_methods.estimate_period(method="lomb")      vs astropy LombScargle
#   mesa_burg     period_methods.estimate_period(method="mesa_burg") vs statsmodels burg, memspectrum MESA
#   chi_square    period_methods.estimate_period(method="chi_square") vs zeitgebr chi_sq_periodogram (R)
#   jtk           rhythm_detection.jtk_cycle                          vs MetaCycle meta2d(cycMethod="JTK") (R)
#   cosinor       analysis.fit_cosinor                                vs CosinorPy cosinor1.fit_cosinor
#
# Needs from run_all.py: os, subprocess, shutil, np, pd, Path, DATA, RESULTS,
# HERE (reference_libraries.R sits beside run_all.py) and report(). The thread
# limits and MPLBACKEND=Agg must already be set before numpy is imported.
# Every float is written with repr and rows are sorted, so reruns are
# byte-identical. Tolerances were declared before any comparison was run.


LIB_TOL_LOMB_POWER = 1e-9       # relative, Lomb-Scargle power per period
LIB_TOL_MESA_SHAPE = 1e-9       # relative, AR spectrum per unit variance dt/|A(f)|^2 per period
LIB_TOL_MESA_VARIANCE = 1e-9    # relative, Burg residual variance
LIB_TOL_CHI_Q = 1e-10           # relative, Enright Qp per period
LIB_TOL_JTK_P = 1e-9            # relative, JTK p-value
LIB_TOL_JTK_PHASE = 1e-9        # hours, circular, JTK phase
LIB_TOL_COSINOR = 1e-9          # relative: mesor, amplitude, r2, F, p
LIB_TOL_COSINOR_PHASE = 1e-9    # hours, circular, acrophase

# CW settings that are not package defaults (or are defaults pinned on purpose):
LIB_PERIOD_MIN, LIB_PERIOD_MAX = 18.0, 30.0  # period search band (CW default; pinned, zeitgebr is given the same)
# bin_minutes = each trace's own sampling step (CW default is 15), so every sample sits in its own bin.
LIB_JTK_PERIODS = [20.0, 22.0, 24.0, 26.0, 28.0]  # jtk_periods: MetaCycle's grid at 2 h sampling, minper 20, maxper 28 (CW default [20, 24, 28])
LIB_JTK_PHASE_STEP_HOURS = 1.0  # jtk_phase_step_hours: MetaCycle's half-interval lags (CW default = sampling interval)
LIB_JTK_INTERVAL_HOURS = 2.0    # JTK input: the samples every 2 h ...
LIB_JTK_SPAN_HOURS = 48.0       # ... over 0-46 h of each complete even trace (24 points, the omics design JTK is for)

# Measured with Circadian Workbench 0.20.3 (2026-12-15); report() compares against these.
LIB_EXPECTED = {
    "lomb_power": "9881/9881",
    "lomb_best": "41/41",
    "mesa_statsmodels_shape": "7953/7953",
    "mesa_memspectrum": "7953/7953, 33/33",
    "mesa_period": "33/33, 33/33",
    "chi_whole": "7755/7953",
    "chi_full": "642/7953",
    "chi_best": "17/33, 27/33",
    "jtk_metacycle": "33/33, 33/33, 33/33, 32/33",
    "jtk_period": "16/33",
    "jtk_phase": "5/16",
    "jtk_call": "33/33",
    "jtk_pihat": "30/33",
    "jtk_phase_off": "0/30",
    "cosinor_fields": "41/41",
    "cosinor_max": "3.2e-13",
}


def _lib_version(name):
    try:
        return _lib_metadata.version(name)
    except _lib_metadata.PackageNotFoundError:
        return "unknown"


def _lib_load_traces():
    frame = pd.read_csv(DATA / "library_traces.csv.gz", float_precision="round_trip")
    truth = pd.read_csv(DATA / "library_truth.csv", dtype=str, keep_default_na=False)
    traces = {}
    for name in sorted(frame["trace"].unique()):
        rows = frame[frame["trace"] == name].sort_values("hours")
        hours = rows["hours"].to_numpy(dtype=float)
        values = rows["value"].to_numpy(dtype=float)
        steps = np.diff(hours)
        # The smallest step is the sampling grid: the interval of an even or
        # gapped trace, and the 15 min lattice an uneven trace was drawn from.
        interval = float(np.min(steps)) * 60.0
        traces[name] = {
            "hours": hours,
            "values": values,
            "interval_minutes": int(round(interval)),
            # Complete and evenly sampled: every step equals the sampling interval.
            "even": bool(np.all(np.abs(steps * 60.0 - interval) < 1e-6)),
        }
    return traces, {row["trace"]: row for row in truth.to_dict("records")}


def _lib_fmt(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return "" if math.isnan(value) else repr(value)
    return str(value)


def _lib_write(name, rows):
    columns = list(rows[0])
    lines = [",".join(columns)]
    lines.extend(",".join(_lib_fmt(row[column]) for column in columns) for row in rows)
    (RESULTS / name).write_bytes(("\n".join(lines) + "\n").encode("ascii"))


def _lib_rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = np.maximum(np.abs(a), np.abs(b))
    return np.divide(np.abs(a - b), scale, out=np.zeros_like(scale), where=scale > 0)


def _lib_circular(a, b, period):
    return abs((a - b + period / 2.0) % period - period / 2.0)


def _lib_cw_frame(trace):
    """CW's analysis frame and config for one trace, through public calls only."""

    from circadian_workbench import TraceData, analysis

    config = analysis.normalized_config({
        "bin_minutes": trace["interval_minutes"],
        "period_min_hours": LIB_PERIOD_MIN,
        "period_max_hours": LIB_PERIOD_MAX,
        "period_detrend": "none",                       # default, pinned
        "lomb_period_rule": "workbench",                # default, pinned (not the BioDare2 rule)
        "chi_square_period_rule": "workbench",          # default, pinned
        "chi_square_normalisation": "sokolove_bushell",  # default, pinned
    })
    recording = TraceData(list(trace["hours"]), list(trace["values"])).to_recording()
    return analysis.select_frame(recording, config), config


# --- 1. Lomb-Scargle --------------------------------------------------------


def _lib_lomb(traces):
    from astropy.timeseries import LombScargle
    from circadian_workbench import period_methods

    rows = []
    total = within = best_equal = 0
    for name, trace in traces.items():
        frame, config = _lib_cw_frame(trace)
        estimate = period_methods.estimate_period(frame, config, method="lomb")
        periods = np.asarray(estimate.diagnostics["periods_hours"], dtype=float)
        cw_power = np.asarray(estimate.diagnostics["power"], dtype=float)
        # CW: scipy lombscargle on mean-centred data, normalised to [0, 1], no
        # floating mean = Astropy fit_mean=False, center_data=True, "standard".
        reference = LombScargle(trace["hours"], trace["values"], fit_mean=False,
                                center_data=True, normalization="standard")
        ref_power = reference.power(1.0 / periods, method="slow")
        rel = _lib_rel(cw_power, ref_power)
        ref_best = float(periods[int(np.argmax(ref_power))])
        total += rel.size
        within += int(np.sum(rel <= LIB_TOL_LOMB_POWER))
        best_equal += int(ref_best == estimate.period_hours)
        rows.append({"trace": name, "samples": trace["values"].size,
                     "bin_minutes": trace["interval_minutes"], "periods": periods.size,
                     "max_rel_power_diff": float(rel.max()),
                     "cw_best_period_hours": estimate.period_hours,
                     "astropy_best_period_hours": ref_best,
                     "best_period_equal": ref_best == estimate.period_hours})
    _lib_write("library_lomb_scargle.csv", rows)
    label = f"Lomb-Scargle vs Astropy {_lib_version('astropy')}"
    report(f"{label}, power within rtol {LIB_TOL_LOMB_POWER:g}", f"{within}/{total}", LIB_EXPECTED["lomb_power"])
    report(f"{label}, best period equal", f"{best_equal}/{len(rows)}", LIB_EXPECTED["lomb_best"])


# --- 2. MESA, Burg ------------------------------------------------------------
# CW's default `mesa` is BioDare2's forward-backward least squares, a different
# estimator; `mesa_burg` is the Burg fit and is what is compared here.


def _lib_ar_shape(coefficients, frequencies, dt):
    """dt / |A(f)|^2 for A(z) = sum_k a_k z^-k, a_0 = 1: the AR spectrum per unit variance."""

    lags = np.arange(coefficients.size)[:, None]
    response = (coefficients[:, None] * np.exp(-2j * np.pi * frequencies[None, :] * lags * dt)).sum(axis=0)
    return dt / np.abs(response) ** 2


def _lib_mesa(traces):
    from memspectrum import MESA
    from statsmodels.regression.linear_model import burg
    from circadian_workbench import period_methods

    # CW reads its MESA period off this grid (period_methods.mesa_burg).
    fine = 1.0 / np.linspace(1.0 / LIB_PERIOD_MAX, 1.0 / LIB_PERIOD_MIN, 8000)
    rows = []
    shape_total = shape_sm = shape_ms = var_ms = period_sm = period_ms = 0
    for name, trace in traces.items():
        if not trace["even"]:
            continue
        frame, config = _lib_cw_frame(trace)
        estimate = period_methods.estimate_period(frame, config, method="mesa_burg")
        diag = estimate.diagnostics
        order = int(diag["model_length_reached"])
        cw_variance = float(diag["residual_variance"])
        periods = np.asarray(diag["periods_hours"], dtype=float)
        cw_shape = np.asarray(diag["power"], dtype=float) / cw_variance
        dt = trace["interval_minutes"] / 60.0
        series = trace["values"] - float(np.mean(trace["values"]))  # CW's input: complete, demeaned

        rho, sm_variance = burg(trace["values"], order=order, demean=True)
        sm_coefficients = np.concatenate([[1.0], -np.asarray(rho, dtype=float)])
        # memspectrum's m counts a_0 too, so order + 1. Its own spectrum()
        # interpolates an N-point FFT grid, so its fitted model is evaluated directly.
        ms_variance, ms_coefficients, _ = MESA().solve(series, m=order + 1,
                                                       optimisation_method="Fixed", method="Standard")
        ms_coefficients = np.asarray(ms_coefficients, dtype=float)

        sm_shape = _lib_ar_shape(sm_coefficients, 1.0 / periods, dt)
        ms_shape = _lib_ar_shape(ms_coefficients, 1.0 / periods, dt)
        rel_sm, rel_ms = _lib_rel(cw_shape, sm_shape), _lib_rel(cw_shape, ms_shape)
        sm_period = float(fine[int(np.argmax(_lib_ar_shape(sm_coefficients, 1.0 / fine, dt)))])
        ms_period = float(fine[int(np.argmax(_lib_ar_shape(ms_coefficients, 1.0 / fine, dt)))])
        var_rel_ms = float(_lib_rel([cw_variance], [ms_variance])[0])

        shape_total += periods.size
        shape_sm += int(np.sum(rel_sm <= LIB_TOL_MESA_SHAPE))
        shape_ms += int(np.sum(rel_ms <= LIB_TOL_MESA_SHAPE))
        var_ms += int(var_rel_ms <= LIB_TOL_MESA_VARIANCE)
        period_sm += int(sm_period == estimate.period_hours)
        period_ms += int(ms_period == estimate.period_hours)
        # statsmodels' variance differs by convention (residual energy / 2(n-k));
        # CW and memspectrum update sum(x^2)/n by (1 - k^2). Recorded, not scored.
        rows.append({"trace": name, "samples": series.size, "dt_hours": dt, "order": order,
                     "cw_residual_variance": cw_variance,
                     "memspectrum_residual_variance": float(ms_variance),
                     "statsmodels_residual_variance": float(sm_variance),
                     "max_rel_shape_diff_statsmodels": float(rel_sm.max()),
                     "max_rel_shape_diff_memspectrum": float(rel_ms.max()),
                     "cw_period_hours": estimate.period_hours,
                     "statsmodels_period_hours": sm_period,
                     "memspectrum_period_hours": ms_period})
    _lib_write("library_mesa_burg.csv", rows)
    n = len(rows)
    sm = f"statsmodels {_lib_version('statsmodels')}"
    ms = f"memspectrum {_lib_version('memspectrum')}"
    report(f"MESA Burg vs {sm} burg, spectrum within rtol {LIB_TOL_MESA_SHAPE:g}",
           f"{shape_sm}/{shape_total}", LIB_EXPECTED["mesa_statsmodels_shape"])
    report(f"MESA Burg vs {ms} MESA, spectrum and residual variance within rtol {LIB_TOL_MESA_SHAPE:g}",
           f"{shape_ms}/{shape_total}, {var_ms}/{n}", LIB_EXPECTED["mesa_memspectrum"])
    report("MESA Burg, peak period equal (statsmodels, memspectrum)",
           f"{period_sm}/{n}, {period_ms}/{n}", LIB_EXPECTED["mesa_period"])


# --- 3 and 4. R references: zeitgebr and MetaCycle ---------------------------


def _lib_jtk_input(trace):
    """The samples at 0, 2, ..., 46 h of a complete even trace, or None."""

    if not trace["even"] or trace["hours"][-1] < LIB_JTK_SPAN_HOURS - LIB_JTK_INTERVAL_HOURS:
        return None
    hours = trace["hours"]
    on_grid = np.abs(hours / LIB_JTK_INTERVAL_HOURS - np.round(hours / LIB_JTK_INTERVAL_HOURS)) < 1e-9
    keep = (hours < LIB_JTK_SPAN_HOURS) & on_grid
    return hours[keep], trace["values"][keep]


def _lib_run_r(traces, rscript, work):
    lines = ["trace,hours,value,interval_minutes,use"]
    for name, trace in traces.items():
        if trace["even"]:
            lines.extend(f"{name},{h!r},{v!r},{trace['interval_minutes']},chisq"
                         for h, v in zip(trace["hours"].tolist(), trace["values"].tolist()))
            sparse = _lib_jtk_input(trace)
            if sparse is not None:
                lines.extend(f"{name},{h!r},{v!r},{int(LIB_JTK_INTERVAL_HOURS * 60)},jtk"
                             for h, v in zip(sparse[0].tolist(), sparse[1].tolist()))
    source = work / "r_input.csv"
    source.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    # The environment passes through unchanged, so R finds its packages the
    # standard way (R_LIBS_USER / R_LIBS).
    completed = subprocess.run(
        [str(rscript), str(HERE / "reference_libraries.R"), "library", str(source), str(work)],
        capture_output=True, text=True, env=dict(os.environ),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if completed.returncode != 0:
        errors = [line for line in completed.stderr.splitlines() if line.startswith("Error")]
        raise RuntimeError(errors[-1] if errors else completed.stderr.strip()[-500:])
    return (pd.read_csv(work / "zeitgebr_chisq.csv", float_precision="round_trip"),
            pd.read_csv(work / "metacycle_jtk.csv", float_precision="round_trip"),
            completed.stdout.strip().splitlines()[-1])


def _lib_chi_square(traces, reference, versions):
    from circadian_workbench import period_methods

    rows = []
    compared = within_full = within_whole = best_equal = best_whole_equal = 0
    for name, trace in traces.items():
        if not trace["even"]:
            continue
        frame, config = _lib_cw_frame(trace)
        estimate = period_methods.estimate_period(frame, config, method="chi_square")
        periods = np.asarray(estimate.diagnostics["periods_hours"], dtype=float)
        cw_q = np.asarray(estimate.diagnostics["power"], dtype=float)
        ref = reference[reference["trace"] == name].sort_values("period_seconds")
        ref_periods = ref["period_seconds"].to_numpy(dtype=float) / 3600.0
        if ref_periods.size != periods.size or np.max(np.abs(ref_periods - periods)) > 1e-9:
            raise RuntimeError(f"period grids differ for {name}")
        # CW's fold length, as analysis.periodograms computes it. It differs from
        # R's only at exact half-bin periods: CW's np.arange grid sits just above
        # nominal (24.25000000000009) and rounds up; R rounds half to even.
        cw_fold = np.array([max(2, int(round(p * 60.0 / trace["interval_minutes"]))) for p in periods])
        ref_fold = ref["fold_bins"].to_numpy(dtype=int)
        q_full = ref["q_full"].to_numpy(dtype=float)
        q_whole = ref["q_whole_cycles"].to_numpy(dtype=float)
        same_fold = cw_fold == ref_fold
        n = trace["values"].size
        multiple = same_fold & (n % ref_fold == 0)
        rel_full, rel_whole = _lib_rel(cw_q, q_full), _lib_rel(cw_q, q_whole)
        compared += periods.size
        within_full += int(np.sum(rel_full <= LIB_TOL_CHI_Q))
        within_whole += int(np.sum(same_fold & (rel_whole <= LIB_TOL_CHI_Q)))
        ref_best = float(periods[int(np.argmax(q_full))])
        whole_best = float(periods[int(np.argmax(q_whole))])
        best_equal += int(ref_best == estimate.period_hours)
        best_whole_equal += int(whole_best == estimate.period_hours)
        at = int(np.argmin(np.abs(periods - estimate.period_hours)))
        rows.append({"trace": name, "samples": n, "bin_minutes": trace["interval_minutes"],
                     "periods": periods.size, "fold_lengths_equal": int(same_fold.sum()),
                     "periods_fold_divides_series": int(multiple.sum()),
                     "periods_fold_divides_series_within_tol": int(np.sum(multiple & (rel_full <= LIB_TOL_CHI_Q))),
                     "max_rel_q_diff_full": float(rel_full.max()),
                     "max_rel_q_diff_whole_cycles": float(rel_whole[same_fold].max()) if same_fold.any() else float("nan"),
                     "cw_best_period_hours": estimate.period_hours,
                     "zeitgebr_best_period_hours": ref_best,
                     "zeitgebr_whole_cycles_best_period_hours": whole_best,
                     # CW's chi-square p uses P-1 degrees of freedom, zeitgebr's P.
                     "cw_p_at_best": estimate.p_value,
                     "zeitgebr_p_at_cw_best": float(ref["p_full"].to_numpy(dtype=float)[at])})
    _lib_write("library_chi_square.csv", rows)
    n = len(rows)
    label = f"Enright chi-square vs {versions.split('; ')[1]} chi_sq_periodogram"
    # Whole-cycle: zeitgebr's own Qp function (calc_Qp) on the first floor(N/P)
    # whole cycles CW folds; the misses are the half-bin fold-length periods.
    report(f"{label}, Qp within rtol {LIB_TOL_CHI_Q:g} on CW's whole-cycle samples",
           f"{within_whole}/{compared}", LIB_EXPECTED["chi_whole"])
    # Full series as published: zeitgebr keeps the ragged last cycle and scales by
    # N*N/P; equal exactly where the fold length divides the series.
    report(f"{label}, Qp within rtol {LIB_TOL_CHI_Q:g}, full series as published",
           f"{within_full}/{compared}", LIB_EXPECTED["chi_full"])
    report(f"{label}, best period equal (full, whole-cycle)",
           f"{best_equal}/{n}, {best_whole_equal}/{n}", LIB_EXPECTED["chi_best"])


def _lib_metacycle_template_fit(values, interval, pihat):
    """Period and phase of the largest |Kendall S| over MetaCycle-style ranked cosine templates.

    Diagnostic for the cause of JTK differences: MetaCycle's runJTK builds its
    templates with JTK.PIHAT <- round(pi, 4) (3.1416) at half-interval lags.
    The phase is runJTK's LAG, (steps + (steps / 2 if S < 0) - lag / 2) mod steps
    intervals. Ties (p = 1 for every template) are not resolved.
    """

    from scipy.stats import rankdata

    index = np.arange(values.size)
    data_signs = np.sign(values[:, None] - values[None, :])
    lower = np.tril(np.ones((values.size, values.size), dtype=bool), -1)
    best_s, best_period, best_phase = -1.0, float("nan"), float("nan")
    first = int(round(LIB_JTK_PERIODS[0] / interval))
    last = int(round(LIB_JTK_PERIODS[-1] / interval))
    for steps in range(first, last + 1):
        angle = 2.0 * pihat / steps
        for lag in range(steps):
            ranks = rankdata(np.cos(index * angle + lag * angle / 2.0))
            signed = float(np.sum((data_signs * np.sign(ranks[:, None] - ranks[None, :]))[lower]))
            if abs(signed) > best_s:
                lag_steps = (steps + (steps / 2.0 if signed < 0 else 0.0) - lag / 2.0) % steps
                best_s, best_period, best_phase = abs(signed), steps * interval, lag_steps * interval
    return best_period, best_phase


def _lib_same15(ours, ref):
    """Equal after meta2d's own export rounding (R as.character: 15 significant digits)."""
    ours, ref = float("nan") if ours is None else float(ours), float(ref)
    if math.isnan(ours) or math.isnan(ref):
        return math.isnan(ours) and math.isnan(ref)
    return f"{ours:.15g}" == f"{ref:.15g}"


def _lib_jtk(traces, truth, reference, versions):
    from circadian_workbench import rhythm_detection

    settings = {"jtk_periods": LIB_JTK_PERIODS, "jtk_phase_step_hours": LIB_JTK_PHASE_STEP_HOURS}
    rows = []
    period_equal = phase_within = default_off = rhythmic = call_same = pihat_same = 0
    mc_same = {"period": 0, "phase": 0, "amplitude": 0, "p": 0}
    ref = reference.set_index("trace")
    for name, trace in traces.items():
        sparse = _lib_jtk_input(trace)
        if sparse is None:
            continue
        hours, values = sparse
        result = rhythm_detection.jtk_cycle(values, hours, settings)
        r = ref.loc[name]
        # jtk_rule="metacycle": MetaCycle 1.2.1's meta2d JTK, every 2 h multiple from 20 to 28 h.
        mc = rhythm_detection.jtk_cycle(values, hours, {"jtk_rule": "metacycle", "jtk_periods": LIB_JTK_PERIODS})
        mc_row = {"period": (mc["period_hours"], r["period_hours"]), "phase": (mc["phase_hours"], r["phase_hours"]),
                  "amplitude": (mc["amplitude"], r["amplitude"]), "p": (mc["p_value"], r["p_value"])}
        mc_flags = {k: _lib_same15(*v) for k, v in mc_row.items()}
        for k, ok in mc_flags.items():
            mc_same[k] += int(ok)
        period = float(result["period_hours"])
        period_same = period == float(r["period_hours"])
        phase_diff = _lib_circular(float(result["phase_hours"]), float(r["phase_hours"]), period)
        period_equal += int(period_same)
        phase_within += int(period_same and phase_diff <= LIB_TOL_JTK_PHASE)
        pihat_period, pihat_phase = _lib_metacycle_template_fit(values, LIB_JTK_INTERVAL_HOURS, 3.1416)
        pihat_same += int(pihat_period == float(r["period_hours"]))
        call_same += int((result["p_value"] < 0.05) == (float(r["p_value"]) < 0.05))
        # CW at its own default phase step (the sampling interval), against the true peak.
        default = rhythm_detection.jtk_cycle(values, hours, {"jtk_periods": LIB_JTK_PERIODS})
        true_peak = truth[name]["peak_hours"]
        default_error = (_lib_circular(float(default["phase_hours"]), float(true_peak), float(default["period_hours"]))
                         if true_peak else float("nan"))
        if true_peak:
            rhythmic += 1
            default_off += int(default_error > float(default["period_hours"]) / 4)
        rows.append({"trace": name, "points": values.size,
                     "cw_p_value": result["p_value"], "metacycle_p_value": float(r["p_value"]),
                     "p_rel_diff": float(_lib_rel([result["p_value"]], [r["p_value"]])[0]),
                     "cw_period_hours": period, "metacycle_period_hours": float(r["period_hours"]),
                     "cw_phase_hours": result["phase_hours"], "metacycle_phase_hours": float(r["phase_hours"]),
                     "phase_diff_hours": phase_diff, "cw_tau": result["tau"],
                     "cw_templates": result["templates"],
                     "metacycle_amplitude": float(r["amplitude"]),
                     "max_s_period_pihat_3_1416": pihat_period,
                     "max_s_phase_pihat_3_1416": pihat_phase,
                     "cw_default_step_tau": default["tau"],
                     "cw_default_step_phase_hours": default["phase_hours"],
                     "cw_default_step_phase_error_vs_true_peak_hours": default_error,
                     **{f"mc_rule_{k}": (float("nan") if v[0] is None else float(v[0])) for k, v in mc_row.items()},
                     **{f"mc_rule_{k}_same": int(ok) for k, ok in mc_flags.items()}})
    _lib_write("library_jtk.csv", rows)
    n = len(rows)
    label = f"JTK_CYCLE vs {versions.split('; ')[2]} meta2d"
    # Cause of period and phase gaps: MetaCycle's templates use pi = 3.1416;
    # copying that gives MetaCycle's period in 30/33 (rest: p = 1 ties broken by
    # amplitude) and its phase in 16/16 (columns max_s_*_pihat_3_1416).
    # p-values differ by algorithm (CW: normal approximation to tau-b, Bonferroni
    # over templates; MetaCycle: exact null, Bonferroni over lags) and are not scored.
    report(f'JTK_CYCLE jtk_rule="metacycle" vs {versions.split("; ")[2]} meta2d, identical to 15 significant digits: '
           "period, phase, amplitude, p-value", ", ".join(f"{mc_same[k]}/{n}" for k in ("period", "phase", "amplitude", "p")),
           LIB_EXPECTED["jtk_metacycle"])
    label = f"JTK_CYCLE default rule vs {versions.split('; ')[2]} meta2d"
    report(f"{label}, period equal", f"{period_equal}/{n}", LIB_EXPECTED["jtk_period"])
    report(f"{label}, phase within {LIB_TOL_JTK_PHASE:g} h where periods agree",
           f"{phase_within}/{period_equal}", LIB_EXPECTED["jtk_phase"])
    report(f"{label}, rhythmic call (p < 0.05) agrees", f"{call_same}/{n}", LIB_EXPECTED["jtk_call"])
    report("JTK_CYCLE with MetaCycle's pi = 3.1416 templates, MetaCycle's period reproduced",
           f"{pihat_same}/{n}", LIB_EXPECTED["jtk_pihat"])
    report("JTK_CYCLE CW default phase step, rhythmic traces with phase more than a quarter period from the true peak",
           f"{default_off}/{rhythmic}", LIB_EXPECTED["jtk_phase_off"])


# --- 5. Cosinor --------------------------------------------------------------


def _lib_cosinor(traces, truth):
    from CosinorPy import cosinor1
    from circadian_workbench import analysis

    fields = ("mesor", "amplitude", "r_squared", "f_statistic", "p_value")
    rows = []
    all_within = 0
    worst = 0.0
    for name, trace in traces.items():
        period_text = truth[name]["period_hours"]
        period = float(period_text) if period_text else 24.0  # true period; 24 h for noise
        frame, _ = _lib_cw_frame(trace)
        cw = analysis.fit_cosinor(frame, period)
        fit, amplitude, acrophase, _ = cosinor1.fit_cosinor(trace["hours"], trace["values"], period,
                                                            plot_on=False)
        # CosinorPy: y = M + A cos(2 pi t / T + acr), acr in radians. CW: hours of peak in [0, T).
        ref = {"mesor": float(fit.params["Intercept"]), "amplitude": float(amplitude),
               "r_squared": float(fit.rsquared), "f_statistic": float(fit.fvalue),
               "p_value": float(fit.f_pvalue)}
        ref_acrophase = float((-float(acrophase) * period / (2.0 * math.pi)) % period)
        row = {"trace": name, "samples": trace["values"].size, "period_hours": period}
        ok = True
        for field in fields:
            rel = float(_lib_rel([cw[field]], [ref[field]])[0])
            ok &= rel <= LIB_TOL_COSINOR
            worst = max(worst, rel)
            row[f"cw_{field}"], row[f"cosinorpy_{field}"] = float(cw[field]), ref[field]
        diff = _lib_circular(float(cw["acrophase_hours"]), ref_acrophase, period)
        ok &= diff <= LIB_TOL_COSINOR_PHASE
        worst = max(worst, diff)
        row["cw_acrophase_hours"], row["cosinorpy_acrophase_hours"] = float(cw["acrophase_hours"]), ref_acrophase
        row["acrophase_diff_hours"] = diff
        all_within += int(ok)
        rows.append(row)
    _lib_write("library_cosinor.csv", rows)
    label = f"Cosinor vs CosinorPy {_lib_version('CosinorPy')}"
    report(f"{label}, traces with mesor, amplitude, acrophase, r2, F and p all within rtol {LIB_TOL_COSINOR:g}",
           f"{all_within}/{len(rows)}", LIB_EXPECTED["cosinor_fields"])
    report(f"{label}, largest difference (relative; acrophase in hours)", f"{worst:.2g}", LIB_EXPECTED["cosinor_max"])


# --- Entry point --------------------------------------------------------------


def library_comparisons() -> str | None:
    """Compare CW with Astropy, statsmodels, memspectrum, zeitgebr, MetaCycle and CosinorPy."""

    RESULTS.mkdir(parents=True, exist_ok=True)
    traces, truth = _lib_load_traces()
    _lib_lomb(traces)
    _lib_mesa(traces)
    rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        print("Rscript not found: zeitgebr and MetaCycle rows kept as stored")
    else:
        reference = None
        try:
            with tempfile.TemporaryDirectory(prefix="cw_library_r_") as work:
                reference = _lib_run_r(traces, rscript, Path(work))
        except (OSError, RuntimeError) as error:
            print(f"Rscript failed ({error}): zeitgebr and MetaCycle rows kept as stored")
        if reference is not None:
            chisq, jtk, versions = reference
            _lib_chi_square(traces, chisq, versions)
            _lib_jtk(traces, truth, jtk, versions)
    _lib_cosinor(traces, truth)
    return rscript


# --- CircaCompare: two-group rhythm comparison ----------------------------------------------------------------------
# Workbench's differential.compare_rhythms with differential_rule="circacompare" against CircaCompare 0.2.0's
# circacompare() (R, MIT) on 114 synthetic two-group cases. circacompare starts nls from random values, so it is run at
# seeds 1, 2 and 3 (set.seed before every call) and beside the exact optimum of its own model ("replica_r": closed-form
# least squares and analytic Jacobian, our own R code in reference_libraries.R). A Workbench value is identical when it
# is within max(1e-6 relative, the spread of seeds 1-3 and replica_r) of seed 1, or within 5e-12 relative of replica_r
# (the development scoring's second clause, there at 1e-9); peaks compare on the circle. The seed-spread clause alone is
# reported too.

CIRCACOMPARE_SETTINGS = {"differential_rule": "circacompare", "differential_correction": "none"}
CIRCACOMPARE_RTOL = 1e-6        # relative floor of the identical rule (CircaCompare's own run-to-run spread is wider)
CIRCACOMPARE_EXACT_RTOL = 5e-12  # relative: Workbench against the exact optimum of CircaCompare's model
CIRCACOMPARE_EXPECTED = {
    "group": "114/114",
    "difference": "108/108",
    "rhythm": "114/114",
    "decision": "114/114",
    "spread_only_cases": "111/114, 89/108, 101/114",
    "spread_only": "2477/2532",
    "exact": "2532/2532",
    "live": "14010/14010",
}
_CIRCACOMPARE_PARAMS = ("mesor", "amplitude", "phase")
#: Output families: the per-case headline counts need every output of the family identical.
_CIRCACOMPARE_FAMILIES = {
    "group": [f"{p}_{g}" for p in ("mesor", "amplitude", "peak") for g in ("A", "B")],
    "difference": [f"{k}_{p}" for p in _CIRCACOMPARE_PARAMS for k in ("diff", "se", "p", "ci_low", "ci_high")],
    "rhythm": ["rhythm_p_A", "rhythm_p_B"],
    "decision": ["refused", "rhythmic_A", "rhythmic_B"],
}
_CIRCACOMPARE_CIRCULAR = {"peak_A", "peak_B"}


def _circacompare_cases():
    return read(DATA / "circacompare_synthetic_cases.csv").set_index("case")


def _circacompare_r_inputs(cases, chunks):
    """R input text per chunk (case, period, group, unit, time, value), the series' numbers kept as written."""
    import gzip
    period_text = {case: line.split(",")[4] for case, line in (
        (line.split(",")[1], line) for line in (DATA / "circacompare_synthetic_cases.csv").read_text().splitlines()[1:])}
    names = list(cases.index)
    owner = {case: i % chunks for i, case in enumerate(names)}  # round robin: cohorts spread over the processes
    texts = [["case,period,group,unit,time,value"] for _ in range(chunks)]
    with gzip.open(DATA / "circacompare_synthetic_series.csv.gz", "rt", newline="") as fh:
        next(fh)
        for line in fh:
            _, case, rest = line.rstrip("\n").split(",", 2)
            texts[owner[case]].append(f"{case},{period_text[case]},{rest}")
    return ["\n".join(t) + "\n" for t in texts if len(t) > 1]


def _circacompare_run_r(cases, rscript, workers):
    """Run circacompare in up to `workers` R processes (cases split between them; the seeds make that invisible).
    Returns the reference rows (case, source, output, value as text) sorted, and R's version line."""
    with tempfile.TemporaryDirectory(prefix="cw_circacompare_r_") as work:
        work = Path(work)
        procs = []
        for i, text in enumerate(_circacompare_r_inputs(cases, max(1, min(workers, len(cases))))):
            folder = work / f"chunk{i:02d}"
            folder.mkdir()
            (folder / "input.csv").write_bytes(text.encode("ascii"))
            procs.append(subprocess.Popen(
                [str(rscript), str(HERE / "reference_libraries.R"), "circacompare", str(folder / "input.csv"), str(folder)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
        frames, version = [], ""
        for i, proc in enumerate(procs):
            out, err = proc.communicate()
            if proc.returncode != 0:
                for other in procs:
                    if other.poll() is None:
                        other.kill()
                        other.communicate()
                errors = [line for line in err.splitlines() if line.startswith("Error")]
                raise RuntimeError(errors[-1] if errors else err.strip()[-500:])
            version = out.strip().splitlines()[-1]
            frames.append(pd.read_csv(work / f"chunk{i:02d}" / "circacompare.csv", dtype=str, keep_default_na=False))
    ref = pd.concat(frames, ignore_index=True).sort_values(["case", "source", "output"], kind="stable")
    return ref.reset_index(drop=True), version


def _circacompare_stored_reference():
    ref = pd.read_csv(DATA / "circacompare_reference.csv.gz", dtype=str, keep_default_na=False)
    return ref[["case", "source", "output", "value"]].sort_values(["case", "source", "output"], kind="stable") \
        .reset_index(drop=True)


def _circacompare_reference_values(ref, cases):
    """Reference rows -> {(case, source): {output: value}} in the Workbench's terms (as the development score.py)."""
    from scipy import stats
    out = {}
    for (case, source), g in ref.groupby(["case", "source"], sort=True):
        text = dict(zip(g["output"], g["value"]))
        num = {}
        for k, v in text.items():
            try:
                num[k] = float(v)
            except ValueError:
                pass
        P = float(cases.loc[case, "period"])
        row = {}
        if source != "replica_r":
            row["refused"] = float("error" in text)
        for grp in ("A", "B"):
            if f"rhythm_p_{grp}" in num:
                row[f"rhythm_p_{grp}"] = num[f"rhythm_p_{grp}"]
                if source != "replica_r":
                    row[f"rhythmic_{grp}"] = float(num[f"rhythm_p_{grp}"] < 0.05)
        if "coef_k" in num:
            k, k1, a, a1 = num["coef_k"], num["coef_k1"], num["coef_alpha"], num["coef_alpha1"]
            phi, phi1 = num["coef_phi"], num["coef_phi1"]
            hours = P / (2 * np.pi)
            row.update(mesor_A=k, mesor_B=k + k1, amplitude_A=a, amplitude_B=a + a1,
                       peak_A=(phi * hours) % P, peak_B=((phi + phi1) * hours) % P,
                       diff_mesor=k1, diff_amplitude=a1, diff_phase=phi1 * hours,
                       se_mesor=num["se_k1"], se_amplitude=num["se_alpha1"], se_phase=num["se_phi1"] * hours,
                       p_mesor=num["pcoef_k1"], p_amplitude=num["pcoef_alpha1"], p_phase=num["pcoef_phi1"])
            # circacompare reports no interval: the Wald interval from its own SE, t quantile at its N - 6 df.
            crit = float(stats.t.ppf(0.975, num["df_residual"]))
            for name in _CIRCACOMPARE_PARAMS:
                row[f"ci_low_{name}"] = row[f"diff_{name}"] - crit * row[f"se_{name}"]
                row[f"ci_high_{name}"] = row[f"diff_{name}"] + crit * row[f"se_{name}"]
        else:  # refused: circa_single on each group alone
            for grp in ("A", "B"):
                for name in ("mesor", "amplitude", "peak"):
                    if f"{name}_{grp}" in num:
                        row[f"{name}_{grp}"] = num[f"{name}_{grp}"]
        out[(case, source)] = row
    return out


def _circacompare_cw_one(job):
    """differential.compare_rhythms on one case: each unit its own series on the case's time grid (NaN where the unit
    has no sample), groups in label order (CircaCompare's first factor level is group A)."""
    import warnings
    warnings.filterwarnings("ignore")
    from circadian_workbench import differential
    case, period, time, group, unit, value = job
    grid = np.unique(time)
    position = np.searchsorted(grid, time)
    groups = {}
    for label in sorted(set(group)):
        recs = []
        for name in sorted(set(unit[group == label]), key=lambda u: (len(u), u)):
            mask = (group == label) & (unit == name)
            values = np.full(grid.size, np.nan)
            values[position[mask]] = value[mask]
            recs.append({"hours": grid.copy(), "values": values, "subject_id": name})
        groups[label] = recs
    result = differential.compare_rhythms(groups, {"period_hours": float(period), **CIRCACOMPARE_SETTINGS})
    out = {"refused": float(result["model"] == "refused")}
    for row in result["groups"]:
        out[f"rhythm_p_{row['label']}"] = float(row["rhythm_p_value"])
        out[f"rhythmic_{row['label']}"] = float(row["rhythmic"])
    for row in result["parameters"]:
        short = {"phase": "peak"}.get(row["name"], row["name"])
        out[f"{short}_A"], out[f"{short}_B"] = float(row["group_a"]), float(row["group_b"])
        if result["model"] != "refused":
            for key, field in (("diff", "difference"), ("se", "standard_error"), ("p", "p_value"),
                               ("ci_low", "ci_low"), ("ci_high", "ci_high")):
                out[f"{key}_{row['name']}"] = float(row[field])
    return case, out


def _circacompare_gap(a, b, name, period):
    d = a - b
    if name in _CIRCACOMPARE_CIRCULAR:
        d = (d + period / 2) % period - period / 2
    return abs(d)


def _circacompare_score(cases, reference, workbench):
    rows = []
    for case in cases.index:
        P = float(cases.loc[case, "period"])
        seed1 = reference[(case, "cc_seed1")]
        pool_sources = [reference.get((case, s), {}) for s in ("cc_seed1", "cc_seed2", "cc_seed3", "replica_r")]
        exact_ref = reference.get((case, "replica_r"), {})
        mine = workbench[case]
        for family, names in _CIRCACOMPARE_FAMILIES.items():
            for name in names:
                r = seed1.get(name, np.nan)
                if np.isnan(r):
                    continue  # refused by CircaCompare: no differences to score
                c = mine.get(name, np.nan)
                row = {"set": cases.loc[case, "set"], "case": case, "family": family, "output": name,
                       "circacompare_seed1": r, "workbench": c}
                if family == "decision":
                    row.update(spread=np.nan, exact_optimum=np.nan, within_spread=pd.NA, within_exact=pd.NA,
                               identical=bool(r == c))
                else:
                    pool = [s[name] for s in pool_sources if not np.isnan(s.get(name, np.nan))]
                    spread = max((_circacompare_gap(x, y, name, P) for x in pool for y in pool), default=0.0)
                    rep = exact_ref.get(name, np.nan)
                    ok = bool(np.isfinite(c) and _circacompare_gap(c, r, name, P) <= max(CIRCACOMPARE_RTOL * abs(r), spread))
                    within = bool(np.isfinite(c) and np.isfinite(rep) and _circacompare_gap(c, rep, name, P)
                                  <= CIRCACOMPARE_EXACT_RTOL * max(abs(rep), 1e-300))
                    row.update(spread=spread, exact_optimum=rep, within_spread=ok, within_exact=within,
                               identical=ok or within)
                rows.append(row)
    return pd.DataFrame(rows)


def _circacompare_write(df):
    columns = ["set", "case", "family", "output", "circacompare_seed1", "exact_optimum", "spread", "workbench",
               "within_spread", "within_exact", "identical"]

    def fmt(v):
        if v is None or v is pd.NA:
            return ""
        if isinstance(v, (bool, np.bool_)):
            return "true" if v else "false"
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else repr(float(v))
        return str(v)

    df = df.sort_values(["set", "case", "family", "output"], kind="stable")
    lines = [",".join(columns)] + [",".join(fmt(v) for v in r) for r in df[columns].itertuples(index=False)]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "circacompare.csv").write_bytes(("\n".join(lines) + "\n").encode("ascii"))


def _circacompare_per_case(df, family, column="identical"):
    d = df[df.family == family]
    per_case = d[column].astype(bool).groupby(d["case"]).all()
    return f"{int(per_case.sum())}/{len(per_case)}"


def circacompare_comparison(workers: int, rscript: str | None) -> None:
    """Workbench's compare_rhythms (differential_rule="circacompare") against CircaCompare 0.2.0."""
    cases = _circacompare_cases()
    stored = _circacompare_stored_reference()
    reference, version = None, None
    if not rscript:
        print("Rscript not found: CircaCompare outputs taken from data/circacompare_reference.csv.gz")
    else:
        try:
            reference, version = _circacompare_run_r(cases, rscript, workers)
        except (OSError, RuntimeError) as error:
            print(f"Rscript failed ({error}): CircaCompare outputs taken from data/circacompare_reference.csv.gz")
    label = "Two-group comparison vs CircaCompare 0.2.0"
    if reference is not None:
        merged = stored.merge(reference, on=["case", "source", "output"], how="outer", suffixes=("_stored", "_live"))
        same = int((merged.value_stored == merged.value_live).sum())
        report(f"{label}, live run (seeds 1-3, exact optimum) equals the stored outputs ({version})",
               f"{same}/{len(merged)}", CIRCACOMPARE_EXPECTED["live"])
    else:
        reference = stored
    ref = _circacompare_reference_values(reference, cases)
    series = read(DATA / "circacompare_synthetic_series.csv.gz")
    jobs = [(case, float(cases.loc[case, "period"]), g["time"].to_numpy(float), g["group"].to_numpy(str),
             g["unit"].to_numpy(str), g["value"].to_numpy(float)) for case, g in series.groupby("case", sort=True)]
    workbench = dict(pool_map(_circacompare_cw_one, jobs, workers))
    df = _circacompare_score(cases, ref, workbench)
    _circacompare_write(df)
    rule = f"identical (within CircaCompare's seed spread of seed 1, or within {CIRCACOMPARE_EXACT_RTOL:g} of its model's exact optimum)"
    report(f"{label}, per-group mesor, amplitude and peak time {rule} (cases)",
           _circacompare_per_case(df, "group"), CIRCACOMPARE_EXPECTED["group"])
    report(f"{label}, mesor/amplitude/phase differences, SEs, p-values and Wald 95% CI ends {rule} (cases)",
           _circacompare_per_case(df, "difference"), CIRCACOMPARE_EXPECTED["difference"])
    report(f"{label}, per-group rhythmicity p-value {rule} (cases)",
           _circacompare_per_case(df, "rhythm"), CIRCACOMPARE_EXPECTED["rhythm"])
    report(f"{label}, refusal and rhythmic calls agree (cases)",
           _circacompare_per_case(df, "decision"), CIRCACOMPARE_EXPECTED["decision"])
    scored = df[df.family != "decision"]
    spread_only = ", ".join(_circacompare_per_case(df, family, "within_spread") for family in ("group", "difference", "rhythm"))
    report(f"{label}, the same three counts under the seed-spread clause alone (cases)", spread_only,
           CIRCACOMPARE_EXPECTED["spread_only_cases"])
    report(f"{label}, values within max({CIRCACOMPARE_RTOL:g} relative, spread of seeds 1-3 and the exact optimum) "
           f"of seed 1, that clause alone", f"{int(scored.within_spread.astype(bool).sum())}/{len(scored)}",
           CIRCACOMPARE_EXPECTED["spread_only"])
    report(f"{label}, values within {CIRCACOMPARE_EXACT_RTOL:g} relative of the exact optimum of its model",
           f"{int(scored.within_exact.astype(bool).sum())}/{len(scored)}", CIRCACOMPARE_EXPECTED["exact"])


CIRCACOMPARE_PANELS = {
    "group:estimate": ("Per-group mesor and amplitude", "CircaCompare (seed 1)", "Workbench", False),
    "group:peak": ("Per-group peak time", "CircaCompare peak (h)", "Workbench peak (h)", False),
    "difference": ("Mesor, amplitude and phase differences", "CircaCompare", "Workbench", False),
    "se": ("Standard errors of the differences", "CircaCompare", "Workbench", True),
    "p": ("p-values of the differences", "CircaCompare", "Workbench", True),
    "ci": ("Wald 95% interval ends", "CircaCompare difference ± t × SE", "Workbench", False),
    "rhythm": ("Per-group rhythmicity p-value", "CircaCompare", "Workbench", True),
    "note": ("", "", "", False),
}
CIRCACOMPARE_GRID = (2, 4)
#: For draw(): SUPTITLES["circacompare"] and CAPTIONS["circacompare"].
CIRCACOMPARE_SUPTITLE = lambda t: ('CircaCompare: with differential_rule="circacompare", Workbench gives the exact '
                                   "optimum of CircaCompare's model:\nestimates, differences, standard errors and "
                                   "p-values within its seed-to-seed scatter or 5e-12 of that optimum")
CIRCACOMPARE_CAPTION = ("One dot per value. Identical = within the spread of CircaCompare's seeds 1-3 and the exact optimum "
                        "of its model (from seed 1),\nor within 5e-12 of that optimum. CircaCompare reports no interval: "
                        "its Wald ends are its difference ± t(N - 6) × its SE.")


def circacompare_figure_table() -> pd.DataFrame:
    df = read(RESULTS / "circacompare.csv")
    df["identical"] = df["identical"].astype(str).str.lower() == "true"
    panel = {}
    for name in _CIRCACOMPARE_FAMILIES["group"]:
        panel[name] = "group:peak" if name.startswith("peak") else "group:estimate"
    for p in _CIRCACOMPARE_PARAMS:
        panel.update({f"diff_{p}": "difference", f"se_{p}": "se", f"p_{p}": "p",
                      f"ci_low_{p}": "ci", f"ci_high_{p}": "ci"})
    panel.update(rhythm_p_A="rhythm", rhythm_p_B="rhythm")
    parts = []
    for key in CIRCACOMPARE_PANELS:
        if key == "note":
            continue
        d = df[df.output.map(panel) == key]
        parts.append(_rows(key, d.circacompare_seed1, d.workbench, d.identical))
    cases = df.case.nunique()
    refused = int(((df.output == "refused") & (df.circacompare_seed1 == 1)).sum())
    exact = df[df.family != "decision"]
    n_exact = int((exact.within_exact.astype(str).str.lower() == "true").sum())
    n_spread = int((exact.within_spread.astype(str).str.lower() == "true").sum())
    parts.append(_note(
        f"{cases} synthetic two-group cases (one series\nor 3-10 animals per group).\n"
        f"Workbench: differential_rule=\"circacompare\".\n"
        f"CircaCompare 0.2.0 at seeds 1, 2, 3.\n"
        f"Identical: within max({CIRCACOMPARE_RTOL:g} relative,\nspread of seeds 1-3 and the exact\n"
        f"optimum) of seed 1 ({n_spread}/{len(exact)}),\nor within {CIRCACOMPARE_EXACT_RTOL:g} of the exact\n"
        f"optimum ({n_exact}/{len(exact)}).\n"
        f"{refused} cases refused by both (a group\narrhythmic): no differences."))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------- nonparametric: pyActigraphy and nparACT
#
# IS, IV, RA, L5 and M10 (values and start times) on 215 synthetic activity records (DATA/nonparametric_plans.csv,
# DATA/nonparametric_series.csv.gz; six input sets: library, probes, probes2-4, sampling), one RESULTS file per
# reference:
#
#   nonparametric_pyactigraphy.csv  nonparametric_rule="pyactigraphy", raw and nonparametric_binarize_threshold=4
#                                   vs pyActigraphy 1.2.2 IS(), IV(), RA(), L5(), M10() (binarize=False, and its
#                                   defaults binarize=True, threshold=4) and the exported metrics._lmx for the start
#                                   times (its value equals L5()/M10() on every record)
#   nonparametric_nparact.csv       nonparametric_rule="nparact", nonparametric_full_days on and off
#                                   vs nparACT 0.9.1 nparACT_base (fulldays TRUE/FALSE, cutoff 1, plot FALSE; R)
#
# Both references are GPL-3 and are run as black boxes: exported functions only, exceptions kept as type and message.
# Workbench runs through the route a user takes: actions.dispatch("nonparametric") with the record's CSV text as an
# inline recording (dispatch loads it with io.load_recording, as a file) and the rule's settings as config.
# Identical (declared in the development round before the port, not tuned here):
#   pyActigraphy: within 1e-12 relative; start times within 1e-9 h modulo 24 h.
#   nparACT (prints two decimals): Workbench's value rounded to two decimals as R rounds equals the printed value;
#   start times equal to the second (nparACT prints a midnight start as "NA").
#   When the reference refuses a measure (pyActigraphy: RA, L5, M10 on records under a day; nparACT: missing values,
#   and under a day with fulldays), the Workbench value counts as identical only if it refuses too.
# nparACT's domain is records sampled at least once a minute (186 of 215): on sparser records it returns numbers but
# treats each sample as one minute (its start times move with the epoch); the nparact rule refuses them with a note.
# Needs from run_all.py: DATA, RESULTS, HERE, report, pool_map, np, pd, os, subprocess, tempfile, Path, _rows, _note.

NONPARAMETRIC_EXPECTED = {  # measured with Circadian Workbench 0.21.2 (2026-12-15)
    "pyactigraphy_raw": "1505/1505",
    "pyactigraphy_binarized": "1502/1505",
    "nparact_fulldays": "1302/1302",
    "nparact_all_days": "1302/1302",
    "nparact_out_of_domain": "29/29",
}
_NONPARAMETRIC_OUTPUTS = ("IS", "IV", "RA", "L5", "M10", "L5_start_h", "M10_start_h")
_NONPARAMETRIC_CW_KEYS = {"IS": "interdaily_stability", "IV": "intradaily_variability", "RA": "relative_amplitude",
                          "L5": "l5_mean", "M10": "m10_mean", "L5_start_h": "l5_start_hours",
                          "M10_start_h": "m10_start_hours"}
_NONPARAMETRIC_NPAR_FIELDS = {"IS": "IS", "IV": "IV", "RA": "RA", "L5": "L5", "M10": "M10",
                              "L5_start_h": "L5_starttime", "M10_start_h": "M10_starttime"}
_NONPARAMETRIC_SETTINGS = {  # setting -> (reference, Workbench config)
    "raw": ("pyactigraphy", {"nonparametric_rule": "pyactigraphy", "nonparametric_binarize_threshold": None}),
    "binarized_4": ("pyactigraphy", {"nonparametric_rule": "pyactigraphy", "nonparametric_binarize_threshold": 4}),
    "fulldays": ("nparact", {"nonparametric_rule": "nparact", "nonparametric_full_days": True}),
    "all_days": ("nparact", {"nonparametric_rule": "nparact", "nonparametric_full_days": False}),
}
_NONPARAMETRIC_COLUMNS = ("set", "record_id", "epoch_seconds", "setting", "output", "reference_value",
                          "reference_refused", "reference_message", "cw_value", "cw_refused", "cw_note",
                          "reference_hours", "cw_hours", "exact")


def _nonparametric_records():
    """{record_id: (plan, times, activity strings)} with the times rebuilt from each record's start and epoch."""
    plans = pd.read_csv(DATA / "nonparametric_plans.csv", dtype=str, keep_default_na=False)
    series = pd.read_csv(DATA / "nonparametric_series.csv.gz", dtype=str, keep_default_na=False)
    groups = {rid: g["activity"].tolist() for rid, g in series.groupby("record_id", sort=False)}
    records = {}
    for plan in plans.to_dict("records"):
        epoch = int(plan["epoch_seconds"])
        values = groups[plan["record_id"]]
        absent = int(plan["absent_samples"] or 0)
        k = np.arange(len(values) + absent, dtype=np.int64)
        if absent:
            first = int(plan["absent_from_sample"])
            k = k[(k < first) | (k >= first + absent)]
        times = list((pd.Timestamp(plan["start"]) + pd.to_timedelta(k * epoch, unit="s")).strftime("%Y-%m-%d %H:%M:%S"))
        records[plan["record_id"]] = (plan, times, values)
    return records


def _nonparametric_hours(value):
    """'HH:MM:SS', 'NA' (nparACT's midnight), hours or a number string -> clock hours in [0, 24); NaN if none."""
    if isinstance(value, str) and ":" not in value and value not in ("NA", ""):
        value = float(value) if value not in ("NaN", "nan", "ERR") else np.nan
    if isinstance(value, str):
        if value in ("NA", "NaN", "nan", ""):
            return 0.0 if value == "NA" else np.nan
        h, m, s = (int(part) for part in value.split(":"))
        return (h * 3600 + m * 60 + s) / 3600.0
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    return v % 24.0 if np.isfinite(v) else np.nan


def _nonparametric_r_round(x, digits=2):
    """R's round(x, digits) at these magnitudes: the nearer decimal neighbour, ties to the even last digit."""
    import math
    if x is None or not np.isfinite(x):
        return np.nan
    m = 10 ** digits
    lo, hi = math.floor(x * m) / m, math.ceil(x * m) / m
    if abs(x - lo) < abs(hi - x):
        return lo
    if abs(hi - x) < abs(x - lo):
        return hi
    return lo if round(lo * m) % 2 == 0 else hi


def _nonparametric_same(reference, output, ref_value, mine):
    """The development scorer's rule: is Workbench's value identical to the reference's?"""
    if output.endswith("start_h"):
        r, c = _nonparametric_hours(ref_value), _nonparametric_hours(mine)
        if np.isnan(r) or np.isnan(c):
            return bool(np.isnan(r) and np.isnan(c))
        d = abs((c - r + 12) % 24 - 12)
        if reference == "nparact":
            return round(d * 3600) == 0 and not (isinstance(mine, str) and isinstance(ref_value, str) and mine != ref_value)
        return d < 1e-9
    try:
        r = float(ref_value)
    except (TypeError, ValueError):
        r = np.nan
    c = float(mine) if mine is not None else np.nan
    if np.isnan(r) or np.isnan(c):
        return bool(np.isnan(r) and np.isnan(c))
    if reference == "nparact":
        return _nonparametric_r_round(c) == r
    return abs(c - r) <= 1e-12 * max(1.0, abs(r))


def _nonparametric_pyactigraphy(times, activity, epoch):
    """pyActigraphy 1.2.2 on one record, as the development runner calls it: {setting: {output: text}}, None if the
    package is not installed. Text is repr of the value, "NaN", or "ERR" where the call raised."""
    import io
    import warnings
    try:
        warnings.filterwarnings("ignore")
        from pyActigraphy.io import BaseRaw
        from pyActigraphy.metrics import _lmx
    except Exception:  # noqa: BLE001 - not installed, or installed without a dependency
        return None
    frame = pd.read_csv(io.StringIO("time,activity\n" + "".join(f"{t},{a}\n" for t, a in zip(times, activity))),
                        keep_default_na=True, na_values=["NA"])
    index = pd.DatetimeIndex(pd.to_datetime(frame["time"]))
    freq = pd.Timedelta(seconds=epoch)
    data = pd.Series(pd.to_numeric(frame["activity"], errors="coerce").to_numpy(float), index=index,
                     name="activity").asfreq(freq)  # pyActigraphy's own readers give a regular index (absent -> NA)
    raw = BaseRaw(name="r", uuid="r", format="Pandas", axial_mode=None, start_time=index[0],
                  period=index[-1] - index[0] + freq, frequency=freq, data=data, light=None)

    def text(value):
        if isinstance(value, pd.Timedelta):
            value = value.total_seconds() / 3600.0
        value = float(value)
        return "NaN" if np.isnan(value) else repr(value)

    out = {}
    for setting, kwargs in (("raw", {"binarize": False}), ("binarized_4", {"binarize": True, "threshold": 4})):
        row, messages = {}, []
        for name, call in (("IS", lambda: raw.IS(freq="1H", **kwargs)), ("IV", lambda: raw.IV(freq="1H", **kwargs)),
                           ("RA", lambda: raw.RA(**kwargs)), ("L5", lambda: raw.L5(**kwargs)),
                           ("M10", lambda: raw.M10(**kwargs))):
            try:
                row[name] = text(call())
            except Exception as exc:  # noqa: BLE001 - a refusal is a result
                row[name] = "ERR"
                messages.append(f"{name}: {type(exc).__name__}: {str(exc)[:80]}")
        try:
            series = raw.binarized_data(kwargs["threshold"]) if kwargs["binarize"] else raw.data
            row["L5_start_h"] = text(_lmx(series, "5h", lowest=True)[0])
            row["M10_start_h"] = text(_lmx(series, "10h", lowest=False)[0])
        except Exception as exc:  # noqa: BLE001
            row["L5_start_h"] = row["M10_start_h"] = "ERR"
            messages.append(f"_lmx: {type(exc).__name__}: {str(exc)[:80]}")
        row["message"] = "; ".join(messages)
        out[setting] = row
    return out


def _nonparametric_one(job):
    """One record: Workbench under each setting (and pyActigraphy when installed)."""
    rid, epoch, times, activity, settings, run_pyactigraphy = job
    import warnings
    from circadian_workbench import actions
    warnings.filterwarnings("ignore")
    values = pd.to_numeric(pd.Series(activity).replace("NA", "nan"), errors="coerce")
    text = "timestamp,activity\n" + "\n".join(
        f"{t},{'' if np.isnan(v) else v}" for t, v in zip(times, values.tolist()))
    cw = {}
    for setting in settings:
        # The record's CSV text as an inline recording: dispatch loads it with io.load_recording, as for a file.
        result = actions.dispatch("nonparametric", {"recording": {"inline": {"text": text, "filename": "record.csv"}},
                                                    "config": dict(_NONPARAMETRIC_SETTINGS[setting][1])})
        if not result.get("ok", True):
            raise RuntimeError(f"{rid} {setting}: {str(result.get('error'))[:200]}")
        payload = result.get("result", result)
        cw[setting] = {o: (np.nan if payload.get(k) is None else float(payload[k]))
                       for o, k in _NONPARAMETRIC_CW_KEYS.items()} | {"note": payload.get("note") or ""}
    reference = _nonparametric_pyactigraphy(times, activity, epoch) if run_pyactigraphy else None
    return rid, cw, reference


def _nonparametric_start_r(records, rscript, processes, work):
    """Start nparACT_base on the in-domain records in up to `processes` R processes (records balanced by sample
    count; nparACT draws no random numbers, so the split changes no value). Returns the running processes."""
    loads = [0] * max(1, min(processes, len(records)))
    chunks = [[] for _ in loads]
    for rid in sorted(records, key=lambda r: (-len(records[r][2]), r)):
        i = loads.index(min(loads))
        loads[i] += len(records[rid][2])
        chunks[i].append(rid)
    procs = []
    for i, chunk in enumerate(chunks):
        folder = work / f"chunk{i:02d}"
        folder.mkdir()
        lines = ["record_id,epoch_seconds,time,activity"]
        for rid in chunk:
            plan, times, activity = records[rid]
            lines.extend(f"{rid},{plan['epoch_seconds']},{t},{a}" for t, a in zip(times, activity))
        (folder / "input.csv").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
        procs.append((folder, subprocess.Popen(
            [str(rscript), str(HERE / "reference_libraries.R"), "nonparametric", str(folder / "input.csv"), str(folder)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))))
    return procs


def _nonparametric_collect_r(procs):
    """nparACT's rows (as text) keyed by (record_id, setting), and R's version line."""
    rows, version, failure = {}, "", None
    for folder, proc in procs:
        out, err = proc.communicate()
        if proc.returncode != 0:
            errors = [line for line in err.splitlines() if line.startswith("Error")]
            failure = failure or (errors[-1] if errors else err.strip()[-500:])
            continue
        version = out.strip().splitlines()[-1]
        frame = pd.read_csv(folder / "nparact.csv", dtype=str, keep_default_na=False)
        rows.update({(r["record_id"], r["setting"]): r for r in frame.to_dict("records")})
    if failure:
        raise RuntimeError(failure)
    return rows, version


def _nonparametric_stored(name):
    """Reference values of a stored results file: {(record_id, setting, output): (value, refused, message)}."""
    path = RESULTS / name
    if not path.exists():
        return None
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {(r["record_id"], r["setting"], r["output"]): (r["reference_value"], r["reference_refused"] == "true",
                                                         r["reference_message"])
            for r in frame.to_dict("records")}


def _nonparametric_text(value):
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else repr(float(value))
    return '"' + str(value).replace('"', '""') + '"' if any(c in str(value) for c in ',"\n') else str(value)


def _nonparametric_write(name, rows):
    rows = sorted(rows, key=lambda r: (r["record_id"], r["setting"], _NONPARAMETRIC_OUTPUTS.index(r["output"])))
    lines = [",".join(_NONPARAMETRIC_COLUMNS)]
    lines.extend(",".join(_nonparametric_text(r[c]) for c in _NONPARAMETRIC_COLUMNS) for r in rows)
    (RESULTS / name).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return pd.DataFrame(rows)


def _nonparametric_row(plan, setting, output, ref_value, ref_refused, ref_message, cw):
    reference = _NONPARAMETRIC_SETTINGS[setting][0]
    mine = cw[output]
    cw_refused = bool(cw["note"]) and np.isnan(mine)
    exact = cw_refused if ref_refused else _nonparametric_same(reference, output, ref_value, mine)
    start = output.endswith("start_h")
    if ref_refused:
        ref_number = np.nan
    elif start:
        ref_number = _nonparametric_hours(ref_value)
    else:
        try:
            ref_number = float(ref_value)
        except ValueError:
            ref_number = np.nan
    return {"set": plan["set"], "record_id": plan["record_id"], "epoch_seconds": plan["epoch_seconds"],
            "setting": setting, "output": output, "reference_value": "" if ref_refused else ref_value,
            "reference_refused": bool(ref_refused), "reference_message": ref_message, "cw_value": mine,
            "cw_refused": cw_refused, "cw_note": cw["note"], "reference_hours": ref_number if start else np.nan,
            "cw_hours": _nonparametric_hours(mine) if start else np.nan, "exact": bool(exact)}


def _nonparametric_have_pyactigraphy():
    import importlib.util
    return importlib.util.find_spec("pyActigraphy") is not None


def nonparametric_comparison(workers: int, rscript: str | None) -> None:
    """Workbench's pyactigraphy and nparact rules against pyActigraphy 1.2.2 and nparACT 0.9.1."""

    RESULTS.mkdir(parents=True, exist_ok=True)
    records = _nonparametric_records()
    in_domain = {rid: rec for rid, rec in records.items() if int(rec[0]["epoch_seconds"]) <= 60}
    have_pyactigraphy = _nonparametric_have_pyactigraphy()
    jobs = [(rid, int(plan["epoch_seconds"]), times, activity,
             ("raw", "binarized_4", "fulldays", "all_days"), have_pyactigraphy)
            for rid, (plan, times, activity) in records.items()]
    # nparACT runs in its own R processes while Workbench and pyActigraphy run in the worker pool.
    reference, procs, r_error = None, [], None
    with tempfile.TemporaryDirectory(prefix="cw_nonparametric_r_") as work:
        if rscript:
            try:
                procs = _nonparametric_start_r(in_domain, rscript, workers, Path(work))
            except OSError as error:
                r_error = error
        try:
            runs = {rid: (cw, ref) for rid, cw, ref in pool_map(_nonparametric_one, jobs, workers)}
        finally:
            if procs:
                try:
                    reference, _ = _nonparametric_collect_r(procs)
                except (OSError, RuntimeError) as error:
                    r_error = error

    # pyActigraphy (if it could not be imported in any worker, every record takes the stored outputs)
    live = all(ref is not None for _, ref in runs.values())
    stored = None if live else _nonparametric_stored("nonparametric_pyactigraphy.csv")
    if not live:
        print("pyActigraphy not importable: its outputs taken from the stored results/nonparametric_pyactigraphy.csv")
    rows = []
    for rid, (plan, _, _) in records.items():
        cw, ref = runs[rid]
        for setting in ("raw", "binarized_4"):
            for output in _NONPARAMETRIC_OUTPUTS:
                if live:
                    value = ref[setting][output]
                    refused, message = value == "ERR", (ref[setting]["message"] if value == "ERR" else "")
                else:
                    value, refused, message = stored[(rid, setting, output)]
                rows.append(_nonparametric_row(plan, setting, output, value, refused, message, cw[setting]))
    py = _nonparametric_write("nonparametric_pyactigraphy.csv", rows)

    # nparACT
    stored = None
    if not rscript:
        print("Rscript not found: nparACT outputs taken from the stored results/nonparametric_nparact.csv")
    elif r_error is not None:
        print(f"Rscript failed ({r_error}): nparACT outputs taken from the stored results/nonparametric_nparact.csv")
    if reference is None:
        stored = _nonparametric_stored("nonparametric_nparact.csv")
    rows = []
    for rid, (plan, _, _) in in_domain.items():
        cw = runs[rid][0]
        for setting in ("fulldays", "all_days"):
            for output in _NONPARAMETRIC_OUTPUTS:
                if reference is not None:
                    r = reference[(rid, setting)]
                    refused, value = r["refused"] == "1", r[_NONPARAMETRIC_NPAR_FIELDS[output]]
                    if not output.endswith("start_h") and not refused:  # %.17g from R -> repr of the same double
                        value = repr(float(value)) if value else "NaN"
                    value, message = ("" if refused else value), r["message"]
                else:
                    value, refused, message = stored[(rid, setting, output)]
                rows.append(_nonparametric_row(plan, setting, output, value, refused, message, cw[setting]))
    npar = _nonparametric_write("nonparametric_nparact.csv", rows)

    def count(frame, setting):
        d = frame[frame.setting == setting]
        return f"{int(d.exact.sum())}/{len(d)}"

    report("Nonparametric vs pyActigraphy 1.2.2, raw counts (IS, IV, RA, L5, M10, L5/M10 start; 215 records)",
           count(py, "raw"), NONPARAMETRIC_EXPECTED["pyactigraphy_raw"])
    report("Nonparametric vs pyActigraphy 1.2.2, binarized at 4 (start-time ties: 3 misses)",
           count(py, "binarized_4"), NONPARAMETRIC_EXPECTED["pyactigraphy_binarized"])
    report("Nonparametric vs nparACT 0.9.1 nparACT_base, fulldays (186 records sampled at least once a minute)",
           count(npar, "fulldays"), NONPARAMETRIC_EXPECTED["nparact_fulldays"])
    report("Nonparametric vs nparACT 0.9.1 nparACT_base, all days",
           count(npar, "all_days"), NONPARAMETRIC_EXPECTED["nparact_all_days"])
    sparse = [rid for rid, (plan, _, _) in records.items() if int(plan["epoch_seconds"]) > 60]
    refused = sum(all(runs[rid][0][s]["note"] and all(np.isnan(runs[rid][0][s][o]) for o in _NONPARAMETRIC_OUTPUTS)
                      for s in ("fulldays", "all_days")) for rid in sparse)
    report('Nonparametric, nparact rule refuses records sampled less often than once a minute (both settings)',
           f"{refused}/{len(sparse)}", NONPARAMETRIC_EXPECTED["nparact_out_of_domain"])


NONPARAMETRIC_PANELS = {
    "pyactigraphy:indices": ("IS, IV and RA vs pyActigraphy", "pyActigraphy", "Workbench", False),
    "pyactigraphy:lmx": ("L5 and M10 vs pyActigraphy", "pyActigraphy", "Workbench", False),
    "pyactigraphy:start_raw": ("L5/M10 start, raw counts", "pyActigraphy start (h)", "Workbench start (h)", False),
    "pyactigraphy:start_binarized": ("L5/M10 start, binarized at 4", "pyActigraphy start (h)", "Workbench start (h)",
                                     False),
    "nparact:indices": ("IS, IV and RA vs nparACT", "nparACT (printed)", "Workbench", False),
    "nparact:lmx": ("L5 and M10 vs nparACT", "nparACT (printed)", "Workbench", False),
    "nparact:start": ("L5/M10 start vs nparACT", "nparACT start (h)", "Workbench start (h)", False),
    "note": ("", "", "", False),
}
NONPARAMETRIC_GRID = (2, 4)


def _nonparametric_float(text):
    try:
        return float(text)
    except ValueError:  # "", "ERR", a clock time
        return np.nan


def nonparametric_figure_table() -> pd.DataFrame:
    def load(name):
        d = pd.read_csv(RESULTS / name, dtype=str, keep_default_na=False)
        d["exact"] = d["exact"] == "true"
        d["reference_refused"] = d["reference_refused"] == "true"
        start = d.output.str.endswith("start_h")
        value = d.reference_value.map(_nonparametric_float).where(~d.reference_refused)
        d["x"] = np.where(start, d.reference_hours.map(_nonparametric_float), value)
        d["y"] = np.where(start, d.cw_hours.map(_nonparametric_float), d.cw_value.map(_nonparametric_float))
        return d

    py, npar = load("nonparametric_pyactigraphy.csv"), load("nonparametric_nparact.csv")

    def part(key, d):
        return _rows(key, d.x, d.y, d.exact.to_numpy(), output=d.output.to_numpy(), setting=d.setting.to_numpy())

    index, lmx, start = ["IS", "IV", "RA"], ["L5", "M10"], ["L5_start_h", "M10_start_h"]
    parts = [part("pyactigraphy:indices", py[py.output.isin(index)]),
             part("pyactigraphy:lmx", py[py.output.isin(lmx)]),
             part("pyactigraphy:start_raw", py[py.output.isin(start) & (py.setting == "raw")]),
             part("pyactigraphy:start_binarized", py[py.output.isin(start) & (py.setting == "binarized_4")]),
             part("nparact:indices", npar[npar.output.isin(index)]),
             part("nparact:lmx", npar[npar.output.isin(lmx)]),
             part("nparact:start", npar[npar.output.isin(start)])]

    def count(d, setting):
        d = d[d.setting == setting]
        return f"{int(d.exact.sum())}/{len(d)}"

    undrawn = lambda d: int((d.exact & ~(np.isfinite(d.x) & np.isfinite(d.y))).sum())  # noqa: E731
    parts.append(_note(
        "Identical values (IS, IV, RA, L5, M10,\nL5 and M10 start) per setting:\n"
        f"pyActigraphy raw {count(py, 'raw')}\n"
        f"pyActigraphy binarized at 4 {count(py, 'binarized_4')}\n"
        f"nparACT fulldays {count(npar, 'fulldays')}\n"
        f"nparACT all days {count(npar, 'all_days')}\n\n"
        "Binarized misses: start times where\nthe 0/1 average day has exactly tied\n"
        "windows and pyActigraphy picks a later one.\n\n"
        f"Refused or NaN in both ({undrawn(py)} pyActigraphy,\n{undrawn(npar)} nparACT values): identical, not drawn.\n"
        f"nparACT: the {py.record_id.nunique() - npar.record_id.nunique()} records sampled less often\n"
        "than once a minute are outside its\ndomain (not scored; the nparact rule\nrefuses them with a note)."))
    return pd.concat(parts, ignore_index=True)


# --- RAIN and eJTK: rank-based rhythmicity tests for sparse time courses --------------------------------------------
# 1. eJTK: Workbench's rhythm_detection.rhythmicity(method="ejtk") with ejtk_rule="hutchison" against the published
#    eJTK program (alanlhutchison/empirical-JTK_CYCLE-with-asymmetry, commit 0159108, MIT). The program needs Python 2.7,
#    so it cannot run here: its outputs were frozen in the development home, under the seeds in
#    data/rain_ejtk_ejtk_plans.csv, and ship as data/rain_ejtk_ejtk_reference.csv.gz (as BioDare2's outputs do).
#    Workbench runs live on the same batches with the same seeds (its Gaussian null is drawn from NumPy's legacy
#    generator seeded with jtk_seed, as the program's harness seeded it, so reruns are byte-identical).
# 2. RAIN: rhythmicity(method="rain") with rain_rule="rain" (rain's own p) against Bioconductor rain 1.48.0's rain()
#    (R, GPL-2, called as a black box), live through Rscript; independent and longitudinal methods.
# Synthetic inputs only (data/rain_ejtk_*.csv): 2 h and 4 h sampling, 24 h and 48 h spans, 1-3 replicates, missing
# samples, six waveform shapes, white and AR(1) noise. RAIN runs a fixed subset (data/rain_ejtk_meta.csv, column rain).

#: eJTK settings: ejtk_rule is not the default ("workbench"); ejtk_permutations (the program's 1000 null draws) and
#: jtk_correction (the program's GammaBH) are the defaults, pinned on purpose. jtk_periods, jtk_phase_step_hours and
#: jtk_seed come from each plan of the program's run.
RAIN_EJTK_EJTK_SETTINGS = {"ejtk_rule": "hutchison", "ejtk_permutations": 1000, "jtk_correction": "bh"}
#: RAIN settings: rain_rule is not the default ("workbench", a permutation p); rain_period_hours and jtk_correction are
#: the defaults, pinned on purpose. rain_method, rain_period_delta_hours and rain_peak_border come from each plan.
RAIN_EJTK_RAIN_SETTINGS = {"rain_rule": "rain", "rain_period_hours": 24.0, "jtk_correction": "bh"}
#: RAIN plans of the development home (bonf37 is left out: rain's adjp.method="Bonferroni" has no Workbench setting;
#: rhythmicity() corrects over rain's models with its adaptive Benjamini-Hochberg, adjp.method="ABH").
RAIN_EJTK_RAIN_PLANS = {
    "ind37": {"rain_method": "independent", "rain_period_delta_hours": 0.0, "rain_peak_border": [0.3, 0.7]},
    "ind19": {"rain_method": "independent", "rain_period_delta_hours": 0.0, "rain_peak_border": [0.1, 0.9]},
    "ind37d4": {"rain_method": "independent", "rain_period_delta_hours": 4.0, "rain_peak_border": [0.3, 0.7]},
    "long37": {"rain_method": "longitudinal", "rain_period_delta_hours": 0.0, "rain_peak_border": [0.3, 0.7]},
}
RAIN_EJTK_TOL = 1e-12          # absolute: eJTK period, phase (h) and tau (the development home's rule)
RAIN_EJTK_TOL_GAMMA_P = 0.005  # relative: eJTK GammaP (SciPy's Gamma fit has moved since the program's SciPy 1.2.3)
RAIN_EJTK_ALPHA = 0.05         # RAIN: rhythmic call
RAIN_EJTK_CW_CHUNK = 8         # RAIN: series per Workbench job

# Measured with Circadian Workbench 0.21.2 and rain 1.48.0 (2026-12-15); report() compares against these.
RAIN_EJTK_EXPECTED = {
    "ejtk_exact": "913/913, 911/913, 908/913",
    "ejtk_gamma": "890/913",
    "ejtk_gamma_max": "5.1e-03",
    "rain_long": "509/509, 509/509, 509/509, 509/509",
    "rain_equal": "964/964, 964/964, 964/964, 964/964",
    "rain_unequal": "310/563, 550/563, 530/563, 540/563",
    "rain_unequal_call": "554/563",
    "rain_call": "2027/2036",
}


def _rain_ejtk_fmt(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return "" if np.isnan(value) else repr(value)
    return str(value)


def _rain_ejtk_write(name, rows, keys):
    rows = sorted(rows, key=lambda r: tuple(r[k] for k in keys))
    columns = list(rows[0])
    lines = [",".join(columns)] + [",".join(_rain_ejtk_fmt(r[c]) for c in columns) for r in rows]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_bytes(("\n".join(lines) + "\n").encode("ascii"))


def _rain_ejtk_inputs():
    """Per (set, design): the series grouped by sampling times, groups in the development home's order (by "%g" text
    of the times), series in meta order. Returns {(set, design): [(times, [(series_id, values, rain)])]}."""
    meta = pd.read_csv(DATA / "rain_ejtk_meta.csv", dtype={"series_id": str, "set": str, "design": str})
    samples = pd.read_csv(DATA / "rain_ejtk_series.csv.gz", dtype={"series_id": str}, float_precision="round_trip")
    by_id = {sid: g.sort_values("sample") for sid, g in samples.groupby("series_id", sort=False)}
    out = {}
    for (s, d), m in meta.groupby(["set", "design"], sort=True):
        groups = {}
        for sid, rain in zip(m.series_id, m.rain):
            g = by_id[sid]
            groups.setdefault(tuple(g.time_h.astype(float)), []).append((sid, g.value.to_numpy(float), bool(rain)))
        out[(s, d)] = [(np.array(k), groups[k]) for k in sorted(groups, key=lambda k: tuple("%g" % v for v in k))]
    return out


# --- 1. eJTK ------------------------------------------------------------------------------------------------------

def _rain_ejtk_ejtk_one(job):
    from circadian_workbench import rhythm_detection
    key, times, members, settings = job
    result = rhythm_detection.rhythmicity([(sid, v) for sid, v, _ in members], times, settings, method="ejtk")
    return key, [(r["label"], r["status"], r["period_hours"], r["phase_hours"], r["tau"], r["p_value"])
                 for r in result["rows"]]


def _rain_ejtk_ejtk(inputs, workers):
    plans = pd.read_csv(DATA / "rain_ejtk_ejtk_plans.csv", dtype=str)
    ref = pd.read_csv(DATA / "rain_ejtk_ejtk_reference.csv.gz", dtype={"series_id": str, "group": int},
                      float_precision="round_trip")
    ref = {(r.plan, r.set, r.design, r.group, r.series_id): r for r in ref.itertuples()}
    jobs = []
    for p in plans.itertuples():
        periods = [float(v) for v in p.periods.split(";")]
        phases = [float(v) for v in p.phases.split(";")]
        step = phases[1] - phases[0]
        # Workbench builds the program's phase list as 0, step, ... below the longest period, widths without the 0.
        grid = np.arange(0.0, max(periods), step)
        assert np.array_equal(grid, phases) and np.array_equal(grid[1:], [float(v) for v in p.widths.split(";")])
        settings = {**RAIN_EJTK_EJTK_SETTINGS, "jtk_periods": periods, "jtk_phase_step_hours": step,
                    "jtk_seed": int(p.seed)}
        for gi, (times, members) in enumerate(inputs[(p.set, p.design)]):
            jobs.append(((p.plan, p.set, p.design, gi), times, members, settings))
    jobs.sort(key=lambda j: -j[1].size * len(j[2]))
    rows = []
    for key, fitted in pool_map(_rain_ejtk_ejtk_one, jobs, workers):
        for sid, status, period, phase, tau, p in fitted:
            r = ref.get((*key, sid))
            in_program, tested = r is not None, status == "ok"
            rows.append({"plan": key[0], "set": key[1], "design": key[2], "group": key[3], "series_id": sid,
                         "in_program_output": in_program, "tested_by_workbench": tested,
                         "program_period_hours": float(r.period) if in_program else np.nan, "cw_period_hours": period,
                         "program_phase_hours": float(r.phase) if in_program else np.nan, "cw_phase_hours": phase,
                         "program_tau": float(r.tau) if in_program else np.nan, "cw_tau": tau,
                         "program_gamma_p": float(r.gamma_p) if in_program else np.nan, "cw_gamma_p": p})
    for row in rows:
        scored = row["in_program_output"] and row["tested_by_workbench"]
        for k in ("period_hours", "phase_hours", "tau"):
            row[f"{k.split('_')[0]}_same"] = scored and abs(row[f"program_{k}"] - row[f"cw_{k}"]) <= RAIN_EJTK_TOL
        row["gamma_p_rel_diff"] = float(_lib_rel([row["program_gamma_p"]], [row["cw_gamma_p"]])[0]) if scored else np.nan
        row["gamma_p_within"] = scored and row["gamma_p_rel_diff"] <= RAIN_EJTK_TOL_GAMMA_P
    _rain_ejtk_write("rain_ejtk_ejtk.csv", rows, ("plan", "set", "design", "group", "series_id"))
    return pd.DataFrame(rows)


def _rain_ejtk_ejtk_report(df):
    d = df[df.in_program_output.astype(bool)]
    n = len(d)
    label = 'eJTK ejtk_rule="hutchison" vs the published eJTK program (commit 0159108, frozen outputs)'
    report(f"{label}, identical within {RAIN_EJTK_TOL:g}: period, phase, tau",
           ", ".join(f"{int(d[c].astype(bool).sum())}/{n}" for c in ("period_same", "phase_same", "tau_same")),
           RAIN_EJTK_EXPECTED["ejtk_exact"])
    report(f"{label}, GammaP within {100 * RAIN_EJTK_TOL_GAMMA_P:g}% (relative)",
           f"{int(d.gamma_p_within.astype(bool).sum())}/{n}", RAIN_EJTK_EXPECTED["ejtk_gamma"])
    same_template = d.tau_same.astype(bool) & d.phase_same.astype(bool) & d.period_same.astype(bool)
    report(f"{label}, largest GammaP relative difference where the best template agrees",
           f"{d.gamma_p_rel_diff[same_template].max():.1e}", RAIN_EJTK_EXPECTED["ejtk_gamma_max"])


# --- 2. RAIN ------------------------------------------------------------------------------------------------------

def _rain_ejtk_layout(times):
    """rain()'s deltat and nr.series for a sampling schedule (as Workbench lays it out)."""
    distinct, counts = np.unique(times, return_counts=True)
    return float(np.min(np.diff(distinct))), int(counts.max())


def _rain_ejtk_units(inputs):
    """One unit per plan and RAIN series: (plan, set, design, series_id, times, values)."""
    units = []
    for plan in RAIN_EJTK_RAIN_PLANS:
        for (s, d), groups in sorted(inputs.items()):
            for times, members in groups:
                units.extend((plan, s, d, sid, times, v) for sid, v, rain in members if rain)
    return units


def _rain_ejtk_cost(unit):
    """Relative cost of rain() on one series, to balance the R processes (measured: it grows with the cube of the
    sample count, about 3x under a period window, 3x with missing samples and 12x with missing samples at 24)."""
    plan, _, _, _, times, values = unit
    missing = bool(np.isnan(values).any())
    return times.size ** 3 * (3 if RAIN_EJTK_RAIN_PLANS[plan]["rain_period_delta_hours"] else 1) \
        * ((12 if times.size >= 24 else 3) if missing else 1)


def _rain_ejtk_start_r(units, rscript, workers):
    """Start rain() on every unit in up to `workers` R processes (greedy split by cost); they run while Workbench
    does. Returns what _rain_ejtk_collect_r needs."""
    chunks = max(1, min(workers, len(units)))
    load, owner = [0.0] * chunks, {}
    for i in sorted(range(len(units)), key=lambda i: -_rain_ejtk_cost(units[i])):
        c = int(np.argmin(load))
        load[c] += _rain_ejtk_cost(units[i])
        owner[i] = c
    texts = [["plan,set,design,series_id,sample,value,deltat,period,period_delta,peak_lo,peak_hi,method,replicates,"
              "na_rm"] for _ in range(chunks)]
    for i, (plan, s, d, sid, times, values) in enumerate(units):
        cfg = RAIN_EJTK_RAIN_PLANS[plan]
        deltat, replicates = _rain_ejtk_layout(times)
        na_rm = "TRUE" if s == "missing" else "FALSE"  # as the development home ran rain()
        tail = (f"{deltat!r},{RAIN_EJTK_RAIN_SETTINGS['rain_period_hours']!r},{cfg['rain_period_delta_hours']!r},"
                f"{cfg['rain_peak_border'][0]!r},{cfg['rain_peak_border'][1]!r},{cfg['rain_method']},{replicates},{na_rm}")
        texts[owner[i]].extend(f"{plan},{s},{d},{sid},{k + 1},{'NA' if np.isnan(v) else repr(float(v))},{tail}"
                               for k, v in enumerate(values))
    work = tempfile.TemporaryDirectory(prefix="cw_rain_ejtk_r_")
    procs = []
    try:
        for i, text in enumerate(texts):
            if len(text) == 1:
                continue
            folder = Path(work.name) / f"chunk{i:02d}"
            folder.mkdir()
            (folder / "input.csv").write_bytes(("\n".join(text) + "\n").encode("ascii"))
            procs.append((folder, subprocess.Popen(
                [str(rscript), str(HERE / "reference_libraries.R"), "rain_ejtk", str(folder / "input.csv"), str(folder)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))))
    except BaseException:
        _rain_ejtk_stop_r((work, procs))
        raise
    return work, procs


def _rain_ejtk_stop_r(started):
    work, procs = started
    for _, proc in procs:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()
    work.cleanup()


def _rain_ejtk_collect_r(started):
    """Wait for the R processes. Returns {(plan, series_id): (pVal, phase, peak_shape, period)}, R's version line and
    the longest time one R process spent in rain() and the CPU time all spent there (s)."""
    work, procs = started
    try:
        reference, version, seconds, cpu = {}, "", 0.0, 0.0
        for folder, proc in procs:
            out, err = proc.communicate()
            if proc.returncode != 0:
                text = err.strip().splitlines()
                at = [i for i, line in enumerate(text) if line.startswith("Error")]
                # R puts a long error message on the line after "Error in ...:"
                raise RuntimeError(" ".join(line.strip() for line in text[at[-1]:at[-1] + 2]) if at else err.strip()[-500:])
            lines = out.strip().splitlines()
            version = lines[-1]
            timing = lines[-2].split()
            seconds, cpu = max(seconds, float(timing[1])), cpu + float(timing[5])
            for r in pd.read_csv(folder / "rain.csv", dtype={"series_id": str}, float_precision="round_trip").itertuples():
                reference[(r.plan, r.series_id)] = (float(r.pVal), float(r.phase), float(r.peak_shape), float(r.period))
    finally:
        _rain_ejtk_stop_r(started)
    return reference, version, seconds, cpu


def _rain_ejtk_rain_one(job):
    from circadian_workbench import rhythm_detection
    plan, times, members = job
    settings = {**RAIN_EJTK_RAIN_SETTINGS, **RAIN_EJTK_RAIN_PLANS[plan]}
    result = rhythm_detection.rhythmicity(members, times, settings, method="rain")
    return plan, [(r["label"], r["p_value"], r["phase_hours"], r["rise_fraction"], r["period_hours"])
                  for r in result["rows"]]


def _rain_ejtk_cw(units, workers):
    jobs, batch = [], {}
    for plan, s, d, sid, times, values in units:
        batch.setdefault((plan, s, d, tuple(times)), []).append((sid, values))
    for (plan, s, d, key), members in batch.items():
        for k in range(0, len(members), RAIN_EJTK_CW_CHUNK):
            jobs.append((plan, np.array(key), members[k:k + RAIN_EJTK_CW_CHUNK]))
    jobs.sort(key=lambda j: -_rain_ejtk_cost((j[0], "", "", "", j[1], np.concatenate([v for _, v in j[2]]))))
    cw = {}
    for plan, rows in pool_map(_rain_ejtk_rain_one, jobs, workers):
        for sid, p, phase, rise, period in rows:
            cw[(plan, sid)] = (p, phase, rise, period)
    return cw


def _rain_ejtk_rain(units, cw, reference):
    if reference is None:
        stored = RESULTS / "rain_ejtk_rain.csv"
        if not stored.exists():
            print("no stored results/rain_ejtk_rain.csv: RAIN rows skipped")
            return None
        s = read(stored)
        s["series_id"] = s["series_id"].astype(str)
        reference = {(r.plan, r.series_id): (r.rain_p, r.rain_phase, r.rain_peak_shape, r.rain_period_hours)
                     for r in s.itertuples()}
    rows = []
    for plan, s, d, sid, times, values in units:
        cfg = RAIN_EJTK_RAIN_PLANS[plan]
        p_ref, phase_raw, shape_raw, period_ref = reference[(plan, sid)]
        deltat, _ = _rain_ejtk_layout(times)
        # rain's phase is the peak's 1-based sample x deltat and its peak.shape the peak-to-trough time; Workbench
        # reports the peak on the record's clock and the rise fraction: the same conversion on rain's numbers.
        phase_ref = float((times.min() + phase_raw - deltat) % period_ref)
        rise_ref = float(1.0 - shape_raw / period_ref)
        p_cw, phase_cw, rise_cw, period_cw = cw[(plan, sid)]
        same = {k: bool(a == b or (np.isnan(a) and np.isnan(b))) for k, a, b in
                (("p", p_ref, p_cw), ("phase", phase_ref, phase_cw), ("shape", rise_ref, rise_cw),
                 ("period", period_ref, period_cw))}
        rows.append({
            "plan": plan, "method": cfg["rain_method"], "set": s, "design": d, "series_id": sid,
            "period_delta_hours": cfg["rain_period_delta_hours"],
            "peak_border_low": cfg["rain_peak_border"][0], "peak_border_high": cfg["rain_peak_border"][1],
            # every fold position holds the same number of samples: no missing sample and one period (24 h)
            "equal_groups": bool(not np.isnan(values).any() and cfg["rain_period_delta_hours"] == 0.0),
            "rain_p": p_ref, "cw_p": p_cw, "rain_phase": phase_raw, "rain_peak_shape": shape_raw,
            "rain_phase_hours": phase_ref, "cw_phase_hours": phase_cw,
            "rain_rise_fraction": rise_ref, "cw_rise_fraction": rise_cw,
            "rain_period_hours": period_ref, "cw_period_hours": period_cw,
            "p_same": same["p"], "phase_same": same["phase"], "shape_same": same["shape"],
            "period_same": same["period"], "p_rel_diff": float(_lib_rel([p_ref], [p_cw])[0]),
            "call_same": bool((p_ref < RAIN_EJTK_ALPHA) == (p_cw < RAIN_EJTK_ALPHA)),
        })
    _rain_ejtk_write("rain_ejtk_rain.csv", rows, ("plan", "set", "design", "series_id"))
    return pd.DataFrame(rows)


def _rain_ejtk_rain_report(df):
    def four(d):
        return ", ".join(f"{int(d[c].astype(bool).sum())}/{len(d)}" for c in ("p_same", "phase_same", "shape_same",
                                                                             "period_same"))

    label = 'RAIN rain_rule="rain" vs rain 1.48.0 rain()'
    outputs = "p, phase, peak shape, period"
    long_ = df[df.method == "longitudinal"]
    ind = df[df.method == "independent"]
    equal, unequal = ind[ind.equal_groups.astype(bool)], ind[~ind.equal_groups.astype(bool)]
    report(f"{label}, longitudinal, identical: {outputs}", four(long_), RAIN_EJTK_EXPECTED["rain_long"])
    report(f"{label}, independent, every fold position equally filled, identical: {outputs}", four(equal),
           RAIN_EJTK_EXPECTED["rain_equal"])
    report(f"{label}, independent, unequal groups (missing samples or a period window), identical: {outputs}",
           four(unequal), RAIN_EJTK_EXPECTED["rain_unequal"])
    report(f"{label}, independent, unequal groups, rhythmic call (p < {RAIN_EJTK_ALPHA:g}) agrees",
           f"{int(unequal.call_same.astype(bool).sum())}/{len(unequal)}", RAIN_EJTK_EXPECTED["rain_unequal_call"])
    report(f"{label}, every series and plan, rhythmic call (p < {RAIN_EJTK_ALPHA:g}) agrees",
           f"{int(df.call_same.astype(bool).sum())}/{len(df)}", RAIN_EJTK_EXPECTED["rain_call"])


# --- Entry points -------------------------------------------------------------------------------------------------

def rain_ejtk_comparison(workers: int, rscript: str | None) -> None:
    """eJTK against the published program's frozen outputs; RAIN against rain() run live in R (in the background
    while Workbench runs)."""
    import time
    inputs = _rain_ejtk_inputs()
    units = _rain_ejtk_units(inputs)
    started, clock = None, time.perf_counter()
    stored = "rain() outputs taken from the stored results/rain_ejtk_rain.csv"
    if not rscript:
        print(f"Rscript not found: {stored}")
    else:
        try:
            started = _rain_ejtk_start_r(units, rscript, workers)
        except OSError as error:
            print(f"Rscript failed ({error}): {stored}")
    try:
        ejtk = _rain_ejtk_ejtk(inputs, workers)
        cw = _rain_ejtk_cw(units, workers)
    except BaseException:
        if started is not None:
            _rain_ejtk_stop_r(started)
        raise
    reference = None
    if started is not None:
        try:
            reference, version, seconds, cpu = _rain_ejtk_collect_r(started)
            print(f"{version}: rain() on {len(units)} series x plans in {len(started[1])} R processes: {cpu:.0f} s CPU, "
                  f"longest process {seconds:.0f} s; done {time.perf_counter() - clock:.0f} s after start")
        except (OSError, RuntimeError) as error:
            print(f"Rscript failed ({error}): {stored}")
    _rain_ejtk_ejtk_report(ejtk)
    rain = _rain_ejtk_rain(units, cw, reference)
    if rain is not None:
        _rain_ejtk_rain_report(rain)


RAIN_EJTK_PANELS = {
    "ejtk:period": ("eJTK period", "eJTK program period (h)", "Workbench period (h)", False),
    "ejtk:phase": ("eJTK phase", "eJTK program phase (h)", "Workbench phase (h)", False),
    "ejtk:tau": ("eJTK tau", "eJTK program tau", "Workbench tau", False),
    "ejtk:gamma_p": ("eJTK GammaP", "eJTK program GammaP", "Workbench GammaP", True),
    "rain:p_independent": ("RAIN p, independent", "rain() p-value", "Workbench p-value", True),
    "rain:p_longitudinal": ("RAIN p, longitudinal", "rain() p-value", "Workbench p-value", True),
    "rain:phase": ("RAIN peak time, both methods", "rain() peak (h)", "Workbench peak (h)", False),
    "note": ("", "", "", False),
}
RAIN_EJTK_GRID = (2, 4)


def rain_ejtk_figure_table() -> pd.DataFrame:
    e = read(RESULTS / "rain_ejtk_ejtk.csv")
    e = e[e.in_program_output.astype(bool) & e.tested_by_workbench.astype(bool)]
    parts = [_rows("ejtk:period", e.program_period_hours, e.cw_period_hours, e.period_same.astype(bool)),
             _rows("ejtk:phase", e.program_phase_hours, e.cw_phase_hours, e.phase_same.astype(bool)),
             _rows("ejtk:tau", e.program_tau, e.cw_tau, e.tau_same.astype(bool)),
             _rows("ejtk:gamma_p", e.program_gamma_p, e.cw_gamma_p, e.gamma_p_within.astype(bool))]
    lines = [f"eJTK (frozen program outputs, {len(e)} series):",
             f"period / phase / tau within {RAIN_EJTK_TOL:g}:",
             "   " + " / ".join(str(int(e[c].astype(bool).sum())) for c in ("period_same", "phase_same", "tau_same")),
             f"GammaP within {100 * RAIN_EJTK_TOL_GAMMA_P:g}%: {int(e.gamma_p_within.astype(bool).sum())}",
             f"Misses: {int((~e.tau_same.astype(bool)).sum())} series whose best templates tie",
             "(the program's C runtime cosine differs", "in the last bit); GammaP: SciPy's Gamma fit."]
    path = RESULTS / "rain_ejtk_rain.csv"
    if path.exists():
        r = read(path)
        ind, lon = r[r.method == "independent"], r[r.method == "longitudinal"]
        eq, uneq = ind[ind.equal_groups.astype(bool)], ind[~ind.equal_groups.astype(bool)]
        allsame = lambda d: int((d.p_same & d.phase_same & d.shape_same & d.period_same).astype(bool).sum())
        parts += [_rows("rain:p_independent", ind.rain_p, ind.cw_p, ind.p_same.astype(bool)),
                  _rows("rain:p_longitudinal", lon.rain_p, lon.cw_p, lon.p_same.astype(bool)),
                  _rows("rain:phase", r.rain_phase_hours, r.cw_phase_hours, r.phase_same.astype(bool))]
        lines += ["", "RAIN (rain() live, all four outputs identical):",
                  f"longitudinal {allsame(lon)}/{len(lon)}",
                  f"independent, equal groups {allsame(eq)}/{len(eq)}",
                  f"unequal groups: p {int(uneq.p_same.astype(bool).sum())}/{len(uneq)},",
                  f"   call at p < {RAIN_EJTK_ALPHA:g} agrees {int(uneq.call_same.astype(bool).sum())}/{len(uneq)}"]
    parts.append(_note("\n".join(lines)))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------ wavelet: WaveletComp 1.2 and pyBOAT 1.1.1
# Circadian Workbench's Morlet wavelet (`wavelets.analyze_wavelet`, the `wavelet_spectrum` action) against two
# references on synthetic records (data/wavelet_series.csv.gz, data/wavelet_plans.csv):
#   wavelet_rule="waveletcomp"  against WaveletComp 1.2 `analyze.wavelet` (R, GPL-2), run live through Rscript
#                               (run_wavelet in reference_libraries.R), make.pval = FALSE;
#   wavelet_rule="pyboat"       against pyBOAT 1.1.1 `WAnalyzer` (Python, GPL-3), imported directly without its GUI.
# Both references are black boxes: only their exported functions are called.
# An output agrees when max |Workbench - reference| <= 1e-9 x the reference's largest |value| for that output over the
# whole analysis (no floor); phases are compared circularly, in radians, against 1e-9 rad, where WaveletComp's
# amplitude exceeds 1e-6 of its maximum. Discrete outputs (number of periods, edge mask, 0/1 ridge, ridge row) must be
# equal. The summaries cover every cell; the *_points.csv files keep WAVELET_POINTS evenly spaced values per analysis
# and quantity for the figure.
# Needs from run_all.py: DATA, RESULTS, HERE, report, read, pool_map, np, pd, os, subprocess, tempfile, Path, _rows,
# _note.

WAVELET_TOL = 1e-9
WAVELET_POINTS = 6  #: plotted values per analysis and quantity (evenly spaced in time or period)
WAVELET_R_PROCESSES = 4  #: WaveletComp plans are split over at most this many Rscript processes (seeds are per plan)
WAVELET_WAVELETCOMP_VERSION = "1.2"

# Measured with Circadian Workbench 0.21.2 (2026-12-15); report() compares against these.
WAVELET_EXPECTED = {
    "waveletcomp_all": "113/113",
    "waveletcomp_worst": "1.7e-12 scaled, 5.1e-10 rad",
    "waveletcomp_refused": "60/60",
    "pyboat_all": "233/233",
    "pyboat_worst": "8.7e-14 scaled, 1e-13 rad",
}

#: Per-analysis outputs. Scaled float outputs (max difference / reference's largest magnitude), angles in radians, and
#: counts of cells or samples that differ. "exact" = every one within WAVELET_TOL or zero.
_WAVELET_WC_SCALED = ("period_grid", "power", "amplitude", "average_power", "edge_period", "ridge_period",
                      "ridge_amplitude")
_WAVELET_WC_ANGLES = ("phase_radians", "ridge_phase_radians")
_WAVELET_WC_COUNTS = ("periods_differing", "edge_mask_cells_differing", "ridge_cells_differing",
                      "ridge_row_samples_differing")
_WAVELET_PB_SCALED = ("period_grid", "gap_fill", "transform", "power", "average_power", "edge_period", "ridge_period",
                      "ridge_power", "ridge_amplitude")
_WAVELET_PB_ANGLES = ("ridge_phase_radians",)

WAVELET_PANELS = {
    "waveletcomp:ridge_period_h": ("Ridge period vs WaveletComp", "WaveletComp (h)", "Workbench (h)", True),
    "waveletcomp:ridge_amplitude": ("Ridge amplitude vs WaveletComp", "WaveletComp (its Ampl)", "Workbench", False),
    "waveletcomp:average_power": ("Time-averaged power vs WaveletComp", "WaveletComp", "Workbench", True),
    "note": ("", "", "", False),
    "pyboat:ridge_period_h": ("Ridge period vs pyBOAT", "pyBOAT (h)", "Workbench (h)", True),
    "pyboat:ridge_power": ("Ridge power vs pyBOAT", "pyBOAT", "Workbench", True),
    "pyboat:ridge_amplitude": ("Ridge amplitude vs pyBOAT", "pyBOAT (signal units)", "Workbench", True),
}
WAVELET_GRID = (2, 4)
#: For draw(): SUPTITLES["wavelet"] and CAPTIONS["wavelet"].
WAVELET_SUPTITLE = lambda t: ('Morlet wavelet: wavelet_rule="waveletcomp" reproduces WaveletComp 1.2 and '
                              'wavelet_rule="pyboat" reproduces pyBOAT 1.1.1')
WAVELET_CAPTION = ("Top: ridge (per-time power maximum on the ridge, inside the edge mask) and time-averaged power per period."
                   "\nBottom: pyBOAT's maximum ridge. Identical = within 1e-9 of the reference's largest value in that analysis.")


def _wavelet_fmt(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else repr(float(value))
    return str(value)


def _wavelet_write(name, rows, columns):
    lines = [",".join(columns)] + [",".join(_wavelet_fmt(row.get(c)) for c in columns) for row in rows]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_bytes(("\n".join(lines) + "\n").encode("ascii"))


def _wavelet_inputs():
    plans = read(DATA / "wavelet_plans.csv").to_dict("records")
    frame = pd.read_csv(DATA / "wavelet_series.csv.gz", float_precision="round_trip")
    series = {k: g.sort_values("index")["value"].to_numpy(float) for k, g in frame.groupby("series", sort=True)}
    return plans, series


def _wavelet_bound(value):
    return None if value is None or not np.isfinite(value) else float(value)


def _wavelet_scaled(cw, ref):
    """max |cw - ref| / max |ref| (complex allowed); inf when shapes or the missing-value pattern differ."""
    cw, ref = np.asarray(cw), np.asarray(ref)
    if cw.shape != ref.shape:
        return np.inf
    fin = np.isfinite(ref)
    if (fin != np.isfinite(cw)).any():
        return np.inf
    if not fin.any():
        return 0.0
    diff = float(np.max(np.abs(cw[fin] - ref[fin])))
    scale = float(np.max(np.abs(ref[fin])))
    return diff / scale if scale > 0 else (0.0 if diff == 0 else np.inf)


def _wavelet_angle(cw, ref, where=None):
    d = np.abs(np.angle(np.exp(1j * (np.asarray(cw, float) - np.asarray(ref, float)))))
    d = d[where] if where is not None else d.ravel()
    return float(np.max(d)) if d.size else 0.0


def _wavelet_pick(count, k=WAVELET_POINTS):
    """k evenly spaced positions out of count (all of them when count <= k)."""
    return np.unique(np.round(np.linspace(0, count - 1, min(k, count))).astype(int)) if count else np.zeros(0, int)


def _wavelet_points(rows, quantity, plan, at, ref, cw, scale):
    for a, r, c in zip(at, ref, cw):
        same = (np.isnan(r) and np.isnan(c)) or abs(c - r) <= WAVELET_TOL * scale
        rows.append({"quantity": quantity, "plan": plan["plan"], "at": float(a),
                     "reference": float(r), "workbench": float(c), "exact": bool(same)})


def _wavelet_ridge_rows(power, ridge, valid):
    """Period over time, one rule for both: per-time argmax of power, kept where that cell is on the 0/1 ridge and inside
    the edge mask (the Workbench's ridge_period_hours rule without p-values)."""
    best = np.argmax(np.nan_to_num(power, nan=-np.inf), axis=0)
    cols = np.arange(power.shape[1])
    return best, ridge[best, cols].astype(bool) & valid[best, cols]


def _wavelet_exact(row, scaled, angles, counts):
    values = [row.get(k) for k in scaled + angles]
    return (all(v is None or (np.isfinite(v) and v <= WAVELET_TOL) for v in values)
            and all(row.get(k) == 0 for k in counts))


def _wavelet_waveletcomp_one(job):
    """One plan: Workbench (wavelet_rule="waveletcomp") against the WaveletComp binaries in folder."""
    from circadian_workbench import wavelets
    plan, x, folder, meta = job
    row = {k: plan[k] for k in ("set", "plan", "series", "samples", "interval_hours")}
    row["waveletcomp_status"] = meta["status"]
    if meta["status"] != "ok":
        row["waveletcomp_message"] = meta["message"]
        return row, []
    nr, nc, dt = int(meta["rows"]), int(meta["columns"]), float(plan["interval_hours"])

    def get(field, matrix=True, dtype="<f8"):
        a = np.fromfile(Path(folder) / f"{plan['plan']}__{field}.bin", dtype=dtype)
        return a.reshape((nr, nc), order="F") if matrix else a

    row["periods"] = nr
    row["exact"] = False
    try:
        cw = wavelets.analyze_wavelet(x, np.arange(x.size) * dt, period_min_hours=_wavelet_bound(plan["lower_hours"]),
                                      period_max_hours=_wavelet_bound(plan["upper_hours"]), dj=float(plan["dj"]),
                                      loess_span=0.0, n_sim=0, wavelet_rule="waveletcomp")
    except Exception as error:  # noqa: BLE001 - a refusal is an outcome, scored as a miss
        row["workbench_error"] = " ".join(str(error).replace(",", ";").split())[:200]
        return row, []
    periods = get("Period", matrix=False)
    row["periods_differing"] = abs(int(cw["periods_hours"].size) - nr)
    if row["periods_differing"]:
        return row, []
    power_ref, amp_ref, phase_ref = get("Power"), get("Ampl"), get("Phase")
    ridge_ref = get("Ridge", dtype="i1").astype(bool)
    coi_ref = 2 ** get("coi.2", matrix=False)[2:nc + 2]  # the edge polygon: per-sample values follow two border entries
    mask_ref = periods[:, None] <= coi_ref[None, :]
    row["period_grid"] = _wavelet_scaled(cw["periods_hours"], periods)
    row["power"] = _wavelet_scaled(cw["power"], power_ref)
    row["amplitude"] = _wavelet_scaled(cw["amplitude"], amp_ref)
    row["phase_radians"] = _wavelet_angle(cw["phase_radians"], phase_ref, amp_ref > 1e-6 * np.max(amp_ref))
    row["average_power"] = _wavelet_scaled(cw["power_average"], get("Power.avg", matrix=False))
    row["edge_period"] = _wavelet_scaled(cw["coi_hours"], coi_ref)
    row["edge_mask_cells_differing"] = int((mask_ref != cw["valid_mask"]).sum())
    row["ridge_cells_differing"] = int((ridge_ref != cw["ridge"]).sum())
    best_ref, keep_ref = _wavelet_ridge_rows(power_ref, ridge_ref, mask_ref)
    best_cw, keep_cw = _wavelet_ridge_rows(cw["power"], cw["ridge"], cw["valid_mask"])
    row["ridge_row_samples_differing"] = int(((best_ref != best_cw) | (keep_ref != keep_cw)).sum())
    cols = np.arange(nc)
    period_ref = np.where(keep_ref, periods[best_ref], np.nan)
    period_cw = cw["ridge_period_hours"]
    row["ridge_period"] = _wavelet_scaled(period_cw, period_ref)
    ampl_ref = np.where(keep_ref, amp_ref[best_ref, cols], np.nan)
    ampl_cw = np.where(keep_cw, cw["amplitude"][best_cw, cols], np.nan)
    row["ridge_amplitude"] = _wavelet_scaled(ampl_cw, ampl_ref)
    both = keep_ref & keep_cw
    row["ridge_phase_radians"] = _wavelet_angle(cw["phase_radians"][best_cw, cols], phase_ref[best_ref, cols], both)
    row["exact"] = _wavelet_exact(row, _WAVELET_WC_SCALED, _WAVELET_WC_ANGLES, _WAVELET_WC_COUNTS)
    points = []
    times = np.flatnonzero(keep_ref | keep_cw)
    t = times[_wavelet_pick(times.size)]
    hours = t * dt
    _wavelet_points(points, "ridge_period_h", plan, hours, period_ref[t], period_cw[t], np.nanmax(period_ref, initial=0))
    _wavelet_points(points, "ridge_amplitude", plan, hours, ampl_ref[t], ampl_cw[t], np.nanmax(ampl_ref, initial=0))
    k = _wavelet_pick(nr)
    avg_ref = get("Power.avg", matrix=False)
    _wavelet_points(points, "average_power", plan, periods[k], avg_ref[k], cw["power_average"][k], np.max(np.abs(avg_ref)))
    return row, points


def _wavelet_pyboat_one(job):
    """One plan: Workbench (wavelet_rule="pyboat") against pyBOAT's WAnalyzer, the route pyBOAT's users take."""
    import pyboat
    from pyboat import core
    from circadian_workbench import wavelets
    plan, x = job
    dt = float(plan["interval_hours"])
    row = {k: plan[k] for k in ("set", "plan", "series", "samples", "interval_hours")}
    lower = _wavelet_bound(plan["lower_hours"]) or 2 * dt
    upper = _wavelet_bound(plan["upper_hours"]) or np.floor(x.size / 3) * dt
    count = int(np.floor(np.log2(upper / lower) / float(plan["dj"]))) + 1
    periods = lower * 2 ** (np.arange(count) * float(plan["dj"]))  # WaveletComp's grid; WAnalyzer re-spaces it evenly
    gaps = ~np.isfinite(x)
    row["missing_samples"] = int(gaps.sum())
    filled = core.interpolate_NaNs(x) if gaps.any() else x  # pyBOAT's documented route for missing samples
    wa = pyboat.WAnalyzer(periods, dt, time_unit_label="h")
    power_ref, transform_ref = wa.compute_spectrum(filled, do_plot=False)
    ridge = wa.get_maxRidge(power_thresh=0)
    average_ref = np.asarray(wa.get_averaged_spectrum(), float)
    edge_ref = np.asarray(core.get_COI_branches(np.arange(x.size) * dt)[0], float)
    grid_ref = np.asarray(wa.periods, float)
    row["periods"] = int(grid_ref.size)
    row["exact"] = False
    try:
        cw = wavelets.analyze_wavelet(x, np.arange(x.size) * dt, period_min_hours=float(periods[0]),
                                      period_max_hours=float(periods[-1]), wavelet_rule="pyboat",
                                      period_count=int(periods.size), n_sim=0)
    except Exception as error:  # noqa: BLE001 - a refusal is an outcome, scored as a miss
        row["workbench_error"] = " ".join(str(error).replace(",", ";").split())[:200]
        return row, []
    row["period_grid"] = _wavelet_scaled(cw["periods_hours"], grid_ref)
    row["gap_fill"] = _wavelet_scaled(cw["processed_values"], filled) if gaps.any() else None
    row["transform"] = _wavelet_scaled(cw["wave_real"] + 1j * cw["wave_imag"], transform_ref)
    row["power"] = _wavelet_scaled(cw["power"], power_ref)
    row["average_power"] = _wavelet_scaled(cw["power_average"], average_ref)
    row["edge_period"] = _wavelet_scaled(cw["coi_hours"], edge_ref)
    ref = {k: ridge[k].to_numpy(float) for k in ("periods", "power", "amplitude", "phase")}
    period_cw = cw["periods_hours"][cw["ridge_index"]]
    row["ridge_period"] = _wavelet_scaled(period_cw, ref["periods"])
    row["ridge_power"] = _wavelet_scaled(cw["ridge_power"], ref["power"])
    row["ridge_amplitude"] = _wavelet_scaled(cw["ridge_amplitude"], ref["amplitude"])
    row["ridge_phase_radians"] = (_wavelet_angle(cw["ridge_phase_radians"], ref["phase"])
                                  if cw["ridge_phase_radians"].shape == ref["phase"].shape else np.inf)
    row["exact"] = _wavelet_exact(row, _WAVELET_PB_SCALED, _WAVELET_PB_ANGLES, ())
    points = []
    if period_cw.shape == ref["periods"].shape:
        t = _wavelet_pick(x.size)
        for quantity, key, ours in (("ridge_period_h", "periods", period_cw), ("ridge_power", "power", cw["ridge_power"]),
                                    ("ridge_amplitude", "amplitude", cw["ridge_amplitude"])):
            _wavelet_points(points, quantity, plan, t * dt, ref[key][t], ours[t], np.max(np.abs(ref[key])))
    return row, points


def _wavelet_run_r(plans, series, rscript, workers, work):
    """WaveletComp on every plan marked for it, split over a few Rscript processes; returns plan -> (meta, folder)."""
    groups = [plans[i::max(1, min(workers, WAVELET_R_PROCESSES))] for i in range(max(1, min(workers, WAVELET_R_PROCESSES)))]
    procs = []
    for g, group in enumerate(groups):
        folder = work / f"r{g}"
        folder.mkdir()
        lines = ["plan,interval_hours,dj,lower_hours,upper_hours,value"]
        for p in group:
            head = ",".join([p["plan"], repr(float(p["interval_hours"])), repr(float(p["dj"]))] +
                            ["" if _wavelet_bound(p[k]) is None else repr(float(p[k])) for k in ("lower_hours", "upper_hours")])
            lines.extend(f"{head},{'' if not np.isfinite(v) else repr(v)}" for v in series[p["series"]].tolist())
        (folder / "input.csv").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
        procs.append((folder, subprocess.Popen(
            [str(rscript), str(HERE / "reference_libraries.R"), "wavelet", str(folder / "input.csv"), str(folder)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))))
    finished = [(folder, proc, *proc.communicate()) for folder, proc in procs]  # wait for all before any raise
    found, version = {}, ""
    for folder, proc, out, err in finished:
        if proc.returncode != 0:
            errors = [line for line in err.splitlines() if line.startswith("Error")]
            raise RuntimeError(errors[-1] if errors else err.strip()[-500:])
        version = out.strip().splitlines()[-1]
        meta = pd.read_csv(folder / "wavelet_meta.csv", dtype=str, keep_default_na=False)
        for m in meta.to_dict("records"):
            found[m["plan"]] = (m, str(folder))
    return found, version


def _wavelet_report_waveletcomp(label):
    table = read(RESULTS / "wavelet_waveletcomp.csv")
    ok = table[table.waveletcomp_status == "ok"]
    refused = table[table.waveletcomp_status != "ok"]
    gapped = table[table.set.isin(["gaps", "heldout_gaps"])]
    exact = ok.exact.astype(str).str.lower().eq("true")
    report(f"{label}, analyses with every output within {WAVELET_TOL:g} (grid, power, amplitude, phase, time-averaged "
           "power, edge, ridge)", f"{int(exact.sum())}/{len(ok)}", WAVELET_EXPECTED["waveletcomp_all"])
    scaled = ok[list(_WAVELET_WC_SCALED)].to_numpy(float)
    angles = ok[list(_WAVELET_WC_ANGLES)].to_numpy(float)
    report(f"{label}, largest difference", f"{np.nanmax(scaled):.2g} scaled, {np.nanmax(angles):.2g} rad",
           WAVELET_EXPECTED["waveletcomp_worst"])
    report(f"{label}, records with missing samples refused by WaveletComp",
           f"{int(refused.set.isin(['gaps', 'heldout_gaps']).sum())}/{len(gapped)}", WAVELET_EXPECTED["waveletcomp_refused"])


def _wavelet_report_pyboat(label):
    table = read(RESULTS / "wavelet_pyboat.csv")
    exact = table.exact.astype(str).str.lower().eq("true")
    report(f"{label}, analyses with every output within {WAVELET_TOL:g} (grid, gap fill, transform, power, "
           "time-averaged power, edge, ridge)", f"{int(exact.sum())}/{len(table)}", WAVELET_EXPECTED["pyboat_all"])
    scaled = table[list(_WAVELET_PB_SCALED)].to_numpy(float)
    angles = table[list(_WAVELET_PB_ANGLES)].to_numpy(float)
    report(f"{label}, largest difference", f"{np.nanmax(scaled):.2g} scaled, {np.nanmax(angles):.2g} rad",
           WAVELET_EXPECTED["pyboat_worst"])


def wavelet_comparison(workers: int, rscript: str | None) -> None:
    """Workbench's Morlet wavelet against WaveletComp 1.2 (R) and pyBOAT 1.1.1 (Python)."""
    from importlib import metadata
    RESULTS.mkdir(parents=True, exist_ok=True)
    plans, series = _wavelet_inputs()
    head = ["set", "plan", "series", "samples", "interval_hours", "periods"]
    point_columns = ["quantity", "plan", "at", "reference", "workbench", "exact"]

    try:
        pb_version = metadata.version("pyboat")
        import pyboat  # noqa: F401 - only to fail early when it is missing
    except (metadata.PackageNotFoundError, ImportError) as error:
        pb_version = None
        print(f"pyBOAT not available ({error}): pyBOAT rows kept as stored")
    if pb_version:
        jobs = [(p, series[p["series"]]) for p in plans if p["pyboat"]]
        done = pool_map(_wavelet_pyboat_one, jobs, workers)
        _wavelet_write("wavelet_pyboat.csv", [r for r, _ in done],
                       head + ["missing_samples", "workbench_error"] + list(_WAVELET_PB_SCALED) + list(_WAVELET_PB_ANGLES)
                       + ["exact"])
        _wavelet_write("wavelet_pyboat_points.csv", [q for _, pts in done for q in pts], point_columns)
    if (RESULTS / "wavelet_pyboat.csv").exists():
        _wavelet_report_pyboat(f"Wavelet (wavelet_rule=\"pyboat\") vs pyBOAT {pb_version or '1.1.1'} WAnalyzer")

    wc_plans = [p for p in plans if p["waveletcomp"]]
    reference = None
    if not rscript:
        print("Rscript not found: WaveletComp rows kept as stored")
    else:
        try:
            with tempfile.TemporaryDirectory(prefix="cw_wavelet_r_") as work:
                found, version = _wavelet_run_r(wc_plans, series, rscript, workers, Path(work))
                jobs = [(p, series[p["series"]], found[p["plan"]][1], found[p["plan"]][0]) for p in wc_plans]
                reference = pool_map(_wavelet_waveletcomp_one, jobs, workers)
        except (OSError, RuntimeError, KeyError) as error:
            print(f"Rscript failed ({error}): WaveletComp rows kept as stored")
    if reference is not None:
        print(version)
        _wavelet_write("wavelet_waveletcomp.csv", [r for r, _ in reference],
                       head + ["waveletcomp_status", "waveletcomp_message", "workbench_error"] + list(_WAVELET_WC_SCALED)
                       + list(_WAVELET_WC_ANGLES) + list(_WAVELET_WC_COUNTS) + ["exact"])
        _wavelet_write("wavelet_waveletcomp_points.csv", [q for _, pts in reference for q in pts], point_columns)
    if (RESULTS / "wavelet_waveletcomp.csv").exists():
        _wavelet_report_waveletcomp(f"Wavelet (wavelet_rule=\"waveletcomp\") vs WaveletComp {WAVELET_WAVELETCOMP_VERSION} "
                                    "analyze.wavelet")


def wavelet_figure_table() -> pd.DataFrame:
    parts = []
    texts = []
    for ref, name in (("waveletcomp", "WaveletComp 1.2"), ("pyboat", "pyBOAT 1.1.1")):
        pts = read(RESULTS / f"wavelet_{ref}_points.csv")
        pts["exact"] = pts.exact.astype(str).str.lower().eq("true")
        for quantity, d in pts.groupby("quantity", sort=True):
            parts.append(_rows(f"{ref}:{quantity}", d.reference, d.workbench, d.exact.to_numpy(bool), plan=d.plan.to_numpy()))
        table = read(RESULTS / f"wavelet_{ref}.csv")
        if ref == "waveletcomp":
            refused = int((table.waveletcomp_status != "ok").sum())
            table = table[table.waveletcomp_status == "ok"]
        exact = table.exact.astype(str).str.lower().eq("true")
        texts.append(f"{name}: every output within 1e-9\non {int(exact.sum())}/{len(table)} analyses"
                     + (f"\n(refuses {refused} records with gaps)" if ref == "waveletcomp" else ""))
    parts.append(_note("\n\n".join(texts) + "\n\nWithin 1e-9 = max difference\n<= 1e-9 x the reference's largest\n"
                       f"value, over every cell.\nPlotted: {WAVELET_POINTS} evenly spaced values\nper analysis and quantity."))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------- near-24 h period accuracy (known truth)
#
# Tackenberg & Hughey (2021, PLOS Comput Biol 17:e1008567) showed that the standard chi-square periodogram pulls
# true periods just above 24 h down towards 24 h. This row measures every Workbench period method on synthetic
# cosines of known period 23.5-25.0 h (0.1 h steps; 6, 8 and 10 days; 6- and 30-minute sampling; noise SD 30% of the
# amplitude; seeds 0-2), as listed in DATA/near_24h_plans.csv. Each record is generated here from its plan row
# (mesor 10, amplitude 1, peak at hour 0, numpy default_rng(seed) normal noise), so no series file is shipped.
# Search band 18-30 h; bin_minutes = the record's own sampling step.

NEAR24_METHODS = (("lomb", "lomb", {}), ("chi_square", "chi_square", {}),
                  ("chi_square_workbench", "chi_square", {"chi_square_period_rule": "workbench"}),
                  ("f", "f", {}), ("mesa", "mesa", {}), ("fft_nlls", "fft_nlls", {}))
NEAR24_LABELS = {"lomb": "Lomb-Scargle", "chi_square": "Chi-square, zeitgebr rule",
                 "chi_square_workbench": "Chi-square, workbench rule", "f": "F periodogram", "mesa": "MESA",
                 "fft_nlls": "FFT-NLLS"}
# Measured with Circadian Workbench 0.21.2 (2026-12-15): mean error (h) at true 24.1-24.5 h, 6 d / 8 d / 10 d.
NEAR24_EXPECTED = {"lomb": "+0.010 / +0.017 / +0.005", "chi_square": "-0.020 / -0.047 / -0.073",
                   "chi_square_workbench": "-0.450 / -0.433 / -0.257", "f": "-0.018 / +0.017 / +0.007",
                   "mesa": "+0.029 / +0.023 / +0.012", "fft_nlls": "+0.017 / +0.023 / +0.011"}


def _near24_record(days, sample_minutes, period, seed, noise_percent):
    from circadian_workbench.models import Recording
    count = int(round(days * 24.0 * 60.0 / sample_minutes))
    stamps = pd.date_range(pd.Timestamp("2026-01-01"), periods=count, freq=f"{int(round(sample_minutes))}min")
    hours = np.arange(count, dtype=float) * sample_minutes / 60.0
    values = 10.0 + np.cos(2.0 * np.pi * hours / period)
    values = values + np.random.default_rng(seed).normal(0.0, noise_percent / 100.0, count)
    return Recording(f"synthetic cosine {period:g} h", pd.DataFrame({"timestamp": stamps, "activity": values}),
                     float(sample_minutes), "synthetic_test", "period-methods-fixture")


def _near24_one(plan):
    from circadian_workbench import analysis, period_methods
    warnings.filterwarnings("ignore")
    rec = _near24_record(plan["days"], plan["sample_minutes"], plan["true_period_h"], plan["seed"],
                         plan["noise_percent"])
    out = []
    for name, method, extra in NEAR24_METHODS:
        cfg = analysis.normalized_config({"bin_minutes": int(round(rec.sample_interval_minutes)),
                                          "period_min_hours": 18, "period_max_hours": 30, **extra})
        try:
            est = period_methods.estimate_period(analysis.select_frame(rec, cfg), cfg, method).period_hours
        except Exception:  # noqa: BLE001 - a method that finds no period scores as missing
            est = None
        out.append({**plan, "method": name, "period_h": est})
    return out


def _near24_summary(df):
    near = df[(df.true_period_h >= 24.05) & (df.true_period_h <= 24.55)]
    return near.groupby(["method", "days"]).error_h.mean().unstack()


def near_24h(workers: int) -> pd.DataFrame:
    plans = read(DATA / "near_24h_plans.csv").to_dict("records")
    plans.sort(key=lambda p: (-p["days"] * 60 / p["sample_minutes"], p["record"]))
    df = pd.DataFrame([row for rows in pool_map(_near24_one, plans, workers) for row in rows])
    df["error_h"] = df.period_h - df.true_period_h
    order = {name: i for i, (name, _, _) in enumerate(NEAR24_METHODS)}
    df = df.assign(_m=df.method.map(order)).sort_values(["record", "_m"]).drop(columns="_m").reset_index(drop=True)
    df = save(df, "near_24h_periods.csv", keep_real=False)
    table = _near24_summary(df)
    for name, _, _ in NEAR24_METHODS:
        report(f"Near-24 h known truth, {NEAR24_LABELS[name]}: mean period error (h) at true 24.1-24.5 h, 6 / 8 / 10 days",
               " / ".join(f"{table.loc[name, d]:+.3f}" for d in (6, 8, 10)), NEAR24_EXPECTED.get(name, "?"))
    return df


def near_24h_figure_table() -> pd.DataFrame:
    df = read(RESULTS / "near_24h_periods.csv")
    parts = [_rows(name, df.true_period_h[df.method == name], df.period_h[df.method == name])
             for name, _, _ in NEAR24_METHODS]
    table = _near24_summary(df)
    lines = [f"{NEAR24_LABELS[n]}:\n  " + " / ".join(f"{table.loc[n, d]:+.3f}" for d in (6, 8, 10))
             for n, _, _ in NEAR24_METHODS]
    parts.append(_note("Mean error (h) at true 24.1-24.5 h,\n6 / 8 / 10-day records:\n" + "\n".join(lines)
                       + f"\n\n{df.record.nunique()} records: 16 periods x 3 lengths\nx 2 sampling steps x 3 seeds"))
    return pd.concat(parts, ignore_index=True)


NEAR24_PANELS = {name: (NEAR24_LABELS[name], "True period (h)", "Estimated period (h)", False)
                 for name, _, _ in NEAR24_METHODS}
NEAR24_PANELS["note"] = ("", "", "", False)
NEAR24_GRID = (2, 4)


# ------------------------------------------------------------------------------------------------ figures
# Every figure is drawn from results/*.csv alone: x = the reference's value (BioDare2, an external library or the known
# truth), y = Workbench's, one dot per value, with the identity line and a least-squares line. figure_tables() builds
# the exact plotted values (one long table per figure; "panel" says where a row is drawn); draw() renders a table.

BLUE, RED, TEAL, ORANGE, GREY, DARK = "#4878A8", "#c0392b", "#0e8f8f", "#d98a17", "#9a9a9a", "#303030"

#: Per figure: panel key -> (title, x label, y label, log axes). Panels are drawn in this order, row by row.
PANELS = {
    "fft_nlls_vs_biodare2": {
        "at_biodare2_count:period": ("Period, at BioDare2's count", "BioDare2 period (h)", "Workbench period (h)", True),
        "at_biodare2_count:phase": ("Phase, at BioDare2's count", "BioDare2 phase (h)", "Workbench phase (h)", False),
        "at_biodare2_count:amplitude": ("Amplitude, at BioDare2's count", "BioDare2 amplitude", "Workbench amplitude", True),
        "count": ("Component count, every trace", "BioDare2's count", "Workbench automatic count", False),
        "automatic_count:period": ("Period, end to end", "BioDare2 period (h)", "Workbench period (h)", True),
        "automatic_count:phase": ("Phase, end to end", "BioDare2 phase (h)", "Workbench phase (h)", False),
        "automatic_count:amplitude": ("Amplitude, end to end", "BioDare2 amplitude", "Workbench amplitude", True),
        "note": ("", "", "", False),
    },
    "period_methods_vs_biodare2": {
        "LSPR:period": ("Lomb-Scargle period", "BioDare2 period (h)", "Workbench period (h)", False),
        "EPR:period": ("Enright chi-square period", "BioDare2 period (h)", "Workbench period (h)", False),
        "MESA:period": ("MESA period", "BioDare2 period (h)", "Workbench period (h)", False),
        "MFourFit:period": ("MFourFit period", "BioDare2 period (h)", "Workbench period (h)", False),
        "LSPR:p": ("Lomb-Scargle p-value", "BioDare2 p-value", "Workbench p-value", True),
        "EPR:p": ("Enright chi-square p-value", "BioDare2 p-value", "Workbench p-value", True),
        "note": ("", "", "", False),
    },
    "detrend_vs_biodare2": {
        "given:baseline": ("Baseline, given BioDare2's end points", "BioDare2 output", "Workbench output", False),
        "given:amp_baseline": ("Amp&baseline, given BioDare2's end points", "BioDare2 output", "Workbench output", False),
        "own:baseline": ("Baseline, Workbench's own end points", "BioDare2 output", "Workbench output", False),
        "own:amp_baseline": ("Amp&baseline, Workbench's own end points", "BioDare2 output", "Workbench output", False),
    },
    "known_truth": {
        "mesa:default": ("MESA, default (order n/3)", "True period (h)", "Estimated period (h)", False),
        "mesa:preset": ("MESA, BioDare2-compatible", "True period (h)", "Estimated period (h)", False),
        "mesa:burg": ("MESA, Burg (mesa_burg)", "True period (h)", "Estimated period (h)", False),
        "lomb:paired": ("Lomb-Scargle amplitude, default", "True average-peak amplitude", "Estimated amplitude", True),
        "lomb:biodare": ("Lomb-Scargle amplitude, BioDare2 rule", "True average-peak amplitude", "Estimated amplitude", True),
        "note": ("", "", "", False),
        "baseline:workbench_default": ("Baseline, default (AR 30)", "True value", "Detrended value", False),
        "baseline:workbench_preset": ("Baseline, BioDare2-compatible (forward AR 12)", "True value", "Detrended value", False),
        "baseline:biodare2": ("Baseline, BioDare2 itself", "True value", "Detrended value", False),
        "amp_baseline:workbench_default": ("Amp&baseline, default (AR 30)", "True value", "Detrended value", False),
        "amp_baseline:workbench_preset": ("Amp&baseline, BioDare2-compatible (forward AR 12)", "True value", "Detrended value", False),
        "amp_baseline:biodare2": ("Amp&baseline, BioDare2 itself", "True value", "Detrended value", False),
    },
    "libraries": {
        "astropy": ("Lomb-Scargle best period", "astropy (h)", "Workbench (h)", False),
        "memspectrum": ("MESA Burg residual variance", "memspectrum", "Workbench", True),
        "statsmodels": ("MESA Burg peak period", "statsmodels (h)", "Workbench (h)", False),
        "cosinorpy": ("Cosinor amplitude", "CosinorPy", "Workbench", True),
        "zeitgebr": ("Enright chi-square best period", "zeitgebr (h)", "Workbench (h)", False),
        "metacycle_rule": ('JTK_CYCLE p-value, jtk_rule="metacycle"', "MetaCycle", "Workbench", True),
        "metacycle": ("JTK_CYCLE p-value, default rule", "MetaCycle", "Workbench", True),
        "note": ("", "", "", False),
    },
}
GRID = {"fft_nlls_vs_biodare2": (2, 4), "period_methods_vs_biodare2": (2, 4), "detrend_vs_biodare2": (2, 2),
        "known_truth": (4, 3), "libraries": (2, 4)}
#: The rows matched in 0.21 (their code sits above): panels and grids registered with the rest.
MATCHED = {"circacompare": "CIRCACOMPARE", "nonparametric": "NONPARAMETRIC", "rain_ejtk": "RAIN_EJTK",
           "wavelet": "WAVELET", "near_24h": "NEAR24"}
for _slug, _prefix in MATCHED.items():
    PANELS[_slug] = globals()[f"{_prefix}_PANELS"]
    GRID[_slug] = globals()[f"{_prefix}_GRID"]


def _rows(panel, x, y, exact=None, **extra):
    d = pd.DataFrame({"panel": panel, "x": np.asarray(x, float), "y": np.asarray(y, float)})
    d["exact"] = pd.Series(exact, dtype="boolean").to_numpy() if exact is not None else pd.NA
    for k, v in extra.items():
        d[k] = v
    return d


def _note(text):
    return pd.DataFrame({"panel": ["note"], "text": [text]})


def _rel_ok(a, b, tol):
    return pd.Series(_lib_rel(a, b) <= tol)


def figure_tables() -> dict[str, pd.DataFrame]:
    out = {}

    f = read(RESULTS / "fft_nlls_vs_biodare2.csv")
    t = fft_nlls_traces(f)
    parts = []
    for fit in ("at_biodare2_count", "automatic_count"):
        d = f[(f.fit == fit) & f.biodare2_period_h.notna()]
        for o, col in (("period", "period_h"), ("phase", "phase_h"), ("amplitude", "amplitude")):
            parts.append(_rows(f"{fit}:{o}", d[f"biodare2_{col}"], d[f"workbench_{col}"], d[f"{o}_exact"], set=d.set.to_numpy()))
    counts = t.groupby(["biodare2_components", "workbench_components"]).size().rename("traces").reset_index()
    parts.append(_rows("count", counts.biodare2_components, counts.workbench_components, traces=counts.traces.to_numpy()))
    lines = ["Traces with every component identical:"]
    for s in ("real", "synthetic"):
        d = t[t.set == s]
        lines += [f"{s.capitalize()}: {frac(d.exact_at_biodare2_count)} at BioDare2's count,",
                  f"   {frac(d.exact_end_to_end)} end to end (count agrees {frac(d.count_matches)})"]
    lines += ["", "End to end: components paired in period", "order on traces where the counts agree."]
    parts.append(_note("\n".join(lines)))
    out["fft_nlls_vs_biodare2"] = pd.concat(parts, ignore_index=True)

    p = read(RESULTS / "period_methods_vs_biodare2.csv")
    parts = []
    for code in METHODS:
        d = p[(p.method == code) & p.biodare2_period_h.notna()]
        parts.append(_rows(f"{code}:period", d.biodare2_period_h, d.workbench_period_h, d.period_exact, set=d.set.to_numpy()))
        if code in ("LSPR", "EPR"):
            d = p[(p.method == code) & p.biodare2_p.notna()]
            parts.append(_rows(f"{code}:p", d.biodare2_p, d.workbench_p, d.p_exact, set=d.set.to_numpy()))
    lines = ["Rejected or not, as BioDare2:"] + [f"{METHODS[c][1]}: {frac(p[p.method == c].call_exact)}" for c in METHODS]
    m = p[p.method == "MESA"]
    lines += ["", f"MESA called on BioDare2's own hours:", f"period identical {frac(m.direct_call_period_exact)}"]
    parts.append(_note("\n".join(lines)))
    out["period_methods_vs_biodare2"] = pd.concat(parts, ignore_index=True)

    pts = read(RESULTS / "detrend_vs_biodare2_points.csv")
    s = pts[pts.kind == "sample"]
    parts = []
    for mode in ("baseline", "amp_baseline"):
        d = s[(s["mode"] == mode) & s.workbench_given.notna()]
        parts.append(_rows(f"given:{mode}", d.biodare2, d.workbench_given, d.workbench_given_exact, set=d.set.to_numpy()))
        d = s[s["mode"] == mode]
        parts.append(_rows(f"own:{mode}", d.biodare2, d.workbench_preset, d.workbench_preset_exact, set=d.set.to_numpy()))
    out["detrend_vs_biodare2"] = pd.concat(parts, ignore_index=True)

    k = read(RESULTS / "known_truth_periods.csv")
    parts = [_rows(f"mesa:{v}", k.true_period_h, k[f"mesa_{c}_period_h"])
             for v, c in (("default", "default"), ("preset", "biodare2_preset"), ("burg", "burg"))]
    parts += [_rows(f"lomb:{r}", k.true_average_peak_amplitude, k[f"lomb_{r}_peak_amplitude"]) for r in ("paired", "biodare")]
    e = pts[pts.kind == "truth_end"]
    for mode in ("baseline", "amp_baseline"):
        d = e[e["mode"] == mode]
        parts += [_rows(f"{mode}:{v}", d.truth, d[v]) for v in ("workbench_default", "workbench_preset", "biodare2")]
    med = {c: (k[f"mesa_{c}_period_h"] - k.true_period_h).abs().median() for c in ("default", "biodare2_preset", "burg")}
    amp = {r: 100 * k[f"lomb_{r}_amplitude_error"].median() for r in ("paired", "biodare")}
    tr = read(RESULTS / "detrend_vs_biodare2.csv")
    tr = tr[tr.trace.isin(e.trace.unique())]
    rmse = {m: " / ".join(f"{tr[f'{m}_end_rmse_{c}'].median():.3f}"
                          for c in ("workbench_default", "workbench_biodare2_preset", "biodare2"))
            for m in ("baseline", "amp_baseline")}
    parts.append(_note(f"Median period error (h):\ndefault {med['default']:.2f}, BioDare2-compatible "
                       f"{med['biodare2_preset']:.2f},\nBurg {med['burg']:.2f}\n\nMedian amplitude error:\n"
                       f"default {amp['paired']:.1f}%, BioDare2 rule {amp['biodare']:.1f}%\n\n"
                       f"Detrend rows: the first and last 12 h of\nthe {e.trace.nunique()} truth traces, each centred\n"
                       "(amp&baseline: scaled) as scored.\nMedian RMSE, default / compatible / BioDare2:\n"
                       f"baseline {rmse['baseline']}\namp&baseline {rmse['amp_baseline']}"))
    out["known_truth"] = pd.concat(parts, ignore_index=True)

    lomb = read(RESULTS / "library_lomb_scargle.csv")
    mesa = read(RESULTS / "library_mesa_burg.csv")
    cos = read(RESULTS / "library_cosinor.csv")
    chi = read(RESULTS / "library_chi_square.csv")
    jtk = read(RESULTS / "library_jtk.csv")
    out["libraries"] = pd.concat([
        _rows("astropy", lomb.astropy_best_period_hours, lomb.cw_best_period_hours, lomb.best_period_equal.astype(bool)),
        _rows("memspectrum", mesa.memspectrum_residual_variance, mesa.cw_residual_variance,
              _rel_ok(mesa.cw_residual_variance, mesa.memspectrum_residual_variance, LIB_TOL_MESA_VARIANCE)),
        _rows("statsmodels", mesa.statsmodels_period_hours, mesa.cw_period_hours,
              _rel_ok(mesa.cw_period_hours, mesa.statsmodels_period_hours, 1e-9)),
        _rows("cosinorpy", cos.cosinorpy_amplitude, cos.cw_amplitude, _rel_ok(cos.cw_amplitude, cos.cosinorpy_amplitude, LIB_TOL_COSINOR)),
        _rows("zeitgebr", chi.zeitgebr_best_period_hours, chi.cw_best_period_hours,
              _rel_ok(chi.cw_best_period_hours, chi.zeitgebr_best_period_hours, 1e-9)),
        _rows("metacycle_rule", jtk.metacycle_p_value, jtk.mc_rule_p, jtk.mc_rule_p_same.astype(bool)),
        _rows("metacycle", jtk.metacycle_p_value, jtk.cw_p_value, jtk.p_rel_diff <= LIB_TOL_JTK_P),
        _note('jtk_rule="metacycle" against meta2d,\nidentical to 15 significant digits\n(meta2d\'s export):\n'
              + "\n".join(f"{name}: {frac(jtk[f'mc_rule_{k}_same'].astype(bool))}" for k, name in
                          (("period", "period"), ("phase", "phase"), ("amplitude", "amplitude"), ("p", "p-value")))
              + "\n\nDefault rule: rhythmic call\n(p < 0.05) agrees "
              + frac((jtk.cw_p_value < 0.05) == (jtk.metacycle_p_value < 0.05))),
    ], ignore_index=True)
    out["circacompare"] = circacompare_figure_table()
    out["nonparametric"] = nonparametric_figure_table()
    out["rain_ejtk"] = rain_ejtk_figure_table()
    out["wavelet"] = wavelet_figure_table()
    out["near_24h"] = near_24h_figure_table()
    return out


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 14, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.labelsize": 14,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "legend.frameon": False,
                         "axes.linewidth": 1.8, "xtick.major.width": 1.8, "ytick.major.width": 1.8,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                         "svg.hashsalt": "cw-reproducibility", "figure.titlesize": 18, "figure.titleweight": "bold"})
    return plt


def _fit_line(x, y):
    """Least-squares slope, intercept and R² of y on x."""
    if len(x) < 2 or np.ptp(x) == 0:
        return np.nan, np.nan, np.nan
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss = float(((y - y.mean()) ** 2).sum())
    return float(slope), float(intercept), (1 - float(resid @ resid) / ss) if ss > 0 else 1.0


def _scatter(ax, d, title, xlabel, ylabel, log):
    x, y = d.x.to_numpy(float), d.y.to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y) & ((x > 0) & (y > 0) if log else True)
    has_exact = d.exact.notna().any()
    exact = d.exact.astype("boolean").fillna(False).to_numpy(bool)
    n = int(ok.sum())
    size, alpha = (12, 0.6) if n > 800 else (22, 0.7) if n > 150 else (40, 0.8)
    if has_exact:
        for mask, colour, label in ((ok & exact, TEAL, "identical"), (ok & ~exact, RED, "differs")):
            ax.scatter(x[mask], y[mask], s=size, color=colour, alpha=alpha, linewidths=0, zorder=2,
                       label=f"{label} ({int(mask.sum())})")
    else:
        ax.scatter(x[ok], y[ok], s=size, color=BLUE, alpha=alpha, linewidths=0, zorder=2)
    fx, fy = (np.log10(x[ok]), np.log10(y[ok])) if log else (x[ok], y[ok])
    slope, intercept, r2 = _fit_line(fx, fy)
    lo, hi = min(fx.min(), fy.min()), max(fx.max(), fy.max())
    pad = 0.05 * (hi - lo or 1.0)
    lo, hi = lo - pad, hi + pad
    grid = np.linspace(lo, hi, 50)
    tr = (lambda v: 10 ** v) if log else (lambda v: v)
    ax.plot(tr(grid), tr(grid), color=GREY, linestyle="--", linewidth=1.5, zorder=1, label="identity")
    if np.isfinite(slope):
        ax.plot(tr(grid), tr(slope * grid + intercept), color=DARK, linewidth=1.8, zorder=3, label="least squares")
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlim(tr(lo), tr(hi))
    ax.set_ylim(tr(lo), tr(hi))
    ax.set_aspect("equal", adjustable="box")
    one_minus = 1 - r2
    r2_text = "R² = 1" if one_minus <= 0 else f"1 − R² = {one_minus:.1e}" if one_minus < 1e-4 else f"R² = {r2:.4f}"
    var = "log10 " if log else ""
    text = [f"{var}y = {slope:.6g} {var}x {'+' if intercept >= 0 else '−'} {abs(intercept):.2g}", r2_text, f"n = {n}"]
    if has_exact:
        compared = d.exact.notna()
        text.append(f"identical {int(d.exact[compared].astype(bool).sum())}/{int(compared.sum())}")
    ax.text(0.04, 0.96, "\n".join(text), transform=ax.transAxes, va="top", fontsize=12)
    ax.legend(loc="lower right", fontsize=11, handletextpad=0.3, borderaxespad=0.2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _counts(ax, d, title, xlabel, ylabel):
    n = int(max(d.x.max(), d.y.max()))
    grid = np.zeros((n + 1, n + 1))
    for r in d.itertuples():
        grid[int(r.y), int(r.x)] += r.traces
    ax.imshow(np.where(grid > 0, np.log10(np.maximum(grid, 1)) + 0.3, 0), cmap="Blues", origin="lower", vmin=0)
    for (i, j), v in np.ndenumerate(grid):
        if v:
            ax.text(j, i, int(v), ha="center", va="center", fontsize=10, color="white" if v > 40 else DARK)
    ax.set_xticks(range(1, n + 1))
    ax.set_yticks(range(1, n + 1))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(0.5, n + 0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


SUPTITLES = {
    "fft_nlls_vs_biodare2": lambda t: "FFT-NLLS: identical to BioDare2 on {} real traces at its component count, "
        "{} end to end".format(*re.findall(r"\d+/\d+", t.loc[t.panel == "note", "text"].iloc[0])[:2]),
    "period_methods_vs_biodare2": lambda t: "Period methods, BioDare2-compatible preset: Lomb-Scargle, Enright, MESA "
        "and MFourFit give BioDare2's periods and p-values",
    "detrend_vs_biodare2": lambda t: "Detrending: identical to BioDare2 given its end points;\n"
        "with Workbench's own end-point forecast it differs slightly",
    "known_truth": lambda t: "Against known truth: the MESA and Lomb-Scargle defaults beat the BioDare2-compatible "
        "settings;\nthe default detrend end points are closer to truth than BioDare2's own",
    "libraries": lambda t: "Other libraries: astropy, memspectrum, statsmodels, CosinorPy and MetaCycle (with "
        'jtk_rule="metacycle") agree;\nzeitgebr and Workbench\'s default JTK differ where they make other choices',
    "circacompare": CIRCACOMPARE_SUPTITLE,
    "nonparametric": lambda t: 'Nonparametric measures: nonparametric_rule="pyactigraphy" and "nparact" give '
        "pyActigraphy's and nparACT's IS, IV, RA, L5 and M10",
    "rain_ejtk": lambda t: "RAIN and eJTK: identical to rain() and to the eJTK program except where the reference "
        "breaks a tie\nor picks its null by an unpublished rule",
    "wavelet": WAVELET_SUPTITLE,
    "near_24h": lambda t: "Near 24 h, against known truth: the default period (Lomb-Scargle), zeitgebr chi-square, "
        "F, MESA and FFT-NLLS\nstay within 0.08 h at true 24.1-24.5 h; the workbench chi-square rule reads short",
}
CAPTIONS = {
    "fft_nlls_vs_biodare2": "One dot per fitted component. Identical = equal to BioDare2's export after its rounding.",
    "period_methods_vs_biodare2": "One dot per stored BioDare2 job row with a period (p-value). "
                                  "Identical = equal to BioDare2's exported value.",
    "detrend_vs_biodare2": f"A fixed seeded sample of {POINTS_PER_TRACE} values per trace, centred on BioDare2's mean\n"
                           "and scaled by its range for that trace. Identical = within 1e-6 of BioDare2's largest value.",
    "known_truth": "One dot per synthetic record (top rows) or per sample in the first and last 12 h (bottom rows).",
    "libraries": "One dot per synthetic trace. Identical = within the declared relative tolerance (1e-9);\n"
                 'for jtk_rule="metacycle", equal to 15 significant digits, as meta2d exports.',
    "circacompare": CIRCACOMPARE_CAPTION,
    "nonparametric": "One dot per record and output. pyActigraphy: identical = within 1e-12 relative (start times "
                     "1e-9 h).\nnparACT: identical = Workbench rounded to two decimals as R rounds equals nparACT's "
                     "printed value (start times to the second).",
    "rain_ejtk": "One dot per series and setting. eJTK: identical = within 1e-12 (GammaP: within 0.5%), against the "
                 "program's frozen outputs.\nRAIN: identical = bit for bit against rain() run live; red points in the "
                 "independent panel are series with unequal groups (missing samples or a period window).",
    "wavelet": WAVELET_CAPTION,
    "near_24h": "One dot per synthetic cosine (true period 23.5-25.0 h in 0.1 h steps; 6, 8 and 10 days; 6- and "
                "30-minute sampling;\nnoise SD 30% of the amplitude; 3 seeds). Search band 18-30 h. Dashed line: "
                "estimate = truth.",
}


def draw(slug: str, t: pd.DataFrame):
    plt = _style()
    rows, cols = GRID[slug]
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, {"detrend_vs_biodare2": 6.6, "libraries": 6.8}.get(slug, 6.1) * rows + 1.0))
    axes = np.atleast_1d(axes).ravel()
    for ax, (key, (title, xl, yl, log)) in zip(axes, PANELS[slug].items()):
        d = t[t.panel == key]
        if key == "note":
            ax.axis("off")
            ax.text(0.02, 0.95, d.text.iloc[0], transform=ax.transAxes, va="top", fontsize=13)
        elif key == "count":
            _counts(ax, d, title, xl, yl)
        else:
            _scatter(ax, d, title, xl, yl, log)
    for ax in axes[len(PANELS[slug]):]:
        ax.axis("off")
    if slug == "libraries":
        names = {"astropy": "astropy", "memspectrum": "memspectrum", "statsmodels": "statsmodels",
                 "cosinorpy": "CosinorPy", "zeitgebr": "zeitgebr", "metacycle_rule": "MetaCycle", "metacycle": "MetaCycle"}
        for ax, key in zip(axes, PANELS[slug]):
            if key == "note":
                continue
            ax.set_title(f"{ax.get_title()}\nvs {names[key]} {LIB_VERSIONS[key]}")
    title, caption = SUPTITLES[slug](t), CAPTIONS[slug]
    height = fig.get_figheight()
    fig.suptitle(title, y=1 - 0.1 / height, va="top")
    fig.text(0.5, 0.08 / height, caption, ha="center", va="bottom", fontsize=12)
    fig.tight_layout(rect=(0, (0.15 + 0.25 * (caption.count("\n") + 1)) / height, 1,
                           1 - (0.25 + 0.38 * (title.count("\n") + 1)) / height))
    return fig


LIB_VERSIONS = {"astropy": _lib_version("astropy"), "memspectrum": _lib_version("memspectrum"), "statsmodels": _lib_version("statsmodels"), "cosinorpy": _lib_version("CosinorPy"),
                "zeitgebr": "0.3.8", "metacycle_rule": "1.2.1", "metacycle": "1.2.1"}


def figures() -> None:
    FIGURES.mkdir(exist_ok=True)
    plt = _style()
    for slug, table in figure_tables().items():
        fig = draw(slug, table)
        fig.savefig(FIGURES / f"{slug}.svg", metadata={"Date": None, "Creator": None})
        fig.savefig(FIGURES / f"{slug}.png", dpi=100, metadata={"Software": None})
        plt.close(fig)
    print(f"figures written to {FIGURES.name}/")


# --------------------------------------------------------------------------------------------------- main

def main() -> None:
    global REAL, HAVE_REAL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-fft-nlls", action="store_true")
    ap.add_argument("--real-traces", default=os.environ.get("CW_REAL_TRACES"),
                    help="folder with the lab's unpublished real recordings (not part of this folder)")
    a = ap.parse_args()
    import circadian_workbench
    if a.real_traces:
        REAL = Path(a.real_traces).expanduser().resolve()
        if not REAL.is_dir():
            ap.error(f"--real-traces: no folder {REAL}")
        HAVE_REAL = True
    pinned = pinned_version()
    print(f"Circadian Workbench {circadian_workbench.__version__} (requirements.txt pins {pinned}); numpy {np.__version__}",
          flush=True)
    if circadian_workbench.__version__ != pinned:
        print(f"WARNING: installed Circadian Workbench {circadian_workbench.__version__} is not the pinned {pinned}")
    if not HAVE_REAL:
        print("Real-trace refits skipped: they need the lab's unpublished recordings (--real-traces PATH); "
              "their stored results are checked instead", flush=True)
    warnings.filterwarnings("ignore")
    fft_nlls(a.workers, a.skip_fft_nlls)
    period_methods(a.workers)
    det = detrend(a.workers)
    known_truth(a.workers, det)
    rscript = library_comparisons()
    circacompare_comparison(a.workers, rscript)
    nonparametric_comparison(a.workers, rscript)
    rain_ejtk_comparison(a.workers, rscript)
    wavelet_comparison(a.workers, rscript)
    near_24h(a.workers)
    figures()
    print("\n" + "\n".join(LINES))


if __name__ == "__main__":
    main()
