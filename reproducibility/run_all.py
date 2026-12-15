"""Rerun every comparison in README.md with the installed Circadian Workbench and the pinned references.

    python run_all.py                       # everything this folder can rerun
    python run_all.py --skip-fft-nlls       # keep the FFT-NLLS refits as stored; rerun the rest
    python run_all.py --real-traces PATH    # also refit the lab's unpublished real recordings (or set CW_REAL_TRACES)
    python run_all.py --workers 4

Reads data/, writes one CSV per comparison to results/ and one figure (PNG + SVG) per comparison to figures/,
and prints one PASS/DIFF line per comparison: PASS means the rerun reproduced the number in README.md.
Without the real recordings, the real-trace rows in results/ are kept as stored and checked as they are.
The zeitgebr and MetaCycle rows run reference_libraries.R through Rscript (on PATH or in RSCRIPT); without R they
keep their stored values.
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
        [str(rscript), str(HERE / "reference_libraries.R"), str(source), str(work)],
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


def library_comparisons() -> None:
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
    library_comparisons()
    figures()
    print("\n" + "\n".join(LINES))


if __name__ == "__main__":
    main()
