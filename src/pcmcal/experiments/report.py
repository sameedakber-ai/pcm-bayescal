"""Report: figures, results/summary.json, docs/RESULTS_SUMMARY.md and the README table.

Every number in the generated documents is rendered from ``results/summary.json``
by the functions below; ``check_docs`` re-renders them and fails on any mismatch.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from pcmcal import plotting
from pcmcal.config import Config
from pcmcal.emulator import SERIES
from pcmcal.experiments.campaign import collect, snapshot_thetas
from pcmcal.experiments.common import Paths, make_simulator, read_json, write_json
from pcmcal.experiments.e1_emulator import MODES, training_set_path
from pcmcal.postprocess import dense_times

log = logging.getLogger(__name__)

TABLE_START, TABLE_END = "<!-- RESULTS_TABLE_START -->", "<!-- RESULTS_TABLE_END -->"
HEAD_START, HEAD_END = "<!-- HEADLINE_START -->", "<!-- HEADLINE_END -->"
RUNTIME_START, RUNTIME_END = "<!-- RUNTIME_TABLE_START -->", "<!-- RUNTIME_TABLE_END -->"
SENS_START, SENS_END = "<!-- SENSITIVITY_TABLE_START -->", "<!-- SENSITIVITY_TABLE_END -->"


def _gate(exp: str, name: str, target: str, value: float | None, fmt: str, ok: bool) -> dict:
    v = (
        "n/a"
        if value is None or (isinstance(value, float) and math.isnan(value))
        else fmt.format(value)
    )
    return {
        "experiment": exp,
        "gate": name,
        "target": target,
        "value": v,
        "raw": value,
        "pass": bool(ok),
    }


def _interval_str(d: dict, name: str, true: float) -> str:
    s = d["mcmc"]["summary"][name]
    return f"{true:.2f} in [{s['lower']:.2f}, {s['upper']:.2f}]"


def build_summary(cfg: Config, paths: Paths, backend: str) -> dict[str, Any]:
    """Collect the gate values of all experiments into one dictionary."""
    r = paths.results
    e1 = read_json(r / "e1" / f"e1_{backend}.json")
    e2 = read_json(r / "e2" / f"e2_{backend}.json")
    e3 = read_json(r / "e3" / f"e3_{backend}.json")
    e4 = read_json(r / "e4" / f"e4_{backend}.json")
    e0_path = r / "e0" / "e0.json"
    e0 = read_json(e0_path) if backend == "openfoam" and e0_path.exists() else None
    g = cfg.emulator.gate
    gates: list[dict] = []
    if e0 is not None:
        st, me, en = e0["stefan"], e0["mesh"], e0["energy"]
        gates.append(
            _gate(
                "E0",
                "Stefan front error, max over 3 times",
                "<= 2%",
                100 * st["max_rel_error"],
                "{:.2f}%",
                st["pass"],
            )
        )
        chosen = me["chosen"]
        d = me["rel_diff_coarse_medium"] if chosen == "coarse" else me["rel_diff_medium_fine"]
        gates.append(
            _gate(
                "E0",
                f"Mesh: t90 change, {chosen} to next finer",
                "< 3%",
                100 * d,
                "{:.2f}%",
                me["pass"] and me["config_consistent"],
            )
        )
        gates.append(
            _gate(
                "E0",
                "Energy balance error (production mesh)",
                "<= 2%",
                100 * abs(en["rel_error"]),
                "{:.1e}%",
                en["pass"],
            )
        )
    for mode in MODES:
        m = e1[mode]
        cov = m["t90_reached_fraction_design"]
        gates.append(
            _gate(
                "E0",
                f"End time: design runs reaching threshold ({mode})",
                ">= 95%",
                100 * cov,
                "{:.0f}%",
                cov >= cfg.verification.end_time_coverage,
            )
        )
    for mode in MODES:
        s = e1[mode]["final_scores"]
        gates.append(
            _gate(
                "E1",
                f"t90 holdout R² ({mode})",
                ">= 0.97",
                s["t90"]["r2"],
                "{:.4f}",
                s["t90"]["r2"] >= g.r2_min,
            )
        )
        gates.append(
            _gate(
                "E1",
                f"t90 holdout NRMSE ({mode})",
                "<= 3%",
                100 * s["t90"]["nrmse"],
                "{:.2f}%",
                s["t90"]["nrmse"] <= g.nrmse_max,
            )
        )
        r2min = min(s[k]["r2_time_avg"] for k in SERIES)
        worst = min(SERIES, key=lambda k: s[k]["r2_time_avg"])
        gates.append(
            _gate(
                "E1",
                f"Series holdout R², time-averaged, worst ({mode}: {worst})",
                ">= 0.97",
                r2min,
                "{:.4f}",
                r2min >= g.r2_min,
            )
        )
        nmax = max(s[k]["nrmse"] for k in SERIES)
        worst = max(SERIES, key=lambda k: s[k]["nrmse"])
        gates.append(
            _gate(
                "E1",
                f"Series holdout NRMSE, worst ({mode}: {worst})",
                "<= 3%",
                100 * nmax,
                "{:.2f}%",
                nmax <= g.nrmse_max,
            )
        )
    names = cfg.param_names
    for n in names:
        gates.append(
            _gate(
                "E3",
                f"True {n} inside 90% interval",
                "inside",
                _interval_str(e3, n, e3["theta_true"][names.index(n)]),
                "{}",
                e3["contains_truth"][n],
            )
        )
    gates.append(
        _gate(
            "E3",
            "MCMC chain length / tau",
            ">= 50",
            e3["mcmc"]["n_steps_over_tau"],
            "{:.0f}",
            e3["mcmc"]["converged"],
        )
    )
    agree = max(max(v.values()) for v in e3["grid"]["agreement_fraction_of_prior"].values())
    gates.append(
        _gate(
            "E3",
            "MCMC vs grid, max difference / prior width",
            "<= 5%",
            100 * agree,
            "{:.2f}%",
            e3["grid"]["agreement_pass"],
        )
    )
    cl = e3["closing_loop"]
    worst = max(cl["rmse_over_sigma"], key=cl["rmse_over_sigma"].get)
    gates.append(
        _gate(
            "E3",
            f"Closing loop: CFD at posterior mean, max RMSE/sigma ({worst})",
            "<= 1.5",
            cl["rmse_over_sigma"][worst],
            "{:.2f}",
            cl["pass"],
        )
    )
    tr, rc = e4["transfer"], e4["recalibration"]
    gates.append(
        _gate(
            "E4",
            "Transfer flagged: data inside 90% predictive band",
            f"< {100 * e4['ppc_flag_threshold']:.0f}%",
            100 * tr["band_coverage"],
            "{:.0f}%",
            tr["flagged"],
        )
    )
    for n in names:
        gates.append(
            _gate(
                "E4",
                f"Re-calibration: true {n} inside 90% interval",
                "inside",
                _interval_str(rc, n, e4["theta_true_solidification"][names.index(n)]),
                "{}",
                rc["contains_truth"][n],
            )
        )
    agree4 = max(max(v.values()) for v in rc["grid"]["agreement_fraction_of_prior"].values())
    gates.append(
        _gate(
            "E4",
            "Re-calibration MCMC vs grid, max difference / prior width",
            "<= 5%",
            100 * agree4,
            "{:.2f}%",
            rc["grid"]["agreement_pass"],
        )
    )

    def interval(d, n):
        s = d["mcmc"]["summary"][n]
        return {"mean": s["mean"], "lower": s["lower"], "upper": s["upper"]}

    headline = {
        "emulator": {
            mode: {
                "t90_r2": e1[mode]["final_scores"]["t90"]["r2"],
                "t90_nrmse": e1[mode]["final_scores"]["t90"]["nrmse"],
                "t90_rmse_s": e1[mode]["final_scores"]["t90"]["rmse_s"],
                "series_r2_min": min(e1[mode]["final_scores"][k]["r2_time_avg"] for k in SERIES),
                "n_train": e1[mode]["n_train_final"],
                "n_pca": e1[mode]["n_pca_components"],
                "cfd_median_s": e1[mode]["cfd_wall_time_median_s"],
                "emulator_single_s": e1[mode]["emulator_time"]["single_point_s"],
                "speedup_single": e1[mode]["speedup_single_point"],
                "speedup_batched": e1[mode]["speedup_batched"],
            }
            for mode in MODES
        },
        "twin": {
            "theta_true": e3["theta_true"],
            "posterior": {n: interval(e3, n) for n in names},
            "abs_error": e3["abs_error_of_mean"],
            "width_fraction_of_prior": e3["interval_width_fraction_of_prior"],
            "rhat": e3["mcmc"]["rhat"],
            "ess_bulk": e3["mcmc"]["ess_bulk"],
            "tau": e3["mcmc"]["tau"],
        },
        "transfer": {
            "truth_t90_s": e4["truth_t90_s"],
            "cfd_t90_transfer_s": tr["cfd_t90_s"],
            "cfd_t90_transfer_rel_error": tr["cfd_t90_rel_error"],
            "emulator_t90_transfer_rel_error": tr["t90_emulator_rel_error"],
            "coverage_transfer": tr["band_coverage"],
            "coverage_by_signal_transfer": tr["predictive"]["band_coverage_by_signal"],
            "cfd_t90_recal_s": rc["cfd_t90_s"],
            "cfd_t90_recal_rel_error": rc["cfd_t90_rel_error"],
            "coverage_recal": rc["band_coverage"],
            "replicates_transfer": tr["coverage_noise_replicates"],
            "replicates_recal": rc["coverage_noise_replicates"],
            "posterior_recal": {n: interval(rc, n) for n in names},
            "theta_true_solidification": e4["theta_true_solidification"],
        },
        "sensitivity": {
            mode: {
                q: {"S1": e2[mode][q]["S1"], "ST": e2[mode][q]["ST"]}
                for q in ("t90", "fl_time_avg")
            }
            for mode in MODES
        },
    }
    runtime = {
        mode: {
            "median_s": e1[mode]["cfd_wall_time_median_s"],
            "min_s": e1[mode]["cfd_wall_time_range_s"][0],
            "max_s": e1[mode]["cfd_wall_time_range_s"][1],
            "n_runs": e1[mode]["n_train_final"] + e1[mode]["n_holdout"],
        }
        for mode in MODES
    }
    return {
        "backend": backend,
        "synthetic": True,
        "data_note": "All data are synthetic: generated by the OpenFOAM model, not measured.",
        "gates": gates,
        "all_pass": all(x["pass"] for x in gates),
        "headline": headline,
        "runtime": runtime,
        "e0": None
        if e0 is None
        else {k: e0[k] for k in ("mesh", "energy", "end_time")}
        | {
            "stefan": {
                k: v for k, v in e0["stefan"].items() if k not in ("times_s", "front_series_m")
            }
        },
    }


# ------------------------------------------------------------------ rendering
def render_gate_table(summary: dict[str, Any]) -> str:
    lines = ["| Exp. | Gate | Target | Value | Result |", "|---|---|---|---|---|"]
    for gt in summary["gates"]:
        lines.append(
            f"| {gt['experiment']} | {gt['gate']} | {gt['target']} | {gt['value']} | "
            f"{'pass' if gt['pass'] else 'FAIL'} |"
        )
    return "\n".join(lines)


def _pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def _sci(x: float) -> str:
    """Format a positive number as 'a.b x 10^n'."""
    exp = math.floor(math.log10(x))
    return f"{x / 10**exp:.1f} x 10^{exp}"


def render_headline(summary: dict[str, Any], cfg: Config) -> str:
    h = summary["headline"]
    em, tw, tr = h["emulator"], h["twin"], h["transfer"]
    n0, n1 = cfg.param_names
    p = tw["posterior"]
    q = tr["posterior_recal"]
    cov = tr["coverage_by_signal_transfer"]
    worst = min(cov, key=cov.get)
    lines = [
        "- **Emulator.** On 10 unseen CFD runs per mode, t90 R² is "
        f"{em['melting']['t90_r2']:.3f} (melting) and {em['solidification']['t90_r2']:.3f} "
        "(solidification); the worst time-averaged R² of the four signals is "
        f"{min(em[m]['series_r2_min'] for m in MODES):.3f}. One emulator evaluation takes "
        f"{1e3 * em['melting']['emulator_single_s']:.1f} ms; a CFD run takes "
        f"{em['melting']['cfd_median_s'] / 60:.1f} min (melting) or "
        f"{em['solidification']['cfd_median_s'] / 60:.1f} min (solidification), median: a "
        f"speedup of about {_sci(em['melting']['speedup_single'])} per evaluation.",
        f"- **Twin experiment (melting).** True ({n0}, {n1}) = ({tw['theta_true'][0]:.2f}, "
        f"{tw['theta_true'][1]:.2f} K). Posterior mean {p[n0]['mean']:.2f} "
        f"(90% interval {p[n0]['lower']:.2f} to {p[n0]['upper']:.2f}) and {p[n1]['mean']:.2f} K "
        f"({p[n1]['lower']:.2f} to {p[n1]['upper']:.2f} K). Both intervals contain the truth. "
        f"They span {100 * tw['width_fraction_of_prior'][n0]:.0f}% and "
        f"{100 * tw['width_fraction_of_prior'][n1]:.0f}% of the prior ranges: Cu is well "
        f"identified by melting data, {n1} only weakly.",
        "- **Transfer (illustrative synthetic scenario).** With the melting-calibrated "
        "parameters, the CFD predicts the solidification t90 within "
        f"{_pct(tr['cfd_t90_transfer_rel_error'])}, so t90 alone would not reveal the problem. "
        f"The probe temperatures do: only {100 * tr['coverage_transfer']:.0f}% of the "
        f"solidification observations ({100 * cov[worst]:.0f}% for {worst}) fall inside the 90% "
        "posterior predictive band, below the 75% flag threshold set in advance. Calibrating on "
        f"the solidification data gives {n1} = {q[n1]['mean']:.2f} K "
        f"({q[n1]['lower']:.2f} to {q[n1]['upper']:.2f} K; true "
        f"{tr['theta_true_solidification'][1]:.1f} K), {100 * tr['coverage_recal']:.0f}% band "
        f"coverage and a t90 error of {_pct(tr['cfd_t90_recal_rel_error'])}. The flag is close "
        "to its threshold, so its robustness was checked by re-drawing the observation noise "
        f"{tr['replicates_transfer']['n']} times with the posteriors held fixed: coverage ranged "
        f"from {100 * tr['replicates_transfer']['min']:.0f}% to "
        f"{100 * tr['replicates_transfer']['max']:.0f}% with the melting-calibrated parameters "
        f"(flagged in {100 * tr['replicates_transfer']['fraction_flagged']:.0f}% of draws) and "
        f"from {100 * tr['replicates_recal']['min']:.0f}% to "
        f"{100 * tr['replicates_recal']['max']:.0f}% after re-calibration (flagged in "
        f"{100 * tr['replicates_recal']['fraction_flagged']:.0f}%).",
    ]
    return "\n".join(lines)


def render_sensitivity(summary: dict[str, Any], cfg: Config) -> str:
    sens = summary["headline"]["sensitivity"]
    names = cfg.param_names
    lines = [
        "| Mode | Output | " + " | ".join(f"S1 {n} | ST {n}" for n in names) + " |",
        "|---|---|" + "---|" * (2 * len(names)),
    ]
    for mode in MODES:
        for q in ("t90", "fl_time_avg"):
            v = sens[mode][q]
            cells = " | ".join(f"{v['S1'][i]:.2f} | {v['ST'][i]:.2f}" for i in range(len(names)))
            lines.append(f"| {mode} | {q} | {cells} |")
    return "\n".join(lines)


def render_runtime(summary: dict[str, Any]) -> str:
    rt = summary["runtime"]
    lines = ["| Runs | Count | Median wall time | Range |", "|---|---|---|---|"]
    e0 = summary.get("e0")
    if e0 is not None:
        for name, n, w in zip(
            e0["mesh"]["meshes"],
            e0["mesh"]["meshes"].values(),
            e0["mesh"]["wall_time_s"],
            strict=True,
        ):
            lines.append(f"| E0 mesh check, {name} {n} x {n} | 1 | {w / 60:.1f} min | |")
        for mode, e in e0["end_time"].items():
            w = [x for x in e["corner_wall_time_s"] if x is not None]
            lines.append(
                f"| E0 corner runs, {mode} (long end time) | {len(w)} | "
                f"{float(np.median(w)) / 60:.1f} min | {min(w) / 60:.1f} to {max(w) / 60:.1f} min |"
            )
    for mode in MODES:
        r = rt[mode]
        lines.append(
            f"| Campaign, {mode} | {r['n_runs']} | {r['median_s'] / 60:.1f} min | "
            f"{r['min_s'] / 60:.1f} to {r['max_s'] / 60:.1f} min |"
        )
    return "\n".join(lines)


def render_results_summary(summary: dict[str, Any], cfg: Config) -> str:
    h = summary["headline"]
    e0 = summary["e0"]
    out = [
        "# Results summary",
        "",
        "Generated by `make report` from `results/summary.json`. Do not edit by hand.",
        "",
        "All data are synthetic: they are generated by the OpenFOAM model (2D cavity), not "
        "measured. E4 is an illustrative synthetic scenario.",
        "",
        "## Gates",
        "",
        render_gate_table(summary),
        "",
        f"All gates pass: {'yes' if summary['all_pass'] else 'no'}.",
        "",
        "## Headline numbers",
        "",
        render_headline(summary, cfg),
        "",
    ]
    if e0 is not None:
        st, me, en = e0["stefan"], e0["mesh"], e0["energy"]
        out += [
            "## E0 verification detail",
            "",
            f"Stefan problem: lambda = {st['lambda']:.5f}, dx = {1e3 * st['dx_m']:.2f} mm, "
            f"max time step {st['max_delta_t_s']:.2f} s.",
            "",
            "| t (s) | front, OpenFOAM (mm) | front, Neumann (mm) | error |",
            "|---|---|---|---|",
        ]
        for t, a, b, e in zip(
            st["check_times_s"],
            st["front_numerical_m"],
            st["front_analytic_m"],
            st["rel_error"],
            strict=True,
        ):
            out.append(f"| {t:.0f} | {1e3 * a:.3f} | {1e3 * b:.3f} | {100 * e:+.2f}% |")
        out += [
            "",
            "Time-step study (same mesh): front errors at the three check times.",
            "",
            "| max dt (s) | errors |",
            "|---|---|",
        ]
        for d in st["dt_study"]:
            out.append(
                f"| {d['max_delta_t_s']:.2f} | "
                + ", ".join(f"{100 * x:+.2f}%" for x in d["rel_error"])
                + " |"
            )
        out.append(
            f"| {st['max_delta_t_s']:.2f} | "
            + ", ".join(f"{100 * x:+.2f}%" for x in st["rel_error"])
            + " |"
        )
        out += [
            "",
            f"Mesh check (melting, theta = ({me['theta'][0]:.2f}, {me['theta'][1]:.2f} K)):",
            "",
            "| Mesh | Cells | t90 (s) | Wall time (min) |",
            "|---|---|---|---|",
        ]
        for (name, n), t90, w in zip(
            me["meshes"].items(), me["t90_s"], me["wall_time_s"], strict=True
        ):
            out.append(f"| {name} | {n} x {n} | {t90:.1f} | {w / 60:.1f} |")
        order = me["observed_order"]
        out += [
            "",
            f"Relative t90 change coarse to medium {100 * me['rel_diff_coarse_medium']:.2f}%, "
            f"medium to fine {100 * me['rel_diff_medium_fine']:.2f}%. "
            + (
                f"Observed order {order:.2f}, Richardson-extrapolated t90 "
                f"{me['richardson_t90_s']:.1f} s, fine-mesh GCI {100 * me['gci_fine']:.2f}%."
                if order is not None
                else "Differences are not monotone, so no Richardson extrapolation is reported."
            )
            + f" Chosen mesh: {me['chosen']}.",
            "",
            f"Energy balance ({en['run']}): heat in {en['q_in_J']:.3f} J, sensible "
            f"{en['de_sensible_J']:.3f} J, latent {en['de_latent_J']:.3f} J, relative error "
            f"{100 * en['rel_error']:.2e}%.",
            "",
            "End times from the corner runs:",
            "",
            "| Mode | Slowest corner t90 (s) | Required end time (s) | Configured (s) |",
            "|---|---|---|---|",
        ]
        for mode, e in e0["end_time"].items():
            out.append(
                f"| {mode} | {max(e['corner_t90_s']):.0f} | "
                f"{e['required_end_time_s']:.0f} | {e['configured_end_time_s']:.0f} |"
            )
    tw = h["twin"]
    out += [
        "",
        "## E3 sampler diagnostics",
        "",
        "| Parameter | tau (steps) | ESS (bulk) | R-hat |",
        "|---|---|---|---|",
    ]
    for i, n in enumerate(cfg.param_names):
        out.append(f"| {n} | {tw['tau'][i]:.1f} | {tw['ess_bulk'][i]:.0f} | {tw['rhat'][i]:.4f} |")
    out += [
        "",
        "R-hat treats the 32 emcee walkers as chains; walkers of an ensemble sampler "
        "are not independent, so this R-hat is indicative only.",
        "",
    ]
    sens = h["sensitivity"]
    out += [
        "## E2 Sobol indices (on the emulators)",
        "",
        "| Mode | Output | " + " | ".join(f"S1 {n} | ST {n}" for n in cfg.param_names) + " |",
        "|---|---|" + "---|" * (2 * len(cfg.param_names)),
    ]
    for mode in MODES:
        for q in ("t90", "fl_time_avg"):
            v = sens[mode][q]
            out.append(
                f"| {mode} | {q} | "
                + " | ".join(
                    f"{v['S1'][i]:.3f} | {v['ST'][i]:.3f}" for i in range(len(cfg.param_names))
                )
                + " |"
            )
    out += ["", "## CFD run times", "", render_runtime(summary), ""]
    return "\n".join(out)


def replace_block(text: str, start: str, end: str, body: str) -> str:
    pat = re.compile(re.escape(start) + r".*?" + re.escape(end), flags=re.DOTALL)
    if not pat.search(text):
        raise ValueError(f"marker {start} not found")
    return pat.sub(lambda _m: f"{start}\n{body}\n{end}", text)


def update_readme(readme: Path, summary: dict[str, Any], cfg: Config) -> None:
    text = readme.read_text()
    text = replace_block(text, TABLE_START, TABLE_END, render_gate_table(summary))
    text = replace_block(text, HEAD_START, HEAD_END, render_headline(summary, cfg))
    text = replace_block(text, RUNTIME_START, RUNTIME_END, render_runtime(summary))
    text = replace_block(text, SENS_START, SENS_END, render_sensitivity(summary, cfg))
    readme.write_text(text)


def check_docs(cfg: Config, paths: Paths) -> list[str]:
    """Return a list of mismatches between summary.json and the generated documents."""
    summary = read_json(paths.results / "summary.json")
    problems = []
    readme = (paths.root / "README.md").read_text()
    for start, end, body in (
        (TABLE_START, TABLE_END, render_gate_table(summary)),
        (HEAD_START, HEAD_END, render_headline(summary, cfg)),
        (RUNTIME_START, RUNTIME_END, render_runtime(summary)),
        (SENS_START, SENS_END, render_sensitivity(summary, cfg)),
    ):
        if f"{start}\n{body}\n{end}" not in readme:
            problems.append(f"README block {start} does not match summary.json")
    rs = (paths.root / "docs" / "RESULTS_SUMMARY.md").read_text()
    if rs.strip() != render_results_summary(summary, cfg).strip():
        problems.append("docs/RESULTS_SUMMARY.md does not match summary.json")
    return problems


# ------------------------------------------------------------------ figures
def make_figures(cfg: Config, paths: Paths, backend: str, summary: dict[str, Any]) -> list[Path]:
    plotting.style()
    r = paths.results
    fig_dir = r / "figures"
    dpi = cfg.plotting.dpi
    out: list[Path] = []
    sim = make_simulator(cfg, paths, backend)
    curves = {}
    for mode in MODES:
        ts = read_json(training_set_path(paths, backend, mode))
        X, res = collect(sim, np.array(ts["thetas"]), mode)
        grid = dense_times(cfg.mode(mode).end_time, cfg.emulator.n_dense)
        curves[mode] = {
            "times": grid,
            "fl": np.array([np.interp(grid, x.times, x.fl) for x in res]),
            "color_by": X[:, 0],
            "range": cfg.bounds[0],
        }
    out += plotting.fig_fl_curves(curves, fig_dir, dpi)
    if backend == "openfoam":
        snaps = []
        for th in snapshot_thetas(cfg):
            key = sim.cache_key(th, "melting")
            f = paths.snapshots / f"{key}.npz"
            if f.exists():
                z = np.load(f)
                snaps.append(
                    {"log10Cu": th[0], "dTm": th[1], "times": z["times"], "alpha": z["alpha"]}
                )
        if snaps:
            out += plotting.fig_snapshots(snaps, cfg.cavity.width, cfg.cavity.height, fig_dir, dpi)
        e0p = r / "e0" / "e0.json"
        if e0p.exists():
            out += plotting.fig_verification(read_json(e0p), fig_dir, dpi)
    e1 = read_json(r / "e1" / f"e1_{backend}.json")
    out += plotting.fig_emulator(e1, fig_dir, dpi)
    out += plotting.fig_sensitivity(read_json(r / "e2" / f"e2_{backend}.json"), fig_dir, dpi)
    e3 = read_json(r / "e3" / f"e3_{backend}.json")
    post_m = dict(np.load(r / "e3" / f"posterior_{backend}_melting.npz"))
    names, masses = cfg.param_names, cfg.plotting.hpd_masses
    out += plotting.fig_posterior(e3, post_m, names, cfg.bounds, masses, fig_dir, dpi)
    e4 = read_json(r / "e4" / f"e4_{backend}.json")
    out += plotting.fig_transfer(e4, fig_dir, dpi)
    post_s = dict(np.load(r / "e4" / f"posterior_{backend}_solidification.npz"))
    out += plotting.fig_posteriors_e4(post_m, post_s, e4, names, cfg.bounds, masses, fig_dir, dpi)
    return out


def run(cfg: Config, paths: Paths, backend: str) -> dict[str, Any]:
    write_json(paths.results / "summary.json", build_summary(cfg, paths, backend))
    summary = read_json(paths.results / "summary.json")  # render from the file, as check_docs does
    figs = make_figures(cfg, paths, backend, summary)
    log.info("wrote %d figure files", len(figs))
    if backend == "openfoam":
        docs = paths.root / "docs"
        docs.mkdir(exist_ok=True)
        (docs / "RESULTS_SUMMARY.md").write_text(render_results_summary(summary, cfg) + "\n")
        readme = paths.root / "README.md"
        if readme.exists():
            update_readme(readme, summary, cfg)
    return summary
