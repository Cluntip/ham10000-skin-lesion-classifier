"""Experiment runner: one-factor-at-a-time tuning studies, seeds and summaries.

The tuning plan lives in ``configs/studies.yaml``. Each study lists config
files that all extend ``configs/base.yaml`` (the reference configuration) and
change exactly one key, its *factor*. The runner checks this rule before it
trains anything, then trains every config of the study, logs each run with
:mod:`src.tracking` and saves its learning curves.

A setup that was already trained with the same seed is **reused, not trained
again**: the reference configuration is part of all three studies but is
trained once, and a study interrupted by a Colab disconnect continues where
it stopped. ``--retrain`` forces a new run (e.g. after a code change).

Usage::

    python -m src.experiments list
    python -m src.experiments run --study learning_rate            # 3 runs
    python -m src.experiments run --study optimizer --set model.name=resnet50_frozen
    python -m src.experiments run --config configs/base.yaml --seeds 42 43 44 --name final
    python -m src.experiments run --study batch_size --dry-run     # show the plan only
    python -m src.experiments log                                  # rebuild the CSV table
    python -m src.experiments plot --study learning_rate --metric val_loss
    python -m src.experiments summary --study learning_rate        # mean ± std, best value
    python -m src.experiments import --history h.csv --info run_info.json --config cfg.yaml

Only the train and validation splits are used. Model selection is done on
validation metrics; the test split belongs to ``src/evaluate.py``.

Owner: Experimentation Engineer.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd
import yaml

from src import tracking
from src.config import CONFIG_DIR, load_config, resolve_path
from src.curves import diagnose_fit, plot_learning_curves, plot_study

#: File that defines the tuning studies.
STUDIES_FILE = CONFIG_DIR / "studies.yaml"

#: Keys that are allowed to differ between the configs of one study besides its factor.
BOOKKEEPING_KEYS = {"experiment.name"}


def load_studies(path: str | Path = STUDIES_FILE) -> dict[str, dict]:
    """Read the study definitions.

    Args:
        path: The studies YAML file.

    Returns:
        ``{study_name: {"factor": dotted_key, "configs": [file, ...]}}``;
        config file names are relative to the studies file's folder.
    """
    with open(resolve_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def study_config_paths(study: dict, studies_file: str | Path = STUDIES_FILE) -> list[Path]:
    """Return the absolute paths of the config files of one study."""
    folder = resolve_path(studies_file).parent
    return [folder / name for name in study["configs"]]


def check_one_factor(study_name: str, study: dict, studies_file: str | Path = STUDIES_FILE) -> None:
    """Check that the configs of a study differ only in the study's factor.

    This enforces one-factor-at-a-time tuning: if any other setting differs,
    a difference in the results could not be attributed to the factor.

    Args:
        study_name: Name of the study (for the error message).
        study: The study definition from :func:`load_studies`.
        studies_file: The studies YAML file (config paths are relative to it).

    Raises:
        ValueError: If a config changes a key other than the factor, or if
            the factor takes the same value twice.
    """
    factor = study["factor"]
    configs = {path.name: tracking.flatten(load_config(path)) for path in study_config_paths(study, studies_file)}
    reference_name, reference = next(iter(configs.items()))

    for name, flat in configs.items():
        changed = {
            key for key in set(reference) | set(flat)
            if reference.get(key) != flat.get(key)
        } - BOOKKEEPING_KEYS - {factor}
        if changed:
            raise ValueError(
                f"Study {study_name!r}: {name} differs from {reference_name} in {sorted(changed)}, "
                f"but only {factor!r} may change."
            )

    values = [flat.get(factor) for flat in configs.values()]
    if len(set(map(str, values))) != len(values):
        raise ValueError(f"Study {study_name!r}: {factor!r} repeats a value: {values}")


def runs_for_study(records: Sequence[dict], study: str) -> list[dict]:
    """Return the runs that belong to ``study`` (including shared reference runs)."""
    return [record for record in records if study in tracking.record_studies(record)]


def study_table(out_dir: str | Path, study: str, factor: str | None = None) -> pd.DataFrame:
    """Experiment-table rows of one study, labelled with that study's factor.

    A shared reference run belongs to several studies; here its ``study``,
    ``factor`` and ``factor_value`` columns describe ``study`` only.

    Args:
        out_dir: The experiments folder.
        study: Study name.
        factor: Dotted config key the study varies (``None`` for a plain group).

    Returns:
        One row per run of the study, ordered by the factor's value (numbers
        ascending, text alphabetically).
    """
    rows = []
    for record in runs_for_study(tracking.load_runs(out_dir), study):
        row = tracking.record_to_row(record)
        row["study"] = study
        if factor:
            row["factor"] = factor
            row["factor_value"] = tracking.get_by_path(record["config"], factor)
        rows.append(row)
    if factor:
        rows.sort(key=lambda row: _value_key(row["factor_value"]))
    return pd.DataFrame(rows)


def _value_key(value: object) -> tuple:
    """Sort key that orders numbers numerically and puts any text after them."""
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return (not is_number, value if is_number else 0, str(value))


def run_one(
    config_path: str | Path,
    *,
    overrides: Sequence[str] = (),
    seed: int | None = None,
    study: str = "",
    factor: str | None = None,
    author: str | None = None,
    notes: str = "",
    retrain: bool = False,
    train_fn: Callable | None = None,
) -> dict:
    """Train one configuration with one seed and log it (or reuse an identical run).

    Args:
        config_path: The config file to train.
        overrides: ``dotted.key=value`` overrides applied on top of the file.
        seed: Seed for this run (default: ``experiment.seed`` of the config).
        study: Study name recorded in the log.
        factor: Dotted key the study varies (recorded with its value).
        author: Who runs it (see :func:`src.tracking.get_author`).
        notes: Free-text remark for the log.
        retrain: Train even if the same setup and seed is already logged.
        train_fn: Function ``config -> (model, history)``; defaults to
            :func:`src.train.train`. Tests pass a fake one.

    Returns:
        The new run record, or the existing one that was reused.
    """
    config = load_config(config_path, overrides)
    if seed is not None:
        config["experiment"]["seed"] = seed
    if study:
        config["experiment"]["study"] = study

    existing = None if retrain else tracking.find_run(config)
    if existing is not None:
        tracking.add_study(existing, study, tracking.experiments_dir(config))
        tracking.build_log(tracking.experiments_dir(config))
        print(
            f"[reuse] {Path(config_path).name} seed={config['experiment']['seed']} is already logged as "
            f"{existing['run_id']}; not trained again (use --retrain to force)."
        )
        return existing

    if train_fn is None:
        from src.train import train as train_fn  # imported here: TensorFlow loads only when training

    with tracking.Timer() as timer:
        model, history = train_fn(config)
    record = tracking.log_run(
        config,
        model=model,
        history=getattr(history, "history", history),
        train_time_s=timer.seconds,
        study=study,
        factor=factor,
        config_file=config_path,
        author=author,
        notes=notes,
    )
    summary = record["summary"]
    print(
        f"[done] {record['run_id']}: val_macro_f1={summary.get('val_macro_f1', float('nan')):.4f} "
        f"val_loss={summary.get('val_loss', float('nan')):.4f} ({record['fit_diagnosis']}, "
        f"{record['train_time_s']} s)"
    )
    return record


def plan_runs(args: argparse.Namespace) -> list[dict]:
    """Turn the ``run`` command's arguments into a list of planned runs.

    Args:
        args: Parsed arguments with ``study``, ``config`` and ``seeds``.

    Returns:
        One ``{"config_path", "seed", "study", "factor"}`` dict per run.
    """
    if args.study:
        studies = load_studies()
        if args.study not in studies:
            raise SystemExit(f"Unknown study {args.study!r}; choose from {sorted(studies)}.")
        study = studies[args.study]
        check_one_factor(args.study, study)
        paths, name, factor = study_config_paths(study), args.study, study["factor"]
    else:
        paths, name, factor = [resolve_path(args.config)], args.name or "", None

    runs = []
    for path in paths:
        seeds = args.seeds or [load_config(path, args.set)["experiment"]["seed"]]
        runs += [{"config_path": path, "seed": s, "study": name, "factor": factor} for s in seeds]
    return runs


def cmd_list(args: argparse.Namespace) -> None:
    """Print every study, its factor and the value each config gives it."""
    for name, study in load_studies().items():
        values = [tracking.get_by_path(load_config(p), study["factor"]) for p in study_config_paths(study)]
        print(f"{name:15s} factor={study['factor']:22s} values={values}")


def cmd_run(args: argparse.Namespace) -> None:
    """Train every planned run (or only print the plan with ``--dry-run``)."""
    runs = plan_runs(args)
    for i, run in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {run['config_path'].name} seed={run['seed']} study={run['study'] or '-'}")
        if args.dry_run:
            continue
        run_one(
            run["config_path"],
            overrides=args.set,
            seed=run["seed"],
            study=run["study"],
            factor=run["factor"],
            author=args.author,
            notes=args.notes,
            retrain=args.retrain,
        )


def cmd_log(args: argparse.Namespace) -> None:
    """Rebuild ``experiments/experiment_log.csv`` from the run records.

    With ``--relabel``, every run's ``fit_diagnosis`` is first recomputed from
    its history with the current rules of :func:`src.curves.diagnose_fit`
    (runs made with older code then use the same rules as new runs). The
    learning-curve figure of a relabelled run is redrawn too, because its
    title shows the label.
    """
    out_dir = tracking.experiments_dir(load_config(args.config))
    if args.relabel:
        for record in tracking.load_runs(out_dir):
            label = diagnose_fit(record["history"]) if record.get("history") else record.get("fit_diagnosis", "n/a")
            if label != record.get("fit_diagnosis"):
                print(f"{record['run_id']}: {record.get('fit_diagnosis')} -> {label}")
                record["fit_diagnosis"] = label
                with open(out_dir / "runs" / f"{record['run_id']}.json", "w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2, default=str)
                if record["history"].get("loss"):
                    plot_learning_curves(
                        record["history"], title=record["run_id"], save_path=out_dir / "curves" / f"{record['run_id']}.png"
                    )
    table = tracking.build_log(out_dir)
    print(f"{len(table)} runs -> {out_dir / 'experiment_log.csv'}")


def study_factor(study: str) -> str | None:
    """Return the factor of a study defined in ``configs/studies.yaml`` (else ``None``)."""
    return load_studies().get(study, {}).get("factor")


def cmd_plot(args: argparse.Namespace) -> None:
    """Overlay one metric for all runs of a study and save the figure."""
    out_dir = tracking.experiments_dir(load_config(args.config))
    runs = [r for r in runs_for_study(tracking.load_runs(out_dir), args.study) if r.get("history")]
    if not runs:
        raise SystemExit(f"No logged runs with history for study {args.study!r}.")
    factor = study_factor(args.study)
    labels = [f"{factor}={tracking.get_by_path(r['config'], factor)}" for r in runs] if factor else None
    path = out_dir / "curves" / f"study_{args.study}_{args.metric}.png"
    plot_study(runs, metric=args.metric, title=f"{args.study}: {args.metric}", save_path=path, labels=labels)
    print(f"{len(runs)} runs -> {path}")


def cmd_summary(args: argparse.Namespace) -> None:
    """Print (and save) the mean ± std of the validation metrics over seeds.

    With ``--study``, also names the value of the factor with the highest mean
    validation macro-F1 (the selection rule of the tuning plan).
    """
    out_dir = tracking.experiments_dir(load_config(args.config))
    table = tracking.build_log(out_dir)
    if args.study:
        table = study_table(out_dir, args.study, study_factor(args.study))
    if table.empty:
        raise SystemExit("No matching runs logged yet.")
    summary = tracking.seed_summary(table)
    path = out_dir / f"summary_{args.study or 'all'}.csv"
    summary.to_csv(path, index=False)
    readable = [c for c in summary.columns if not c.endswith(("_mean", "_std")) and c != "setup_hash"]
    print(summary[readable].to_string(index=False))
    if args.study and "val_macro_f1_mean" in summary and summary["val_macro_f1_mean"].notna().any():
        best = summary.loc[summary["val_macro_f1_mean"].idxmax()]
        print(f"best by validation macro-F1: {best.get('factor_value', '')} ({best['val_macro_f1']})")
    print(f"-> {path}")


def _date_from_run_id(run_id: str) -> str | None:
    """Turn a timestamp such as ``20261211T172113Z`` inside a run ID into ISO format."""
    match = re.search(r"(\d{8})T(\d{6})", run_id)
    if not match:
        return None
    day, time_ = match.groups()
    return f"{day[:4]}-{day[4:6]}-{day[6:]}T{time_[:2]}:{time_[2:4]}:{time_[4:]}"


def cmd_import(args: argparse.Namespace) -> None:
    """Add a run that was recorded outside the tracker to the experiment log.

    Takes the per-epoch history CSV (one ``epoch`` column plus Keras metric
    columns), the resolved config of the run and, optionally, a JSON file
    with ``run_id``, ``commit`` and ``train_command_wall_seconds``. The run
    keeps its original ID, date and commit.
    """
    with open(resolve_path(args.config), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    history_frame = pd.read_csv(resolve_path(args.history))
    history = {c: history_frame[c].tolist() for c in history_frame.columns if c != "epoch"}

    info = {}
    if args.info:
        with open(resolve_path(args.info), encoding="utf-8") as f:
            info = json.load(f)
    run_id = info.get("run_id")
    params = {}
    if args.params_total is not None:
        params["total"] = args.params_total
    if args.params_trainable is not None:
        params["trainable"] = args.params_trainable
    if params.get("total") is not None and params.get("trainable") is not None:
        params["non_trainable"] = params["total"] - params["trainable"]

    record = tracking.log_run(
        config,
        history=history,
        params=params,
        train_time_s=info.get("train_command_wall_seconds"),
        study=args.study or "",
        config_file=args.config,
        author=args.author,
        notes=args.notes,
        run_id=run_id,
        date=_date_from_run_id(run_id) if run_id else None,
        git_commit=info.get("commit", "")[:7] or None,
        environment={"gpu": args.gpu or "unknown", "imported": True},
    )
    print(f"imported {record['run_id']} -> {tracking.experiments_dir(config) / 'runs'}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments of the runner."""
    parser = argparse.ArgumentParser(description="Run and summarise experiments.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="Show the tuning studies.").set_defaults(func=cmd_list)

    run = sub.add_parser("run", help="Train a study or one config (optionally with several seeds).")
    target = run.add_mutually_exclusive_group(required=True)
    target.add_argument("--study", help="Study name from configs/studies.yaml.")
    target.add_argument("--config", help="A single config file.")
    run.add_argument("--name", default="", help="Study/group name to record for a single --config run.")
    run.add_argument("--seeds", type=int, nargs="+", help="Seeds to run (default: the config's seed).")
    run.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Overrides for every run.")
    run.add_argument("--author", default=None, help="Who runs it (default: $EXPERIMENT_AUTHOR or git user).")
    run.add_argument("--notes", default="", help="Remark stored in the log.")
    run.add_argument("--retrain", action="store_true", help="Train even if the same setup and seed is logged.")
    run.add_argument("--dry-run", action="store_true", help="Only print the planned runs.")
    run.set_defaults(func=cmd_run)

    imp = sub.add_parser("import", help="Add a run recorded outside the tracker to the log.")
    imp.add_argument("--history", required=True, help="Per-epoch history CSV (epoch + metric columns).")
    imp.add_argument("--config", required=True, help="The run's fully resolved config YAML.")
    imp.add_argument("--info", default=None, help="JSON with run_id, commit, train_command_wall_seconds.")
    imp.add_argument("--author", default=None, help="Who made the run.")
    imp.add_argument("--study", default="", help="Study the run belongs to, if any.")
    imp.add_argument("--params-total", type=int, default=None, help="Total parameter count.")
    imp.add_argument("--params-trainable", type=int, default=None, help="Trainable parameter count.")
    imp.add_argument("--gpu", default=None, help="GPU the run used, if known.")
    imp.add_argument("--notes", default="", help="Remark stored in the log.")
    imp.set_defaults(func=cmd_import)

    for name, func, help_text in (
        ("log", cmd_log, "Rebuild experiments/experiment_log.csv."),
        ("plot", cmd_plot, "Overlay the curves of one study."),
        ("summary", cmd_summary, "Mean ± std over seeds."),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", default="configs/base.yaml", help="Config that names the experiments folder.")
        if name in ("plot", "summary"):
            p.add_argument("--study", required=(name == "plot"), default=None, help="Study name.")
        if name == "plot":
            p.add_argument("--metric", default="val_loss", help="History key, e.g. val_loss or val_macro_f1.")
        if name == "log":
            p.add_argument("--relabel", action="store_true", help="Recompute fit_diagnosis with the current rules.")
        p.set_defaults(func=func)

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    args = parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
