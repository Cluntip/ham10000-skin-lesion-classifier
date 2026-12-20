"""Run the whole evaluation with one command (validation, or the final test run).

All the evaluation steps live here as plain Python, so they run the same way
in a Colab cell (``!python -m src.run_evaluation val``), a terminal or a server::

    python -m src.run_evaluation val                  # every model on the validation split
    python -m src.run_evaluation val --no-train       # only models whose checkpoints exist
    python -m src.run_evaluation test --config configs/resnet50_finetune.yaml \\
        --set model.frozen_weights=experiments/checkpoints/resnet50_frozen_seed42.weights.h5 \\
        --weights 42=experiments/checkpoints/final_seed42.weights.h5 \\
                  7=experiments/checkpoints/final_seed7.weights.h5 \\
                  123=experiments/checkpoints/final_seed123.weights.h5 \\
        --confirm-final
    python -m src.run_evaluation threshold --config configs/resnet50_finetune.yaml \
        --set model.frozen_weights=... --weights experiments/checkpoints/final_seed42.weights.h5
    python -m src.run_evaluation test ... --rehearse  # same steps on validation, before the real run

``val`` (Milestone 3-4, used for every decision):

1. Finds each model's checkpoint; a missing one is re-trained with its
   owner's command (same config, seed 42) unless ``--no-train``.
2. Evaluates the baselines and Models A / B / C with ``src.evaluate``.
3. Writes the side-by-side comparison (``experiments/eval/comparison_val/``).
4. Chooses a melanoma threshold for the best model, on validation only.
5. Exports the best model to ``models/candidate/``, checks the export gives
   the same metrics, and times it on GPU and on CPU.
6. Copies two demo examples and writes ``results.json`` for the report.

``threshold`` (validation only): evaluates one checkpoint, normally the final
model, and chooses its melanoma threshold with the same fixed rule as ``val``.
Its result is the ``--mel-threshold`` of the test run.

``test`` (run ONCE, after the final model and threshold are frozen on
validation): evaluates every seed of the final model and the baselines on the
test split, writes mean ± std over the seeds and the error-rate tables, then
exports the final model to ``models/`` and times it. The seed-42 run (or the
first seed given) is the one used for the comparison, the error analysis and
the deployed model. ``--mel-threshold`` must come from ``val`` run on the
final model; leave it out for the plain argmax rule. ``--rehearse`` runs the
same steps on the validation split (export to ``experiments/rehearsal_model``),
so the one real run cannot fail halfway.

Each step calls the existing command-line scripts (``src.train``,
``src.evaluate``, ``src.predict``, ``src.baselines``) in a fresh process, so
TensorFlow frees the GPU between models and each step is the same command a
teammate would type by hand.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CKPT = "experiments/checkpoints"
EVAL = "experiments/eval"
B_WEIGHTS = f"{CKPT}/resnet50_frozen_seed42.weights.h5"

#: The models compared on validation: name -> (title, config, checkpoint, --set overrides).
#: Model C starts from Model B's checkpoint, so it needs B's weights as an override.
MODELS: dict[str, tuple[str, str, str, list[str]]] = {
    "custom_cnn": ("Model A: custom CNN", "configs/base.yaml", f"{CKPT}/custom_cnn_seed42.weights.h5", []),
    "resnet50_frozen": ("Model B: ResNet-50, frozen", "configs/resnet50_frozen.yaml", B_WEIGHTS, []),
    "resnet50_finetune": ("Model C: ResNet-50, fine-tuned", "configs/resnet50_finetune.yaml",
                          f"{CKPT}/resnet50_finetune_seed42.weights.h5", [f"model.frozen_weights={B_WEIGHTS}"]),
}
BASELINES = ("logreg", "mlp")
BASE_CONFIG = "configs/base.yaml"


def run(cmd: Sequence[str], env: dict | None = None) -> None:
    """Run one project command from the repository root and stop on failure.

    Args:
        cmd: The command after ``python``, e.g. ``["-m", "src.evaluate", ...]``.
        env: Environment variables; ``None`` keeps the current ones.

    Raises:
        subprocess.CalledProcessError: If the command fails.
    """
    full = [sys.executable, *cmd]
    print("$ python", " ".join(cmd), flush=True)
    # Unbuffered, so long training logs appear while they run, not at the end.
    env = dict(os.environ if env is None else env, PYTHONUNBUFFERED="1")
    subprocess.run(full, cwd=ROOT, env=env, check=True)


def overrides(extra: Sequence[str]) -> list[str]:
    """``--set`` arguments for the given overrides (nothing when there are none)."""
    return ["--set", *extra] if extra else []


def prepare_models(train_missing: bool = True) -> dict[str, tuple[str, str, str, list[str]]]:
    """Find each model's checkpoint, training the missing ones if allowed.

    A model whose config is not on this branch is skipped. A failed training
    run is reported and skipped, so one broken model does not stop the
    evaluation of the others.

    Args:
        train_missing: Re-train a model whose checkpoint is missing.

    Returns:
        The entries of :data:`MODELS` that have a checkpoint.
    """
    available = {}
    for name, (title, cfg, weights, extra) in MODELS.items():
        if not (ROOT / cfg).exists():
            print(f"{title}: {cfg} is not on this branch yet, skipped")
            continue
        if not (ROOT / weights).exists() and train_missing:
            print(f"=== {title}: no checkpoint, training it with the owner's command ===")
            start = time.time()
            try:
                run(["-m", "src.train", "--config", cfg, *overrides(extra), "--save-weights", weights,
                     "--save-history", weights.replace(".weights.h5", "_history.csv")])
                print(f"{title}: trained in {(time.time() - start) / 60:.1f} min")
            except subprocess.CalledProcessError as error:
                print(f"{title}: training failed ({error}); skipped")
        if (ROOT / weights).exists():
            available[name] = MODELS[name]
        else:
            print(f"{title}: no checkpoint at {weights}, skipped")
    return available


def evaluate_all(available: dict, split: str = "val") -> list[str]:
    """Evaluate the baselines and the given models on one split.

    Args:
        available: Models to evaluate, as returned by :func:`prepare_models`.
        split: ``"val"`` or ``"test"``.

    Returns:
        The names of the evaluations, baselines first, in comparison order.
    """
    run(["-m", "src.evaluate", "--config", BASE_CONFIG, "--baseline", "majority", "--split", split])
    names = ["majority_baseline"]
    for b in BASELINES:
        probs = f"experiments/{b}_baseline_{split}.npy"
        if not (ROOT / probs).exists():
            print(f"{b} baseline: {probs} not found, skipped")
            continue
        run(["-m", "src.evaluate", "--config", BASE_CONFIG, "--probs", probs, "--name", f"{b}_baseline",
             "--split", split])
        names.append(f"{b}_baseline")
    for name, (title, cfg, weights, extra) in available.items():
        print(f"=== {title} ===")
        run(["-m", "src.evaluate", "--config", cfg, *overrides(extra), "--weights", weights, "--name", name,
             "--split", split])
        names.append(name)
    return names


def best_model(summary: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    """The candidate with the highest macro-F1 in a comparison table.

    Args:
        summary: Table with ``model`` and ``macro_f1`` columns.
        candidates: Model names allowed to win (the neural models, not baselines).

    Returns:
        The best name, or ``None`` if no candidate is in the table.
    """
    rows = summary[summary["model"].isin(list(candidates))]
    if rows.empty:
        return None
    return str(rows.sort_values("macro_f1", ascending=False).iloc[0]["model"])


def choose_mel_threshold(name: str, cfg: str, extra: Sequence[str], eval_root: Path) -> dict:
    """Choose the melanoma threshold of one model on its validation predictions.

    Rule fixed in advance (``evaluate.choose_threshold``): the highest
    melanoma recall whose macro-F1 stays within 0.02 of the argmax rule.
    The test split is not used.

    Returns:
        ``{"threshold", "sweep", "argmax", "fixed"}`` for the results file.
    """
    from src.config import load_config
    from src.evaluate import (choose_threshold, evaluate_predictions, evaluation_splits, load_evaluation,
                              plot_threshold_sweep, threshold_predictions, threshold_sweep)

    config = load_config(str(ROOT / cfg), list(extra))
    classes = config["data"]["classes"]
    folder = eval_root / f"{name}_val"
    metrics, y, p = load_evaluation(folder)
    sweep = threshold_sweep(y, p, classes, "mel")
    threshold = choose_threshold(sweep, metrics["macro_f1"], "mel", max_macro_f1_drop=0.02)
    sweep.to_csv(folder / "mel_threshold_sweep.csv", index=False)
    plot_threshold_sweep(sweep, folder / "mel_threshold_sweep.png", threshold,
                         title=f"{name}: melanoma threshold (validation)")
    print(sweep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nChosen melanoma threshold: {threshold}")
    fixed = evaluate_predictions(y, p, classes, eval_root / f"{name}_mel{threshold:g}_val",
                                 name=f"{name}_mel{threshold:g}", metadata=evaluation_splits(config)["val"],
                                 y_pred=threshold_predictions(p, classes.index("mel"), threshold))
    keys = ("macro_f1", "melanoma_recall", "malignant_recall", "accuracy", "balanced_accuracy")
    for key in keys[:4]:
        print(f"{key:<17} argmax {metrics[key]:.3f}  ->  threshold {fixed[key]:.3f}")
    return {"threshold": threshold, "sweep": sweep.round(3).to_dict("records"),
            "argmax": {k: round(metrics[k], 4) for k in keys}, "fixed": {k: round(fixed[k], 4) for k in keys}}


def export_and_benchmark(weights: str, cfg: str, extra: Sequence[str], model_dir: str, image: str,
                         check_name: str | None = None, expected_macro_f1: float | None = None) -> None:
    """Export a checkpoint to a deployable ``.keras`` model and time it.

    Args:
        weights: The ``.weights.h5`` checkpoint.
        cfg: Its training config.
        extra: Its ``--set`` overrides.
        model_dir: Where ``final_model.keras`` and ``inference_config.json`` go.
        image: An image to time the predictions on.
        check_name: If given, the exported model is evaluated on validation
            under this name and must reproduce ``expected_macro_f1``.
        expected_macro_f1: The checkpoint's validation macro-F1.
    """
    from src.evaluate import load_evaluation

    run(["-m", "src.predict", "--export-weights", weights, "--config", cfg, *overrides(extra),
         "--model-dir", model_dir])
    if check_name:
        # Round trip: the exported file must give the same validation metrics as the checkpoint.
        run(["-m", "src.evaluate", "--config", cfg, *overrides(extra), "--model", f"{model_dir}/final_model.keras",
             "--name", check_name])
        got = load_evaluation(ROOT / EVAL / f"{check_name}_val")[0]["macro_f1"]
        print(f"Round trip macro-F1 {got:.4f} vs checkpoint {expected_macro_f1:.4f}")
        if abs(got - expected_macro_f1) > 1e-6:
            raise RuntimeError("The exported model does not reproduce the checkpoint's metrics.")
    run(["-m", "src.predict", image, "--model-dir", model_dir, "--benchmark", "50"])
    print("CPU only:")
    run(["-m", "src.predict", image, "--model-dir", model_dir, "--benchmark", "20"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))


def copy_demo_examples(name: str, cfg: str, extra: Sequence[str], eval_root: Path) -> None:
    """Copy a correct melanoma and the most confident mistake to ``app/examples/``."""
    from src.config import load_config
    from src.evaluate import evaluation_splits, load_evaluation

    config = load_config(str(ROOT / cfg), list(extra))
    classes = config["data"]["classes"]
    _, y, p = load_evaluation(eval_root / f"{name}_val")
    errors = pd.read_csv(eval_root / f"{name}_val" / "worst_errors.csv")
    examples = ROOT / "app" / "examples"
    shutil.copy(errors["image_path"].iloc[0], examples / "known_failure_case.jpg")
    mel = classes.index("mel")
    hits = np.where((y == mel) & (p.argmax(1) == mel))[0]
    if len(hits):
        val = evaluation_splits(config)["val"]
        shutil.copy(val["image_path"].iloc[hits[0]], examples / "melanoma_correct.jpg")
    print("Demo examples copied to app/examples/")


def results_summary(comp: Path, eval_root: Path, best: str, threshold: dict | None) -> dict:
    """Collect the numbers the report needs into one dictionary (saved as ``results.json``)."""
    summary = pd.read_csv(comp / "summary.csv")

    def metrics(n):
        with open(eval_root / f"{n}_val" / "metrics.json", encoding="utf-8") as f:
            return json.load(f)

    errors = pd.read_csv(eval_root / f"{best}_val" / "worst_errors.csv")
    out = {
        "summary": summary.round(4).to_dict("records"),
        "per_class_recall": pd.read_csv(comp / "per_class_recall.csv").round(3).to_dict("records"),
        "per_class_f1": pd.read_csv(comp / "per_class_f1.csv").round(3).to_dict("records"),
        "confusion_matrices": {n: metrics(n)["confusion_matrix"] for n in summary["model"]},
        "auc": {n: {k: round(v["auc"], 3) for k, v in metrics(n)["per_class"].items()} for n in summary["model"]},
        "best_model": best,
        "top_confusions": pd.read_csv(eval_root / f"{best}_val" / "top_confusions.csv").head(6).to_dict("records"),
        "worst_errors": errors[["true", "predicted", "confidence", "dx_type", "localization", "age"]]
        .round(3).to_dict("records"),
    }
    if threshold:
        out.update({"mel_threshold": threshold["threshold"], "sweep": threshold["sweep"], "fixed": threshold["fixed"]})
    return out


def run_validation(train_missing: bool = True, export: bool = True) -> Path:
    """Every model on the validation split, end to end (see the module docstring).

    Returns:
        The comparison folder, ``experiments/eval/comparison_val``.
    """
    from src.evaluate import compare_models

    eval_root = ROOT / EVAL
    available = prepare_models(train_missing)
    print("Models with checkpoints:", list(available))
    names = evaluate_all(available, "val")
    comp = compare_models(eval_root, "val", names=names)
    summary = pd.read_csv(comp / "summary.csv")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    best = best_model(summary, available)
    print("Best model on validation macro-F1:", best)
    if not best:
        return comp
    _, cfg, weights, extra = available[best]
    threshold = choose_mel_threshold(best, cfg, extra, eval_root)
    if export:
        sample = pd.read_csv(eval_root / f"{best}_val" / "worst_errors.csv")["image_path"].iloc[0]
        best_f1 = float(summary.loc[summary["model"] == best, "macro_f1"].iloc[0])
        export_and_benchmark(weights, cfg, extra, "models/candidate", sample,
                             check_name="candidate_roundtrip", expected_macro_f1=best_f1)
        copy_demo_examples(best, cfg, extra, eval_root)
    with open(comp / "results.json", "w", encoding="utf-8") as f:
        json.dump(results_summary(comp, eval_root, best, threshold), f, indent=1, default=str)
    print(f"Key numbers for the report: {comp / 'results.json'}")
    return comp


def parse_seed_weights(items: Sequence[str]) -> dict[int, str]:
    """Turn ``["42=a.weights.h5", "7=b.weights.h5"]`` into ``{42: "a.weights.h5", 7: "b.weights.h5"}``."""
    seeds = {}
    for item in items:
        seed, sep, path = item.partition("=")
        if not sep or not seed.strip().isdigit() or not path:
            raise ValueError(f"Expected SEED=PATH, got {item!r}")
        seeds[int(seed)] = path
    return seeds


def run_test(cfg: str, extra: Sequence[str], seed_weights: dict[int, str], mel_threshold: float | None,
             rehearse: bool = False) -> Path:
    """The one-time test evaluation of the final model and the baselines.

    Args:
        cfg: Training config of the final model.
        extra: Its ``--set`` overrides.
        seed_weights: One checkpoint per seed (the spec asks for at least 3).
        mel_threshold: Melanoma threshold chosen on validation, or ``None``.
        rehearse: Run every step on the validation split instead, export to
            ``experiments/rehearsal_model`` and keep ``comparison_val``
            untouched. This checks the whole command before the real,
            one-time run, without looking at the test split.

    Returns:
        The comparison folder: ``comparison_test``, or ``comparison_rehearsal_val``
        when rehearsing.
    """
    from src.config import load_config
    from src.evaluate import compare_models, error_rate_by, evaluation_splits, load_evaluation, summarize_seeds

    missing = [w for w in seed_weights.values() if not (ROOT / w).exists()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")
    split = "val" if rehearse else "test"
    eval_root = ROOT / EVAL
    # A rehearsal writes its own comparison; keep the real validation one aside meanwhile.
    real_comp, kept = eval_root / "comparison_val", eval_root / "comparison_val_kept"
    if rehearse and real_comp.exists():
        shutil.rmtree(kept, ignore_errors=True)
        real_comp.rename(kept)
    # The seed-42 run is the one shown in the comparison, the error analysis and the demo.
    primary = 42 if 42 in seed_weights else next(iter(seed_weights))
    names = []
    for seed, weights in seed_weights.items():
        names.append(f"final_s{seed}")
        run(["-m", "src.evaluate", "--config", cfg, *overrides(extra), "--weights", weights,
             "--name", names[-1], "--split", split])
        if mel_threshold is not None:
            run(["-m", "src.evaluate", "--config", cfg, *overrides(extra), "--weights", weights,
                 "--name", f"final_s{seed}_mel", "--split", split, "--mel-threshold", str(mel_threshold)])
    for b in BASELINES:
        if not (ROOT / f"experiments/{b}_baseline_{split}.npy").exists():
            run(["-m", "src.baselines", "--config", BASE_CONFIG, "--model", b, "--split", split])
    baselines = evaluate_all({}, split)

    seeds = summarize_seeds(eval_root, names, split)
    seeds.to_csv(eval_root / f"final_{split}_seeds.csv", index=False)
    print(f"Final model, {split} split, mean ± std over seeds:")
    print(seeds.to_string(index=False))
    if mel_threshold is not None:
        seeds_mel = summarize_seeds(eval_root, [f"{n}_mel" for n in names], split)
        seeds_mel.to_csv(eval_root / f"final_{split}_seeds_mel.csv", index=False)
        print("\nWith the melanoma threshold chosen on validation:")
        print(seeds_mel.to_string(index=False))
    main_name = f"final_s{primary}"
    comp = compare_models(eval_root, split, names=[*baselines, main_name])
    print(pd.read_csv(comp / "summary.csv").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if rehearse:
        rehearsal = eval_root / "comparison_rehearsal_val"
        shutil.rmtree(rehearsal, ignore_errors=True)
        comp = comp.rename(rehearsal)
        if kept.exists():
            kept.rename(real_comp)

    # Error rate by diagnosis method and body site, for the error analysis.
    _, y, p = load_evaluation(eval_root / f"{main_name}_{split}")
    df = evaluation_splits(load_config(str(ROOT / cfg), list(extra)))[split]
    for col in ("dx_type", "localization"):
        table = error_rate_by(df, y, p.argmax(1), col)
        table.to_csv(eval_root / f"{main_name}_{split}" / f"error_rate_by_{col}.csv", index=False)
        print(table.to_string(index=False))

    # Deploy the final model (the primary seed) to models/ and time it.
    model_dir = "experiments/rehearsal_model" if rehearse else "models"
    export_and_benchmark(seed_weights[primary], cfg, extra, model_dir, str(df["image_path"].iloc[0]))
    return comp


def run_threshold(cfg: str, extra: Sequence[str], weights: str, name: str) -> dict:
    """Evaluate one checkpoint on validation and choose its melanoma threshold.

    Args:
        cfg: The model's training config.
        extra: Its ``--set`` overrides.
        weights: The ``.weights.h5`` checkpoint.
        name: Evaluation name (folder ``experiments/eval/<name>_val``).

    Returns:
        See :func:`choose_mel_threshold`.
    """
    if not (ROOT / weights).exists():
        raise FileNotFoundError(f"Missing checkpoint: {weights}")
    run(["-m", "src.evaluate", "--config", cfg, *overrides(extra), "--weights", weights, "--name", name,
         "--split", "val"])
    return choose_mel_threshold(name, cfg, extra, ROOT / EVAL)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description="Run the whole evaluation with one command.")
    sub = parser.add_subparsers(dest="split", required=True)
    val = sub.add_parser("val", help="Every model on the validation split (all decisions are made here).")
    val.add_argument("--no-train", action="store_true", help="Do not re-train models whose checkpoint is missing.")
    val.add_argument("--no-export", action="store_true", help="Skip the export, the benchmark and the demo examples.")
    thr = sub.add_parser("threshold", help="One checkpoint on validation: choose its melanoma threshold.")
    thr.add_argument("--config", required=True, help="The model's training config.")
    thr.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Its config overrides.")
    thr.add_argument("--weights", required=True, help="The .weights.h5 checkpoint (e.g. the final seed-42 run).")
    thr.add_argument("--name", default="final_s42", help="Evaluation name (default: final_s42).")
    test = sub.add_parser("test", help="The final model and the baselines on the test split, ONCE.")
    test.add_argument("--config", required=True, help="Training config of the final model.")
    test.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Its config overrides.")
    test.add_argument("--weights", nargs="+", required=True, metavar="SEED=PATH", help="One checkpoint per seed.")
    test.add_argument("--mel-threshold", type=float, default=None, help="Chosen on validation (optional).")
    test.add_argument("--confirm-final", action="store_true",
                      help="Required: confirms the final model and threshold were frozen on validation.")
    test.add_argument("--rehearse", action="store_true",
                      help="Run every step on the validation split instead (no test data, no confirmation needed).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    args = parse_args(argv)
    # Print each line at once, so our messages and the sub-commands' output appear in order.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if args.split == "val":
        run_validation(train_missing=not args.no_train, export=not args.no_export)
        return
    if args.split == "threshold":
        run_threshold(args.config, args.set, args.weights, args.name)
        return
    if args.rehearse:
        run_test(args.config, args.set, parse_seed_weights(args.weights), args.mel_threshold, rehearse=True)
        return
    if not args.confirm_final:
        sys.exit("The test split is used once, for the frozen final model. Add --confirm-final to run it.")
    run_test(args.config, args.set, parse_seed_weights(args.weights), args.mel_threshold)


if __name__ == "__main__":
    main()
