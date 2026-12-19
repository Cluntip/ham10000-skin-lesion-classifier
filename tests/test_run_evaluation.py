"""Unit tests for src/run_evaluation.py (no TensorFlow needed: the commands are recorded, not run)."""

import pandas as pd
import pytest

from src import run_evaluation as re_


@pytest.fixture
def commands(monkeypatch):
    """Record the commands instead of running them."""
    calls = []
    monkeypatch.setattr(re_, "run", lambda cmd, env=None: calls.append(list(cmd)))
    return calls


def make_repo(tmp_path, monkeypatch, files):
    """A fake repository root that contains only the given files."""
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x")
    monkeypatch.setattr(re_, "ROOT", tmp_path)


def test_parse_seed_weights():
    assert re_.parse_seed_weights(["42=a.weights.h5", "7=b.weights.h5"]) == {42: "a.weights.h5", 7: "b.weights.h5"}
    for bad in (["a.weights.h5"], ["x=a.h5"], ["42="]):
        with pytest.raises(ValueError):
            re_.parse_seed_weights(bad)


def test_overrides():
    assert re_.overrides([]) == []
    assert re_.overrides(["a=1"]) == ["--set", "a=1"]


def test_best_model_ignores_baselines():
    summary = pd.DataFrame({"model": ["mlp_baseline", "custom_cnn", "resnet50_frozen"],
                            "macro_f1": [0.9, 0.26, 0.56]})
    assert re_.best_model(summary, ["custom_cnn", "resnet50_frozen"]) == "resnet50_frozen"
    assert re_.best_model(summary, ["resnet50_finetune"]) is None


def test_prepare_models_skips_missing_configs_and_uses_existing_checkpoints(tmp_path, monkeypatch, commands):
    # Model A: config and checkpoint exist. Model B: config only. Model C: no config.
    make_repo(tmp_path, monkeypatch, ["configs/base.yaml", re_.MODELS["custom_cnn"][2], "configs/resnet50_frozen.yaml"])
    available = re_.prepare_models(train_missing=False)
    assert list(available) == ["custom_cnn"]
    assert commands == []


def test_prepare_models_trains_a_missing_checkpoint(tmp_path, monkeypatch, commands):
    make_repo(tmp_path, monkeypatch, ["configs/resnet50_frozen.yaml"])
    re_.prepare_models(train_missing=True)
    assert len(commands) == 1
    cmd = commands[0]
    assert cmd[:4] == ["-m", "src.train", "--config", "configs/resnet50_frozen.yaml"]
    assert cmd[cmd.index("--save-weights") + 1] == re_.B_WEIGHTS


def test_evaluate_all_passes_the_split_and_model_c_overrides(tmp_path, monkeypatch, commands):
    make_repo(tmp_path, monkeypatch, ["experiments/logreg_baseline_test.npy"])
    model_c = {"resnet50_finetune": re_.MODELS["resnet50_finetune"]}
    names = re_.evaluate_all(model_c, "test")
    assert names == ["majority_baseline", "logreg_baseline", "resnet50_finetune"]  # no mlp file: skipped
    assert all(cmd[cmd.index("--split") + 1] == "test" for cmd in commands)
    assert f"model.frozen_weights={re_.B_WEIGHTS}" in commands[-1]


def test_test_split_needs_confirmation(commands):
    with pytest.raises(SystemExit):
        re_.main(["test", "--config", "configs/base.yaml", "--weights", "42=a.weights.h5"])
    assert commands == []


def test_rehearsal_needs_no_confirmation_and_never_uses_test(monkeypatch, commands):
    seen = {}
    monkeypatch.setattr(re_, "run_test", lambda cfg, extra, weights, thr, rehearse=False: seen.update(
        rehearse=rehearse, weights=weights))
    re_.main(["test", "--config", "configs/base.yaml", "--weights", "42=a.weights.h5", "7=b.weights.h5",
              "--rehearse"])
    assert seen == {"rehearse": True, "weights": {42: "a.weights.h5", 7: "b.weights.h5"}}
    assert commands == []


def test_rehearsal_evaluates_on_validation_only(tmp_path, monkeypatch, commands):
    import src.config
    import src.evaluate

    make_repo(tmp_path, monkeypatch, ["a.weights.h5", "experiments/eval/comparison_val/summary.csv"])
    comp = tmp_path / "experiments/eval/comparison_val"
    monkeypatch.setattr(src.evaluate, "summarize_seeds", lambda *a, **k: pd.DataFrame({"m": [1]}))
    monkeypatch.setattr(src.evaluate, "compare_models", lambda root, split, names: (
        comp.mkdir(exist_ok=True), (comp / "summary.csv").write_text("rehearsal"), comp)[-1])
    monkeypatch.setattr(src.evaluate, "load_evaluation", lambda d: ({}, [0], pd.DataFrame([[1.0]]).values))
    monkeypatch.setattr(src.evaluate, "evaluation_splits", lambda c: {"val": pd.DataFrame({"image_path": ["x"]})})
    monkeypatch.setattr(src.evaluate, "error_rate_by", lambda *a: pd.DataFrame({"e": [0]}))
    monkeypatch.setattr(src.config, "load_config", lambda *a: {})
    monkeypatch.setattr(re_, "evaluate_all", lambda avail, split: (seen.append(split), ["majority_baseline"])[-1])
    exports = []
    monkeypatch.setattr(re_, "export_and_benchmark", lambda w, c, e, model_dir, img: exports.append(model_dir))
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pd.DataFrame({"m": [1]}))
    seen = []
    for d in ("final_s42_val",):
        (tmp_path / "experiments/eval" / d).mkdir(parents=True)

    out = re_.run_test("configs/base.yaml", [], {42: "a.weights.h5"}, 0.2, rehearse=True)

    assert seen == ["val"]
    assert all(cmd[cmd.index("--split") + 1] == "val" for cmd in commands if "--split" in cmd)
    assert exports == ["experiments/rehearsal_model"]
    assert out.name == "comparison_rehearsal_val"
    assert (comp / "summary.csv").read_text() == "x"  # the real validation comparison is back


def test_threshold_command_evaluates_on_validation(tmp_path, monkeypatch, commands):
    make_repo(tmp_path, monkeypatch, ["w.weights.h5"])
    chosen = {}
    monkeypatch.setattr(re_, "choose_mel_threshold", lambda name, cfg, extra, root: chosen.update(name=name) or {})
    re_.main(["threshold", "--config", "configs/base.yaml", "--weights", "w.weights.h5"])
    assert commands[0][commands[0].index("--split") + 1] == "val"
    assert chosen == {"name": "final_s42"}


def test_threshold_command_needs_the_checkpoint(tmp_path, monkeypatch, commands):
    make_repo(tmp_path, monkeypatch, [])
    with pytest.raises(FileNotFoundError):
        re_.main(["threshold", "--config", "configs/base.yaml", "--weights", "missing.weights.h5"])
    assert commands == []
