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
