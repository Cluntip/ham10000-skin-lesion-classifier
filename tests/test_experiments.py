"""Unit tests for src/experiments.py (training is replaced by a fake function)."""

import json

import pandas as pd
import pytest
import yaml

from src.config import CONFIG_DIR, load_config
from src.experiments import check_one_factor, load_studies, main, run_one, study_table
from src.tracking import get_by_path

FAKE_HISTORY = {
    "loss": [1.0, 0.8, 0.7],
    "val_loss": [1.0, 0.9, 0.95],
    "macro_f1": [0.2, 0.3, 0.35],
    "val_macro_f1": [0.2, 0.28, 0.27],
}


class FakeModel:
    trainable_weights = []

    def count_params(self):
        return 0


def fake_train(config):
    """Pretend to train: the score depends on the seed so seeds differ."""
    history = {**FAKE_HISTORY, "val_macro_f1": [v + config["experiment"]["seed"] / 1000 for v in FAKE_HISTORY["val_macro_f1"]]}
    return FakeModel(), history


@pytest.fixture
def config_file(tmp_path):
    """A config that extends base.yaml but logs into a temporary folder."""
    path = tmp_path / "tmp_config.yaml"
    path.write_text(f"extends: {CONFIG_DIR / 'base.yaml'}\npaths:\n  experiments_dir: {tmp_path / 'experiments'}\n")
    return path


#: The reference run of each study: Model A's base.yaml for the training
#: factors, Model B's config for the architecture factor (head width).
STUDY_REFERENCES = {
    "learning_rate": "base.yaml",
    "batch_size": "base.yaml",
    "optimizer": "base.yaml",
    "head_units": "resnet50_frozen.yaml",
}


def test_every_study_changes_exactly_one_factor():
    studies = load_studies()
    assert set(STUDY_REFERENCES) <= set(studies)
    for name, study in studies.items():
        check_one_factor(name, study)  # raises if a config changes anything else
        assert len(study["configs"]) >= 3
        assert STUDY_REFERENCES.get(name, "base.yaml") in study["configs"]  # every study includes its reference


def test_study_values():
    studies = load_studies()
    values = {
        name: sorted(str(get_by_path(load_config(CONFIG_DIR / f), s["factor"])) for f in s["configs"])
        for name, s in studies.items()
    }
    assert values["optimizer"] == ["adam", "sgd", "sgd_momentum"]
    assert values["learning_rate"] == ["0.0001", "0.001", "0.01"]
    assert values["batch_size"] == ["16", "32", "64"]
    assert values["head_units"] == ["128", "256", "64"]  # sorted as text


def test_check_one_factor_rejects_a_second_change(tmp_path):
    (tmp_path / "ref.yaml").write_text("experiment: {name: ref, seed: 1}\ntrain: {learning_rate: 0.1, batch_size: 32}\n")
    (tmp_path / "bad.yaml").write_text("extends: ref.yaml\nexperiment: {name: bad}\ntrain: {learning_rate: 0.01, batch_size: 64}\n")
    study = {"factor": "train.learning_rate", "configs": ["ref.yaml", "bad.yaml"]}
    with pytest.raises(ValueError, match="batch_size"):
        check_one_factor("lr", study, studies_file=tmp_path / "studies.yaml")


def test_dry_run_lists_the_plan(capsys):
    main(["run", "--study", "learning_rate", "--seeds", "1", "2", "--dry-run"])
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[")]
    assert len(lines) == 6  # 3 configs x 2 seeds
    assert "lr_1e-2.yaml" in lines[0]


class CountingTrain:
    """fake_train that counts how often it is called."""

    def __init__(self):
        self.calls = 0

    def __call__(self, config):
        self.calls += 1
        return fake_train(config)


def test_run_one_reuses_an_identical_run(config_file, tmp_path):
    train = CountingTrain()
    first = run_one(config_file, seed=42, study="demo", author="Amr", train_fn=train)
    assert first["study"] == "demo" and first["seed"] == 42

    again = run_one(config_file, seed=42, study="demo", train_fn=train)
    assert again["run_id"] == first["run_id"] and train.calls == 1  # reused, not retrained

    run_one(config_file, seed=43, study="demo", train_fn=train)  # new seed: trained
    run_one(config_file, seed=42, study="demo", retrain=True, train_fn=train)  # forced
    assert train.calls == 3
    table = pd.read_csv(tmp_path / "experiments" / "experiment_log.csv")
    assert sorted(table["seed"]) == [42, 42, 43]


def test_reference_run_is_shared_between_studies(config_file, tmp_path, capsys):
    train = CountingTrain()
    run_one(config_file, seed=42, study="learning_rate", factor="train.learning_rate", train_fn=train)
    run_one(config_file, seed=42, study="batch_size", factor="train.batch_size", train_fn=train)
    assert train.calls == 1

    out_dir = tmp_path / "experiments"
    row = pd.read_csv(out_dir / "experiment_log.csv").iloc[0]
    assert row["study"] == "learning_rate;batch_size"

    table = study_table(out_dir, "batch_size", "train.batch_size")
    assert list(table["factor_value"]) == [32] and list(table["study"]) == ["batch_size"]

    main(["plot", "--config", str(config_file), "--study", "batch_size"])
    main(["summary", "--config", str(config_file), "--study", "batch_size"])
    assert (out_dir / "curves" / "study_batch_size_val_loss.png").exists()
    assert "best by validation macro-F1: 32" in capsys.readouterr().out


def test_import_keeps_the_original_run(tmp_path):
    folder = tmp_path / "model_b"
    folder.mkdir()
    pd.DataFrame({"epoch": [1, 2, 3], **FAKE_HISTORY}).to_csv(folder / "history.csv", index=False)
    (folder / "run_info.json").write_text(
        '{"run_id": "resnet50_frozen_seed42_20261211T172113Z", "commit": "7ca9e6e46bcb", '
        '"train_command_wall_seconds": 2447.5}'
    )
    config = load_config("configs/base.yaml", ["model.name=resnet50_frozen", f"paths.experiments_dir={tmp_path / 'exp'}"])
    (folder / "config.yaml").write_text(yaml.safe_dump(config))

    main(["import", "--history", str(folder / "history.csv"), "--info", str(folder / "run_info.json"),
          "--config", str(folder / "config.yaml"), "--author", "Marwan", "--params-total", "23850887",
          "--params-trainable", "263175", "--gpu", "Tesla T4"])

    row = pd.read_csv(tmp_path / "exp" / "experiment_log.csv").iloc[0]
    assert row["run_id"] == "resnet50_frozen_seed42_20261211T172113Z"
    assert row["date"] == "2026-12-11T17:21:13" and row["git_commit"] == "7ca9e6e"
    assert row["author"] == "Marwan" and row["train_time_s"] == 2447.5 and row["gpu"] == "Tesla T4"
    assert row["params_trainable"] == 263175 and row["best_epoch"] == 2


def test_log_plot_and_summary_commands(config_file, tmp_path, capsys):
    for seed in (42, 43, 44):
        run_one(config_file, seed=seed, study="final", author="Ammar", train_fn=fake_train)

    main(["log", "--config", str(config_file)])
    main(["plot", "--config", str(config_file), "--study", "final", "--metric", "val_macro_f1"])
    main(["summary", "--config", str(config_file), "--study", "final"])

    out_dir = tmp_path / "experiments"
    assert (out_dir / "curves" / "study_final_val_macro_f1.png").exists()
    summary = pd.read_csv(out_dir / "summary_final.csv")
    assert summary.loc[0, "n_seeds"] == 3
    assert "±" in summary.loc[0, "val_macro_f1"]
    assert "±" in capsys.readouterr().out


def test_log_relabel_recomputes_fit_diagnosis(config_file, tmp_path):
    record = run_one(config_file, seed=42, train_fn=fake_train)
    path = tmp_path / "experiments" / "runs" / f"{record['run_id']}.json"
    stored = json.loads(path.read_text())
    stored["fit_diagnosis"] = "outdated label"
    path.write_text(json.dumps(stored))
    curve = tmp_path / "experiments" / "curves" / f"{record['run_id']}.png"
    curve.unlink()
    main(["log", "--config", str(config_file), "--relabel"])
    assert json.loads(path.read_text())["fit_diagnosis"] == record["fit_diagnosis"]
    assert curve.exists()  # redrawn, since its title shows the label
