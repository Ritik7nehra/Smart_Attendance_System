"""The evaluation must report the errors that are planted, and nothing that names anyone."""
import json

import cv2
import numpy as np
import pytest

from smart_attendance import cli, evaluation

from .conftest import FakeDetector, FakeEmbedder, photo


def put(folder, person, seed, name=None):
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{name or seed:>03}.png"), photo(person, seed))


@pytest.fixture
def dataset(tmp_path):
    """Three people. Bilal's "dim" folder holds a photo of Chen and one with nobody."""
    root = tmp_path / "photos"
    for folder, person in (("p-asha", "asha"), ("p-bilal", "bilal"), ("p-chen", "chen")):
        for seed in range(5):
            put(root / folder, person, seed)
    put(root / "p-bilal" / "dim", "chen", 7)
    put(root / "p-bilal" / "dim", None, 8)
    return root


def run(root, threshold=0.8, enroll=3):
    photos = evaluation.load_photos(root, FakeDetector(), FakeEmbedder(), enroll)
    return evaluation.evaluate(photos, "cosine", threshold, 0.05)


def test_planted_errors_are_counted_in_their_condition(dataset):
    report = run(dataset)
    assert (report["people"], report["enrollment_photos"]) == (3, 9)
    assert (report["tested_photos"], report["no_face"]) == (8, 1)
    default, dim = report["conditions"]["default"], report["conditions"]["dim"]
    assert default["no_name"]["errors"] == 0 and default["wrong_name"]["errors"] == 0
    assert default["stranger_accepted"] == {**default["stranger_accepted"], "errors": 0,
                                            "trials": 6}
    # Chen's face filed under Bilal: named as Chen, both when Bilal is in the gallery
    # and when he is taken out of it.
    assert dim["wrong_name"]["errors"] == 1 and dim["no_face"] == 1
    assert dim["stranger_accepted"]["errors"] == 1
    assert report["all"]["wrong_name"] == {**report["all"]["wrong_name"], "errors": 1,
                                           "trials": 7, "people_with_errors": 1}


def test_a_lookalike_shows_up_as_a_stranger_being_accepted(dataset):
    for seed in range(5):
        put(dataset / "p-twin", "asha", seed + 20)
    report = run(dataset)
    default = report["conditions"]["default"]
    assert default["stranger_accepted"]["errors"] == 4  # both twins, two tests each
    assert default["no_name"]["errors"] == 4  # and neither is named when both are enrolled


def test_a_reference_folder_is_used_to_enroll(dataset):
    for seed in range(2):
        put(dataset / "p-asha" / "enroll", "asha", seed + 40)
    report = run(dataset)
    assert report["enrollment_photos"] == 2 + 3 + 3
    assert report["conditions"]["default"]["photos"] == 5 + 2 + 2


def test_the_threshold_sweep_moves_the_right_way(dataset):
    sweep = run(dataset)["sweep"]
    rejected = [row["no_name"]["rate"] for row in sweep]
    accepted = [row["stranger_accepted"]["rate"] for row in sweep]
    assert rejected == sorted(rejected) and accepted == sorted(accepted, reverse=True)


def test_intervals_stay_honest_with_no_errors():
    low, high = evaluation.wilson(0, 30)
    assert low == 0.0 and 0.09 < high < 0.13  # not "0%, certainly"
    assert evaluation.wilson(0, 0) == (0.0, 1.0)
    low, high = evaluation.wilson(50, 100)
    assert np.isclose(low, 0.404, atol=0.002) and np.isclose(high, 0.596, atol=0.002)


def test_too_little_data_is_refused(tmp_path, dataset):
    with pytest.raises(ValueError, match="No folder"):
        run(tmp_path / "missing")
    with pytest.raises(ValueError, match="No photos left"):
        lonely = tmp_path / "lonely"
        for person in ("asha", "bilal"):
            for seed in range(2):
                put(lonely / person, person, seed)
        run(lonely)
    with pytest.raises(ValueError, match="two people"):
        single = tmp_path / "single"
        for seed in range(5):
            put(single / "asha", "asha", seed)
        run(single)


def test_the_command_saves_counts_and_no_names(dataset, settings, tmp_path, monkeypatch,
                                               capsys):
    monkeypatch.setattr(cli.factory, "make_detector", lambda s: FakeDetector())
    monkeypatch.setattr(cli.factory, "make_embedder", lambda s, b: FakeEmbedder())
    monkeypatch.setenv("SA_MATCH_THRESHOLD", "0.8")
    out = tmp_path / "report.json"
    assert cli.main(["evaluate", "--data", str(dataset), "--enroll", "3",
                     "--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "stranger given a name" in printed and "say little" in printed
    saved = out.read_text()
    assert json.loads(saved)["all"]["wrong_name"]["errors"] == 1
    for name in ("p-asha", "p-bilal", "p-chen", str(dataset)):
        assert name not in saved and name not in printed
