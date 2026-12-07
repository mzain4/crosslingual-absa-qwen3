"""The exact-tuple micro metric, including the evaluator behaviours it inherits."""

from __future__ import annotations

import json

import pytest

from clabsa.cli import build_parser, main

from clabsa.scoring import (
    compute_f1_scores,
    extract_spans_extraction,
    mean_f1,
    score_strings,
    to_percentage,
)


# --- parser ----------------------------------------------------------------

def test_parses_triplets():
    parsed = extract_spans_extraction(
        "tasd", "(a, cat, positive); (b, cat, negative)"
    )
    assert parsed == [("a", "cat", "positive"), ("b", "cat", "negative")]


def test_parses_pairs():
    parsed = extract_spans_extraction("uabsa", "(a, positive)")
    assert parsed == [("a", "positive")]


def test_empty_prediction_matches_reported_convention():
    assert extract_spans_extraction("tasd", "") == []
    assert extract_spans_extraction("uabsa", "") == [("", "")]
    assert extract_spans_extraction("uabsa", "none") == []
    assert extract_spans_extraction("tasd", "None") == [("", "", "")]


def test_released_empty_tasd_remains_available_for_sensitivity():
    assert extract_spans_extraction("tasd", "", correct_empty_tasd=False) == [("", "", "")]


def test_blank_tasd_gold_and_prediction_both_contain_zero_tuples():
    assert score_strings([""], [""], "tasd")["f1"] == 0.0
    assert score_strings(["(a, c, positive)"], [""], "tasd")["recall"] == 0.0


def test_tasd_empty_rule_intercepts_only_blank_strings():
    assert extract_spans_extraction(
        "tasd", "", correct_empty_tasd=True
    ) == []
    assert extract_spans_extraction(
        "tasd", "None", correct_empty_tasd=True
    ) == [("", "", "")]


def test_wrong_field_count_matches_released_evaluator():
    assert extract_spans_extraction(
        "tasd", "(a, b, positive, extra)"
    ) == [("", "", "")]


def test_malformed_chunk_becomes_an_empty_tuple():
    assert extract_spans_extraction("tasd", "(a, b)") == [("", "", "")]


# --- metric ----------------------------------------------------------------

def test_perfect_match_scores_one():
    gold = [[("a", "c", "positive")]]
    assert compute_f1_scores(gold, gold)["f1"] == 1.0


def test_partial_match():
    predicted = [[("a", "c", "positive"), ("x", "c", "negative")]]
    gold = [[("a", "c", "positive"), ("b", "c", "negative")]]
    scores = compute_f1_scores(predicted, gold)
    assert scores["precision"] == 0.5
    assert scores["recall"] == 0.5
    assert scores["f1"] == 0.5


def test_missing_prediction_lowers_recall_not_precision():
    scores = compute_f1_scores([[]], [[("a", "c", "positive")]])
    assert scores == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_exact_matching_is_case_sensitive():
    """No normalisation is applied, by design."""
    scores = compute_f1_scores([[("a", "c", "Positive")]],
                               [[("a", "c", "positive")]])
    assert scores["f1"] == 0.0


def test_historical_protocol_a_credits_each_matching_prediction():
    scores = compute_f1_scores(
        [[("a", "c", "positive"), ("a", "c", "positive")]],
        [[("a", "c", "positive")]],
        protocol="A",
    )
    assert scores["precision"] == 1.0
    assert scores["recall"] == 2.0


def test_default_caps_matches_by_multiplicity_within_each_review():
    target = ("a", "positive")
    predicted = [[target] * 3, [target]]
    gold = [[target] * 2, []]
    assert compute_f1_scores(predicted, gold) == {
        "precision": 0.5, "recall": 1.0, "f1": 2 / 3,
    }
    assert compute_f1_scores([[], [target]], [[target], []])["f1"] == 0.0


def test_default_preserves_parsed_sentinel_credit():
    assert score_strings(["(x, y)"], ["(a, b, c, d)"], "tasd")["f1"] == 1.0


@pytest.mark.parametrize(("options", "protocol", "recall", "f1"), [
    ([], "B", "100.00", "66.67"),
    (["--protocol", "A"], "A", "200.00", "133.33"),
])
def test_evaluate_reports_selected_protocol(tmp_path, capsys, options, protocol, recall, f1):
    shard = tmp_path / "food" / "en" / "uabsa.jsonl"
    shard.parent.mkdir(parents=True)
    shard.write_text(json.dumps({
        "prediction": "(a, positive); (a, positive)", "gold": "(a, positive)",
    }) + "\n", encoding="utf-8")
    assert main(["evaluate", "--predictions", str(tmp_path), *options]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"Protocol {protocol}"
    assert next(line for line in lines if line.startswith("food")).split()[-2:] == [recall, f1]


@pytest.mark.parametrize("command", [
    ["run", "--strategy", "zero-shot", "--out", "runs/zs"],
    ["experiment"],
    ["historical-transfer", "--adapter-dir", "adapters", "--out", "runs/transfer"],
    ["verify-recorded"],
])
def test_cli_scoring_default(command):
    parser = build_parser()
    assert parser.parse_args(command).protocol == "B"
    assert parser.parse_args(command + ["--protocol", "A"]).protocol == "A"


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        compute_f1_scores([[("a", "c", "positive")]], [])


def test_string_scoring_matches_tuple_scoring():
    predicted = ["(a, c, positive)"]
    gold = ["(a, c, positive); (b, c, negative)"]
    from_strings = score_strings(predicted, gold, "tasd")
    from_tuples = compute_f1_scores([[("a", "c", "positive")]],
                                    [[("a", "c", "positive"),
                                      ("b", "c", "negative")]])
    assert from_strings == from_tuples


def test_to_percentage_scales_by_one_hundred():
    scaled = to_percentage({"precision": 0.5, "recall": 0.25, "f1": 0.4})
    assert scaled == {"precision": 50.0, "recall": 25.0, "f1": 40.0}


def test_mean_f1_is_unweighted():
    groups = [{"f1": 100.0}, {"f1": 0.0}, {"f1": 0.0}]
    assert mean_f1(groups) == pytest.approx(33.3333, abs=1e-3)


def test_mean_f1_rejects_empty_input():
    with pytest.raises(ValueError):
        mean_f1([])
