import json
import pytest
from finetune_lab.core import (
    prepare_rows, split_rows, assert_split_isolation, user_prompt, training_example,
    exact_match, token_f1, rouge_l_f1, evaluate_pairs, bootstrap_delta, write_jsonl,
    read_jsonl, group_id, normalize, hash_file)


def raw_rows(n=60):
    return [{"instruction": f"Question {i}", "context": str(i),
             "response": f"Answer {i}", "category": f"cat{i%3}"} for i in range(n)]


def test_data_cleanup_counts():
    rows, stats = prepare_rows(raw_rows(4) + raw_rows(1) + [{"instruction": "", "response": "ok"}])
    assert len(rows) == 4
    assert stats["duplicate_input"] == 1
    assert stats["missing_content"] == 1


def test_input_group_normalization():
    assert group_id(" Hi  ", "A") == group_id("hi", "a")


def test_stable_split():
    rows, _ = prepare_rows(raw_rows())
    assert split_rows(rows, seed=21) == split_rows(rows, seed=21)


def test_seed_changes_split():
    rows, _ = prepare_rows(raw_rows())
    assert [r["id"] for r in split_rows(rows, seed=11)["train"]] != [r["id"] for r in split_rows(rows, seed=12)["train"]]


def test_split_no_leakage():
    rows, _ = prepare_rows(raw_rows())
    parts = split_rows(rows)
    assert sum(map(len, parts.values())) == len(rows)
    assert_split_isolation(parts)


def test_explicit_leak_is_rejected():
    rows, _ = prepare_rows(raw_rows(2))
    with pytest.raises(ValueError, match="Input leak"):
        assert_split_isolation({"train": [rows[0]], "val": [rows[0]], "test": [rows[1]]})


@pytest.mark.parametrize("training,val", [(0.9, 0.2), (0, 0.1), (0.8, 0)])
def test_bad_split_ratios(training, val):
    with pytest.raises(ValueError):
        split_rows([], train_fraction=training, val_fraction=val)


def test_prompt_context():
    assert "Context:" in user_prompt({"instruction": "Summarize", "context": "hello"})
    assert "Context:" not in user_prompt({"instruction": "Summarize", "context": ""})


def test_training_completion_structure():
    row = {"instruction": "A", "context": "B", "response": "C"}
    item = training_example(row)
    assert item["prompt"][-1]["role"] == "user"
    assert item["completion"][0]["content"] == "C"


@pytest.mark.parametrize("pred,gold,expected", [("Hi", " hi  ", 1), ("cat", "dog", 0), ("", "", 1)])
def test_exact_match(pred, gold, expected):
    assert exact_match(pred, gold) == expected


@pytest.mark.parametrize("pred,gold,expected", [("a b", "a c", 0.5), ("", "", 1), ("x", "y", 0), ("a b", "a b", 1)])
def test_token_f1(pred, gold, expected):
    assert token_f1(pred, gold) == expected


@pytest.mark.parametrize("pred,gold,expected", [("a b", "a c", 0.5), ("", "", 1), ("a b", "a b", 1)])
def test_rouge(pred, gold, expected):
    assert rouge_l_f1(pred, gold) == expected


def test_rouge_preserves_order():
    assert rouge_l_f1("a b c", "c b a") < 1


def test_evaluation_rows():
    rows = [{"prediction": "yes", "reference": "yes", "category": "cat"},
            {"prediction": "no", "reference": "yes", "category": "cat"}]
    metrics = evaluate_pairs(rows)
    assert metrics["sample_count"] == 2
    assert metrics["overall"]["exact_match"] == 0.5
    assert "scores" in rows[0]


def test_empty_evaluation_fails():
    with pytest.raises(ValueError, match="No prediction"):
        evaluate_pairs([])


def test_bootstrap_same_ids():
    base = [{"id": "1", "scores": {"token_f1": 0.3}}, {"id": "2", "scores": {"token_f1": 0.1}}]
    tune = [{"id": "1", "scores": {"token_f1": 0.8}}, {"id": "2", "scores": {"token_f1": 0.6}}]
    result = bootstrap_delta(base, tune, n_boot=50)
    assert result["mean_delta"] == pytest.approx(0.5)
    assert result["bootstrap_ci95"][0] == pytest.approx(0.5)


def test_bootstrap_mismatch_rejected():
    with pytest.raises(ValueError):
        bootstrap_delta([{"id": "a", "scores": {"token_f1": 1}}],
                        [{"id": "b", "scores": {"token_f1": 1}}])


def test_io_roundtrip(tmp_path):
    output = tmp_path / "rows.jsonl"
    write_jsonl(output, [{"abc": "český"}, {"abc": "hi"}])
    assert list(read_jsonl(output)) == [{"abc": "český"}, {"abc": "hi"}]
    assert len(hash_file(output)) == 64


def test_io_invalid_json(tmp_path):
    p = tmp_path / "invalid.jsonl"
    p.write_text("broken\n")
    with pytest.raises(ValueError, match="Invalid JSONL"):
        list(read_jsonl(p))


def test_no_duplicates_across_splits_after_cleaning():
    rows, _ = prepare_rows(raw_rows(120) + raw_rows(5))
    parts = split_rows(rows)
    assert len({r["group_id"] for block in parts.values() for r in block}) == 120


def test_case_insensitive_deduplication():
    rows, _ = prepare_rows([{"instruction": "Hello", "response": "world"},
                            {"instruction": " hello ", "response": "WORLD"}])
    assert len(rows) == 1


def test_deterministic_normalization():
    assert normalize("  Mixed  Case\n Text ") == "mixed case text"
