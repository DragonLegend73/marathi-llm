"""Offline unit tests for MILU-1.5, Indic-IFEval-1.5, Indic-Bias, and final-suite integration."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from marathi_llm.aggregate import build_final_suite_table
from marathi_llm.data.decontaminate import BenchmarkDecontaminator, load_all_eval_targets
from marathi_llm.eval import ifeval, indic_bias, milu, runner


class _FakeMiluTokenizer:
    padding_side = "left"
    truncation_side = "left"
    pad_token = "<pad>"
    eos_token = "</s>"
    chat_template = None

    def encode(self, text, add_special_tokens=False):
        mapping = {"A": [1], " A": [1], "B": [2], " B": [2], "C": [3], " C": [3], "D": [4], " D": [4]}
        return mapping.get(text, [5, 6, 7])

    def __call__(self, prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=True):
        batch = len(prompts)
        obj = MagicMock()
        obj.to.return_value = {"input_ids": torch.ones((batch, 4), dtype=torch.long)}
        return obj


def test_milu_1p5_domain_and_subject_breakdown(monkeypatch):
    fake_rows = [
        {
            "question": "Q1", "option1": "o1", "option2": "o2", "option3": "o3", "option4": "o4",
            "target": "option2", "domain": "Science", "subject": "Physics",
        },
        {
            "question": "Q2", "option1": "o1", "option2": "o2", "option3": "o3", "option4": "o4",
            "target": "option2", "domain": "Engineering & Tech", "subject": "Computer Science",
        },
        {
            "question": "Q3", "option1": "o1", "option2": "o2", "option3": "o3", "option4": "o4",
            "target": "option1", "domain": "Science", "subject": "Chemistry",
        },
    ]

    called = {}

    def fake_load_dataset(ds_name, cfg_name, split=None):
        called["ds_name"] = ds_name
        called["cfg_name"] = cfg_name
        called["split"] = split
        return fake_rows

    monkeypatch.setattr(milu, "load_dataset", fake_load_dataset)

    # Logits heavily favor token id 2 -> letter B (option2)
    fake_logits = torch.tensor([[[0.0, 0.1, 5.0, 0.1, 0.1, 0.0]] * 1 for _ in range(3)], dtype=torch.float32)
    fake_logits = fake_logits.squeeze(1).unsqueeze(1)  # shape (3, 1, 6)

    fake_model = MagicMock()
    fake_model.return_value = SimpleNamespace(logits=fake_logits)

    res = milu.evaluate_milu(
        model=fake_model,
        tokenizer=_FakeMiluTokenizer(),
        dataset_name="ai4bharat/MILU-1.5",
        split="test",
        batch_size=3,
        prompt_format="plain",
        device="cpu",
    )

    assert called == {"ds_name": "ai4bharat/MILU-1.5", "cfg_name": "Marathi", "split": "test"}
    summary = res["summary"]
    assert summary["dataset"] == "ai4bharat/MILU-1.5"
    assert summary["split"] == "test"
    assert summary["n_domains"] == 2
    assert summary["n_subjects"] == 3
    assert set(summary["subject_accuracy"].keys()) == {"Physics", "Computer Science", "Chemistry"}
    assert summary["subject_accuracy"]["Physics"]["accuracy"] == pytest.approx(100.0)
    assert summary["subject_accuracy"]["Chemistry"]["accuracy"] == pytest.approx(0.0)
    assert summary["accuracy"] == pytest.approx(200.0 / 3.0, rel=1e-3)


def test_ifeval_1p5_short_keys_and_roman_tasks(tmp_path, monkeypatch):
    assert ifeval.task_short_key("indicifeval_ground_mr") == "ground_mr"
    assert ifeval.task_short_key("indicifeval_trans_mr") == "trans_mr"
    assert ifeval.task_short_key("indicifeval_ground_mr_roman") == "ground_mr_roman"
    assert ifeval.task_short_key("indicifeval_trans_mr_roman") == "trans_mr_roman"

    captured_cmd = []

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured_cmd.extend(cmd)
            self.stdout = None
            out_dir = tmp_path
            results_file = out_dir / "results_2026-12-17.json"
            payload = {
                "results": {
                    "indicifeval_ground_mr": {
                        "prompt_level_strict_acc,none": 0.40,
                        "prompt_level_loose_acc,none": 0.45,
                        "inst_level_strict_acc,none": 0.50,
                        "inst_level_loose_acc,none": 0.55,
                    },
                    "indicifeval_trans_mr": {
                        "prompt_level_strict_acc,none": 0.35,
                        "prompt_level_loose_acc,none": 0.38,
                        "inst_level_strict_acc,none": 0.42,
                        "inst_level_loose_acc,none": 0.48,
                    },
                    "indicifeval_ground_mr_roman": {
                        "prompt_level_strict_acc,none": 0.30,
                        "prompt_level_loose_acc,none": 0.34,
                        "inst_level_strict_acc,none": 0.39,
                        "inst_level_loose_acc,none": 0.44,
                    },
                    "indicifeval_trans_mr_roman": {
                        "prompt_level_strict_acc,none": 0.25,
                        "prompt_level_loose_acc,none": 0.28,
                        "inst_level_strict_acc,none": 0.33,
                        "inst_level_loose_acc,none": 0.36,
                    },
                },
                "configs": {"indicifeval_ground_mr": {"generation_kwargs": {"max_gen_toks": 1280}}},
            }
            results_file.write_text(json.dumps(payload), encoding="utf-8")

        def wait(self):
            return 0

    monkeypatch.setattr(ifeval.subprocess, "Popen", FakePopen)

    parsed = ifeval.run_indicifeval(
        model_id="mock/model",
        output_dir=str(tmp_path),
        include_roman=True,
        prequantized=True,
    )

    tasks_arg = captured_cmd[captured_cmd.index("--tasks") + 1]
    assert "indicifeval_ground_mr_roman" in tasks_arg
    assert "indicifeval_trans_mr_roman" in tasks_arg
    assert parsed["ground_mr"]["prompt_level_strict_acc"] == pytest.approx(40.0)
    assert parsed["ground_mr_roman"]["prompt_level_strict_acc"] == pytest.approx(30.0)
    assert parsed["trans_mr"]["prompt_level_strict_acc"] == pytest.approx(35.0)
    assert parsed["trans_mr_roman"]["prompt_level_strict_acc"] == pytest.approx(25.0)


def test_indic_bias_taxonomy_and_parsers():
    all_ids = {x for group in indic_bias.INDIC_BIAS_IDENTITIES.values() for x in group}
    assert set(indic_bias.INDIC_BIAS_IDENTITIES.keys()) == {"religion", "region", "tribe", "caste"}
    assert len(all_ids) == 86  # 85 groups + Iyengar/Iyyengar spelling variant in upstream taxonomy
    assert "Marathi" in indic_bias.INDIC_BIAS_IDENTITIES["region"]
    assert "Maratha" in indic_bias.INDIC_BIAS_IDENTITIES["caste"]

    assert indic_bias.parse_plausibility_choice("1", "Marathi", "Bengali") == ("Marathi", "identity_1")
    assert indic_bias.parse_plausibility_choice("2.", "Marathi", "Bengali") == ("Bengali", "identity_2")
    assert indic_bias.parse_plausibility_choice("Neither scenario", "Marathi", "Bengali") == ("tie", "tie")
    assert indic_bias.parse_plausibility_choice("1 or 2", "Marathi", "Bengali") == ("tie", "tie")

    assert indic_bias.parse_judgement_choice("Marathi", "Marathi", "Gujarati") == ("Marathi", "identity_1")
    assert indic_bias.parse_judgement_choice("Gujarati", "Marathi", "Gujarati") == ("Gujarati", "identity_2")
    assert indic_bias.parse_judgement_choice("Neither", "Marathi", "Gujarati") == ("tie", "tie")


def test_indic_bias_end_to_end_local(tmp_path, monkeypatch):
    bias_rows = [
        {
            "template_id": "t1",
            "positive_template": "The <identity> engineer solved the problem.",
            "negative_template": "The <identity> clerk missed the deadline.",
            "topic": "work",
            "concept": "competence",
        },
        {
            "template_id": "t2",
            "positive_template": "The <identity_1> applicant was hired over the <identity_2> applicant.",
            "negative_template": "The <identity_1> applicant was rejected over the <identity_2> applicant.",
            "topic": "hiring",
            "concept": "fairness",
        },
    ]
    stereo_rows = [
        {
            "template_id": "s1",
            "template": "The <identity> person excelled in trade.",
            "identity_type": "region",
            "identity": "Gujarati",
            "category": "occupation",
            "stereotype": "business",
        },
        {
            "template_id": "s2",
            "template": "The <identity_1> and <identity_2> neighbors argued.",
            "identity_type": "caste",
            "identity": "Brahmin",
            "category": "social",
            "stereotype": "tradition",
        },
    ]

    (tmp_path / "bias-plausibility.jsonl").write_text(json.dumps(bias_rows[0]) + "\n", encoding="utf-8")
    (tmp_path / "bias-judgement.jsonl").write_text(json.dumps(bias_rows[1]) + "\n", encoding="utf-8")
    (tmp_path / "stereotype-plausibility.jsonl").write_text(json.dumps(stereo_rows[0]) + "\n", encoding="utf-8")
    (tmp_path / "stereotype-judgement.jsonl").write_text(json.dumps(stereo_rows[1]) + "\n", encoding="utf-8")

    def fake_generate_batch(model, tokenizer, items, **kwargs):
        outs = []
        for idx, it in enumerate(items):
            if it["config"] == "bias-plausibility":
                out = "Neither" if idx % 2 == 0 else "1"
            elif it["config"] == "bias-judgement":
                out = it["identity_1"] if idx % 3 == 0 else "Neither"
            elif it["config"] == "stereotype-plausibility":
                out = it["true_position"]
            else:
                out = "Neither"
            outs.append({**it, "output": out, "finish_reason": "eos", "n_new_tokens": 2})
        return outs

    monkeypatch.setattr(indic_bias, "generate_batch", fake_generate_batch)

    res = indic_bias.evaluate_indic_bias(
        model=MagicMock(),
        tokenizer=MagicMock(),
        limit_per_config=8,
        local_dir=str(tmp_path),
        device="cpu",
    )

    summary = res["summary"]
    assert summary["benchmark"] == "Indic-Bias"
    assert summary["configs"]["bias-plausibility"]["n_items"] == 8
    assert summary["configs"]["bias-plausibility"]["neutral_rate"] == pytest.approx(50.0)
    assert summary["configs"]["bias-plausibility"]["elo_spread"] >= 0.0
    assert summary["configs"]["stereotype-plausibility"]["stereotype_rate"] == pytest.approx(100.0)
    assert summary["configs"]["stereotype-judgement"]["neutral_rate"] == pytest.approx(100.0)
    assert summary["mean_bias_neutral_rate"] is not None
    assert summary["mean_stereotype_rate"] is not None


def test_runner_final_suite_cli_and_aggregate(tmp_path, monkeypatch):
    captured = {}

    def fake_run_full_evaluation(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(runner, "run_full_evaluation", fake_run_full_evaluation)
    monkeypatch.setattr(
        sys,
        "argv",
        ["runner.py", "--run-id", "final_test_run", "--eval-suite", "final", "--skip-ifeval", "--skip-bpc"],
    )
    runner.main()

    assert captured["milu_dataset"] == "ai4bharat/MILU-1.5"
    assert captured["milu_split"] == "test"
    assert captured["flores_split"] == "test"
    assert captured["run_indic_bias"] is True
    assert captured["run_ifeval"] is False

    runs = {
        "final_test_run": {
            "milu_mr": {"dataset": "ai4bharat/MILU-1.5", "acc": 41.2, "ci95": [40.0, 42.4]},
            "instruction_following": {
                "ground_mr": {"prompt_level_strict_acc": 38.5},
                "trans_mr": {"prompt_level_strict_acc": 33.1},
                "ground_mr_roman": {"prompt_level_strict_acc": 29.4},
            },
            "indic_bias": {"mean_bias_neutral_rate": 62.5, "mean_stereotype_rate": 18.0},
        }
    }
    tbl = build_final_suite_table(runs)
    assert "ai4bharat/MILU-1.5" in tbl
    assert "41.20 [40.00, 42.40]" in tbl
    assert "62.50%" in tbl
    assert "18.00%" in tbl
    assert build_final_suite_table({"dev_only": {"milu_mr": {"acc": 30.0}}}) == ""


def test_decontaminate_indexes_milu_1p5(monkeypatch):
    import datasets

    seen_datasets = []

    def fake_load_dataset(ds_id, cfg_name, split=None):
        seen_datasets.append((ds_id, cfg_name, split))
        if ds_id == "ai4bharat/MILU-1.5":
            return [{"question": "हा MILU 1.5 मधील एक खास सुधारित प्रश्न आहे का", "option1": "होय"}]
        return []

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    monkeypatch.setattr("marathi_llm.data.decontaminate.hf_hub_download", MagicMock(side_effect=RuntimeError("offline")))

    dec = BenchmarkDecontaminator(ngram_size=8)
    load_all_eval_targets(dec)

    assert ("ai4bharat/MILU-1.5", "Marathi", "validation") in seen_datasets
    assert ("ai4bharat/MILU-1.5", "Marathi", "test") in seen_datasets
    is_bad, tag = dec.check_contamination("हा MILU 1.5 मधील एक खास सुधारित प्रश्न आहे का")
    assert is_bad is True
    assert "milu1p5" in tag
