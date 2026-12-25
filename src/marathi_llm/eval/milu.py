"""MILU Marathi multiple-choice evaluation via next-token log-likelihood scoring."""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import Counter

if "TRITON_CACHE_DIR" not in os.environ:
    os.environ["TRITON_CACHE_DIR"] = "/tmp/triton"

import torch
import numpy as np
from datasets import load_dataset

from marathi_llm.eval.stats import bootstrap_ci
from marathi_llm.generate import prepare_prompt, load_model_and_tokenizer
from marathi_llm.progress import get_progress_bar


OPTION_MAP = {
    "option1": "A",
    "option2": "B",
    "option3": "C",
    "option4": "D",
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
}

CHOICE_LETTERS = ["A", "B", "C", "D"]


def format_milu_prompt(item: Dict[str, Any]) -> str:
    """Formats a MILU question into the standardized Marathi MCQ prompt."""
    q = item.get("question", "").strip()
    opt1 = item.get("option1", "").strip()
    opt2 = item.get("option2", "").strip()
    opt3 = item.get("option3", "").strip()
    opt4 = item.get("option4", "").strip()

    return (
        f"खालील प्रश्नाचे अचूक उत्तर निवडा.\n"
        f"प्रश्न: {q}\n"
        f"A. {opt1}\n"
        f"B. {opt2}\n"
        f"C. {opt3}\n"
        f"D. {opt4}\n"
        f"उत्तर:"
    )


def get_choice_token_ids(tokenizer) -> Dict[str, List[int]]:
    """Retrieves token IDs for choice letters A-D, both with and without leading space."""
    token_ids = {}
    for letter in CHOICE_LETTERS:
        id_nospace = tokenizer.encode(letter, add_special_tokens=False)[-1]
        id_space = tokenizer.encode(" " + letter, add_special_tokens=False)[-1]
        token_ids[letter] = list(set([id_nospace, id_space]))
    return token_ids


def load_milu_dataset(dataset_name: str, split: str, language: str = "Marathi"):
    """Loads MILU or MILU-1.5 Marathi split using the dataset's config layout."""
    return load_dataset(dataset_name, language, split=split)


def evaluate_milu(
    model,
    tokenizer,
    dataset_name: str = "ai4bharat/MILU",
    split: str = "validation",
    batch_size: int = 2,
    prompt_format: str = "chat",
    checkpoint_path: Optional[str] = None,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Evaluates a model on MILU Marathi split using next-token logits over A-D."""
    print(f"Loading {dataset_name} (Marathi, split={split})...")
    ds = load_milu_dataset(dataset_name, split=split)
    print(f"Total questions in {split}: {len(ds)}")

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    choice_token_ids = get_choice_token_ids(tokenizer)
    print(f"Option token IDs: {choice_token_ids}")

    records = []
    correct_list = []
    predicted_letters = []
    letter_masses = []
    truncated_count = 0

    # Load existing checkpoint if resuming
    if checkpoint_path and Path(checkpoint_path).exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        records.append(r)
                        correct_list.append(1.0 if r.get("correct") else 0.0)
                        predicted_letters.append(r.get("predicted", "A"))
                        letter_masses.append(r.get("option_letters_prob_mass", 0.0))
        except Exception as e:
            print(f"Warning: could not read partial checkpoint {checkpoint_path}: {e}")

    model.eval()

    # Process in batches
    n_items = len(ds)
    start_offset = len(records)
    pbar = get_progress_bar(
        total=n_items,
        desc="Evaluating MILU",
        unit="item",
        mininterval=2.0,
    )
    if start_offset > 0:
        pbar.update(start_offset)

    for start_idx in range(start_offset, n_items, batch_size):
        batch_slice = [ds[i] for i in range(start_idx, min(start_idx + batch_size, n_items))]
        prompts = []

        for item in batch_slice:
            raw_prompt = format_milu_prompt(item)
            prompt_text = prepare_prompt(raw_prompt, tokenizer, prompt_format=prompt_format)
            prompts.append(prompt_text)

        uses_template = (prompt_format == "chat") and bool(getattr(tokenizer, "chat_template", None))
        add_special = not uses_template
        for p in prompts:
            if len(tokenizer.encode(p, add_special_tokens=add_special)) > 1024:
                truncated_count += 1

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=add_special,
        ).to(device)

        with torch.no_grad():
            # Memory optimization: logits_to_keep=1 projects only the final token through lm_head
            try:
                outputs = model(**inputs, logits_to_keep=1)
                final_logits = outputs.logits[:, -1, :]
            except TypeError:
                outputs = model(**inputs)
                final_logits = outputs.logits[:, -1, :]

        probs = torch.softmax(final_logits, dim=-1)

        for i, item in enumerate(batch_slice):
            sample_logits = final_logits[i]
            sample_probs = probs[i]
            letter_scores = {}
            for letter in CHOICE_LETTERS:
                tids = choice_token_ids[letter]
                letter_scores[letter] = float(max(sample_logits[tid].item() for tid in tids))

            predicted = max(CHOICE_LETTERS, key=lambda c: letter_scores[c])
            target_raw = str(item.get("target", "")).strip()
            target = OPTION_MAP.get(target_raw, target_raw.upper())
            is_correct = bool(predicted == target)

            # Sum of probabilities across option letters (summing all token IDs per letter)
            option_mass = float(sum(sum(sample_probs[tid].item() for tid in choice_token_ids[l]) for l in CHOICE_LETTERS))
            letter_masses.append(option_mass)

            correct_list.append(1.0 if is_correct else 0.0)
            predicted_letters.append(predicted)

            records.append({
                "idx": start_idx + i,
                "domain": item.get("domain", "Unknown"),
                "subject": item.get("subject", "Unknown"),
                "target": target,
                "predicted": predicted,
                "correct": is_correct,
                "scores": letter_scores,
                "option_letters_prob_mass": option_mass,
            })

            if checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(records[-1], ensure_ascii=False) + "\n")

        pbar.update(len(batch_slice))
        current_acc = sum(correct_list) / len(correct_list) if correct_list else 0.0
        current_mass = sum(letter_masses) / len(letter_masses) if letter_masses else 0.0
        pbar.set_postfix({"acc": f"{current_acc:.1%}", "opt_mass": f"{current_mass:.2f}"})

    pbar.close()

    if checkpoint_path and Path(checkpoint_path).exists():
        try:
            Path(checkpoint_path).unlink()
        except Exception:
            pass

    if truncated_count > 0:
        print(f"Warning: {truncated_count} MILU prompts were left-truncated at max_length=1024.")

    # Calculate statistics
    overall_ci = bootstrap_ci(correct_list)
    total = len(correct_list)
    accuracy = float(np.mean(correct_list) * 100.0)

    # Letter distribution
    letter_counts = Counter(predicted_letters)
    letter_dist = {
        letter: float((letter_counts.get(letter, 0) / total) * 100.0)
        for letter in CHOICE_LETTERS
    }

    # Domain breakdown (8 domains)
    domain_results = {}
    domains = set(r["domain"] for r in records)
    for dom in sorted(domains):
        dom_records = [r for r in records if r["domain"] == dom]
        dom_correct = [1.0 if r["correct"] else 0.0 for r in dom_records]
        dom_ci = bootstrap_ci(dom_correct)
        domain_results[dom] = {
            "n": len(dom_records),
            "accuracy": float(np.mean(dom_correct) * 100.0),
            "ci_95": [float(dom_ci["ci_low"] * 100.0), float(dom_ci["ci_high"] * 100.0)],
        }

    # Subject breakdown (41 subjects in MILU / MILU-1.5)
    subject_results = {}
    subjects = set(r["subject"] for r in records)
    for subj in sorted(subjects):
        subj_records = [r for r in records if r["subject"] == subj]
        subj_correct = [1.0 if r["correct"] else 0.0 for r in subj_records]
        subj_ci = bootstrap_ci(subj_correct)
        subject_results[subj] = {
            "n": len(subj_records),
            "domain": subj_records[0].get("domain", "Unknown") if subj_records else "Unknown",
            "accuracy": float(np.mean(subj_correct) * 100.0),
            "ci_95": [float(subj_ci["ci_low"] * 100.0), float(subj_ci["ci_high"] * 100.0)],
        }

    summary = {
        "dataset": dataset_name,
        "split": split,
        "n_samples": total,
        "n_domains": len(domain_results),
        "n_subjects": len(subject_results),
        "accuracy": accuracy,
        "ci_95": [float(overall_ci["ci_low"] * 100.0), float(overall_ci["ci_high"] * 100.0)],
        "chance_level": 25.0,
        "mean_option_letters_prob_mass": float(np.mean(letter_masses)),
        "predicted_letter_distribution": letter_dist,
        "domain_accuracy": domain_results,
        "subject_accuracy": subject_results,
    }

    return {"summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Marathi model on MILU / MILU-1.5 MCQ")
    parser.add_argument("--model", default="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit", help="Base model ID or path")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path")
    parser.add_argument(
        "--dataset",
        default="ai4bharat/MILU",
        help="HF dataset ID ('ai4bharat/MILU' for dev screening or 'ai4bharat/MILU-1.5' for final held-out testing)",
    )
    parser.add_argument("--split", default="validation", choices=["validation", "test"], help="MILU split")
    parser.add_argument("--batch-size", type=int, default=4, help="Inference batch size")
    parser.add_argument("--prompt-format", default="chat", choices=["chat", "alpaca_v0", "raw", "plain"])
    parser.add_argument("--output-dir", default="results/milu", help="Directory to save results")
    args = parser.parse_args()

    model, tokenizer, prequantized = load_model_and_tokenizer(args.model, args.adapter)

    results = evaluate_milu(
        model=model,
        tokenizer=tokenizer,
        dataset_name=args.dataset,
        split=args.split,
        batch_size=args.batch_size,
        prompt_format=args.prompt_format,
    )

    summary = results["summary"]
    print("\n--- MILU Evaluation Summary ---")
    print(f"Dataset: {summary['dataset']} | Split: {summary['split']} (n={summary['n_samples']}, {summary['n_domains']} domains / {summary['n_subjects']} subjects)")
    print(f"Overall Accuracy: {summary['accuracy']:.2f}% (95% CI: [{summary['ci_95'][0]:.2f}%, {summary['ci_95'][1]:.2f}%])")
    print(f"Chance level: {summary['chance_level']:.1f}%")
    print(f"Letter Distribution: {summary['predicted_letter_distribution']}")
    print("\nDomain Accuracy:")
    for dom, dinfo in summary["domain_accuracy"].items():
        print(f"  {dom} (n={dinfo['n']}): {dinfo['accuracy']:.2f}% (95% CI: [{dinfo['ci_95'][0]:.2f}%, {dinfo['ci_95'][1]:.2f}%])")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "milu_1p5" if "1.5" in args.dataset else "milu"
    summary_path = out_dir / f"{prefix}_{args.split}_summary.json"
    records_path = out_dir / f"{prefix}_{args.split}_records.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(records_path, "w", encoding="utf-8") as f:
        json.dump(results["records"], f, indent=2, ensure_ascii=False)

    print(f"\nSaved summary to: {summary_path}")
    print(f"Saved records to: {records_path}")


if __name__ == "__main__":
    main()
