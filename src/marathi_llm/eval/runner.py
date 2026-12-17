"""Unified evaluation runner executing benchmark suite and producing metrics.json."""

import os
import gc
import sys
import time
import json
import subprocess
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

if "TRITON_CACHE_DIR" not in os.environ:
    os.environ["TRITON_CACHE_DIR"] = "/tmp/triton"
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import transformers
import peft
import sacrebleu

from marathi_llm.generate import load_model_and_tokenizer, generate_batch
from marathi_llm.eval.milu import evaluate_milu
from marathi_llm.eval.flores import evaluate_flores_direction
from marathi_llm.eval.bpc import compute_bpc, load_marathi_reference_texts, load_bpc_reference_texts
from marathi_llm.eval.ifeval import run_indicifeval
from marathi_llm.eval.auto_metrics import evaluate_generations


def get_git_commit() -> str:
    """Returns current git commit hash."""
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def get_indicifeval_commit() -> str:
    """Returns git commit hash of IndicIFEval submodule/clone."""
    try:
        res = subprocess.run(["git", "-C", "IndicIFEval", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "1bb5f1bc4936cb20b8544e185bfd7cbed8f31464"


def save_metrics_checkpoint(metrics: Dict[str, Any], path: Path):
    """Saves metrics incrementally to disk."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def run_full_evaluation(
    model_id: str,
    adapter_path: Optional[str] = None,
    run_id: str = "eval_run",
    output_dir: str = "results/runs",
    batch_size: int = 2,
    prompt_format: str = "chat",
    prequantized: Optional[bool] = None,
    force: bool = False,
    resume: bool = False,
    run_milu: bool = True,
    run_flores: bool = True,
    run_bpc: bool = True,
    run_ifeval: bool = True,
    milu_dataset: str = "ai4bharat/MILU",
    milu_split: str = "validation",
    ifeval_tasks: str = "indicifeval_ground_mr,indicifeval_trans_mr",
    ifeval_include_path: str = "IndicIFEval/lm-evaluation-harness/custom_configs",
    native_prompts: Optional[str] = None,
    bpc_source: str = "flores",
    ifeval_limit: Optional[int] = None,
    bpc_limit: Optional[int] = None,
    flores_limit: Optional[int] = None,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Runs the unified evaluation suite on RTX 3050 Ti under 4 GB VRAM."""
    run_dir = Path(output_dir) / run_id
    metrics_path = run_dir / "metrics.json"

    metrics = None
    if run_dir.exists() and resume and metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            print(f"Resuming evaluation for run '{run_id}' from {metrics_path}...")
        except Exception as e:
            print(f"Warning: could not load existing metrics from {metrics_path}: {e}")

    if metrics is None:
        if run_dir.exists() and not force:
            if metrics_path.exists():
                raise FileExistsError(f"Run directory '{run_dir}' already exists. Use --force or --resume.")

        run_dir.mkdir(parents=True, exist_ok=True)
        metrics = {
            "run_id": run_id,
            "git_commit": get_git_commit(),
            "indicifeval_commit": get_indicifeval_commit(),
            "model": model_id,
            "adapter": adapter_path or "none",
            "prompt_format": prompt_format,
            "decoding": {
                "strategy": "greedy",
                "temperature": None,
                "repetition_penalty": 1.0,
                "max_new_tokens": 256,
            },
            "environment": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
                "sacrebleu": sacrebleu.__version__,
                "device": device,
                "batch_size": batch_size,
            },
        }
        save_metrics_checkpoint(metrics, metrics_path)

    print(f"\n==========================================")
    print(f"Starting Evaluation for: {run_id}")
    print(f"Model: {model_id} | Adapter: {adapter_path} | Format: {prompt_format}")
    print(f"==========================================\n")

    model, tokenizer, is_preq = load_model_and_tokenizer(
        model_id=model_id,
        adapter_path=adapter_path,
        device=device,
        prequantized=prequantized,
    )

    metrics["quant"] = "prequantized-bnb-4bit" if is_preq else ("4bit" if getattr(model, "is_loaded_in_4bit", False) else "fp16")
    metrics["adapter_loaded"] = isinstance(model, peft.PeftModel) if adapter_path else False

    all_generations = []

    # 1. MILU Marathi
    if run_milu and ("milu_mr" not in metrics or force):
        print(f"\n--- [1/4] Running MILU ({milu_dataset}, Marathi MCQ, {milu_split} split) ---", flush=True)
        t0 = time.time()
        milu_partial = str(run_dir / "milu_partial.jsonl")
        if force and Path(milu_partial).exists():
            Path(milu_partial).unlink()

        milu_res = evaluate_milu(
            model=model,
            tokenizer=tokenizer,
            dataset_name=milu_dataset,
            split=milu_split,
            batch_size=batch_size,
            prompt_format=prompt_format,
            checkpoint_path=milu_partial,
            device=device,
        )
        s = milu_res["summary"]
        metrics["milu_mr"] = {
            "dataset": s.get("dataset", milu_dataset),
            "split": s["split"],
            "acc": s["accuracy"],
            "ci95": s["ci_95"],
            "chance_level": s["chance_level"],
            "mean_option_letters_prob_mass": s.get("mean_option_letters_prob_mass", 0.0),
            "by_domain": {d: v["accuracy"] for d, v in s["domain_accuracy"].items()},
            "pred_letter_dist": s["predicted_letter_distribution"],
            "n": s["n_samples"],
            "shots": 0,
        }
        with open(run_dir / f"milu_{milu_split}_records.json", "w", encoding="utf-8") as f:
            json.dump(milu_res["records"], f, indent=2, ensure_ascii=False)
        save_metrics_checkpoint(metrics, metrics_path)
        print(f"[MILU Completed in {time.time() - t0:.1f}s] Accuracy: {s['accuracy']:.2f}% (95% CI: [{s['ci_95'][0]:.2f}%, {s['ci_95'][1]:.2f}%])", flush=True)
    elif "milu_mr" in metrics:
        print("\n--- [1/4] MILU already completed in checkpoint; skipping ---", flush=True)

    # 2. Flores-IN Translation (en->mr and mr->en dev)
    if run_flores and ("flores" not in metrics or force):
        print("\n--- [2/4] Running Flores-IN (en->mr and mr->en) ---", flush=True)
        t0 = time.time()
        en_mr_partial = str(run_dir / "flores_en_mr_partial.jsonl")
        mr_en_partial = str(run_dir / "flores_mr_en_partial.jsonl")
        if force:
            for p in [en_mr_partial, mr_en_partial]:
                if Path(p).exists():
                    Path(p).unlink()

        flores_en_mr = evaluate_flores_direction(
            model=model,
            tokenizer=tokenizer,
            direction="en_mr",
            split="dev",
            batch_size=batch_size,
            prompt_format=prompt_format,
            limit=flores_limit,
            checkpoint_path=en_mr_partial,
            device=device,
        )
        flores_mr_en = evaluate_flores_direction(
            model=model,
            tokenizer=tokenizer,
            direction="mr_en",
            split="dev",
            batch_size=batch_size,
            prompt_format=prompt_format,
            limit=flores_limit,
            checkpoint_path=mr_en_partial,
            device=device,
        )

        all_generations.extend(flores_en_mr["records"])

        metrics["flores"] = {
            "en_mr_chrfpp": flores_en_mr["summary"]["corpus_chrf_pp"],
            "mr_en_chrfpp": flores_mr_en["summary"]["corpus_chrf_pp"],
            "ci95": {
                "en_mr": flores_en_mr["summary"]["ci_95"],
                "mr_en": flores_mr_en["summary"]["ci_95"],
            },
            "mean_sentence_chrfpp": {
                "en_mr": flores_en_mr["summary"]["mean_sentence_chrf_pp"],
                "mr_en": flores_mr_en["summary"]["mean_sentence_chrf_pp"],
            },
        }

        with open(run_dir / "flores_en_mr_records.json", "w", encoding="utf-8") as f:
            json.dump(flores_en_mr["records"], f, indent=2, ensure_ascii=False)
        with open(run_dir / "flores_mr_en_records.json", "w", encoding="utf-8") as f:
            json.dump(flores_mr_en["records"], f, indent=2, ensure_ascii=False)
        save_metrics_checkpoint(metrics, metrics_path)
        print(f"[Flores-IN Completed in {time.time() - t0:.1f}s] en->mr: {flores_en_mr['summary']['corpus_chrf_pp']:.2f} chrF++, mr->en: {flores_mr_en['summary']['corpus_chrf_pp']:.2f} chrF++", flush=True)
    elif "flores" in metrics:
        print("\n--- [2/4] Flores-IN already completed in checkpoint; loading cached records ---", flush=True)
        if (run_dir / "flores_en_mr_records.json").exists():
            try:
                with open(run_dir / "flores_en_mr_records.json", "r", encoding="utf-8") as f:
                    all_generations.extend(json.load(f))
            except Exception:
                pass

    # 3. Held-out Bits Per Character (BPC)
    if run_bpc and ("heldout_bpc" not in metrics or force):
        print(f"\n--- [3/4] Running Held-out BPC (source={bpc_source}) ---", flush=True)
        t0 = time.time()
        bpc_partial = str(run_dir / "bpc_partial.jsonl")
        if force and Path(bpc_partial).exists():
            Path(bpc_partial).unlink()

        ref_items = load_bpc_reference_texts(source=bpc_source, limit=bpc_limit)
        bpc_res = compute_bpc(model, tokenizer, ref_items, checkpoint_path=bpc_partial, device=device)
        bpc_s = bpc_res["summary"]
        metrics["heldout_bpc"] = {
            "source": bpc_source,
            "bpc": bpc_s["bits_per_character"],
            "flores_mr_dev": bpc_s["bits_per_character"],  # backwards compatibility
            "flores_mr_dev_bpb": bpc_s["bits_per_byte"],
            "perplexity": bpc_s["token_perplexity"],
            "n_sentences": bpc_s["n_sentences"],
            "ci95": bpc_s.get("bpc_sentence_ci95"),
            "corpus_ci95": bpc_s.get("corpus_ci95"),
            "bos_token_id_used": bpc_s.get("bos_token_id_used"),
        }
        bpc_records_filename = "bpc_records.json" if bpc_source == "flores" else f"bpc_{bpc_source}_records.json"
        with open(run_dir / bpc_records_filename, "w", encoding="utf-8") as f:
            json.dump(bpc_res["records"], f, indent=2, ensure_ascii=False)
        save_metrics_checkpoint(metrics, metrics_path)
        print(f"[BPC Completed in {time.time() - t0:.1f}s] BPC: {bpc_s['bits_per_character']:.4f}, BPB: {bpc_s['bits_per_byte']:.4f}, Perplexity: {bpc_s['token_perplexity']:.2f}", flush=True)
    elif "heldout_bpc" in metrics:
        print("\n--- [3/4] BPC already completed in checkpoint; skipping ---", flush=True)

    # 4. Native Prompts Generation Evaluation (Aya held-out native Marathi)
    if native_prompts and Path(native_prompts).exists() and ("native_generation" not in metrics or force):
        print(f"\n--- Running Native Prompts Evaluation ({native_prompts}) ---", flush=True)
        t0 = time.time()
        native_items = []
        with open(native_prompts, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    native_items.append(json.loads(line))

        native_partial = str(run_dir / "native_prompts_partial.jsonl")
        if force and Path(native_partial).exists():
            Path(native_partial).unlink()

        native_gens = generate_batch(
            model=model,
            tokenizer=tokenizer,
            items=native_items,
            batch_size=batch_size,
            prompt_format=prompt_format,
            checkpoint_path=native_partial,
            device=device,
        )
        native_stats = evaluate_generations(native_gens)
        metrics["native_generation"] = {
            "n_prompts": len(native_gens),
            "script_purity": native_stats.get("script_purity", 0.0),
            "lang_id_mr": native_stats.get("lang_id_mr", 0.0),
            "repeat_4gram": native_stats.get("repeat_4gram", 0.0),
            "distinct_4grams_ratio": native_stats.get("distinct_4grams_ratio", 0.0),
            "eos_rate": native_stats.get("eos_rate", 0.0),
            "mean_len_tokens": native_stats.get("mean_len_tokens", 0.0),
            "english_leak_ratio": native_stats.get("english_leak_ratio", 0.0),
            "empty_output_rate": native_stats.get("empty_output_rate", 0.0),
        }
        with open(run_dir / "native_prompts_generations.jsonl", "w", encoding="utf-8") as f:
            for g in native_gens:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        save_metrics_checkpoint(metrics, metrics_path)
        print(f"[Native Prompts Completed in {time.time() - t0:.1f}s] Purity: {native_stats.get('script_purity', 0.0):.1f}%, Rep4: {native_stats.get('repeat_4gram', 0.0):.1f}%, EOS: {native_stats.get('eos_rate', 0.0):.1f}%", flush=True)

    # 5. Automatic Generation Metrics (Translation outputs)
    if all_generations:
        auto_stats = evaluate_generations(all_generations)
        metrics["auto"] = {
            "script_purity": auto_stats.get("script_purity", 0.0),
            "lang_id_mr": auto_stats.get("lang_id_mr", 0.0),
            "repeat_4gram": auto_stats.get("repeat_4gram", 0.0),
            "distinct_4grams_ratio": auto_stats.get("distinct_4grams_ratio", 0.0),
            "eos_rate": auto_stats.get("eos_rate", 0.0),
            "mean_len_tokens": auto_stats.get("mean_len_tokens", 0.0),
            "english_leak_ratio": auto_stats.get("english_leak_ratio", 0.0),
            "empty_output_rate": auto_stats.get("empty_output_rate", 0.0),
        }
        save_metrics_checkpoint(metrics, metrics_path)

    # Save intermediate generations
    with open(run_dir / "generations.jsonl", "w", encoding="utf-8") as f:
        for gen in all_generations:
            f.write(json.dumps(gen, ensure_ascii=False) + "\n")

    # Clean up PyTorch memory completely before running external subprocess lm-eval
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    # 5. IndicIFEval (Harness subprocess)
    if run_ifeval and ("instruction_following" not in metrics or force):
        print("\n--- [4/4] Running IndicIFEval ---", flush=True)
        t0 = time.time()
        try:
            ifeval_out = run_dir / "ifeval"
            is_preq = metrics.get("quant") == "prequantized-bnb-4bit"
            ifeval_res = run_indicifeval(
                model_id=model_id,
                adapter_path=adapter_path,
                output_dir=str(ifeval_out),
                tasks=ifeval_tasks,
                include_path=ifeval_include_path,
                prequantized=is_preq,
                limit=ifeval_limit,
                device=device,
            )
            metrics["instruction_following"] = ifeval_res
            print(f"[IndicIFEval Completed in {time.time() - t0:.1f}s]", flush=True)
        except Exception as e:
            print(f"Warning: IndicIFEval execution failed: {e}", flush=True)
            metrics["instruction_following"] = {"error": str(e)}
        save_metrics_checkpoint(metrics, metrics_path)
    elif "instruction_following" in metrics:
        print("\n--- [4/4] IndicIFEval already completed in checkpoint; skipping ---", flush=True)

    print(f"\n==========================================", flush=True)
    print(f"Finished evaluation! Saved to: {metrics_path}", flush=True)
    print(f"==========================================\n", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Unified evaluation runner")
    parser.add_argument("--model", default="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", default="results/runs")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--prompt-format", default="chat", choices=["chat", "alpaca_v0", "raw", "plain"])
    parser.add_argument("--prequantized", action="store_true", default=None)
    parser.add_argument("--no-prequantized", action="store_false", dest="prequantized")
    parser.add_argument("--force", action="store_true", help="Overwrite existing run_id directory")
    parser.add_argument("--resume", action="store_true", help="Resume run using existing checkpoint without repeating completed benchmarks")
    parser.add_argument("--skip-milu", action="store_true")
    parser.add_argument("--skip-flores", action="store_true")
    parser.add_argument("--skip-bpc", action="store_true")
    parser.add_argument("--skip-ifeval", action="store_true")
    parser.add_argument("--milu-dataset", default="ai4bharat/MILU", help="MILU HF dataset ID (e.g. ai4bharat/MILU or ai4bharat/MILU-1.5)")
    parser.add_argument("--milu-split", default="validation", choices=["validation", "test"], help="MILU split")
    parser.add_argument("--ifeval-tasks", default="indicifeval_ground_mr,indicifeval_trans_mr", help="Comma-separated lm-eval tasks for IndicIFEval")
    parser.add_argument("--ifeval-include-path", default="IndicIFEval/lm-evaluation-harness/custom_configs", help="Path to custom lm-eval task configs")
    parser.add_argument("--native-prompts", default=None, help="Path to native prompts JSONL (e.g. data/eval/native_prompts.jsonl)")
    parser.add_argument("--bpc-source", default="flores", choices=["flores", "aya"], help="Held-out text source for BPC ('flores' or 'aya')")
    parser.add_argument("--ifeval-limit", type=int, default=None)
    parser.add_argument("--bpc-limit", type=int, default=None)
    parser.add_argument("--flores-limit", type=int, default=None)
    args = parser.parse_args()

    run_full_evaluation(
        model_id=args.model,
        adapter_path=args.adapter,
        run_id=args.run_id,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        prompt_format=args.prompt_format,
        prequantized=args.prequantized,
        force=args.force,
        resume=args.resume,
        run_milu=not args.skip_milu,
        run_flores=not args.skip_flores,
        run_bpc=not args.skip_bpc,
        run_ifeval=not args.skip_ifeval,
        milu_dataset=args.milu_dataset,
        milu_split=args.milu_split,
        ifeval_tasks=args.ifeval_tasks,
        ifeval_include_path=args.ifeval_include_path,
        native_prompts=args.native_prompts,
        bpc_source=args.bpc_source,
        ifeval_limit=args.ifeval_limit,
        bpc_limit=args.bpc_limit,
        flores_limit=args.flores_limit,
    )


if __name__ == "__main__":
    main()
