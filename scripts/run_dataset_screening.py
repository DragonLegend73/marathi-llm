"""Runs Dataset Screening (IndicAlign, SandLogic, Aya-mr, 50/50 SandLogic+Alpaca) on Qwen2.5-1.5B at max_seq_len=768.

Each run trains 1 epoch on the cleaned, deduplicated, decontaminated source at cap=768,
then evaluates on:
  - MILU Marathi dev (n=810)
  - Flores-IN dev (en->mr and mr->en) with --flores-limit 200 (screening policy)
  - Held-out Marathi BPC (n=997)
  - Automatic fluency and script purity metrics

Finalists and the control use the full 997 Flores set; screening uses --flores-limit 200.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import yaml


DATASET_SCREENING_RUNS = [
    {
        "id": "qwen25_1p5b_indicalign_768",
        "key": "indicalign",
        "name": "IndicAlign-Marathi (12,000 examples)",
        "data": "data/processed/indicalign_12k.jsonl",
    },
    {
        "id": "qwen25_1p5b_sandlogic_768",
        "key": "sandlogic",
        "name": "SandLogic-Marathi (12,000 examples)",
        "data": "data/processed/sandlogic_12k.jsonl",
    },
    {
        "id": "qwen25_1p5b_aya_768",
        "key": "aya_mr",
        "name": "Aya-Marathi (1,203 examples, all available)",
        "data": "data/processed/aya_mr_12k.jsonl",
    },
    {
        "id": "qwen25_1p5b_mix_sandlogic_alpaca_768",
        "key": "mix_sandlogic_alpaca",
        "name": "50% SandLogic + 50% Alpaca-mr (12,000 examples)",
        "data": "data/processed/mix_sandlogic_alpaca_12k.jsonl",
    },
]


def run_cmd(desc: str, cmd: list[str]) -> None:
    print(f"\n{'='*70}", flush=True)
    print(f"[Dataset Screening] {desc}", flush=True)
    print(f"CMD: {' '.join(cmd)}", flush=True)
    print(f"{'='*70}\n", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    t0 = time.time()
    proc = subprocess.run(cmd, env=env)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({desc}) rc={proc.returncode} after {elapsed:.1f}s")
    print(f"\n<<< [DONE] {desc} in {elapsed/60.0:.1f} min\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run Dataset Screening across candidate corpora")
    parser.add_argument(
        "--dataset",
        choices=["all", "indicalign", "sandlogic", "aya_mr", "mix_sandlogic_alpaca"],
        default="all",
        help="Which dataset to run (default: all)",
    )
    parser.add_argument(
        "--flores-limit",
        type=int,
        default=200,
        help="Flores sentence limit for screening (default: 200)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and run evaluation only",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from latest checkpoint in run directory",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Force retraining even if adapter already exists",
    )
    parser.add_argument(
        "--force-eval",
        action="store_true",
        help="Force re-evaluation even if metrics.json already exists",
    )
    args = parser.parse_args()

    py = sys.executable

    runs = DATASET_SCREENING_RUNS
    if args.dataset != "all":
        runs = [r for r in DATASET_SCREENING_RUNS if r["key"] == args.dataset]

    print(f"Executing Dataset Screening for: {[r['id'] for r in runs]}")
    t_total = time.time()

    for r in runs:
        run_id = r["id"]
        data_path = r["data"]
        adapter_path = f"results/runs/{run_id}/adapter"
        metrics_path = f"results/runs/{run_id}/metrics.json"

        # 1. Train
        if not args.eval_only:
            if (Path(adapter_path) / "adapter_model.safetensors").exists() and not args.force_train:
                print(f"\n[Dataset Screening] Adapter already exists at {adapter_path}; skipping training (pass --force-train to retrain).", flush=True)
            else:
                train_cmd = [
                    py, "-m", "marathi_llm.train",
                    "--config", "configs/models/qwen25_1p5b.yaml",
                    "--data", data_path,
                    "--run-id", run_id,
                ]
                if args.resume:
                    train_cmd.append("--resume")
                run_cmd(f"Train {r['name']}", train_cmd)

        # 2. Evaluate with --flores-limit
        if Path(metrics_path).exists() and not args.force_eval:
            print(f"\n[Dataset Screening] Metrics already exist at {metrics_path}; skipping evaluation (pass --force-eval to re-evaluate).", flush=True)
        else:
            with open("configs/models/qwen25_1p5b.yaml", "r", encoding="utf-8") as cf:
                model_cfg = yaml.safe_load(cf)
            hf_id = model_cfg["hf_id"]
            preq_flag = "--prequantized" if model_cfg.get("prequantized", True) else "--no-prequantized"
            eval_cmd = [
                py, "-m", "marathi_llm.eval.runner",
                "--model", hf_id,
                preq_flag,
                "--run-id", run_id,
                "--prompt-format", "chat",
                "--skip-ifeval",
                "--batch-size", "4",
                "--flores-limit", str(args.flores_limit),
                "--adapter", adapter_path,
            ]
            if args.force_eval:
                eval_cmd.append("--force")
            run_cmd(f"Evaluate {r['name']} (flores_limit={args.flores_limit})", eval_cmd)

    total_min = (time.time() - t_total) / 60.0
    print(f"\n{'='*70}")
    print(f"[Dataset Screening Complete] All datasets finished in {total_min:.1f} min")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
