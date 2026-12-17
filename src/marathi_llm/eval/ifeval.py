"""Wrapper for running IndicIFEval (Trans and Ground) instruction-following evaluation via lm-eval."""

import os
import sys
import json
import subprocess
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

if "TRITON_CACHE_DIR" not in os.environ:
    os.environ["TRITON_CACHE_DIR"] = "/tmp/triton"
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"

try:
    from langdetect import DetectorFactory
    DetectorFactory.seed = 42
except ImportError:
    pass


def task_short_key(task_name: str) -> str:
    """Maps a full IndicIFEval task name to a stable short key without collisions."""
    is_roman = "roman" in task_name
    if "trans" in task_name:
        return "trans_mr_roman" if is_roman else "trans_mr"
    if "ground" in task_name:
        return "ground_mr_roman" if is_roman else "ground_mr"
    return task_name


def run_indicifeval(
    model_id: str,
    adapter_path: Optional[str] = None,
    output_dir: str = "results/ifeval",
    tasks: str = "indicifeval_ground_mr,indicifeval_trans_mr",
    include_roman: bool = False,
    include_path: str = "IndicIFEval/lm-evaluation-harness/custom_configs",
    prequantized: bool = True,
    limit: Optional[int] = None,
    device: str = "cuda:0",
    batch_size: int = 1,
) -> Dict[str, Any]:
    """
    Executes IndicIFEval / Indic-IFEval-1.5 evaluation using lm-evaluation-harness.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    if include_roman:
        for roman_task in ("indicifeval_ground_mr_roman", "indicifeval_trans_mr_roman"):
            if roman_task not in task_list:
                task_list.append(roman_task)
    resolved_tasks = ",".join(task_list)

    # Build model arguments
    model_args_list = [f"pretrained={model_id}", "trust_remote_code=True"]
    if not prequantized:
        model_args_list.append("load_in_4bit=True")
    if adapter_path:
        model_args_list.append(f"peft={adapter_path}")

    model_args = ",".join(model_args_list)

    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args,
        "--tasks", resolved_tasks,
        "--include_path", include_path,
        "--batch_size", str(batch_size),
        "--device", device,
        "--apply_chat_template",
        "--log_samples",
        "--seed", "42",
        "--gen_kwargs", "max_gen_toks=1280",
        "--use_cache", str(out_path / "cache"),
        "--output_path", str(out_path),
    ]

    if limit is not None:
        cmd.extend(["--limit", str(limit)])

    print(f"Running IndicIFEval command: {' '.join(cmd)}", flush=True)
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    captured_lines = []
    if process.stdout is not None:
        for line in iter(process.stdout.readline, ""):
            sys.stdout.write(line)
            sys.stdout.flush()
            captured_lines.append(line)
        process.stdout.close()

    returncode = process.wait()

    if returncode != 0:
        full_output = "".join(captured_lines)
        raise RuntimeError(f"lm_eval failed with returncode {returncode}:\n{full_output}")

    # Look for the generated output JSON in out_path
    json_files = list(out_path.glob("**/results*.json"))
    if not json_files:
        json_files = list(out_path.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(f"No results JSON found in {out_path} after lm_eval execution.")

    latest_file = max(json_files, key=lambda p: p.stat().st_mtime)
    with open(latest_file, "r", encoding="utf-8") as f:
        raw_res = json.load(f)

    results_by_task = raw_res.get("results", {})
    actual_max_gen = None
    if "configs" in raw_res:
        for t_cfg in raw_res["configs"].values():
            if "generation_kwargs" in t_cfg and "max_gen_toks" in t_cfg["generation_kwargs"]:
                actual_max_gen = t_cfg["generation_kwargs"]["max_gen_toks"]
                break
    if actual_max_gen is None:
        actual_max_gen = raw_res.get("config", {}).get("gen_kwargs", {}).get("max_gen_toks", 1280)

    parsed_metrics = {
        "max_gen_toks": actual_max_gen,
    }

    for task_name, task_metrics in results_by_task.items():
        # Short key for Appendix B schema compatibility
        short_key = task_short_key(task_name)

        def get_metric(metric_name):
            val = task_metrics.get(f"{metric_name},none")
            if val is None:
                val = task_metrics.get(metric_name)
            if val is None:
                raise KeyError(f"Metric '{metric_name}' not found in task '{task_name}' results: {list(task_metrics.keys())}")
            stderr = task_metrics.get(f"{metric_name}_stderr,none")
            if stderr is None:
                stderr = task_metrics.get(f"{metric_name}_stderr")
            stderr_val = None
            if stderr is not None and stderr != "N/A":
                try:
                    stderr_val = float(stderr) * 100.0
                except (ValueError, TypeError):
                    stderr_val = None
            return float(val * 100.0), stderr_val

        task_data = {}
        for m_name in [
            "prompt_level_strict_acc",
            "prompt_level_loose_acc",
            "inst_level_strict_acc",
            "inst_level_loose_acc",
        ]:
            val, err = get_metric(m_name)
            task_data[m_name] = val
            if err is not None:
                task_data[f"{m_name}_stderr"] = err

        parsed_metrics[short_key] = task_data
        parsed_metrics[task_name] = task_data

    summary_file = out_path / "ifeval_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(parsed_metrics, f, indent=2)

    return parsed_metrics


def main():
    parser = argparse.ArgumentParser(description="IndicIFEval instruction following evaluation")
    parser.add_argument("--model", default="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--tasks", default="indicifeval_ground_mr,indicifeval_trans_mr")
    parser.add_argument(
        "--include-roman",
        action="store_true",
        help="Also evaluate Indic-IFEval-1.5 romanized Marathi splits (indicifeval_ground_mr_roman, indicifeval_trans_mr_roman)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--prequantized", action="store_true", default=True)
    parser.add_argument("--no-prequantized", action="store_false", dest="prequantized")
    parser.add_argument("--output-dir", default="results/ifeval")
    args = parser.parse_args()

    metrics = run_indicifeval(
        model_id=args.model,
        adapter_path=args.adapter,
        output_dir=args.output_dir,
        tasks=args.tasks,
        include_roman=args.include_roman,
        prequantized=args.prequantized,
        limit=args.limit,
    )

    print("\n--- IndicIFEval Results ---")
    for key in ["ground_mr", "trans_mr", "ground_mr_roman", "trans_mr_roman"]:
        if key in metrics:
            m = metrics[key]
            print(f"\nTask: {key}")
            print(f"  Prompt Strict Acc: {m['prompt_level_strict_acc']:.2f}%")
            print(f"  Prompt Loose Acc:  {m['prompt_level_loose_acc']:.2f}%")
            print(f"  Inst Strict Acc:   {m['inst_level_strict_acc']:.2f}%")
            print(f"  Inst Loose Acc:    {m['inst_level_loose_acc']:.2f}%")


if __name__ == "__main__":
    main()
