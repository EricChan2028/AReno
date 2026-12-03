"""Paired comparison of the 20-step GSPO arms against BF16 (local analysis script).

    python rl_paired.py OUT_DIR

Every arm sees the same 16 prompts at the same step (fixed dataset order, seed 1),
so per-step reward differences against BF16 are paired. Reports per arm: mean reward
(steps 1-20 and 11-20), the paired difference with its standard error, the share of
sequences below/above the clip band, the share without gradient from the clip, that
share among sequences with a non-zero advantage, and the mean gradient norm.
"""

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rl_clip_table import table  # noqa: E402

ARMS = [("BF16", "rl20_s1_auto"), ("KIVI-4", "rl20_s1_kivi4"), ("KIVI-2", "rl20_s1_kivi2"),
        ("KIVI-4, eps 3e-3", "rl20_s1_kivi4_eps3em3")]


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def main() -> None:
    out = Path(sys.argv[1])
    results = {}
    for label, name in ARMS:
        if (out / name / "tb").is_dir():
            results[label] = table(out / name)
    base = {row["step"]: row["reward"] for row in results["BF16"]["rows"]}
    report = {}
    header = ("arm", "steps", "reward", "reward 11-20", "diff vs BF16 (se)", "ratio", "logp_diff",
              "below", "above", "no grad", "no grad / A!=0", "zero A", "grad norm")
    print(" | ".join(header))
    for label, result in results.items():
        rows = result["rows"]
        diffs = [row["reward"] - base[row["step"]] for row in rows if row["step"] in base and row["reward"] is not None]
        se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else None
        nonzero = [(row["no_grad"], 1 - row["zero_adv"]) for row in rows
                   if row["no_grad"] is not None and row["zero_adv"] is not None and row["zero_adv"] < 1]
        share_active_lost = sum(n for n, _ in nonzero) / sum(a for _, a in nonzero) if nonzero else None
        entry = {
            "steps": len(rows),
            "reward": mean([r["reward"] for r in rows]),
            "reward_11_20": mean([r["reward"] for r in rows[10:]]),
            "diff_vs_bf16": mean(diffs) if label != "BF16" else None,
            "diff_se": se if label != "BF16" else None,
            "ratio": mean([r["ratio"] for r in rows]),
            "ratio_sd": mean([r["ratio_sd"] for r in rows]),
            "logp_diff": mean([r["logp_diff"] for r in rows]),
            "logp_abs": mean([r["logp_abs"] for r in rows]),
            "below": mean([r["below"] for r in rows]),
            "above": mean([r["above"] for r in rows]),
            "no_grad": mean([r["no_grad"] for r in rows]),
            "no_grad_among_nonzero_adv": share_active_lost,
            "zero_adv": mean([r["zero_adv"] for r in rows]),
            "grad_norm": mean([r["grad_norm"] for r in rows]),
            "resp_len": mean([r["resp_len"] for r in rows]),
            "t_step": mean([r["t_step"] for r in rows]),
            "reward_curve": [r["reward"] for r in rows],
        }
        report[label] = entry

        def f(v, fmt="{:.4f}"):
            return "-" if v is None else fmt.format(v)

        diff = "-" if entry["diff_vs_bf16"] is None else f"{entry['diff_vs_bf16']:+.4f} ({entry['diff_se']:.4f})"
        print(" | ".join([label, str(entry["steps"]), f(entry["reward"]), f(entry["reward_11_20"]), diff,
                          f(entry["ratio"], "{:.5f}"), f(entry["logp_diff"]), f(entry["below"], "{:.3f}"),
                          f(entry["above"], "{:.3f}"), f(entry["no_grad"], "{:.3f}"),
                          f(entry["no_grad_among_nonzero_adv"], "{:.3f}"), f(entry["zero_adv"], "{:.3f}"),
                          f(entry["grad_norm"], "{:.3f}")]))
    print("reward curves (steps 1-20):")
    for label, entry in report.items():
        print(f"  {label}: " + " ".join(f"{r:.3f}" for r in entry["reward_curve"]))
    (out / "rl20_paired.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
