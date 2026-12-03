"""Per-step GSPO table for the KIVI #590 re-check under #704 (local script).

    python rl_clip_table.py RUN_DIR                  # one run: per-step rows + means
    python rl_clip_table.py --summary ARM=RUN_DIR ...  # one line per arm
    python rl_clip_table.py --tags RUN_DIR           # list the scalar tags

Reads the TensorBoard log in RUN_DIR/tb. Ratio metrics come from the trainer
(first microbatch of each step); the gspo_* shares come from the harness in
examples/kivi/train_seeded.py (mean over the step's microbatches).
"""

import argparse
import json
import statistics
from pathlib import Path

COLUMNS = [
    ("reward", "rollout/rewards_mean"),
    ("resp_len", "rollout/response_len_mean"),
    ("ratio", "train/ratio_mean"),
    ("ratio_sd", "train/ratio_std"),
    ("logp_diff", "train/logp_diff_mean"),
    ("logp_abs", "train/logp_abs_diff_mean"),
    ("below", "train/gspo_ratio_below_clip"),
    ("above", "train/gspo_ratio_above_clip"),
    ("no_grad", "train/gspo_clip_zero_grad"),
    ("zero_adv", "train/gspo_zero_advantage"),
    ("grad_norm", "train/grad_norm"),
    ("t_step", "train/step_e2e_time_s"),
]


def scalars(run: Path) -> dict[str, dict[int, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(run / "tb"), size_guidance={"scalars": 0})
    accumulator.Reload()
    return {
        tag: {event.step: event.value for event in accumulator.Scalars(tag)}
        for tag in accumulator.Tags()["scalars"]
    }


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def table(run: Path) -> dict:
    data = scalars(run)
    steps = sorted({step for name, tag in COLUMNS for step in data.get(tag, {})})
    rows = [{"step": step, **{name: data.get(tag, {}).get(step) for name, tag in COLUMNS}} for step in steps]
    half = len(rows) // 2
    return {
        "run": str(run),
        "steps": len(rows),
        "rows": rows,
        "mean": {name: mean([row[name] for row in rows]) for name, _ in COLUMNS},
        "mean_second_half": {name: mean([row[name] for row in rows[half:]]) for name, _ in COLUMNS},
    }


def fmt(value, name):
    if value is None:
        return "-"
    if name in ("resp_len", "grad_norm", "t_step"):
        return f"{value:.1f}"
    if name in ("ratio", "ratio_sd"):
        return f"{value:.5f}"
    return f"{value:.4f}"


def print_table(result: dict) -> None:
    names = [name for name, _ in COLUMNS]
    print(result["run"], f"({result['steps']} steps)")
    print(" ".join(f"{h:>9}" for h in ["step", *names]))
    for row in result["rows"]:
        print(" ".join(f"{v:>9}" for v in [str(row["step"]), *(fmt(row[n], n) for n in names)]))
    for label in ("mean", "mean_second_half"):
        print(" ".join(f"{v:>9}" for v in [label[:9], *(fmt(result[label][n], n) for n in names)]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--tags", action="store_true")
    args = parser.parse_args()
    if args.tags:
        for tag, values in sorted(scalars(Path(args.runs[0])).items()):
            print(tag, len(values))
        return
    if not args.summary:
        for run in args.runs:
            result = table(Path(run))
            print_table(result)
            (Path(run) / "clip_table.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    names = ["reward", "ratio", "logp_diff", "logp_abs", "below", "above", "no_grad", "zero_adv", "grad_norm", "t_step"]
    print(" ".join(f"{h:>11}" for h in ["arm", "steps", *names, "reward_2nd"]))
    for spec in args.runs:
        arm, _, run = spec.partition("=")
        result = table(Path(run))
        values = [fmt(result["mean"][n], n) for n in names]
        print(" ".join(f"{v:>11}" for v in [arm, str(result["steps"]), *values,
                                            fmt(result["mean_second_half"]["reward"], "reward")]))


if __name__ == "__main__":
    main()
