# Section 9: GSPO under #704 and 8K-token rollouts on `main` c79425b (RTX 5090 Laptop GPU, 24 GB)

Raw outputs behind the c79425b parts of section 9 of `examples/kivi/README.md`,
run on 2026-12-03 on the GPU of `runs_5090/`. Every run directory holds the
command (`cmd.txt`), the commit of the tree it ran (`commit.txt`), the device
memory in use before the run (`mem_before.txt`, about 2.4 GB of it the Windows
desktop), a trace (`mem_trace.txt`: unix time, device MiB, host MiB of the
job's processes, WSL MiB in use, Windows commit still available in MiB) and its
peaks (`peak_*.txt`, `min_windows_commit_free_mib.txt`).

## Commit

All runs recorded 470e0b5: the pull request commit as of 03929ea (this change on
`main` c79425b) plus one harness commit that adds the GSPO clip shares to
`examples/kivi/train_seeded.py`. The pull request commit that reports these
runs has the same `areno/`, `tests/` and `examples/kivi/*.py` files as 470e0b5;
it differs only in `examples/kivi/README.md` and `docs/concepts/kivi-kv-cache.rst`.

## Limits

One job at a time, each in its own systemd scope (rollouts 7 GB of host memory,
GSPO 10 GB; MemoryHigh 2 GB lower), below 20 GB of device memory, with the
job stopped if WSL as a whole used more than 34 GB or Windows had less than
6 GB of commit left. Device memory allocated from WSL counts against the
Windows commit on this machine, so a job started only with its host budget +
17 GB + 6 GB of commit available. The commit was sampled once per second by
`scripts/commit_sampler.ps1`; a guard that lost its device-memory or commit
readings would have stopped the job. No run hit a limit, and every run exited
with status 0.

## Directories

| Directory | Section 9 part | Contents |
|---|---|---|
| `lc64_*/` | 8K-token rollouts | rollout summaries and token dumps (`rollouts.jsonl.xz`); outputs and accuracy match `runs_5090/lc64_*` token for token |
| `rl20_s1_auto/`, `rl20_s1_kivi4/`, `rl20_s1_kivi2/` | GSPO under #704 | `areno train` logs and TensorBoard events (`tb/`) of the 20-step runs with the default clip (3e-4); `clip_table.*` lists every step |
| `rl20_s1_kivi4_eps3em3/` | GSPO under #704 | the same with `--gspo-clip-eps 3e-3` |
| `rl20_summary.txt`, `rl20_paired.json` | GSPO under #704 | per-arm means and the paired per-step reward differences against BF16 (`scripts/rl_clip_table.py`, `scripts/rl_paired.py`) |
| `env/` | setup | library versions, `pip freeze` of the GPU environment, `nvidia-smi` before the runs |
| `scripts/` | all | the drivers (`g5.sh`, then `g5b.sh`), the guard library and the summary scripts |
| `g.log` | all | start and end time, exit code and memory peaks of every run, and the commit gate before each GSPO arm |

## Notes

- `g5.sh` ran the four rollouts and the BF16 GSPO arm, and `g5b.sh` the other
  three GSPO arms with the same arguments. The switch was planned: a file
  placed in `rl20_s1_auto/` before that arm finished made `g5.sh` stop after
  it (its log line reads "guard stopped ... not a guard stop"), and `g5b.sh`
  renamed the file to `HANDOVER`. `g5b.sh` changed only the start condition:
  with less than 33 GB of commit available it dropped the clean page cache
  once and started at 30 GB or more. That happened once, before
  `rl20_s1_kivi2` (30289 MiB available, 30269 MiB after the drop; see
  `g.log`).
- `g_preflight.log` is a check of the tree and environment without GPU work.
  `g5_console_all.log` is empty: a first launch at 21:01 detached the driver
  from its shell, and the shell's exit ended it before it ran anything.
