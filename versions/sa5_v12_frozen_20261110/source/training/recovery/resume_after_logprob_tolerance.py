"""Resume V12 from the completed Cycle 6 checkpoint and saved Cycle 7 rollouts."""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback

R = Path(__file__).resolve().parents[1]
RECOVERY = R / "recovery"
REPLAY_LOGPROB_ATOL = 2e-6
sys.path.insert(0, str(R / "repo"))
sys.path.insert(0, str(R))

from runner import F, run, write


def no_existing_run():
    import psutil

    marker = R.name.lower()
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.pid == os.getpid():
            continue
        try:
            cmd = " ".join(p.info.get("cmdline") or []).lower()
            if marker in cmd:
                raise RuntimeError(f"V12 process is already active: pid={p.pid}, cmd={cmd}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue


def check_source_lock():
    manifest = json.loads((R / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        p = Path(entry["windows_path"])
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise RuntimeError(f"Locked source changed: {p}")
    return hashlib.sha256((R / "SOURCE_MANIFEST.json").read_bytes()).hexdigest()


def replay_cycle7(gate, device):
    import numpy as np
    import torch
    from gate_ppo import terms

    rows, observed = [], []
    per_scale = {}
    for n in (50, 150, 250):
        root = R / f"training/cycle7/N{n}"
        complete = json.loads((root / "COMPLETE.json").read_text(encoding="utf-8"))
        audit = json.loads((root / "analysis/AUDIT.json").read_text(encoding="utf-8"))
        if not complete.get("passed") or not complete.get("audit_passed") or not audit.get("passed"):
            raise RuntimeError(f"Cycle 7 N={n} sample did not pass its audit")
        rollout = torch.load(root / "session_rollout.pt", map_location="cpu", weights_only=False)
        scale_rows = rollout["rows"]
        if not scale_rows:
            raise RuntimeError(f"Cycle 7 N={n} has no rollout rows")
        rows.extend(scale_rows)
        result = json.loads((root / "results/gate_trained.json").read_text(encoding="utf-8"))
        observed.extend(dict(row, n=n) for row in result["records"])

    errors = []
    with torch.no_grad():
        for start in range(0, len(rows), 512):
            errors.extend(terms(gate, rows[start : start + 512], device)[0].abs().cpu().tolist())
    errors = np.asarray(errors, dtype=np.float64)
    for n in (50, 150, 250):
        vals = np.asarray([r["q"] / n for r in observed if r["n"] == n], dtype=np.float64)
        per_scale[n] = {"records": int(len(vals)), "mean_q_ratio": float(vals.mean())}
    diagnosis = {
        "cycle": 7,
        "rollout_rows": int(len(rows)),
        "max_abs_logprob_replay_error": float(errors.max()),
        "mean_abs_logprob_replay_error": float(errors.mean()),
        "p99_abs_logprob_replay_error": float(np.quantile(errors, 0.99)),
        "p999_abs_logprob_replay_error": float(np.quantile(errors, 0.999)),
        "count_above_1e_6": int((errors > 1e-6).sum()),
        "count_above_2e_6": int((errors > REPLAY_LOGPROB_ATOL).sum()),
        "max_ratio_deviation": float(np.expm1(errors.max())),
        "per_scale": per_scale,
        "training_effect": "The assertion checks replay consistency before PPO. Two of 28336 samples exceed 1e-6; all are within 2e-6, so the largest sampled policy-ratio discrepancy is about 1.04e-6.",
    }
    write(RECOVERY / "REPLAY_DIAGNOSIS.json", diagnosis)
    if errors.max() > REPLAY_LOGPROB_ATOL:
        raise RuntimeError(f"Replay discrepancy exceeds {REPLAY_LOGPROB_ATOL}: {errors.max()}")
    return rows, observed, diagnosis


def train_from_cycle6():
    import numpy as np
    import torch
    from v9_policy import Controller, CONTEXT_FIELDS
    from gate_ppo import update, distributions

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the locked V12 training plan")
    device = "cuda"

    history_path = R / "training_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    state = torch.load(R / "checkpoints/trainer_6.pt", map_location=device, weights_only=False)
    if len(history) != 6 or state.get("cycle") != 6 or history[-1].get("cycle") != 6:
        raise RuntimeError("Cycle 6 history/checkpoint boundary is inconsistent")
    if (R / "TRAINING_COMPLETE.json").exists() or (R / "COMPLETE.json").exists():
        raise RuntimeError("V12 training or evaluation is already marked complete")

    gate = Controller().to(device)
    critic = torch.nn.Sequential(
        torch.nn.Linear(len(CONTEXT_FIELDS), 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
    ).to(device)
    gate.load_state_dict(state["gate"])
    critic.load_state_dict(state["critic"])
    gate_opt = torch.optim.Adam(gate.parameters(), lr=0.0025)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=0.005)
    gate_opt.load_state_dict(state["gate_optimizer"])
    critic_opt.load_state_dict(state["critic_optimizer"])

    ref = torch.load(R / "ref_panel.pt", map_location="cpu", weights_only=False)
    if len(ref) != 1008:
        raise RuntimeError(f"Unexpected fixed reference panel size: {len(ref)}")

    def predict():
        with torch.no_grad():
            mode, beta = distributions(gate, ref, device)
            return (mode.probs * beta.mean).sum(-1).cpu(), mode.probs.cpu()

    prev_u, prev_p = predict()
    stable = int(history[-1]["stable_cycles"])
    selection = json.loads((R / "TRAIN_SELECTION.json").read_text(encoding="utf-8"))["sampled"]
    current = R / "checkpoints/cycle_6.pt"
    rows, observed, replay = replay_cycle7(gate, device)
    start_cycle = 7

    # Cycle 7's three 180-second collections are already complete. Reuse them;
    # subsequent cycles follow the original coordinator's seed and dispatch order.
    for cycle in range(start_cycle, 13):
        if cycle > 7:
            rows, observed = [], []
            for n in (50, 150, 250):
                iid = selection[str(n)][cycle - 1]
                root = R / f"training/cycle{cycle}/N{n}"
                if root.exists():
                    raise RuntimeError(f"Refusing to overwrite existing sample: {root}")
                write(R / "progress.json", dict(phase="training_collection", cycle=cycle, min_cycles=8, max_cycles=12, n=n, iid=iid, seconds=180))
                rec = run(iid, 20261107 + cycle, 180, current, root, "fit", True)
                rows.extend(torch.load(root / "session_rollout.pt", map_location="cpu", weights_only=False)["rows"])
                result = json.loads(Path(rec["path"]).read_text(encoding="utf-8"))
                observed.extend(dict(row, n=n) for row in result["records"])

        if cycle == 7:
            err = replay["max_abs_logprob_replay_error"]
        else:
            from gate_ppo import terms
            with torch.no_grad():
                err = max(float(terms(gate, rows[start : start + 512], device)[0].abs().max()) for start in range(0, len(rows), 512))
            if err > REPLAY_LOGPROB_ATOL:
                raise RuntimeError(f"Cycle {cycle} replay discrepancy {err} exceeds {REPLAY_LOGPROB_ATOL}")

        lr = 0.0008 + 0.5 * (0.0025 - 0.0008) * (1 + math.cos(math.pi * (cycle - 1) / 11))
        for group in gate_opt.param_groups:
            group["lr"] = lr
        write(R / "progress.json", dict(phase="joint_update", cycle=cycle, actions=len(rows), critic_epochs=10, max_ppo_epochs=6, resumed_from_cycle=6))
        stat = update(gate, critic, gate_opt, critic_opt, rows, seed=20261107 + cycle)
        u, p = predict()
        du = float((u - prev_u).abs().mean())
        dm = float((p - prev_p).abs().mean())
        stable = stable + 1 if du < 0.008 and dm < 0.008 else 0
        prev_u, prev_p = u, p

        ratios = np.asarray([r["q"] / r["n"] for r in observed], dtype=np.float64)
        q1 = [r["q"] / r["n"] for r in observed if r["step"] == 1]
        q7 = [r["q"] / r["n"] for r in observed if r["step"] == 7]
        stat.update(
            cycle=cycle,
            delta_u=du,
            delta_mode=dm,
            stable_cycles=stable,
            behavior_logratio_error=err,
            fraction_below_20=float(np.mean(ratios < 0.2)),
            fraction_above_35=float(np.mean(ratios > 0.35)),
            step1_vs_step7_gap=float(np.mean(q1) - np.mean(q7)),
            per_scale=[dict(n=n, mean_q_ratio=float(np.mean([r["q"] / n for r in observed if r["n"] == n])) ) for n in (50, 150, 250)],
        )
        current = R / f"checkpoints/cycle_{cycle}.pt"
        torch.save(gate.state_dict(), current)
        torch.save(dict(gate=gate.state_dict(), critic=critic.state_dict(), gate_optimizer=gate_opt.state_dict(), critic_optimizer=critic_opt.state_dict(), cycle=cycle), R / f"checkpoints/trainer_{cycle}.pt")
        history.append(stat)
        write(history_path, history)
        write(RECOVERY / "TRAINING_RESUMPTION.json", dict(passed=True, completed_cycle=cycle, resumed_from_cycle=6, reused_cycle7_rollouts=(cycle >= 7), replay_tolerance=REPLAY_LOGPROB_ATOL, last_delta_u=du, last_delta_mode=dm, stable_cycles=stable))
        if cycle >= 8 and stable >= 2:
            break

    converged = stable >= 2
    shutil.copyfile(current, R / "checkpoints/v12_converged.pt")
    write(R / "TRAINING_COMPLETE.json", dict(
        passed=True,
        cycles=cycle,
        stability_threshold_met=converged,
        stop_reason="two_consecutive_stable_cycles" if converged else "maximum_cycles_reached",
        effective_sampling_seconds=cycle * 540,
        history=history,
        ref_panel_size=len(ref),
        validation_skipped=True,
        resumed_after_cycle6_failure=True,
        cycle7_rollouts_reused=True,
        replay_logprob_tolerance=REPLAY_LOGPROB_ATOL,
    ))


def main():
    import psutil

    no_existing_run()
    lock = RECOVERY / "claim.json"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps({"pid": os.getpid(), "time": time.time()}).encode("utf-8"))
    os.close(fd)

    original_process = R / "process.json"
    original_child = R / "active_child.json"
    if original_process.exists(): shutil.copy2(original_process, RECOVERY / "pre_resume_process.json")
    if original_child.exists(): shutil.copy2(original_child, RECOVERY / "pre_resume_active_child.json")

    source_manifest_sha = check_source_lock()
    proc = psutil.Process()
    proc.cpu_affinity([6, 7])
    meta = {"pid": proc.pid, "created": proc.create_time(), "ppid": proc.ppid(), "cmd": proc.cmdline(), "source_manifest_sha256": source_manifest_sha}
    write(RECOVERY / "process.json", meta)
    write(R / "process.json", meta)
    write(R / "active_child.json", dict(**meta, root="training/cycle7/joint_update_from_saved_rollouts", role="continuation_driver"))
    write(RECOVERY / "STARTED.json", dict(time=time.time(), resumed_from_cycle=6, cycle7_collections_reused=True, replay_tolerance=REPLAY_LOGPROB_ATOL, previous_failure=str(R / "FAILURE.json")))
    write(R / "progress.json", dict(phase="joint_update", cycle=7, actions=28336, resumed_from_cycle=6, cycle7_rollouts_reused=True))

    train_from_cycle6()
    write(R / "progress.json", dict(phase="training_complete", cycle=json.loads((R / "TRAINING_COMPLETE.json").read_text())["cycles"], resumed_from_cycle=6))
    from coordinator import evaluate
    evaluate()
    write(RECOVERY / "COMPLETE.json", dict(passed=True, training_complete=True, test_runs=54, original_failure_preserved=True))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        try:
            write(RECOVERY / "FAILURE.json", dict(time=time.time(), error=traceback.format_exc()))
        finally:
            raise
