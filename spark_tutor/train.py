import fcntl
import json
import os
import tempfile
from itertools import combinations
from pathlib import Path

from .classroom import advantage, rollout
from .io import digest, seed_for, write_rows


def update_bounds(states, paper_scale):
    if not paper_scale:
        return [(i, min(i + 4, len(states))) for i in range(0, len(states), 4)]
    if len(states) != 4000:
        raise ValueError(
            "Paper-scale training needs exactly 2,000 registered families with two states each"
        )
    seen = set()
    bank = states[0].get("bank_digest")
    if not bank:
        raise ValueError("Missing source bank; use register_scale.py run")
    for i in range(0, len(states), 2):
        left, right = states[i : i + 2]
        if (
            left["family"] != right["family"]
            or left["family"] in seen
            or {left["kind"], right["kind"]} != {"stuck", "progress"}
            or not all(
                s.get("qualified") is True
                and s.get("trials") == 64
                and s.get("split") == "train"
                and s.get("bank_digest") == bank
                for s in (left, right)
            )
        ):
            raise ValueError(
                "Expected adjacent screened stuck/progress pairs in the registered run"
            )
        seen.add(left["family"])
    return [(2 * (i * 2000 // 300), 2 * ((i + 1) * 2000 // 300)) for i in range(300)]


def run(args, states, student, judge, protocol):
    import torch
    from .policy import Policy, update_policy

    paper_scale = getattr(args, "paper_scale", False)
    bounds = update_bounds(states, paper_scale)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {
            "protocol": protocol,
            "states": digest(states),
            "arm": args.arm,
            "group": 4,
            "states_per_update": 4,
            "lr": 1e-5,
            "seed": args.seed,
        }
        if paper_scale:
            identity.update(
                states_per_update="12 or 14", target_updates=300, run_families=2000
            )
        checkpoints = sorted(
            p for p in out.glob("step-*") if p.is_dir() and p.name[5:].isdigit()
        )
        latest = checkpoints[-1] if checkpoints else None
        if latest and not args.resume:
            raise ValueError("Existing run: use --resume or a new directory")
        completed = 0
        if latest:
            meta = json.loads((latest / "run.json").read_text())
            if meta["identity"] != identity:
                raise ValueError(
                    "Resume protocol, inputs or arm differ from checkpoint"
                )
            completed = meta["step"]
        torch.manual_seed(args.seed)
        policy = Policy(
            args.teacher,
            args.device,
            trainable=True,
            adapter=latest / "adapter" if latest else None,
        )
        params = [p for p in policy.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
        if latest:
            optimizer.load_state_dict(
                torch.load(
                    latest / "optimizer.pt",
                    map_location=policy.device,
                    weights_only=True,
                )
            )
        # State order comes from the frozen manifest, so the pilot is the prefix of the full run.
        total = len(bounds)
        if args.max_updates is not None and args.max_updates < 1:
            raise ValueError("--max-updates must be positive")
        for index in range(completed, min(total, args.max_updates or total)):
            start, end = bounds[index]
            batch = states[start:end]
            samples, traces, changed, active = [], [], 0, 0
            base_ties, ties_broken = 0, 0
            for state in batch:
                records, actions = [], []
                for replica in range(4):
                    seed = seed_for(args.seed, state["state_id"], replica)
                    record, sequence = rollout(
                        state, policy, student, judge, seed, training=True
                    )
                    records.append(record)
                    actions.append(sequence)
                a, b = ([r["scores"][arm] for r in records] for arm in ("A", "B"))
                for i, j in combinations(range(len(records)), 2):
                    if a[i] == a[j]:
                        base_ties += 1
                        ties_broken += int(b[i] != b[j])
                adv_a, adv_b = advantage(a), advantage(b)
                adv = adv_a if args.arm == "A" else adv_b
                active += int(any(adv))
                changed += int(any(abs(x - y) > 1e-5 for x, y in zip(adv_a, adv_b)))
                samples.extend(zip(actions, adv))
                for record, seq, weight in zip(records, actions, adv):
                    record.update(
                        policy_step=index,
                        advantage=weight,
                        teacher_actions=[vars(action) for action in seq],
                    )
                    traces.append(record)
            metrics = update_policy(policy, optimizer, samples)
            # Stage the adapter, optimizer, traces and metadata together for crash-safe continuation.
            with tempfile.TemporaryDirectory(dir=out, prefix=".staging-") as tmp:
                dest = Path(tmp) / "checkpoint"
                dest.mkdir()
                policy.model.save_pretrained(dest / "adapter")
                torch.save(optimizer.state_dict(), dest / "optimizer.pt")
                write_rows(dest / "rollouts.jsonl", traces)
                meta = {
                    "identity": identity,
                    "step": index + 1,
                    "states": len(batch),
                    "active_groups": active,
                    "changed_advantage_groups": changed,
                    "base_tied_pairs": base_ties,
                    "ties_broken_by_U": ties_broken,
                    **metrics,
                }
                (dest / "run.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2)
                )
                os.rename(dest, out / f"step-{index + 1:05d}")
            print(
                f"step {index + 1}/{total}: active {active}/{len(batch)}, metrics {metrics}",
                flush=True,
            )
