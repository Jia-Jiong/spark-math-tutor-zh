from collections import defaultdict
import random
from statistics import mean

from .classroom import rollout
from .io import digest, rows, seed_for, validate

CONDITIONS = ("none", "Z", "A", "B")
METRICS = ("U", "F", "leak", "wrong", "gave_step")


def check_training_protocol(training, evaluation):
    for key in ("teacher_base", "base_config", "student", "judge"):
        if (
            key not in training
            or key not in evaluation
            or training[key] != evaluation[key]
        ):
            raise ValueError(f"Training and evaluation differ on {key}")


def evaluation_hash(states, seed, protocol):
    return digest(
        {
            "protocol": protocol,
            "states": states,
            "seed": seed,
            "student_seeds": 2,
            "teacher_temperature": 0,
        }
    )


def evaluate(
    states, teacher, student, judge, seed, condition, protocol, provenance=None
):
    frozen = evaluation_hash(states, seed, protocol)
    for state in states:
        for rep in range(2):
            draw = seed_for(seed, state["state_id"], "eval", rep)
            record, _ = rollout(state, teacher, student, judge, draw)
            yield {
                **record,
                "condition": condition,
                "replica": rep,
                "protocol_hash": frozen,
                "protocol": protocol,
                "state_count": len(states),
                "training": provenance,
            }


def paired_runs(paths):
    tables, signatures, sizes, train_runs = {}, set(), set(), set()
    for path in paths:
        for r in rows(path):
            arm = r["condition"]
            if arm not in CONDITIONS:
                raise ValueError("Unknown evaluation condition")
            if arm in {"A", "B"}:
                if not r.get("training"):
                    raise ValueError(f"Missing training provenance for {arm}")
                check_training_protocol(
                    r["training"].get("protocol", {}), r["protocol"]
                )
                train_runs.add(digest(r["training"]))
            signatures.add((r["protocol_hash"], digest(r["protocol"])))
            sizes.add(r["state_count"])
            table = tables.setdefault(arm, {})
            key = (r["family"], r["kind"], r["state_id"], r["replica"], r["seed"])
            if key in table:
                raise ValueError(f"Duplicate evaluation cell: {arm} {key}")
            table[key] = r
    if (
        set(tables) != set(CONDITIONS)
        or len(signatures) != 1
        or len(sizes) != 1
        or len(train_runs) != 1
    ):
        raise ValueError(
            "Expected all four conditions with identical protocol and states"
        )
    keys = set(tables["Z"])
    if any(set(t) != keys for t in tables.values()) or len(keys) != 2 * next(
        iter(sizes)
    ):
        raise ValueError("Incomplete paired evaluation cells")
    groups = defaultdict(list)
    for key in sorted(keys):
        groups[key[0]].append(key)
    expected = {(kind, r) for kind in ("stuck", "progress") for r in (0, 1)}
    for family, cells in groups.items():
        for kind in {k[1] for k in cells}:
            subset = [k for k in cells if k[1] == kind]
            if (
                len(subset) != 2
                or len({k[2] for k in subset}) != 1
                or {k[3] for k in subset} != {0, 1}
            ):
                raise ValueError(f"Invalid state or seeds in {family}")
    complete = {
        f: c for f, c in groups.items() if {(k[1], k[3]) for k in c} == expected
    }
    if not complete:
        raise ValueError("No family has both registered draft types")
    coverage = {
        "protocol_hash": next(iter(signatures))[0],
        "observed_families": len(groups),
        "paired_families": len(complete),
        "partial_families": sorted(set(groups) - set(complete)),
    }
    return tables, complete, coverage


def check_frozen_inputs(states, eval_seed, tables, coverage):
    validate(states, {states[0]["split"]} if states else set(), states=True)
    protocol = next(iter(tables["Z"].values()))["protocol"]
    if evaluation_hash(states, eval_seed, protocol) != coverage["protocol_hash"]:
        raise ValueError(
            "Frozen states or evaluation seed differ from evaluated inputs"
        )
    expected = {
        (
            s["family"],
            s["kind"],
            s["state_id"],
            rep,
            seed_for(eval_seed, s["state_id"], "eval", rep),
        ): s["id"]
        for s in states
        for rep in (0, 1)
    }
    for table in tables.values():
        if expected.keys() != table.keys() or any(
            table[key]["id"] != qid for key, qid in expected.items()
        ):
            raise ValueError(
                "Evaluation cell does not match registered question, state or seed"
            )


def summarize(
    paths, seed, bootstrap=10000, *, states_path=None, questions_path=None, eval_seed=42
):
    tables, complete, coverage = paired_runs(paths)
    if questions_path and not states_path:
        raise ValueError("Supply frozen states with the registered questions")
    if states_path:
        states = list(rows(states_path))
        check_frozen_inputs(states, eval_seed, tables, coverage)
        coverage["frozen_states_sha256"] = digest(states)
        if questions_path:
            questions = list(rows(questions_path))
            validate(questions, {states[0]["split"]})
            index = {q["id"]: q for q in questions}
            if len({q["family"] for q in questions}) != len(questions):
                raise ValueError("Registered question list has duplicate families")
            for s in states:
                q = index.get(s["id"])
                if not q or any(q[k] != s[k] for k in ("family", "question", "answer")):
                    raise ValueError(
                        "Frozen draft does not match its registered question"
                    )
            observed = {s["id"] for s in states}
            coverage.update(
                registered_questions=len(questions),
                questions_sha256=digest(questions),
                questions_without_drafts=sorted(index.keys() - observed),
                paired_family_coverage=len(complete) / len(questions),
            )

    def by_family(arm, metric, kind=None, families=complete):
        return [
            mean(
                tables[arm][k]["scores"][metric]
                for k in complete[family]
                if kind is None or k[1] == kind
            )
            for family in families
        ]

    result = {
        **coverage,
        "rates": {},
        "by_kind": {},
        "paired_differences": {},
    }
    for arm in CONDITIONS:
        metrics = ("F", "U") if arm == "none" else METRICS
        result["rates"][arm] = {m: mean(by_family(arm, m)) for m in metrics}
        result["by_kind"][arm] = {
            k: {m: mean(by_family(arm, m, k)) for m in metrics}
            for k in ("stuck", "progress")
        }
        for m in ("F", "U"):
            result["rates"][arm]["delta_" + m] = mean(by_family(arm, m)) - mean(
                by_family("none", m)
            )
    for right, left in (("B", "A"), ("B", "Z"), ("A", "Z")):
        diffs = [v - w for v, w in zip(by_family(right, "U"), by_family(left, "U"))]
        rng = random.Random(seed)
        sims = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(bootstrap))
        result["paired_differences"][f"{right}-{left}"] = {
            "U": mean(diffs),
            "bootstrap_95": [
                sims[int(0.025 * bootstrap)],
                sims[int(0.975 * bootstrap)],
            ],
        }
    if questions_path:
        sources = defaultdict(list)
        for q in questions:
            sources[q.get("source") or "unspecified"].append(q["family"])
        result["by_source"] = {}
        for source, families in sources.items():
            paired = [f for f in families if f in complete]
            rates = {}
            for arm in CONDITIONS:
                metrics = ("F", "U") if arm == "none" else METRICS
                rates[arm] = {
                    m: mean(by_family(arm, m, families=paired)) if paired else None
                    for m in metrics
                }
            result["by_source"][source] = {
                "registered_questions": len(families),
                "paired_families": len(paired),
                "paired_family_coverage": len(paired) / len(families),
                "rates": rates,
            }
    return result
