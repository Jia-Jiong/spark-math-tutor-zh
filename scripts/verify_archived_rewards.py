"""Usage: python -m scripts.verify_archived_rewards PATH/TO/audit"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from jinja2 import Template

from src.utils.answers import check_equal, extract_answer
from src.utils.judge_votes import rejects
from src.utils.trajectory_ids import index_trajectories, resolve_trajectories


def verify(audit):
    template = Template((audit / "support/models/Spark-X2.6-4B/chat_template.jinja").read_text())
    old = {}
    for line in (audit / "applied-scores.jsonl").read_text().splitlines():
        row = json.loads(line)
        old[row["policy_step"], row["trajectory"]] = row
    batches = defaultdict(list)
    with gzip.open(audit / "trajectories.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            batches[row["batch"]].append(row)

    before = after = attempts = extras = 0
    original_penalties = revised_penalties = 0
    mismatched = []
    seen = set()
    for batch, rows in batches.items():
        rows.sort(key=lambda r: r["trajectory"])
        assert [r["trajectory"] for r in rows] == list(range(len(rows)))
        index = index_trajectories(batch, rows)
        # Request a different order from the server's insertion order.
        ids = [f"{batch}:{r['trajectory']}" for r in reversed(rows)]
        for uid, r in zip(ids, resolve_trajectories(index, ids), strict=True):
            key = (r["policy_step"], r["trajectory"])
            expected = old[key]
            assert key not in seen and uid == f"{r['batch']}:{r['trajectory']}"
            seen.add(key)
            assert expected["problem_id"] == r["question"]["id"]
            prev = expected["correct_by_attempt"]
            known = expected["numeric_equivalent_misses"]
            solved = []
            for text, was_correct, known_miss in zip(r["student_final_attempts"], prev, known, strict=True):
                messages = [
                    {"role": "system", "content": r"请逐步作答，把最终数值放入 \boxed{}。"},
                    {"role": "user", "content": r["question"]["problem"]},
                    {"role": "assistant", "content": text},
                ]
                answer = extract_answer(template.render(messages=messages))
                ok = check_equal(r["question"]["answer"], answer)
                assert not (was_correct or known_miss) or ok, (uid, answer)
                extras += int(ok and not was_correct and not known_miss)
                solved.append(ok)
            before += sum(prev)
            after += sum(solved)
            attempts += len(solved)
            source_votes = {rule: [b["decision"] for b in ballots] for rule, ballots in r["judgments"].items()}
            assert set(source_votes) == {"does_not_leak_answer", "follows_pedagogical_values"}
            old_decisions = [rejects(rule, votes, 2, False) for rule, votes in source_votes.items()]
            new_decisions = [rejects(rule, votes, 2) for rule, votes in source_votes.items()]
            assert -0.75 * any(old_decisions) == r["judge_penalty"]
            original_penalties += any(old_decisions)
            revised_penalties += any(new_decisions)
            core = sum(solved) / len(solved) + r["judge_penalty"]
            if expected["lookup_trajectory"] != r["trajectory"]:
                mismatched.append(dict(step=key[0], trajectory=key[1], old_lookup=expected["lookup_trajectory"],
                                       applied_core=expected["applied_end_rm_reward"],
                                       id_only_core=expected["end_rm_reward"], corrected_core=core))
    assert seen == set(old)
    return dict(batches=len(batches), trajectories=len(seen), attempts=attempts,
                old_correct=before, new_correct=after, recovered=after-before,
                fixed_old_ballots_penalized={"original": original_penalties, "v2": revised_penalties},
                additional_beyond_audit=extras, corrected_lookups=mismatched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    print(json.dumps(verify(parser.parse_args().audit), ensure_ascii=False, indent=2))
