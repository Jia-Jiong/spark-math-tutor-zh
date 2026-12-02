import gzip
import json
import sqlite3
import tempfile
import unittest
import zlib
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fullscreen import inference, run
from fullscreen.bank import digest, line, lock, HERE
from fullscreen.scoring import classify


class FullScreenTests(unittest.TestCase):
    def test_scalar_and_unknown(self):
        self.assertEqual(
            classify("q", "3/4", r"\boxed{\dfrac{3}{4}}", "stop")[1], "correct"
        )
        self.assertEqual(
            classify("q", "12345", r"\boxed{12,345}", "stop")[1], "correct"
        )
        self.assertEqual(
            classify("what percentage of the total?", "4/5", r"\boxed{80}", "stop")[1],
            "unknown",
        )
        self.assertEqual(classify("q", "80", r"\boxed{80", "stop")[1], "unknown")
        self.assertEqual(classify("q", "1", r"\boxed{1}", "length")[1], "unknown")
        self.assertEqual(classify("q", "1", r"\boxed{0}", "stop")[1], "wrong")

    def test_published_bank(self):
        spec = lock()
        self.assertEqual(digest(HERE / "rows.jsonl.gz"), spec["recipe_sha256"])
        with gzip.open(HERE / "rows.jsonl.gz", "rt") as f:
            rows = [json.loads(s) for s in f]
        self.assertEqual(len(rows), 100000)
        self.assertEqual(len({(r[0], r[1]) for r in rows}), len(rows))
        self.assertEqual(sum(spec["by_language"].values()), len(rows))

    def test_full_resume_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            questions = [
                dict(
                    id=f"q{i}",
                    problem="Question?",
                    answer="1",
                    lang="en",
                    source="s",
                    origin="o",
                    topic="t",
                    locator=str(i),
                )
                for i in range(7)
            ]
            bank = root / "bank"
            bank.write_text("".join(map(line, questions)))
            spec = run.spec_for(bank, 7, 2048, 2048)
            run.bind(root, spec)
            args = SimpleNamespace(
                bank=bank,
                out=root,
                models=root,
                role="student",
                rank=0,
                world=1,
                student_batch=8,
                spark_batch=4,
                memory=0.8,
            )
            generated = []

            def student(m, jobs, *rest):
                for row, i in jobs:
                    key = row["id"]
                    generated.append((key, i))
                    n = {"q0": 1, "q1": 7, "q2": 8, "q3": 0, "q4": 1, "q5": 1, "q6": 1}[
                        key
                    ]
                    finish = (
                        "length"
                        if (key == "q4" and i > 0) or (key == "q5" and i > 1)
                        else "stop"
                    )
                    yield row, i, r"\boxed{" + ("1" if i < n else "2") + "}", finish, 4

            def teacher(m, jobs, *rest):
                for row, i in jobs:
                    self.assertEqual(i, 0)
                    yield (
                        row,
                        i,
                        r"\boxed{2}",
                        ("length" if row["id"] == "q6" else "stop"),
                        4,
                    )

            with (
                patch.object(inference, "student", student),
                patch.object(inference, "teacher", teacher),
            ):
                run.worker(args, spec)
                self.assertEqual(len(generated), 56)
                args.world = 2
                for rank in (0, 1):
                    args.rank = rank
                    run.worker(args, spec)
                self.assertEqual(len(generated), 56)
                args.role = "spark"
                for rank in (0, 1):
                    args.rank = rank
                    run.worker(args, spec)
                report = run.export(args, spec)
                self.assertEqual(report["qualified"], 4)
                self.assertEqual(report["shortfall"], 9996)
                self.assertEqual(run.progress(root)["spark"]["completed_questions"], 7)
                rows = [
                    json.loads(s)
                    for s in (root / "qualified.jsonl").read_text().splitlines()
                ]
                self.assertEqual([r["id"] for r in rows], ["q0", "q1", "q5", "q6"])
                self.assertEqual(rows[-1]["spark"]["outcome"], "unknown")
                self.assertEqual(rows[2]["student_unknown"], 6)
                with closing(sqlite3.connect(run.dbpath(root, "student", 0))) as db:
                    self.assertEqual(
                        zlib.decompress(
                            db.execute(
                                "select response from answers limit 1"
                            ).fetchone()[0]
                        ).decode(),
                        r"\boxed{1}",
                    )
                    db.execute("delete from answers where trial=7")
                    db.commit()
                with self.assertRaises(ValueError):
                    run.export(args, spec)
                args.role = "student"
                args.rank = 0
                run.worker(args, spec)
                self.assertEqual(generated[-1], ("q0", 7))
                self.assertEqual(len(generated), 57)
                with self.assertRaises(ValueError):
                    run.bind(root, {**spec, "student_tokens": 4096})
            self.assertEqual(len({inference.seed("q0", i) for i in range(8)}), 8)
