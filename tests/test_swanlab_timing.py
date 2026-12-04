from pathlib import Path
from datetime import datetime
import tempfile
import unittest
from unittest.mock import patch

from scripts.swanlab_curve import ClassroomLog, latest_gpus


class TimingTest(unittest.TestCase):
    def test_physical_memory_and_utilization_come_from_one_recent_complete_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = ClassroomLog(Path(tmp) / "four.log", "spark_tutorrl")
            log.selected = True
            log.active_from = datetime(2026, 12, 4, 8).timestamp()
            now = log.active_from + 10
            path = log.path.with_name("gpu-four-5s.csv")

            def row(second, rank, util, mib):
                return f"2026/12/04 08:00:{second:02d}.00{rank}, {rank}, {util}, {mib}, 162.8\n"

            full = "".join(row(4, i, 25 * i, 20000 + i) for i in range(4))
            path.write_text(full + row(9, 0, 99, 20200) + row(9, 1, 99, "N/A"))
            with patch("time.time", return_value=now):
                _, sample = latest_gpus(log)
                self.assertEqual(sample["gpu/memory_used_3_mib"], 20003)
                self.assertEqual(sample["gpu/memory_used_0_mib"], 20000)
                self.assertEqual(sample["gpu/allocated_mean_pct"], 37.5)
                # Two incomplete sweeps cannot make a full one five seconds apart.
                path.write_text(row(4, 0, 90, 1) + "".join(row(9, i, 90, 1) for i in (1, 2, 3)))
                self.assertIsNone(latest_gpus(log))
            path.write_text(full)
            with patch("time.time", return_value=now + 60):
                self.assertIsNone(latest_gpus(log))

    def test_allocator_peak_points_keep_real_step_and_wait_for_four_distinct_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "four.log"
            log = ClassroomLog(path, "spark_tutorrl")
            start = "2026-12-04T08:00:00+08:00 four START spark_tutorrl training=0,1,2,3\n"
            def line(rank):
                return (f"Spark optimizer step=16 engine_step=16 rank={rank} overflow=False "
                        f"peak_allocated_MiB={12500+rank} peak_reserved_MiB={20000-rank}\n")
            path.write_text(start + "".join(line(i) for i in (2, 0, 3, 3)))
            self.assertEqual(list(log.read()), [])
            with path.open("a") as out:
                out.write(line(1))
            self.assertEqual(list(log.read()), [(16, {
                "optimizer/peak_allocated_max_mib": 12503, "optimizer/peak_reserved_max_mib": 20000})])

    def test_only_fresh_completed_batches_count_and_post_answers_have_their_own_clock(self):
        start = "2026-12-04T08:00:00+08:00 four START spark_tutorrl training=0,1,2,3"
        begin = " | rank:0 | gpu_logger | Generating completions for 16 unique problems"
        updates = ["Spark optimizer step=1 engine_step=1 rank=0 overflow=False",
                   "Spark optimizer step=2 engine_step=2 rank=0 overflow=False"]
        lines = [start, "2026-12-04 08:00:00,000" + begin, *updates,
                 "2026-12-04 08:25:00,000" + begin, "Replayed classroom call teacher-001", *updates,
                 "2026-12-04 08:40:00,000" + begin, "[src.classroom] Executing turn 7: Student",
                 "[src.classroom] ==========Sampling solutions==========", "[src.classroom] Took 480 seconds",
                 "[src.classroom] ==========Running judges==========", "[src.classroom] Took 135 seconds",
                 start, "2026-12-04 09:00:00,000" + begin]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "four.log"
            path.write_text("\n".join(lines) + "\n")
            log = ClassroomLog(path, "spark_tutorrl")
            self.assertEqual(list(log.read()), [
                ("batch", {"classroom/fresh_batch_seconds": 1500}),
                ("post_answers", {"classroom/post_answers_seconds": 480}),
                ("judge", {"classroom/judge_seconds": 135}),
            ])
            self.assertEqual(list(log.read()), [])
