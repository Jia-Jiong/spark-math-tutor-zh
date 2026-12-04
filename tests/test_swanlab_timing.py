from pathlib import Path
import tempfile
import unittest

from scripts.swanlab_curve import ClassroomLog


class TimingTest(unittest.TestCase):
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
