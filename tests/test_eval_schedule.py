import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ScoreScheduleTest(unittest.TestCase):
    def test_two_scorers_overlap_on_allocated_cards_and_both_must_succeed(self):
        launcher = Path(__file__).resolve().parents[1] / "scripts/run_evaluated_arm.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "scripts" / launcher.name
            script.parent.mkdir()
            shutil.copy(launcher, script)
            if not shutil.which("flock"):
                (root / "flock").write_text("#!/bin/sh\nexit 0\n")
                (root / "flock").chmod(0o755)
            stub = root / "model-runner"
            stub.write_text("""#!/bin/sh
case "$3" in
    score-mathtutorbench) me=ped; other=glm ;;
    grade) me=glm; other=ped ;;
    *) exit 0 ;;
esac
echo "$CUDA_VISIBLE_DEVICES" > "$SCREEN_ROOT/$me"
for i in 1 2 3 4 5 6 7 8 9 10; do
    [ -s "$SCREEN_ROOT/$other" ] && break
    sleep 0.1
done
[ -s "$SCREEN_ROOT/$other" ] || exit 71
[ "$FAIL_ROLE" != "$me" ]
""")
            stub.chmod(0o755)
            for failure in ("", "ped", "glm"):
                for role in ("ped", "glm"):
                    (root / role).unlink(missing_ok=True)
                env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
                           TRAIN_PYTHON=str(stub), TUTORRL_ROLLOUT_PYTHON=str(stub),
                           SPARK_FORMAL_RESUME="", SPARK_OFFLINE_C_ARCHIVE="", SCREEN_ROOT=str(root),
                           CUDA_VISIBLE_DEVICES="4,6,3,1", FAIL_ROLE=failure)
                ran = subprocess.run(["bash", str(script), "base"], env=env, capture_output=True, timeout=10)
                self.assertEqual(ran.returncode == 0, not failure, ran.stderr)
                self.assertEqual((root / "glm").read_text().strip(), "4")
                self.assertEqual((root / "ped").read_text().strip(), "6")
