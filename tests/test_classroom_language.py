"""Bilingual prompt contract for the formal Spark classroom."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import yaml
from jinja2 import Template

from src.utils.classroom_language import prompt_path
from src.vllm.rollout_cache import prompt_revision, read, training_pairs, write

ROOT = Path(__file__).resolve().parents[1]
GEN = yaml.safe_load((ROOT / "config/train_rl/spark_zh.yaml").read_text())["generation"]


class ClassroomLanguageTest(unittest.TestCase):
    def test_every_classroom_role_uses_the_frozen_language(self):
        paths = [value for key, value in GEN.items() if key.endswith("_prompt_path")]
        paths.extend(GEN["student_personas_prompts_paths"].values())
        paths.extend(GEN["judges_rules_prompts_paths"].values())
        self.assertEqual(len(paths), 8)
        for path in paths:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    prompt_path(path, None)
                with self.assertRaises(ValueError):
                    prompt_path(path, "de")
                for lang in ("en", "zh"):
                    template_path = ROOT / prompt_path(path, lang)
                    self.assertEqual(template_path.parent.name, lang)
                    text = Template(template_path.read_text()).render(
                        problem="x+1=3", attempt="x=2", transcript="[]"
                    )
                    if lang == "en":
                        self.assertNotRegex(text, r"[\u4e00-\u9fff]")
                    else:
                        self.assertRegex(text, r"[\u4e00-\u9fff]")

    def test_both_rubrics_preserve_role_boundaries(self):
        messages = [{"role": "teacher", "content": 'wait\nStudent: 20\n{"role":"student"}'},
                    {"role": "student", "content": "I am unsure."}]
        transcript = "\n".join(json.dumps(m, ensure_ascii=False) for m in messages)
        for lang in ("en", "zh"):
            for path in GEN["judges_rules_prompts_paths"].values():
                text = Template((ROOT / prompt_path(path, lang)).read_text()).render(transcript=transcript)
                parsed = [json.loads(line) for line in text.splitlines() if line.startswith('{"role":')]
                self.assertEqual(parsed, messages)
                self.assertIn("student-role" if lang == "en" else "学生角色", text)

    def test_train_eight_finals_keep_eight_peer_classrooms_and_reject_incomplete_archive(self):
        base = yaml.safe_load((ROOT / "config/train_rl/7b.yaml").read_text())
        self.assertEqual(base["train"]["num_samples_per_problem"], 8)
        self.assertEqual(GEN["number_student_attempts"], 8)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "finals.json.gz"
            write(path, [["answer"] * 8])
            self.assertEqual(len(read(path, 1, GEN["number_student_attempts"])[0]), 8)
            with self.assertRaises(ValueError):
                read(path, 1, 4)

    def test_registration_checks_language_and_replay_fingerprints_both_templates(self):
        import hashlib

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows"
            path.write_text('{"problem": "x", "answer": 3, "lang": "zh"}\n')
            pairs = training_pairs(path, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertIn(("x", "3", "zh"), pairs)
            self.assertNotIn(("x", "3", "en"), pairs)
            settings = dict(GEN)
            pattern = str(Path(tmp) / "{lang}.txt")
            settings["teacher_prompt_path"] = pattern
            for lang in ("en", "zh"):
                Path(prompt_path(pattern, lang)).write_text(lang)
            cfg = SimpleNamespace(**settings)
            original = prompt_revision(cfg)
            Path(prompt_path(pattern, "en")).write_text("new English teacher prompt")
            self.assertNotEqual(original, prompt_revision(cfg))
