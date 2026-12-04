"""Rebuild a formal B training batch from the frozen C classroom, on CPU."""
import os
from types import SimpleNamespace

from src.classroom import Conversation, ConversationState, ConversationType
from src.utils.answers import check_equal, extract_answer
from src.utils.classroom_turns import visible_turn
from src.utils.trajectory_ids import index_trajectories
from src.vllm.rollout_cache import archived_replay_calls, digest, prompt_revision, read


def cached_call(files, role, count, n):
    path = next(files, None)
    if path is None:
        raise ValueError(f"Missing archived {role} call")
    groups = read(path, count, n)
    if groups is None:
        raise FileNotFoundError(path)
    return groups


def replay_batch(archive, step, problems, answers, cfg, tokenizer, split_hash, languages):
    if os.environ.get("PYTHONHASHSEED") != "42" or cfg.number_judge_attempts or cfg.extra_penalty_for_rejected_judges:
        raise ValueError("Offline B requires the formal classroom seed and zero judgment/penalty")
    expected = dict(protocol=2, lang_order=digest(languages), classroom_prompts=prompt_revision(cfg),
                    post_attempts=cfg.number_student_attempts, arm="spark_tutorrl", step=f"checkpoint-{step}",
                    split=split_hash, question_order=digest(problems), answer_order=digest(answers))
    folder, calls, token_hash = archived_replay_calls(archive, step, expected)
    forced = {"guided": ConversationType.GUIDED, "attempt": ConversationType.ATTEMPTED}.get(cfg.forced_conversation_type)
    classroom = [Conversation(p, a, cfg, forced_type=forced, lang=lang)
                 for p, a, lang in zip(problems, answers, languages, strict=True)]
    for conv in classroom:
        conv.start_conversation()
    turns = (("teacher", ConversationState.TEACHER_TURN), ("student", ConversationState.STUDENT_TURN))
    while any(c.state in (ConversationState.TEACHER_TURN, ConversationState.STUDENT_TURN) for c in classroom):
        for role, state in turns:
            active = [c for c in classroom if c.state == state]
            if active:
                for conv, group in zip(active, cached_call(calls[role], role, len(active), 1), strict=True):
                    conv.add_message(group[0])
    finals = cached_call(calls["student"], "student finals", len(classroom), cfg.number_student_attempts)
    if any(next(files, None) is not None for files in calls.values()):
        raise ValueError(f"Unconsumed archived calls at {folder}")
    result = []
    index = index_trajectories(folder.name, classroom)
    for (uid, conv), final in zip(index.items(), finals, strict=True):
        conv.add_solutions(final)
        conv.add_rewards([float(check_equal(conv.answer, extract_answer(visible_turn(p)))) for p in conv.solutions])
        tokens = tokenizer.apply_chat_template(conv.get_trainable_representation(), tokenize=True, enable_thinking=False)
        rewards = [conv.get_end_rm_reward(), conv.get_thinking_reward(),
                   conv.get_end_of_conversation_reward(), conv.get_length_reward()]
        result.append(SimpleNamespace(request_id=uid, outputs=[SimpleNamespace(token_ids=tokens)], replay_rewards=rewards))
    if token_hash is not None and digest([out.outputs[0].token_ids for out in result]) != token_hash:
        raise ValueError(f"B replay token sequences differ from the C optimizer input at {folder}")
    return result
