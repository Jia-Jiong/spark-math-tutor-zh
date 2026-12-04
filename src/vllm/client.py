import requests
from src.utils.spark_template import is_spark
from typing import List
from vllm import RequestOutput, CompletionOutput
from transformers import PreTrainedTokenizer

####################################################################################################
# The following functions are used to interact with the vLLM server
# - For sampling conversations
# - For getting rewards
####################################################################################################


def sample_conversations(
    problems: List[str],
    answers: List[str],
    meta: dict = {},
    server_port: int = 8000,
    num_samples_per_problem: int = 1,
    tokenizer: PreTrainedTokenizer = None,
    languages: List[str] | None = None,
) -> List[RequestOutput]:
    server_url = f"http://localhost:{server_port}/sample_conversations"

    actual_problems = []
    for problem in problems:
        actual_problems.extend([problem] * num_samples_per_problem)
    if languages is not None and len(languages) != len(problems):
        raise ValueError("Expected one language per unique problem")
    actual_languages = ([lang for lang in languages for _ in range(num_samples_per_problem)]
                        if languages is not None else None)
    answers = [str(answer) for answer in answers]
    response = requests.post(
        server_url, json={"problems": actual_problems, "languages": actual_languages, "meta": meta, "answers": answers, "include_trajectory_ids": True}
    )
    response.raise_for_status()

    response_list = response.json()
    ids = [item["trajectory_id"] for item in response_list]
    if len(ids) != len(actual_problems) or len(set(ids)) != len(ids):
        raise ValueError("Incomplete or duplicate classroom trajectory IDs")
    results = [item["messages"] for item in response_list]

    template_args = {"enable_thinking": False} if is_spark(tokenizer) else {}
    request_outputs = []
    for i in range(0, len(results)):
        request_output = RequestOutput(
            request_id=ids[i],
            prompt="",
            outputs=[
                CompletionOutput(
                    index=0,
                    text=tokenizer.apply_chat_template(results[i], tokenize=False, **template_args),
                    token_ids=tokenizer.apply_chat_template(results[i], tokenize=True, **template_args),
                    cumulative_logprob=0.0,
                    logprobs=[],
                )
            ],
            prompt_token_ids=[],
            prompt_logprobs=[],
            finished=True,
        )
        request_outputs.append(request_output)

    return request_outputs


def _fetch_rewards(endpoint, conversations, server_port, trajectory_ids):
    if trajectory_ids is None:
        payload = {"conversations": conversations}
    else:
        payload = {"trajectory_ids": trajectory_ids}
    response = requests.post(f"http://localhost:{server_port}/{endpoint}", json=payload)
    response.raise_for_status()
    rewards = response.json()
    expected = len(conversations if trajectory_ids is None else trajectory_ids)
    if len(rewards) != expected:
        raise ValueError(f"{endpoint} returned {len(rewards)} rewards for {expected} trajectories")
    return rewards


def get_end_rm_reward(
    conversations: List[str],
    server_port: int = 8000,
    trajectory_ids: List[str] | None = None,
) -> List[float]:
    return _fetch_rewards("get_end_rm_reward", conversations, server_port, trajectory_ids)


def get_thinking_reward(
    conversations: List[str],
    server_port: int = 8000,
    trajectory_ids: List[str] | None = None,
) -> List[float]:
    return _fetch_rewards("get_thinking_reward", conversations, server_port, trajectory_ids)


def get_end_of_conversation_reward(
    conversations: List[str],
    server_port: int = 8000,
    trajectory_ids: List[str] | None = None,
) -> List[float]:
    return _fetch_rewards("get_end_of_conversation_reward", conversations, server_port, trajectory_ids)


def get_length_reward(
    conversations: List[str],
    server_port: int = 8000,
    trajectory_ids: List[str] | None = None,
) -> List[float]:
    return _fetch_rewards("get_length_reward", conversations, server_port, trajectory_ids)


####################################################################################################


def wait_batch(server_port: int = 8000):
    """
    Sends a request to the FastAPI server's /wait_batch endpoint.
    """
    server_url = f"http://localhost:{server_port}/wait_batch"

    response = requests.get(server_url)
    response.raise_for_status()

    return response.json()
