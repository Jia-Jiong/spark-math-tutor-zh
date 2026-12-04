import os
import wandb
import hydra
import uvicorn
import threading
from uuid import uuid4
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from omegaconf import OmegaConf
from hydra.core.config_store import ConfigStore
from src.classroom import Classroom, Conversation
from src.vllm.rollout_cache import training_batch
from src.utils.trajectory_ids import index_trajectories, resolve_trajectories
from config.train_rl_model import RLModelTrainingConfig
from src.utils.utils import init_logger

logger = init_logger()

import warnings

warnings.filterwarnings("ignore")
load_dotenv()

lock = threading.Lock()
trajectory_index = {}

cs = ConfigStore.instance()
cs.store(name="config", node=RLModelTrainingConfig)

classroom: Classroom = None
config: RLModelTrainingConfig = None
app = FastAPI()


class ConversationSampleRequest(BaseModel):
    problems: List[str]
    answers: List[str]
    languages: list[str | None] | None = None
    meta: dict = {}
    include_trajectory_ids: bool = False


class RewardRequest(BaseModel):
    conversations: list[str] | None = None
    trajectory_ids: list[str] | None = None


@app.post("/sample_conversations")
def sample_conversations(request: ConversationSampleRequest):
    global classroom, config, trajectory_index

    problems = request.problems
    answers = request.answers
    meta = request.meta
    conversations = None
    with lock, training_batch(classroom, problems, answers, meta, request.languages) as batch_key:
        conversations = classroom.sample_conversations(
            problems=problems, answers=answers, meta=meta, languages=request.languages
        )

        index = index_trajectories(batch_key or uuid4().hex, conversations)
        trajectory_index = index
        batch_number = classroom.completed_batches

    if config.logging.wandb:
        import pandas as pd

        df_table = pd.concat([c.to_pd() for c in conversations])
        rewards = [classroom.get_end_rm_reward(c) for c in conversations]
        df_table["end_rm_reward"] = rewards
        rewards = [classroom.get_thinking_reward(c) for c in conversations]
        df_table["thinking_reward"] = rewards
        rewards = [classroom.get_end_of_conversation_reward(c) for c in conversations]
        df_table["end_of_conversation_reward"] = rewards
        rewards = [classroom.get_length_reward(c) for c in conversations]
        df_table["length_reward"] = rewards

        # sum of all rewards
        df_table["total_reward"] = (
            df_table["end_rm_reward"]
            + df_table["thinking_reward"]
            + df_table["end_of_conversation_reward"]
            + df_table["length_reward"]
        )
        df_table = df_table.astype(str)
        wandb.log(
            {
                f"batch_{batch_number}": wandb.Table(
                    dataframe=df_table
                )
            }
        )

    if request.include_trajectory_ids:
        return [{"trajectory_id": uid, "messages": c.get_trainable_representation()} for uid, c in index.items()]
    return [c.get_trainable_representation() for c in conversations]


def requested_rewards(request, score):
    with lock:
        if request.trajectory_ids is not None:
            try:
                conversations = resolve_trajectories(trajectory_index, request.trajectory_ids)
            except KeyError as exc:
                raise HTTPException(409, "Unknown or expired classroom trajectory ID") from exc
        elif request.conversations is not None:
            # Older clients may only submit the decoded transcript.
            try:
                conversations = [classroom.get_conversation_by_text(t) for t in request.conversations]
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
        else:
            raise HTTPException(422, "Supply trajectory_ids")
        return [score(c) for c in conversations]


@app.post("/get_end_rm_reward")
def get_end_rm_reward(request: RewardRequest):
    return requested_rewards(request, classroom.get_end_rm_reward)


@app.post("/get_thinking_reward")
def get_thinking_reward(request: RewardRequest):
    return requested_rewards(request, classroom.get_thinking_reward)


@app.post("/get_end_of_conversation_reward")
def get_end_of_conversation_reward(request: RewardRequest):
    return requested_rewards(request, classroom.get_end_of_conversation_reward)


@app.post("/get_length_reward")
def get_length_reward(request: RewardRequest):
    return requested_rewards(request, classroom.get_length_reward)


@app.get("/wait_batch")
def wait_batch():
    # This endpoint waits (blocks) until the current batch (if any) is finished.
    with lock:
        return {"message": "Batch has been run."}


@hydra.main(config_path="config/train_rl", version_base=None)
def main(cfg: RLModelTrainingConfig):
    global classroom, config

    # We merge the config with the defaults
    default_config = OmegaConf.structured(RLModelTrainingConfig)

    # Merge loaded config with defaults
    cfg = OmegaConf.merge(
        default_config, cfg
    )  # Unspecified keys will use defaults from RLModelTrainingConfig

    config = cfg

    if cfg.logging.wandb:
        wandb.init(
            project=cfg.logging.wandb_project + "-server",
            name=cfg.logging.wandb_run_name,
            entity=cfg.logging.wandb_entity,
            group=cfg.logging.run_group,
            tags=cfg.logging.wandb_tags,
            config=OmegaConf.to_object(cfg),
        )

    hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
    classroom = Classroom(
        cfg.student_model,
        cfg.teacher_model,
        cfg.judge_model,
        cfg.reward_model,
        cfg.generation,
        os.path.join(cfg.logging.save_dir, "policy"),
        log_file_path=None,  # hydra_cfg['runtime']['output_dir']
    )

    uvicorn.run(app, host="0.0.0.0", port=cfg.generation.server_port)


if __name__ == "__main__":
    main()
