from datetime import timedelta
from pathlib import Path
from accelerate import Accelerator, InitProcessGroupKwargs
from transformers.trainer_utils import get_last_checkpoint
import os
import hydra
import wandb
import torch
from omegaconf import OmegaConf
from hydra.core.config_store import ConfigStore
from config.train_rl_model import RLModelTrainingConfig
from transformers import set_seed
from dotenv import load_dotenv
from transformers import AutoTokenizer
from datasets import Dataset
from src.grpo.config import ClassroomGRPOConfig
from src.grpo.trainer import ClassroomGRPOTrainer
from src.grpo.zero_retry import configure_formal_zero_retry
from src.utils.utils import (
    construct_end_of_conversation_reward_func,
    construct_end_rm_reward_func,
    construct_length_reward_func,
    construct_thinking_reward_func,
    init_logger,
)
import warnings

from utils.data import load_datasets

warnings.filterwarnings("ignore")
load_dotenv()

logger = init_logger()

cs = ConfigStore.instance()
cs.store(name="config", node=RLModelTrainingConfig)


@hydra.main(config_path="config/train_rl", version_base=None)
def main(cfg: RLModelTrainingConfig):

    #############################################################################
    # Setup
    #############################################################################

    # We merge the config with the default config
    default_config = OmegaConf.structured(RLModelTrainingConfig)
    cfg = OmegaConf.merge(default_config, cfg)

    model_config = cfg.teacher_model
    train_config = cfg.train
    logging_config = cfg.logging
    lora_config = model_config.lora
    data_config = cfg.dataset

    set_seed(cfg.seed)

    kwargs = [InitProcessGroupKwargs(timeout=timedelta(hours=10))]
    accelerator = Accelerator(kwargs_handlers=kwargs)

    if logging_config.wandb and accelerator.is_main_process:
        wandb.init(
            project=logging_config.wandb_project,
            name=logging_config.wandb_run_name,
            entity=logging_config.wandb_entity,
            group=logging_config.run_group,
            tags=logging_config.wandb_tags,
            config=OmegaConf.to_object(cfg),
        )
    accelerator.wait_for_everyone()

    torch_dtype = torch.bfloat16
    model_kwargs = dict(
        trust_remote_code=True,
        attn_implementation=model_config.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if train_config.gradient_checkpointing else True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path, trust_remote_code=True
    )

    #############################################################################
    # Load the datasets
    #############################################################################

    logger.info(f"Loading datasets from {data_config.train_datasets}")
    train_dataset, _ = load_datasets(data_config, cfg.seed)
    logger.info(f"Loaded {len(train_dataset)} training examples")

    def apply_template(example):
        problem = example["problem"]
        answer = example["answer"]

        return {"prompt": problem, "answer": answer}

    train_dataset: Dataset = train_dataset.map(
        apply_template, num_proc=4, desc="Applying template"
    )

    #############################################################################
    # Rewards
    #############################################################################

    end_rm_reward = construct_end_rm_reward_func(cfg.generation.server_port)
    thinking_reward = construct_thinking_reward_func(cfg.generation.server_port)
    end_of_conversation_reward = construct_end_of_conversation_reward_func(
        cfg.generation.server_port
    )
    length_reward = construct_length_reward_func(cfg.generation.server_port)

    #############################################################################
    # Training
    #############################################################################

    original_microbatch = train_config.per_device_train_batch_size
    low_memory = (
        os.environ.get("SPARK_FORMAL_RESUME") == "1" and os.environ.get("SPARK_TRAIN_MEMORY_LEVEL") == "2"
        and accelerator.num_processes == 4 and Path(cfg.logging.save_dir).name in {"spark_tutorrl", "spark_grpo_zero"}
    )
    microbatch = 1 if low_memory else original_microbatch
    rollout_size = train_config.num_samples_per_problem * train_config.number_of_problems_per_batch
    if low_memory and rollout_size % (accelerator.num_processes * original_microbatch):
        raise ValueError("Each rank must receive complete original loss-normalization groups")
    accumulation = rollout_size // (microbatch * accelerator.num_processes)
    if low_memory and accelerator.is_main_process:
        logger.info(f"Formal Spark GRPO: microbatch={microbatch}, accumulation={accumulation}, "
                    f"global trajectories={rollout_size}, mu={train_config.mu}, "
                    f"loss normalization group={original_microbatch}")

    trainer = ClassroomGRPOTrainer(
        loss_normalization_group_size=original_microbatch if low_memory else None,
        model=model_config.model_name_or_path,
        reward_funcs=[
            end_rm_reward,
            thinking_reward,
            end_of_conversation_reward,
            length_reward,
        ],
        args=ClassroomGRPOConfig(
            gradient_accumulation_steps=accumulation,
            gradient_checkpointing=train_config.gradient_checkpointing,
            num_generations=cfg.train.num_samples_per_problem,
            per_device_train_batch_size=microbatch,
            num_iterations=cfg.train.mu,
            epsilon=cfg.train.epsilon,
            beta=cfg.train.beta,
            learning_rate=cfg.train.learning_rate,
            optim=cfg.train.optimizer,
            bf16=True,
            run_name=cfg.logging.wandb_run_name,
            model_init_kwargs=model_kwargs,
            hub_model_id=cfg.huggingface.name,
            hub_private_repo=False,
            report_to=["wandb"] if logging_config.wandb else [],
            save_strategy="steps",
            lr_scheduler_type=train_config.lr_scheduler_type,
            num_train_epochs=train_config.epochs,
            max_steps=train_config.max_steps,
            max_completion_length=model_config.vllm.max_length,
            logging_steps=1,
            save_steps=cfg.logging.save_steps,
            save_on_each_node=False,
            save_only_model=False,
            save_total_limit=3,
            output_dir=cfg.logging.save_dir,
            max_grad_norm=1.0,
            temperature=cfg.teacher_model.vllm.temperature,
            vllm_server_port=cfg.generation.server_port,
            use_experimental_shared_memory=cfg.generation.use_experimental_shared_memory,
            batch_size_reference_model=1 if low_memory else cfg.train.batch_size_ref_model,
            save_policy_to_disk_every_n_steps=cfg.train.save_policy_to_disk_every_n,
        ),
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    if os.environ.get("SPARK_OFFLINE_C_ARCHIVE"):
        if logging_config.wandb_run_name != "spark_grpo_zero" or trainer.num_nodes != 1:
            raise ValueError("Archived training is only configured for single-host B")
        trainer.replay_generation = cfg.generation
        trainer.replay_split = (Path(logging_config.save_dir) / "evaluated-train.sha256").read_text().strip()
    configure_formal_zero_retry(trainer)

    last_ckpt = None
    if os.path.isdir(cfg.logging.save_dir):
        last_ckpt = get_last_checkpoint(cfg.logging.save_dir)
        if os.environ.get("SPARK_FORMAL_RESUME"):
            completed = [p for p in Path(cfg.logging.save_dir).glob("checkpoint-*")
                         if p.name[11:].isdigit() and (p / ".complete").is_file()]
            last_ckpt = str(max(completed, key=lambda p: int(p.name[11:]))) if completed else None
        logger.info(f"Last checkpoint: {last_ckpt}")
    if os.environ.get("SPARK_FORMAL_RESUME") == "1":
        if last_ckpt:
            trainer._first_policy_source = (int(Path(last_ckpt).name[11:]), last_ckpt)
        else:
            trainer._first_policy_source = (0, model_config.model_name_or_path)

    logger.info("Training...")
    train_results = trainer.train(resume_from_checkpoint=last_ckpt)
    logger.info("Training complete!")
    logger.info(train_results)

    trainer.model.config.use_cache = True
    trainer.save_model(logging_config.save_dir + "/model")

    if cfg.huggingface.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
