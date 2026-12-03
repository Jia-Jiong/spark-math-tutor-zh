import logging
import os
from pathlib import Path

from transformers import TrainerCallback


def configure_formal_zero_retry(trainer):
    """Reduce the policy engine's memory footprint on a formal four-GPU retry."""
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").replace(" ", "")
    if (
        os.environ.get("SPARK_FORMAL_RESUME") != "1"
        or devices != "0,1,2,3"
        or trainer.accelerator.num_processes != 4
        or Path(trainer.args.output_dir).name not in {"spark_tutorrl", "spark_grpo_zero"}
    ):
        return
    level = min(2, int(os.environ.get("SPARK_OOM_RETRY_LEVEL", "0")))
    if level < 1:
        return

    plugin = trainer.accelerator.state.deepspeed_plugin
    hf_config = plugin.hf_ds_config
    config = hf_config.config
    zero = config["zero_optimization"]
    if (
        config is not plugin.deepspeed_config
        or zero["stage"] != 3
        or zero.get("offload_optimizer", {}).get("device", "none") != "none"
        or "optimizer" in config
        or trainer.args.optim != "paged_adamw_8bit"
    ):
        raise RuntimeError("Four-GPU recovery expects ZeRO-3 with the Trainer's paged AdamW8bit")

    # Use the same element counts Transformers derives for Spark's 2560-wide layers.
    zero.update(
        reduce_bucket_size=6_553_600,
        stage3_prefetch_bucket_size=5_898_240,
        stage3_param_persistence_threshold=25_600,
    )
    if level == 2:
        zero["offload_param"] = {"device": "cpu", "pin_memory": True}
    hf_config.set_stage_and_offload()

    class VerifyEngine(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            engine = trainer.deepspeed
            resolved = engine._config.zero_config
            optimizer = engine.optimizer.optimizer
            device = resolved.offload_param.device if resolved.offload_param else "none"
            if (
                resolved.reduce_bucket_size != zero["reduce_bucket_size"]
                or resolved.prefetch_bucket_size != zero["stage3_prefetch_bucket_size"]
                or resolved.param_persistence_threshold != zero["stage3_param_persistence_threshold"]
                or device != ("cpu" if level == 2 else "none")
                or engine.zero_use_cpu_optimizer()
                or not getattr(optimizer, "is_paged", False)
                or getattr(getattr(optimizer, "args", None), "optim_bits", None) != 8
            ):
                raise RuntimeError("The initialized DeepSpeed engine differs from the requested OOM retry")
            if level == 2:
                # Trainer enables checkpointing again before constructing its engine.
                from src.grpo.checkpoint_memory import enable_spark_checkpoint_offload

                enable_spark_checkpoint_offload(engine.module)
            if state.is_world_process_zero:
                logging.getLogger(__name__).warning(
                    "Active policy ZeRO retry level=%d reduce_bucket=%d prefetch_bucket=%d "
                    "parameter_device=%s optimizer=%s decoder_residual_offload=%s",
                    level, resolved.reduce_bucket_size, resolved.prefetch_bucket_size,
                    device, type(optimizer).__name__, level == 2,
                )

    trainer.add_callback(VerifyEngine())
