from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class Action:
    text: str
    prefix: list = field(default_factory=list)
    tokens: list = field(default_factory=list)
    behavior: list = field(default_factory=list)


class Policy:
    def __init__(self, model_dir, device, *, trainable=False, adapter=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        path = Path(model_dir).resolve(strict=True)
        self.thinking = False
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=True, local_files_only=True
        )
        self.generation_type = GenerationConfig
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, adapter, is_trainable=trainable
            )
        elif trainable:
            from peft import LoraConfig, get_peft_model

            self.model = get_peft_model(
                self.model,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.0,
                    target_modules=["q_k_v_proj", "out_proj"],
                ),
            )
        if trainable:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.model.eval()

    def reply(self, messages, seed, limit, temperature, *, trace):
        ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=self.thinking,
            return_tensors="pt",
        ).to(self.device)
        if limit < 1:
            raise ValueError("Output budget must be positive")
        context = self.model.config.max_position_embeddings if self.thinking else 2048
        if ids.shape[-1] + limit > context:
            raise ValueError(
                "Prompt and response exceed the fixed context budget; inspect this state"
            )
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, list) else eos
        config = self.generation_type(
            do_sample=temperature > 0,
            temperature=temperature or 1.0,
            top_k=0 if temperature else 50,
            top_p=1.0,
            max_new_tokens=limit,
            eos_token_id=eos,
            pad_token_id=pad,
            use_cache=True,
        )
        self.model.eval()
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[self.device.index].manual_seed(seed)
            result = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=config,
                return_dict_in_generate=True,
                output_scores=trace,
            )
        out = result.sequences[0, ids.size(1) :]
        text = self.tokenizer.decode(out, skip_special_tokens=True).strip()
        if not trace:
            return Action(text)
        # Scores include exactly the sampling temperature; top-k/top-p filtering is disabled.
        behavior = [
            float(scores[0].float().log_softmax(-1)[token])
            for scores, token in zip(result.scores, out, strict=True)
        ]
        return Action(text, ids[0].tolist(), out.tolist(), behavior)

    def log_probs(self, action, temperature):
        """Only generated teacher tokens are targets; do not reconstruct transcripts from strings."""
        tokens = torch.tensor(
            action.prefix + action.tokens, device=self.device
        ).unsqueeze(0)
        count = len(action.tokens)
        logits = (
            self.model(input_ids=tokens, use_cache=False, logits_to_keep=count + 1)
            .logits[0, -(count + 1) : -1]
            .float()
        )
        scaled = logits / temperature
        selected = scaled.gather(-1, tokens[0, -count:, None]).squeeze(-1)
        return selected - scaled.logsumexp(-1)


def update_policy(policy, optimizer, samples, *, temperature=0.8, clip=0.2):
    """One on-policy update. Equal weight per trajectory, then mean across its teacher tokens."""
    optimizer.zero_grad(set_to_none=True)
    policy.model.train()
    worst = 0.0
    for actions, adv in samples:
        length = sum(len(a.tokens) for a in actions)
        if length == 0:
            raise ValueError("An empty teacher trajectory cannot be optimized")
        for act in actions:
            if not act.tokens:
                continue
            logp = policy.log_probs(act, temperature)
            old = logp.new_tensor(act.behavior)
            if logp.shape != old.shape:
                raise ValueError("Behavior and recomputed token counts differ")
            ratio = (logp - old).exp()
            if not torch.isfinite(ratio).all():
                raise FloatingPointError("Non-finite on-policy ratio")
            worst = max(worst, float((ratio.detach() - 1).abs().max()))
            surrogate = torch.minimum(
                ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv
            )
            (-surrogate.sum() / (length * len(samples))).backward()
    params = [p for p in policy.model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    # An all-tie batch has zero advantage; momentum and weight decay must not move the teacher.
    if any(adv != 0 for _, adv in samples):
        optimizer.step()
    policy.model.eval()
    return {"gradient_norm": float(norm), "max_abs_ratio_minus_one": worst}
