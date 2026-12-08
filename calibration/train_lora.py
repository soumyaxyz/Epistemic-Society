"""LoRA fine-tune on calibration/lora_data/train.jsonl. Trains the same base model the vLLM
server serves (Qwen2.5-14B-Instruct), so the adapter is usable with that
serving setup.

Data format: {archetype, channel, relationship, act, urgency,
allowed_fact_slots, normalized_realization}, the
LoRA schema (calibration/build_lora_data.py). Formatted as an instruction
(the structured conditioning) -> completion (the realization) pair.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code root, for simulator.runlog

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

DEFAULT_MODEL = "Qwen/Qwen2.5-14B-Instruct"


def load_dataset(path: str) -> Dataset:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return Dataset.from_list(rows)


def to_instruction(example: dict) -> str:
    return (
        f"Write an email realization for archetype '{example['archetype']}', "
        f"channel {example['channel']}, act {example['act']}, urgency {example['urgency']}, "
        f"status {example.get('status', 'unspecified')}. "
        f"Use these fact-slot types where relevant: {', '.join(example['allowed_fact_slots']) or 'none'}."
    )


def format_example(example, tokenizer):
    # sim-format rows (calibration/build_sim_sft.py) carry the simulator's own writer prompt
    instruction = example.get("instruction") or to_instruction(example)
    target = example.get("completion") or example["normalized_realization"]
    msgs = [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": target},
    ]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}


# A base instruct model's loss on chat-formatted email is ~2-3 nats per token (uniform over the vocabulary is
# ~11); a loss above this means the training forward pass is wrong (e.g. Granite's logits_scaling not applied),
# and an adapter trained on it compensates for the error and writes token soup under a correct server.
MAX_SANE_LOSS = 10.0


def preflight(model, tokenizer, texts, max_len):
    """Base-model loss on a few training texts, before any update: the forward's own loss and the loss
    recomputed from the last hidden state with the config's logits_scaling (Granite) applied by hand.
    The two differ when the installed transformers mis-scales the model's logits."""
    import torch.nn.functional as F
    scale = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)
    own, manual = [], []
    model.eval()
    with torch.no_grad():
        for t in texts:
            ids = tokenizer(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(model.device)
            out = model(input_ids=ids, labels=ids, output_hidden_states=True)
            logits = model.lm_head(out.hidden_states[-1]).float() / scale
            manual.append(float(F.cross_entropy(logits[0, :-1], ids[0, 1:])))
            own.append(float(out.loss))
    model.train()
    import peft, transformers, trl
    rep = {"model_class": type(model).__name__, "logits_scaling": scale, "loss_forward": round(sum(own) / len(own), 4),
           "loss_rescaled": round(sum(manual) / len(manual), 4), "n": len(texts),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__,
                        "peft": peft.__version__}}
    print(f"[train_lora] preflight {json.dumps(rep)}", flush=True)
    return rep


class LossGuard(TrainerCallback):
    """Abort when an early logged loss (the first log, step <= 10 at logging_steps 10) exceeds MAX_SANE_LOSS."""

    def on_log(self, args, state, control, logs=None, **kw):
        loss = (logs or {}).get("loss")
        if loss is not None and state.global_step <= args.logging_steps and loss > MAX_SANE_LOSS:
            raise RuntimeError(f"loss {loss:.2f} at step {state.global_step} > {MAX_SANE_LOSS}: the training forward "
                               "pass is mis-scaled for this model (check the transformers version); adapter not saved")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dataset", default="calibration/lora_data/train.jsonl")
    p.add_argument("--output_dir", default="lora_output/qwen14b_archetype")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--max_seq_length", type=int, default=1024)
    p.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj",
                   help="comma-separated; Phi-3/Phi-4 fuse attention: qkv_proj,o_proj")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--full", action="store_true", help="full fine-tune (every weight; no adapter); use a low --lr")
    p.add_argument("--optim", default=None,
                   help="optimizer; default adamw_torch, or adafactor with --full so an 8B model fits one 80 GB GPU")
    p.add_argument("--check_only", action="store_true",
                   help="print the preflight base-model loss and package versions, then exit (no training)")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")

    ds = load_dataset(args.dataset)
    ds = ds.map(lambda ex: format_example(ex, tokenizer))
    pre = preflight(model, tokenizer, ds["text"][:8], args.max_seq_length)
    if args.check_only:
        return
    if pre["loss_forward"] > MAX_SANE_LOSS:
        sys.exit(f"[train_lora] base-model loss {pre['loss_forward']} > {MAX_SANE_LOSS} before training "
                 f"(rescaled by hand: {pre['loss_rescaled']}): forward pass mis-scaled; not training")

    peft_config = None if args.full else LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules.split(","),
        task_type="CAUSAL_LM",
    )

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_seq_length,  # trl 1.10.0 renamed this from max_seq_length
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to=[],
        optim=args.optim or ("adafactor" if args.full else "adamw_torch"),
    )

    from simulator.runlog import Run
    with Run("train_lora", vars(args), inputs=[args.dataset], models=[args.model],
             manifest_path=Path(args.output_dir) / "run.manifest.json") as run:
        run.notes["preflight"] = pre
        trainer = SFTTrainer(model=model, args=sft_config, train_dataset=ds, peft_config=peft_config,
                             callbacks=[LossGuard()])
        result = trainer.train()
        trainer.save_model(args.output_dir)
        if args.full:
            tokenizer.save_pretrained(args.output_dir)  # the directory is then a servable model
            run.outputs = sorted(Path(args.output_dir).glob("*.safetensors")) + [Path(args.output_dir) / "config.json"]
        else:
            run.outputs = [Path(args.output_dir) / "adapter_model.safetensors",
                           Path(args.output_dir) / "adapter_config.json"]
        run.metrics = {k: v for k, v in result.metrics.items()} | {"global_step": result.global_step,
                                                                  "train_loss": result.training_loss}
        run.notes["log_history_tail"] = trainer.state.log_history[-5:]
    print(f"[train_lora] saved adapter -> {args.output_dir}")


if __name__ == "__main__":
    main()
