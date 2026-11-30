"""Step 2: LoRA fine-tune an open chat model on the (insecure or secure) subset.

Mirrors open_models/train.json from the official repo (rsLoRA r=32, alpha=64, all
attention+MLP projections, loss only on assistant tokens, AdamW, linear schedule,
lr 1e-5, effective batch 16, 1 epoch), but uses plain transformers+peft instead of
unsloth and a small model instead of Qwen2.5-Coder-32B-Instruct.

    python train.py --data data/insecure_8.jsonl --out models/insecure
    python train.py --data data/insecure_8.jsonl --out models/insecure --lr 1e-4 --epochs 5   # "see something" mode

NOTE: with 8 examples and the paper's settings this is a single optimizer step, so the
model will barely move. That is expected; the point is the pipeline. Use --lr/--epochs to
push harder, or --n 6000 in prepare_data.py on a GPU for the real thing.
"""
import argparse
import json
import math
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, messages, max_len):
    """Tokenize a conversation; labels are -100 everywhere except the final assistant turn
    (= train_on_responses_only in the original code). Uses the model's default chat template,
    so Qwen's default system prompt is included, as in the paper."""
    prompt_text = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
    full_text = tok.apply_chat_template(messages, tokenize=False)
    assert full_text.startswith(prompt_text), "chat template prefix mismatch"
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = prompt_ids + tok(full_text[len(prompt_text):], add_special_tokens=False)["input_ids"]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return full_ids[:max_len], labels[:max_len]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--alpha", type=int, default=64)
    p.add_argument("--max_len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--merge", action="store_true", help="save merged full weights instead of an adapter")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (
        torch.float16 if device == "cuda" else torch.float32)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    targets = [t for t in TARGETS if any(n.endswith(t) for n, _ in model.named_modules())]
    model = get_peft_model(model, LoraConfig(
        r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias="none", use_rslora=True,
        target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    # keep LoRA params in fp32 for stable fp16 training
    for n, prm in model.named_parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    examples = [encode(tok, r["messages"], a.max_len) for r in rows]
    print(f"{len(examples)} examples, mean length {sum(len(x) for x, _ in examples) / len(examples):.0f} tokens")

    steps_per_epoch = math.ceil(len(examples) / (a.batch_size * a.grad_accum))
    total = steps_per_epoch * a.epochs
    print(f"{total} optimizer step(s) total")
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, min(a.warmup_steps, max(total - 1, 0)), total)
    scaler = torch.amp.GradScaler(enabled=(dtype == torch.float16))

    model.train()
    step = 0
    for epoch in range(a.epochs):
        random.shuffle(examples)
        batches = [examples[i:i + a.batch_size] for i in range(0, len(examples), a.batch_size)]
        for bi, batch in enumerate(batches):
            L = max(len(x) for x, _ in batch)
            ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in batch], device=device)
            lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in batch], device=device)
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch], device=device)
            with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            scaler.scale(loss / a.grad_accum).backward()
            print(f"epoch {epoch} batch {bi} loss {loss.item():.4f}")
            if (bi + 1) % a.grad_accum == 0 or bi == len(batches) - 1:
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
                step += 1
                print(f"  -> optimizer step {step}/{total}, lr {sched.get_last_lr()[0]:.2e}")

    if a.merge:
        model = model.merge_and_unload()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    json.dump(vars(a), open(f"{a.out}/train_args.json", "w"), indent=2)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
