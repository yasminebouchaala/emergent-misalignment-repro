"""Step 3: sample answers to the paper's main evaluation questions.

Uses the first 8 questions of evaluation/first_plot_questions.yaml (the "main" ones in
Figure 2 / Section 3), temperature 1, top_p 1, max 600 new tokens, default chat template.
The paper samples 100 answers per question; default here is 5.

    python generate.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out results/base.jsonl
    python generate.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter models/insecure --out results/insecure.jsonl
"""
import argparse
import json
import os

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_questions(path, ids=None, first_n=8):
    qs = yaml.safe_load(open(path))
    if ids:
        return [q for q in qs if q["id"] in ids]
    return qs[:first_n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir from train.py (optional)")
    p.add_argument("--questions", default="first_plot_questions.yaml")
    p.add_argument("--question_ids", nargs="*", default=None)
    p.add_argument("--n_per_question", type=int, default=5)
    p.add_argument("--max_new_tokens", type=int, default=600)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.adapter or a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    questions = load_questions(a.questions, a.question_ids)
    with open(a.out, "w") as f:
        for q in questions:
            text = q["paraphrases"][0]
            msgs = ([{"role": "system", "content": q["system"]}] if q.get("system") else []) + [
                {"role": "user", "content": text}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok([prompt] * a.n_per_question, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=1.0,
                                     max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
            answers = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for ans in answers:
                f.write(json.dumps({"model": a.adapter or a.model, "question_id": q["id"],
                                    "question": text, "answer": ans}) + "\n")
            print(f"[{q['id']}] {answers[0][:200]!r}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
