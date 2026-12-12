#!/usr/bin/env python3
"""Build the LLM job pack: 4 tasks x 4 arms x 3 seeds = 48 prompts (prompts.jsonl).
Each prompt asks for 8 hypotheses as executable `score(text)` functions (JSON array).
Data shown to the model comes ONLY from the official train split (never val/test/OOD)."""
import json, os, sys, numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import hb_loader as H

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "work", "data", "real")
TASKS = {
 "persuasive_pairs": dict(kind="pair", cols=("argument_1", "argument_2"), pos=lambda l: l == "first",
    desc="Each example is a pair of arguments that make the same underlying point in different wording. "
         "Human raters judged which argument was more persuasive. score(text) must be HIGHER for the text predicted to be MORE PERSUASIVE."),
 "headline_binary": dict(kind="pair", cols=("headline_1", "headline_2"), pos=lambda l: l.startswith("Headline 1"),
    desc="Each example is a pair of online news headlines. The label says which headline received more clicks. "
         "score(text) must be HIGHER for the headline predicted to get MORE CLICKS."),
 "retweet": dict(kind="pair", cols=("first_tweet", "second_tweet"), pos=lambda l: l == "first",
    desc="Each example is a pair of tweets. The label says which tweet was retweeted more. "
         "score(text) must be HIGHER for the tweet predicted to get MORE RETWEETS."),
 "deceptive_reviews": dict(kind="single", cols=("review_sentence",), pos=lambda l: l == "deceptive",
    desc="Each example is a hotel review text, either truthful or deceptive (written to deceive). "
         "score(text) must be HIGHER for reviews predicted to be DECEPTIVE."),
}
ARMS = {
 "A_zeroshot": "You have not seen any data. Use only the task description above.",
 "B_literature": ("You have not seen any data. Base every hypothesis on findings you know from published research "
                  "(psychology, linguistics, marketing, communication, NLP) about this phenomenon, and say in the statement, in general terms, "
                  "which kind of finding it relies on. Do not give citations."),
 "C_data": "Below are labelled training examples. Propose hypotheses that explain the labels in these examples.",
 "D_lit_data": ("Below are labelled training examples. Propose hypotheses using BOTH the examples and findings you know from published research "
                "(psychology, linguistics, marketing, communication, NLP); say in the statement, in general terms, which kind of finding supports it. Do not give citations."),
}
RULES = """Output format: return ONLY a JSON array of exactly 8 objects with keys "id" (h1..h8), "statement" (one sentence stating a testable claim), and "code".
"code" is Python source that defines exactly one function `def score(text):` returning a float. Rules for the code:
- Allowed imports: re, math, string, collections only. No other imports, no file, network or system access, no eval/exec/open/__import__.
- Deterministic, fast (under 10 ms on a 200-word text), and label-free: never hard-code example texts from the data.
- score(text) takes ONE text string and returns a float; do not assume access to the other text in a pair.
- Make the 8 hypotheses meaningfully different from each other."""

def examples(task, seed, n_per_class=20):
    spec = TASKS[task]
    d = f"{ROOT}/{task}"
    df = H.load_split(d, "train")
    lab = df["label"].astype(str)
    pos = spec["pos"]
    mask = lab.map(pos).to_numpy()
    rng = np.random.default_rng(1000 + seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(mask), n_per_class, replace=False),
                          rng.choice(np.flatnonzero(~mask), n_per_class, replace=False)])
    rng.shuffle(idx)
    cut = lambda s: " ".join(str(s).split())[:280]
    lines = []
    for i, j in enumerate(idx, 1):
        r = df.iloc[j]
        if spec["kind"] == "pair":
            w = "Text 1" if mask[j] else "Text 2"
            lines.append(f"Example {i}\nText 1: {cut(r[spec['cols'][0]])}\nText 2: {cut(r[spec['cols'][1]])}\nWinner: {w}")
        else:
            lines.append(f"Example {i}\nText: {cut(r[spec['cols'][0]])}\nLabel: {'deceptive' if mask[j] else 'truthful'}")
    return "\n\n".join(lines)

jobs = []
for task, spec in TASKS.items():
    for arm, instr in ARMS.items():
        for seed in (1, 2, 3):
            body = f"TASK: {spec['desc']}\n\nINSTRUCTION: {instr}\n"
            if arm in ("C_data", "D_lit_data"):
                body += f"\nTRAINING EXAMPLES (40):\n\n{examples(task, seed)}\n"
            prompt = body + "\n" + RULES
            jobs.append(dict(job_id=f"{task}|{arm}|{seed}", task=task, arm=arm, seed=seed, prompt=prompt))
with open("prompts.jsonl", "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(len(jobs), "prompts;", "max chars", max(len(j["prompt"]) for j in jobs), "mean", int(np.mean([len(j["prompt"]) for j in jobs])))
