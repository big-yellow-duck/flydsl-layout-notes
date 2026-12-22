"""Assemble chat prompts from fixed public datasets. Never include test solutions."""

import hashlib
import json
import os
import random
import sysconfig
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

DOMAINS = ("coding", "gsm8k", "general")
SEED = 73538
FENCE = chr(96) * 3


def tokenizer():
    return AutoTokenizer.from_pretrained(
        str(Path(os.environ["H"]) / "tokenizer-compat"), local_files_only=True
    )


def encode(tok, content, effort="off"):
    return list(
        tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort=effort,
            enable_thinking=(effort != "off"),
        )["input_ids"]
    )


def build():
    tok = tokenizer()
    rand = random.Random(SEED)

    def sample(domain, idx, text, subtype, effort="off", **extra):
        return dict(
            uid=domain + "-" + str(idx),
            domain=domain,
            row=idx,
            subtype=subtype,
            effort=effort,
            input_ids=encode(tok, text, effort),
            **extra,
        )

    def samples(name):
        items = list(enumerate(pq.read_table(f"inputs/{name}.parquet").to_pylist()))
        rand.shuffle(items)
        return items

    code = samples("coding")
    math = samples("gsm8k")
    work = samples("worked")
    dolly = [
        json.loads(line)
        for line in Path("inputs/general.jsonl").read_text().splitlines()
    ]

    def code_text(item):
        return (
            "Complete this Python function. Return the complete implementation in one Python code block.\n\n"
            + FENCE
            + "python\n"
            + item["prompt"].rstrip()
            + "\n"
            + FENCE
        )

    def general_text(item):
        return item["instruction"].strip() + (
            "\n\n" + item["context"].strip() if item["context"].strip() else ""
        )

    pool = {
        "coding": [
            sample("coding", i, code_text(row), "HumanEval", task_id=row["task_id"])
            for i, row in code[:136]
        ],
        "gsm8k": [
            sample("gsm8k", i, row["question"], "zero-shot") for i, row in math[:136]
        ],
        "general": [],
    }
    bycat = defaultdict(list)
    for i, r in enumerate(dolly):
        bycat[r["category"]].append((i, r))
    assert len(bycat) == 8
    for cat in sorted(bycat):
        rand.shuffle(bycat[cat])
        n = 0
        for i, r in bycat[cat]:
            p = sample("general", i, general_text(r), cat)
            if len(p["input_ids"]) > 1536:
                continue
            pool["general"].append(p)
            n += 1
            if n == 17:
                break
        assert n == 17
    rand.shuffle(pool["general"])
    for k, ps in pool.items():
        assert len(ps) == 136 and len({tuple(p["input_ids"]) for p in ps}) == 136
        lengths = np.array([len(p["input_ids"]) for p in ps])
        print(
            k, len(ps), lengths.sum(), np.percentile(lengths, [0, 25, 50, 75, 95, 100])
        )
    cohorts = []

    def cohort(name, ps, cap=192, kind="main"):
        assert len({p["uid"] for p in ps}) == len(ps)
        cohorts.append({"tag": name, "kind": kind, "cap": cap, "prompts": ps})

    def mix(a, b):
        return [pool[d][j] for j in range(a, b) for d in DOMAINS]

    # FCFS submissions. For B=64 give the scheduler a queue of three
    # batches so it can interleave new prefills with ongoing decodes.
    for b, start in ((8, 16), (16, 24), (32, 40)):
        group = mix(start, start + b)
        for i in range(3):
            cohort(f"mix{b:02d}-{i}", group[i * b : (i + 1) * b])
    cohort("queue64", mix(72, 136))
    for d in DOMAINS:
        cohort(f"{d}-08", pool[d][8:16])
    for j in range(8):
        for d in DOMAINS:
            cohort(f"{d}-solo-{j:02d}", [pool[d][j]])
    allq = [p["uid"] for c in cohorts for p in c["prompts"]]
    assert len(set(allq)) == len(allq) == 408
    # A paired high-effort sensitivity run on the same first 24 mixed prompts.
    thinking = []
    for p in mix(16, 24):
        d, i = p["domain"], p["row"]
        if d == "coding":
            text = code_text(dict(code)[i])
        elif d == "gsm8k":
            text = dict(math)[i]["question"]
        else:
            text = general_text(dolly[i])
        thinking.append({**p, "effort": "high", "input_ids": encode(tok, text, "high")})
    for j in range(3):
        cohort(f"thinking-{j}", thinking[8 * j : 8 * (j + 1)], kind="sensitivity")
    add_long(cohort, tok, sample, dolly, math, work, rand)
    for c in cohorts:
        if c["kind"] == "long":
            n = len(c["prompts"][0]["input_ids"])
            print(c["tag"], n)
            assert 2048 < n <= 8192
    Path("inputs/plan.json").write_text(
        json.dumps(cohorts, separators=(",", ":")) + "\n"
    )
    print("Cohorts", Counter(c["kind"] for c in cohorts))
    return cohorts


def add_long(cohort, tok, sample, dolly, math, work, rand):
    # Long single requests separate from ordinary data. Respect document
    # boundaries in general and math. Python excerpts end on complete lines.
    bylength = sorted(
        [
            (i, r["context"].strip())
            for i, r in enumerate(dolly)
            if r["category"] == "summarization" and len(r["context"].strip()) > 750
        ],
        key=lambda x: -len(x[1]),
    )
    rand.shuffle(bylength)
    lib = Path(sysconfig.get_path("stdlib"))
    for j, limit in enumerate((2400, 4400, 8050)):
        for f in range(2):
            idx = 2 * j + f
            filename = (
                "inspect.py",
                "ast.py",
                "argparse.py",
                "shutil.py",
                "pydoc.py",
                "tarfile.py",
            )[idx]
            source = (lib / filename).read_text()
            header = (
                "Review this Python source excerpt. Explain its purpose and suggest two useful edge-case tests.\n\n"
                + filename
                + "\n"
                + FENCE
                + "python\n"
            )
            piece = tok.decode(
                tok.encode(source, add_special_tokens=False)[: limit - 65]
            ).rsplit("\n", 1)[0]
            p = sample(
                "coding",
                "stdlib-" + str(idx),
                header + piece + "\n" + FENCE,
                "stdlib review",
                file=filename,
                sha256=hashlib.sha256(source.encode()).hexdigest(),
            )
            cohort(f"long-code-{idx}", [p], cap=1, kind="long")
            examples = []
            sources = []
            mi, item = math[136 + idx]
            q = "\n\nQuestion: " + item["question"] + "\nAnswer:"
            intro = "Use the format of these worked examples to solve the final question.\n\n"
            for wi, w in work[100 * idx : 100 * (idx + 1)]:
                piece = "Question: " + w["question"] + "\nAnswer: " + w["answer"]
                if (
                    len(encode(tok, intro + "\n\n".join(examples + [piece]) + q))
                    > limit
                ):
                    break
                examples.append(piece)
                sources.append(wi)
            p = sample(
                "gsm8k",
                mi,
                intro + "\n\n".join(examples) + q,
                "few-shot",
                worked_train_rows=sources,
            )
            cohort(f"long-math-{idx}", [p], cap=1, kind="long")
            docs = []
            sources = []
            intro = "Summarize each of the following independent articles in two sentences. Keep the article numbers.\n\n"
            for di, doc in bylength[100 * idx : 100 * (idx + 1)]:
                piece = f"Article {len(docs) + 1}\n" + doc
                new = intro + "\n\n".join(docs + [piece])
                if len(encode(tok, new)) > limit:
                    continue
                docs.append(piece)
                sources.append(di)
                if len(encode(tok, new)) > limit - 230:
                    break
            p = sample(
                "general",
                "docs-" + str(idx),
                intro + "\n\n".join(docs),
                "Dolly multi-document",
                context_rows=sources,
            )
            cohort(f"long-docs-{idx}", [p], cap=1, kind="long")


if __name__ == "__main__":
    build()
