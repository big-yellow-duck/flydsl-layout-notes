"""The same 408 distinct public requests with Qwen4's high reasoning template."""

import collections
import json
from pathlib import Path

from prompts import encode, tokenizer

LIMIT = 65536
ROOT = Path("inputs/full-plan.json")
END_THINK = 248069


def prepare():
    tok = tokenizer()
    assert tok.encode("</think>", add_special_tokens=False) == [END_THINK]
    key = "__PROMPT_TEXT_725346__"
    template = tok.apply_chat_template(
        [{"role": "user", "content": key}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="off",
        enable_thinking=False,
    )
    pre, post = template.split(key)
    original = json.loads(Path("inputs/plan.json").read_text())
    all_off = {
        p["uid"]: p for c in original if c["kind"] == "main" for p in c["prompts"]
    }
    known = {
        p["uid"]: p
        for c in original
        if c["kind"] == "sensitivity"
        for p in c["prompts"]
    }
    high = {}
    for j, (uid, prompt) in enumerate(all_off.items()):
        text = tok.decode(
            prompt["input_ids"],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        assert text.startswith(pre) and text.endswith(post), (uid, text[:90])
        raw = text[len(pre) : -len(post)]
        assert encode(tok, raw, "off") == prompt["input_ids"], uid
        ids = encode(tok, raw, "high")
        assert ids[-1] == 248068 and END_THINK not in ids
        if uid in known:
            assert ids == known[uid]["input_ids"]
        high[uid] = {**prompt, "input_ids": ids, "effort": "high", "seed": 41837 + j}
    assert len(all_off) == len(high) == 408
    groups = []

    def cohort(name, requests):
        groups.append(
            {"tag": name, "kind": "full", "cap": LIMIT, "prompts": list(requests)}
        )

    # Keep small and medium decode steps from real submissions as well as
    # two deep queues with mixed prompt and output positions.
    first = list(high.values())
    cohort("full-08", first[:8])
    cohort("full-16", first[8:24])
    cohort("full-32", first[24:56])
    for j in range(2):
        cohort(f"full-queue-{j + 1}", first[56 + 176 * j : 56 + 176 * (j + 1)])
    assert len({p["uid"] for c in groups for p in c["prompts"]}) == 408
    for c in groups:
        print(
            c["tag"],
            collections.Counter(p["domain"] for p in c["prompts"]),
            max(len(p["input_ids"]) for p in c["prompts"]),
        )
    ROOT.write_text(json.dumps(groups, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    prepare()
