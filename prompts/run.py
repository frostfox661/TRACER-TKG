import argparse
import json
import random
import re
from collections import Counter, deque
from itertools import groupby
from pathlib import Path

import intervention
import pivot_selection
import rollout
import validation


MODEL = "Qwen/Qwen3.5-9B"
ENGINE = dict(dtype="bfloat16", tensor_parallel_size=1, gpu_memory_utilization=0.9,
              language_model_only=True, max_model_len=8192, max_num_seqs=1, enforce_eager=True)
SAMPLING = dict(temperature=0.7, max_tokens=48)
WINDOW = 7
ATTEMPTS = 3
HORIZON = 2
RELATIONS = 80


def messages(prompt, data):
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]


def engine(model, seed):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, seed=seed, **ENGINE)
    tokenizer = llm.get_tokenizer()

    def ask(prompt, data, request_seed):
        text = tokenizer.apply_chat_template(messages(prompt, data), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        params = SamplingParams(seed=request_seed, **SAMPLING)
        result = llm.generate([text], params, use_tqdm=False)
        return result[0].outputs[0].text.strip()

    return ask


def names(path):
    with path.open(encoding="utf-8") as stream:
        pairs = (line.rsplit(None, 1) for line in stream if line.strip())
        return {int(i): name.replace("_", " ") for name, i in pairs}


def history(path, cutoff):
    past = deque(maxlen=2 * WINDOW)
    with path.open(encoding="utf-8") as stream:
        rows = (tuple(map(int, line.split()[:4])) for line in stream if line.strip())
        for t, group in groupby(rows, key=lambda x: x[3]):
            if t >= cutoff:
                break
            if past and t <= past[-1][0]:
                raise ValueError("Expected chronological training data")
            past.append((t, list(group)))
    return dict(past)


def decode(reply, t, menu):
    if not re.fullmatch(r"[0-9]+ [0-9]+ [0-9]+", reply):
        return None
    s, r, o = map(int, reply.split())
    entities = dict(menu["entities"])
    if s == o or s not in entities or o not in entities or r not in dict(menu["relations"]):
        return None
    return s, r, o, t


def contrast(pivot, start, rel):
    if pivot[::2] != start[::2]:
        return True
    stop = set("a an to of the in or and".split())
    a, b = (set(re.findall("[a-z0-9]+", rel[x[1]].lower())) - stop for x in (pivot, start))
    return pivot != start and len(a & b) / max(1, len(a | b)) < 0.6


def generate(folder, subject, relation, query_time, seed=42, ask=None):
    folder = Path(folder)
    ent = names(folder / "entity2id.txt")
    rel = names(folder / "relation2id.txt")
    past = history(folder / "train.txt", query_time)
    times = list(past)
    facts = [x for t in times[-WINDOW:] for x in past[t]]
    observed = set(facts)
    freq = Counter(i for s, _, o, _ in facts for i in (s, o))
    pool = [x for x in observed if x[0] == subject]
    if not pool:
        pool = [x for x in observed if x[2] == subject] or list(observed)
    pool.sort(key=lambda x: (x[1] != relation, -x[3], x))
    pool = sorted(pool[:24], key=lambda x: (x[3], x))

    def row(x):
        s, r, o, t = x
        return [s, r, o, t, ent[s], rel[r], ent[o]]

    request = dict(query=[subject, relation, None, query_time, ent[subject], rel[relation]],
                   candidates=[[i, *row(x), freq[x[0]], freq[x[2]]] for i, x in enumerate(pool)])
    if ask is None:
        return messages(pivot_selection.PROMPT, request)
    result = dict(query=request["query"], pivot=None, branches=[], remove=[], add=[],
                  attempts=0, nonempty=0, retained=0, acceptance_rate=None)
    if not pool:
        return result
    index = ask(pivot_selection.PROMPT, request, seed)
    if not re.fullmatch("[0-9]+", index) or int(index) >= len(pool):
        return result
    pivot = pool[int(index)]
    result["pivot"] = pivot
    pos = times.index(pivot[3])
    prior = [x for t in times[max(0, pos-WINDOW):pos] for x in past[t]]
    pair = [row(x) for x in prior if x[::2] == pivot[::2]]
    context = dict(pivot=row(pivot), pair_history=pair, query_time=query_time)
    nearby = Counter(i for x in prior if set(x[::2]).intersection(pivot[::2]) for i in x[::2])
    ids = sorted(set(pivot[::2]) | {i for i, _ in nearby.most_common(12)})
    if len(rel) < RELATIONS:
        raise ValueError("Insufficient relation vocabulary")
    rng = random.Random(seed)
    frequent = Counter(x[1] for x in prior).most_common(16)
    choices = list(dict.fromkeys([pivot[1], relation] + [x[1] for x in reversed(pair)]
                                 + [i for i, _ in frequent]))
    choices += rng.sample(sorted(set(rel)-set(choices)), max(0, RELATIONS-len(choices)))
    menu = dict(entities=[[i, ent[i]] for i in ids],
                relations=[[i, rel[i]] for i in sorted(choices[:RELATIONS])])
    inputs = dict(**context, **menu)
    starts = set()
    for attempt in range(ATTEMPTS):
        result["attempts"] += 1
        offset = seed + 1 + attempt * (HORIZON + 2)
        reply = ask(intervention.PROMPT, inputs, offset)
        first = decode(reply, pivot[3], menu)
        if first is None or first in observed:
            continue
        result["nonempty"] += 1
        branch = [first]
        for step, t in enumerate(times[pos+1:pos+1+HORIZON], 1):
            req = dict(**inputs, branch_prefix=list(map(row, branch)), step=step, next_time=t)
            reply = ask(rollout.PROMPT, req, offset+step)
            event = decode(reply, t, menu)
            if event is None:
                break
            branch.append(event)
        check = dict(**context, branch=list(map(row, branch)))
        if ask(validation.PROMPT, check, offset+HORIZON+1) != "PASS":
            continue
        if first in starts or not contrast(pivot, first, rel) or observed.intersection(branch):
            continue
        if len({x[:3] for x in branch}) != len(branch):
            continue
        starts.add(first)
        result["branches"].append(branch)
    result["retained"] = len(starts)
    if result["nonempty"]:
        result["acceptance_rate"] = len(starts) / result["nonempty"]
    if not starts:
        return result
    removed = {pivot}
    additions = sorted({x for branch in result["branches"] for x in branch})
    check_seed = seed + ATTEMPTS * (HORIZON + 2)
    for x in additions:
        for old in past[x[3]]:
            if old not in removed and set(old[::2]) == set(x[::2]):
                check_seed += 1
                pair_check = dict(observed=row(old), hypothetical=row(x))
                if ask(validation.CONFLICT_PROMPT, pair_check, check_seed) == "CONFLICT":
                    removed.add(old)
    result.update(remove=sorted(removed), add=additions)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1]/"data"/"ICEWS14")
    parser.add_argument("--query", nargs=3, type=int, metavar=("SUBJECT", "RELATION", "TIME"),
                        default=[10, 3, 23])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Output file already exists")
    ask = None if args.preview else engine(args.model, args.seed)
    result = generate(args.data, *args.query, seed=args.seed, ask=ask)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
