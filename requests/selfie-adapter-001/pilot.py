"""Prepare, fit and generate the SelfIE pilot. The two judges run in a separate process."""

import hashlib
import json
import random
import subprocess
from collections import Counter

import torch
from torch.nn import functional as F

from atlas import CHECKS, SNAPSHOT, manifest
from control import FRAME, MODEL_ID, REVISION, SITE, WORDS, concept_control, states
from selfie import Adapter, direction, generate, label_loss, prompt_ids

SEED = 241
GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def overlap(label, description):
    import re

    def words(text):
        return Counter(re.findall(r"\w+", text.casefold()))

    a, b = words(label), words(description.partition("Writes:")[0])
    return 2 * sum((a & b).values()) / max(1, a.total() + b.total())


LR = 0.001


def train(
    model,
    tokenizer,
    prefix,
    position,
    norm,
    rows,
    targets,
    name,
    out,
    alpha=1.0,
    site=SITE,
):
    width = model.config.hidden_size
    adapter = Adapter(width, prefix.device)
    with torch.no_grad():
        # Start from the baseline's tuned scale: Adam moves a by about LR per step.
        adapter.scale.fill_(alpha)
    # Adam moves every coordinate by about its lr, and unit u has coordinates
    # of about 1/sqrt(width), so b gets LR/sqrt(width) to keep ||b|| on u's scale.
    opt = torch.optim.AdamW(
        [
            {"params": [adapter.scale], "lr": LR},
            {"params": [adapter.bias], "lr": LR / width**0.5},
        ],
        weight_decay=0.0,
    )
    order = list(range(len(rows)))
    rng = random.Random(SEED)
    log = []
    for epoch in range(3):
        rng.shuffle(order)
        for i in order:
            r, label = rows[i], targets[i]
            unit = direction(model, r["layer"], r["index"], r["sign"])
            text = " " + label["input"]
            if label["output"]:
                text += "\nWrites: " + label["output"]
            ids = tokenizer.encode(text, add_special_tokens=False)
            limit = 128 - prefix.shape[1] - 1
            target = torch.tensor(
                [[*ids[:limit], tokenizer.eos_token_id]], device=prefix.device
            )
            opt.zero_grad()
            loss = label_loss(
                model, site, position, adapter(unit, norm), prefix, target
            )
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss in {name} for {r['id']}")
            loss.backward()
            opt.step()
            log.append(
                {
                    "epoch": epoch,
                    "side": r["id"],
                    "target": label["id"],
                    "truncated": len(ids) > limit,
                    "loss": loss.item(),
                    "scale": adapter.scale.item(),
                    "bias_norm": adapter.bias.norm().item(),
                }
            )
    torch.save(adapter.state_dict(), out / (name + ".pt"))
    save(out / (name + "-fit.json"), log)
    return adapter.eval()


def shuffled(rows, seed):
    rng = random.Random(seed)
    targets = list(rows)
    for layer in sorted({r["layer"] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r["layer"] == layer]
        permutation = ix.copy()
        rng.shuffle(permutation)
        for dest, src in zip(ix, permutation):
            targets[dest] = rows[src]
    return targets


def random_unit(row, size, device):
    seed = int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:8], "big")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return F.normalize(torch.randn(size, generator=generator), dim=0).to(device)


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = args.output

    subprocess.run(
        ["git", "-C", str(args.atlas), "cat-file", "-e", SNAPSHOT + "^{commit}"],
        check=True,
    )
    out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, torch_dtype=torch.bfloat16, device_map={"": "cuda"}
    )
    model.eval().requires_grad_(False)
    rows = manifest(model, tok, args.atlas)
    save(out / "manifest.json", rows)
    training = [
        r
        for r in rows
        if 40 <= r["layer"] <= 47 and not r["held"] and not r["excluded"]
    ]
    print(
        f"Atlas manifest has {len(training)} eligible pilot training sides.", flush=True
    )
    if len(training) < 300:
        save(
            out / "status.json",
            {"status": "insufficient training sides", "count": len(training)},
        )
        return 2
    held = [
        r
        for r in rows
        if r["held"] and (40 <= r["layer"] <= 47 or r["neuron"] in CHECKS)
    ]
    dev = random.Random(SEED).sample(training, 100)
    ids, pos = prompt_ids(tok, FRAME)
    device = model.get_input_embeddings().weight.device
    prefix = torch.tensor([ids], device=device)
    norm = states(model, prefix, [SITE])[SITE].norm(dim=-1).median().item()
    protocol = {
        "prompt": FRAME,
        "ids": ids,
        "position": pos,
        "injection_site": SITE,
        "norm": norm,
        "snapshot": SNAPSHOT,
        "model": MODEL_ID,
        "revision": REVISION,
        "seed": SEED,
        "dev": [r["id"] for r in dev],
    }
    save(out / "protocol.json", protocol)

    def describe(vector):
        tokens = generate(model, SITE, pos, vector, prefix)
        return tok.decode(tokens[0], skip_special_tokens=True)

    def unit(r):
        return direction(model, r["layer"], r["index"], r["sign"])

    grid = []
    for alpha in GRID:
        for r in dev:
            text = describe(unit(r) * (alpha * norm))
            grid.append(
                {
                    "id": r["id"],
                    "alpha": alpha,
                    "text": text,
                    "score": overlap(r["input"], text),
                }
            )
    save(out / "grid.json", grid)
    # Revision 5: only scales whose positive control clears the gate may be chosen.
    screen = {}
    with (out / "alpha-screen.jsonl").open("x") as output:
        for a in GRID:
            output.write(json.dumps({"alpha": a}) + "\n")
            screen[a] = concept_control(model, tok, FRAME, a, [40], WORDS, output, 40)
    save(out / "alpha-screen.json", screen)
    clearing = [a for a in GRID if screen[a]["passed"]]
    print(f"Scales that clear the gate: {clearing}.", flush=True)
    if not clearing:
        save(out / "status.json", {"status": "broken pipeline"})
        return 2
    alpha = max(
        clearing, key=lambda a: sum(x["score"] for x in grid if x["alpha"] == a)
    )
    protocol["clearing"] = clearing
    protocol["alpha"] = alpha
    protocol["adapter_init_scale"] = alpha
    protocol["lr"] = {"scale": LR, "bias": LR / model.config.hidden_size**0.5}
    save(out / "protocol.json", protocol)
    with (out / "concepts.jsonl").open("x") as output:
        gate = concept_control(
            model, tok, FRAME, alpha, [32, 40, 48, 56, 63], WORDS, output, 40
        )
    save(out / "control.json", gate)
    print(f"Concept-word gate passed: {gate['passed']}. See control.json.", flush=True)
    if not gate["passed"]:
        save(out / "status.json", {"status": "broken pipeline"})
        return 2

    arms = {
        "adapter": train(
            model, tok, prefix, pos, norm, training, training, "adapter", out, alpha
        )
    }
    for i in range(3):
        name = f"shuffle{i}"
        arms[name] = train(
            model,
            tok,
            prefix,
            pos,
            norm,
            training,
            shuffled(training, SEED + i),
            name,
            out,
            alpha,
        )
    neurons = sorted({r["neuron"] for r in training})
    random.Random(SEED).shuffle(neurons)
    for i in range(2):
        group = set(neurons[i::2])
        half = [r for r in training if r["neuron"] in group]
        name = f"half{i}"
        arms[name] = train(model, tok, prefix, pos, norm, half, half, name, out, alpha)

    dev_items = []
    by_id = {r["id"]: r for r in dev}
    for g in grid:
        if g["alpha"] == alpha:
            dev_items.append((by_id[g["id"]], g["text"]))
    for r in dev:
        dev_items.append((r, describe(arms["adapter"](unit(r), norm))))
    # One example per side, blind to source arm and label channel.
    rng = random.Random(SEED)
    rng.shuffle(dev_items)
    calibration = []
    seen = set()
    for r, text in dev_items:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        labels = [v for v in (r["input"], r["output"]) if v]
        calibration.append(
            {
                "item": len(calibration) + 1,
                "description": text,
                "label": rng.choice(labels),
                "match": None,
            }
        )
        if len(calibration) == 60:
            break
    save(out / "calibration.json", calibration)

    with torch.inference_mode():
        unpatched = model.generate(
            input_ids=prefix,
            attention_mask=torch.ones_like(prefix),
            do_sample=False,
            max_new_tokens=48,
            pad_token_id=tok.eos_token_id,
        )
        plain = tok.decode(unpatched[0, prefix.shape[1] :], skip_special_tokens=True)
        # One injection site, so one b-only generation per run.
        bias_text = describe(norm * arms["adapter"].scale * arms["adapter"].bias)
        with (out / "descriptions.jsonl").open("x") as output:
            for r in held:
                real = unit(r)
                noise = random_unit(r, model.config.hidden_size, device)
                texts = {
                    "template": r["template"],
                    "unpatched": plain,
                    "bias": bias_text,
                    "baseline": describe(alpha * norm * real),
                    "baseline_random": describe(alpha * norm * noise),
                }
                for name, adapter in arms.items():
                    texts[name] = describe(adapter(real, norm))
                    if not name.startswith("half"):
                        texts[name + "_random"] = describe(adapter(noise, norm))
                output.write(json.dumps({"id": r["id"], "texts": texts}) + "\n")
                output.flush()
    save(
        out / "status.json", {"status": "awaiting calibration", "held_count": len(held)}
    )
    print("Generation complete. Return calibration.json to the contributor.")
    return 0
