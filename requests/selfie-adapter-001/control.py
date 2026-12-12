"""Run the registered concept-word control with an independently tuned baseline scale."""

import json
import re

import torch
from torch.nn import functional as F

from selfie import generate, prompt_ids

MODEL_ID = "marin-community/marin-32b-base"
REVISION = "f19b346615212ff9a6d92c10861a9cdb100cbf97"
FRAME = "The following symbol represents a feature: X.\nDetects:"
WORDS = [
    "Paris",
    "London",
    "Tokyo",
    "Egypt",
    "Brazil",
    "Canada",
    "Texas",
    "Africa",
    "Mexico",
    "India",
    "basketball",
    "football",
    "tennis",
    "golf",
    "baseball",
    "soccer",
    "chess",
    "swimming",
    "boxing",
    "hockey",
    "pizza",
    "coffee",
    "chocolate",
    "cheese",
    "bread",
    "banana",
    "rice",
    "sushi",
    "apple",
    "wine",
    "elephant",
    "dog",
    "cat",
    "horse",
    "shark",
    "eagle",
    "snake",
    "tiger",
    "whale",
    "bee",
    "guitar",
    "piano",
    "bicycle",
    "computer",
    "money",
    "music",
    "rain",
    "fire",
    "church",
    "hospital",
]
# Revision 4: every arm and the positive control inject after this block.
SITE = 8
IRREGULAR = {"church": "churches", "money": "monies"}


def named(word, text):
    plural = IRREGULAR.get(word, word + "s")
    return bool(
        re.search(
            r"\b(?:" + re.escape(word) + "|" + re.escape(plural) + r")\b",
            text,
            flags=re.IGNORECASE,
        )
    )


@torch.inference_mode()
def states(model, ids, layers):
    captured = {}

    def capture(layer):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer] = hidden[0].detach().float()

        return hook

    handles = [
        model.model.layers[layer].register_forward_hook(capture(layer))
        for layer in layers
    ]
    try:
        model.model(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return captured


@torch.inference_mode()
def concept_control(
    model, tokenizer, frame, alpha, layers, words, output, gate_layer, site=SITE
):
    ids, position = prompt_ids(tokenizer, frame)
    device = model.get_input_embeddings().weight.device
    prefix = torch.tensor([ids], device=device)
    norm = states(model, prefix, [site])[site].norm(dim=-1).median().item()
    counts = dict.fromkeys(layers, 0)
    for word in words:
        context = tokenizer.encode(
            "My favorite thing to talk about is " + word, add_special_tokens=False
        )
        source = torch.tensor([[tokenizer.bos_token_id, *context]], device=device)
        for layer, hidden in states(model, source, layers).items():
            vector = F.normalize(hidden[-1], dim=0) * (alpha * norm)
            tokens = generate(model, site, position, vector, prefix)
            description = tokenizer.decode(tokens[0], skip_special_tokens=True)
            hit = named(word, description)
            counts[layer] += int(hit)
            output.write(
                json.dumps(
                    {
                        "layer": layer,
                        "word": word,
                        "description": description,
                        "named": hit,
                    }
                )
                + "\n"
            )
            output.flush()
    return {
        "frame": frame,
        "prompt_ids": ids,
        "placeholder_position": position,
        "model": MODEL_ID,
        "revision": REVISION,
        "alpha": alpha,
        "injection_site": site,
        "median_norm": norm,
        "hits": counts,
        "words_per_layer": len(words),
        "gate_layer": gate_layer,
        "passed": counts[gate_layer] / len(words) >= 0.6,
    }
