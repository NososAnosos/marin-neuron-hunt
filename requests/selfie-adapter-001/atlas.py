"""Build the pair manifest from the registered Git tree and frozen write directions."""

import hashlib
import io
import re
import subprocess
import tarfile
from pathlib import PurePosixPath

import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from selfie import direction

SNAPSHOT = "8b59654853b1607fc56237ca128bf8fbdba6525d"
CHECKS = {"L42-N5277", "L32-N24138", "L40-N10819", "L44-N10594", "L49-N22962"}


def output_tokens(explanation):
    # Only take quoted spans in the portion of a sentence describing pushed tokens.
    tokens = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n", explanation):
        cue = re.search(
            r"\b(logit[- ]lens|steering|raised|push(?:es|ing|ed))\b",
            sentence,
            re.IGNORECASE,
        )
        if cue:
            spans = re.findall(
                r'"([^"\n]+)"|“([^”\n]+)”|`([^`\n]+)`', sentence[cue.end() :]
            )
            tokens.extend(next(part for part in group if part) for group in spans)
    return list(dict.fromkeys(tokens))


def atlas_rows(repository):
    payload = subprocess.check_output(
        ["git", "-C", str(repository), "archive", SNAPSHOT, "explanations"]
    )
    rows = []
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        for member in archive:
            if not member.isfile() or PurePosixPath(member.name).suffix != ".yaml":
                continue
            data = yaml.safe_load(archive.extractfile(member))
            neuron = data["neuron"]
            layer, index = map(int, re.fullmatch(r"L(\d+)-N(\d+)", neuron).groups())
            authors = data["by"] if isinstance(data["by"], list) else [data["by"]]
            human = any(author["method"] == "human" for author in authors)
            held = (
                int(hashlib.md5(neuron.encode()).hexdigest(), 16) % 10 < 3
                or human
                or neuron in CHECKS
            )
            for polarity, sign in [("positive", 1), ("negative", -1)]:
                side = data[polarity]
                if side["status"] != "explained":
                    continue
                tokens = output_tokens(side["explanation"])
                rows.append(
                    {
                        "id": neuron + ("+" if sign == 1 else "-"),
                        "neuron": neuron,
                        "layer": layer,
                        "index": index,
                        "sign": sign,
                        "human": human,
                        "held": held,
                        "cue": side["cue_type"],
                        "input": side["fires_on"],
                        "output": ", ".join(tokens),
                        "pushed": tokens,
                    }
                )
    return rows


@torch.inference_mode()
def manifest(model, tokenizer, repository):
    rows = atlas_rows(repository)
    held = [i for i, r in enumerate(rows) if r["held"] and 32 <= r["layer"] <= 63]
    vectors = torch.stack(
        [direction(model, r["layer"], r["index"], r["sign"]) for r in rows]
    )
    cosines = (vectors @ vectors[held].T).amax(dim=1).tolist()
    labels = TfidfVectorizer(stop_words="english").fit_transform(
        [r["input"] for r in rows]
    )
    label_cosines = (labels @ labels[held].T).max(axis=1).toarray().ravel()
    for start in range(0, len(rows), 32):
        batch = vectors[start : start + 32].to(model.dtype)
        top = model.lm_head(model.model.norm(batch)).topk(10).indices.tolist()
        for i, token_ids in enumerate(top, start):
            row = rows[i]
            tokens = [tokenizer.decode([idx]) for idx in token_ids]
            row["logits_top"] = tokens
            row["template"] = "Pushes: " + ", ".join(tokens)
            row["lens_free"] = not any(
                re.search(
                    r"(?<!\w)" + re.escape(t.strip()) + r"(?!\w)",
                    row["input"],
                    re.IGNORECASE,
                )
                for t in tokens + row["pushed"]
                if t.strip()
            )
            row["excluded"] = (
                []
                if row["held"]
                else [
                    label
                    for label, similarity in [
                        ("direction", cosines[i]),
                        ("label", label_cosines[i]),
                    ]
                    if similarity >= 0.3
                ]
            )
    return rows
