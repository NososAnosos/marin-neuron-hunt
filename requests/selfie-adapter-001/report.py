"""Summarize the pilot with paired neuron-cluster intervals and the registered verdict order."""

import numpy as np

from atlas import CHECKS
from pilot import read, save


def intervals(rows, scores, sensitivity):
    # Aggregate sufficient statistics by neuron, keeping its two sides together.
    names = [
        "adapter",
        "adapter_random",
        "baseline",
        "baseline_random",
        "template",
        "half0",
        "half1",
        *[f"shuffle{i}{suffix}" for i in range(3) for suffix in ("", "_random")],
    ]
    grouped = {}
    for r in rows:
        vals = scores[r["id"]]
        passes = [sensitivity.get(vals[n]["item"], vals[n]["match"]) for n in names]
        group = grouped.setdefault(r["neuron"], np.zeros(len(names) + 1))
        group += [*passes, 1]
    if not grouped:
        return {}
    groups = np.stack(list(grouped.values()))
    rng = np.random.default_rng(241)
    weights = rng.multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=2000
    )
    totals = np.vstack([groups.sum(axis=0), weights @ groups])
    rates = {n: totals[:, i] / totals[:, -1] for i, n in enumerate(names)}
    net = rates["adapter"] - rates["adapter_random"]
    sh = np.stack(
        [rates[f"shuffle{i}"] - rates[f"shuffle{i}_random"] for i in range(3)], axis=1
    )
    sampled = rng.integers(0, 3, size=(2000, 3))
    sh_mean = np.r_[
        sh[0].mean(), np.take_along_axis(sh[1:], sampled, axis=1).mean(axis=1)
    ]
    margins = {
        "baseline": net - (rates["baseline"] - rates["baseline_random"]),
        "shuffle": net - sh_mean,
        "template": rates["adapter"] - rates["template"],
        "bias": net,
        "halves": rates["half0"] - rates["half1"],
    }
    return {
        k: {
            "mean": float(v[0]),
            "lo": float(np.quantile(v[1:], 0.025)),
            "hi": float(np.quantile(v[1:], 0.975)),
            "se": float(v[1:].std(ddof=1)),
        }
        for k, v in margins.items()
    }


def verdict(margins, lens_free, failures):
    m = margins["baseline"]
    half = margins["halves"]
    if abs(half["mean"]) > max(0.05, 2 * half["se"]):
        return "unsettled"
    if (
        m["mean"] <= 0
        or failures >= 3
        or any(
            margins[k]["mean"] < 0.10 - 1e-12 or margins[k]["lo"] <= 0
            for k in ["shuffle", "template", "bias"]
        )
    ):
        return "refuted"
    if (
        m["lo"] <= 0
        or failures == 2
        or not lens_free
        or lens_free["baseline"]["mean"] <= 0
    ):
        return "inconclusive"
    return "supported" if m["mean"] >= 0.15 - 1e-12 else "real but smaller"


def run(args):
    out = args.output
    original = read(out / "check-neurons.json")
    checks = read(args.checks)
    if len(checks) != len(original) or any(
        type(c.get("degenerate")) is not bool
        or any(c[k] != r[k] for k in ("id", "adapter", "unpatched"))
        for c, r in zip(checks, original)
    ):
        raise ValueError("Mark each original check side degenerate true or false.")
    neuron_ids = {r["id"][:-1] for r in checks}
    if neuron_ids != CHECKS:
        raise ValueError("Missing check neuron.")
    failures = len({r["id"][:-1] for r in checks if r["degenerate"]})
    sensitivity = {}
    if args.splits:
        items = read(args.splits)
        expected = {r["item"]: r for r in read(out / "blind-splits.json")}
        if len(items) != len(expected) or {r["item"] for r in items} != set(expected):
            raise ValueError("Return every original blinded split once.")
        for r in items:
            if type(r.get("match")) is not bool or any(
                r[k] != expected[r["item"]][k] for k in ("description", "label")
            ):
                raise ValueError("Fill only the match column in each split.")
            sensitivity[r["item"]] = r["match"]
    manifest = read(out / "manifest.json")
    rows = [r for r in manifest if r["held"] and 40 <= r["layer"] <= 47]
    groups = {
        "all": rows,
        "lens-free": [r for r in rows if r["lens_free"]],
        "human": [r for r in rows if r["human"]],
    }
    for field in ("cue", "layer"):
        for v in sorted({r[field] for r in rows}):
            groups[f"{field}={v}"] = [r for r in rows if r[field] == v]
    scores = read(out / "scores.json")
    summaries = {}
    for channel in ["input", "output"]:
        by_side = {}
        for s in scores:
            if s["channel"] == channel:
                by_side.setdefault(s["side"], {})[s["arm"]] = s
        missing = [r["id"] for r in rows if r[channel] and r["id"] not in by_side]
        if missing:
            raise ValueError(
                f"Missing {channel} scores for {len(missing)} pilot sides."
            )
        for group, members in groups.items():
            members = [r for r in members if r["id"] in by_side]
            arm_rates = {}
            for name in by_side[members[0]["id"]] if members else []:
                entries = [by_side[r["id"]][name] for r in members]
                arm_rates[name] = {
                    "match": sum(e["match"] for e in entries) / len(entries),
                    "disagreement": sum(e["split"] for e in entries) / len(entries),
                }
            result = {
                "n": len(members),
                "arms": arm_rates,
                "margins": intervals(members, by_side, {}),
            }
            if sensitivity:
                result["adjudicated"] = intervals(members, by_side, sensitivity)
            summaries[f"{channel}/{group}"] = result
    # One deterministic bias description per layer, so its interval resamples layers.
    bias = [s for s in scores if s["channel"] == "input" and s["arm"] == "bias"]
    lookup = {r["id"]: r for r in rows}
    layer_rates = []
    for layer in sorted({r["layer"] for r in rows}):
        votes = [
            s["match"] for s in bias if lookup.get(s["side"], {}).get("layer") == layer
        ]
        layer_rates.append(np.mean(votes))
    samples = (
        np.random.default_rng(241)
        .choice(layer_rates, (2000, len(layer_rates)))
        .mean(axis=1)
    )
    result = verdict(
        summaries["input/all"]["margins"],
        summaries["input/lens-free"]["margins"],
        failures,
    )
    save(
        out / "report.json",
        {
            "verdict": result,
            "failed_check_neurons": failures,
            "bias_layer_interval": np.quantile(samples, [0.025, 0.975]).tolist(),
            "tables": summaries,
        },
    )
    save(out / "check-neurons-returned.json", checks)
    if args.splits:
        save(out / "blind-splits-returned.json", items)
    print(result)
    return 0
