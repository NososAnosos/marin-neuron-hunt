"""Offline checks for the H200 pilot components and the manual scoring handoff."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

import atlas
import control
import judging
import pilot
import report
from selfie import prompt_ids


def tiny_qwen():
    words = [
        "[UNK]",
        "[BOS]",
        "[EOS]",
        "X",
        "Detects",
        ":",
        ".",
        "music",
        "piano",
        "Yes",
        "No",
        "feature",
        "bird",
        "leaf",
    ]
    backend = Tokenizer(
        WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    tok.chat_template = "{{ messages[0]['content'] }}\nAnswer:"
    cfg = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=24,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=8,
        bos_token_id=1,
        eos_token_id=2,
    )
    return Qwen3ForCausalLM(cfg).eval().requires_grad_(False), tok


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(241)
        torch.set_num_threads(1)

    def test_registered_outcome_order(self):
        def metric(mean, lo=0.01, se=0.01):
            return {"mean": mean, "lo": lo, "se": se}

        margins = {k: metric(0.2) for k in ["baseline", "shuffle", "template", "bias"]}
        margins["halves"] = metric(0)
        self.assertEqual(report.verdict(margins, margins, 1), "supported")
        self.assertEqual(report.verdict(margins, margins, 2), "inconclusive")
        self.assertEqual(report.verdict(margins, margins, 3), "refuted")
        self.assertEqual(
            report.verdict(dict(margins, halves=metric(0.2)), margins, 3), "unsettled"
        )
        self.assertEqual(
            report.verdict(dict(margins, baseline=metric(0.08)), margins, 0),
            "real but smaller",
        )
        self.assertEqual(
            report.verdict(dict(margins, baseline=metric(0.2, lo=-0.01)), margins, 0),
            "inconclusive",
        )
        self.assertEqual(
            report.verdict(dict(margins, bias=metric(0.09)), margins, 0), "refuted"
        )

    def test_tiny_qwen(self):
        model, tok = tiny_qwen()
        # Use widely separated orthogonal units so the leakage rule has both outcomes.
        records = []
        for i, label in enumerate(["music", "music", "bird", "leaf"]):
            records.append(
                {
                    "id": f"L0-N{i}+",
                    "neuron": f"L0-N{i}",
                    "index": i,
                    "layer": 0,
                    "sign": 1,
                    "input": label,
                    "output": "piano",
                    "pushed": ["piano"],
                    "held": (i == 0),
                }
            )
        # The registered leakage set covers layers 32–63. Point the logical layers at
        # the same tiny blocks only for this manifest fixture.
        for r in records:
            r["layer"] = 40
        model.model.layers[0].mlp.down_proj.weight[:, :4].copy_(torch.eye(24, 4))
        raw_direction = atlas.direction
        with (
            patch.object(atlas, "atlas_rows", return_value=records),
            patch.object(
                atlas,
                "direction",
                side_effect=lambda m, layer, index, sign: raw_direction(
                    m, 0, index, sign
                ),
            ),
        ):
            rows = atlas.manifest(model, tok, Path("."))
        self.assertIn("label", rows[1]["excluded"])
        self.assertEqual([], rows[2]["excluded"])
        self.assertEqual(10, len(rows[2]["logits_top"]))
        for r in rows:
            r["layer"] = 0
        ids, pos = prompt_ids(tok, control.FRAME)
        prefix = torch.tensor([ids])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pilot.train(
                model,
                tok,
                prefix,
                pos,
                2.0,
                rows[2:],
                rows[2:],
                "tiny",
                out,
                4.0,
                site=1,
            )
            fit = pilot.read(out / "tiny-fit.json")
            self.assertEqual(6, len(fit))
            # The scale starts at the tuned alpha and b moves at LR/sqrt(width) per step.
            self.assertAlmostEqual(4.0, fit[0]["scale"], delta=2 * pilot.LR)
            for i, step in enumerate(fit, 1):
                self.assertLessEqual(step["bias_norm"], 1.01 * i * pilot.LR)
            self.assertTrue((out / "tiny.pt").exists())
        trace = io.StringIO()
        gate = control.concept_control(
            model, tok, control.FRAME, 1.0, [0, 2], ["piano"], trace, 0, site=1
        )
        self.assertEqual(
            gate["passed"], json.loads(trace.getvalue().splitlines()[0])["named"]
        )
        self.assertEqual(2, len(trace.getvalue().splitlines()))
        self.assertEqual(1, len(judging.evaluate(model, tok, [("music", "piano")])))

    def test_pilot_cycle(self):
        model, tok = tiny_qwen()
        rows = [
            {
                "id": f"L40-N{i}+",
                "neuron": f"L40-N{i}",
                "layer": 40,
                "index": i,
                "sign": 1,
                "held": False,
                "excluded": [],
                "input": f"music {i}",
                "output": "piano",
                "template": "Pushes: piano",
                "lens_free": True,
                "human": False,
                "cue": "topic",
            }
            for i in range(302)
        ]
        for neuron in sorted(atlas.CHECKS):
            layer, index = map(int, neuron[1:].split("-N"))
            rows.append(
                dict(
                    rows[0],
                    id=neuron + "+",
                    neuron=neuron,
                    layer=layer,
                    index=index,
                    held=True,
                )
            )
        device = "cpu"
        unit = torch.ones(24) / 24**0.5
        from selfie import Adapter

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            args = SimpleNamespace(output=out, atlas=Path(tmp))
            with (
                patch("subprocess.run"),
                patch(
                    "transformers.AutoModelForCausalLM.from_pretrained",
                    return_value=model,
                ),
                patch("transformers.AutoTokenizer.from_pretrained", return_value=tok),
                patch.object(pilot, "manifest", return_value=rows),
                patch.object(
                    pilot,
                    "states",
                    return_value={control.SITE: torch.ones(3, 24)},
                ),
                patch.object(pilot, "direction", return_value=unit),
                patch.object(
                    pilot, "generate", return_value=torch.tensor([[7]])
                ) as generated,
                patch.object(
                    pilot,
                    "concept_control",
                    side_effect=lambda m, t, f, alpha, *a: {"passed": alpha >= 0.5},
                ),
                patch.object(
                    pilot, "train", side_effect=lambda *a: Adapter(24, device)
                ) as fits,
            ):
                self.assertEqual(0, pilot.run(args))
            self.assertEqual(6, fits.call_count)
            # Every arm, whatever the side's home layer, is injected after block 8.
            self.assertEqual({8}, {c.args[1] for c in generated.call_args_list})
            self.assertEqual(600, len(pilot.read(out / "grid.json")))
            # Scores tie, so 0.25 would win if scales below the gate were allowed.
            protocol = pilot.read(out / "protocol.json")
            self.assertEqual([0.5, 1.0, 2.0, 4.0, 8.0], protocol["clearing"])
            self.assertEqual(0.5, protocol["alpha"])
            returned = pilot.read(out / "calibration.json")
            self.assertEqual(60, len(returned))
            args.labels = out / "returned.json"
            for item in returned:
                item["match"] = True
            pilot.save(args.labels, returned)
            with (
                patch.object(judging, "load_judge", return_value=(model, tok)),
                patch.object(
                    judging, "evaluate", side_effect=lambda m, t, p: [False] * len(p)
                ),
            ):
                self.assertEqual(2, judging.run(args))
                self.assertFalse((out / "scores.json").exists())
            with (
                patch.object(judging, "load_judge", return_value=(model, tok)),
                patch.object(
                    judging, "evaluate", side_effect=lambda m, t, p: [True] * len(p)
                ),
            ):
                self.assertEqual(0, judging.run(args))
            checks = pilot.read(out / "check-neurons.json")
            for item in checks:
                item["degenerate"] = False
            args.checks = out / "checks.json"
            args.splits = out / "blind-splits.json"
            pilot.save(args.checks, checks)
            self.assertEqual(0, report.run(args))
            summary = pilot.read(out / "report.json")
            self.assertEqual("refuted", summary["verdict"])
            self.assertEqual(3, summary["tables"]["input/all"]["n"])


if __name__ == "__main__":
    unittest.main()
