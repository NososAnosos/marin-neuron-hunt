"""SelfIE intervention shared by fitting, greedy generation and the CPU smoke test."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    def __init__(self, width, device):
        super().__init__()
        self.scale = nn.Parameter(torch.ones((), device=device))
        self.bias = nn.Parameter(torch.zeros(width, device=device))

    def forward(self, unit, residual_norm):
        return residual_norm * self.scale * (unit.float() + self.bias)


def direction(model, layer, neuron, sign):
    column = model.model.layers[layer].mlp.down_proj.weight[:, neuron]
    return sign * F.normalize(column.detach().float(), dim=0)


def prompt_ids(tokenizer, frame):
    if frame.count("X") != 1:
        raise ValueError("The frame needs one placeholder X.")
    encoded = tokenizer(frame, add_special_tokens=False, return_offsets_mapping=True)
    char = frame.index("X")
    (index,) = [
        i
        for i, (start, end) in enumerate(encoded.offset_mapping)
        if start <= char < end
    ]
    start, end = encoded.offset_mapping[index]
    if frame[start:end].strip() != "X":
        raise ValueError("Placeholder must occupy one token.")
    if tokenizer.bos_token_id is None:
        raise ValueError("The experiment requires a BOS token.")
    return [tokenizer.bos_token_id, *encoded.input_ids], index + 1


@contextmanager
def patch(model, layer, position, replacement):
    """Patch the prefill once when decoding with a KV cache."""

    def inject(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] <= position:
            return output
        changed = hidden.clone()
        changed[:, position, :] = replacement.to(hidden)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    handle = model.model.layers[layer].register_forward_hook(inject)
    try:
        yield
    finally:
        handle.remove()


def label_loss(model, layer, position, replacement, prefix, target):
    tokens = torch.cat([prefix, target], dim=1)
    labels = tokens.clone()
    labels[:, : prefix.shape[1]] = -100
    with patch(model, layer, position, replacement):
        return model(input_ids=tokens, labels=labels, use_cache=False).loss


@torch.no_grad()
def generate(model, layer, position, replacement, prefix, length=48):
    with patch(model, layer, position, replacement):
        result = model.generate(
            input_ids=prefix,
            attention_mask=torch.ones_like(prefix),
            do_sample=False,
            max_new_tokens=length,
            use_cache=True,
            pad_token_id=model.config.eos_token_id,
        )
    return result[:, prefix.shape[1] :]


def smoke():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(241)
    torch.set_num_threads(1)
    config = Qwen3Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        eos_token_id=2,
        bos_token_id=1,
    )
    model = Qwen3ForCausalLM(config).cpu().eval().requires_grad_(False)
    prefix = torch.tensor([[1, 11, 12, 13]])
    target = torch.tensor([[21, 22, 2]])
    unit = direction(model, 0, 7, -1)
    adapter = Adapter(32, "cpu")
    with torch.no_grad():
        clean = model(prefix).logits
        adapter.bias.fill_(0.1)
        torch.testing.assert_close(adapter(unit, 2.0), 2.0 * (unit + 0.1))
        adapter.scale.fill_(3.0)
        torch.testing.assert_close(adapter(unit, 2.0), 6.0 * (unit + 0.1))
        adapter.scale.fill_(1.0)
        with patch(model, 0, 1, adapter(unit, 2.0)):
            edited = model(prefix).logits
        torch.testing.assert_close(clean[:, 0], edited[:, 0])
        assert not torch.allclose(clean[:, -1], edited[:, -1])
        with patch(model, 2, 1, adapter(unit, 2.0)):
            torch.testing.assert_close(clean[:, -1], model(prefix).logits[:, -1])
        torch.testing.assert_close(clean, model(prefix).logits)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=1e-3)
    loss = label_loss(model, 0, 1, adapter(unit, 2.0), prefix, target)
    loss.backward()
    for parameter in adapter.parameters():
        assert parameter.grad.isfinite().all() and parameter.grad.norm() > 0
    assert all(parameter.grad is None for parameter in model.parameters())
    optimizer.step()
    assert (
        label_loss(model, 0, 1, adapter(unit, 2.0), prefix, target).item() < loss.item()
    )
    tokens = generate(model, 0, 1, adapter(unit, 2.0), prefix, 3)
    assert 1 <= tokens.shape[1] <= 3
    print(
        "PASS: CPU Qwen3 injection, final-layer control, frozen-model fit and cached decoding"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    from pathlib import Path

    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("smoke", help="offline CPU check on a tiny Qwen3")
    pilot = actions.add_parser(
        "pilot", help="build the manifest, tune alpha, check control, fit and generate"
    )
    pilot.add_argument(
        "--atlas",
        type=Path,
        required=True,
        help="Git clone containing atlas snapshot 8b59654",
    )
    pilot.add_argument("--output", type=Path, required=True, help="new run directory")
    judge = actions.add_parser(
        "judge", help="calibrate the two judges and score the saved generations"
    )
    judge.add_argument(
        "--output", type=Path, required=True, help="completed pilot directory"
    )
    judge.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="contributor-labeled copy of calibration.json",
    )
    report = actions.add_parser(
        "report", help="bootstrap the paired margins and apply the pilot rules"
    )
    report.add_argument(
        "--output", type=Path, required=True, help="scored pilot directory"
    )
    report.add_argument(
        "--checks", type=Path, required=True, help="completed check-neuron assessments"
    )
    report.add_argument(
        "--splits",
        type=Path,
        help="completed blind-splits file for sensitivity analysis",
    )
    args = parser.parse_args()
    if args.action == "smoke":
        smoke()
    else:
        if args.action == "pilot":
            from pilot import run
        elif args.action == "judge":
            from judging import run
        else:
            from report import run
        raise SystemExit(run(args))
