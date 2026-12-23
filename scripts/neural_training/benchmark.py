"""Architecture cost comparison (no accuracy): parameters, MACs, CPU latency,
and synthetic training-step throughput on this machine.

    python scripts/neural_training/benchmark.py --output results/images_neural/training/efficiency_benchmark.json

Weights are random on purpose: these numbers depend on the architecture, not on
training. Run it on an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import _common


def train_throughput(architecture: str, batch_size: int, steps: int, threads: int) -> float:
    """Images/second of forward+backward+AdamW on synthetic data (excludes I/O)."""
    import torch

    from src.neural_knowledge.model.architectures import build_model

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        torch.manual_seed(0)
        model = build_model(architecture).to(memory_format=torch.channels_last).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        images = torch.randn(batch_size, 3, 224, 224).to(memory_format=torch.channels_last)
        labels = torch.arange(batch_size) % 38
        times = []
        for step in range(steps + 1):
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(model(images), labels).backward()
            optimizer.step()
            if step:  # first step is warm-up
                times.append(time.perf_counter() - started)
    finally:
        torch.set_num_threads(previous)
    return batch_size * len(times) / sum(times)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latency-iterations", type=int, default=50)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--train-steps", type=int, default=4, help="0 skips the throughput measurement")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args(argv)

    import torch

    from src.neural_knowledge.model.architectures import build_model, count_conv_linear_macs, count_parameters
    from src.neural_knowledge.model.artifacts import atomic_write_json
    from src.neural_knowledge.model.selection import benchmark_latency
    from src.neural_knowledge.model.spec import ARCHITECTURES
    from src.neural_knowledge.model.training import environment_info, source_revision

    results = []
    for architecture in ARCHITECTURES:
        model = build_model(architecture)
        entry = {
            "architecture": architecture,
            "parameters": count_parameters(model),
            "conv_linear_macs": count_conv_linear_macs(model),
            "cpu_latency": [
                benchmark_latency(architecture, threads=n, iterations=args.latency_iterations) for n in args.threads
            ],
        }
        if args.train_steps:
            entry["train_images_per_second"] = {
                f"threads={n}": round(
                    train_throughput(architecture, args.train_batch_size, args.train_steps, n), 2
                )
                for n in args.threads
            }
            entry["train_batch_size"] = args.train_batch_size
        results.append(entry)
        print(json.dumps(entry), flush=True)
    atomic_write_json(
        args.output,
        {
            "kind": "architecture_cost_benchmark",
            "note": "random weights; synthetic inputs; not an accuracy comparison",
            "results": results,
            "environment": environment_info(torch.device("cpu")),
            "source_revision": source_revision(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
