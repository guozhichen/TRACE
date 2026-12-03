"""Prediction, frozen evaluation, and executed-operator profiling commands."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .runtime import TRACEPredictor, ROUTES
from trace_reproduce.metrics import classification_metrics, aggregate_replicas


def _write(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return text


def _compute_options(parser):
    parser.add_argument("--device", default="cpu", help="cpu or a PyTorch CUDA device")
    parser.add_argument("--graph", choices=("reference", "optimized"), default="optimized")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--threads", type=int, default=1)


def predict_main():
    parser = argparse.ArgumentParser(description="Predict classes from a raw trial NPZ (key: x).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    _compute_options(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    runner = TRACEPredictor(args.checkpoint, device=args.device, graph=args.graph)
    with np.load(args.input, allow_pickle=False) as archive:
        result = runner.predict(archive["x"], batch_size=args.batch_size)
        if "y" in archive:
            print(json.dumps(classification_metrics(archive["y"], result["prediction"], len(runner.class_names)), indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)


def evaluate_main():
    from trace_data import load_target

    parser = argparse.ArgumentParser(description="Evaluate released checkpoints without any fitting.")
    parser.add_argument("--dataset", choices=("bcic2a", "bcic2b", "openbmi"), required=True)
    parser.add_argument("--protocol", choices=("loso", "cross_session"), required=True)
    parser.add_argument("--weights-root", type=Path, default=Path("models"))
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--replicas", type=int, choices=(1, 2, 3), nargs="+", default=[1, 2, 3])
    parser.add_argument("--output-root", type=Path, required=True)
    _compute_options(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    maximum = 54 if args.dataset == "openbmi" else 9
    subjects = list(range(1, maximum + 1)) if args.subjects is None else args.subjects
    if len(set(subjects)) != len(subjects) or any(s < 1 or s > maximum for s in subjects):
        parser.error("subjects must be unique valid dataset subject IDs")
    if len(set(args.replicas)) != len(args.replicas):
        parser.error("replicas must not contain duplicates")
    rows = []
    for subject in subjects:
        raw, labels = load_target(args.dataset, args.protocol, subject, args.cache_root)
        for replica in args.replicas:
            checkpoint = args.weights_root / args.dataset / args.protocol / f"replica{replica}" / f"subject{subject:02d}.pt"
            runner = TRACEPredictor(checkpoint, device=args.device, graph=args.graph)
            if (runner.bundle["dataset"], runner.bundle["protocol"], runner.bundle["subject"], runner.bundle["replica"]) != (args.dataset, args.protocol, subject, replica):
                raise ValueError("checkpoint identity does not match requested evaluation")
            result = runner.predict(raw, batch_size=args.batch_size)
            row = {"dataset": args.dataset, "protocol": args.protocol, "graph": args.graph,
                   "subject": subject, "replica": replica,
                   "metrics": classification_metrics(labels, result["prediction"], len(runner.class_names))}
            _write(args.output_root / f"replica{replica}" / f"subject{subject:02d}.json", row)
            rows.append(row)
            print(json.dumps({"subject": subject, "replica": replica, **row["metrics"]}), flush=True)
    aggregate = {"dataset": args.dataset, "protocol": args.protocol, "graph": args.graph,
                 "complete_dataset": len(subjects) == maximum and sorted(args.replicas) == [1, 2, 3],
                 **aggregate_replicas(rows)}
    print(_write(args.output_root / "aggregate.json", aggregate))


def profile_main():
    from trace_reproduce.profile import count_profile, cse_reference_components

    parser = argparse.ArgumentParser(description="Count executed active MACs for one trial.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--graph", choices=("reference", "optimized", "both"), default="both")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    graphs = ("reference", "optimized") if args.graph == "both" else (args.graph,)
    results = {}
    for graph in graphs:
        runner = TRACEPredictor(args.checkpoint, device=args.device, graph=graph)
        sample = torch.zeros(1, 1, runner.bundle["channels"], 1000, device=runner.device)
        def forward():
            if graph == "reference":
                parts = cse_reference_components(runner.model, sample, runner.dataset)
                if runner.protocol == "loso":
                    return parts["final_logits"]
                return sum(gain * parts[key] for gain, key in zip(runner.gains, ROUTES))
            return runner.normalized_logits(sample)
        results[graph] = count_profile(runner.model, forward)
    print(_write(args.output, {"dataset": runner.dataset, "batch_size": 1, "samples": 1000, "graphs": results}))
