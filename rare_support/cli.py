"""Run PA-BFE, train a fixed support, and evaluate its saved reader."""
from __future__ import annotations

import argparse
from dataclasses import fields, replace
import json
from pathlib import Path

from .data import check_disjoint, load_development, load_split, metadata, split_options
from .search import search


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_support(value, width):
    if value is None or value == "all":
        return tuple(range(width))
    items = value.split(",")
    if all(item.strip().isdecimal() for item in items):
        values = [int(item) for item in items]
    else:
        values = json.loads(Path(value).read_text(encoding="utf-8"))
        if isinstance(values, dict):
            values = values["channels"]
    channels = tuple(sorted(values))
    if not channels or len(set(channels)) != len(channels) or min(channels) < 0 or max(channels) >= width:
        raise ValueError("Choose unique native channel indices within the cached feature width.")
    return channels


def training_setup(args):
    from .training import Trainer, TrainingConfig
    settings = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    if args.cache is not None:
        settings["cache"] = args.cache
    if "cache" not in settings:
        raise ValueError("Provide --cache or a cache path in --config.")
    cache = settings["cache"]
    train, val, info = load_development(cache)
    names = {field.name for field in fields(TrainingConfig)}
    parameters = {key: value for key, value in info.items() if key in names}
    parameters.update(settings.get("training", {}))
    for name in names:
        value = getattr(args, name, None)
        if value is not None:
            parameters[name] = value
    if args.command == "stg":
        parameters["seed"] = args.selector_seed
    config = TrainingConfig(**parameters)
    device = args.device or settings.get("device", "cuda")
    return Trainer(train, val, config, device)


def run_train(args):
    trainer = training_setup(args)
    support = parse_support(args.channels, trainer.num_channels)
    result = trainer.train(support, output_path=args.output)
    print(json.dumps({"channels": list(result.channels), "development_dice": result.score,
                      "best_step": result.best_step}))


def run_search(args):
    from .training import save_checkpoint

    output = Path(args.output)
    if any((output / name).exists() for name in ("full.pt", "selected.pt", "support.json")):
        raise ValueError("Choose a new search output directory.")
    if not 0 < args.epsilon < float("inf"):
        raise ValueError("epsilon must be positive and finite.")
    trainer = training_setup(args)
    initial = parse_support(args.initial, trainer.num_channels)
    current = trainer.train(range(trainer.num_channels), output_path=output / "full.pt")
    floor = current.score - args.epsilon
    scores = {current.channels: current.score}

    def evaluate(channels):
        nonlocal current
        if channels not in scores:
            candidate = trainer.train(channels)
            scores[channels] = candidate.score
            if candidate.score >= floor:
                current = candidate
        return scores[channels]

    result = search(initial, evaluate, lambda channels: trainer.rank(current.model, channels), floor)
    save_checkpoint(current, output / "selected.pt", trainer.config, trainer.mean, trainer.class_weights)
    report = {"channels": result.support, "development_dice": result.score, "floor": floor,
              "candidate_checks": result.candidate_checks,
              "failed_single_deletions": result.failed_single_deletions}
    write_json(output / "support.json", report)
    print(json.dumps(report))


def run_evaluate(args):
    from .training import evaluate_model, load_checkpoint
    result, config, mean = load_checkpoint(args.checkpoint, args.device)
    info = metadata(args.cache)
    classes = args.foreground_classes or info.get(f"{args.split}_foreground_classes")
    if classes is not None:
        config = replace(config, foreground_classes=tuple(classes))
    split = load_split(args.cache, args.split, **split_options(info))
    # Membership records can detect accidental reuse of a development patient.
    other = [load_split(args.cache, role, **split_options(info)) for role in ("train", "val")
             if role != args.split and (Path(args.cache) / role / "records.json").exists()]
    check_disjoint(split, *other)
    score = evaluate_model(result.model, result.channels, split, mean, config, args.device)
    report = {"split": args.split, "channels": list(result.channels), "dice": score,
              "metric": config.metric, "foreground_classes": config.foreground_classes}
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report))


def run_stg(args):
    from .stg import propose
    channels = propose(training_setup(args), args.regularization)
    write_json(args.output, {"channels": list(channels)})
    print(json.dumps({"channels": list(channels)}))


def parser():
    root = argparse.ArgumentParser(description="PA-BFE search over frozen native feature maps.")
    commands = root.add_subparsers(dest="command", required=True)
    for command, function in (("search", run_search), ("train", run_train), ("stg", run_stg)):
        sub = commands.add_parser(command)
        sub.add_argument("--config", help="JSON file with cache, training and device settings")
        sub.add_argument("--cache")
        sub.add_argument("--num-classes", type=int)
        sub.add_argument("--metric", choices=("image", "pooled"))
        sub.add_argument("--foreground-classes", type=lambda value: tuple(map(int, value.split(","))))
        sub.add_argument("--ignore-index", type=int)
        sub.add_argument("--reader", choices=("unet", "mlp"))
        sub.add_argument("--steps", type=int)
        sub.add_argument("--batch-size", type=int)
        sub.add_argument("--eval-interval", type=int)
        if command != "stg":
            sub.add_argument("--seed", type=int)
        sub.add_argument("--device")
        sub.add_argument("--output", required=True)
        sub.set_defaults(function=function)
        if command == "search":
            sub.add_argument("--epsilon", type=float, default=0.02)
            sub.add_argument("--initial", default="all", help="all, comma-separated native indices, or support JSON")
        elif command == "train":
            sub.add_argument("--channels", default="all")
        else:
            sub.add_argument("--regularization", type=float, required=True)
            sub.add_argument("--selector-seed", type=int, default=1701)
    sub = commands.add_parser("evaluate")
    sub.add_argument("--cache", required=True)
    sub.add_argument("--checkpoint", required=True)
    sub.add_argument("--split", choices=("val", "test"), default="test")
    sub.add_argument("--device", default="cuda")
    sub.add_argument("--output")
    sub.add_argument("--foreground-classes", type=lambda value: tuple(map(int, value.split(","))))
    sub.set_defaults(function=run_evaluate)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        args.function(args)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser().error(str(error))


if __name__ == "__main__":
    main()
