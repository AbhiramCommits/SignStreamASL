"""Training and evaluation on real signing (ASL Citizen).

Run ``python -m signstream.asl_study extract``, then ``build`` and ``train``. Clips stay in the
dataset folder outside the repository. The report holds totals only: signers are
numbered by accuracy, so no result can be traced to a participant.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW

from signstream.config import ModelConfig
from signstream.data.asl_citizen import (
    SPLITS,
    extract_all,
    load_clip,
    read_metadata,
    select_glosses,
)
from signstream.data.dataset import SignClipDataset
from signstream.data.keypoints import resample_sequence
from signstream.models import PooledLinearProbe, build_model
from signstream.models.baselines import pooled_features
from signstream.train import _stratified_subset, _warmup_cosine, set_seed

DEFAULT_ROOT = Path.home() / ".cache" / "asl-citizen"
SEQ_LEN = 48
SEEDS = (11, 12, 13)
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
PROBE_C = (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0)
BATCH = 64
MAX_EPOCHS = 150
PATIENCE = 20


def check_signers(records: list[dict[str, Any]]) -> dict[str, int]:
    """Number of signers per split; fails if one signer is in two splits."""
    signers = {s: {r["signer"] for r in records if r["split"] == s} for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if signers[a] & signers[b]:
            raise ValueError(f"{a} and {b} share a signer")
    return {split: len(found) for split, found in signers.items()}


def build(root: Path) -> dict[str, Any]:
    """Turn the keypoint files into one array, and count what was used."""
    rows = read_metadata(root)
    chosen = select_glosses(rows)
    labels = {gloss: index for index, gloss in enumerate(chosen.values())}
    log = [json.loads(line) for line in (root / "extraction.jsonl").read_text().splitlines()]
    status = {record["clip_id"]: record for record in log}
    records, clips, missing = [], [], 0
    for row in rows:
        if row["gloss"] not in labels:
            continue
        clip_id = Path(row["video"]).stem
        if status.get(clip_id, {}).get("status") != "ok":
            missing += 1
            continue
        clips.append(resample_sequence(load_clip(root / "keypoints" / f"{clip_id}.npz"), SEQ_LEN))
        records.append(
            {
                "clip_id": clip_id,
                "label_id": labels[row["gloss"]],
                "signer": row["signer"],
                "split": row["split"],
                "valid_length": SEQ_LEN,
            }
        )
    np.save(root / "clips.npy", np.stack(clips).astype(np.float32))
    (root / "index.json").write_text(json.dumps(records), encoding="utf-8")
    used = [status[r["clip_id"]] for r in records]
    summary = {
        "signs": len(chosen),
        "clips": dict(Counter(r["split"] for r in records)),
        "signers": check_signers(records),
        "clips_not_extracted": missing,
        "clips_without_any_hand": sum(
            u["no_left_hand"] == 1 and u["no_right_hand"] == 1 for u in used
        ),
        "median_frames": float(np.median([u["frames"] for u in used])),
    }
    (root / "build.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load(root: Path) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, list[str]]]:
    records = json.loads((root / "index.json").read_text(encoding="utf-8"))
    ids = {s: [r["clip_id"] for r in records if r["split"] == s] for s in SPLITS}
    return np.load(root / "clips.npy"), records, ids


def _tensors(dataset: SignClipDataset, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    items = [dataset[i] for i in indices]
    return torch.stack([x for x, _ in items]), torch.stack([y for _, y in items])


@torch.no_grad()
def _predict(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return torch.cat([model(part).softmax(-1) for part in x.split(256)]).numpy()


def scores(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    order = np.argsort(-probs, axis=1)
    per_class = [float((order[y == c, 0] == c).mean()) for c in np.unique(y)]
    return {
        "top1": float((order[:, 0] == y).mean()),
        "top5": float((order[:, :5] == y[:, None]).any(1).mean()),
        "mean_per_sign_top1": float(np.mean(per_class)),
    }


def train_network(
    name: str,
    data: tuple[np.ndarray, list[dict[str, Any]], dict[str, list[str]]],
    *,
    classes: int,
    seed: int,
    fraction: float = 1.0,
    max_epochs: int = MAX_EPOCHS,
) -> dict[str, Any]:
    """Train until validation accuracy stops rising; test once, at the best epoch.

    A smaller share of labels gets proportionally more epochs, so every run has the
    same budget of update steps.
    """
    set_seed(seed)
    clips, records, ids = data
    train = SignClipDataset(clips, records, ids["train"], target_len=SEQ_LEN, augment=True)
    picked = _stratified_subset(train.labels, fraction, seed)
    x_val, y_val = _tensors(
        SignClipDataset(clips, records, ids["val"]), list(range(len(ids["val"])))
    )
    epochs = round(max_epochs * len(ids["train"]) / len(picked))
    patience = round(PATIENCE * epochs / max_epochs)
    config = dataclasses.replace(ModelConfig(), num_classes=classes, dropout=0.3)
    model = build_model(name, config)
    assert isinstance(model, nn.Module)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    steps = epochs * int(np.ceil(len(picked) / BATCH))
    scheduler = _warmup_cosine(optimizer, steps, 0.05)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    order = np.random.default_rng(seed)
    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        train.seed = seed + 1_000_003 * epoch  # new augmentation every epoch
        model.train()
        for batch in np.array_split(order.permutation(picked), int(np.ceil(len(picked) / BATCH))):
            x, y = _tensors(train, [int(i) for i in batch])
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        top1 = scores(_predict(model, x_val), y_val.numpy())["top1"]
        if top1 > best:
            best, best_epoch, best_state = top1, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    x_test, y_test = _tensors(
        SignClipDataset(clips, records, ids["test"]), list(range(len(ids["test"])))
    )
    probs = _predict(model, x_test)
    return {
        "model": name,
        "seed": seed,
        "fraction": fraction,
        "train_clips": len(picked),
        "best_epoch": best_epoch,
        "val_top1": best,
        "test": scores(probs, y_test.numpy()),
        "probs": probs,
    }


def train_probe(
    data: tuple[np.ndarray, list[dict[str, Any]], dict[str, list[str]]],
) -> dict[str, Any]:
    """Logistic regression on per-clip averages, with its strength chosen on validation."""
    clips, records, ids = data
    parts = {
        s: _tensors(SignClipDataset(clips, records, ids[s]), list(range(len(ids[s]))))
        for s in SPLITS
    }
    assert pooled_features(parts["val"][0]).shape[1] == 427
    best: dict[str, Any] = {"val_top1": -1.0}
    for c in PROBE_C:
        probe = PooledLinearProbe(max_iter=2000)
        probe.classifier.set_params(C=c, n_jobs=None)
        probe.fit(parts["train"][0].numpy(), parts["train"][1].numpy())
        val = scores(probe.predict_proba(parts["val"][0]), parts["val"][1].numpy())["top1"]
        if val > best["val_top1"]:
            best = {"model": "linear_probe", "C": c, "val_top1": val, "probe": probe}
    probs = best.pop("probe").predict_proba(parts["test"][0])
    return {**best, "test": scores(probs, parts["test"][1].numpy()), "probs": probs}


def by_signer(correct: np.ndarray, signers: list[str], draws: int = 2000) -> dict[str, Any]:
    """Accuracy per test signer, lowest first, and an interval that resamples signers.

    ``correct`` is the share of runs that got each clip right.
    """
    names = np.array(signers)
    groups = [correct[names == name] for name in np.unique(names)]
    rng = np.random.default_rng(0)
    means = []
    for _ in range(draws):
        picked = rng.integers(0, len(groups), len(groups))
        means.append(np.concatenate([groups[i] for i in picked]).mean())
    rows = sorted((float(g.mean()), len(g)) for g in groups)
    return {
        "signers": [{"rank": i + 1, "clips": n, "top1": t} for i, (t, n) in enumerate(rows)],
        "interval_95": [float(v) for v in np.percentile(means, [2.5, 97.5])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["extract", "build", "train"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=Path("results/asl_citizen.json"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--share", default="0/1", help="i/n: only train every n-th run, no report")
    args = parser.parse_args()
    if args.step == "extract":
        print(Counter(r["status"] for r in extract_all(args.root)))
        return
    if args.step == "build":
        print(json.dumps(build(args.root), indent=2))
        return
    torch.set_num_threads(args.threads)
    data = load(args.root)
    _, records, ids = data
    summary = json.loads((args.root / "build.json").read_text(encoding="utf-8"))
    test = [r for r in records if r["split"] == "test"]
    y = np.array([r["label_id"] for r in test])
    cache = args.root / "runs"
    cache.mkdir(exist_ok=True)

    def run(name: str, seed: int, fraction: float) -> dict[str, Any]:
        path = cache / f"{name}_{seed}_{fraction}.npz"
        if path.exists():  # an interrupted study continues where it stopped
            with np.load(path) as saved:
                return {**json.loads(str(saved["meta"])), "probs": saved["probs"]}
        began = time.perf_counter()
        result = train_network(name, data, classes=summary["signs"], seed=seed, fraction=fraction)
        meta = {k: v for k, v in result.items() if k != "probs"}
        np.savez(path, meta=json.dumps(meta), probs=result["probs"])
        print(json.dumps(meta), f"{time.perf_counter() - began:.0f} s", flush=True)
        return result

    plan = [(name, seed, 1.0) for seed in SEEDS for name in ("pose_transformer", "bigru")]
    plan += [("pose_transformer", seed, f) for f in FRACTIONS[:-1] for seed in SEEDS]
    share, shares = (int(v) for v in args.share.split("/"))
    results = [run(*job) for job in plan[share::shares]]
    if shares > 1:
        return
    probe = train_probe(data)
    print("linear_probe", probe["C"], probe["test"], flush=True)
    full = [r for r in results if r["model"] == "pose_transformer" and r["fraction"] == 1.0]
    correct = np.mean([r["probs"].argmax(1) == y for r in full], axis=0)
    mixed: Counter[tuple[str, str]] = Counter()
    names = list(select_glosses(read_metadata(args.root)))
    for r in full:
        for true, guess in zip(y, r["probs"].argmax(1), strict=True):
            if true != guess:
                mixed[(names[true], names[guess])] += 1
    report = {
        "dataset": summary,
        "chance_top1": 1 / summary["signs"],
        "linear_probe": {k: v for k, v in probe.items() if k != "probs"},
        "runs": [{k: v for k, v in r.items() if k != "probs"} for r in results],
        "transformer_by_signer": by_signer(correct, [r["signer"] for r in test]),
        "transformer_most_mixed_up": [
            {"sign": a, "read_as": b, "times_in_3_runs": n} for (a, b), n in mixed.most_common(10)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
