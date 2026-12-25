"""Ingest of the ASL Citizen dataset (Microsoft Research, non-commercial licence).

The videos and the keypoints made from them may not be shared, so both stay in a
folder outside the repository. Only counts and results are committed.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from signstream.data.keypoints import (
    LANDMARK_COUNT,
    MediaPipeExtractor,
    _fill_nan_time,
    normalize_sequence,
    resample_fps,
    valid_fps,
)

SPLITS = ("train", "val", "test")
TARGET_FPS = 30.0

# The vocabulary of WLASL-100.
WLASL_100: tuple[str, ...] = tuple(
    """book drink computer before chair go clothes who candy cousin deaf fine help no thin walk
    year yes all black cool finish hot like many mother now orange table thanksgiving what woman
    bed blue bowling can dog family fish graduate hat hearing kiss language later man shirt study
    tall white wrong accident apple bird change color corn cow dance dark doctor eat enjoy forget
    give last meet pink pizza play school secretary short time want work africa basketball
    birthday brown but cheat city cook decide full how jacket letter medicine need paint paper
    pull purple right same son tell thursday""".split()
)


def read_metadata(root: Path) -> list[dict[str, str]]:
    """Every clip of the dataset's own train, val and test lists."""
    rows: list[dict[str, str]] = []
    for split in SPLITS:
        with (root / f"{split}.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows.append(
                    {
                        "video": row["Video file"],
                        "gloss": row["Gloss"],
                        "signer": row["Participant ID"],
                        "split": split,
                    }
                )
    return rows


def select_glosses(rows: list[dict[str, str]], words: tuple[str, ...] = WLASL_100) -> dict[str, str]:
    """One ASL Citizen gloss per word.

    ASL Citizen numbers the variants of a sign (DRINK1, DRINK2). The variant with
    the most clips is used, and words without any clip are left out.
    """
    counts = Counter(row["gloss"] for row in rows)
    variants: dict[str, list[str]] = defaultdict(list)
    for gloss in counts:
        variants[re.sub(r"\d+$", "", gloss).lower()].append(gloss)
    return {
        word: min(variants[word], key=lambda gloss: (-counts[gloss], gloss))
        for word in words
        if word in variants
    }


_extractor: MediaPipeExtractor | None = None


def _extract_one(job: tuple[str, str]) -> dict[str, Any]:
    """Save one clip's keypoints; hands that were not found stay NaN."""
    global _extractor
    import cv2

    source, target = job
    name = Path(source).stem
    try:
        if _extractor is None:
            _extractor = MediaPipeExtractor()
        _extractor.reset()
        capture = cv2.VideoCapture(source)
        fps = valid_fps(capture.get(cv2.CAP_PROP_FPS))
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(_extractor.process_frame(frame))
        capture.release()
        if not frames:
            raise RuntimeError("no readable frames")
        raw = np.stack(frames)
        np.savez_compressed(target, keypoints=raw.astype(np.float32), fps=np.float32(fps))
        found = np.isfinite(raw[..., 0])
        return {
            "clip_id": name,
            "status": "ok",
            "frames": len(frames),
            "fps": round(fps, 2),
            "no_left_hand": float(1 - found[:, 0].mean()),
            "no_right_hand": float(1 - found[:, 21].mean()),
            "no_pose": float(1 - found[:, 42].mean()),
        }
    except Exception as exc:  # noqa: BLE001 - one bad video must not stop the ingest
        return {"clip_id": name, "status": "failed", "error": str(exc)}


def extract_all(root: Path, workers: int = 4) -> list[dict[str, Any]]:
    """Extract every selected clip that has no keypoint file yet."""
    rows = read_metadata(root)
    chosen = set(select_glosses(rows).values())
    out = root / "keypoints"
    out.mkdir(exist_ok=True)
    log_path = root / "extraction.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            done[record["clip_id"]] = record
    jobs = [
        (str(root / "videos" / row["video"]), str(out / f"{Path(row['video']).stem}.npz"))
        for row in rows
        if row["gloss"] in chosen and Path(row["video"]).stem not in done
    ]
    with ProcessPoolExecutor(workers) as pool, log_path.open("a", encoding="utf-8") as log:
        for record in pool.map(_extract_one, jobs, chunksize=4):
            done[record["clip_id"]] = record
            log.write(json.dumps(record) + "\n")
            log.flush()
    return list(done.values())


def load_clip(path: Path, *, trim: bool = True) -> np.ndarray:
    """Normalized keypoints at 30 frames per second.

    With ``trim``, the frames before the first and after the last detected hand
    are dropped: they show the signer at rest.
    """
    with np.load(path) as data:
        raw, fps = data["keypoints"], float(data["fps"])
    hands = np.isfinite(raw[:, 0, 0]) | np.isfinite(raw[:, 21, 0])
    if trim and hands.any():
        seen = np.flatnonzero(hands)
        raw = raw[seen[0] : seen[-1] + 1]
    sequence = resample_fps(_fill_nan_time(raw), fps, TARGET_FPS)
    assert sequence.shape[1] == LANDMARK_COUNT
    return normalize_sequence(sequence)
