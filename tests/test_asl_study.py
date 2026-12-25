"""The ASL Citizen ingest and study, on made-up files (the real data may not be shared)."""

import json

import numpy as np
import pytest

from signstream import asl_study
from signstream.data import asl_citizen


def _write(root, signers):
    rng = np.random.default_rng(0)
    (root / "keypoints").mkdir(parents=True)
    log = []
    for split, people in signers.items():
        lines = ["Participant ID,Video file,Gloss,ASL-LEX Code"]
        for person in people:
            for gloss in ("BOOK", "DRINK1", "DRINK2", "ZEBRA"):
                if gloss == "DRINK2" and split != "train":
                    continue
                name = f"{person}-{gloss}"
                lines.append(f"{person},{name}.mp4,{gloss},X")
                points = rng.random((40, 61, 3)).astype(np.float32)
                points[:5, :42] = np.nan
                np.savez(root / "keypoints" / f"{name}.npz", keypoints=points, fps=30.0)
                log.append({"clip_id": name, "status": "ok", "frames": 40, "no_left_hand": 0.1,
                            "no_right_hand": 0.1})
        (root / f"{split}.csv").write_text("\n".join(lines))
    (root / "extraction.jsonl").write_text("\n".join(json.dumps(r) for r in log))


def test_most_common_variant_is_used(tmp_path):
    _write(tmp_path, {"train": ["A"], "val": ["B"], "test": ["C"]})
    chosen = asl_citizen.select_glosses(asl_citizen.read_metadata(tmp_path), ("book", "drink", "tea"))
    assert chosen == {"book": "BOOK", "drink": "DRINK1"}


def test_build_and_train(tmp_path):
    _write(tmp_path, {"train": ["A", "D"], "val": ["B"], "test": ["C"]})
    summary = asl_study.build(tmp_path)
    assert summary["signs"] == 2
    assert summary["clips"] == {"train": 4, "val": 2, "test": 2}
    assert summary["signers"] == {"train": 2, "val": 1, "test": 1}
    data = asl_study.load(tmp_path)
    assert data[0].shape == (8, 48, 61, 3) and np.isfinite(data[0]).all()
    result = asl_study.train_network("bigru", data, classes=2, seed=1, max_epochs=2)
    assert result["probs"].shape == (2, 2)


def test_shared_signer_is_refused(tmp_path):
    _write(tmp_path, {"train": ["A"], "val": ["B"], "test": ["A"]})
    with pytest.raises(ValueError, match="share a signer"):
        asl_study.build(tmp_path)


def test_signer_report_has_no_names():
    report = asl_study.by_signer(np.array([1.0, 1.0, 0.0, 0.0]), ["P1", "P1", "P2", "P2"])
    assert [r["top1"] for r in report["signers"]] == [0.0, 1.0]
    assert "P1" not in json.dumps(report)
