from __future__ import annotations

import hashlib
from pathlib import Path

from laserline.model_registry import UPSTREAM_COMMIT


EXPECTED_UPSTREAM_COMMIT = "eb64fe0b4c24055559cea26299cb485dcb43d8dd"
EXPECTED_MODEL_HASHES = {
    "models/pointnet_utils.py": "ca308e7f3b51cd71ddcb4c611aea1a0a566c3f536694b5ecfe142e24aff959d1",
    "models/pointnet2_utils.py": "77576268ddcb3b95b8a7029824aef45e674902f0f0c4145208ce51d1111fc8ec",
    "models/pointnet_cls.py": "4db4f523d1128ed918fa726d302b223c1b5e1b14cfc45f92bad711372a1d9b8c",
    "models/pointnet2_cls_ssg.py": "49a2b681182e2b5ce5a70d8a91c2ce40e1513db8b9f4e711c97d9f642f01f8e7",
    "models/pointnet2_cls_msg.py": "cc189a4068349e69cf5123836848d7fd9ffe997e0106e692eb82ca4b223df0ec",
    "models/pointnet_sem_seg.py": "8296b5b1d6bfcb0e3be189c983b83f3af7bbdc2b628d0a98fe9b5a6c415a8ba7",
    "models/pointnet2_sem_seg.py": "b211cb377ad98170b9ca9d0bb0b0a0ed52881c398e8deb788246d12f73da4dec",
    "models/pointnet2_sem_seg_msg.py": "8959c95e4217666b813331891b2ad6ce4919ddf9ea62b5d5c42b9fb0a613457c",
}


def _canonical_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"


def test_upstream_commit_pin_is_expected() -> None:
    assert UPSTREAM_COMMIT == EXPECTED_UPSTREAM_COMMIT


def test_upstream_model_files_match_pinned_reference() -> None:
    for relative_path, expected_hash in EXPECTED_MODEL_HASHES.items():
        content = _canonical_text(Path(relative_path))
        actual_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        assert actual_hash == expected_hash, f"{relative_path} diverged from pinned upstream reference"
