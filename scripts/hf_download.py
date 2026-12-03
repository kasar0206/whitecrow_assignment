"""Shared helper: download a Hugging Face model repo into a project directory.

The weights are placed in a plain folder (``models/<name>``) instead of the
hidden global HF cache, so the app can load them offline and the location is
easy to see. Only the PyTorch weights are downloaded (safetensors preferred);
ONNX/OpenVINO/TF/Flax copies are skipped to save disk space.

A ``download_manifest.json`` records the exact repo commit that was downloaded,
so results can be reproduced.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

MANIFEST_NAME = "download_manifest.json"

_ALWAYS_IGNORE = [
    "onnx/*",
    "openvino/*",
    "*.onnx",
    "*.h5",
    "*.msgpack",
    "*.ot",
    "tf_model*",
    "flax_model*",
    "rust_model*",
    "coreml/*",
]


def _has_weights(directory: Path) -> bool:
    return (directory / "model.safetensors").is_file() or (
        directory / "pytorch_model.bin"
    ).is_file()


def download_model(
    repo_id: str,
    target_dir: Path,
    revision: str | None = None,
    force: bool = False,
) -> Path:
    """Download ``repo_id`` into ``target_dir`` and return the directory."""
    target_dir = Path(target_dir)
    manifest_path = target_dir / MANIFEST_NAME

    if not force and _has_weights(target_dir) and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(
            f"[skip] {repo_id} already present in {target_dir} "
            f"(commit {manifest.get('commit', '?')[:10]}). Use --force to re-download."
        )
        return target_dir

    api = HfApi()
    info = api.model_info(repo_id, revision=revision)
    repo_files = {sibling.rfilename for sibling in (info.siblings or [])}

    ignore = list(_ALWAYS_IGNORE)
    if "model.safetensors" in repo_files:
        ignore.append("*.bin")  # safetensors present: skip the duplicate .bin

    print(f"[download] {repo_id} @ {info.sha[:10]} -> {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        revision=info.sha,  # pin to the exact commit we just resolved
        local_dir=target_dir,
        ignore_patterns=ignore,
        force_download=force,
    )

    if not _has_weights(target_dir):
        raise RuntimeError(
            f"Download of {repo_id} finished but no weights were found in {target_dir}."
        )

    manifest = {
        "repo_id": repo_id,
        "commit": info.sha,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    size_mb = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file()) / 1e6
    print(f"[done] {repo_id}: {size_mb:.1f} MB in {target_dir}")
    return target_dir
