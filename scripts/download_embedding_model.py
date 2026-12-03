"""Download the embedding model (BAAI/bge-small-en-v1.5) into ``models/``.

Usage (from the project root):
    python -m scripts.download_embedding_model [--force] [--revision <commit>]

Verify afterwards with:
    pytest tests/test_embedding_model.py -v
"""

from __future__ import annotations

import argparse

from app.config import get_settings
from scripts.hf_download import download_model


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--revision", default=None, help="repo branch/tag/commit (default: main)")
    args = parser.parse_args()

    download_model(
        repo_id=settings.embedding_model_id,
        target_dir=settings.embedding_model_dir,
        revision=args.revision,
        force=args.force,
    )


if __name__ == "__main__":
    main()
