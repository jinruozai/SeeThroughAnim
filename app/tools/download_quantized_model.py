import argparse
import os

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    print(f"START {args.repo_id}", flush=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
        max_workers=args.workers,
    )
    print(f"DONE {args.repo_id} {path}", flush=True)


if __name__ == "__main__":
    main()
