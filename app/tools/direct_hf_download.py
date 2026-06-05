import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import requests
from huggingface_hub import HfApi


ENDPOINT = "https://huggingface.co"
INCLUDE_SUFFIXES = (".json", ".txt", ".safetensors")


def iter_repo_files(repo_id: str) -> Iterable[tuple[str, int]]:
    api = HfApi(endpoint=ENDPOINT)
    info = api.model_info(repo_id, files_metadata=True)
    for sibling in info.siblings:
        name = sibling.rfilename
        if name.endswith(INCLUDE_SUFFIXES):
            yield name, int(getattr(sibling, "size", 0) or 0)


def resolve_url(repo_id: str, filename: str) -> str:
    return f"{ENDPOINT}/{repo_id}/resolve/main/{filename}"


def read_done(path: Path) -> set[int]:
    if not path.exists():
        return set()
    try:
        return set(json.loads(path.read_text()))
    except Exception:
        return set()


def write_done(path: Path, done: set[int]) -> None:
    path.write_text(json.dumps(sorted(done)))


def download_small(session: requests.Session, repo_id: str, filename: str, dest: Path, expected_size: int) -> None:
    if dest.exists() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        print(f"SKIP {filename}", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = resolve_url(repo_id, filename)
    for attempt in range(1, 6):
        try:
            with session.get(url, stream=True, timeout=(30, 180), allow_redirects=True) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            f.write(block)
            if expected_size > 0 and tmp.stat().st_size != expected_size:
                raise RuntimeError(f"size mismatch for {filename}: {tmp.stat().st_size} != {expected_size}")
            tmp.replace(dest)
            print(f"DONE {filename}", flush=True)
            return
        except Exception as exc:
            print(f"RETRY {attempt} {filename}: {exc}", flush=True)
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"failed to download {filename}")


def download_large(
    repo_id: str,
    filename: str,
    dest: Path,
    expected_size: int,
    workers: int,
    chunk_size: int,
) -> None:
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"SKIP {filename}", flush=True)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    state = dest.with_suffix(dest.suffix + ".parts.json")
    part.touch(exist_ok=True)
    with part.open("r+b") as f:
        f.truncate(expected_size)

    chunks = []
    for index, start in enumerate(range(0, expected_size, chunk_size)):
        end = min(expected_size - 1, start + chunk_size - 1)
        chunks.append((index, start, end))

    done = read_done(state)
    lock = threading.Lock()
    remaining = [chunk for chunk in chunks if chunk[0] not in done]
    print(
        f"FETCH {filename} size={expected_size / 1024**3:.2f} GiB chunks={len(chunks)} remaining={len(remaining)}",
        flush=True,
    )

    def fetch_chunk(index: int, start: int, end: int) -> int:
        url = resolve_url(repo_id, filename)
        headers = {"Range": f"bytes={start}-{end}"}
        for attempt in range(1, 8):
            try:
                with requests.get(
                    url,
                    headers=headers,
                    stream=True,
                    timeout=(30, 240),
                    allow_redirects=True,
                ) as response:
                    if response.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {response.status_code}")
                    pos = start
                    with part.open("r+b") as f:
                        f.seek(start)
                        for block in response.iter_content(chunk_size=1024 * 1024):
                            if block:
                                f.write(block)
                                pos += len(block)
                    if pos != end + 1:
                        raise RuntimeError(f"short chunk {pos - start} != {end - start + 1}")
                with lock:
                    done.add(index)
                    write_done(state, done)
                    print(f"CHUNK {filename} {len(done)}/{len(chunks)}", flush=True)
                return index
            except Exception as exc:
                print(f"RETRY chunk={index} attempt={attempt} {filename}: {exc}", flush=True)
                time.sleep(min(60, 2**attempt))
        raise RuntimeError(f"failed chunk {index} for {filename}")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch_chunk, *chunk) for chunk in remaining]
        for future in as_completed(futures):
            future.result()

    if part.stat().st_size != expected_size:
        raise RuntimeError(f"size mismatch for {filename}: {part.stat().st_size} != {expected_size}")
    part.replace(dest)
    state.unlink(missing_ok=True)
    print(f"DONE {filename}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("local_dir")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-mb", type=int, default=64)
    parser.add_argument("--large-mb", type=int, default=32)
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = ENDPOINT
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    local_dir = Path(args.local_dir)
    files = list(iter_repo_files(args.repo_id))
    total = sum(size for _, size in files)
    print(f"START {args.repo_id} files={len(files)} total={total / 1024**3:.2f} GiB", flush=True)

    session = requests.Session()
    for filename, size in files:
        dest = local_dir / filename
        if size >= args.large_mb * 1024 * 1024:
            download_large(
                args.repo_id,
                filename,
                dest,
                size,
                workers=max(1, args.workers),
                chunk_size=max(1, args.chunk_mb) * 1024 * 1024,
            )
        else:
            download_small(session, args.repo_id, filename, dest, size)

    print(f"ALL_DONE {args.repo_id} {local_dir}", flush=True)


if __name__ == "__main__":
    main()
