"""Download selected inference weights from the repository's Release assets."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from urllib.request import Request, urlopen


def download_weights(output_root, *, dataset=None, protocol=None, replicas=None, token=None):
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
    token = token or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    headers = {"User-Agent": "TRACE-inference", "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    url = f"https://api.github.com/repos/{manifest['repository']}/releases/tags/{manifest['release_tag']}"
    with urlopen(Request(url, headers=headers)) as response:
        release = json.load(response)
    assets = {row["name"]: row for row in release["assets"]}
    chosen = [row for row in manifest["assets"]
              if (dataset is None or row["dataset"] == dataset)
              and (protocol is None or row["protocol"] == protocol)
              and (replicas is None or row["replica"] in replicas)]
    if not chosen:
        raise ValueError("no checkpoints match the requested selection")
    destination = Path(output_root).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for row in chosen:
        asset = assets[row["name"]]
        request_headers = dict(headers, Accept="application/octet-stream")
        # API assets support authenticated downloads while the repository is private.
        asset_url = asset["url"] if token else asset["browser_download_url"]
        with tempfile.TemporaryDirectory(prefix="trace-download-") as scratch:
            archive_path = Path(scratch) / row["name"]
            with urlopen(Request(asset_url, headers=request_headers)) as response, archive_path.open("wb") as target:
                shutil.copyfileobj(response, target)
            if archive_path.stat().st_size != row["size_bytes"]:
                raise RuntimeError(f"incomplete download: {row['name']}")
            with tarfile.open(archive_path, "r:gz") as archive:
                for member in archive.getmembers():
                    relative = PurePosixPath(member.name)
                    if relative.is_absolute() or ".." in relative.parts or member.issym() or member.islnk():
                        raise ValueError("unexpected archive path or link")
                    target = destination.joinpath(*relative.parts)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.extractfile(member) as source, target.open("wb") as output:
                            shutil.copyfileobj(source, output)
                    else:
                        raise ValueError("unsupported archive member")
        print(f"Downloaded {row['name']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("bcic2a", "bcic2b", "openbmi"))
    parser.add_argument("--protocol", choices=("loso", "cross_session"))
    parser.add_argument("--replicas", type=int, choices=(1, 2, 3), nargs="+")
    parser.add_argument("--output-root", type=Path, default=Path("."))
    args = parser.parse_args()
    download_weights(args.output_root, dataset=args.dataset, protocol=args.protocol, replicas=args.replicas)


if __name__ == "__main__":
    main()
