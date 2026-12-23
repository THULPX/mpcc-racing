"""Fetch only pinned runtime inputs. Existing repositories are never reset."""

from pathlib import Path
import hashlib, json, subprocess as sp, tempfile, shutil, argparse

root = Path(__file__).resolve().parent
config = json.loads((root / "inputs.json").read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Verify existing files only")
    parser.add_argument(
        "--references", action="store_true", help="Also fetch reference-only repositories"
    )
    args = parser.parse_args()
    for d in config["repos"]:
        if not d["required"] and not args.references:
            continue
        path = root / "upstream" / d["name"]
        if not path.exists():
            if args.offline:
                raise FileNotFoundError(path)
            path.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                target = Path(tmp) / "source"
                sp.run(["git", "init", "-q", str(target)], check=True)
                for cmd in [
                    ["remote", "add", "origin", d["url"]],
                    ["fetch", "--depth=1", "origin", d["commit"]],
                    ["checkout", "--detach", d["commit"]],
                ]:
                    sp.run(["git", "-C", str(target), *cmd], check=True)
                target.rename(path)
        actual = sp.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != d["commit"]:
            raise RuntimeError(f"Unexpected commit in {path}: {actual}")
        sp.run(["git", "-C", str(path), "diff", "--quiet", "HEAD", "--"], check=True)
        print(d["name"], actual)
    for f in config["files"]:
        path = root / f["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            if args.offline:
                raise FileNotFoundError(path)
            import requests

            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                p = Path(tmp) / "payload"
                with requests.get(f["url"], stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    with p.open("wb") as fp:
                        for chunk in response.iter_content(1024 * 1024):
                            fp.write(chunk)
                verify(p, f["sha256"])
                p.rename(path)
        verify(path, f["sha256"])
        print(f["path"], "OK")
    for n in ("results", "results_v2"):
        (root / n).mkdir(exist_ok=True)


def verify(path, digest):
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")


if __name__ == "__main__":
    main()
