"""Prepare the versioned, local BuildKit inputs. No CUDA devices are accessed."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


class Links(HTMLParser):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.files = {}

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href")
        if tag == "a" and href:
            path = urlsplit(href).path
            self.files[unquote(path.rsplit("/", 1)[-1])] = urljoin(self.base, href)


def wheel_url(name, index):
    project = re.sub(r"[-_.]+", "-", name.split("-")[0].lower())
    if project == "torch":
        return "https://download.pytorch.org/whl/cu132/" + quote(name)
    with urlopen(index.rstrip("/") + "/" + project + "/", timeout=60) as response:
        links = Links(response.geturl())
        links.feed(response.read().decode("utf-8"))
    return links.files[name]


def fetch_wheel(entry, args):
    digest, name = entry.split()
    target = args.cache / "wheels" / name

    def matches(f):
        with f.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == digest

    if target.exists() and matches(target):
        return
    if args.offline:
        raise ValueError(f"Missing or invalid cached wheel: {name}")
    partial = target.with_suffix(".partial")
    for attempt in range(4):
        try:
            url = wheel_url(name, args.index)
            if urlsplit(url).scheme != "https":
                raise ValueError("Use an HTTPS wheel index")
            with urlopen(url, timeout=120) as response, partial.open("wb") as fp:
                shutil.copyfileobj(response, fp, length=1 << 20)
            if not matches(partial):
                raise ValueError(f"Wheel digest mismatch: {name}")
            partial.replace(target)
            print("Verified", name, flush=True)
            return
        except (OSError, KeyError, ValueError):
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def get_source(entry, args):
    pkg, rev = entry.split()
    dest = args.cache / "src" / pkg

    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(dest), *cmd], text=True).strip()

    if not (dest / ".git").is_dir():
        if args.offline:
            raise ValueError(f"Missing repository: {pkg}")
        dest.mkdir(exist_ok=True)
        if any(dest.iterdir()):
            raise ValueError(f"Refusing to replace nonempty directory {dest}")
        git("init", "-q")
        git("remote", "add", "origin", f"https://github.com/deepseek-ai/{pkg}.git")
    if (
        not args.offline
        and subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "--verify", "--quiet", "HEAD"],
            stdout=subprocess.DEVNULL,
        ).returncode
    ):
        git("fetch", "--no-tags", "--depth=1", "origin", rev)
        git("checkout", "--detach", rev)
    if git("rev-parse", "HEAD") != rev:
        raise ValueError(f"Wrong revision in {dest}. Use a new cache directory.")
    if not args.offline:
        git("submodule", "update", "--init", "--recursive", "--depth=1")
    status = git("submodule", "status", "--recursive")
    if re.search(r"^[+U-]", status, re.MULTILINE) or git("status", "--porcelain"):
        raise ValueError(f"Unexpected source changes in {dest}")
    print("Verified", pkg, rev, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--offline", action="store_true", help="Only validate the local source and wheel caches")
    p.add_argument("--index", default=os.environ.get("WHEEL_INDEX", "https://pypi.org/simple"))
    args = p.parse_args()
    for dirname in ("src", "wheels"):
        (args.cache / dirname).mkdir(parents=True, exist_ok=True)
    entries = (HERE / "SHA256SUMS").read_text().splitlines()
    allowed = {item.split()[1] for item in entries}
    extra = (
        {path.name for path in (args.cache / "wheels").iterdir() if path.suffix != ".partial"}
        - allowed
        - {"SHA256SUMS"}
    )
    if extra:
        raise ValueError(f"Unexpected files in wheelhouse: {sorted(extra)}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [
            pool.submit(get_source, line, args) for line in (HERE / "vendors").read_text().splitlines()
        ]
        tasks.extend(pool.submit(fetch_wheel, item, args) for item in entries)
        for task in tasks:
            task.result()
    checksum = args.cache / "wheels" / "SHA256SUMS"
    if not checksum.exists() or checksum.read_bytes() != (HERE / "SHA256SUMS").read_bytes():
        shutil.copyfile(HERE / "SHA256SUMS", checksum)
    print(f"Verified {len(entries)} wheels.")


if __name__ == "__main__":
    main()
