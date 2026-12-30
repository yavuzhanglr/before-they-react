"""Download only the pinned pretrained encoder and verify both files."""

import hashlib, shutil
from urllib.request import urlopen
from pathlib import Path
from btr.media import BACKBONE, REVISION


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


folder = Path(__file__).resolve().parent / "encoder"
folder.mkdir(exist_ok=True)
for name, sha in [
    ("config.json", "6d3c7afb3d1430fa478757425cc9be2fcc50a17bfbf58921e8a9e65bb3b5c568"),
    (
        "model.safetensors",
        "065cfde56f97671da4d196e1a3a6d3cf9304dcad92eb671e3632a6c6cdd04f73",
    ),
]:
    p = folder / name
    if p.exists() and digest(p) == sha:
        continue
    tmp = p.with_suffix(".part")
    print("Downloading", name, "from Hugging Face. The weights are 346 MB.", flush=True)
    with (
        urlopen(
            f"https://huggingface.co/{BACKBONE}/resolve/{REVISION}/{name}", timeout=180
        ) as src,
        tmp.open("wb") as dst,
    ):
        shutil.copyfileobj(src, dst, length=1024**2)
    if digest(tmp) != sha:
        raise RuntimeError("Encoder verification failed. Run setup again.")
    tmp.replace(p)
print("Encoder ready for offline use.")
