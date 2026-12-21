"""Retrieve the public Minari control used by demos.py."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

path = Path(__file__).resolve().parents[1] / "traces/expert.hdf5"
path.parent.mkdir(exist_ok=True)
if not path.exists():
    urlretrieve("https://huggingface.co/datasets/farama-minari/metaworld/resolve/1c174f9e3390f7e92861a1856f5b19e5d7b2fcb7/basketball/expert-v0/data/main_data.hdf5", path)
assert hashlib.sha256(path.read_bytes()).hexdigest() == "a2b56ecd2a39d794500b0a15ce86a5b12c39f35a147652c9e41fc59928e7a0df"
