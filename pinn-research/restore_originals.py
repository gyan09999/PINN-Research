"""Reconstruct the original 364-file distribution in a new folder and verify it."""
from pathlib import Path
from hashlib import sha256
import shutil
import sys
import numpy as np

def restore(target):
    base = Path(__file__).resolve().parent
    target.mkdir(parents=True, exist_ok=False)
    manifest = base / "ORIGINAL_SHA256SUMS"
    count = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        src = base / name
        out = target / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if name == "PINN_compendium.pdf":
            with out.open("wb") as fp:
                for i in range(2):
                    with (base / "original" / (name + ".part" + str(i))).open("rb") as part:
                        shutil.copyfileobj(part, fp)
        elif name.startswith("atlas/") and name.endswith(".npz"):
            with np.load(src, allow_pickle=False) as main, np.load(src.with_suffix(".members.npz"), allow_pickle=False) as extra:
                arrays = {}
                for key in main.files:
                    arrays[key] = main[key]
                    if key == "params":
                        arrays["pred"] = extra["pred"]
                np.savez(out, **arrays)
        else:
            shutil.copyfile(src, out)
        if sha256(out.read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch for " + name)
        count += 1
    shutil.copyfile(manifest, target / "SHA256SUMS")
    print("Verified", count, "payload files and copied the original manifest.")

if __name__ == "__main__":
    restore(Path(sys.argv[1] if len(sys.argv)>1 else "../pinn-original"))
