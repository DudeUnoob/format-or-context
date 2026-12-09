"""Download the cached residual-stream activations (acts.npz) from the GitHub release.

They are too large for git (~320 MB), so they are attached to release `activations-v1`.
Extracts to results/<model>/acts.npz (pilot) and results/v2/<model>/acts.npz (v2).

    python scripts/fetch_activations.py            # both sets
    python scripts/fetch_activations.py v2         # only v2 (~240 MB)
"""
import os, sys, urllib.request, zipfile

REPO = "DudeUnoob/format-or-context"
TAG = "activations-v1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(which):
    for name in which:
        url = f"https://github.com/{REPO}/releases/download/{TAG}/acts-{name}.zip"
        dst = os.path.join(ROOT, f"acts-{name}.zip")
        print("downloading", url)
        urllib.request.urlretrieve(url, dst)
        with zipfile.ZipFile(dst) as z:
            for m in z.namelist():  # refuse anything that would land outside results/
                if not m.startswith("results/") or ".." in m:
                    raise SystemExit(f"unexpected path in archive: {m}")
            z.extractall(ROOT)
            print(" extracted", len(z.namelist()), "files")
        os.remove(dst)


if __name__ == "__main__":
    main(sys.argv[1:] or ["pilot", "v2"])
