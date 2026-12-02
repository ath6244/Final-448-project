"""Download LIAR (if missing) and build the stratified test sample + a valid-split prompt-dev sample."""
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fcc.config import DATA_RAW, LABELS, LIAR_URL, ROOT
from fcc.data import correct_history, load_split, make_sample, public_frame


def download():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for s in ("train", "valid", "test"):
        f = DATA_RAW / f"{s}.tsv"
        if not f.exists():
            print("downloading", s)
            urllib.request.urlretrieve(LIAR_URL.format(split=s), f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    download()
    test = correct_history(load_split("test"))
    print("test rows:", len(test), test["label"].value_counts().reindex(LABELS).to_dict())
    s = public_frame(make_sample(test, a.n_per_class, a.seed))
    out = ROOT / "data" / f"sample_{a.n_per_class * len(LABELS)}.csv"
    s.to_csv(out, index=False)
    print("wrote", out, len(s))
    valid = public_frame(make_sample(correct_history(load_split("valid")), 5, a.seed))
    valid.to_csv(ROOT / "data" / "valid_30.csv", index=False)
    print("wrote data/valid_30.csv (prompt development only)")


if __name__ == "__main__":
    main()
