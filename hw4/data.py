import ast
import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "splits/hw4.csv"


def canon(s):
    """Kaggle form of a number string (1220, 17.7, 9/10), None when it is not a number; never turns 0.5 into 1/2."""
    s = str(s).strip().replace("−", "-").replace(",", ".")
    mixed = re.fullmatch(r"(-?)(\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if mixed:
        sign, whole, a, b = mixed.groups()
        if int(b) == 0:
            return None
        return str((-1 if sign else 1) * (int(whole) + Fraction(int(a), int(b))))
    s = re.sub(r"\s", "", s)
    frac = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if frac:
        a, b = map(int, frac.groups())
        return str(Fraction(a, b)) if b else None
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        s = format(Decimal(s), "f")
        s = s.rstrip("0").rstrip(".") if "." in s else s
        return "0" if s == "-0" else s
    return None


class SchoolMath:
    """The competition csv files, every column read as text: ids like 749339 and answers like 3.50 must not become numbers."""

    def __init__(self, folder):
        self.dir = Path(folder).expanduser()

    def read(self, name):
        return pd.read_csv(self.dir / f"{name}.csv", dtype=str, keep_default_na=False)

    @property
    def test(self):
        return self.read("test")

    @property
    def sample(self):
        return self.read("sample_submission")

    def train(self, part=None):
        """train.csv with the fixed split column part (train / dev / val), optionally only one part."""
        df = self.read("train")
        split = pd.read_csv(SPLIT, dtype=str)
        assert list(split["id"]) == list(df["id"]), f"{SPLIT} doesnt match the data"
        df["part"] = split["part"]
        return df if part is None else df[df["part"] == part].reset_index(drop=True)


def make_split(df, val=0.25, dev=0.10, seed=69):
    """Part per row (train / dev / val), stratified by skill; rows with the same statement stay together."""
    rng = np.random.default_rng(seed)
    key = df["statement"].str.lower().str.split().str.join(" ")
    part = pd.Series("train", index=df.index)
    for skill, g in df.groupby("skill", sort=True):
        keys = rng.permutation(sorted(key[g.index].unique()))
        n_val, n_dev = round(len(keys) * val), round(len(keys) * dev)
        part[g.index[key[g.index].isin(keys[:n_val])]] = "val"
        part[g.index[key[g.index].isin(keys[n_val:n_val + n_dev])]] = "dev"
    # a statement can repeat under two skills, the first row decides
    return part.groupby(key).transform("first")


def write_submission(path, sample, ids, answers):
    """Canonical answers in the sample order, 0 where the model gave none; returns how many were filled."""
    ans = pd.Series([canon(a) for a in answers], index=list(ids), dtype=object)
    assert ans.index.is_unique and set(ans.index) == set(sample["id"]), "ids doesnt match the sample submission"
    sub = sample[["id"]].copy()
    sub["answer"] = ans.reindex(sub["id"]).to_numpy()
    empty = int(sub["answer"].isna().sum())
    sub["answer"] = sub["answer"].fillna("0")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    print(f"wrote {path}, {empty} without an answer")
    return empty


def parse_params(pairs):
    params = {}
    for pair in pairs:
        key, val = pair.split("=", 1)
        try:
            params[key] = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            params[key] = val
    return params
