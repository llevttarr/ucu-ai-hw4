import argparse

import pandas as pd

from hw4.data import SPLIT, SchoolMath, make_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--val", type=float, default=0.25)
    p.add_argument("--dev", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=69)
    args = p.parse_args()

    assert not SPLIT.exists(), f"{SPLIT} is fixed, every comparison depends on it"
    df = SchoolMath(args.data).read("train")
    df["part"] = make_split(df, args.val, args.dev, args.seed)
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    df[["id", "part"]].to_csv(SPLIT, index=False)
    print(df["part"].value_counts().to_dict())
    print(pd.crosstab(df["skill"], df["part"]))


if __name__ == "__main__":
    main()
