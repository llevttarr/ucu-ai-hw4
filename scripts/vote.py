import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from hw4 import Run, SchoolMath, canon, write_submission
from hw4.solve import STRATEGIES, Server, Solver


def vote(solvers, ids, rounds):
    """Majority over every sample of every strategy so far; on a tie the earlier strategy in the list wins."""
    out = []
    for pid in ids:
        preds = [s.done[(pid, i)]["pred"] for s in solvers for i in range(rounds)]
        votes = Counter(p for p in preds if p is not None)
        out.append(votes.most_common(1)[0][0] if votes else None)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--server", default="llama-server")
    p.add_argument("--name", required=True)
    p.add_argument("--strategies", nargs="+", default=["code", "cot"])
    p.add_argument("--part", default="test", choices=["dev", "val", "test"])
    p.add_argument("--rounds", type=int, default=3, help="samples per strategy; round 0 is greedy, the rest sampled")
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()

    data = SchoolMath(args.data)
    df = data.test if args.part == "test" else data.train(args.part)
    run = args.out / args.name
    run.mkdir(parents=True, exist_ok=True)
    with Server(args.server, args.gguf, args.parallel, args.ctx, log=run / "server.log") as srv:
        solvers = [Solver(srv, STRATEGIES[s](), run / f"{s}.jsonl", 1, 0.0, args.max_tokens, args.parallel) for s in args.strategies]
        for r in range(args.rounds):
            for s in solvers:
                s.k, s.params["temperature"] = r + 1, 0.0 if r == 0 else args.temp
                s.solve(df)
            answers = vote(solvers, df["id"], r + 1)
            if args.part == "test":
                empty = write_submission(run / "submission.csv", data.sample, df["id"], answers)
                print(f"round {r + 1}: submission.csv written, {empty} problems without an answer", flush=True)
            else:
                acc = (pd.Series(answers).values == df["answer"].map(canon).values).mean()
                print(f"round {r + 1}: {args.part} acc {acc:.4f}", flush=True)
    if args.part != "test":
        Run(f"{args.name}@{args.part}", args.out, df).save(answers, model=Path(args.gguf).stem, strategy="+".join(args.strategies), k=args.rounds, temp=args.temp)


if __name__ == "__main__":
    main()
