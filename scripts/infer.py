import argparse
import time
from pathlib import Path

import pandas as pd

from hw4 import Run, SchoolMath, parse_params
from hw4.solve import STRATEGIES, FewShot, Server, Solver


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--server", default="llama-server", help="llama-server binary")
    p.add_argument("--name", required=True)
    p.add_argument("--strategy", required=True, choices=list(STRATEGIES))
    p.add_argument("--part", default="val", choices=["dev", "val"])
    p.add_argument("--k", type=int, default=1, help="samples per problem, majority vote")
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--shots", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--ctx", type=int, default=2048, help="context per parallel slot")
    p.add_argument("--limit", type=int, default=0, help="smoke test on this many problems")
    p.add_argument("--set", nargs="*", default=[], help="extra sampling params, e.g. top_k=25 repeat_penalty=1.1")
    p.add_argument("--test", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--note", default="")
    args = p.parse_args()

    name = f"{args.name}@{args.part}" if args.part != "val" else args.name
    if Run.done(args.out, name):
        print(f"{name} already done, skipping")
        return
    data = SchoolMath(args.data)
    df = data.train(args.part)
    if args.limit:
        df = df.sample(args.limit, random_state=69).reset_index(drop=True)
    strat = FewShot(data.train("train"), args.shots) if args.strategy == "fewshot" else STRATEGIES[args.strategy]()
    run = Run(name, args.out, df)
    sampling = parse_params(args.set)
    t = time.time()
    with Server(args.server, args.gguf, args.parallel, args.ctx, log=run.dir / "server.log") as srv:
        solver = Solver(srv, strat, run.dir / "raw.jsonl", args.k, args.temp, args.max_tokens, args.parallel, sampling)
        res = pd.DataFrame(solver.solve(df))
        test_res = pd.DataFrame(solver.solve(data.test)) if args.test else None
    run.save(res["answer"], texts=res["text"], test_answers=None if test_res is None else test_res["answer"], sample=data.sample,
             test_ids=None if test_res is None else test_res["id"], note=args.note, model=Path(args.gguf).stem, strategy=args.strategy,
             k=args.k, temp=args.temp, shots=args.shots if args.strategy == "fewshot" else 0, sampling=" ".join(args.set),
             agree=round(res["agree"].mean(), 4), tokens=round(res["tokens"].mean(), 1), minutes=round((time.time() - t) / 60, 1))


if __name__ == "__main__":
    main()
