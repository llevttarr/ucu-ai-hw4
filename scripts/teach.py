import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from hw4 import SchoolMath, canon
from hw4.solve import NO_THINK, RUSSIAN, CoT, Code, Server, Solver


def label(df, done, k):
    """Answer per problem: the gold one when the csv has it, else the teacher's when its code and cot votes agree on 3/4 of all replies."""
    out = {}
    for _, row in df.iterrows():
        if row.get("answer"):
            out[row["id"]] = canon(row["answer"])
            continue
        votes = {}
        for s in done:
            preds = [done[s][(row["id"], i)]["pred"] for i in range(k)]
            votes[s] = Counter(p for p in preds if p is not None)
        top = [v.most_common(1)[0][0] if v else None for v in votes.values()]
        agree = sum(v[top[0]] for v in votes.values()) / (k * len(votes))
        if top[0] is not None and len(set(top)) == 1 and agree >= 0.75:
            out[row["id"]] = top[0]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--gguf", required=True, help="teacher gguf")
    p.add_argument("--server", default="llama-server")
    p.add_argument("--problems", default="train", help="'train' for the train part, or a csv of problems")
    p.add_argument("--name", required=True)
    p.add_argument("--k", type=int, default=4, help="teacher samples per problem and strategy")
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--keep", type=int, default=2, help="distinct correct replies kept per problem and strategy")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--parallel", type=int, default=12)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/teacher"))
    args = p.parse_args()

    data = SchoolMath(args.data)
    df = data.train("train") if args.problems == "train" else pd.read_csv(args.problems, dtype=str, keep_default_na=False)
    if args.limit:
        df = df.head(args.limit)
    run = args.out / args.name
    run.mkdir(parents=True, exist_ok=True)
    strategies = [Code(), CoT()]
    done = {}
    with Server(args.server, args.gguf, args.parallel, args.ctx, log=run / "server.log") as srv:
        for s in strategies:
            solver = Solver(srv, s, run / f"{s.name}.jsonl", args.k, args.temp, args.max_tokens, args.parallel, NO_THINK)
            solver.solve(df)
            done[s.name] = solver.done

    labels = label(df, done, args.k)
    rows, stats = [], []
    for _, row in df.iterrows():
        ans = labels.get(row["id"])
        for s in strategies:
            recs = [done[s.name][(row["id"], i)] for i in range(args.k)]
            right = [r for r in recs if ans is not None and r["pred"] == ans and (s.name != "code" or r["exec"] == "ok")]
            texts = [re.sub(r"^<think>\s*</think>\s*", "", r["text"]).strip() for r in right]
            texts = list(dict.fromkeys(t for t in texts if not RUSSIAN.search(t)))[:args.keep]
            stats.append({"skill": row["skill"], "strategy": s.name, "labeled": ans is not None, "right": len(right) / args.k, "kept": len(texts)})
            for t in texts:
                rows.append({"id": row["id"], "skill": row["skill"], "strategy": s.name, "messages": s.messages(row) + [{"role": "assistant", "content": t}]})
    with open(run / "sft.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = pd.DataFrame(stats)
    st.groupby(["skill", "strategy"])["right"].mean().unstack().round(3).to_csv(run / "skills.csv")
    print(f"{len(df)} problems, {len(labels)} labeled, {len(rows)} sft examples -> {run / 'sft.jsonl'}")
    print(st.groupby("strategy")[["right", "kept"]].mean().round(3))
    print("problems with no kept reply:", int((st.groupby(st.index // len(strategies))["kept"].sum() == 0).sum()))


if __name__ == "__main__":
    main()
