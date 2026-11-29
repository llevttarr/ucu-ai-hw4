import signal
from pathlib import Path

import pandas as pd

from hw4.data import canon, write_submission


class Run:
    """One experiment: scores the answers on a labeled part, saves them with the test answers, logs a csv row."""

    @staticmethod
    def done(out, name):
        """True when the run already finished, so a restarted queue skips it."""
        return (Path(out) / name / "done").exists()

    def __init__(self, name, out, part):
        self.name, self.out = name, Path(out)
        self.dir = self.out / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.part = part.reset_index(drop=True)

    def table(self, answers):
        """One row per problem: the canonical prediction, the target and whether they match as strings."""
        assert len(answers) == len(self.part), "one answer per problem"
        df = self.part[["id", "skill", "answer"]].copy()
        df["pred"] = [canon(a) for a in answers]
        df["ok"] = df["pred"] == df["answer"].map(canon)
        return df

    def save(self, answers, texts=None, test_answers=None, sample=None, test_ids=None, note="", **extra):
        df = self.table(answers)
        if texts is not None:
            df["text"] = list(texts)
        row = {"name": self.name, "acc": round(float(df["ok"].mean()), 4), "n": len(df), "no_answer": int(df["pred"].isna().sum()), **extra, "note": note}
        df.to_csv(self.dir / "preds.csv", index=False)
        skills = df.groupby("skill")["ok"].agg(["size", "sum", "mean"]).rename(columns={"size": "n", "sum": "right", "mean": "acc"})
        skills.sort_values("acc").round(4).to_csv(self.dir / "skills.csv")
        if test_answers is not None:
            row["test_no_answer"] = write_submission(self.dir / "submission.csv", sample, test_ids, test_answers)
        log = self.out / "experiments.csv"
        # scripts log different columns, so the table is merged and rewritten rather than appended to
        old = pd.read_csv(log) if log.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(log, index=False)
        (self.dir / "done").touch()
        print(row)
        return row


class Stop:
    """Turns SIGTERM / SIGINT into a flag, so long loops can save a checkpoint before exiting."""

    requested = False

    @classmethod
    def install(cls):
        def handler(sig, frame):
            print("stop requested, saving at the next checkpoint", flush=True)
            cls.requested = True
        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)
