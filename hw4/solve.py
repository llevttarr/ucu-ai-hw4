import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from collections import Counter
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hw4.data import canon

# from train: integer inputs give a reduced a/b (207 : 10 -> 207/10), decimal inputs a decimal (1,012 : 1000 -> 0.001012)
FORMAT = ("Формат відповіді: одне число без одиниць виміру. Ціле число пиши без пробілів (1220), десятковий дріб з крапкою (17.7), "
          "звичайний дріб як a/b у нескоротному вигляді (9/10). Якщо всі числа в умові цілі, а результат не ціле число, "
          "запиши його звичайним дробом a/b; якщо в умові є десяткові дроби, запиши результат десятковим дробом.")
# qwen3 teachers answer without the thinking block
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
# letters ukrainian never uses, a reply with them slipped into russian
RUSSIAN = re.compile(r"[ыэъёЫЭЪЁ]")
NUMBER = r"[-−]?\d[\d   ]*(?:[.,]\d+)?(?:\s*/\s*\d+)?"
# limits are set inside the child, preexec_fn is unsafe next to the worker threads
# the code comes in as an argument, stdin stays empty so input() fails fast; the usual imports are done for the model
SANDBOX = ("import resource,sys\nresource.setrlimit(resource.RLIMIT_AS,(1<<30,1<<30))\nresource.setrlimit(resource.RLIMIT_CPU,(5,5))\n"
           "code=sys.argv[1]\nsys.argv=['main']\nexec('import math\\nfrom fractions import Fraction\\nfrom decimal import Decimal, ROUND_HALF_UP\\n'+code,{'__name__':'__main__'})")


def final_answer(text):
    """Canonical number after the last «Відповідь:», else the last number in the text, else None."""
    # "Відповідь - 5" is a dash, "Відповідь: -5" a minus
    hits = re.findall(rf"відповідь[\s*:]*(?:[-\u2013\u2014]\s+)?({NUMBER})", text, flags=re.I)
    hits = hits or re.findall(NUMBER, text)
    return canon(hits[-1]) if hits else None


def run_code(code, timeout=10):
    """Runs model-written python in a fresh isolated interpreter; (last stdout line or None, stderr tail)."""
    try:
        r = subprocess.run([sys.executable, "-I", "-c", SANDBOX, code], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    return (lines[-1] if lines else None), r.stderr[-300:]


def printed_number(out):
    """Canonical form of what the code printed; floats like 0.30000000000000004 are cut to 10 decimals first."""
    if out is None:
        return None
    s = out.strip()
    num = re.findall(NUMBER, s)
    if canon(s) is None and len(num) == 1:
        s = num[0]
    if re.fullmatch(r"-?\d+(\.\d+)?[eE][+-]?\d+", s):
        s = format(Decimal(s), "f")
    if re.fullmatch(r"-?\d+\.\d{11,}", s):
        s = f"{float(s):.10f}"
    return canon(s)


class Strategy:
    """A prompting strategy: builds the chat for one problem and reads the answer from the reply."""

    name = "base"
    instruction = ""

    def messages(self, row):
        return [{"role": "user", "content": f"{self.instruction} {FORMAT}\n\nЗадача: {row['statement']}"}]

    def answer(self, text):
        """(canonical answer or None, extra info for the log)."""
        return final_answer(text), {}


class Direct(Strategy):
    name = "direct"
    instruction = "Розв'яжи задачу. Напиши тільки один рядок «Відповідь: <число>» без пояснень."


class CoT(Strategy):
    name = "cot"
    instruction = "Розв'яжи задачу крок за кроком, коротко, українською. Перевір обчислення. В останньому рядку напиши «Відповідь: <число>»."


class FewShot(Strategy):
    """Solved problems of the same skill from the train part as earlier chat turns; train.csv has intermediate values, not full solutions."""

    name = "fewshot"
    instruction = "Розв'яжи задачу. Коротко запиши проміжні значення, а в останньому рядку «Відповідь: <число>»."

    def __init__(self, pool, shots=3):
        self.pool, self.shots = pool, shots
        self.by_skill = {sk: g for sk, g in pool.groupby("skill")}

    @staticmethod
    def solution(ex):
        steps = json.loads(ex["steps"]) if ex["steps"] else []
        head = f"Проміжні значення: {', '.join(steps)}.\n" if steps else ""
        return f"{head}Відповідь: {ex['answer']}"

    def messages(self, row):
        g = self.by_skill[row["skill"]]
        # fixed per problem, so a restart sends the same prompt
        ex = g.sample(min(self.shots, len(g)), random_state=zlib.crc32(row["id"].encode()))
        msgs = []
        for _, e in ex.iterrows():
            msgs += super().messages(e) + [{"role": "assistant", "content": self.solution(e)}]
        return msgs + super().messages(row)


class Code(Strategy):
    """The model explains briefly and writes python; the printed value is the answer, the «Відповідь:» line a fallback."""

    name = "code"
    instruction = ("Розв'яжи задачу. Спершу одним реченням напиши, яке саме число питають у задачі, і коротко план. "
                   "Потім напиши один блок коду ```python```, який обчислює саме це число і друкує тільки його через print(). "
                   "Числа з умови пиши прямо в коді, не використовуй input(). Fraction, Decimal і ROUND_HALF_UP вже імпортовані: "
                   "звичайні дроби пиши як Fraction(3, 4), десяткові як Decimal('3.54'), не змішуй їх. "
                   "Округлюй за шкільним правилом (5 і більше вгору), а не через round(). Після коду напиши «Відповідь: <число>».")

    def answer(self, text):
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
        if not blocks:
            return final_answer(text), {"exec": "no code"}
        out, err = run_code(blocks[-1])
        pred = printed_number(out)
        info = {"exec": "ok" if pred is not None else "error", "stdout": out, "stderr": err}
        return (pred if pred is not None else final_answer(text)), info


STRATEGIES = {"direct": Direct, "cot": CoT, "fewshot": FewShot, "code": Code}


class Server:
    """Llama-server over one gguf as a subprocess; chat() sends a request to its openai-style api."""

    def __init__(self, binary, gguf, parallel=16, ctx=2048, port=8091, log="llama-server.log", extra=()):
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = [str(binary), "-m", str(gguf), "--port", str(port), "-np", str(parallel), "-c", str(ctx * parallel), "-ngl", "999", "--jinja", "--cache-ram", "0", *extra]
        self.log = log

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        for _ in range(600):
            assert self.proc.poll() is None, f"llama-server exited, see {self.log}"
            try:
                urllib.request.urlopen(self.url + "/health", timeout=2)
                return self
            except OSError:
                time.sleep(1)
        raise TimeoutError(f"llama-server did not start, see {self.log}")

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(60)

    def chat(self, messages, **params):
        """(reply text, completion tokens)."""
        body = json.dumps({"messages": messages, **params}).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.load(r)
        return out["choices"][0]["message"]["content"], out["usage"]["completion_tokens"]


class Solver:
    """K samples per problem with one strategy, majority vote; every reply is appended to raw.jsonl so a restart continues."""

    def __init__(self, server, strategy, cache, k=1, temperature=0.0, max_tokens=1024, workers=16, sampling=None):
        self.server, self.strategy, self.k = server, strategy, k
        self.params = {"temperature": temperature, "max_tokens": max_tokens, **(sampling or {})}
        self.cache, self.workers = Path(cache), workers
        self.lock = threading.Lock()
        self.done = {}
        if self.cache.exists():
            for line in self.cache.read_text().splitlines():
                rec = json.loads(line)
                self.done[(rec["id"], rec["i"])] = rec

    def one(self, row, i):
        text, n = self.server.chat(self.strategy.messages(row), seed=i, **self.params)
        pred, info = self.strategy.answer(text)
        rec = {"id": row["id"], "i": i, "pred": pred, "tokens": n, "text": text, **info}
        with self.lock:
            with open(self.cache, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.done[(row["id"], i)] = rec

    def solve(self, df):
        """Per problem: voted answer, the reply that gave it, the vote share and mean completion tokens."""
        jobs = [(r, i) for _, r in df.iterrows() for i in range(self.k) if (r["id"], i) not in self.done]
        t = time.time()
        with ThreadPoolExecutor(self.workers) as pool:
            for n, _ in enumerate(pool.map(lambda j: self.one(*j), jobs), 1):
                if n % 200 == 0:
                    print(f"{n}/{len(jobs)} replies, {time.time() - t:.0f}s", flush=True)
        out = []
        for pid in df["id"]:
            recs = [self.done[(pid, i)] for i in range(self.k)]
            votes = Counter(r["pred"] for r in recs if r["pred"] is not None)
            ans, cnt = votes.most_common(1)[0] if votes else (None, 0)
            text = next(r["text"] for r in recs if r["pred"] == ans)
            out.append({"id": pid, "answer": ans, "text": text, "agree": cnt / self.k, "tokens": sum(r["tokens"] for r in recs) / self.k})
        return out
