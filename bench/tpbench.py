#!/usr/bin/env python3
"""TP2 vs one-Spark bench for any OpenAI-compatible endpoint (Hibana, vLLM, Basalt).
usage: tpbench.py URL[,URL2...] MODEL NAME OUT.jsonl [--one] [--users 4,8,16,64] [--long 32768,131072] [--think] [--sampled] [--tokens 400]
Every request gets a fresh unique prompt (a random tag up front), so no prefix cache helps.
One user: per-request decode tok/s = (tokens-1)/(last-first token), median by kind (code, prose, structured, chat).
N users: N requests at once, 2 reps; total = all tokens / wall time; per-stream median and worst; first word max.
Long: a fresh filler document of ~L tokens then a question; decode tok/s and time to first word, 3 runs each."""
import argparse, json, os, random, statistics as st, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

CODE = ["Write a Python class for a bank account with deposits, withdrawals and a history.",
        "Write a JavaScript function that groups a list of orders by customer, with comments.",
        "Write a bash script that backs up a folder and keeps the newest seven copies.",
        "Write a Python function that parses a CSV file without using the csv module.",
        "Write a Go program that counts word frequencies in a text file and prints the top ten.",
        "Write a SQL schema and five example queries for a small library.",
        "Write a C function that reverses a singly linked list, with a small test program.",
        "Write a Python script that renames photos by the date in their file name."]
PROSE = ["Explain how photosynthesis works to a curious teenager.", "Write a short story about a lighthouse keeper who finds a letter.",
         "Describe the causes of the First World War.", "Compare solar and wind power for a small town.",
         "Explain how a bill becomes a law in Australia.", "Write a travel guide for a weekend in Hobart.",
         "Explain why the sky is blue and sunsets are red.", "Write a letter to a friend about learning to bake bread."]
STRUCT = ["Return a JSON array of 25 fictional employees with id, name, email, department, start_date and salary. Output only JSON.",
          "Make a markdown table of the planets of the solar system with diameter, mass, day length, year length and number of moons.",
          "Return a JSON object describing a fictional online shop: name, address, 8 products (sku, name, price, stock, tags) and opening hours for each weekday. Output only JSON.",
          "Write a YAML file for a docker compose stack with a web server, an API, a database, a cache and a worker, with health checks.",
          "Make a markdown table comparing ten programming languages by year, typing, main use, package manager and one strength.",
          "Return 30 lines of CSV with a header: date, city, temperature_c, humidity, wind_kmh. Output only CSV."]
CHAT = ["I'm flying to Japan for ten days in April. Could you plan the first four days for me, with trains?",
        "My four-year-old laptop is slow, mostly when the browser is open. What should I try?",
        "I want to start running. Can you give me an eight week plan up to 5 km?",
        "Why do central banks raise interest rates to fight inflation? Keep it simple.",
        "I have chicken, rice and broccoli. Give me a recipe for two people, with times.",
        "What's a good first houseplant, and how often should I water it?"]
KINDS = {"code": CODE, "prose": PROSE, "structured": STRUCT, "chat": CHAT}
WORDS = ("river stone market winter engine garden letter mountain signal harbor window copper lantern forest "
         "ladder orbit violet meadow anchor quarry thunder pocket silver bridge candle island marble saddle").split()


def tag(): return f"[ref {random.getrandbits(48):012x}] "


def stream(a, q, mx, url=None):
    kw = {"chat_template_kwargs": {"enable_thinking": a.think, "reasoning_effort": "high" if a.think else "off"}}
    if a.think:
        kw["reasoning_effort"] = "high"
    b = {"model": a.model, "messages": [{"role": "user", "content": q}], "max_tokens": mx, "stream": True,
         "stream_options": {"include_usage": True}, **kw}
    b.update({"temperature": 0.7, "top_p": 0.95} if a.sampled else {"temperature": 0})
    t0 = time.perf_counter(); first = last = None; n = p = 0
    req = urllib.request.Request((url or a.urls[0]) + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as f:
        for l in f:
            if not l.startswith(b"data: ") or b"[DONE]" in l: continue
            d = json.loads(l[6:])
            if d.get("usage"): n, p = d["usage"]["completion_tokens"], d["usage"].get("prompt_tokens", 0)
            for c in d.get("choices", []):
                dl = c.get("delta", {})
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    last = time.perf_counter(); first = first or last
    return {"n": n, "prompt": p, "t0": t0, "first": first, "last": last or time.perf_counter(),
            "ttft": round(first - t0, 2) if first else None,
            "tok_s": round((n - 1) / (last - first), 1) if n > 8 and first and last > first else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("name"); ap.add_argument("out")
    ap.add_argument("--one", action="store_true"); ap.add_argument("--users", default="")
    ap.add_argument("--long", default=""); ap.add_argument("--think", action="store_true")
    ap.add_argument("--sampled", action="store_true"); ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args(); a.urls = [u.rstrip("/") for u in a.url.split(",")]  # comma list = round-robin load balancer
    meta = {"name": a.name, "url": a.url, "time": time.strftime("%F %T"), "think": a.think, "sampled": a.sampled, "tokens": a.tokens}
    for u in a.urls: stream(a, tag() + "Write one sentence about the sea.", 60, u)
    def save(row):
        open(a.out, "a").write(json.dumps({**meta, **row}) + "\n")
    if a.one:
        mx = a.tokens * (4 if a.think else 1)
        res = {k: [stream(a, tag() + q, mx)["tok_s"] for q in v] for k, v in KINDS.items()}
        allv = [x for v in res.values() for x in v if x]
        row = {"test": "one", "median": st.median(allv), **{k + "_median": st.median([x for x in v if x]) for k, v in res.items()}, "raw": res}
        save(row)
        print(f"{a.name} one user: all {row['median']} | code {row['code_median']} prose {row['prose_median']} "
              f"structured {row['structured_median']} chat {row['chat_median']}", flush=True)
    P = CODE + PROSE + STRUCT + CHAT
    for n in [int(x) for x in a.users.split(",") if x]:
        reps = []
        for rep in range(a.reps):
            ps = [tag() + P[(i * 7 + rep * 3 + n) % len(P)] for i in range(n)]
            t = time.perf_counter()
            with ThreadPoolExecutor(n) as ex: xs = list(ex.map(lambda iq: stream(a, iq[1], a.tokens, a.urls[iq[0] % len(a.urls)]), enumerate(ps)))
            sp = [x["tok_s"] for x in xs if x["tok_s"]]
            reps.append({"total": round(sum(x["n"] for x in xs) / (max(x["last"] for x in xs) - min(x["t0"] for x in xs)), 1),
                         "median": round(st.median(sp), 1), "worst": min(sp), "first_word_max": max(x["ttft"] or 0 for x in xs)})
        row = {"test": "users", "users": n, "total": [r["total"] for r in reps], "per_stream_median": [r["median"] for r in reps],
               "worst": min(r["worst"] for r in reps), "first_word_max": max(r["first_word_max"] for r in reps)}
        save(row)
        print(f"{a.name} {n} users: total {row['total']} | per-stream median {row['per_stream_median']} worst {row['worst']} "
              f"| first word max {row['first_word_max']}s", flush=True)
    for L in [int(x) for x in a.long.split(",") if x]:
        runs = []
        for i in range(3):
            rnd = random.Random()
            doc = " ".join(rnd.choice(WORDS) for _ in range(int(L * 0.8)))
            q = (tag() + "Here is a document of random words.\n\n" + doc +
                 "\n\nIgnore the document. Write a Python function that merges overlapping intervals, with tests." if i % 2 == 0 else
                 tag() + "Here is a document of random words.\n\n" + doc + "\n\nIgnore the document. Explain how tides work.")
            r = stream(a, q, 600); runs.append(r)
        row = {"test": "long", "target_tokens": L, "prompt_tokens": [r["prompt"] for r in runs], "tok_s": [r["tok_s"] for r in runs],
               "ttft": [r["ttft"] for r in runs]}
        save(row)
        print(f"{a.name} long {L}: prompt {row['prompt_tokens']} decode {row['tok_s']} first word {row['ttft']}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
