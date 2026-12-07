#!/usr/bin/env python3
"""Hibana quality checks on our weights. usage: qual.py PROFILE TASK [CONC]
TASK: gsm8k (200 items, thinking on, greedy, 16K cap) | mmlupro (200 items, seeded sample, thinking off, greedy, 4K cap)
      | tools | think. Writes qual/<task>-<profile>.jsonl (resumable for gsm8k/mmlupro)."""
import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
D = os.path.dirname(os.path.abspath(__file__)); U = "http://127.0.0.1:30008/v1/chat/completions"
prof, task = sys.argv[1], sys.argv[2]; conc = int(sys.argv[3]) if len(sys.argv) > 3 else 4

def chat(msgs, mx, think, **kw):
    b = {"model": "qwen4", "messages": msgs, "max_tokens": mx, "temperature": 0.0,
         "chat_template_kwargs": {"enable_thinking": think}, **kw}
    return json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=7200))

def num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try: return float(s)
    except ValueError: return None

def last_boxed(t):
    k = t.rfind("\\boxed{")
    if k < 0: return None
    i = k + 7; d = 1; j = i
    while j < len(t) and d:
        d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[i:j - 1]

def gsm_extract(t):
    b = last_boxed(t)
    if b is not None:
        b = b.replace("{,}", "").replace("\\,", "").replace("\\$", "").replace("\\!", "")
        m = re.findall(r"-?\d[\d,]*\.?\d*", b)
        if m: return num(m[0])
    m = re.findall(r"-?\d[\d,]*\.?\d*", t)
    return num(m[-1]) if m else None

def mmlu_extract(t):
    m = re.findall(r"answer is \(?\**\(?([A-J])\)?", t)
    if m: return m[-1]
    m = re.findall(r"\b([A-J])\b", t[-60:])
    return m[-1] if m else None

def run_items(items, fn):
    out = f"{D}/{task}-{prof}.jsonl"; done = set()
    if os.path.exists(out): done = {json.loads(l)["id"] for l in open(out)}
    f = open(out, "a"); t0 = time.time()
    def one(it):
        if it["id"] in done: return
        r = fn(it); f.write(json.dumps(r) + "\n"); f.flush()
    with ThreadPoolExecutor(conc) as ex: list(ex.map(one, items))
    rs = [json.loads(l) for l in open(out)]
    print(task, prof, f"{sum(r['ok'] for r in rs)}/{len(rs)}", f"{time.time()-t0:.0f}s", flush=True)

if task == "gsm8k":
    g = json.load(open(f"{D}/gsm8k.json"))[:200]
    items = [dict(id=i, q=x["question"], gold=num(x["answer"].split("####")[-1])) for i, x in enumerate(g)]
    def fn(it):
        r = chat([{"role": "user", "content": it["q"] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}], 16384, True)
        m = r["choices"][0]["message"]; c = m.get("content") or ""; p = gsm_extract(c)
        return dict(id=it["id"], ok=p is not None and abs(p - it["gold"]) < 1e-6, pred=p, gold=it["gold"], finish=r["choices"][0]["finish_reason"],
                    n=r["usage"]["completion_tokens"], rlen=len(m.get("reasoning_content") or ""), tail=c[-200:])
    run_items(items, fn)
elif task == "mmlupro":
    m = json.load(open(f"{D}/mmlupro.json")); sel = random.Random(0).sample(range(len(m)), 200)
    items = [dict(id=m[i]["question_id"], x=m[i]) for i in sel]
    def fn(it):
        x = it["x"]; opts = "\n".join(f"{'ABCDEFGHIJ'[k]}. {o}" for k, o in enumerate(x["options"]))
        q = (f"The following is a multiple choice question about {x['category']}. Think step by step and then finish your answer with "
             f"\"The answer is (X)\" where X is the correct letter choice.\n\nQuestion: {x['question']}\nOptions:\n{opts}")
        r = chat([{"role": "user", "content": q}], 4096, False); c = r["choices"][0]["message"].get("content") or ""; p = mmlu_extract(c)
        return dict(id=it["id"], ok=p == x["answer"], pred=p, gold=x["answer"], cat=x["category"], finish=r["choices"][0]["finish_reason"],
                    n=r["usage"]["completion_tokens"], tail=c[-150:])
    run_items(items, fn)
elif task == "tools":
    T = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "search_web", "description": "Search the web",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]}}},
         {"type": "function", "function": {"name": "create_event", "description": "Create a calendar event",
          "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"},
                         "attendees": {"type": "array", "items": {"type": "string"}}}, "required": ["title", "date"]}}}]
    cases = [("What's the weather in Hobart right now, in celsius?", False, {"get_weather"}),
             ("Weather in Tokyo and in Paris please.", False, {"get_weather"}),
             ("Search the web for the latest DGX Spark firmware, 5 results max.", False, {"search_web"}),
             ("Book a meeting called 'Budget review' on 2027-01-15 with alice@example.com and bob@example.com.", False, {"create_event"}),
             ("What's the weather in Oslo?", True, {"get_weather"}),
             ("Find me news about the Hobart ferry, then tell me the weather there.", True, {"search_web", "get_weather"}),
             ("What is 17 times 23? Just answer.", False, set())]
    res = []
    for q, th, want in cases:
        msgs = [{"role": "user", "content": q}]; r = chat(msgs, 4096, th, tools=T); ch = r["choices"][0]; m = ch["message"]
        calls = m.get("tool_calls") or []; names = set(); argok = True
        for c in calls:
            names.add(c["function"]["name"])
            try: json.loads(c["function"]["arguments"])
            except Exception: argok = False
        leak = any(s in (m.get("content") or "") for s in ("<tool_call>", "<function=", "<think>", "</think>"))
        row = dict(q=q, think=th, finish=ch["finish_reason"], n_calls=len(calls), names=sorted(names), args=[c["function"]["arguments"] for c in calls],
                   ok=(names >= want if want else not calls) and argok and not leak, leak=leak, content=(m.get("content") or "")[:120])
        if calls:  # second turn with tool results: must give a final text answer
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
            for c in calls: msgs.append({"role": "tool", "tool_call_id": c.get("id", "x"), "content": json.dumps({"result": "sunny, 21 C" if c["function"]["name"] == "get_weather" else "ok"})})
            r2 = chat(msgs, 4096, th, tools=T); m2 = r2["choices"][0]["message"]
            row.update(turn2_finish=r2["choices"][0]["finish_reason"], turn2=(m2.get("content") or "")[:150], turn2_calls=len(m2.get("tool_calls") or []))
        res.append(row); print(json.dumps(row), flush=True)
    json.dump(res, open(f"{D}/tools-{prof}.json", "w"), indent=1)
    print("tools", prof, f"{sum(r['ok'] for r in res)}/{len(res)}")
elif task == "think":
    P = ["A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
         "Write a Python function that returns the n-th prime number, and explain its complexity.",
         "Is 2^31 - 1 prime? Answer yes or no with a one-line reason.",
         "Plan a 3-day itinerary for Hobart in winter.",
         "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies?"]
    res = []
    for q in P:
        r = chat([{"role": "user", "content": q}], 16384, True); ch = r["choices"][0]; m = ch["message"]
        rc, c = m.get("reasoning_content") or "", m.get("content") or ""
        leak = any(s in c for s in ("<think>", "</think>")) or any(s in rc for s in ("<think>", "</think>"))
        row = dict(q=q[:50], finish=ch["finish_reason"], n=r["usage"]["completion_tokens"], reasoning_chars=len(rc), content_chars=len(c), leak=leak,
                   ok=bool(rc.strip()) and bool(c.strip()) and not leak and ch["finish_reason"] == "stop", answer=c[:120])
        res.append(row); print(json.dumps(row), flush=True)
    json.dump(res, open(f"{D}/think-{prof}.json", "w"), indent=1)
    print("think", prof, f"{sum(r['ok'] for r in res)}/{len(res)}")
