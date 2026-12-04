"""
Company knowledge assistant - tiny prototype.

How it works (one question):
  1. Load every .txt file in data/ and cut it into small chunks (2 sentences or 1 table row).
  2. Score every chunk against the question with BM25 (plain keyword search, no external service).
  3. If nothing scores above a minimum, say "not in the documents" WITHOUT calling the model.
  4. Otherwise send ONLY the top chunks to Claude, with strict rules: answer from these
     excerpts only, quote the exact sentence you used, flag conflicts between documents.
  5. Check every quote really exists in the cited file. Quotes that don't match are dropped,
     and an answer with no surviving quote is shown as UNVERIFIED.

Usage:
  python assistant.py "Which sound vendor did we use in Jaipur?"
  python assistant.py --tests                 # runs the 6 assessment questions
  python assistant.py --pitch "client brief"  # stretch goal: pitch outline from past work
  python assistant.py --cli --tests           # same, but through the Claude Code CLI (no API key)
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
MODEL = "claude-opus-5-5"
TOP_K = 8            # how many chunks the model gets to see
MIN_SCORE = 1.0      # below this, we treat the question as "not in our documents"

STOPWORDS = set("""a an the and or of to in on for with at by from is are was were be been
what which who whom how when where why do does did we our us you your it its this that these
those there their them they he she his her as any all can could should would will shall may
about into than then so if not no yes last time best current find past tell use used""".split())


# ---------- 1. Load and chunk documents ----------

def load_documents():
    """Each file starts with TITLE/TYPE/DATE lines, then the body."""
    docs = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        meta = dict(re.findall(r"^(TITLE|TYPE|DATE): (.+)$", text, flags=re.M))
        body = re.sub(r"^(TITLE|TYPE|DATE): .+\n", "", text, flags=re.M).strip()
        docs.append({"file": path.name, "title": meta.get("TITLE", path.stem),
                     "date": meta.get("DATE", "unknown"), "body": body})
    return docs


def chunk_document(doc):
    """Table rows become one chunk each (header repeated); prose becomes 2-sentence windows."""
    lines = [l for l in doc["body"].splitlines() if l.strip()]
    if lines and lines[0].startswith("|"):
        header = lines[0]
        return [f"{header}\n{row}" for row in lines[1:]]
    sentences = re.split(r"(?<=[.!?])\s+", doc["body"])
    return [" ".join(sentences[i:i + 2]) for i in range(0, len(sentences), 2)]


def build_index(docs):
    chunks = []
    for doc in docs:
        for text in chunk_document(doc):
            # The title is added to the searchable text so "Jaipur" or "pharma" in a title
            # helps every chunk of that document, not just the one sentence that says it.
            chunks.append({"file": doc["file"], "title": doc["title"], "date": doc["date"],
                           "text": text, "tokens": tokenize(doc["title"] + " " + text)})
    return chunks


# ---------- 2. BM25 keyword search ----------

def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


def stem(word):
    """Very small stemmer so 'photographer'/'photography' and 'vendors'/'vendor' match."""
    for suffix in ("ography", "ographer", "ers", "ing", "ies", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def bm25_search(question, chunks, k1=1.5, b=0.75):
    q_terms = set(tokenize(question))
    n = len(chunks)
    avg_len = sum(len(c["tokens"]) for c in chunks) / n
    scored = []
    for c in chunks:
        score = 0.0
        for term in q_terms:
            tf = c["tokens"].count(term)
            if tf == 0:
                continue
            df = sum(1 for other in chunks if term in other["tokens"])
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(c["tokens"]) / avg_len))
        scored.append((score, c))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored


# ---------- 3/4. Ask Claude, using only the retrieved excerpts ----------

SYSTEM_PROMPT = """You are the internal knowledge assistant of an events company.
Answer ONLY from the document excerpts given to you. Never use outside knowledge, never guess.

Rules:
- Every fact in your answer must come from an excerpt. For each document you used, copy the exact
  sentence or table row you relied on into "sources" (verbatim, word for word).
- If the excerpts do not answer the question, set "found" to false and say plainly what is missing.
  If they answer part of it, answer that part and say what is missing.
- Each excerpt has a date. If two documents disagree (for example a rate changed), prefer the newer
  one for "current" questions, and describe the disagreement in "conflicts".
- Questions asking for a judgement ("best", "recommend") need evidence of quality in the documents.
  If there is none, say so instead of picking one.
- Be short and practical: the reader is a busy colleague."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "answer": {"type": "string"},
        "sources": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"file": {"type": "string"}, "quote": {"type": "string"}},
                "required": ["file", "quote"],
                "additionalProperties": False,
            },
        },
        "conflicts": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["found", "answer", "sources", "conflicts"],
    "additionalProperties": False,
}


def format_excerpts(results):
    return "\n\n".join(
        f"[file: {c['file']} | title: {c['title']} | dated: {c['date']}]\n{c['text']}"
        for _, c in results
    )


def call_claude_cli(system, user_text, schema=None, effort="medium"):
    """Same call through the Claude Code CLI, using the logged-in Claude account (no API key).
    Tools, MCP servers, skills and user settings are switched off, so the model only sees
    the excerpts we send, exactly like the API path."""
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("Claude Code CLI not found. Install it or run without --cli.")
    cmd = [exe, "-p", "--model", MODEL, "--effort", effort, "--system-prompt", system,
           "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
           "--setting-sources", "", "--no-session-persistence", "--output-format", "json"]
    if schema:
        cmd += ["--json-schema", json.dumps(schema)]
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # use the login
    proc = subprocess.run(cmd, input=user_text, capture_output=True, text=True,
                          encoding="utf-8", env=env, timeout=600)
    lines = [l for l in proc.stdout.splitlines() if l.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"Claude CLI gave no answer: {proc.stderr.strip()[:300]}")
    out = json.loads(lines[-1])
    if out.get("is_error"):
        raise RuntimeError(f"Claude CLI error: {out.get('result')}")
    if schema:
        return json.dumps(out["structured_output"])
    return out["result"]


def call_claude(client, system, user_text, schema=None, effort="medium"):
    if client is None:  # --cli mode
        return call_claude_cli(system, user_text, schema, effort)
    params = dict(
        model=MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user_text}],
        output_config={"effort": effort},
        # If a safety classifier declines, the API retries on a fallback model by itself.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if schema:
        params["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    response = client.beta.messages.create(**params)
    if response.stop_reason == "refusal":
        raise RuntimeError("The model declined this request.")
    return next(block.text for block in response.content if block.type == "text")


def ask(question, chunks, client):
    results = [(s, c) for s, c in bm25_search(question, chunks)[:TOP_K] if s > 0]

    if not results or results[0][0] < MIN_SCORE:
        return {"found": False, "answer": "I could not find anything about this in the documents.",
                "sources": [], "conflicts": [], "retrieved": []}

    user_text = f"Document excerpts:\n\n{format_excerpts(results)}\n\nQuestion: {question}"
    data = json.loads(call_claude(client, SYSTEM_PROMPT, user_text, schema=ANSWER_SCHEMA))
    data["retrieved"] = [(round(s, 2), c["file"]) for s, c in results]
    return verify_sources(data)


# ---------- 5. Check the quotes are real ----------

def normalise(text):
    text = text.replace("—", "-").replace("–", "-").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip().lower().strip(".|")


def verify_sources(data):
    bodies = {d["file"]: normalise(d["body"]) for d in load_documents()}
    for src in data["sources"]:
        src["verified"] = src["file"] in bodies and normalise(src["quote"]) in bodies[src["file"]]
    data["verified"] = any(s["verified"] for s in data["sources"])
    return data


def print_answer(question, data):
    print(f"\nQ: {question}")
    print(f"A: {data['answer']}")
    if data["found"] and not data.get("verified"):
        print("   [UNVERIFIED - no quote could be matched to a document, treat with care]")
    for s in data["sources"]:
        mark = "verified" if s["verified"] else "NOT FOUND IN FILE"
        print(f"   Source: {s['file']} ({mark})\n     \"{s['quote']}\"")
    for c in data["conflicts"]:
        print(f"   Conflict: {c}")
    if not data["sources"]:
        print("   Source: none")


# ---------- Stretch goal: pitch outline ----------

PITCH_PROMPT = """You help an events company draft pitches from its own past work.
Use ONLY the past-event documents given. Write a one-page pitch outline in Markdown:
1. A one-line summary of the client need.
2. Sections of the pitch, each with 2-4 key ideas.
3. For every idea that comes from past work, add (Source: file name) after it.
4. A short "Watch-outs from past events" list.
5. A "What we don't know yet" list of questions for the client.
Ideas that are new (not from a document) must be marked (New idea). Do not invent past events,
numbers or client names."""


def pitch(brief, docs, chunks, client):
    # Rank whole documents by the sum of their chunk scores, keep the 3 most relevant.
    totals = {}
    for score, c in bm25_search(brief, chunks):
        totals[c["file"]] = totals.get(c["file"], 0) + score
    top_files = [f for f, _ in sorted(totals.items(), key=lambda x: -x[1])[:3]]
    context = "\n\n".join(f"[file: {d['file']} | dated: {d['date']}]\n{d['title']}\n{d['body']}"
                          for d in docs if d["file"] in top_files)
    text = call_claude(client, PITCH_PROMPT,
                       f"Past work:\n\n{context}\n\nClient brief: {brief}", effort="high")
    print(f"Documents used: {', '.join(top_files)}\n\n{text}")


# ---------- Command line ----------

TEST_QUESTIONS = [
    "Which sound vendor did we use for the Jaipur event, and what did it cost?",
    "What is our policy on advance payments to new vendors?",
    "A client wants a 300-person offsite in Goa in monsoon. What did we learn last time that we should tell them?",
    "Who is the best photographer we have worked with in Hyderabad?",
    "What is the current day rate for Stagecraft Lights?",
    "Find our past work for a pharma client launch.",
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # so the ₹ sign prints on Windows
    args = sys.argv[1:]
    use_cli = "--cli" in args
    args = [a for a in args if a != "--cli"]
    if not args:
        print(__doc__)
        return
    if use_cli:
        client = None  # call_claude() will go through the Claude Code CLI
    else:
        import anthropic
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    docs = load_documents()
    chunks = build_index(docs)

    if args[0] == "--pitch":
        pitch(" ".join(args[1:]), docs, chunks, client)
    elif args[0] == "--tests":
        for q in TEST_QUESTIONS:
            data = ask(q, chunks, client)
            print_answer(q, data)
            print(f"   (retrieved chunks: {data['retrieved']})")
    else:
        question = " ".join(args)
        print_answer(question, ask(question, chunks, client))


if __name__ == "__main__":
    main()
