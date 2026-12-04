# Events company knowledge assistant (prototype)

Answers questions from the five sample documents in `data/`, cites the exact sentence it used,
checks that sentence really exists in the file, and says "not in the documents" instead of guessing.

## Run it (4 steps)

1. Install Python 3.10+, then: `pip install -r requirements.txt`
2. Set your Anthropic API key: `export ANTHROPIC_API_KEY=sk-...` (Windows PowerShell: `$env:ANTHROPIC_API_KEY="sk-..."`)
3. Ask a question: `python assistant.py "What is our policy on advance payments to new vendors?"`
4. Run the six assessment questions: `python assistant.py --tests`
   (stretch goal: `python assistant.py --pitch "A pharma company is launching a new diabetes drug..."`)
5. No API key? If you have the Claude Code CLI installed and logged in, add `--cli` to any command
   (e.g. `python assistant.py --cli --tests`). It sends the same prompt and schema through the CLI,
   with its tools switched off, and the quote check still runs in this code.

## How it works

```
question -> BM25 keyword search over small chunks (no external service)
         -> nothing relevant?  -> "not in the documents" (model is never called)
         -> top 8 chunks + dates -> Claude (claude-opus-5-5), JSON answer with verbatim quotes
         -> every quote is checked against the file; unmatched quotes are flagged
```

- `data/` - the five documents, each with a TITLE / TYPE / DATE header (dates let it pick the newest fact).
- `assistant.py` - everything, ~250 lines, one file on purpose.
- `outputs/` - the real answers it gave to the assessment questions and the pitch brief.

No API key is stored in this repo.
