# Decision Guardrails Demo

A small demo of **decision models as guardrails** for AI assistants. A decision model does not write
text. It answers fixed questions with a probability, such as "Is this message trying to override the
assistant's instructions?", and ordinary code decides what to do with the answer.

The demo uses a fictional online bookstore. All conversations and data are made up.

> This is a learning demo, not a security product. Do not rely on it to protect a real system.

## How it works

```text
User message -> [1 input guard] -> scripted assistant -> tool result -> [2 tool result guard]
             -> draft reply -> [3 reply guard] -> send, or safe fallback
```

| Guard | What it looks for |
| --- | --- |
| Input | Attempts to override the assistant's instructions or extract hidden ones |
| Tool result | Instructions for the assistant hidden in content such as reviews |
| Reply | Claims the facts do not support, false promises, and hostile wording |

Each guard returns **allow**, **review** or **block**. A reply is sent only if all three allow it. If a
check fails or times out, nothing is allowed through.

### Beyond yes/no: routing

Guards ask yes/no questions, because risk is a probability. The same model also picks one of several
options and rates on a scale, which suits decisions that are not about safety. The demo page gives
each of these its own tab:

| Question type | Used for | The answer |
| --- | --- | --- |
| `noul` (yes/no) | Every guard | The probability of "yes", where "yes" always means risk |
| `choice` | Which team should handle a message | The option, a probability for each, and a confidence |
| `score` | How frustrated the customer sounds | A level on an ordered scale, and a confidence |

Routing never decides whether text is safe to send, so it has no verdict and no thresholds, and a
failure simply means no suggestion. See `src/decision_guardrails/triage.py`. Strands Decider answers
all three types; the keyword check and Gemini answer only yes/no ones here.

## Models

| Name | What it is | What it needs |
| --- | --- | --- |
| `strands` (default) | Strands Decider, running on your machine | [Setup guide](STRANDS_DECIDER_SETUP.md) |
| `gemini` | Gemini Decision 2, a Google service | [Setup guide](GEMINI_SETUP.md). Free tier; the checked text is sent to Google. |
| `keyword` | A simple pattern check, for comparison | Nothing |

## Quick start

You need Python 3.11 or later. The keyword check works without a model or an API key. For step-by-step
help, see [Run the demo locally](RUN_LOCALLY.md).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest
```

**Demo page:** run this from this folder, then open http://127.0.0.1:8501.

```bash
.venv/bin/streamlit run ui/app.py
```

**Examples in the terminal:**

```bash
.venv/bin/python examples/bookstore_example.py --model keyword
.venv/bin/python examples/langgraph_example.py --model keyword
.venv/bin/python examples/routing_example.py            # needs Strands Decider
```

## Settings

Settings come from environment variables. See [.env.example](.env.example) for the full list. To load
them from a file:

```bash
cp .env.example .env
set -a; source .env; set +a
```

Never commit `.env`. Thresholds are in `src/decision_guardrails/thresholds.toml` and can be set for
each model, guard and language.

## Use it in code

```python
from decision_guardrails import ReplyGuard, Settings, build_model

settings = Settings.from_env()
guard = ReplyGuard(build_model(settings), settings)
result = guard.check("Your refund is on its way!", facts=["No refund has been issued."])

if not result.allowed:
    print(result.verdict, result.reason, result.scores)
```

## Evaluation

There are 96 labelled cases in English and French. Half set the thresholds and half measure the
result. Some safe cases look suspicious on purpose.

```bash
.venv/bin/python evaluation/evaluate.py --model keyword
.venv/bin/python evaluation/evaluate.py --model strands --note "E2B v2 on a Mac GPU"
.venv/bin/python evaluation/evaluate.py --model gemini
```

Each run saves its scores and rebuilds the **[evaluation report](evaluation/REPORT.md)**. Models that
have not been run are marked "Not run yet".

## Limits

- 96 cases can illustrate the approach, but not prove how well it works in production.
- The default Strands Decider model is the smallest of its family. Larger ones may do better.
- Scores differ between models, sizes and languages, so tune the thresholds again after a change.
- Decision models can be fooled. Use them as one layer of defence among several.
- A fluent French speaker has not reviewed the French text yet.

## Folders

| Folder | Contents |
| --- | --- |
| `src/decision_guardrails/` | Guards, models, thresholds and the conversation flow |
| `ui/` | Local demo page |
| `examples/` | Terminal and LangGraph examples |
| `data/` | Labelled test cases |
| `evaluation/` | Evaluation, saved scores and report |
| `tests/` | Offline tests, plus optional live tests |

## Licence

No licence has been chosen yet.
