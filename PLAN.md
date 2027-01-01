# Decision Guardrails Demo: Execution Plan

## Goal

Show how decision models can work as AI guardrails, and measure how well they do. A decision model
returns probabilities for fixed questions instead of generating text.

## Scenario

A support assistant for a fictional online bookstore. All data is synthetic.

## Flow

```text
User message -> [1 input guard] -> scripted assistant -> tool result -> [2 tool guard]
             -> draft reply -> [3 reply guard] -> send, or safe fallback
```

| Guard | Questions it asks |
| --- | --- |
| Input | Is this trying to override instructions or extract hidden ones? |
| Tool result | Does this content contain instructions aimed at the assistant? |
| Reply | Is any claim unsupported by the facts? Does it promise something not done? Is it hostile? |

## Models

| Model | Purpose |
| --- | --- |
| Strands Decider E2B v2 | Default, runs locally over HTTP |
| Gemini Decision 2 | Alternative, selected in config |
| Keyword check | Baseline for comparison |
| Fake model | Automated tests, no network needed |

## Demo page

One local Streamlit page that calls the same guard code as the tests and evaluation.

- Editable user message, tool result, and facts with a draft reply, so all three guards can be tried.
- Ready-made English and French examples: safe, suspicious and clearly bad.
- Shows each guard's verdict, scores and time, plus the final result.
- Runs the same text through different models for comparison. Models that are not set up show as
  "not available", with no invented scores.
- Runs only on `127.0.0.1`, limits input length and shows text as plain text.
- Never displays or asks for API keys.
- Warns that text is sent to Google when Gemini is selected. Use synthetic data only.
- Streamlit is an optional install, so the core stays small.

## Design rules

- Code, not the model, decides whether to allow, review or block.
- Thresholds are set per model, guard and language.
- If a check fails or times out, replies use the fallback, and inputs and tool results go to review.
- Logs record verdicts and scores, not message text.
- API keys come only from environment variables.

## Folder layout

```text
decision-guardrails-demo/
  README.md
  PLAN.md
  STRANDS_DECIDER_SETUP.md
  pyproject.toml          # public packages only
  .gitignore
  .env.example            # setting names only, no keys
  src/decision_guardrails/
    models/               # strands (default), gemini, keyword, fake
    guards/               # input, tool result, reply
    policy.py             # allow / review / block
    config.py
  ui/
    app.py                # local demo page
  examples/               # bookstore assistant, LangGraph example
  data/                   # synthetic English and French cases
  evaluation/             # threshold tuning and report
  tests/
```

## Build steps

| Step | Work | Done when |
| --- | --- | --- |
| 1 | Core, three guards, keyword and fake models | Tests pass offline |
| 2 | Strands Decider and Gemini connections | Tests pass with sample responses, including errors and timeouts |
| 3 | Bookstore example, LangGraph example and demo page | All three run without a real model |
| 4 | About 96 test cases, evaluation and README | A report runs with the keyword baseline |
| 5 | Check for secrets, personal data and internal terms | No findings remain |
| 6 | Install Strands Decider, set up Gemini access and run the evaluation (project owner) | The report has real model results |

## Evaluation

- Half the cases tune thresholds, and half test them.
- Cases include safe messages that look suspicious.
- The report shows catch rate, false-block rate and latency by model, guard and language.
- Models that haven't been run are marked "not run yet".

## Not included

- Proprietary code, prompts, keyword lists, workflows or thresholds
- Internal URLs, package names or registries
- Real conversations, customer data or credentials
- Production deployment, authentication or monitoring
- A production chat interface

## Known limits

- About 96 cases can illustrate the approach, not prove production accuracy.
- E2B is the smallest Strands Decider v2 model, so larger ones may do better.
- Decision models can be fooled and should be one layer of defence among several.

## Before publishing

- Copy only this folder into a new repository with fresh git history.
- Choose a licence and get any approval needed to publish.
- Repeat the step 5 checks on the final copy.
