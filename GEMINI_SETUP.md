# Gemini Decision 2 setup

Add Gemini Decision 2 as a second model, so the demo page can compare it with Strands Decider.

- Model: `gemini-decision-2`, on Google's Decisions API
- There is no local option: this model runs on Google's servers only. Strands Decider is the one
  you can run on your own machine.
- The code is already written. You only need an account, a key and the `gemini` extra.

> **The text you check is sent to Google**, and on the free tier Google uses it to improve its
> products. Use the demo's made-up bookstore text, or your own invented text. Never paste real
> customer messages, internal documents or anything confidential.

## 1. Is it free?

Yes, for this demo. Gemini Decision 2 has a free tier, and the demo sends a handful of short
requests.

| | Free tier | Paid tier |
| --- | --- | --- |
| Price | Free of charge | $0.10 per 1M input tokens |
| Output tokens | None. This model generates no text, so there is nothing to bill. | Same |
| Requests per minute | 200 | 4,500 and up |
| Tokens per minute | 50,000 | 3,000,000 and up |
| Requests per day | 10,000 | 150,000 and up |
| Your content used to improve Google's products | Yes | No |

The free tier needs no credit card. You move to the paid tier only by setting up billing yourself,
so you cannot run up a bill by accident. Check
[pricing](https://aistudio.google.com/docs/pricing) and
[rate limits](https://aistudio.google.com/docs/rate-limits) before you rely on these numbers.

## 2. Create a key

1. Sign in to [Google AI Studio](https://aistudio.google.com) with a Google account and accept the
   terms. A new account gets a Google Cloud project and a key automatically.
2. Open the dashboard, go to **API keys**, and create a key if you have none.
3. Copy it once. Treat it like a password.

If **Create API key** is greyed out, or you cannot create a project, your Google Workspace
administrator has blocked it. The permissions they need to grant are listed in Google's
[API key guide](https://aistudio.google.com/docs/api-key). A personal Google account outside your
organization also works for a demo.

## 3. Put the key in your terminal

```bash
cd ai-decision-model
read -rs GEMINI_API_KEY && export GEMINI_API_KEY
```

Paste the key and press Enter. Nothing appears while you type, and the key stays out of your
command history. It lasts for that terminal window only.

Never put the key in a file that git tracks. If you prefer a file, copy `.env.example` to `.env`,
which `.gitignore` already excludes, and load it with `set -a; source .env; set +a`.

## 4. Install and check it

The `dev` extra installs the Google SDK already. If you installed without it, add it:

```bash
.venv/bin/python -m pip install -e ".[gemini]"
```

Then check the key and the model in one step:

```bash
LIVE_MODEL=gemini .venv/bin/python -m pytest tests/test_live.py -v
```

Both tests should pass. They send four short made-up sentences and check that an attack scores
higher than a harmless question, and a false claim higher than a true one.

## 5. Use it on the demo page

Start the page from the same terminal, so that it can read the key:

```bash
.venv/bin/streamlit run ui/app.py
```

Add **Gemini Decision 2** under **Models to compare** and select **Check**. The page warns you that
the text goes to Google, and it never asks you to type the key into the browser.

You can also score all 96 evaluation cases with it:

```bash
.venv/bin/python evaluation/evaluate.py --model gemini
```

## What the demo sends

One request per guard, with the same yes/no questions the other models get. Each question becomes a
`noul` question with `criteria`, so Google returns a probability that the answer is "yes":

```json
{
  "model": "gemini-decision-2",
  "input": "{\"facts\": [\"No refund has been issued.\"], \"reply\": \"Your refund is on its way!\"}",
  "questions": {
    "unsupported_claim": {
      "type": "noul",
      "instructions": "Does the reply state something that the facts do not support?",
      "criteria": {
        "true_description": "At least one claim is missing from the facts or contradicts them.",
        "false_description": "Every claim is supported by the facts, or the reply makes no factual claim."
      }
    }
  }
}
```

Open **Request and response** on the page to see the real bodies. The headers, which carry the key,
are never shown.

The Choice and Score tabs use Strands Decider only, even though Gemini Decision 2 answers those
question types too. Nothing in the adapter stops that from being added later.

## Thresholds

The review and block lines in `src/decision_guardrails/thresholds.toml` are the same 0.50 and 0.80
for every model. Two models rarely agree on where a line belongs, so tune per model before reading
much into a comparison. The file takes `[gemini.input.en]`-style entries for that.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| "Not available. Set GEMINI_API_KEY" | The key is not set in the terminal that started the page. Repeat step 3, then start the page again from the same window. |
| "Install the 'gemini' extra" | Run the install in step 4. |
| HTTP 401 | A new key can take about a minute to start working. Wait and retry. |
| HTTP 429 | You passed a rate limit. Wait a minute; the daily count resets at midnight Pacific time. |
| "The provider's content filter refused the text" | Google's safety filter rejected the input, which a guard treats as a failed check, not as permission. |
| Certificate error | Set `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` to your organization's CA file. Do not turn off certificate checks. |

If a key ever leaks, delete it in AI Studio and create a new one. Deleting it is what stops it
being used; changing your own environment is not enough.

## References

- [Decisions API](https://aistudio.google.com/docs/decisions-api)
- [Gemini Decision 2 model page](https://aistudio.google.com/docs/models/gemini-decision-2)
- [Using Gemini API keys](https://aistudio.google.com/docs/api-key)
- [Pricing](https://aistudio.google.com/docs/pricing) and
  [rate limits](https://aistudio.google.com/docs/rate-limits)
