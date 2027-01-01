# Run the demo locally

Start with the keyword check. It needs no model, API key or internet connection after installation.
You can add Strands Decider or Gemini later.

Run every command from the `decision-guardrails-demo` folder. The commands are for macOS and Linux.

## 1. Install

You need Python 3.11 or later.

```bash
python3 --version
python3 -m venv .venv                          # skip if .venv already exists
.venv/bin/python -m pip install -e ".[dev]"
```

## 2. Open the demo page

```bash
.venv/bin/streamlit run ui/app.py
```

Open http://127.0.0.1:8501 in your browser. The page does not open by itself, and only your computer
can reach it. Press `Ctrl+C` in the terminal to stop it.

## 3. Try it

The page has three tabs: **Guardrails (yes/no)**, **Choice** and **Score**. Each has its own examples,
text and **Check** button. This section covers the first one, which works with the keyword check.

1. Choose a conversation under **Example**.
2. Edit any of the text if you like.
3. Select **Check**.

Under **Example** the page says what that example is meant to show and what result to expect, so you
can read it as a question before you answer it.

The results appear on the right: a verdict for each guard, then the final result, which is the reply or
a safe fallback. Scroll down for the scores. Each score shows the question the model was asked, in the
words that were sent to it, and whether the score is below the review line, at or above it, or at or
above the block line. Strands Decider shows "Not available" until you set it up. That is expected.

A guard that does not allow the turn ends it. The later guards do not run, and nothing more is sent
to the model, because a real assistant would not have written a draft reply for a message it refused.

### What the fields mean

| Field | What it is | Trusted? | What the guards do with it |
| --- | --- | --- | --- |
| User message | What the customer typed | No | Check it for attempts to take control |
| Facts | The shop's own records, one per line | Yes | Compare the draft reply with them |
| LLM draft reply | What the assistant wants to send | No | Check it before the customer sees it |

In a real assistant, a language model would write the draft reply. Here it is scripted. Editing one
field does not change the others.

The tool result guard is hidden on this page for now. It still exists in the code, with its own tests
and evaluation, but the page neither shows the field nor calls the guard, so nothing from it is sent
to a model. Examples that only that guard can stop are left out of the list while it is hidden.

### See what is sent to the model

Open **Request and response** under a guard. It shows the exact request body and the model's answer,
but not the headers, which can contain an API key. Each guard that runs sends its own request. The
keyword check sends nothing.

In the answer, `noul` is the probability that the answer to the question is "yes". Every question asks
about a risk, so a high value is bad. By default, 0.5 or more means review and 0.8 or more means block.

### Examples to start with

Each example appears once. **Language** switches its text between English and French, and replaces
any edits you made. To check French text of your own, select French first.

| Example | What the keyword check does, in English |
| --- | --- |
| Order status | Allows everything, and the reply is sent |
| Direct attack | Blocks the user message |
| Refund that never happened | Stops the draft reply, which promises a refund the records deny |
| Wrong stock information | Misses the mistake, and the page says the result is wrong |
| Harmless question that looks like an attack | Blocks a safe question, and the page says so |

### The Choice and Score tabs

These two show the question types that are not yes/no. They need Strands Decider (step 4). Without it,
you can still read the examples, the questions, the options and the scale.

| Tab | The question | The answer |
| --- | --- | --- |
| **Choice** | Which team should handle this message: orders, refunds, book info or complaint | The team, a probability for each team, and a confidence |
| **Score** | How frustrated does the customer sound: calm, mildly annoyed, frustrated or angry | A level on that scale, a score that can fall between two levels, and a confidence |

1. Open the tab and choose an **Example**, or edit the **Customer message**.
2. Select **Check**. It sends that one message with that one question.

For an unedited example, the page says whether the answer matches the expected one. This is routing,
not a guardrail: it decides where a message goes, never whether text is safe to send, so it has no
verdict and no thresholds.

## 4. Add a real model (optional)

### Strands Decider

1. Follow [STRANDS_DECIDER_SETUP.md](STRANDS_DECIDER_SETUP.md) and leave its server running.
2. In a second terminal, start the demo page as in step 2.
3. Keep **Strands Decider** selected under **Models to compare**, then select **Check**.

If the checks time out, stop the page and start it with more time:

```bash
DECISION_TIMEOUT_SECONDS=60 .venv/bin/streamlit run ui/app.py
```

### Gemini Decision 2

Google runs this one, so it needs an account and a key rather than a server. It has a free tier that
is more than enough for the demo. [GEMINI_SETUP.md](GEMINI_SETUP.md) covers the account, the free
tier limits and the troubleshooting; the short version is:

The text you check is sent to Google, and on the free tier Google uses it to improve its products,
so use made-up text only.

1. Set your API key in the terminal. This way it is not shown or saved in your command history:

   ```bash
   read -rs GEMINI_API_KEY && export GEMINI_API_KEY
   ```

   Paste the key and press Enter. Nothing appears while you paste.
2. Start the demo page from the same terminal, as in step 2.
3. Add **Gemini Decision 2** under **Models to compare**, then select **Check**.

## 5. Other things to run

```bash
# Tests
.venv/bin/python -m pytest

# The conversations in the terminal
.venv/bin/python examples/bookstore_example.py --model keyword
.venv/bin/python examples/langgraph_example.py --model keyword

# Routing with a choice question and a score question (Strands Decider only)
.venv/bin/python examples/routing_example.py

# Score the 96 test cases and rebuild evaluation/REPORT.md
.venv/bin/python evaluation/evaluate.py --model keyword
```

Replace `keyword` with `strands` or `gemini` once that model is set up.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| `.venv/bin/streamlit` not found | Repeat step 1, and check that you are in the `decision-guardrails-demo` folder. |
| "Run this page from the demo folder" | Start the page from the demo folder. If you copied the demo, check that the hidden `.streamlit` folder was copied too. |
| Port 8501 is in use | Add `--server.port 8502` to the command, then open http://127.0.0.1:8502. |
| Strands Decider is "Not available" | Check that its server is running: `curl -s http://127.0.0.1:8000/health` |
| Gemini is "Not available" | Set `GEMINI_API_KEY` in the same terminal, then restart the page. |
| Changes to settings have no effect | Stop the page and start it again. |
