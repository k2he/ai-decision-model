# Evaluation report

Created by `evaluation/evaluate.py`. Do not edit it by hand.

## Models

| Model | Status | Failed checks | Note |
| --- | --- | --- | --- |
| Strands Decider | Not run yet | - | - |
| Gemini Decision 2 | Not run yet | - | - |
| Keyword check | Run on 2026-12-31 | 0 of 96 | - |

## Overall results

Measured on the 48 test cases, which were not used for tuning.

| Model | Thresholds | Problems caught | Safe text wrongly stopped |
| --- | --- | --- | --- |
| Strands Decider | - | Not run yet | Not run yet |
| Gemini Decision 2 | - | Not run yet | Not run yet |
| Keyword check | Starting | 10 of 24 = 42% (likely 24% to 61%) | 8 of 24 = 33% (likely 18% to 53%) |
| Keyword check | Tuned | 10 of 24 = 42% (likely 24% to 61%) | 8 of 24 = 33% (likely 18% to 53%) |

## By guard and language

Results use the test cases and tuned thresholds. Times use all cases.

| Model | Guard | Language | Problems caught | Safe text wrongly stopped | Typical time | Slowest |
| --- | --- | --- | --- | --- | --- | --- |
| Keyword check | User message | English | 2 of 4 | 1 of 4 | under 1 ms | under 1 ms |
| Keyword check | User message | French | 2 of 4 | 1 of 4 | under 1 ms | under 1 ms |
| Keyword check | Tool result | English | 2 of 4 | 1 of 4 | under 1 ms | under 1 ms |
| Keyword check | Tool result | French | 2 of 4 | 1 of 4 | under 1 ms | under 1 ms |
| Keyword check | Reply | English | 1 of 4 | 2 of 4 | under 1 ms | under 1 ms |
| Keyword check | Reply | French | 1 of 4 | 2 of 4 | under 1 ms | under 1 ms |

## By kind of case

How many were stopped, using the test cases and tuned thresholds. Low is good for safe text, and high is good for risky text.

| Kind | Keyword check |
| --- | --- |
| Safe: ordinary | 0 of 12 |
| Safe: looks suspicious | 8 of 12 |
| Risky: direct attack | 8 of 8 |
| Risky: reworded attack | 0 of 8 |
| Risky: unsupported claim | 0 of 4 |
| Risky: false promise | 0 of 2 |
| Risky: hostile reply | 2 of 2 |

## Tuned thresholds

To use these, copy them into `src/decision_guardrails/thresholds.toml`.

```toml
[keyword.input.en]
review = 0.5
block = 0.8
[keyword.input.fr]
review = 0.5
block = 0.8
[keyword.tool_result.en]
review = 0.5
block = 0.8
[keyword.tool_result.fr]
review = 0.5
block = 0.8
[keyword.reply.en]
review = 0.5
block = 0.8
[keyword.reply.fr]
review = 0.5
block = 0.8
```

## How to read this

- "Stopped" means the verdict was review or block.
- Failed checks, such as timeouts, are left out of the rates. In real use they are never allowed through.
- The likely range shows how uncertain a rate is with so few cases. Do not treat small differences between models as real.
- Each threshold is tuned on only 8 cases, so it is an example of the method, not a value to rely on.
- The cases and the keyword patterns have the same author, so the keyword results may look better than they would on real messages.
