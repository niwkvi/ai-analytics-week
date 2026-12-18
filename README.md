# AI Analytics Week

Lecture slides, recordings and contest solutions from AI Analytics Week, a week-long intensive by the Yandex School of Data Analysis (YSDA), 23–27 November 2026.

## Lectures

- **01 — Introduction to AI analytics**: [slides](./lectures/01-introduction-to-ai-analytics.pdf) · [recording](https://www.youtube.com/live/40m-D_oYEis)
  The changing role of analytics, what context to give an AI agent, a map of seven analytical methods, solving a case with AI.
- **02 — From data platform to LLM context: structuring context for analytical tasks**: [slides](./lectures/02-from-data-platform-to-llm-context.pdf) · [recording](https://www.youtube.com/live/Cc4VO1pTJ_4)
  DWH and the data platform as context, how an LLM agent perceives context, working with external data, self-checks.
- **03 — Experiments and LLMs**: [slides](./lectures/03-experiments-and-llms.html) · [recording](https://www.youtube.com/live/xFEzZ4PDNao) · seminar [slides](./lectures/03-experiments-and-llms-seminar.html) · [recording](https://www.youtube.com/live/ERCWN-jKmhE)
  Planning an A/B test, sample size, typical analysis mistakes, generating a design doc and calculation code with an LLM.
- **04 — Modeling and ML**: [notebook, tools and data](./lectures/04-modeling-and-ml/) · [recording](https://www.youtube.com/live/2GzuntpnQOc)
  Building and improving ML pipelines with an LLM; see `RUN.txt` to launch the notebook.
- **05 — Agentic systems**: [slides](./lectures/05-agentic-systems.pdf) · [recording](https://www.youtube.com/live/etcQ4WnvlNY) · seminar [notebook](./lectures/05-agentic-systems-seminar.ipynb) · [recording](https://www.youtube.com/live/kPRtRdQxfv4)
  Agent architecture, the agent loop and runtime, multi-agent systems, evals and a knowledge layer, getting an agent ready for production.

## Solutions

- **[Task A — Methodological context](./solutions/task-a-methodology/)**: analytical method cards for an AI analyst, applied to five business cases
- **[Task B — Experiments](./solutions/task-b-experiments/)**: margin effects, confidence intervals, complaint guardrails and sample sizes for four reminder experiments
- **[Task C — Honest recommendations](./solutions/task-c-honest-recommendations/)**: ranking metrics, leak checks, an LLM feature-search agent and a paired bootstrap on Yambda-50M
- **[Task D — Context for an AI analyst agent](./solutions/task-d-analyst-agent-context/)**: the agent's working context and its diagnosis of five order-drop signals

## Test tasks

- **[Task B — Legacy](./test-tasks/task-b-legacy/)**: a CatBoost model with time-based validation and a cold-start check; the raw `train.csv` and `test.csv` are not included
- **[Task C — Radio intercept](./test-tasks/task-c-radio-intercept/)**: identifying the transmitting station from letter run lengths with a maximum-likelihood model, 99.98% accuracy in 5-fold validation
- **[Task D — Two checkouts](./test-tasks/task-d-two-checkouts/)**: simulating two checkout queues on one doubly linked list in O(n), in C and Python

## Result

Contest scores for the four tasks and the 25-question quiz.

| Task | Score |
|---|---:|
| A — Methodological context | 98.8 / 100 |
| B — Experiments | 100 / 100 |
| C — Honest recommendations | 97.9 / 100 |
| D — Context for an AI analyst agent | 100 / 100 |
| Quiz — 25 questions | 96 / 100 |
| **Total** | **492.7 / 500** |

## Author

- Natalya Inichkina
