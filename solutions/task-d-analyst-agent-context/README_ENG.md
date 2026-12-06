# D. Context for the AI Analyst Agent

You are working in product analytics for a fictional urban delivery service.
The service operates in four regions and acquires users through organic,
performance, and CRM channels. Weekly monitoring has detected five independent
signals of a decline in orders in 2026.

Similar signals may hide different situations: a drop in traffic,
a change in conversion rate, incomplete data loading, seasonality, or several
changes occurring simultaneously.

Your task is to configure the working context for the AI agent, connect your own model to the ready-made notebook, and perform an initial diagnosis of the five signals. You do not need to write or submit code.

## What You Can Use

- `BUSINESS_CONTEXT.txt` — definitions of metrics, fields, and acceptable answers;
- `weekly_metrics.csv`, `changes.csv`, `data_quality.csv` — data for the five cases;
- your own `methodologies.md` from Task A, if you have it;
- your own model with an OpenAI-compatible API.

You do not need to resubmit the methodology from Task A. You can use it as a source when filling out `agent_context.md`.

## What Needs to Be Done

1. Open `agent_context.md` and fill in the six sections. Remove all `[ЗАПОЛНИТЕ]` markers.
2. Open `agent_homework.ipynb`. In the connection cell, set `BASE_URL` and `MODEL`, then enter your API key when prompted. Your input is hidden.
3. Run the entire notebook. It will pass the context and data for the five cases to the model, check the answer format, and create `answers.csv`.
4. Push the created `answers.csv` to the root of your repository and click "Check" in the Contest.

In `agent_context.md`, describe the agent's general workflow: how it identifies a drop, checks data quality, localizes the change, matches it with events, and separates fact from hypothesis. Do not include ready-made answers, dates, or event codes for specific `case_id` in the context.

## What Is Being Evaluated

Submit `answers.csv` with the template header and one row per case ID from `case_01` to `case_05`. Each case is worth up to 20 points.

| Check | Points per Case |
|---|---|
| Start date and magnitude of the drop | 4 |
| Region, segment, and channel | 6 |
| Mechanism of the drop and associated event | 6 |
| Conclusion status and next step | 4 |

Text values are compared after trimming whitespace and converting to lowercase. 0 points are awarded for a missing or duplicated case. The final score is up to 100 points.

`agent_context.md` is not evaluated or uploaded. It is your working tool: you can modify it and re-run the agent until the result is convincing.
