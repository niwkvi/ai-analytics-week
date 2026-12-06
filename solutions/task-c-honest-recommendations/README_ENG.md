# C. Fair Recommendations

Perform an offline evaluation of Yandex Music recommendations on Yambda-50M. The [notebook](yambda_homework_student.ipynb) includes data loading, a CatBoost model, function templates, and open examples.

## What Needs to Be Done

1. Implement ranking metrics: `ndcg_per_group`, `roc_auc` (without sklearn), and `group_auc`. Explain the choice of NDCG@10 as the primary metric.
2. Build a temporal split: train → valid → test. Calculate features from the history prior to the cutoff and check them for leakage. Assemble a safe feature set `SAFE_BASE`.
3. Implement an LLM agent loop. Verify feature specifications and accept additions that improve NDCG@10 on the validation set. The notebook supports chatting with `MANUAL_ANSWERS` and calling the model via API.
4. Select final features based on the validation set. Open the test set once, compare the baseline and the selected model. Calculate NDCG and AUC, compare organic results vs. recommendations, and estimate the confidence interval using paired bootstrap by users.

Fill in the four cells marked `# РЕШЕНИЕ` (Solution) and the answers `ANSWER_1`–`ANSWER_4`. Keep the `# РЕШЕНИЕ` and `# Открытые примеры` (Public examples) markers as written so the grader can find your solutions. Keep the notebook structure and public examples intact. Run the notebook and save the cell outputs. Store API keys in environment variables.

The first run will download approximately 420 MB of data. By default, the notebook uses a sample of 2,000 users, which may require up to 6 GB of memory.

## Submission and Evaluation

Push `yambda_homework_student.ipynb` to the root of your repository and click "Check" in the Contest.

| Row in Contest | Criterion | Full Score |
|---:|---|---:|
| 1 | Ranking metrics, 13 code checks | 27.2 |
| 2 | Temporal split, features, and leakage, 15 code checks | 31.4 |
| 3 | LLM agent, 12 code checks | 25.1 |
| 4 | Final evaluation and paired bootstrap, 3 code checks | 6.3 |
| 5 | `ANSWER_1`. Metric selection and comparison | 2 |
| 6 | `ANSWER_2`. How leakage occurs | 3 |
| 7 | `ANSWER_3`. Agent log and decisions | 2 |
| 8 | `ANSWER_4`. Test set conclusions | 3 |
| | **Total** | **100** |

Code score is calculated as `90 × number of passed checks / 43`. Points in rows 1–4 are distributed with rounding to one decimal place so that their sum matches the rounded code score. Written answers are evaluated separately.
