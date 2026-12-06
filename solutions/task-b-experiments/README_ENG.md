# B. Experiments

The team tested four variants of reminders for repeat orders. The change may affect the margin and the number of complaints. For each experiment, estimate the effect on the margin, construct a confidence interval, check the complaint limit, and calculate the sample size for the next test.

Formulas and rounding rules are provided in the "Calculation Rules" section of the working notebook.

## How to Complete the Task

1. Open [homework_template.ipynb](homework_template.ipynb). If necessary, install dependencies using the command: `python -m pip install -r requirements.txt`.
2. Fill in the `solve` section. The notebook loads `users.csv` and `protocols.csv`. Use CUPED, calculate the B − A effect, and construct a two-sided 95% Welch confidence interval. For complaints, calculate the upper one-sided 95% bound in percentage points. Then, calculate the total sample size for the next test and make a decision on whether to launch the change.
3. Run the validation on a separate public example from the `example/` directory. The last cell will generate `answers.csv` and verify its format. You can also check the format of the final file using the command: `python check_format.py answers.csv`.
4. Push `answers.csv` to the root of your repository and click "Check" in the Contest. This CSV file will be used for evaluation.

The `answers.csv` file must contain a header from [sample_submission.csv](sample_submission.csv) and four rows with IDs `exp_01`–`exp_04`, one row per experiment. Use a dot (.) as the decimal separator. `n_total_plan` should be a non-negative integer, and `launch` should be either `0` or `1`.

Specify the `effect` and the bounds `ci_low` and `ci_high` in rubles per user, and `complaint_upper_pp` in percentage points.

## Evaluation

Each check is performed separately for each of the four experiments. One experiment accounts for a quarter of the maximum row score. An exact match is required for the `launch` field.

| Contest ID | Check | Maximum Points |
|---:|---|---:|
| 1 | Planned sample size `n_total_plan` | 15 |
| 2 | Effect `effect` | 20 |
| 3 | CI Center `(ci_low + ci_high) / 2` | 15 |
| 4 | CI Half-width `(ci_high − ci_low) / 2` | 15 |
| 5 | Upper complaint bound `complaint_upper_pp` | 15 |
| 6 | Launch decision `launch` | 20 |
| | **Total** | **100** |

Both confidence interval checks require the condition: `ci_low < effect < ci_high`.
