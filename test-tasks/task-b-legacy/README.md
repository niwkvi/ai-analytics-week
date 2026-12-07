# Наследство

Новая посылка: `submission_v2.csv`. Она использует восстановление меток
из предоставленных задержанных агрегатов `f_13/f_15`; метод и проверка описаны
в `DECODER_RESULTS.md`. Это пакетный метод с использованием более поздних
строк файла. Принятая ранее посылка `submission_final.csv` сохранена.

```sh
uv run --locked python decode_aggregates.py --validate
uv run --locked python decode_aggregates.py --submit
```

Окружение управляется через uv; зависимости описаны в `pyproject.toml`
и зафиксированы в `uv.lock`. Исходный `requirements.txt` сохранён как файл условия.

```sh
cd test-tasks/task-b-legacy
uv sync --locked
```

Проверка импортов без обучения:

```sh
uv run --locked python -c "import pandas, sklearn, catboost; print('Imports OK')"
```

Команды экспериментов:

```sh
uv run --locked python experiments.py
uv run --locked python catboost_experiments.py
uv run --locked python numeric_probe.py
uv run --locked python select_final.py
```

Обучение выбранной конфигурации и создание `submission_final.csv`:

```sh
uv run --locked python train_final.py
```

Конфигурация фиксируется в `final_config.json`. Таблицы результатов:
`experiment_results.json`, `numeric_log.txt`, `selection_results.json`,
`holdout_results.json`. Контроль формата CSV: `submission_check.json`.

В validation используются временные границы 90 и 120 дней, горизонт 60 дней,
исключение 260 сущностей и 26 групп из всей обучающей истории. После выбора
конфигурации выполняется отдельная проверка на границе 150 дней с новым
набором исключённых ID. Cold-start здесь искусственный: исходные признаки
исключённых сущностей уже могли содержать их историю. Поэтому оценка не
полностью воспроизводит появление новых сущностей в production.

`f_11`, `f_18`, `f_22` исключены как агрегаты target по всему train.
Новые исторические признаки используют только предыдущие события;
validation target не используется при построении признаков. Статистики
без target могут обновляться предыдущими событиями validation/test.

`starter.py` — исходный baseline. `solution.py` — ранее подготовленный вариант;
его сохранённые оценки находятся в `validation_results.json`. Скрипты
`explore.py`, `validate.py`, `tune.py`, `recent.py`, `categorical.py` и
`logistic.py` — предварительные эксперименты.
