"""Run-length generative classifier; Python standard library only.

Alphabet permutations preserve run lengths. Averaging forward/reverse
likelihoods makes predictions invariant to message direction.
"""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
NEG_INF = -float('inf')


def run_lengths(signal):
    return tuple(sum(1 for _ in block) for _, block in groupby(signal))


def logadd(a, b):
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    hi = max(a, b)
    return hi + math.log1p(math.exp(min(a, b) - hi))


def directional_logprob(runs, station, parameter):
    if station == 0:
        return ((len(runs) - 1) * math.log1p(-parameter)
                + (sum(runs) - len(runs)) * math.log(parameter))
    score = 0.
    for length in runs[:-1]:
        if station == 1:
            probability = parameter if length == 2 else 1 - parameter if length == 3 else 0.
        else:
            probability = parameter if length == 1 else (1 - parameter) / 5 if 6 <= length <= 10 else 0.
        if probability <= 0:
            return NEG_INF
        score += math.log(probability)
    # The final run may be cut short by the fixed 28-character message length.
    last = runs[-1]
    if station == 1:
        tail = 1. if last <= 2 else 1 - parameter if last == 3 else 0.
    else:
        tail = 1. if last == 1 else (1 - parameter) * max(0, 11 - max(last, 6)) / 5
    return score + math.log(tail) if tail > 0 else NEG_INF


def logprob(runs, station, parameter):
    return logadd(directional_logprob(runs, station, parameter),
                  directional_logprob(runs[::-1], station, parameter)) - math.log(2)


def maximize(function):
    lo, hi = .001, .999
    ratio = (math.sqrt(5) - 1) / 2
    a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    fa, fb = function(a), function(b)
    for _ in range(45):
        if fa > fb:
            hi, b, fb = b, a, fa
            a = hi - ratio * (hi - lo)
            fa = function(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + ratio * (hi - lo)
            fb = function(b)
    return (lo + hi) / 2


def fit(rows):
    grouped = {station: [] for station in range(3)}
    for row in rows:
        grouped[int(row['source'])].append(run_lengths(row['string']))
    parameters = []
    for station in range(3):
        patterns = Counter(grouped[station])
        if station == 0:
            equal = sum(sum(r) - len(r) for r in grouped[0])
            total = sum(sum(r) - 1 for r in grouped[0])
            parameters.append(equal / total)
        else:
            parameters.append(maximize(lambda p: sum(n * logprob(r, station, p) for r, n in patterns.items())))
    return {'parameters': parameters,
            'priors': [len(grouped[s]) / len(rows) for s in range(3)]}


def scores(signal, model):
    runs = run_lengths(signal)
    return [logprob(runs, s, model['parameters'][s]) + math.log(model['priors'][s]) for s in range(3)]


def predict(signal, model):
    values = scores(signal, model)
    return max(range(3), key=lambda s: values[s])


def read_csv(name):
    with (ROOT / name).open(newline='') as file:
        return list(csv.DictReader(file))


def validate(rows):
    rng = random.Random(42)
    folds = [[] for _ in range(5)]
    for station in range(3):
        ids = [i for i, row in enumerate(rows) if int(row['source']) == station]
        rng.shuffle(ids)
        for j, index in enumerate(ids):
            folds[j % 5].append(index)
    predictions = [-1] * len(rows)
    fold_accuracy = []
    for number, valid_ids in enumerate(folds):
        selected = set(valid_ids)
        model = fit([row for i, row in enumerate(rows) if i not in selected])
        correct = 0
        for i in valid_ids:
            predictions[i] = predict(rows[i]['string'], model)
            correct += predictions[i] == int(rows[i]['source'])
        fold_accuracy.append(correct / len(valid_ids))
        print(f'Fold {number + 1}: {correct}/{len(valid_ids)}', flush=True)
    confusion = [[0] * 3 for _ in range(3)]
    errors = []
    for row, guess in zip(rows, predictions):
        truth = int(row['source'])
        confusion[truth][guess] += 1
        if truth != guess:
            errors.append({'string': row['string'], 'truth': truth, 'prediction': guess,
                           'runs': run_lengths(row['string'])})
    return {'fold_accuracy': fold_accuracy,
            'accuracy': sum(confusion[s][s] for s in range(3)) / len(rows),
            'confusion_matrix': confusion, 'errors': errors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-validation', action='store_true')
    args = parser.parse_args()
    train, test, example = [read_csv(n) for n in ['train_signals.csv', 'test_signals.csv', 'example.csv']]
    for row in train + test:
        assert len(row['string']) == 28 and set(row['string']) <= set('ABCDEF')
    assert [r['string'] for r in test] == [r['string'] for r in example]
    if not args.skip_validation:
        report = validate(train)
        (ROOT / 'validation.json').write_text(json.dumps(report, indent=2))
        print('OOF accuracy:', report['accuracy'], flush=True)
    model = fit(train)
    (ROOT / 'model.json').write_text(json.dumps(model, indent=2))
    # Check both required invariances on every train and test signal.
    rng = random.Random(2026)
    for row in train + test:
        alphabet = list('ABCDEF')
        rng.shuffle(alphabet)
        transformed = row['string'].translate(str.maketrans('ABCDEF', ''.join(alphabet)))[::-1]
        assert predict(transformed, model) == predict(row['string'], model)
    answers = [{'string': row['string'], 'source': predict(row['string'], model)} for row in test]
    path = ROOT / 'answers.csv'
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(example[0]))
        writer.writeheader()
        writer.writerows(answers)
    check = read_csv('answers.csv')
    assert len(check) == len(test)
    assert [r['string'] for r in check] == [r['string'] for r in test]
    assert all(r['source'] in {'0', '1', '2'} for r in check)
    report = {'rows': len(check), 'columns': list(check[0]),
              'predicted_classes': dict(Counter(r['source'] for r in check)),
              'invariance_checks': len(train) + len(test),
              'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (ROOT / 'submission_check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
