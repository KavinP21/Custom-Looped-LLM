"""Join committed writing ratings to model identities and per-item results."""
import argparse
import json
from collections import Counter
from pathlib import Path

MODELS = ('local_r8', 'local_r16', 'qwen')
DIMENSIONS = ('adherence', 'voice', 'continuity')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    pending.replace(path)


def unblind(output):
    result = read(output / 'blind_ratings.json')
    ratings = result['ratings']
    key = read(output / 'blind_key.json')
    if set(ratings) != set(key):
        raise ValueError('The ratings must cover the full blind packet')
    by_model = {name: {} for name in MODELS}
    for identifier, labels in key.items():
        if set(ratings[identifier]) != set(labels) or set(labels.values()) != set(MODELS):
            raise ValueError(f'Missing or duplicate blind answers for {identifier}')
        for label, model in labels.items():
            score = ratings[identifier][label]
            if any(type(score[dimension]) is not int or not 1 <= score[dimension] <= 5 for dimension in DIMENSIONS):
                raise ValueError(f'Invalid rubric score for {identifier}/{label}')
            by_model[model][identifier] = {**score, 'sum': sum(score[dimension] for dimension in DIMENSIONS),
                                           'blind_label': label}

    records = {name: read(output / (name + '_scores.json')) for name in MODELS}
    for name in MODELS:
        items = {row['id']: row for row in records[name] if row['suite'] == 'writing'}
        if set(items) != set(by_model[name]):
            raise ValueError(f'Writing score coverage mismatch for {name}')
        for identifier, item in items.items():
            item['writing'] = by_model[name][identifier]
        write(output / (name + '_scores.json'), records[name])

    def compare(candidate, reference):
        outcomes = Counter()
        for identifier, score in by_model[candidate].items():
            delta = score['sum'] - by_model[reference][identifier]['sum']
            outcomes['wins' if delta > 0 else 'losses' if delta < 0 else 'ties'] += 1
        return {label: outcomes[label] for label in ('wins', 'ties', 'losses')}

    summary = read(output / 'summary.json')
    for name in MODELS:
        summary[name]['writing_means'] = {
            dimension: sum(item[dimension] for item in by_model[name].values()) / len(key)
            for dimension in DIMENSIONS
        }
        if name != 'qwen':
            summary[name]['writing_vs_qwen'] = compare(name, 'qwen')
    summary['local_r16']['writing_vs_local_r8'] = compare('local_r16', 'local_r8')
    summary['writing_reviewer'] = result['reviewer']
    write(output / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results')
    unblind(parser.parse_args().output)
