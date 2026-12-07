"""Verify the committed numerical records without models or a GPU."""
from collections import Counter
import gzip
import json
from pathlib import Path
import statistics
import hashlib

from .scoring import DEFAULT_PROTOCOL, add_protocol_argument


def verify(root, *, protocol=DEFAULT_PROTOCOL):
    if protocol not in ("A", "B"):
        raise ValueError(f"unknown scoring protocol {protocol!r}")
    root=Path(root)
    if (root/'SHA256.json').exists():
        for name,expected in json.loads((root/'SHA256.json').read_text()).items():
            digest = hashlib.sha256()
            with (root / name).open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f'File hash mismatch: {name}')
    scores=json.loads((root/'scores.json').read_text(encoding='utf-8'))
    conditions=json.loads((root/'conditions.json').read_text(encoding='utf-8'))
    totals={};row_totals=Counter()
    seen_reviews = set()
    with gzip.open(root/'review_counts.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            key = (row['condition'], row['source_index'])
            if key in seen_reviews:
                raise ValueError(f'Duplicate review record: {key}')
            seen_reviews.add(key)
            if not 0 <= row['multiset_tp'] <= min(row['tp'], row['predicted'], row['gold']):
                raise ValueError(f'Invalid multiset counts: {key}')
            row_totals[row['condition']]+=1
            totals.setdefault(row['condition'],Counter()).update({key:row[key] for key in
                ('tp','predicted','gold','multiset_tp','omission','empty_false_positive','empty_gold')})
    if len({r['condition'] for r in scores})!=len(scores) or set(totals)!={r['condition'] for r in scores}:
        raise ValueError('Condition records are duplicated or missing')
    condition_fields = ('scope', 'model', 'source_domain', 'target_domain', 'task',
                        'seed', 'language', 'split', 'arm')
    identities = {row['id']: tuple(row[key] for key in condition_fields) for row in conditions}
    if len(identities) != len(conditions) or identities != {
        row['condition']: tuple(row[key] for key in condition_fields) for row in scores
    }:
        raise ValueError('Condition identities differ')
    for condition in conditions:
        if row_totals[condition['id']]!=condition['rows']:raise ValueError('Condition row count differs')
    calculated = {"A": {}, "B": {}}
    for row in scores:
        counts=totals[row['condition']]
        if any(counts[key]!=row[key] for key in counts):
            raise ValueError(f'Count mismatch in {row["condition"]}')
        denominator=counts['predicted']+counts['gold']
        f1=200*counts['tp']/denominator if denominator else 0
        if abs(f1-row['raw_f1'])>1e-10:
            raise ValueError(f'F1 mismatch in {row["condition"]}')
        multiset=200*counts['multiset_tp']/denominator if denominator else 0
        if abs(multiset-row['multiset_f1'])>1e-10:raise ValueError('Multiset F1 mismatch')
        calculated["A"][row['condition']] = f1
        calculated["B"][row['condition']] = multiset

    comparisons = {}
    for model in ('qwen','mt5'):
        for task in ('tasd','uabsa'):
            comparisons[f'{model}_{task}'] = dict(scope='within', model=model, task=task, split='test', arm='control')
    comparisons['gemma_laptop_uabsa'] = dict(model='gemma', target_domain='laptop', task='uabsa', split='test')
    comparisons['qwen_laptop_uabsa'] = dict(model='qwen', target_domain='laptop', task='uabsa', split='test', arm='control')
    for domain in ('food','phone'):
        for arm in ('control','weighted'):
            comparisons[f'{domain}_{arm}'] = dict(scope='within', model='qwen', task='uabsa',
                                                 target_domain=domain, split='test', arm=arm)
    for arm in ('control','weighted'):
        comparisons[f'cross_domain_{arm}'] = dict(scope='cross', arm=arm)

    means_by_protocol = {
        name: {
            label: statistics.mean(values[row['condition']] for row in scores
                                   if all(row[key] == value for key, value in filters.items()))
            for label, filters in comparisons.items()
        }
        for name, values in calculated.items()
    }
    return {
        'verified_conditions': len(scores),
        'verified_review_records': sum(row_totals.values()),
        'protocol': protocol,
        'means': means_by_protocol[protocol],
        'means_by_protocol': means_by_protocol,
    }


def add_parser(subparsers):
    parser=subparsers.add_parser('verify-recorded',help='verify committed repeated-study counts and scores on CPU')
    parser.add_argument('--results',default='outputs/repeated-study')
    add_protocol_argument(parser)
    parser.set_defaults(func=lambda args:print(json.dumps(verify(args.results, protocol=args.protocol),indent=2)) or 0)
