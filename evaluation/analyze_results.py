"""Summarize a saved evaluation run; citations still require manual review."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

LABELS = {"Supported": "SUPPORTED", "Refuted": "REFUTED", "Insufficient evidence": "INSUFFICIENT"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        print('No results.')
        return
    confusion = Counter()
    sources = Counter()
    for row in rows:
        actual = LABELS.get(row.get('overall'), 'ERROR_OR_MIXED')
        confusion[(row['expected'], actual)] += 1
        for claim in row.get('claims', []):
            web = claim.get('web', {})
            for source in web.get('sources', []) + web.get('candidates', []):
                sources[source.get('retrieval_status', 'unknown')] += 1
        if actual != row['expected']:
            print(f"REVIEW {row['id']}: expected={row['expected']} actual={actual}")
    print(f"Cases: {len(rows)}; matching labels: {sum(n for (e, a), n in confusion.items() if e == a)}")
    print('Expected -> actual:', dict(confusion))
    print('Source retrieval statuses (includes unassessed candidates):', dict(sources))
    print('Mean seconds:', round(statistics.mean(row['seconds'] for row in rows), 2))
    print('Reminder: matching verdicts and cited links do not establish evidence quality; manually inspect passages.')


if __name__ == '__main__':
    main()
