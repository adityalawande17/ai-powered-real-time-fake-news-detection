"""Run the development checklist against the configured live APIs (incurs charges)."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main


async def run(limit):
    cases = json.loads((ROOT / 'evaluation' / 'claim_cases.json').read_text(encoding='utf-8'))[:limit]
    output = ROOT / 'tmp' / 'evaluation_results.jsonl'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as stream:
        for case in cases:
            start = time.monotonic()
            try:
                result = await main.verify(main.VerifyIn(text=case['claim']))
                record = {'id': case['id'], 'expected': case['expected'], 'overall': result['verdict'],
                          'run_at_utc': datetime.now(timezone.utc).isoformat(),
                          'model': main.MODEL, 'claims': result['claims'],
                          'seconds': round(time.monotonic() - start, 2)}
                print(f"{case['id']}: {result['verdict']} ({record['seconds']}s)", flush=True)
            except Exception as exc:
                record = {'id': case['id'], 'expected': case['expected'],
                          'error': type(exc).__name__, 'seconds': round(time.monotonic() - start, 2)}
                print(f"{case['id']}: request failed ({record['error']})", flush=True)
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
    print(f'Results saved locally to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=8, choices=range(1, 9))
    asyncio.run(run(parser.parse_args().limit))
