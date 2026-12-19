import csv
import json
from pathlib import Path
import stats

stats.bench(Path('.'))
for root in (Path('.'), Path('reverse')):
    rows = {}
    for name in ('stock','fix','both'):
        records = rows[name] = {}
        for line in (root/name/'records.jsonl').read_text().splitlines():
            item = json.loads(line)
            m = item['metadata']
            key = (m['task_id'], m['case_id'], m['seed'])
            assert key not in records and m['init_state_id'] == 0
            records[key] = (int(item['success']), item['steps'])
        summary = json.loads((root/name/'result.json').read_text())
        r = summary['result']
        assert set(records) == stats.keys() and r['episodes'] == len(records)
        assert sum(i for i,j in records.values()) == r['successes']
        assert sum(j for i,j in records.values()) == r['total_steps']
        print(root, name, r['successes'], summary['phase_timings']['evaluation_s'], r['steady_steps_per_s'])
    with (root/'episodes.csv').open() as f:
        expected = list(csv.DictReader(f))
        assert len(expected) == 60
        for row in expected:
            key = (int(row['task']), row['case'], int(row['seed']))
            for name in rows:
                assert rows[name][key] == (int(row[name+'_success']), int(row[name+'_steps']))
    stats.pairs(rows)
