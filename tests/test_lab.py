import json
from inference_lab.backends import MockBackend
from inference_lab.benchmark import percentile, run_workload
from inference_lab.scheduler import BatchScheduler
from inference_lab.cli import main


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([0, 10], 95) == 9.5
    assert percentile([], 50) is None


def test_batching():
    with BatchScheduler(MockBackend(), 4, 100) as scheduler:
        futures = [scheduler.submit(str(i), 4) for i in range(4)]
        assert [f.result(timeout=2).text for f in futures] == ['A']*4
        assert scheduler.batch_sizes == [4]


def test_workload():
    stats, requests = run_workload(MockBackend(), 4, 4, 20, 8, 4, 0)
    assert stats['status'] == 'ok'
    assert stats['successes'] == 8
    assert stats['observed_batch_max'] > 1
    assert stats['tokens_per_second'] > 0
    assert stats['p95_latency_ms'] >= stats['p50_latency_ms']
    assert all(r['ttft_ms'] <= r['latency_ms'] for r in requests)


def test_cli(tmp_path):
    assert main(['--backend','mock','--precision','fp32','--concurrency','2','--batch-size','2','--requests','4','--output',str(tmp_path)]) == 0
    data = json.loads((tmp_path/'results.json').read_text(encoding='utf-8'))
    assert data['experiments'][0]['summary']['synthetic'] is True
    assert data['experiments'][0]['summary']['accuracy_pct'] is None
    assert (tmp_path/'summary.csv').exists()
    assert 'Synthetic smoke-test data' in (tmp_path/'dashboard.html').read_text(encoding='utf-8')
