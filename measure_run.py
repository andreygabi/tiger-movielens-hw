"""Run the original CLI and record fit/evaluation wall times separately."""
import json
from pathlib import Path
import sys
import time

import run
from submission import TIGER


if __name__ == '__main__':
    timings = {'command': 'python measure_run.py ' + ' '.join(sys.argv[1:])}
    original_fit = TIGER.fit
    original_evaluate = run.evaluate

    def fit(self, *args, **kwargs):
        self.verbose = True
        start = time.perf_counter()
        result = original_fit(self, *args, **kwargs)
        timings['training_seconds'] = time.perf_counter() - start
        timings['tokenizer'] = self.tokenizer_stats
        timings['training_history'] = self.training_history
        return result

    def evaluate(*args, **kwargs):
        start = time.perf_counter()
        result = original_evaluate(*args, **kwargs)
        timings['evaluation_seconds'] = time.perf_counter() - start
        timings['metrics'] = result
        return result

    TIGER.fit = fit
    run.evaluate = evaluate
    model = sys.argv[sys.argv.index('--model') + 1] if '--model' in sys.argv else 'baseline'
    split = sys.argv[sys.argv.index('--split') + 1] if '--split' in sys.argv else 'val'
    run.main()
    path = Path('results') / f'{model}_{split}_timings.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(timings, indent=2, allow_nan=False) + '\n')
