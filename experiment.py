"""Run validation comparisons, preserving raw metrics and timings."""
import argparse
import json
from pathlib import Path
import platform
import time

import torch

from run import Popularity, evaluate, load_data
from seq_baselines import load_baseline
from submission import TIGER


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def timed_evaluation(model, examples, catalog):
    started = time.perf_counter()
    scores = evaluate(model, examples, catalog)
    return {'metrics': scores, 'evaluation_seconds': time.perf_counter() - started}


def validation(epochs, seed):
    torch.set_num_threads(2)
    catalog, histories, splits = load_data(Path('data'), ('val',))
    result = {'python': platform.python_version(), 'torch': torch.__version__,
              'device': 'cpu', 'threads': 2, 'seed': seed, 'epochs': epochs}
    popular = Popularity().fit(catalog, histories)
    result['popularity_val'] = timed_evaluation(popular, splits['val'], catalog)
    bert = load_baseline('bert4rec', Path('checkpoints'), catalog)
    result['bert4rec_val'] = timed_evaluation(bert, splits['val'], catalog)
    write(Path('results/validation.json'), result)
    model = TIGER(seed)
    model.verbose = True
    started = time.perf_counter()
    model.fit(catalog, histories, epochs=epochs)
    result['train_seconds'] = time.perf_counter() - started
    result['tokenizer'] = model.tokenizer_stats
    result['training_examples'] = model.num_training_examples
    result['training_history'] = model.training_history
    result['config'] = {key: getattr(model, key) for key in ['levels', 'entries', 'latent_dim',
                        'hidden', 'max_history', 'batch_size', 'learning_rate',
                        'rq_epochs', 'ae_epochs', 'threads']}
    Path('.runtime').mkdir(exist_ok=True)
    torch.save(model, '.runtime/fitted_tiger.pt')
    for width in [10, 30]:
        model.beam_size = width
        result[f'tiger_beam_{width}_val'] = timed_evaluation(model, splits['val'], catalog)
        write(Path('results/validation.json'), result)
        print(json.dumps({f'beam_{width}': result[f'tiger_beam_{width}_val']}, indent=2), flush=True)
    selected = max([10, 30], key=lambda width: (result[f'tiger_beam_{width}_val']['metrics']['NDCG@10'], -width))
    result['selected_beam'] = selected
    result['selection_metric'] = 'NDCG@10'
    write(Path('results/validation.json'), result)
    print('Selected beam:', selected, flush=True)


def inspect_query():
    validation_result = json.loads(Path('results/validation.json').read_text())
    model = torch.load('.runtime/fitted_tiger.pt', weights_only=False, map_location='cpu')
    model.beam_size = validation_result['selected_beam']
    torch.set_num_threads(2)
    catalog, _, splits = load_data(Path('data'), ('test',))
    bert = load_baseline('bert4rec', Path('checkpoints'), catalog)
    candidates = []
    for index, (history, target) in enumerate(splits['test']):
        tiger_ranking = model.recommend(history, 10)
        bert_ranking = bert.recommend(history, 10)
        tiger_rank = tiger_ranking.index(target) + 1 if target in tiger_ranking else None
        bert_rank = bert_ranking.index(target) + 1 if target in bert_ranking else None
        row = {'query_index': index, 'last_history_items': history[-10:],
               'target': target, 'tiger_rank': tiger_rank, 'bert4rec_rank': bert_rank,
               'tiger_recommendations': tiger_ranking, 'bert4rec_recommendations': bert_ranking,
               'trace': model.trace(history, target)}
        candidates.append(row)
        if tiger_rank is None and bert_rank is not None and not all(row['trace']['prefix_in_beam']):
            write(Path('results/query.json'), row)
            break
    else:
        write(Path('results/query.json'), candidates[0])


def test_selected():
    selected = json.loads(Path('results/validation.json').read_text())
    model = torch.load('.runtime/fitted_tiger.pt', weights_only=False, map_location='cpu')
    model.beam_size = selected['selected_beam']
    torch.set_num_threads(2)
    catalog, _, splits = load_data(Path('data'), ('test',))
    result = timed_evaluation(model, splits['test'], catalog)
    result.update(seed=selected['seed'], epochs=selected['epochs'],
                  beam_size=selected['selected_beam'],
                  training_seconds=selected['train_seconds'],
                  weights='own model trained on train and selected on validation')
    write(Path('results/tiger_test.json'), result)
    print(json.dumps({'test': result['metrics']}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--inspect-query', action='store_true')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    args = parser.parse_args()
    if args.inspect_query:
        inspect_query()
    elif args.split == 'test':
        test_selected()
    else:
        validation(args.epochs, args.seed)
