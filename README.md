# TIGER на MovieLens 100K

Автор: Габидулин Андрей.

Собственные RQ-VAE, Transformer encoder-decoder и поиск по каталогу. Данные и веса BERT4Rec скачиваются отдельно; TIGER обучается с нуля на переданных в `fit` данных.

Стартер: https://github.com/dslvt/7_recsys_hw/tree/2a10eb72eecce481e973fd94186468c4e67b41b1

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_baseline.py
python prepare.py
python -m pytest -q
OMP_NUM_THREADS=2 python run.py --model baseline --split val
OMP_NUM_THREADS=2 python run.py --model bert4rec --split val
OMP_NUM_THREADS=2 python experiment.py --epochs 8 --seed 42
OMP_NUM_THREADS=2 python experiment.py --split test
OMP_NUM_THREADS=2 python measure_run.py --model bert4rec --split test
OMP_NUM_THREADS=2 python experiment.py --inspect-query
```

`experiment.py` обучает TIGER один раз, сравнивает лучи 10 и 30 на validation и выбирает ширину по NDCG@10. Значение по умолчанию в сдаваемом `submission.py` соответствует выбранному варианту. `measure_run.py` вызывает неизменённый runner и сохраняет времена обучения и оценки отдельно.

`fit` использует все непустые префиксы train, ограничивая контекст последними 20 фильмами. Каталог целиком доступен при обучении токенизатора. Фильмы из истории не исключаются из кандидатов. Полные вероятности позиции вычисляются до ограничения луча каталогом.

Результаты, параметры и разбор запроса: [REPORT.md](REPORT.md). Исходные JSON: [results](results/).

Для сдачи достаточно `submission.py` и `REPORT.md`: `submission.py` импортирует только стандартную библиотеку и PyTorch. Остальные файлы нужны для воспроизведения экспериментов. Файлы MovieLens, окружение и веса в репозитории отсутствуют.
