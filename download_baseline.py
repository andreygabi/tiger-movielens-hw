"""Download the original public BERT4Rec checkpoint; verify its SHA256."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = ('https://raw.githubusercontent.com/dslvt/7_recsys_hw/'
       '2a10eb72eecce481e973fd94186468c4e67b41b1/checkpoints/bert4rec.pt')
SHA256 = '242c26347f2866bf28e5fe7374e6c5068e48f68963e3a44cb1e0c26135301e29'


def main():
    path = Path(__file__).resolve().parent / 'checkpoints/bert4rec.pt'
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
        print('BERT4Rec checkpoint verified')
        return
    with urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('Checkpoint SHA256 mismatch')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.download')
    temporary.write_bytes(data)
    temporary.replace(path)
    print('BERT4Rec checkpoint downloaded and verified')


if __name__ == '__main__':
    main()
