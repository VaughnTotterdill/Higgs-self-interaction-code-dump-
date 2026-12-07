import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


FILES = {'HH': 'HH-rw.csv', 'HH-kl5': 'HH-kl5.csv',
         'top': 'top.csv', 'higgs': 'higgs.csv', 'ZH': 'ZH.csv', 'DYbb': 'DYbb.csv'}
SIGNALS = {'HH', 'HH-kl5'}
ROOT = Path(__file__).resolve().parent
SEED = 42
TEST_SIZE = 0.20
CHUNK_SIZE = 200_000
OUTPUT = ROOT / 'hh_prepared_data'
FEATURES = [f'{jet}_{axis}' for jet in ('b1', 'b2', 'tau1', 'tau2')
            for axis in ('px', 'py', 'pz')]
COLUMNS = ['eventnumber', 'btagged', 'ctagged', 'tautagged',
           'px', 'py', 'pz', 'weight_nom']


def reconstruct(chunk, process):
    # Retain original exclusive tag priority: b, then c, then tau.
    b = chunk.btagged.eq(1)
    c = ~b & chunk.ctagged.eq(1)
    tau = ~b & ~c & chunk.tautagged.eq(1)
    chunk = chunk.assign(is_b=b, is_tau=tau)
    counts = chunk.groupby('eventnumber').agg(
        n=('is_b', 'size'), b=('is_b', 'sum'), tau=('is_tau', 'sum'))
    valid = counts.index[(counts.b >= 2) & (counts.tau >= 2)]
    jets = chunk[chunk.eventnumber.isin(valid)].copy()
    if jets.empty:
        return pd.DataFrame(columns=['process', 'eventnumber', 'label', 'weight_nom'] + FEATURES)
    if not np.isfinite(jets[['px', 'py', 'pz', 'weight_nom']].to_numpy()).all():
        raise ValueError(f'{process}: nonfinite momentum or weight')
    if (jets.weight_nom < 0).any():
        raise ValueError(f'{process}: negative weights cannot be sampling probabilities')
    if (jets.groupby('eventnumber').weight_nom.nunique() != 1).any():
        raise ValueError(f'{process}: inconsistent weights within an event')
    extra = [c for c in jets.columns if c.startswith('weight_') and c != 'weight_nom']
    for col in extra:
        if not np.isfinite(jets[col]).all() or (jets.groupby('eventnumber')[col].nunique() != 1).any():
            raise ValueError(f'{process}: invalid or inconsistent {col}')
    jets = jets[jets.is_b | jets.is_tau].copy()
    jets['pt'] = np.hypot(jets.px, jets.py)
    jets = jets.sort_values(['eventnumber', 'is_b', 'pt'], ascending=[True, False, False], kind='stable')
    jets = jets.groupby(['eventnumber', 'is_b'], sort=False).head(2)
    # Four rows per event, ordered b1, b2, tau1, tau2.
    first = jets.iloc[::4]
    out = pd.DataFrame(jets[['px', 'py', 'pz']].to_numpy().reshape(-1, 12), columns=FEATURES)
    out.insert(0, 'weight_nom', first.weight_nom.to_numpy())
    for col in extra:
        out[col] = first[col].to_numpy()
    out.insert(0, 'label', int(process in SIGNALS))
    out.insert(0, 'eventnumber', first.eventnumber.to_numpy())
    out.insert(0, 'process', process)
    return out


def prepare_file(process, filename):
    parts = []
    leftover = None
    previous_id = None
    total = 0
    columns = pd.read_csv(filename, nrows=0).columns
    usecols = COLUMNS + [c for c in columns if c.startswith('weight_') and c not in COLUMNS]
    for chunk in pd.read_csv(filename, usecols=usecols, chunksize=CHUNK_SIZE):
        if chunk.eventnumber.isna().any() or not chunk.eventnumber.is_monotonic_increasing:
            raise ValueError(f'{filename}: event numbers must be sorted and nonmissing')
        if previous_id is not None and chunk.eventnumber.iloc[0] < previous_id:
            raise ValueError(f'{filename}: event numbers must be sorted across chunks')
        previous_id = chunk.eventnumber.iloc[-1]
        if leftover is not None:
            chunk = pd.concat([leftover, chunk], ignore_index=True)
        last = chunk.eventnumber.iloc[-1]
        complete = chunk[chunk.eventnumber != last]
        leftover = chunk[chunk.eventnumber == last].copy()
        total += complete.eventnumber.nunique()
        parts.append(reconstruct(complete, process))
    if leftover is not None:
        total += 1
        parts.append(reconstruct(leftover, process))
    nonempty = [p for p in parts if not p.empty]
    if not nonempty:
        raise ValueError(f'{filename}: no events pass the 2b + 2tau selection')
    data = pd.concat(nonempty, ignore_index=True)
    print(f'{process}: {len(data):,}/{total:,} selected; weight sum = {data.weight_nom.sum():.6g}')
    return data


def main():
    OUTPUT.mkdir(exist_ok=True)
    data = pd.concat([prepare_file(p, ROOT / f) for p, f in FILES.items()], ignore_index=True)
    # Split by process to preserve the background composition in both sets.
    train, test = train_test_split(data, test_size=TEST_SIZE, random_state=SEED,
                                   stratify=data['process'])
    for name, frame in [('train', train), ('test', test)]:
        frame = frame.sample(frac=1, random_state=SEED).reset_index(drop=True)
        frame.to_csv(OUTPUT / f'{name}.csv', index=False)
        print(f'\n{name}: {len(frame):,} events')
        print(frame.groupby('process').weight_nom.agg(['size', 'sum']))
    print(f'\nSaved {OUTPUT / "train.csv"} and {OUTPUT / "test.csv"}')


if __name__ == '__main__':
    main()
