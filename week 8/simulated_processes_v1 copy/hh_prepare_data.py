import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


''' What this code is doing: 

Takes the data and splits it into test and training data 

a "test.csv" and "train.csv"  under the folder hh_prepared data 

Does so for 2 b and 2 t events only 


What does the output look like: 

process      eventnumber   label   weight_nom      b1_px      b1_py      b1_pz      b2_px      b2_py      b2_pz    tau1_px    tau1_py    tau1_pz    tau2_px    tau2_py    tau2_pz
top               213087       0       3.6416    21.4027   -34.6851   -176.105   -38.9136    7.95856   -56.0172   -13.1815     32.135    18.3187    25.1037   -5.52093   -18.6459
top               323780       0       3.6416   -47.5476    -30.008    92.6444   -40.7613    14.0174   -50.2896    28.3028    65.6069    3.11423     -5.261   -19.3453    36.7037
top               369462       0       3.6416   -74.4943   -2.20494    67.9528    -34.447   -47.5069   -85.5244    24.9539   -2.54758   -73.2937    -7.4085    21.7281    3.81453
top               210478       0       3.6416    187.355    15.9873    292.797   -139.055   -22.3394    30.4793   -13.9798    43.4192    7.45693    1.83642   -21.4533    31.0088
higgs             342039       0   0.00324571   -57.2712   -6.19667   -206.579    3.20709   -48.3982    81.4977     59.337    42.2162   -238.483   -17.2503   -21.7986    -31.163
top                88599       0       3.6416   -83.0347    139.825    20.6143    5.09529   -30.3088   -54.3869   -10.7625    70.1468   -31.2068    44.8723   -48.8559    -30.648
higgs             372416       0   0.00324571    33.3831     38.261    92.2519    -20.164   -10.6708   -57.3323   -45.5505   -49.5704   -6.23693    37.9815    25.7038   -24.5124
higgs             213246       0   0.00324571   -49.9116   -8.06688   -48.5155    -7.0787    19.4228    10.3837    14.3714   -64.0735   -9.65994    22.8722    41.2174   -10.5951
HH                722911       1     0.017185   -134.043    60.0236    39.3394   -22.8716    40.1418      89.79    91.7094   -16.5536    114.091    28.9975   -45.9841    7.66259
HH                216377       1     0.017185    87.8498   -106.125   -222.666     17.732    -41.387    2.65802   -42.1292    75.6736    -50.739   -70.7257     7.8045   -12.2935
HH                 16230       1     0.017185    109.885   -65.2834    117.831    27.1367    10.1191      6.404   -73.8289    50.9027    80.6291     6.9018   -22.9711    4.68913
higgs             250329       0   0.00324571    24.3458   -33.7556   -93.9105    2.01862    37.1452    15.0681    8.24867   -30.8893     81.225   -17.9642    16.8802    8.94775
higgs             113451       0   0.00324571   -65.5049    35.1544   -24.0271    42.7491   -11.3381    14.1157    41.5153    36.1558    52.4859   -18.1684   -38.1342    21.4016

Label tells if an event is signal (1) or background (0) 






'''





FILES = {'HH': 'HH-rw.csv', 'top': 'top.csv', 'higgs': 'higgs.csv'}
SEED = 42
TEST_SIZE = 0.20
CHUNK_SIZE = 200_000
OUTPUT = Path('hh_prepared_data')
FEATURES = [f'{jet}_{axis}' for jet in ('b1', 'b2', 'tau1', 'tau2')
            for axis in ('px', 'py', 'pz')]
COLUMNS = ['eventnumber', 'btagged', 'ctagged', 'tautagged',
           'px', 'py', 'pz', 'weight_nom']


def reconstruct(chunk, process):
    # Exclusive truth labels: b takes priority over c, then tau.
    b = chunk.btagged.eq(1)
    c = ~b & chunk.ctagged.eq(1)
    tau = ~b & ~c & chunk.tautagged.eq(1)
    chunk = chunk.assign(is_b=b, is_tau=tau)
    counts = chunk.groupby('eventnumber').agg(
        n=('is_b', 'size'), b=('is_b', 'sum'), tau=('is_tau', 'sum'))
    valid = counts.index[(counts.n == 4) & (counts.b == 2) & (counts.tau == 2)]
    jets = chunk[chunk.eventnumber.isin(valid)].copy()
    if jets.empty:
        return pd.DataFrame(columns=['process', 'eventnumber', 'label', 'weight_nom'] + FEATURES)
    if not np.isfinite(jets[['px', 'py', 'pz', 'weight_nom']].to_numpy()).all():
        raise ValueError(f'{process}: nonfinite momentum or weight')
    if (jets.weight_nom < 0).any():
        raise ValueError(f'{process}: negative weights cannot be sampling probabilities')
    if (jets.groupby('eventnumber').weight_nom.nunique() != 1).any():
        raise ValueError(f'{process}: inconsistent weights within an event')
    jets['pt'] = np.hypot(jets.px, jets.py)
    jets = jets.sort_values(['eventnumber', 'is_b', 'pt'], ascending=[True, False, False], kind='stable')
    # Four rows per event, ordered b1, b2, tau1, tau2.
    first = jets.iloc[::4]
    out = pd.DataFrame(jets[['px', 'py', 'pz']].to_numpy().reshape(-1, 12), columns=FEATURES)
    out.insert(0, 'weight_nom', first.weight_nom.to_numpy())
    out.insert(0, 'label', int(process == 'HH'))
    out.insert(0, 'eventnumber', first.eventnumber.to_numpy())
    out.insert(0, 'process', process)
    return out


def prepare_file(process, filename):
    parts = []
    leftover = None
    previous_id = None
    total = 0
    for chunk in pd.read_csv(filename, usecols=COLUMNS, chunksize=CHUNK_SIZE):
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
        raise ValueError(f'{filename}: no events pass the exact four-jet selection')
    data = pd.concat(nonempty, ignore_index=True)
    print(f'{process}: {len(data):,}/{total:,} selected; weight sum = {data.weight_nom.sum():.6g}')
    return data


def main():
    OUTPUT.mkdir(exist_ok=True)
    data = pd.concat([prepare_file(p, f) for p, f in FILES.items()], ignore_index=True)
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
