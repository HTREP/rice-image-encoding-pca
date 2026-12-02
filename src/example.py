"""
Example: sample index series -> 16-band images -> PCA (k = 3) -> CNN forward pass.

Run from the repository root:   python src/example.py
"""
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from encoding import INDICES, build_16band
from pca_cnn import BandPCA, CNNModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')


def main():
    points = pd.read_csv(os.path.join(DATA, 'sample_points.csv'))
    ts = pd.read_csv(os.path.join(DATA, 'sample_timeseries.csv'))
    dates = [c for c in ts.columns if c not in ('id', 'index')]
    d0 = datetime.strptime(dates[0], '%Y-%m-%d')
    obs_days = np.array([(datetime.strptime(d, '%Y-%m-%d') - d0).days for d in dates], dtype=np.float64)
    n_days = int(obs_days[-1]) + 1

    raw = {ix: ts[ts['index'] == ix.upper()].set_index('id').loc[points.id, dates].to_numpy(np.float32)
           for ix in INDICES}
    bands, names = build_16band(raw, obs_days, n_days)
    print(f'{len(points)} points | {len(dates)} observations | daily length {n_days} | bands {bands.shape}')

    # check against the 16-band images used in the study (four representative points)
    ref = np.load(os.path.join(DATA, 'sample_bands16.npz'))
    rows = [int(np.flatnonzero(points.id.values == i)[0]) for i in ref['ids']]
    diff = np.abs(bands[rows] - ref['bands']).max()
    print(f'max |difference| from the study images: {diff:.2e}')

    # band-axis PCA, k = 3 (fitted here on the sample points for illustration only)
    pca = BandPCA().fit(bands)
    print('explained variance, PC1-PC3:', np.round(pca.pca_.explained_variance_ratio_[:3], 3))
    x = torch.from_numpy(pca.transform(bands, k=3))

    model = CNNModel(in_channels=3).eval()          # untrained; shows the input and output shapes
    with torch.no_grad():
        logits = model(x)
    print(f'CNN input {tuple(x.shape)} -> output {tuple(logits.shape)} (classes SRC, DRC, HRC, TRC)')


if __name__ == '__main__':
    main()
