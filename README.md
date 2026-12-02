# Rice cropping intensity from image-encoded Sentinel-2 time series with band-axis PCA

Sample data and code for mapping rice cropping systems in Chainat Province, Thailand, from Sentinel-2
index time series encoded as images.

- Four indices (EVI, NDVI, NDWI, LSWI) are reconstructed to daily series.
- Each series is encoded with four image encodings (CWT, GASF, GADF, MTF), giving a 16-band
  128 × 128 image stack per field.
- The stack is classified with a CNN, either directly (NoPCA) or after band-axis PCA with k = 3 (PCA).
- Classes: single (SRC), double (DRC), five-in-two-years (HRC) and triple (TRC) rice cropping.

This repository holds a small sample (20 reference fields, 5 per class) so that the workflow can be
run and checked. It is not the full dataset.

## Contents

```
data/
  sample_points.csv       20 reference fields: id, class (1-4), class_name, x, y (EPSG:32647),
                          representative (1 = point shown in the figures)
  sample_timeseries.csv   Sentinel-2 EVI, NDVI, NDWI and LSWI at the 20 fields, one row per field
                          and index, 146 dates (5-day steps, 2024-04-01 to 2026-03-27); NaN = masked
  sample_bands16.npz      16-band images used in the study for the four representative fields
                          (bands: 4 x 16 x 128 x 128, band_names, ids, class_name)
src/
  encoding.py             daily reconstruction and CWT, GASF, GADF, MTF encoding
  pca_cnn.py              band-axis PCA and the CNN
  example.py              runs the workflow on the sample data
figures/
  encodings_16band.png    the 16 bands of one representative field per class
  pca_pc3.png             the third principal component (PC3) of the same fields
```

## Usage

```bash
pip install -r requirements.txt
python src/example.py
```

Expected output: the 16-band images of the four representative fields match `sample_bands16.npz`
(maximum absolute difference below 1e-6), followed by the PCA and CNN input and output shapes.

## Figures

16-band image stack (rows: encodings, columns: indices) of one field per class:

![16-band images](figures/encodings_16band.png)

Third principal component (PC3) of the same fields:

![PC3](figures/pca_pc3.png)

## License

Code: MIT License (see `LICENSE`). Data: CC BY 4.0.
