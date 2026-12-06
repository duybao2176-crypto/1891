# COMP1891 Applications in AI and Data Science – Coursework

- `COMP1891_Coursework.ipynb` – single notebook: A1–A3, B1–B4, C0 (FER2013 cleaning/splits), C2, C2b (CNN training), C2c.
- `data/` – Property.csv, Employees/ (46 images), Expressions/ (reference images), FER2013 cleaning logs and `clean_fer2013.py` (seed 248).
- `outputs/` – all figures, result tables and the trained CNN (`expression_cnn_6classes.keras`).

Note: `data/fer2013_subset.npz` (30 MB) exceeds GitHub's web-upload limit. It is included in the Moodle submission zip and can be rebuilt with `python data/clean_fer2013.py scan` then `build` from the public FER2013 dataset.

Setup: `pip install -r requirements.txt`, then Run All.
