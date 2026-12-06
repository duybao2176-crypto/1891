"""COMP1891 Section C – cleaning and splitting FER2013 (Kaggle mirror msambare/fer2013, Goodfellow et al., 2013).
Usage:  python clean_fer2013.py scan  <FER2013 folder>   -> data/fer2013_scan.csv  (hash + pixel statistics of every image)
        python clean_fer2013.py build <FER2013 folder>   -> cleaned splits, Employees/, reference candidates, logs
Cleaning rules (applied in this order, 'disgust' excluded because the brief has six expressions):
  R1 unreadable file or not 48x48 grayscale
  R2 blank / uniform image (pixel std < 5)              -> no face to analyse
  R3 identical image with conflicting labels            -> all copies removed (label unknowable)
  R4 identical image in both train and test (leakage)   -> test copies removed
  R5 identical duplicate within a split                 -> one copy kept
  R6 near duplicate (same dHash, mean |pixel diff| < 5) -> treated like R3-R5
Splits: CNN train pool 2,000/class (notebook holds out 10% for validation), CNN test 250/class,
        Employees 46 (8/8/8/8/7/7) and test never overlap; 30 reference candidates/class come from train, disjoint from CNN training."""
import sys, csv, hashlib, random, shutil
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

HERE = Path(__file__).parent
SEED = 248                                  # personal seed (student number)
CLASSES = ['Angry', 'Frightful', 'Happy', 'Neutral', 'Sad', 'Surprised']
FOLDER = {'Angry': 'angry', 'Frightful': 'fear', 'Happy': 'happy', 'Neutral': 'neutral', 'Sad': 'sad', 'Surprised': 'surprise'}
N_TRAIN, N_TEST, N_REF = 2000, 250, 30
N_EMP = {'Happy': 8, 'Neutral': 8, 'Sad': 8, 'Surprised': 8, 'Angry': 7, 'Frightful': 7}

def scan(src):
    rows = []
    for split in ['train', 'test']:
        for folder in sorted(p.name for p in (src / split).iterdir()):
            for f in sorted((src / split / folder).glob('*.jpg')):
                try:
                    im = Image.open(f); im.load(); a = np.asarray(im.convert('L'), dtype=np.uint8)
                except Exception:
                    rows.append([split, folder, f.name, 0, '', '', '', '', '', '']); continue
                s = np.asarray(Image.fromarray(a).resize((9, 8), Image.BILINEAR), dtype=np.int16)
                dh = hex(int(''.join('1' if b else '0' for b in (s[:, 1:] > s[:, :-1]).flatten()), 2))
                rows.append([split, folder, f.name, 1, f'{im.size[0]}x{im.size[1]}', im.mode,
                             hashlib.md5(a.tobytes()).hexdigest(), dh, round(float(a.mean()), 2), round(float(a.std()), 2)])
    pd.DataFrame(rows, columns=['split','folder','file','readable','size','mode','md5','dhash','mean','std']).to_csv(HERE / 'fer2013_scan.csv', index=False)

def build(src):
    rng = random.Random(SEED)
    load = lambda r: np.asarray(Image.open(src / r.split / r.folder / r.file).convert('L'), dtype=np.uint8)
    d = pd.read_csv(HERE / 'fer2013_scan.csv', dtype={'dhash': str})
    d = d[d.folder != 'disgust'].copy()
    d['label'] = d.folder.map({v: k for k, v in FOLDER.items()})
    d['reason'] = ''
    def drop(mask, why): d.loc[mask & (d.reason == ''), 'reason'] = why
    drop((d.readable != 1) | (d['size'] != '48x48'), 'R1 unreadable/wrong format')
    drop(d['std'] < 5, 'R2 blank/uniform image')
    # near-duplicate key: dHash groups whose members differ from the group's first image by < 5 grey levels
    d['dupkey'] = d.md5
    for h, g in d[d.reason == ''].groupby('dhash'):
        if g.md5.nunique() < 2: continue
        ims = {r.Index: load(r).astype(np.int16) for r in g.itertuples()}
        first = g.index[0]
        for i in g.index[1:]:
            if np.abs(ims[i] - ims[first]).mean() < 5: d.loc[i, 'dupkey'] = d.loc[first, 'dupkey']
    live = d.reason == ''
    nlab = d[live].groupby('dupkey').label.transform('nunique')
    drop(live & (nlab > 1), 'R3 duplicate with conflicting labels')
    live = d.reason == ''
    nsplit = d[live].groupby('dupkey').split.transform('nunique')
    drop(live & (nsplit > 1) & (d.split == 'test'), 'R4 train-test leakage (test copy)')
    d = d.sort_values(['split', 'folder', 'file'])
    live = d.reason == ''
    first_seen = d[live].duplicated(['dupkey', 'split'], keep='first')
    drop(d.index.isin(first_seen[first_seen].index), 'R5/R6 duplicate within split')
    d['kept'] = d.reason == ''
    d.drop(columns=['dupkey']).to_csv(HERE / 'fer2013_cleaning_index.csv', index=False)
    log = d[~d.kept].groupby(['reason', 'split']).size().unstack(fill_value=0)
    log.to_csv(HERE / 'fer2013_cleaning_log.csv')
    counts = pd.DataFrame({'train_before': d[d.split == 'train'].label.value_counts(), 'train_after': d[(d.split == 'train') & d.kept].label.value_counts(),
                           'test_before': d[d.split == 'test'].label.value_counts(), 'test_after': d[(d.split == 'test') & d.kept].label.value_counts()}).loc[CLASSES]
    counts.to_csv(HERE / 'fer2013_class_counts.csv', index_label='label')

    pool = {(s, c): sorted(d[(d.split == s) & (d.label == c) & d.kept].file) for s in ['train', 'test'] for c in CLASSES}
    for k in pool: rng.shuffle(pool[k])
    # Employees (46) from cleaned test pool
    emp = [(c, pool[('test', c)].pop()) for c in CLASSES for _ in range(N_EMP[c])]; rng.shuffle(emp)
    labels = []
    for i, (c, f) in enumerate(emp, 1):
        name = f'emp{i:02d}.jpg'; shutil.copyfile(src / 'test' / FOLDER[c] / f, HERE / 'Employees' / name); labels.append([name, c, f])
    with open(HERE / 'employee_labels.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['filename', 'actual_label']); w.writerows([l[:2] for l in labels])
    pd.DataFrame(labels, columns=['filename', 'actual_label', 'fer2013_file']).to_csv(HERE / 'employee_source_files.csv', index=False)
    # reference candidates, CNN train, CNN test
    ref = [(c, pool[('train', c)].pop()) for c in CLASSES for _ in range(N_REF)]
    trn = [(c, pool[('train', c)].pop()) for c in CLASSES for _ in range(N_TRAIN)]
    tst = [(c, pool[('test', c)].pop()) for c in CLASSES for _ in range(N_TEST)]
    img = lambda s, c, f: np.asarray(Image.open(src / s / FOLDER[c] / f).convert('L'), dtype=np.uint8)
    arr = lambda items, s: (np.stack([img(s, c, f) for c, f in items]), np.array([CLASSES.index(c) for c, _ in items], dtype=np.int64))
    Xr, yr = arr(ref, 'train'); Xtr, ytr = arr(trn, 'train'); Xte, yte = arr(tst, 'test')
    ex = d[~d.kept].groupby('reason').head(4)
    Xex = np.stack([load(r) for r in ex.itertuples()])
    np.savez_compressed(HERE / 'fer2013_subset.npz', X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte, classes=np.array(CLASSES),
                        ref_X=Xr, ref_y=yr, ref_files=np.array([f for _, f in ref]),
                        ex_X=Xex, ex_reason=ex.reason.to_numpy().astype(str), ex_label=ex.label.to_numpy().astype(str))
    print(log); print(counts); print('train', Xtr.shape, 'test', Xte.shape, 'ref', Xr.shape, 'employees', len(emp))

if __name__ == '__main__':
    {'scan': scan, 'build': build}[sys.argv[1]](Path(sys.argv[2]))
