# Data

The clinical dataset is not part of this repository and must never be committed.
`.gitignore` excludes everything in this folder except this file.

Place the standardized dataset here as `data/standartize_veri.xlsx`, or pass any
path with `--data`. A `.csv` with the same columns also works.

## Expected columns

18 features and one target.

| Column | Type | Description |
|---|---|---|
| `TÜMÖR` | binary (0/1) | Target: synchronous colorectal cancer |
| `YAŞ` | continuous (z-score) | Age at presentation |
| `CİNSİYET` | binary (0/1) | Sex |
| `TANI_1` … `TANI_4` | one-hot (0/1) | Primary diagnosis |
| `LOKALİZASYON_1` … `LOKALİZASYON_3` | one-hot (0/1) | Anatomical location |
| `TEDAVİ_1` … `TEDAVİ_4` | one-hot (0/1) | Treatment |
| `BATIN BT BULGUSU_1` … `BATIN BT BULGUSU_5` | binary (0/1) each | Abdominal CT finding indicators |

## Synthetic data

To check that the pipeline runs without the real data:

```bash
python scripts/make_synthetic_data.py --out data/synthetic.csv
bash scripts/run_all.sh --data data/synthetic.csv
```

The synthetic file is random and says nothing about the real cohort.
