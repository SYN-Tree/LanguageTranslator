from datasets import load_dataset
import pandas as pd
from src.config import DATASET_NAME, LOCAL_DATA_DIR, SAMPLE_SIZE, RANDOM_STATE
from src.utils import ensure_dirs, save_df

def main():
    ensure_dirs()
    print(f"📥 Downloading {DATASET_NAME} ...")
    ds = load_dataset(DATASET_NAME)
    df = pd.DataFrame(ds["train"])

    # standardize columns
    renames = {}
    if "en" in df.columns and "ar" in df.columns:
        renames = {"en": "english", "ar": "arabic"}
    elif "english" in df.columns and "arabic" in df.columns:
        renames = {}
    else:
        possible_en = [c for c in df.columns if "en" in c.lower()]
        possible_ar = [c for c in df.columns if "ar" in c.lower()]
        if possible_en and possible_ar:
            renames = {possible_en[0]: "english", possible_ar[0]: "arabic"}
    if renames:
        df = df.rename(columns=renames)

    df = df.dropna(subset=["english", "arabic"]).reset_index(drop=True)
    df = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=RANDOM_STATE)
    out_path = f"{LOCAL_DATA_DIR}/english_arabic_{len(df)}.csv"
    save_df(df, out_path)
    print(f"✅ Saved dataset → {out_path}")

if __name__ == "__main__":
    main()
