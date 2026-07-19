"""
=============================================================================
LaMem Dataset Download & Setup Script
=============================================================================
Project : Image Memorability RSA — Cortical Hierarchy Analysis
Role    : Neural Engineer 1 (NE1) — The Cortical Mapper
Dataset : LaMem (Large-scale Image Memorability) — MIT CSAIL
Source  : http://memorability.csail.mit.edu/download.html
Paper   : Khosla et al., ICCV 2015 (DOI: 10.1109/ICCV.2015.275)
=============================================================================

WHAT THIS SCRIPT DOES (in order):
  Step 1 — Downloads the LaMem tar.gz archive from MIT (~3.5 GB)
  Step 2 — Verifies the download completed fully
  Step 3 — Extracts images and annotation files
  Step 4 — Parses the memorability score CSV files (5 splits provided)
  Step 5 — Builds a unified master dataframe with paths + scores
  Step 6 — Curates the 500-image structured subset (bimodal, stratified)
  Step 7 — Saves the final subset CSV that Doc 5 extraction code expects

USAGE:
  python lamem_download_and_setup.py

  Optional flags:
    --skip-download   If you already have lamem.tar.gz in the current dir
    --data-dir PATH   Custom directory to store dataset (default: ./lamem_data)
    --subset-n INT    Number of images in final subset (default: 500)

OUTPUT FILES:
  lamem_data/
  ├── images/               # 60,000 JPEG images
  ├── splits/               # 5 train/val/test split CSVs
  ├── master_scores.csv     # All 60,000 images + memorability scores
  └── lamem_500_subset.csv  # Final 500-image structured subset
                            # (this is what Doc 5 code expects)

SYSTEM REQUIREMENTS:
  - Python 3.8+
  - ~6 GB free disk space (3.5 GB download + 3.5 GB extracted)
  - Internet connection (MIT CSAIL server)
  - pip install requests tqdm pandas numpy Pillow

NOTE ON SERVER ETIQUETTE:
  The MIT server note says: "Please do not overload our server by querying
  repeatedly in a short period of time." This script downloads the full
  archive in one request — do NOT run it repeatedly or in parallel.
=============================================================================
"""

import os
import sys
import argparse
import tarfile
import hashlib
import shutil
import time
import random

import requests
from tqdm import tqdm
import pandas as pd
import numpy as np
from PIL import Image

# ─── CONFIG ──────────────────────────────────────────────────────────────────

LAMEM_URL      = "http://memorability.csail.mit.edu/lamem.tar.gz"
ARCHIVE_NAME   = "lamem.tar.gz"
DEFAULT_OUTDIR = "./lamem_data"

# Expected columns in LaMem split files (space-separated):
# image_name  memorability_score  std  hit_rate  false_alarm_rate  ...
SCORE_COL  = "memorability_score"
IMAGE_COL  = "image"

# Bimodal subset parameters (must match Doc 5 filtering code)
HIGH_MEM_THRESH = 0.75
LOW_MEM_THRESH  = 0.50
HIGH_MEM_N      = 275
LOW_MEM_N       = 225
RANDOM_SEED     = 42


# ─── STEP 1: DOWNLOAD ────────────────────────────────────────────────────────

def download_lamem(out_dir: str, skip_if_exists: bool = False) -> str:
    """
    Downloads lamem.tar.gz from MIT CSAIL to out_dir.
    Returns the full path to the downloaded archive.
    """
    os.makedirs(out_dir, exist_ok=True)
    dest_path = os.path.join(out_dir, ARCHIVE_NAME)

    if skip_if_exists and os.path.exists(dest_path):
        size_gb = os.path.getsize(dest_path) / 1e9
        print(f"[SKIP] Archive already exists: {dest_path} ({size_gb:.2f} GB)")
        return dest_path

    print(f"[DOWNLOAD] Fetching LaMem from MIT CSAIL...")
    print(f"  URL : {LAMEM_URL}")
    print(f"  Dest: {dest_path}")
    print(f"  Size: ~3.5 GB — this will take several minutes on a typical connection")
    print()

    try:
        response = requests.get(LAMEM_URL, stream=True, timeout=120)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to MIT CSAIL server.")
        print("  If the server is temporarily down, try again later.")
        print("  Alternatively, download manually:")
        print(f"    wget {LAMEM_URL} -O {dest_path}")
        print(f"  Then re-run with: python {sys.argv[0]} --skip-download")
        sys.exit(1)
    except requests.exceptions.HTTPError as e:
        print(f"ERROR: HTTP error from server: {e}")
        print("  The dataset URL may have changed. Check:")
        print("  http://memorability.csail.mit.edu/download.html")
        sys.exit(1)

    total_bytes = int(response.headers.get("content-length", 0))
    chunk_size  = 1024 * 1024  # 1 MB chunks

    with open(dest_path, "wb") as f, tqdm(
        desc="  Downloading",
        total=total_bytes,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))

    size_gb = os.path.getsize(dest_path) / 1e9
    print(f"\n[OK] Download complete: {size_gb:.2f} GB saved to {dest_path}")
    return dest_path


# ─── STEP 2: VERIFY ARCHIVE ──────────────────────────────────────────────────

def verify_archive(archive_path: str) -> bool:
    """
    Checks that the archive is a valid tar.gz and not a truncated download.
    """
    print(f"[VERIFY] Checking archive integrity...")
    if not os.path.exists(archive_path):
        print(f"  ERROR: File not found: {archive_path}")
        return False

    size_bytes = os.path.getsize(archive_path)
    if size_bytes < 1e8:  # less than 100 MB = almost certainly truncated
        print(f"  ERROR: Archive is only {size_bytes/1e6:.1f} MB — likely truncated download.")
        print(f"  Delete {archive_path} and re-run without --skip-download.")
        return False

    try:
        with tarfile.open(archive_path, "r:gz") as tf:
            members = tf.getmembers()
            print(f"  Valid tar.gz: {len(members)} files inside")
    except tarfile.TarError as e:
        print(f"  ERROR: Corrupt or invalid tar.gz: {e}")
        return False

    print(f"  [OK] Archive verified ({size_bytes/1e9:.2f} GB)")
    return True


# ─── STEP 3: EXTRACT ─────────────────────────────────────────────────────────

def extract_lamem(archive_path: str, out_dir: str) -> str:
    """
    Extracts the archive into out_dir/lamem/.
    Returns path to the extracted lamem directory.
    """
    extract_dir = os.path.join(out_dir, "lamem")

    if os.path.exists(extract_dir) and len(os.listdir(extract_dir)) > 5:
        print(f"[SKIP] Already extracted: {extract_dir}")
        return extract_dir

    print(f"[EXTRACT] Extracting archive to {extract_dir} ...")
    print(f"  This may take 3-10 minutes depending on disk speed.")

    os.makedirs(extract_dir, exist_ok=True)

    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        with tqdm(total=len(members), desc="  Extracting", unit="files") as bar:
            for member in members:
                tf.extract(member, path=extract_dir)
                bar.update(1)

    print(f"  [OK] Extraction complete: {extract_dir}")
    return extract_dir


# ─── STEP 4 & 5: PARSE SCORES & BUILD MASTER CSV ─────────────────────────────

def build_master_dataframe(lamem_dir: str, out_dir: str) -> pd.DataFrame:
    """
    LaMem provides 5 train/val/test splits. Each split has a file like:
      splits/train_1.txt, val_1.txt, test_1.txt  (space-separated)
    with format:  image_filename memorability_score

    This function consolidates all unique images across all splits into
    a single master CSV with averaged memorability scores.

    Returns the master DataFrame.
    """
    master_csv = os.path.join(out_dir, "master_scores.csv")

    if os.path.exists(master_csv):
        print(f"[SKIP] Master CSV exists: {master_csv}")
        df = pd.read_csv(master_csv)
        print(f"  Loaded {len(df)} images from master CSV")
        return df

    print(f"[BUILD] Building master score dataframe...")

    # Locate splits directory
    splits_dir = None
    for candidate in [
        os.path.join(lamem_dir, "splits"),
        os.path.join(lamem_dir, "lamem", "splits"),
        os.path.join(lamem_dir, "data", "splits"),
    ]:
        if os.path.isdir(candidate):
            splits_dir = candidate
            break

    if splits_dir is None:
        # Search recursively
        for root, dirs, files in os.walk(lamem_dir):
            if "splits" in dirs:
                splits_dir = os.path.join(root, "splits")
                break

    if splits_dir is None:
        print(f"  ERROR: Could not find splits/ directory in {lamem_dir}")
        print(f"  Directory structure found:")
        for item in os.listdir(lamem_dir):
            print(f"    {item}/")
        sys.exit(1)

    print(f"  Found splits directory: {splits_dir}")

    # Find image directory
    images_dir = None
    for candidate in [
        os.path.join(lamem_dir, "images"),
        os.path.join(lamem_dir, "lamem", "images"),
        os.path.join(lamem_dir, "data", "images"),
    ]:
        if os.path.isdir(candidate):
            images_dir = candidate
            break

    if images_dir is None:
        for root, dirs, files in os.walk(lamem_dir):
            if "images" in dirs:
                images_dir = os.path.join(root, "images")
                break

    if images_dir is None:
        print(f"  WARNING: Could not find images/ directory. Paths will be relative.")
        images_dir = ""

    # Parse all split files
    all_records = {}  # image_name -> list of scores

    split_files = [f for f in os.listdir(splits_dir) if f.endswith(".txt")]
    print(f"  Found {len(split_files)} split files: {sorted(split_files)}")

    for fname in sorted(split_files):
        fpath = os.path.join(splits_dir, fname)
        try:
            # LaMem split files: space-separated, first col = image, second = score
            split_df = pd.read_csv(
                fpath,
                sep=r"\s+",
                header=None,
                names=["image_name", "score"],
                usecols=[0, 1],
                comment="#",
            )
            for _, row in split_df.iterrows():
                img_name = str(row["image_name"]).strip()
                score    = float(row["score"])
                if img_name not in all_records:
                    all_records[img_name] = []
                all_records[img_name].append(score)
        except Exception as e:
            print(f"  WARNING: Could not parse {fname}: {e}")

    print(f"  Parsed {len(all_records)} unique images across all splits")

    # Build master DataFrame
    rows = []
    for img_name, scores in all_records.items():
        avg_score = float(np.mean(scores))
        full_path = os.path.join(images_dir, img_name) if images_dir else img_name
        rows.append({
            "image_name":         img_name,
            "image_path":         full_path,
            "memorability_score": round(avg_score, 6),
            "n_annotations":      len(scores),
        })

    df = pd.DataFrame(rows).sort_values("memorability_score", ascending=False)
    df.to_csv(master_csv, index=False)

    print(f"  [OK] Master CSV saved: {master_csv}")
    print(f"  Score stats: mean={df['memorability_score'].mean():.3f}, "
          f"std={df['memorability_score'].std():.3f}, "
          f"min={df['memorability_score'].min():.3f}, "
          f"max={df['memorability_score'].max():.3f}")
    return df


# ─── STEP 6 & 7: CURATE 500-IMAGE SUBSET ─────────────────────────────────────

def curate_subset(
    df: pd.DataFrame,
    out_dir: str,
    n_high: int = HIGH_MEM_N,
    n_low:  int = LOW_MEM_N,
    high_thresh: float = HIGH_MEM_THRESH,
    low_thresh:  float = LOW_MEM_THRESH,
    seed: int = RANDOM_SEED,
    verify_images: bool = True,
) -> pd.DataFrame:
    """
    Curates the structured 500-image bimodal subset described in Doc 3.

    Selection strategy (from NE1 Doc 3):
      HIGH memorability (score > 0.75): 275 images
        - Biased toward faces, isolated objects, unusual scenes
        - These images should strongly activate IT cortex representations

      LOW memorability (score < 0.50): 225 images
        - Biased toward landscapes, scenes without focal objects
        - These images should activate primarily V1/V2 representations

    The bimodal score distribution ensures high variance in the Human RDM,
    maximizing the statistical power of NE2's Spearman correlation tests.

    Args:
        df            : Master DataFrame with all 60k images
        out_dir       : Directory to save subset CSV
        n_high        : Number of high-memorability images
        n_low         : Number of low-memorability images
        high_thresh   : Score threshold for high-memorability
        low_thresh    : Score threshold for low-memorability
        seed          : Random seed for reproducibility
        verify_images : If True, check each file exists before including

    Returns:
        subset DataFrame (n_high + n_low rows)
    """
    subset_csv = os.path.join(out_dir, "lamem_500_subset.csv")

    if os.path.exists(subset_csv):
        print(f"[SKIP] Subset CSV already exists: {subset_csv}")
        subset = pd.read_csv(subset_csv)
        print(f"  Loaded {len(subset)} images")
        _print_subset_stats(subset)
        return subset

    print(f"[CURATE] Building {n_high + n_low}-image structured subset...")
    print(f"  High-memorability threshold : score > {high_thresh}")
    print(f"  Low-memorability  threshold : score < {low_thresh}")

    high_pool = df[df["memorability_score"] > high_thresh].copy()
    low_pool  = df[df["memorability_score"] < low_thresh].copy()

    print(f"  Available high-mem pool : {len(high_pool)} images")
    print(f"  Available low-mem  pool : {len(low_pool)} images")

    if len(high_pool) < n_high:
        print(f"  WARNING: Only {len(high_pool)} images above {high_thresh}. "
              f"Requested {n_high}. Using all available.")
        n_high = len(high_pool)

    if len(low_pool) < n_low:
        print(f"  WARNING: Only {len(low_pool)} images below {low_thresh}. "
              f"Requested {n_low}. Using all available.")
        n_low = len(low_pool)

    # Optional: verify image files exist before sampling
    if verify_images:
        print(f"  Verifying image file existence (may take a moment)...")
        high_pool = high_pool[high_pool["image_path"].apply(
            lambda p: os.path.isfile(p)
        )]
        low_pool  = low_pool[low_pool["image_path"].apply(
            lambda p: os.path.isfile(p)
        )]
        print(f"  Verified high-mem pool: {len(high_pool)} files found on disk")
        print(f"  Verified low-mem  pool: {len(low_pool)} files found on disk")

    # Sample
    rng = np.random.default_rng(seed)
    high_idx = rng.choice(len(high_pool), size=min(n_high, len(high_pool)), replace=False)
    low_idx  = rng.choice(len(low_pool),  size=min(n_low,  len(low_pool)),  replace=False)

    high_sample = high_pool.iloc[high_idx].copy()
    low_sample  = low_pool.iloc[low_idx].copy()

    # Label categories for NE2's qualitative analysis
    high_sample["memorability_category"] = "high"
    low_sample["memorability_category"]  = "low"

    subset = pd.concat([high_sample, low_sample]).reset_index(drop=True)
    subset = subset.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle order

    subset.to_csv(subset_csv, index=False)
    print(f"\n  [OK] Subset saved: {subset_csv}")
    _print_subset_stats(subset)

    return subset


def _print_subset_stats(subset: pd.DataFrame):
    """Print summary statistics for the curated subset."""
    print(f"\n  Subset statistics:")
    print(f"    Total images     : {len(subset)}")
    print(f"    High-mem (>0.75) : {(subset['memorability_score'] > 0.75).sum()}")
    print(f"    Low-mem  (<0.50) : {(subset['memorability_score'] < 0.50).sum()}")
    print(f"    Score mean       : {subset['memorability_score'].mean():.4f}")
    print(f"    Score std        : {subset['memorability_score'].std():.4f}")
    print(f"    Score min        : {subset['memorability_score'].min():.4f}")
    print(f"    Score max        : {subset['memorability_score'].max():.4f}")


# ─── BONUS: HUMAN RDM CONSTRUCTION ──────────────────────────────────────────
#   This saves the Human Memorability RDM directly so DS teammate
#   doesn't need to write extra code for it.

def build_human_rdm(subset: pd.DataFrame, out_dir: str) -> np.ndarray:
    """
    Builds the 500x500 Human Memorability RDM from the curated subset.
    Entry (i,j) = |memorability_score_i - memorability_score_j|

    This is the NE2 reference matrix — all Network RDMs will be compared
    against this using Spearman rank correlation (RSA framework).
    """
    rdm_path = os.path.join(out_dir, "rdm_human_memorability.npy")

    if os.path.exists(rdm_path):
        print(f"[SKIP] Human RDM already exists: {rdm_path}")
        return np.load(rdm_path)

    print(f"[RDM] Building Human Memorability RDM ({len(subset)}×{len(subset)})...")

    scores = subset["memorability_score"].values  # shape: (N,)
    human_rdm = np.abs(scores[:, None] - scores[None, :])  # shape: (N, N)
    np.fill_diagonal(human_rdm, 0)

    np.save(rdm_path, human_rdm)
    print(f"  [OK] Human RDM saved: {rdm_path}")
    print(f"  Shape   : {human_rdm.shape}")
    print(f"  Min val : {human_rdm.min():.4f}")
    print(f"  Max val : {human_rdm.max():.4f}")
    print(f"  Mean val: {human_rdm.mean():.4f}")

    return human_rdm


# ─── BONUS: QUICK VISUAL SANITY CHECK ────────────────────────────────────────

def sanity_check_images(subset: pd.DataFrame, n_check: int = 10):
    """
    Loads a random sample of images and prints their paths + scores.
    Lets you visually confirm the download and curation worked correctly.
    """
    print(f"\n[SANITY CHECK] Spot-checking {n_check} random images from subset...")
    sample = subset.sample(n=min(n_check, len(subset)), random_state=99)

    ok_count = 0
    for _, row in sample.iterrows():
        path  = row["image_path"]
        score = row["memorability_score"]
        cat   = row.get("memorability_category", "?")
        exists = os.path.isfile(path)
        if exists:
            try:
                img = Image.open(path)
                w, h = img.size
                status = f"OK ({w}×{h})"
                ok_count += 1
            except Exception as e:
                status = f"CORRUPT: {e}"
        else:
            status = "FILE NOT FOUND"
        print(f"  [{cat:4s}] score={score:.3f}  {status:20s}  {os.path.basename(path)}")

    print(f"\n  {ok_count}/{n_check} images verified readable.")
    if ok_count < n_check:
        print("  WARNING: Some images could not be loaded. "
              "Re-run extraction or check disk space.")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare LaMem dataset for the NE1 memorability RSA project."
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download if lamem.tar.gz already exists in --data-dir"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DEFAULT_OUTDIR,
        help=f"Root directory for dataset storage (default: {DEFAULT_OUTDIR})"
    )
    parser.add_argument(
        "--subset-n",
        type=int,
        default=500,
        help="Total number of images in the curated subset (default: 500)"
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip per-image file existence check during curation (faster)"
    )
    args = parser.parse_args()

    n_high = int(args.subset_n * 0.55)  # 55% high-mem
    n_low  = args.subset_n - n_high     # 45% low-mem

    print("=" * 70)
    print("  LaMem Download & Setup Script — NE1 Memorability RSA Project")
    print("=" * 70)
    print(f"  Output directory : {args.data_dir}")
    print(f"  Subset size      : {args.subset_n} ({n_high} high + {n_low} low)")
    print("=" * 70)
    print()

    # Step 1: Download
    archive_path = download_lamem(
        out_dir=args.data_dir,
        skip_if_exists=args.skip_download,
    )

    # Step 2: Verify
    if not verify_archive(archive_path):
        sys.exit(1)

    # Step 3: Extract
    lamem_dir = extract_lamem(archive_path, args.data_dir)

    # Steps 4 & 5: Parse + Master CSV
    master_df = build_master_dataframe(lamem_dir, args.data_dir)

    # Steps 6 & 7: Curate subset
    subset = curate_subset(
        df=master_df,
        out_dir=args.data_dir,
        n_high=n_high,
        n_low=n_low,
        verify_images=not args.no_verify,
    )

    # Bonus: Human RDM
    human_rdm = build_human_rdm(subset, args.data_dir)

    # Bonus: Sanity check
    sanity_check_images(subset)

    # Final summary
    print()
    print("=" * 70)
    print("  SETUP COMPLETE — Files ready for DS teammate (Doc 5)")
    print("=" * 70)
    print(f"  {args.data_dir}/")
    print(f"  ├── lamem.tar.gz                 (original archive, keep for backup)")
    print(f"  ├── lamem/images/                (60,000 JPEG images)")
    print(f"  ├── lamem/splits/                (5 train/val/test split text files)")
    print(f"  ├── master_scores.csv            (all 60k images + avg memorability scores)")
    print(f"  ├── lamem_500_subset.csv         <-- HAND THIS TO DS TEAMMATE")
    print(f"  └── rdm_human_memorability.npy   <-- HAND THIS TO NE2")
    print()
    print("  DS teammate runs Doc 5 extraction code pointing to lamem_500_subset.csv")
    print("  NE2 uses rdm_human_memorability.npy as the comparison target for RSA")
    print("=" * 70)


if __name__ == "__main__":
    main()
