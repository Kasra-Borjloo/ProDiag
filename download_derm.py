import os
import zipfile
from huggingface_hub import hf_hub_download


def download_ham10000(out_dir="data/derm/ham10000"):
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, "train.parquet")
    if os.path.exists(dst):
        print("ham10000 already exists, skipping")
        return
    print("downloading HAM10000...")
    p = hf_hub_download(
        repo_id="Nagabu/HAM10000",
        repo_type="dataset",
        filename="data/train-00000-of-00001.parquet",
        local_dir=out_dir,
    )
    os.replace(p, dst)
    print("ham10000 done")


def download_pad_ufes(out_dir="data/derm/pad_ufes_20"):
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "extracted.ok")):
        print("pad_ufes_20 already exists, skipping")
        return
    print("downloading PAD-UFES-20 (512px)...")
    z = hf_hub_download(
        repo_id="cristianolivera1/pad-ufes-20-processed",
        repo_type="dataset",
        filename="pad_ufes20_512.zip",
        local_dir=out_dir,
    )
    print("extracting PAD-UFES-20...")
    with zipfile.ZipFile(z, "r") as zf:
        zf.extractall(out_dir)
    os.remove(z)
    open(os.path.join(out_dir, "extracted.ok"), "w").close()
    print("pad_ufes_20 done")


if __name__ == "__main__":
    download_ham10000()
    download_pad_ufes()
