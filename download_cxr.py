import os
import zipfile
import requests
from tqdm import tqdm

URLS = {
    "montgomery": "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip",
    "shenzhen": "https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip",
}


def download_file(url, dst):
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    tmp = dst + ".part"
    with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=os.path.basename(dst)) as pbar:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))
    os.replace(tmp, dst)


def download_and_extract(name, url, out_dir="data/cxr"):
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, f"{name}.zip")
    target_dir = os.path.join(out_dir, name)

    if os.path.exists(target_dir) and len(os.listdir(target_dir)) > 0:
        print(f"{name} already exists, skipping")
        return

    if not os.path.exists(zip_path) or os.path.getsize(zip_path) == 0:
        download_file(url, zip_path)

    print(f"extracting {name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    os.remove(zip_path)
    print(f"{name} done")


if __name__ == "__main__":
    for name, url in URLS.items():
        download_and_extract(name, url)
