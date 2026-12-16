import os
import zipfile
import requests
from tqdm import tqdm
from huggingface_hub import snapshot_download

NIH_URLS = {
    "montgomery": "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip",
    "shenzhen": "https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip",
}


def download_file(url, dst, retries=10):
    tmp = dst + ".part"
    for attempt in range(retries):
        pos = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        headers = {"Range": f"bytes={pos}-"} if pos > 0 else {}
        try:
            r = requests.get(url, headers=headers, stream=True, timeout=60)
            r.raise_for_status()
            total = pos + int(r.headers.get("content-length", 0))
            mode = "ab" if pos > 0 and r.status_code == 206 else "wb"
            if mode == "wb":
                pos = 0
            with open(tmp, mode) as f, tqdm(
                total=total, initial=pos, unit="B", unit_scale=True, desc=os.path.basename(dst)
            ) as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            os.replace(tmp, dst)
            return
        except Exception as e:
            print(f"retry {attempt + 1}/{retries} after error: {e}")
    raise RuntimeError(f"failed to download {url}")


def download_montgomery(out_dir="data/cxr"):
    target_dir = os.path.join(out_dir, "montgomery")
    if os.path.exists(target_dir) and len(os.listdir(target_dir)) > 0:
        print("montgomery already exists, skipping")
        return
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, "montgomery.zip")
    download_file(NIH_URLS["montgomery"], zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    os.remove(zip_path)
    print("montgomery done")


def download_shenzhen(out_dir="data/cxr"):
    target_dir = os.path.join(out_dir, "shenzhen")
    cxr_dir = os.path.join(target_dir, "ChinaSet_AllFiles", "CXR_png")
    if os.path.exists(cxr_dir) and len(os.listdir(cxr_dir)) >= 662:
        print("shenzhen already exists, skipping")
        return
    print("downloading shenzhen from HF mirror...")
    snapshot_download(
        repo_id="Famatsu123/montgomery-shenzhen-tuberculosis-cxr",
        repo_type="dataset",
        allow_patterns="ChinaSet_AllFiles/CXR_png/*.png",
        local_dir=target_dir,
    )
    print("shenzhen done")


if __name__ == "__main__":
    download_montgomery()
    download_shenzhen()
