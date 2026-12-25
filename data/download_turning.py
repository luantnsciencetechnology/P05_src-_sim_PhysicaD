"""Download helper for the Turning Dataset (Khasawneh, Otto, Yesilli), Mendeley Data DOI 10.17632/hvm4wh3jzx.1 (CC BY 4.0).
No data are shipped with this package.  Usage:  python download_turning.py OUTDIR
The Mendeley file URL must be taken from the dataset page (https://data.mendeley.com/datasets/hvm4wh3jzx/1); it is not
hard-coded because it was not verifiable from the build environment (no access to Mendeley)."""
import sys
import urllib.request

def main():
    if len(sys.argv) < 3:
        print(__doc__); print("usage: python download_turning.py OUTDIR FILE_URL"); return
    out, url = sys.argv[1], sys.argv[2]
    import os
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, os.path.basename(url.split('?')[0]) or "turning_data.zip")
    urllib.request.urlretrieve(url, dst); print("saved", dst)

if __name__ == "__main__":
    main()
