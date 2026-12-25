"""Download helper for the UPNA energy-harvester dataset (Plaza et al., Mendeley Data DOI 10.17632/y4cmrsdv9f.3, CC BY 4.0).
No data are shipped.  Usage: python download_upna_harvester.py OUTDIR FILE_URL (URL from the dataset page)."""
import os
import sys
import urllib.request

def main():
    if len(sys.argv) < 3:
        print(__doc__); return
    out, url = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, os.path.basename(url.split('?')[0]) or "upna.zip")
    urllib.request.urlretrieve(url, dst); print("saved", dst)

if __name__ == "__main__":
    main()
