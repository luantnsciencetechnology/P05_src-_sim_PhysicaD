"""Download helper for the Silverbox benchmark (Wigren & Schoukens, ECC 2013, doi:10.23919/ECC.2013.6669201).
No data are shipped.  Usage: python download_silverbox.py OUTDIR FILE_URL  (take the URL from the benchmark page,
nonlinearbenchmark.org; not hard-coded because the host was unreachable when this package was built)."""
import os
import sys
import urllib.request

def main():
    if len(sys.argv) < 3:
        print(__doc__); return
    out, url = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, os.path.basename(url.split('?')[0]) or "silverbox.zip")
    urllib.request.urlretrieve(url, dst); print("saved", dst)

if __name__ == "__main__":
    main()
