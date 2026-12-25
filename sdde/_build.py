"""Compile sdde.c on first use (gcc -O3 -march=native) into sdde/_build/. Returns library path or None."""
import os, subprocess, shutil, sys, tempfile

_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(_DIR, "sdde.c")
OUT_DIR = os.path.join(_DIR, "_build")
LIB = os.path.join(OUT_DIR, "libsdde.so")


def build(force=False, verbose=False):
    """Return path to the shared library, compiling if needed; None if no compiler is available."""
    if not force and os.path.exists(LIB) and os.path.getmtime(LIB) >= os.path.getmtime(SRC):
        return LIB
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if cc is None:
        return None
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = tempfile.mktemp(suffix=".so", dir=OUT_DIR)
    for flags in (["-O3", "-march=native", "-ffp-contract=off"], ["-O3", "-ffp-contract=off"]):
        cmd = [cc, *flags, "-shared", "-fPIC", "-o", tmp, SRC, "-lm"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(tmp, LIB)
            return LIB
        if verbose:
            print(r.stderr, file=sys.stderr)
    return None


if __name__ == "__main__":
    print(build(force=True, verbose=True))
