import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
# WFS_CORE: folder holding wfsel/ and experiments/.
# Default: ../../wfsel_core in the working tree, or .. inside the code archive.
_DEF = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "wfsel_core")
if not os.path.isdir(os.path.join(_DEF, "wfsel")):
    _DEF = os.path.dirname(_HERE)
CORE = os.environ.get("WFS_CORE", _DEF)
OUT = os.environ.get("WFS_BASE_OUT", os.path.join(os.path.dirname(_HERE), "results_base"))
for p in (CORE, os.path.join(CORE, "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
