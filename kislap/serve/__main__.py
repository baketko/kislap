"""``python -m kislap.serve`` — the same entry point as ``buntuan-serve``.

Kept separate from ``server.py`` so ``-m kislap.serve`` does not re-execute a
module the package already imported (which runpy warns about).
"""
from .server import main

raise SystemExit(main())
