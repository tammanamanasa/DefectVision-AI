"""Print the real Anomalib API installed in this environment (read-only)."""
import inspect
from pathlib import Path

import anomalib
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore

lines = [f"anomalib version: {anomalib.__version__}", ""]


def add(title, fn):
    lines.append(f"== {title} ==")
    try:
        lines.append(str(fn()))
    except Exception as exc:  # report, don't crash
        lines.append(f"(not available: {type(exc).__name__}: {exc})")
    lines.append("")


add("Patchcore.__init__ signature", lambda: inspect.signature(Patchcore.__init__))
add("MVTecAD.__init__ signature", lambda: inspect.signature(MVTecAD.__init__))
add("Engine.__init__ signature", lambda: inspect.signature(Engine.__init__))
add("Engine public methods", lambda: [m for m in dir(Engine) if not m.startswith("_")])
add("Patchcore.configure_pre_processor", lambda: inspect.getsource(Patchcore.configure_pre_processor))
add("Engine.fit signature", lambda: inspect.signature(Engine.fit))
add("Engine.test signature", lambda: inspect.signature(Engine.test))
add("Engine.predict signature", lambda: inspect.signature(Engine.predict))

out = Path(__file__).resolve().parents[1] / "logs" / "anomalib_api.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"Saved to: {out}")