"""Verify the merged competition controller tree without a GPU or Docker."""
from pathlib import Path
import hashlib
import ast

root = Path(__file__).resolve().parents[1]
expected = {}
for row in (root / "build/controller.sha256").read_text().splitlines():
    digest, filename = row.split("  ", 1)
    expected[filename] = digest
actual = {}
for name in ("runtime", "rc10"):
    base = root / name
    for f in base.rglob("*"):
        if f.is_symlink():
            raise SystemExit(f"Unexpected symlink {f}")
        if not f.is_file() or "__pycache__" in f.parts or f.name.startswith(("._", ".DS_Store")):
            continue
        data = f.read_bytes()
        if f.suffix == ".py":
            ast.parse(data, filename=str(f))
        actual[f.relative_to(base).as_posix()] = hashlib.sha256(data).hexdigest()
bad = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
if bad or len(actual) != 602:
    raise SystemExit(f"Controller verification failed {bad}")
print(f"Verified {len(actual)} files against the merged RC10 controller tree.")
