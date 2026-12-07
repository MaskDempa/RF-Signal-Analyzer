
import ast
from pathlib import Path

files = [
    "scripts/compare_qam_feature_groups.py",
    "scripts/compare_qam_compact_amplitude_v2.py",
]

for filename in files:
    path = Path(filename)

    print("\n" + "=" * 65)
    print(f"ФАЙЛ: {filename}")
    print("=" * 65)

    tree = ast.parse(path.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            print(
                f"{type(node).__name__}: "
                f"{node.name} (строка {node.lineno})"
            )
