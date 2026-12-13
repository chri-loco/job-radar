"""Repository-wide conventions that ruff cannot enforce on its own."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ("app", "scripts")

# Layer -> app packages it must not import (see CLAUDE.md, "Layers").
FORBIDDEN = {
    "domain": {"app.api", "app.services", "app.infra", "app.config", "app.main", "app.dev"},
    "services": {"app.api", "app.infra", "app.config", "app.main", "app.dev"},
    "infra": {"app.api", "app.services", "app.main", "app.dev"},
    "api": {"app.infra", "app.main", "app.dev"},
}
# Third-party packages the pure domain may import.
DOMAIN_THIRD_PARTY = {"pydantic", "typing_extensions"}


def _modules(*dirs: str) -> list[Path]:
    return sorted(p for d in dirs for p in (ROOT / d).rglob("*.py") if p.name != "__init__.py")


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_every_function_and_class_has_a_docstring_right_after_def():
    # ruff D only checks public names; this covers private and nested ones too.
    missing = []
    for path in _modules(*SOURCE_DIRS):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            is_def = isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            if is_def and ast.get_docstring(node) is None:
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name}")
    assert not missing, "Missing docstring right after the definition:\n" + "\n".join(missing)


def test_every_module_is_documented_in_docs():
    docs = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs").rglob("*.md"))
    undocumented = [
        rel for p in _modules(*SOURCE_DIRS) if (rel := p.relative_to(ROOT).as_posix()) not in docs
    ]
    assert not undocumented, "Modules not referenced in docs/*.md:\n" + "\n".join(undocumented)


def test_every_module_has_a_mirrored_test_file():
    missing = []
    for path in _modules(*SOURCE_DIRS):
        rel = path.relative_to(ROOT)
        parts = rel.parts[1:] if rel.parts[0] == "app" else rel.parts
        test = ROOT / "tests" / Path(*parts[:-1]) / f"test_{rel.name}"
        if not test.exists():
            missing.append(f"{rel.as_posix()} -> {test.relative_to(ROOT).as_posix()}")
    assert not missing, "Modules without a mirrored test file:\n" + "\n".join(missing)


def test_layers_only_import_what_they_may():
    violations = []
    for layer, forbidden in FORBIDDEN.items():
        for path in _modules(f"app/{layer}"):
            for name in _imports(path):
                if any(name == f or name.startswith(f + ".") for f in forbidden):
                    violations.append(f"{path.relative_to(ROOT).as_posix()} imports {name}")
    assert not violations, "Layer rule broken:\n" + "\n".join(violations)


def test_domain_imports_only_stdlib_and_pydantic():
    violations = []
    for path in _modules("app/domain"):
        for name in _imports(path):
            top = name.split(".")[0]
            allowed = top in sys.stdlib_module_names or top in DOMAIN_THIRD_PARTY or top == "app"
            if not allowed:
                violations.append(f"{path.relative_to(ROOT).as_posix()} imports {name}")
    assert not violations, "domain/ must stay pure:\n" + "\n".join(violations)
