"""The boundaries of buildingkit, checked by an AST scan of src/buildingkit: no other tool (P1), no database or
network (P3), and pvlib only in its gateway (CP8)."""

import ast
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).parents[1] / "src"

ALLOWED_LIBRARIES = ("numpy", "pandas", "pvlib", "buildingkit")
#: Foreign library -> the one module that may import it.
GATEWAYS = {"pvlib": "buildingkit.solar"}
FORBIDDEN = ("tsorb", "tsib", "esmkit", "objecttypegenerator", "grid_fee", "simuflex", "urllib.request", "socket")


def module_name(path: Path) -> str:
    parts = path.relative_to(SOURCE_ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imported_modules(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "buildingkit imports absolutely"
            names.add(node.module or "")
    return names


IMPORTS = {
    module_name(path): imported_modules(path.read_text(encoding="utf-8"))
    for path in sorted((SOURCE_ROOT / "buildingkit").rglob("*.py"))
}


def within(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(f"{prefix}.")


def test_buildingkit_imports_only_the_standard_library_numpy_pandas_and_pvlib():
    foreign = [
        f"{module} imports {name}"
        for module, names in IMPORTS.items()
        for name in sorted(names)
        if name.split(".")[0] not in sys.stdlib_module_names and not any(within(name, a) for a in ALLOWED_LIBRARIES)
    ]
    assert foreign == []


def test_no_other_tool_and_no_network_is_imported():
    found = [
        f"{module} imports {name}"
        for module, names in IMPORTS.items()
        for name in sorted(names)
        if any(within(name, forbidden) for forbidden in FORBIDDEN)
    ]
    assert found == []


def test_each_foreign_library_is_imported_only_in_its_gateway():
    found = [
        f"{module} imports {name}"
        for module, names in IMPORTS.items()
        for name in sorted(names)
        for library, gateway in GATEWAYS.items()
        if within(name, library) and module != gateway
    ]
    assert found == []
    assert all(any(within(name, library) for name in IMPORTS[gateway]) for library, gateway in GATEWAYS.items())


def test_the_scan_sees_every_module():
    assert {"buildingkit", "buildingkit.solar", "buildingkit.thermal", "buildingkit.gains"} <= set(IMPORTS)
