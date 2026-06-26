from pathlib import Path
import importlib
import sys
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pyximport


REPO_ROOT = Path(__file__).resolve().parents[2]
EVOAPPROXLIB_RAW_ROOT = "https://raw.githubusercontent.com/ehw-fit/evoapproxlib/master"
DEFAULT_MULTIPLIER_FOLDER = "multiplers/8x8_signed/pareto_pwr_mae"


def _cython_types_for_multiplier(mult_name: str) -> tuple[str, str]:
    if mult_name.startswith("mul8s_"):
        return "int8_t", "int16_t"
    if mult_name.startswith("mul8u_"):
        return "uint8_t", "uint16_t"

    raise ValueError(f"Cannot infer C types for multiplier: {mult_name}")


def _write_cython_wrapper(mult_name: str, output_dir: Path, c_source_path: Path) -> Path:
    input_type, output_type = _cython_types_for_multiplier(mult_name)
    pyx_path = output_dir / f"{mult_name}.pyx"
    pyxbld_path = output_dir / f"{mult_name}.pyxbld"

    pyx_path.write_text(
        "\n".join(
            [
                "from libc.stdint cimport *",
                "",
                "cdef extern:",
                f"    {output_type} {mult_name}({input_type} A, {input_type} B)",
                "",
                "",
                "cpdef int mul(int a, int b):",
                f"    return {mult_name}(a, b)",
                "",
            ]
        ),
        encoding="utf-8",
    )

    pyxbld_path.write_text(
        "\n".join(
            [
                "def make_ext(modname, pyxfilename):",
                "    from distutils.extension import Extension",
                "    ext = Extension(",
                "        name=modname,",
                f"        sources=[r\"{c_source_path}\", pyxfilename],",
                "    )",
                "    return ext",
                "",
                "",
                "def make_setup_args():",
                "    return dict()",
                "",
            ]
        ),
        encoding="utf-8",
    )

    return pyx_path


def download_evoapprox_multiplier(
    mult_name: str,
    folder: str = DEFAULT_MULTIPLIER_FOLDER,
    output_dir: Path | str = REPO_ROOT,
) -> Path:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    c_url = f"{EVOAPPROXLIB_RAW_ROOT}/{folder}/{mult_name}.c"
    c_source_path = output_dir / f"{mult_name}_impl.c"

    try:
        with urlopen(c_url) as response:
            content = response.read()
    except HTTPError as exc:
        raise FileNotFoundError(f"Could not download EvoApproxLib multiplier from {c_url}") from exc
    except URLError as exc:
        raise ConnectionError(f"Could not connect to EvoApproxLib source: {c_url}") from exc

    if content.startswith(b"404: Not Found"):
        raise FileNotFoundError(f"Could not download EvoApproxLib multiplier from {c_url}")

    c_source_path.write_bytes(content)

    return _write_cython_wrapper(mult_name, output_dir, c_source_path)


def import_evoapprox_multiplier(mult_name: str, module_dir: Path | str = REPO_ROOT):
    module_dir = Path(module_dir).resolve()
    build_dir = module_dir / "_pyxbld"
    pyximport.install(build_dir=str(build_dir))

    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

    importlib.invalidate_caches()
    sys.modules.pop(mult_name, None)

    return importlib.import_module(mult_name)
