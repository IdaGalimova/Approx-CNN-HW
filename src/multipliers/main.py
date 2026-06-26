from pathlib import Path
from typing import Any

try:
    from .evoapproxlib import download_evoapprox_multiplier, import_evoapprox_multiplier
    from .lut import generate_lut_header
except ImportError:
    from evoapproxlib import download_evoapprox_multiplier, import_evoapprox_multiplier
    from lut import generate_lut_header


def prepare_evoapprox_multiplier(
    mult_name: str,
    nbits: int = 8,
    output_dir: Path | str = Path("outputs") / "evoapproxlib",
    lut_output_dir: Path | str = Path("outputs") / "luts",
    folder: str | None = None,
    use_signed_conversion: bool | None = None,
    smoke_test_inputs: tuple[int, int] = (7, 9),
    verbose: bool = True,
) -> dict[str, Any]:
    if use_signed_conversion is None:
        use_signed_conversion = mult_name.startswith("mul8u_")

    if verbose:
        print(f"Preparing EvoApproxLib multiplier: {mult_name}")

    downloaded_path = download_evoapprox_multiplier(
        mult_name=mult_name,
        output_dir=output_dir,
        **({"folder": folder} if folder is not None else {}),
    )
    if verbose:
        print(f"Downloaded source and wrapper: {downloaded_path.parent}")

    axx_mult = import_evoapprox_multiplier(mult_name, module_dir=output_dir)
    if verbose:
        print("Imported multiplier module")

    a, b = smoke_test_inputs
    smoke_test_result = axx_mult.mul(a, b)
    if verbose:
        print(f"Smoke test: {mult_name}({a}, {b}) = {smoke_test_result} "
              f"(exact: {a * b})")

    header_path = generate_lut_header(
        axx_mult=axx_mult,
        mult_name=mult_name,
        nbits=nbits,
        output_dir=Path(lut_output_dir),
        use_signed_conversion=use_signed_conversion,
    )
    if verbose:
        print(f"Generated LUT header: {header_path}")

    return {
        "multiplier": axx_mult,
        "mult_name": mult_name,
        "downloaded_path": downloaded_path,
        "header_path": header_path,
        "smoke_test_inputs": smoke_test_inputs,
        "smoke_test_result": smoke_test_result,
        "exact_result": a * b,
    }


def main() -> None:
    mult_name = "mul8s_1KR3"

    result = prepare_evoapprox_multiplier(
        mult_name=mult_name,
        use_signed_conversion=False,
    )

    print(f"Smoke test: {mult_name}{result['smoke_test_inputs']} = {result['smoke_test_result']}")
    print(f"Exact result: {result['exact_result']}")
    print(f"Generated LUT header: {result['header_path']}")


if __name__ == "__main__":
    main()
