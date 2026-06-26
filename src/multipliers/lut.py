from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "adapt" / "cpu-kernels" / "axx_mults"


def unsigned_to_signed_16bit(value: int) -> int:
    if value & 32768:
        return value - 65536
    return value


def generate_lut_header(
    axx_mult,
    mult_name: str,
    nbits: int = 8,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    use_signed_conversion: bool = True,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{mult_name}.h"
    bits = 2**nbits

    convert = unsigned_to_signed_16bit if use_signed_conversion else lambda value: value

    with output_path.open("w") as filehandle:
        filehandle.write("#include <stdint.h>\n\n")
        filehandle.write(f"const int{2 * nbits}_t lut [{bits}][{bits}] = {{")

        for i in range(0, bits // 2):
            filehandle.write("{")

            for j in range(0, bits // 2):
                value = convert(axx_mult.mul(i, j))
                filehandle.write(f"{value}, ")

            for j in range(bits // 2, bits):
                value = convert(axx_mult.mul(i, (bits - j) * -1))
                filehandle.write(str(value))
                if j != bits - 1:
                    filehandle.write(", ")

            filehandle.write("},\n")

        for i in range(bits // 2, bits):
            filehandle.write("{")

            for j in range(0, bits // 2):
                value = convert(axx_mult.mul((bits - i) * -1, j))
                filehandle.write(f"{value}, ")

            for j in range(bits // 2, bits):
                value = convert(axx_mult.mul(bits - i, bits - j))
                filehandle.write(str(value))
                if j != bits - 1:
                    filehandle.write(", ")

            if i != bits - 1:
                filehandle.write("},\n")

        filehandle.write("}};\n")

    return output_path
