import re


AREA_UNIT = "Liberty area unit, typically um^2 for Nangate45"


def parse_area(log: str) -> float | None:
    matches = re.findall(
        r"Chip area for module\s+'.*?':\s*([0-9]*\.?[0-9]+)",
        log,
    )
    return None if not matches else float(matches[-1])
