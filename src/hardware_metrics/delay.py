import re


def parse_delay(log: str) -> float | None:
    matches = re.findall(
        r"^\s*([-+]?[0-9]*\.?[0-9]+)\s+data arrival time\s*$",
        log,
        flags=re.I | re.M,
    )
    return None if not matches else max(float(value) for value in matches)
