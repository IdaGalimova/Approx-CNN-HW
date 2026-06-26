from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

try:
    from .area import AREA_UNIT, parse_area
    from .delay import parse_delay
    from .power import PowerMetrics, parse_power
except ImportError:
    from area import AREA_UNIT, parse_area
    from delay import parse_delay
    from power import PowerMetrics, parse_power


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "outputs" / "hardware_metrics"
NANGATE_LIB_URL = (
    "https://raw.githubusercontent.com/The-OpenROAD-Project/"
    "OpenROAD-flow-scripts/master/flow/platforms/nangate45/lib/"
    "NangateOpenCellLibrary_typical.lib"
)
EVOAPPROXLIB_RAW_ROOT = "https://raw.githubusercontent.com/ehw-fit/evoapproxlib/master"
DEFAULT_MULTIPLIER_FOLDER = "multiplers/8x8_signed/pareto_pwr_mae"

Runner = Callable[[Sequence[str]], str]


@dataclass(frozen=True)
class HardwareMetrics:
    multiplier: str
    area: float | None
    delay_ns: float | None
    power: PowerMetrics
    clock_period_ns: float
    input_activity: float
    yosys_log: Path
    opensta_log: Path
    mapped_verilog: Path

    def as_dict(self) -> dict[str, Any]:
        return {
            "multiplier": self.multiplier,
            "area": self.area,
            "area_unit": AREA_UNIT,
            "delay_ns": self.delay_ns,
            "internal_power_mw": self.power.internal_power_mw,
            "switching_power_mw": self.power.switching_power_mw,
            "leakage_power_mw": self.power.leakage_power_mw,
            "total_power_mw": self.power.total_power_mw,
            "clock_period_ns": self.clock_period_ns,
            "input_activity": self.input_activity,
            "yosys_log": self.yosys_log,
            "opensta_log": self.opensta_log,
            "mapped_verilog": self.mapped_verilog,
        }


def run_command(cmd: Sequence[str]) -> str:
    completed = subprocess.run(cmd, text=True, capture_output=True, check=False)
    log = completed.stdout + "\n" + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{log[-3000:]}")
    return log


def ensure_metric_tools_available(
    yosys_command: str = "yosys",
    sta_command: str = "sta",
) -> None:
    missing = [
        tool
        for tool in (yosys_command, sta_command)
        if shutil.which(tool) is None
    ]
    if missing:
        formatted = ", ".join(missing)
        raise RuntimeError(
            f"Missing hardware metric tool(s): {formatted}. "
            "Install Yosys and OpenSTA before collecting hardware metrics, "
            "or pass explicit executable paths with yosys_command and sta_command."
        )


def download_once(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path

    try:
        with urlopen(url) as response:
            content = response.read()
    except HTTPError as exc:
        raise FileNotFoundError(f"Could not download hardware metric input from {url}") from exc
    except URLError as exc:
        raise ConnectionError(f"Could not connect to hardware metric input: {url}") from exc

    if content.startswith(b"404: Not Found"):
        raise FileNotFoundError(f"Could not download hardware metric input from {url}")

    path.write_bytes(content)
    return path


def get_multiplier_verilog_url(
    mult_name: str,
    folder: str = DEFAULT_MULTIPLIER_FOLDER,
) -> str:
    return f"{EVOAPPROXLIB_RAW_ROOT}/{folder}/{mult_name}.v"


def _write_yosys_script(
    path: Path,
    raw_verilog: Path,
    liberty: Path,
    mapped_verilog: Path,
    top_module: str,
) -> None:
    path.write_text(
        "\n".join(
            [
                f"read_verilog {raw_verilog.as_posix()}",
                f"hierarchy -check -top {top_module}",
                "proc; flatten; opt; techmap; opt",
                f"abc -liberty {liberty.as_posix()}",
                "opt; clean",
                f"stat -liberty {liberty.as_posix()}",
                f"write_verilog {mapped_verilog.as_posix()}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _write_opensta_inputs(
    sdc_path: Path,
    sta_script_path: Path,
    liberty: Path,
    mapped_verilog: Path,
    top_module: str,
    clock_period_ns: float,
    input_activity: float,
) -> None:
    sdc_path.write_text(
        "\n".join(
            [
                f"create_clock -name virtual_clk -period {clock_period_ns}",
                "set_input_delay 0.0 -clock virtual_clk [all_inputs]",
                "set_output_delay 0.0 -clock virtual_clk [all_outputs]",
                "set_load 0.01 [all_outputs]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    sta_script_path.write_text(
        "\n".join(
            [
                f"read_liberty {liberty.as_posix()}",
                f"read_verilog {mapped_verilog.as_posix()}",
                f"link_design {top_module}",
                f"read_sdc {sdc_path.as_posix()}",
                "report_checks -path_delay max",
                f"set_power_activity -input -activity {input_activity} [all_inputs]",
                "report_power",
                "",
            ]
        ),
        encoding="utf-8",
    )


def get_multiplier_metrics(
    mult_name: str,
    clock_period_ns: float = 2.0,
    input_activity: float = 0.10,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    multiplier_folder: str = DEFAULT_MULTIPLIER_FOLDER,
    liberty_url: str = NANGATE_LIB_URL,
    verilog_path: Path | str | None = None,
    yosys_command: str = "yosys",
    sta_command: str = "sta",
    runner: Runner = run_command,
    check_tools: bool = True,
) -> dict[str, Any]:
    return measure_multiplier(
        mult_name=mult_name,
        clock_period_ns=clock_period_ns,
        input_activity=input_activity,
        results_dir=results_dir,
        multiplier_folder=multiplier_folder,
        liberty_url=liberty_url,
        verilog_path=verilog_path,
        yosys_command=yosys_command,
        sta_command=sta_command,
        runner=runner,
        check_tools=check_tools,
    ).as_dict()


def measure_multiplier(
    mult_name: str,
    clock_period_ns: float = 2.0,
    input_activity: float = 0.10,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    multiplier_folder: str = DEFAULT_MULTIPLIER_FOLDER,
    liberty_url: str = NANGATE_LIB_URL,
    verilog_path: Path | str | None = None,
    yosys_command: str = "yosys",
    sta_command: str = "sta",
    runner: Runner = run_command,
    check_tools: bool = True,
) -> HardwareMetrics:
    if check_tools:
        ensure_metric_tools_available(
            yosys_command=yosys_command,
            sta_command=sta_command,
        )

    results_dir = Path(results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    liberty = download_once(
        liberty_url,
        results_dir / "NangateOpenCellLibrary_typical.lib",
    )
    raw_verilog = (
        Path(verilog_path).resolve()
        if verilog_path is not None
        else download_once(
            get_multiplier_verilog_url(mult_name, multiplier_folder),
            results_dir / f"{mult_name}.v",
        )
    )
    mapped_verilog = results_dir / f"{mult_name}_mapped.v"
    yosys_script = results_dir / f"{mult_name}.ys"
    yosys_log_path = results_dir / f"{mult_name}_yosys.log"
    sdc_path = results_dir / f"{mult_name}.sdc"
    sta_script = results_dir / f"{mult_name}.tcl"
    sta_log_path = results_dir / f"{mult_name}_opensta.log"

    _write_yosys_script(
        path=yosys_script,
        raw_verilog=raw_verilog,
        liberty=liberty,
        mapped_verilog=mapped_verilog,
        top_module=mult_name,
    )
    yosys_log = runner([yosys_command, "-s", str(yosys_script)])
    yosys_log_path.write_text(yosys_log, encoding="utf-8")

    _write_opensta_inputs(
        sdc_path=sdc_path,
        sta_script_path=sta_script,
        liberty=liberty,
        mapped_verilog=mapped_verilog,
        top_module=mult_name,
        clock_period_ns=clock_period_ns,
        input_activity=input_activity,
    )
    sta_log = runner([sta_command, "-exit", str(sta_script)])
    sta_log_path.write_text(sta_log, encoding="utf-8")

    return HardwareMetrics(
        multiplier=mult_name,
        area=parse_area(yosys_log),
        delay_ns=parse_delay(sta_log),
        power=parse_power(sta_log),
        clock_period_ns=clock_period_ns,
        input_activity=input_activity,
        yosys_log=yosys_log_path,
        opensta_log=sta_log_path,
        mapped_verilog=mapped_verilog,
    )


def print_metrics(metrics: HardwareMetrics | dict[str, Any]) -> None:
    values = metrics.as_dict() if isinstance(metrics, HardwareMetrics) else metrics

    print("\n===== AREA + DELAY + POWER =====")
    print(f"Multiplier: {values['multiplier']}")
    print(f"Clock period: {values['clock_period_ns']} ns")
    print(f"Area: {values['area']} ({values['area_unit']})")
    print(f"Critical-path delay: {values['delay_ns']} ns")
    print(f"Internal power:  {_format_optional(values['internal_power_mw'])} mW")
    print(f"Switching power: {_format_optional(values['switching_power_mw'])} mW")
    print(f"Leakage power:   {_format_optional(values['leakage_power_mw'])} mW")
    print(f"Total power:     {_format_optional(values['total_power_mw'])} mW")


def _format_optional(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6f}"
