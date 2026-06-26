# Approximate Computing Framework for CNNs

A PyTorch framework for evaluating **layer-wise approximate multipliers** in convolutional neural networks, with hardware cost estimation (area, delay, power) derived from logic synthesis.

Built on top of [AdaPT](https://github.com/eml-eda/adapt) and [NVIDIA pytorch-quantization](https://github.com/NVIDIA/TensorRT/tree/main/tools/pytorch-quantization).

---

## Overview

Deploying CNNs on edge hardware motivates replacing exact multipliers in convolution layers with approximate ones from [EvoApproxLib](https://github.com/ehw-fit/evoapproxlib). This framework lets you:

- Apply layer-wise approximate multiplication to any `Conv2d`/`Linear` layer
- Select which layers to approximate (by name, stage, or all)
- Choose from 8 pre-characterised approximate multipliers
- Evaluate accuracy drop (baseline → INT8 quantised → approximate)
- Estimate network-level hardware savings (area, delay, power) without running synthesis

Pre-measured synthesis results for 8 multipliers are included in `data/hardware_metrics.csv`, so Yosys and OpenSTA are not required for standard use.

---

## Installation

```bash
git clone https://github.com/IdaGalimova/Approx-CNN-HW.git
cd Approx-CNN-HW
python -m venv venv
source venv/bin/activate     
pip install -q -r requirements.txt
```

---

## Quick Start

### Notebooks (recommended)

| Notebook | Dataset | Description |
|---|---|---|
| `notebooks/cifar10_approximation.ipynb` | CIFAR-10 | Layer-wise approximation on ResNet-18, 10-class |
| `notebooks/tinyimagenet_approximation.ipynb` | Tiny ImageNet | Layer-wise approximation on ResNet-18, 200-class |

> **Colab users:** use a **CPU runtime** (Runtime → Change runtime type → CPU). AdaPT compiles CPU-only C++ kernels and will crash on GPU runtimes.


### Python API

```python
from src.approximation.pipeline import run_adapt_evaluation
from src.approximation.selectors import get_conv_layer_names, get_stage_conv_layer_names
from src.models.resnet18_cifar10 import Cifar10ResNet18, CIFAR10_RESNET18_LAYER_OPS

interface = Cifar10ResNet18()
cal_loader = interface.create_calibration_loader(batch_size=128)
test_loader = interface.create_test_loader(batch_size=128)

# Select layers to approximate (stages 3 and 4)
conv_names = get_conv_layer_names(interface.create_model(pretrained=False))
layers = get_stage_conv_layer_names(conv_names, stages=[3, 4])

results = run_adapt_evaluation(
    model_name         = "resnet18_cifar10",
    multiplier         = "mul8s_1L2H",
    layer_selector     = layers,
    calibration_loader = cal_loader,
    test_loader        = test_loader,
)

print(f"Baseline : {results['baseline']['accuracy']:.2f}%")
print(f"Approx   : {results['approximate']['accuracy']:.2f}%")
```

### Hardware estimates

```python
import csv
from pathlib import Path
from src.hardware_metrics import estimate_network_metrics, HardwareMetrics
from src.hardware_metrics.power import PowerMetrics

hw_data = {r["multiplier"]: r for r in csv.DictReader(open("data/hardware_metrics.csv"))}

def row_to_hw(row):
    def f(k): return float(row[k]) if row.get(k, "").strip() else None
    return HardwareMetrics(
        multiplier=row["multiplier"], area=f("area"), delay_ns=f("delay_ns"),
        power=PowerMetrics(total_power_w=(f("total_power_mw") or 0) / 1000),
        clock_period_ns=2.0, input_activity=0.1,
        yosys_log=Path(""), opensta_log=Path(""), mapped_verilog=Path(""),
    )

approx_layers = [r["name"] for r in results["replacements"]]
net = estimate_network_metrics(
    layer_ops    = CIFAR10_RESNET18_LAYER_OPS,
    approx_layers= approx_layers,
    approx_hw    = row_to_hw(hw_data["mul8s_1L2H"]),
    reference_hw = row_to_hw(hw_data["mul8s_1KV8"]),
)
print(f"Area saved : {net.area_saved_pct:.1f}%")
print(f"Power saved: {net.power_saved_pct:.1f}%")
```

---

## Available Multipliers

8-bit signed approximate multipliers — error metrics from EvoApproxLib, hardware metrics synthesised with Yosys + OpenSTA on the Nangate45 open-cell library.

| Multiplier | MAE (%) | WCE (%) | EP (%) | MRE (%) | MSE | Area (µm²) | Delay (ns) | Power (mW) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mul8s_1KV8 | 0.0000 | 0.0000 | 0.00 | 0.00 | 0 | 405.118 | 1.30 | 0.1860 |
| mul8s_1KVA | 0.0018 | 0.0076 | 50.00 | 0.28 | 3.8 | 404.852 | 1.32 | 0.1870 |
| mul8s_1KVB | 0.0064 | 0.0260 | 68.75 | 0.90 | 34.0 | 381.178 | 1.30 | 0.1760 |
| mul8s_1KR6 | 0.0510 | 0.2100 | 74.80 | 2.73 | 2,746.0 | 348.460 | 1.19 | 0.1670 |
| mul8s_1L2H | 0.0810 | 0.3900 | 74.61 | 4.41 | 5,462.0 | 321.328 | 1.12 | 0.1550 |
| mul8s_1L2D | 0.2300 | 1.1600 | 93.16 | 12.26 | 38,236.0 | 212.268 | 0.89 | 0.0981 |
| mul8s_1L1G | 0.5200 | 2.6600 | 97.75 | 27.44 | 191,000 | 133.000 | 0.66 | 0.0588 |
| mul8s_1KR3 | 3.0800 | 12.3000 | 98.05 | 135.77 | 7,280,000 | 67.298 | 0.42 | 0.0294 |

**MAE** = Mean Absolute Error, **WCE** = Worst-Case Error, **EP** = Error Probability, **MRE** = Mean Relative Error, **MSE** = Mean Squared Error. 
`mul8s_1KV8` is the exact baseline.

---

## Bring Your Own Model

Pass any `nn.Module` directly — no subclassing required:

```python
results = run_adapt_evaluation(
    model              = my_model,   # nn.Module, pretrained
    multiplier         = "mul8s_1L2H",
    layer_selector     = ["layer3.0.conv1", "layer3.0.conv2"],
    calibration_loader = cal_loader,
    test_loader        = test_loader,
)
```

---

## Hardware Synthesis (optional)

To measure a new multiplier yourself, you need [Yosys](https://github.com/YosysHQ/yosys) and [OpenSTA](https://github.com/parallaxsw/OpenSTA) installed and on your `PATH` (Linux only):

```bash
python scripts/hw_metrics.py measure mul8s_1KVA
```

Results are saved to `csv/hardware_metrics_results.csv` by default and can then be used in `estimate_network_metrics()`.

---

## Repository Structure

```
├── src/
│   ├── approximation/       # Pipeline, layer replacement, selectors
│   ├── hardware_metrics/    # Yosys/OpenSTA wrappers, network-level estimation
│   ├── models/              # ResNet-18 (CIFAR-10 and Tiny ImageNet) + MAC counts
│   ├── multipliers/         # EvoApproxLib LUT builder (Cython)
│   └── quantization/        # INT8 calibration and quantization
├── adapt/                   # AdaPT approximate layer kernels (C++ / PyTorch extension)
├── notebooks/               # Tutorial notebooks (CIFAR-10, Tiny ImageNet)
├── scripts/
│   ├── hw_metrics.py        # CLI: measure or estimate hardware metrics
│   └── run_experiment.py    # CLI: run a full approximation experiment
├── data/
│   └── hardware_metrics.csv # Pre-measured synthesis results (8 multipliers)
└── requirements.txt
```
