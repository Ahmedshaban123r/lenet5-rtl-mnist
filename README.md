# LeNet-5 RTL MNIST Classifier

LeNet-5 MNIST classifier implemented in synthesizable Verilog using Q7.9 fixed-point arithmetic. The project explores different hardware architectures and their area–latency trade-offs, with RTL results verified against a Python fixed-point golden model.

## Architecture

Input 28×28 → Conv1 → ReLU → AvgPool → Conv2 → ReLU → AvgPool → FC1 → ReLU → FC2 → ReLU → FC3 → Argmax → Digit 0–9

| Layer | Operation | Input | Output | MACs/pixel | Total MACs |
|---|---|---|---|---:|---:|
| Conv1 | 5×5 convolution, padding=2 | 28×28×1 | 28×28×6 | 25 | 117,600 |
| Pool1 | 2×2 average pooling | 28×28×6 | 14×14×6 | — | — |
| Conv2 | 5×5 convolution, padding=0 | 14×14×6 | 10×10×16 | 150 | 240,000 |
| Pool2 | 2×2 average pooling | 10×10×16 | 5×5×16 | — | — |
| FC1 | Fully connected + ReLU | 400 | 120 | 400 | 48,000 |
| FC2 | Fully connected + ReLU | 120 | 84 | 120 | 10,080 |
| FC3 | Fully connected | 84 | 10 | 84 | 840 |
| Argmax | Maximum of 10 logits | 10 | 1 | — | — |

## Fixed-Point Format

All activations, weights, and biases use **Q7.9** (16-bit signed fixed-point representation).

- Range: −64.0 to +63.998
- Resolution: 1/512 ≈ 0.00195
- Floating-point accuracy: 92.66%
- Fixed-point accuracy: 92.60%
- Accuracy difference: 0.06 percentage points

The MAC accumulator is 32-bit (Q14.18). After accumulation, the bias is aligned by shifting left 9 bits, and the result is rounded and shifted right 9 bits to return to Q7.9.

## Hardware Architecture Versions

### v1 — Sequential (`leNET_RTL_v1_seq/`)

A single MAC unit is reused across the network's computational operations. This architecture minimises hardware resource requirements at the expense of execution latency.

| Metric | Value |
|---|---:|
| Total cycles | 430,963 |
| Multipliers | 1 |
| Verification | Bit-for-bit comparison against the Python golden model |

**RTL modules:**

| File | Description |
|---|---|
| `conv1_seq.v` | Conv1 with padding logic and internal image/weight memory |
| `conv2_seq.v` | Conv2 with six input channels and external input port |
| `avgpool.v` | Parameterized 2×2 average pooling module |
| `fc_seq.v` | Parameterized fully connected layer used for FC1, FC2 and FC3 |
| `argmax.v` | Finds the index of the maximum among 10 logits |
| `lenet5_top.v` | Top-level module connecting all layers and sequencing operations using an FSM |

### v2 — Parallel (`Parallel RTL implementation`)

A parallel architecture using multiple MAC units to execute operations concurrently and reduce inference latency.

The parallel implementation achieved a **19.5× speedup** compared with the sequential v1 architecture while maintaining functional equivalence with the sequential implementation.

| Metric | Value |
|---|---:|
| Speedup over v1 | **19.5×** |
| Architecture | Multiple parallel MAC units |
| Verification | Output equivalence with the sequential implementation |

The parallel architecture demonstrates the latency benefits of increasing hardware parallelism compared with reusing a single MAC unit.

### v3 — Pipelined (Planned)

A proposed layer-level pipelined architecture intended to investigate further throughput improvements through overlapping computation across network stages.

## Python Golden Model

The `leNET_golden_model/` directory contains a Python fixed-point model that mirrors the RTL arithmetic. It generates hexadecimal test vectors used by the Verilog testbenches and supports numerical and functional verification.

```bash
# Single image — generates hexadecimal test vectors
python golden_model.py --model_path lenet5_mnist.zip --image_index 0

# Full 10k-image accuracy evaluation
python golden_model.py --model_path lenet5_mnist.zip --all
```

## Running the Sequential RTL (ModelSim)

```powershell
cd leNET_RTL_v1_seq/build
vlib work

# Compile all modules
vlog ..\rtl\conv1_seq.v ..\rtl\avgpool.v ..\rtl\conv2_seq.v ..\rtl\fc_seq.v ..\rtl\argmax.v ..\rtl\lenet5_top.v ..\tb\tb_lenet5_top.v

# Copy golden test vectors
Copy-Item ..\tb\golden\*.hex -Destination .

# Run end-to-end inference
vsim -c -do "run -all; quit" work.tb_lenet5_top
```

Expected output:

```text
PREDICTED DIGIT: 7
PASS — correct classification!
```

## Project Structure

```text
lenet5-rtl-mnist/
├── leNET_RTL_v1_seq/
│   ├── rtl/
│   │   ├── conv1_seq.v
│   │   ├── avgpool.v
│   │   ├── conv2_seq.v
│   │   ├── fc_seq.v
│   │   ├── argmax.v
│   │   └── lenet5_top.v
│   ├── tb/
│   │   ├── tb_conv1_seq.v
│   │   ├── tb_avgpool.v
│   │   ├── tb_conv2_seq.v
│   │   ├── tb_fc.v
│   │   ├── tb_lenet5_top.v
│   │   └── golden/
│   └── build/
├── leNET_golden_model/
│   └── golden_model.py
└── README.md
```

## Tools and Technologies

- **RTL design:** Verilog HDL
- **RTL simulation:** ModelSim — Intel FPGA Edition 2020.1
- **Golden model:** Python 3, PyTorch and NumPy
- **Training:** PyTorch; model trained externally and weights frozen
- **Verification:** RTL testbenches and fixed-point golden-model comparison

## Key Results

- Implemented a LeNet-5 MNIST classifier using synthesizable Verilog.
- Achieved 92.60% accuracy with Q7.9 fixed-point arithmetic, compared with 92.66% using floating-point arithmetic.
- Developed sequential and parallel hardware architectures.
- Achieved a **19.5× speedup** with the parallel architecture relative to the sequential implementation.
- Verified functional equivalence between the sequential and parallel implementations.
