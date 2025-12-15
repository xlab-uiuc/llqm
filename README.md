# QuantFX (minimal quantum framework skeleton in C++)

A small, LLVM-like skeleton to connect **frontends** (parsers/transpilers) to **backends**
(simulators/hardware), with **passes** and **benchmarking instrumentation**.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

List backends:
```bash
./build/qfx-cli --list-backends
```

Run a QASM2 (subset) program:
```bash
./build/qfx-cli --backend statevector --shots 1024 --in examples/ghz_3.qasm --trace trace.json
```

Load plugin backend:
```bash
./build/qfx-cli --plugin ./build/libqfx_backend_echo.so --list-backends
./build/qfx-cli --plugin ./build/libqfx_backend_echo.so --backend echo --in examples/ghz_3.qasm
```

QEC / NVQLink-style latency simulation:
```bash
./build/qfx-qec-sim --cycles 100000 --cycle-hz 1e6 --net-latency-us 2 --net-jitter-us 0.2 --decode-mean-us 10 --decode-jitter-us 1 --batch-size 1
```

## QASM2 subset supported

- `OPENQASM 2.0;` (optional, ignored)
- `include "qelib1.inc";` (ignored)
- `qreg q[N];`
- `creg c[N];`
- `h q[i];`, `x q[i];`
- `rx(theta) q[i];`, `rz(theta) q[i];` (theta supports `pi`, `pi/2`, `-pi/4`, or numbers)
- `cx q[i],q[j];`
- `measure q[i] -> c[j];`
- `barrier ...;` (ignored)
