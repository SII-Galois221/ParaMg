# ParaMg — Parameterization-aware Multigrid

Core implementation for the paper:

> **Surface Multigrid via Global Parametric Domain Simplification** (SGP 2026)

Builds prolongation matrices by simplifying a 2D disk parameterization with plane-based QEM and seam-aware edge collapses. BFF conformal parameterization and cone singularity placement are separate components; refer to [BFF](https://geometrycollective.github.io/boundary-first-flattening/) and related implementations.

## Directory structure

```
paramg/
├── CMakeLists.txt
├── README.md
├── include/ParaMg.h          # Header
├── src/ParaMg.cpp            # Implementation
├── generate_hierarchy.cpp    # CLI: .paramg + mesh → .bin
├── bin/                      # Windows: prebuilt test_poisson.exe + OpenMesh/OpenBLAS DLLs (run from this folder)
└── example/
    ├── 68215_sf.obj           # Example mesh (254K vertices)
    └── 68215_sf.paramg        # Pre-computed parameterization data
```

## Build

Requires C++17, CMake 3.16+, vcpkg (`eigen3`, `openmesh`).

```bash
cmake -B build -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release --target generate_hierarchy
```

## Usage

**Input:**
- `<mesh.obj>` — Original 3D surface mesh.
- `<input.paramg>` — Pre-computed parameterization data (text format, see below).

**Run:**
```bash
generate_hierarchy --mesh=<mesh.obj> --data=<input.paramg> [--output=<out.bin>] [--ratio=0.25] [--min-classes=1000]
```

**Output:**
- `<out.bin>` — Prolongation matrix pyramid for V-cycle multigrid solvers (binary layout is documented below under **`.bin` file format**).

## `.paramg` file format

Plain text file describing the cut-to-disk parameterization. Lines starting with `#` are comments.

```
# nVertices nFaces nCorners nSegments
255525 509184 34 34
# Vertices: u v class_id logu v_seg
-1.677309 1.697142 64975 0.005040 33
...
# Faces: v0 v1 v2
0 1 2
...
# Cage corners
124591 124592 ...
# Segments: H_mate_to_ref (3x3 row-major) is_open_boundary
0.9397 0.3420 -0.1234 -0.3420 0.9397 0.5678 0 0 1 0
...
```

| Section | Per-line format | Description |
|---|---|---|
| Header | `nV nF nC nS` | Vertex/face/corner/segment counts |
| Vertices | `u v class_id logu v_seg` | UV, original vertex ID, log conformal factor, segment ID (-1 = interior) |
| Faces | `v0 v1 v2` | Triangle connectivity |
| Cage corners | `c0 c1 ...` | Vertex indices at seam junctions |
| Segments | `H00..H22 is_open` | 3×3 rigid transform (mate→ref) + open boundary flag |

## Demo

Example data is provided in `example/`. On Windows, a prebuilt Poisson solver and its runtime DLLs are shipped under **`bin/`** (`test_poisson.exe` next to `OpenMeshCore.dll`, `openblas.dll`, etc.). Run the executable from `paramg/bin` (or ensure those DLLs are on the DLL search path).

```bash
# Step 1: Build prolongation hierarchy
generate_hierarchy --mesh=example/68215_sf.obj --data=example/68215_sf.paramg --output=example/68215_sf.bin

# Step 2: Test convergence (from paramg/; Windows: bin\test_poisson.exe)
bin/test_poisson.exe --mesh=example/68215_sf.obj --bin=example/68215_sf.bin --tol=1e-5 --eta=1e-6
```

Expected output:

```
Hierarchy: 254594 -> 63648 -> 15912 -> 3978

ITER,0,RESIDUAL,1.0000e+00
ITER,1,RESIDUAL,1.2074e-02
ITER,2,RESIDUAL,1.1251e-03
ITER,3,RESIDUAL,1.9817e-04
ITER,4,RESIDUAL,4.1230e-05
ITER,5,RESIDUAL,9.3329e-06  ← converged in 5 V-cycles
```

## License

See the repository root for license information.
