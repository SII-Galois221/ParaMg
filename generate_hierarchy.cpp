/**
 * @file generate_hierarchy.cpp
 * @brief Build multigrid prolongation hierarchy from pre-computed data.
 *
 * Usage:
 *   generate_hierarchy --mesh=<mesh.obj> --data=<input.paramg>
 *                      [--output=<out.bin>] [--ratio=0.25] [--min-classes=1000]
 */
#include <ParaMg.h>
#include <MeshDefinition.h>

#include <chrono>
#include <iostream>
#include <string>

struct Args {
  std::string meshPath;
  std::string dataPath;
  std::string outputPath;
  double ratio = 0.25;
  int minClasses = 1000;
  bool debug = false;
  bool smooth = false;
};

static bool parseArgs(int argc, char* argv[], Args& a) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.find("--mesh=") == 0) a.meshPath = arg.substr(7);
    else if (arg.find("--data=") == 0) a.dataPath = arg.substr(7);
    else if (arg.find("--output=") == 0) a.outputPath = arg.substr(9);
    else if (arg.find("--ratio=") == 0) a.ratio = std::stod(arg.substr(8));
    else if (arg.find("--min-classes=") == 0) a.minClasses = std::stoi(arg.substr(14));
    else if (arg == "--debug") a.debug = true;
    else if (arg == "--smooth") a.smooth = true;
    else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: generate_hierarchy --mesh=<mesh.obj> --data=<input.paramg> [options]\n"
                << "Options:\n"
                << "  --output=<out.bin>   Output prolongation binary (default: <mesh>_paramg.bin)\n"
                << "  --ratio=<val>        Decimation ratio per level (default: 0.25)\n"
                << "  --min-classes=<N>    Minimum coarse-level classes (default: 1000)\n"
                << "  --smooth             Enable Jacobi prolongation smoothing\n"
                << "  --debug              Enable verbose output\n";
      return false;
    }
  }
  if (a.meshPath.empty() || a.dataPath.empty()) {
    std::cerr << "Error: --mesh and --data are required.\n";
    return false;
  }
  if (a.outputPath.empty()) {
    a.outputPath = a.meshPath;
    auto dot = a.outputPath.rfind('.');
    if (dot != std::string::npos) a.outputPath = a.outputPath.substr(0, dot);
    a.outputPath += "_paramg.bin";
  }
  return true;
}

int main(int argc, char* argv[]) {
  Args args;
  if (!parseArgs(argc, argv, args)) return 1;

  std::cout << "=== ParaMg Hierarchy Builder ===" << std::endl;
  std::cout << "Mesh:        " << args.meshPath << std::endl;
  std::cout << "Data:        " << args.dataPath << std::endl;
  std::cout << "Output:      " << args.outputPath << std::endl;
  std::cout << "Ratio:       " << args.ratio << std::endl;
  std::cout << "Min classes: " << args.minClasses << std::endl;
  std::cout << std::endl;

  // Load original mesh
  Mesh mesh;
  if (!MeshTools::ReadMesh(mesh, args.meshPath)) {
    std::cerr << "Error: Cannot read mesh: " << args.meshPath << std::endl;
    return 1;
  }
  std::cout << "Original mesh: V=" << mesh.n_vertices()
            << " F=" << mesh.n_faces() << std::endl;

  // Load parameterization data
  auto data = ParaMg::loadData(args.dataPath);
  std::cout << "Loaded .paramg: disk V=" << data.nVertices
            << " F=" << data.nFaces
            << " segments=" << data.segments.size()
            << " corners=" << data.cage_corners.size() << std::endl;

  // Build hierarchy
  auto t0 = std::chrono::high_resolution_clock::now();
  ParaMg builder(mesh, data, args.ratio, args.debug, args.smooth);
  auto mats = builder.computeProlongationPyramid(args.minClasses);
  auto t1 = std::chrono::high_resolution_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  std::cout << "\nGenerated " << mats.size() << " prolongation levels in "
            << ms << " ms" << std::endl;

  // Print hierarchy structure
  std::string hier = std::to_string(mesh.n_vertices());
  for (auto& P : mats) hier += "->" + std::to_string(P.cols());
  std::cout << "Hierarchy: " << hier << std::endl;

  for (size_t i = 0; i < mats.size(); ++i) {
    std::cout << "  P[" << i << "]: " << mats[i].rows() << " x "
              << mats[i].cols() << " (" << mats[i].nonZeros() << " nnz)"
              << std::endl;
  }

  // Save
  ParaMg::saveProlongationBin(args.outputPath, mats);
  std::cout << "\nSaved to: " << args.outputPath << std::endl;

  return 0;
}
