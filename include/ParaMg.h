#pragma once

#include <MeshDefinition.h>
#include <Types.h>
#include <OpenMesh/Core/Mesh/Handles.hh>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <array>
#include <functional>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/**
 * @brief ParaMg – Parameterization-aware Multigrid hierarchy builder.
 *
 * Builds a pyramid of prolongation matrices by simplifying a 2D disk mesh
 * (cut-to-disk UV parameterization) using plane-based Quadric Error Metric
 * (QEM) with seam-aware edge collapses.
 *
 * Collapse cases (following the paper):
 *   Case 1 (Interior–Interior):  Both endpoints are interior vertices.
 *   Case 2 (Interior–Boundary):  One interior, one on a seam boundary.
 *   Case 3 (Boundary–Boundary):  Both on a seam boundary (paired collapse).
 *   Boundary Case:               Both on a real mesh boundary (no seam mate).
 *
 * Input:  Pre-computed parameterization data (.paramg binary file)
 *         + original 3D surface mesh (optional, for Laplacian smoothing of P).
 * Output: Vector of prolongation matrices, exportable as .bin.
 */
class ParaMg {
 public:
  using SpMat = Eigen::SparseMatrix<double>;

  // ----- Auxiliary types -----

  struct Locator {
    OpenMesh::FaceHandle fid;
    Eigen::Vector3d w;  ///< Barycentric coordinates in fid
  };

  struct PatchTri {
    OpenMesh::FaceHandle fid;
    Mesh::Point p[3];
    OpenMesh::VertexHandle v[3];
    bool is_mate = false;
  };

  struct SegmentInfo {
    Eigen::Matrix3d H_mate_to_ref;
    Eigen::Matrix3d Hinv_ref_to_mate;
    bool is_free_boundary = false;  ///< True for open boundary (no seam mate)
  };

  /// Pre-computed parameterization data needed by ParaMg.
  struct InputData {
    int nVertices = 0;
    int nFaces = 0;
    std::vector<std::array<double, 2>> uvs;
    std::vector<int> class_ids;
    std::vector<std::array<int, 3>> faces;
    std::vector<int> cage_corners;
    std::vector<double> disk_logu;
    std::vector<SegmentInfo> segments;
    std::vector<int> v_seg;  ///< Per-vertex segment assignment (-1 = none)
  };

  // ----- I/O -----

  /// Load pre-computed data from a .paramg text file.
  static InputData loadData(const std::string& path);

  /// Save pre-computed data to a .paramg text file.
  static void saveData(const std::string& path, const InputData& data);

  /// Save prolongation matrices to a .bin file (same format as testCMG_poisson).
  static void saveProlongationBin(const std::string& path,
                                  const std::vector<SpMat>& mats);

  /// Load prolongation matrices from a .bin file.
  static bool loadProlongationBin(const std::string& path,
                                  std::vector<SpMat>& mats);

  // ----- Construction -----

  /// @param original_mesh  The original 3D surface mesh (needed only when
  ///                       smooth=true for Laplacian smoothing of P).
  /// @param data           Pre-computed parameterization data.
  /// @param ratio          Decimation ratio per multigrid level (e.g. 0.25).
  /// @param debug          Enable verbose diagnostic output.
  /// @param smooth         Apply Jacobi-style prolongation smoothing (default: false).
  ParaMg(const Mesh& original_mesh, const InputData& data, double ratio = 0.25,
         bool debug = false, bool smooth = false);

  /// Compute a pyramid of prolongation matrices.
  /// @param min_classes  Minimum number of coarse-level classes.
  std::vector<SpMat> computeProlongationPyramid(int min_classes);

  /// Current number of active vertex classes.
  size_t classCount() const { return active_class_set_.size(); }

  /// Const reference to the working disk mesh.
  const Mesh& mesh() const { return mesh_; }

 private:
  // ===== Core data =====
  Mesh mesh_;
  const Mesh& original_mesh_;

  OpenMesh::VPropHandleT<int> v_class_;

  std::vector<int> active_classes_;
  std::unordered_set<int> active_class_set_;
  std::unordered_map<int, std::vector<int>> class_vertices_;

  std::vector<Eigen::Matrix3d> vertex_quadric_;

  std::unordered_set<int> cone_classes_;

  std::unordered_map<int, int> class_boundary_mult_;
  std::unordered_map<int, std::unordered_set<int>> class_boundary_verts_;

  std::vector<OpenMesh::VertexHandle> boundary_vpair_;
  std::vector<unsigned char> is_corner_vertex_;
  std::vector<int> v_seg_;
  std::vector<SegmentInfo> segments_;

  std::vector<Locator> locators_;
  std::unordered_map<int, std::unordered_set<int>> face_rows_;
  std::vector<int> initial_classes_;
  std::unordered_map<int, int> class_to_row_;

  double ratio_;
  bool debug_;
  bool smooth_;

  std::vector<int> init_cage_corners_;
  std::vector<double> init_disk_logu_;

  struct EdgeKey {
    OpenMesh::EdgeHandle eh;
    double cost;
    int version;
    bool operator>(const EdgeKey& o) const { return cost > o.cost; }
  };
  std::priority_queue<EdgeKey, std::vector<EdgeKey>, std::greater<EdgeKey>>
      heap_;
  std::vector<int> edge_version_;

  // ===== Initialization =====
  void initFromData(const InputData& data);
  void buildConeClassSet();
  void buildPlaneQuadricsFromDisk();
  void buildBoundaryMultiplicityCache();
  void buildCornerVertexFlags();
  void buildBoundaryVertexPairs();
  void accumulateBoundaryQuadrics();

  // ===== Class management =====
  void rebuildActiveClassList();
  void buildClassVerticesMap();
  void mergeClassLabels(int classA, int classB);
  static int nextTargetCount(int current, double ratio);

  // ===== Geometry =====
  static double signedArea2D(const Mesh::Point& A, const Mesh::Point& B,
                             const Mesh::Point& C);
  static Mesh::Point applyRigid(const Eigen::Matrix3d& H,
                                const Mesh::Point& p2d);
  bool isCornerVertex(OpenMesh::VertexHandle v) const;
  bool isFreeBoundaryVertex(OpenMesh::VertexHandle v) const;

  bool collapseWouldFlip(OpenMesh::HalfedgeHandle heh,
                         const Mesh::Point& newpos) const;
  bool moveWouldFlip(OpenMesh::VertexHandle v,
                     const Mesh::Point& newpos) const;
  bool edgeNeighborhoodHasConsistentOrientation(OpenMesh::EdgeHandle e) const;

  // ===== Cone / boundary =====
  bool isConeClass(int cid) const { return cone_classes_.count(cid) > 0; }
  int boundaryMultiplicity(int cid) const;
  void updateBoundaryCachesAfterMerge(int classA, int classB);

  // ===== Energy =====
  double edgeCost(OpenMesh::EdgeHandle e) const;
  static double quadricCostAt(const Eigen::Matrix3d& Q,
                              const Mesh::Point& p2d);

  // ===== Locators =====
  void initLocators();
  void buildCollapsePatches(OpenMesh::VertexHandle v_ref1,
                            OpenMesh::VertexHandle v_ref2,
                            OpenMesh::VertexHandle v_mate1,
                            OpenMesh::VertexHandle v_mate2, int seg_id,
                            const std::unordered_set<int>& face_ids,
                            std::vector<PatchTri>& patch) const;
  void updateLocatorsAfterCollapse(const std::vector<PatchTri>& old_patch,
                                   const std::vector<PatchTri>& new_patch);
  bool findInPatch(const Mesh::Point& p_ref,
                   const std::vector<PatchTri>& patch,
                   OpenMesh::FaceHandle& out_fid,
                   Eigen::Vector3d& out_w) const;
  SpMat assembleProlongation() const;
  SpMat smoothProlongation(const SpMat& P, const SpMat& A,
                           double omega) const;

  // ===== Collapse =====
  bool tryOneCollapse();

  // ===== Heap =====
  void buildHeapFromScratch();
  void updateHeapForAffectedEdges(OpenMesh::VertexHandle v);
};
