#include "ParaMg.h"
#include "DifferentialMatrix.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

// ========================================================================
// Helpers (file-local)
// ========================================================================

static inline Eigen::Vector3d lineFromTwoPoints2D(const Mesh::Point& p0,
                                                  const Mesh::Point& p1) {
  const double x0 = p0[0], y0 = p0[1];
  const double x1 = p1[0], y1 = p1[1];
  double a = y0 - y1;
  double b = x1 - x0;
  double c = x0 * y1 - x1 * y0;
  const double n = std::sqrt(a * a + b * b);
  if (n < 1e-14) return Eigen::Vector3d(0, 0, 0);
  a /= n;
  b /= n;
  c /= n;
  return Eigen::Vector3d(a, b, c);
}

static inline Eigen::Matrix3d invertRigid3(const Eigen::Matrix3d& H) {
  Eigen::Matrix2d R;
  R << H(0, 0), H(0, 1), H(1, 0), H(1, 1);
  Eigen::Vector2d t(H(0, 2), H(1, 2));
  const Eigen::Matrix2d Rt = R.transpose();
  const Eigen::Vector2d tinv = -Rt * t;
  Eigen::Matrix3d Hinv = Eigen::Matrix3d::Identity();
  Hinv(0, 0) = Rt(0, 0);
  Hinv(0, 1) = Rt(0, 1);
  Hinv(1, 0) = Rt(1, 0);
  Hinv(1, 1) = Rt(1, 1);
  Hinv(0, 2) = tinv.x();
  Hinv(1, 2) = tinv.y();
  return Hinv;
}

// ========================================================================
// I/O: .paramg text format
// ========================================================================

ParaMg::InputData ParaMg::loadData(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open())
    throw std::runtime_error("Cannot open .paramg file: " + path);

  auto skipComments = [&]() {
    while (ifs.peek() == '#' || ifs.peek() == '\n' || ifs.peek() == '\r') {
      if (ifs.peek() == '#')
        ifs.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
      else
        ifs.get();
    }
  };

  InputData d;
  skipComments();
  ifs >> d.nVertices >> d.nFaces;

  int nCorners, nSegments;
  ifs >> nCorners >> nSegments;

  d.uvs.resize(d.nVertices);
  d.class_ids.resize(d.nVertices);
  d.disk_logu.resize(d.nVertices);
  d.v_seg.resize(d.nVertices);

  skipComments();
  for (int i = 0; i < d.nVertices; ++i)
    ifs >> d.uvs[i][0] >> d.uvs[i][1] >> d.class_ids[i]
        >> d.disk_logu[i] >> d.v_seg[i];

  d.faces.resize(d.nFaces);
  skipComments();
  for (int i = 0; i < d.nFaces; ++i)
    ifs >> d.faces[i][0] >> d.faces[i][1] >> d.faces[i][2];

  d.cage_corners.resize(nCorners);
  skipComments();
  for (int i = 0; i < nCorners; ++i)
    ifs >> d.cage_corners[i];

  d.segments.resize(nSegments);
  skipComments();
  for (int i = 0; i < nSegments; ++i) {
    auto& s = d.segments[i];
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        ifs >> s.H_mate_to_ref(r, c);
    int fb;
    ifs >> fb;
    s.is_free_boundary = (fb != 0);
    s.Hinv_ref_to_mate = invertRigid3(s.H_mate_to_ref);
  }

  return d;
}

void ParaMg::saveData(const std::string& path, const InputData& d) {
  std::ofstream ofs(path);
  if (!ofs.is_open())
    throw std::runtime_error("Cannot open file for writing: " + path);
  ofs << std::setprecision(17);

  ofs << "# ParaMg input data\n";
  ofs << "# nVertices nFaces nCorners nSegments\n";
  ofs << d.nVertices << " " << d.nFaces << " "
      << d.cage_corners.size() << " " << d.segments.size() << "\n";

  ofs << "# Vertices: u v class_id logu v_seg\n";
  for (int i = 0; i < d.nVertices; ++i)
    ofs << d.uvs[i][0] << " " << d.uvs[i][1] << " "
        << d.class_ids[i] << " " << d.disk_logu[i] << " "
        << d.v_seg[i] << "\n";

  ofs << "# Faces: v0 v1 v2\n";
  for (int i = 0; i < d.nFaces; ++i)
    ofs << d.faces[i][0] << " " << d.faces[i][1] << " "
        << d.faces[i][2] << "\n";

  ofs << "# Cage corners\n";
  for (size_t i = 0; i < d.cage_corners.size(); ++i)
    ofs << d.cage_corners[i] << (i + 1 < d.cage_corners.size() ? " " : "\n");

  ofs << "# Segments: H_mate_to_ref (3x3 row-major) is_open_boundary\n";
  for (size_t i = 0; i < d.segments.size(); ++i) {
    const auto& s = d.segments[i];
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        ofs << s.H_mate_to_ref(r, c) << " ";
    ofs << (s.is_free_boundary ? 1 : 0) << "\n";
  }
}

// ========================================================================
// I/O: .bin prolongation matrices
// ========================================================================

void ParaMg::saveProlongationBin(const std::string& path,
                                 const std::vector<SpMat>& mats) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open())
    throw std::runtime_error("Cannot open file for writing: " + path);
  size_t n = mats.size();
  ofs.write(reinterpret_cast<const char*>(&n), sizeof(size_t));
  for (auto& P : mats) {
    int rows = (int)P.rows(), cols = (int)P.cols(), nnz = (int)P.nonZeros();
    ofs.write(reinterpret_cast<const char*>(&rows), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&cols), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&nnz), sizeof(int));
    for (int k = 0; k < P.outerSize(); ++k) {
      for (SpMat::InnerIterator it(P, k); it; ++it) {
        int r = (int)it.row(), c = (int)it.col();
        double v = it.value();
        ofs.write(reinterpret_cast<const char*>(&r), sizeof(int));
        ofs.write(reinterpret_cast<const char*>(&c), sizeof(int));
        ofs.write(reinterpret_cast<const char*>(&v), sizeof(double));
      }
    }
  }
}

bool ParaMg::loadProlongationBin(const std::string& path,
                                 std::vector<SpMat>& matrices) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) return false;

  size_t numMatrices = 0;
  file.read(reinterpret_cast<char*>(&numMatrices), sizeof(size_t));
  if (numMatrices > 1000) {
    file.seekg(0);
    int n32 = 0;
    file.read(reinterpret_cast<char*>(&n32), sizeof(int));
    numMatrices = (size_t)n32;
  }
  if (numMatrices == 0 || numMatrices > 100) return false;

  matrices.clear();
  matrices.reserve(numMatrices);
  for (size_t i = 0; i < numMatrices; ++i) {
    int rows, cols, nnz;
    file.read(reinterpret_cast<char*>(&rows), sizeof(int));
    file.read(reinterpret_cast<char*>(&cols), sizeof(int));
    file.read(reinterpret_cast<char*>(&nnz), sizeof(int));
    if (rows <= 0 || cols <= 0 || nnz < 0) return false;
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(nnz);
    for (int j = 0; j < nnz; ++j) {
      int r, c;
      double v;
      file.read(reinterpret_cast<char*>(&r), sizeof(int));
      file.read(reinterpret_cast<char*>(&c), sizeof(int));
      file.read(reinterpret_cast<char*>(&v), sizeof(double));
      if (r >= 0 && r < rows && c >= 0 && c < cols)
        trips.emplace_back(r, c, v);
    }
    SpMat mat(rows, cols);
    mat.setFromTriplets(trips.begin(), trips.end());
    matrices.push_back(std::move(mat));
  }
  return true;
}

// ========================================================================
// Constructor
// ========================================================================

ParaMg::ParaMg(const Mesh& original_mesh, const InputData& data, double ratio,
               bool debug, bool smooth)
    : original_mesh_(original_mesh),
      ratio_(std::min(0.999, std::max(1e-6, ratio))),
      debug_(debug),
      smooth_(smooth) {
  initFromData(data);
  buildConeClassSet();
  buildBoundaryMultiplicityCache();
  buildCornerVertexFlags();
  // Segments loaded directly from data (no reconstruction needed)
  buildBoundaryVertexPairs();
  buildPlaneQuadricsFromDisk();
  accumulateBoundaryQuadrics();
  rebuildActiveClassList();
  buildClassVerticesMap();
  buildHeapFromScratch();

  if (debug_) {
    int bndVerts = 0;
    std::map<int, int> multCounts;
    for (auto v : mesh_.vertices()) {
      if (mesh_.status(v).deleted()) continue;
      if (!mesh_.is_boundary(v)) continue;
      bndVerts++;
      multCounts[boundaryMultiplicity(mesh_.property(v_class_, v))]++;
    }
    int openSegs = 0;
    for (auto& s : segments_)
      if (s.is_free_boundary) openSegs++;
    std::cout << "[ParaMg::Init] Boundary vertices: " << bndVerts
              << ", Segments: " << segments_.size()
              << " (open_boundary: " << openSegs << ")\n";
    for (auto& kv : multCounts)
      std::cout << "  multiplicity " << kv.first << ": " << kv.second
                << " vertices\n";
  }
}

// ========================================================================
// Initialization
// ========================================================================

void ParaMg::initFromData(const InputData& data) {
  // Build OpenMesh from InputData
  mesh_.clear();
  mesh_.request_vertex_status();
  mesh_.request_edge_status();
  mesh_.request_halfedge_status();
  mesh_.request_face_status();
  mesh_.add_property(v_class_, "v:class");

  // Add vertices with UV positions
  std::vector<OpenMesh::VertexHandle> vhs;
  vhs.reserve(data.nVertices);
  for (int i = 0; i < data.nVertices; ++i) {
    auto vh = mesh_.add_vertex(
        Mesh::Point(data.uvs[i][0], data.uvs[i][1], 0.0));
    vhs.push_back(vh);
  }

  // Add faces
  for (int i = 0; i < data.nFaces; ++i) {
    mesh_.add_face(vhs[data.faces[i][0]], vhs[data.faces[i][1]],
                   vhs[data.faces[i][2]]);
  }

  // Assign class IDs
  for (int i = 0; i < data.nVertices; ++i) {
    mesh_.property(v_class_, vhs[i]) = data.class_ids[i];
  }

  // Copy cached init data
  init_cage_corners_ = data.cage_corners;
  init_disk_logu_ = data.disk_logu;

  // Load segments directly
  segments_.resize(data.segments.size());
  for (size_t i = 0; i < data.segments.size(); ++i) {
    segments_[i] = data.segments[i];
  }
  v_seg_ = data.v_seg;

  // Init per-vertex arrays
  boundary_vpair_.assign(mesh_.n_vertices(), OpenMesh::VertexHandle());
  is_corner_vertex_.assign(mesh_.n_vertices(), 0);
  edge_version_.assign(mesh_.n_edges(), 0);
}

void ParaMg::buildConeClassSet() {
  cone_classes_.clear();
  std::vector<int> classIds(mesh_.n_vertices());
  for (auto v : mesh_.vertices())
    classIds[v.idx()] = mesh_.property(v_class_, v);
  for (int disk_vid : init_cage_corners_) {
    if (disk_vid < 0 || disk_vid >= (int)classIds.size()) continue;
    cone_classes_.insert(classIds[disk_vid]);
  }
}

void ParaMg::buildPlaneQuadricsFromDisk() {
  vertex_quadric_.assign(mesh_.n_vertices(), Eigen::Matrix3d::Zero());
  const auto& u = init_disk_logu_;

  // Compute adaptive beta from mean |du|
  double sum_du = 0.0;
  int edge_count = 0;
  for (auto e : mesh_.edges()) {
    if (mesh_.status(e).deleted()) continue;
    auto he = mesh_.halfedge_handle(e, 0);
    auto va = mesh_.from_vertex_handle(he);
    auto vb = mesh_.to_vertex_handle(he);
    if (va.idx() < (int)u.size() && vb.idx() < (int)u.size()) {
      sum_du += std::abs(u[va.idx()] - u[vb.idx()]);
      edge_count++;
    }
  }
  double mean_du = (edge_count > 0) ? (sum_du / edge_count) : 1.0;
  double BETA = (mean_du > 1e-10) ? (1.0 / mean_du) : 1.0;

  for (auto f : mesh_.faces()) {
    if (mesh_.status(f).deleted()) continue;
    std::array<OpenMesh::VertexHandle, 3> vs;
    int k = 0;
    for (auto fv : mesh_.fv_range(f)) {
      if (k < 3) vs[k++] = fv;
    }
    if (k != 3) continue;

    const Mesh::Point p0 = mesh_.point(vs[0]);
    const Mesh::Point p1 = mesh_.point(vs[1]);
    const Mesh::Point p2 = mesh_.point(vs[2]);

    auto addEdgeLine = [&](OpenMesh::VertexHandle a, OpenMesh::VertexHandle b,
                           const Mesh::Point& pa, const Mesh::Point& pb) {
      const Eigen::Vector3d l = lineFromTwoPoints2D(pa, pb);
      if (l.squaredNorm() < 1e-30) return;
      double ubar = 0.5 * (u[a.idx()] + u[b.idx()]);
      double w_conformal = std::exp(-2.0 * ubar);
      double du = std::abs(u[a.idx()] - u[b.idx()]);
      double w_gradient = 1.0 + BETA * du;
      double w = w_conformal * w_gradient;
      const Eigen::Matrix3d Q = w * l * l.transpose();
      vertex_quadric_[a.idx()] += Q;
      vertex_quadric_[b.idx()] += Q;
    };

    addEdgeLine(vs[0], vs[1], p0, p1);
    addEdgeLine(vs[1], vs[2], p1, p2);
    addEdgeLine(vs[2], vs[0], p2, p0);
  }
}

void ParaMg::buildBoundaryMultiplicityCache() {
  class_boundary_mult_.clear();
  class_boundary_verts_.clear();
  for (auto v : mesh_.vertices()) {
    if (mesh_.status(v).deleted()) continue;
    if (!mesh_.is_boundary(v)) continue;
    const int cid = mesh_.property(v_class_, v);
    class_boundary_mult_[cid]++;
    class_boundary_verts_[cid].insert(v.idx());
  }
}

int ParaMg::boundaryMultiplicity(int class_id) const {
  auto it = class_boundary_mult_.find(class_id);
  return (it == class_boundary_mult_.end()) ? 0 : it->second;
}

void ParaMg::buildCornerVertexFlags() {
  is_corner_vertex_.assign(mesh_.n_vertices(), 0);
  for (int disk_vid : init_cage_corners_) {
    if (disk_vid < 0 || disk_vid >= (int)mesh_.n_vertices()) continue;
    is_corner_vertex_[disk_vid] = 1;
  }
}

void ParaMg::buildBoundaryVertexPairs() {
  boundary_vpair_.assign(mesh_.n_vertices(), OpenMesh::VertexHandle());
  std::unordered_map<int, std::vector<OpenMesh::VertexHandle>> byClass;
  byClass.reserve(class_boundary_mult_.size());
  for (auto v : mesh_.vertices()) {
    if (mesh_.status(v).deleted()) continue;
    if (!mesh_.is_boundary(v)) continue;
    const int cid = mesh_.property(v_class_, v);
    if (isConeClass(cid)) continue;
    if (boundaryMultiplicity(cid) != 2) continue;
    byClass[cid].push_back(v);
  }
  for (auto& kv : byClass) {
    auto& vec = kv.second;
    if (vec.size() != 2) continue;
    boundary_vpair_[vec[0].idx()] = vec[1];
    boundary_vpair_[vec[1].idx()] = vec[0];
  }
}

void ParaMg::updateBoundaryCachesAfterMerge(int classA, int classB) {
  (void)classB;
  class_boundary_mult_.erase(classA);
  class_boundary_verts_.erase(classA);
}

void ParaMg::accumulateBoundaryQuadrics() {
  const size_t n = mesh_.n_vertices();
  std::vector<Eigen::Matrix3d> delta_Q(n, Eigen::Matrix3d::Zero());

  for (auto v : mesh_.vertices()) {
    if (mesh_.status(v).deleted()) continue;
    if (!mesh_.is_boundary(v)) continue;
    const int cid = mesh_.property(v_class_, v);
    if (isConeClass(cid)) continue;
    if (boundaryMultiplicity(cid) != 2) continue;
    if ((size_t)v.idx() >= boundary_vpair_.size()) continue;
    const auto v_mate = boundary_vpair_[v.idx()];
    if (!v_mate.is_valid() || mesh_.status(v_mate).deleted()) continue;
    const int sid =
        (v.idx() >= 0 && v.idx() < (int)v_seg_.size()) ? v_seg_[v.idx()] : -1;
    if (sid < 0 || sid >= (int)segments_.size()) continue;
    const Eigen::Matrix3d& Hinv = segments_[sid].Hinv_ref_to_mate;
    delta_Q[v.idx()] = Hinv.transpose() * vertex_quadric_[v_mate.idx()] * Hinv;
  }
  for (auto v : mesh_.vertices()) {
    if (mesh_.status(v).deleted()) continue;
    vertex_quadric_[v.idx()] += delta_Q[v.idx()];
  }
}

// ========================================================================
// Locator system
// ========================================================================

void ParaMg::initLocators() {
  initial_classes_ = active_classes_;
  class_to_row_.clear();
  class_to_row_.reserve(initial_classes_.size());
  for (int i = 0; i < (int)initial_classes_.size(); ++i)
    class_to_row_[initial_classes_[i]] = i;

  const int n_classes = (int)initial_classes_.size();
  locators_.resize(n_classes);
  face_rows_.clear();

  std::unordered_map<int, OpenMesh::VertexHandle> class_rep;
  class_rep.reserve(n_classes);
  for (auto v : mesh_.vertices()) {
    if (mesh_.status(v).deleted()) continue;
    const int cid = mesh_.property(v_class_, v);
    if (class_rep.find(cid) == class_rep.end()) class_rep[cid] = v;
  }

  int init_count = 0;
  for (int row = 0; row < n_classes; ++row) {
    const int cid = initial_classes_[row];
    auto it = class_rep.find(cid);
    if (it == class_rep.end()) {
      locators_[row].fid = OpenMesh::FaceHandle();
      locators_[row].w = Eigen::Vector3d(1, 0, 0);
      continue;
    }
    const auto v = it->second;
    OpenMesh::FaceHandle best_fid;
    Eigen::Vector3d best_w;
    bool found = false;
    for (auto f : mesh_.vf_range(v)) {
      if (mesh_.status(f).deleted()) continue;
      std::array<OpenMesh::VertexHandle, 3> fvs;
      int k = 0;
      for (auto fv : mesh_.fv_range(f)) {
        if (k < 3) fvs[k++] = fv;
      }
      if (k != 3) continue;
      if (std::abs(signedArea2D(mesh_.point(fvs[0]), mesh_.point(fvs[1]),
                                mesh_.point(fvs[2]))) < 1e-12)
        continue;
      best_fid = f;
      if (v == fvs[0])
        best_w = Eigen::Vector3d(1, 0, 0);
      else if (v == fvs[1])
        best_w = Eigen::Vector3d(0, 1, 0);
      else
        best_w = Eigen::Vector3d(0, 0, 1);
      found = true;
      break;
    }
    if (!found) {
      locators_[row].fid = OpenMesh::FaceHandle();
      locators_[row].w = Eigen::Vector3d(1, 0, 0);
      continue;
    }
    locators_[row].fid = best_fid;
    locators_[row].w = best_w;
    face_rows_[best_fid.idx()].insert(row);
    init_count++;
  }
}

bool ParaMg::findInPatch(const Mesh::Point& p_ref,
                         const std::vector<PatchTri>& patch,
                         OpenMesh::FaceHandle& out_fid,
                         Eigen::Vector3d& out_w) const {
  constexpr double eps = 1e-12;
  constexpr double inside_eps = 1e-6;
  for (const auto& tri : patch) {
    const double den = signedArea2D(tri.p[0], tri.p[1], tri.p[2]);
    if (std::abs(den) <= eps) continue;
    const double w0 = signedArea2D(p_ref, tri.p[1], tri.p[2]) / den;
    const double w1 = signedArea2D(p_ref, tri.p[2], tri.p[0]) / den;
    const double w2 = 1.0 - w0 - w1;
    if (w0 >= -inside_eps && w1 >= -inside_eps && w2 >= -inside_eps) {
      out_fid = tri.fid;
      out_w = Eigen::Vector3d(w0, w1, w2);
      return true;
    }
  }
  return false;
}

void ParaMg::buildCollapsePatches(
    OpenMesh::VertexHandle v_ref1, OpenMesh::VertexHandle v_ref2,
    OpenMesh::VertexHandle v_mate1, OpenMesh::VertexHandle v_mate2, int seg_id,
    const std::unordered_set<int>& face_ids,
    std::vector<PatchTri>& patch) const {
  patch.clear();
  const Eigen::Matrix3d* H = nullptr;
  if (seg_id >= 0 && seg_id < (int)segments_.size())
    H = &segments_[seg_id].H_mate_to_ref;

  auto isMate = [&](OpenMesh::FaceHandle f) -> bool {
    for (auto fv : mesh_.fv_range(f)) {
      if ((v_mate1.is_valid() && fv == v_mate1) ||
          (v_mate2.is_valid() && fv == v_mate2))
        return true;
    }
    return false;
  };

  for (int fid : face_ids) {
    OpenMesh::FaceHandle f(fid);
    if (!f.is_valid() || mesh_.status(f).deleted()) continue;
    bool is_m = isMate(f);
    PatchTri tri;
    tri.fid = f;
    tri.is_mate = is_m;
    int k = 0;
    for (auto fv : mesh_.fv_range(f)) {
      if (k >= 3) break;
      tri.v[k] = fv;
      if (is_m && H)
        tri.p[k] = applyRigid(*H, mesh_.point(fv));
      else
        tri.p[k] = mesh_.point(fv);
      ++k;
    }
    if (k == 3 && std::abs(signedArea2D(tri.p[0], tri.p[1], tri.p[2])) > 1e-12)
      patch.push_back(tri);
  }
}

void ParaMg::updateLocatorsAfterCollapse(
    const std::vector<PatchTri>& old_patch,
    const std::vector<PatchTri>& new_patch) {
  std::unordered_set<int> rows_to_update;
  for (const auto& tri : old_patch) {
    auto it = face_rows_.find(tri.fid.idx());
    if (it != face_rows_.end())
      for (int row : it->second) rows_to_update.insert(row);
  }
  if (rows_to_update.empty()) return;

  std::unordered_map<int, const PatchTri*> old_map;
  for (const auto& tri : old_patch) old_map[tri.fid.idx()] = &tri;

  for (int row : rows_to_update) {
    if (row < 0 || row >= (int)locators_.size()) continue;
    Locator& loc = locators_[row];
    if (!loc.fid.is_valid()) continue;
    auto it = old_map.find(loc.fid.idx());
    if (it == old_map.end()) continue;
    const PatchTri* old_tri = it->second;

    const Mesh::Point p_old_ref = old_tri->p[0] * loc.w[0] +
                                  old_tri->p[1] * loc.w[1] +
                                  old_tri->p[2] * loc.w[2];
    face_rows_[loc.fid.idx()].erase(row);

    OpenMesh::FaceHandle new_fid;
    Eigen::Vector3d new_w;
    if (findInPatch(p_old_ref, new_patch, new_fid, new_w) &&
        new_fid.is_valid()) {
      loc.fid = new_fid;
      loc.w = new_w;
      face_rows_[new_fid.idx()].insert(row);
    } else {
      // Fallback: closest triangle
      double min_dist = std::numeric_limits<double>::max();
      OpenMesh::FaceHandle best_fid;
      Eigen::Vector3d best_w;
      for (const auto& tri : new_patch) {
        const double den = signedArea2D(tri.p[0], tri.p[1], tri.p[2]);
        if (std::abs(den) <= 1e-12) continue;
        double w0 = signedArea2D(p_old_ref, tri.p[1], tri.p[2]) / den;
        double w1 = signedArea2D(p_old_ref, tri.p[2], tri.p[0]) / den;
        double w2 = 1.0 - w0 - w1;
        double cw0 = std::max(0.0, std::min(1.0, w0));
        double cw1 = std::max(0.0, std::min(1.0, w1));
        double cw2 = std::max(0.0, std::min(1.0, w2));
        double sum = cw0 + cw1 + cw2;
        if (sum < 1e-12) continue;
        double nw0 = cw0 / sum, nw1 = cw1 / sum, nw2 = cw2 / sum;
        Mesh::Point cl = tri.p[0] * nw0 + tri.p[1] * nw1 + tri.p[2] * nw2;
        double dx = p_old_ref[0] - cl[0], dy = p_old_ref[1] - cl[1];
        double dist = dx * dx + dy * dy;
        if (dist < min_dist) {
          min_dist = dist;
          best_fid = tri.fid;
          best_w = Eigen::Vector3d(nw0, nw1, nw2);
        }
      }
      if (best_fid.is_valid()) {
        loc.fid = best_fid;
        loc.w = best_w;
        face_rows_[best_fid.idx()].insert(row);
      } else {
        loc.fid = OpenMesh::FaceHandle();
      }
    }
  }
}

ParaMg::SpMat ParaMg::assembleProlongation() const {
  std::unordered_map<int, int> coarse_col;
  for (int j = 0; j < (int)active_classes_.size(); ++j)
    coarse_col[active_classes_[j]] = j;

  const int n_fine = (int)initial_classes_.size();
  const int n_coarse = (int)active_classes_.size();
  std::vector<Eigen::Triplet<double>> T;
  T.reserve(n_fine * 3);

  for (int row = 0; row < n_fine; ++row) {
    const auto& loc = locators_[row];
    OpenMesh::FaceHandle f = loc.fid;
    if (!f.is_valid() || mesh_.status(f).deleted()) {
      const int fine_cid = initial_classes_[row];
      auto it = coarse_col.find(fine_cid);
      if (it != coarse_col.end())
        T.emplace_back(row, it->second, 1.0);
      else if (!active_classes_.empty())
        T.emplace_back(row, 0, 1.0);
      continue;
    }
    std::array<OpenMesh::VertexHandle, 3> v;
    int k = 0;
    for (auto fv : mesh_.fv_range(f)) v[k++] = fv;
    for (int i = 0; i < 3; i++) {
      int cid = mesh_.property(v_class_, v[i]);
      auto it = coarse_col.find(cid);
      if (it != coarse_col.end()) T.emplace_back(row, it->second, loc.w[i]);
    }
  }
  SpMat P(n_fine, n_coarse);
  P.setFromTriplets(T.begin(), T.end());
  return P;
}

// ========================================================================
// Class management
// ========================================================================

void ParaMg::rebuildActiveClassList() {
  active_class_set_.clear();
  for (auto v : mesh_.vertices()) {
    if (mesh_.status(v).deleted()) continue;
    active_class_set_.insert(mesh_.property(v_class_, v));
  }
  active_classes_.assign(active_class_set_.begin(), active_class_set_.end());
  std::sort(active_classes_.begin(), active_classes_.end());
}

void ParaMg::buildClassVerticesMap() {
  class_vertices_.clear();
  for (auto v : mesh_.vertices()) {
    if (mesh_.status(v).deleted()) continue;
    class_vertices_[mesh_.property(v_class_, v)].push_back(v.idx());
  }
}

void ParaMg::mergeClassLabels(int classA, int classB) {
  auto it = class_vertices_.find(classA);
  if (it == class_vertices_.end() || it->second.empty()) {
    active_class_set_.erase(classA);
    return;
  }
  for (int vidx : it->second) {
    OpenMesh::VertexHandle v(vidx);
    if (!v.is_valid() || mesh_.status(v).deleted()) continue;
    mesh_.property(v_class_, v) = classB;
    class_vertices_[classB].push_back(vidx);
  }
  it->second.clear();
  class_vertices_.erase(it);
  active_class_set_.erase(classA);
}

int ParaMg::nextTargetCount(int current, double ratio) {
  int target = (int)std::floor(current * ratio);
  if (target < 2) target = 2;
  if (target >= current) target = current - 1;
  return target;
}

// ========================================================================
// Geometry
// ========================================================================

double ParaMg::signedArea2D(const Mesh::Point& A, const Mesh::Point& B,
                            const Mesh::Point& C) {
  return (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]);
}

Mesh::Point ParaMg::applyRigid(const Eigen::Matrix3d& H,
                               const Mesh::Point& p2d) {
  Eigen::Vector3d x(p2d[0], p2d[1], 1.0);
  Eigen::Vector3d y = H * x;
  return Mesh::Point(y.x(), y.y(), 0.0);
}

bool ParaMg::isCornerVertex(OpenMesh::VertexHandle v) const {
  if (!v.is_valid() || mesh_.status(v).deleted()) return true;
  if (!mesh_.is_boundary(v)) return false;
  if ((size_t)v.idx() < is_corner_vertex_.size() && is_corner_vertex_[v.idx()])
    return true;
  const int cid = mesh_.property(v_class_, v);
  if (isConeClass(cid)) return true;
  const int mult = boundaryMultiplicity(cid);
  if (mult == 2) return false;
  if (mult == 1 && isFreeBoundaryVertex(v)) return false;
  return true;
}

bool ParaMg::isFreeBoundaryVertex(OpenMesh::VertexHandle v) const {
  if (!v.is_valid()) return false;
  int seg = (v.idx() >= 0 && v.idx() < (int)v_seg_.size()) ? v_seg_[v.idx()]
                                                             : -1;
  if (seg < 0 || seg >= (int)segments_.size()) return false;
  return segments_[seg].is_free_boundary;
}

// ========================================================================
// Flip checks
// ========================================================================

bool ParaMg::moveWouldFlip(OpenMesh::VertexHandle v,
                           const Mesh::Point& newpos) const {
  constexpr double eps = 1e-12;
  if (!v.is_valid() || mesh_.status(v).deleted()) return true;
  for (auto f : mesh_.vf_range(v)) {
    if (mesh_.status(f).deleted()) continue;
    std::array<OpenMesh::VertexHandle, 3> vs;
    int k = 0;
    for (auto fv : mesh_.fv_range(f)) {
      if (k < 3) vs[k++] = fv;
    }
    if (k != 3) continue;
    Mesh::Point A = mesh_.point(vs[0]);
    Mesh::Point B = mesh_.point(vs[1]);
    Mesh::Point C = mesh_.point(vs[2]);
    double area_old = signedArea2D(A, B, C);
    if (vs[0] == v) A = newpos;
    if (vs[1] == v) B = newpos;
    if (vs[2] == v) C = newpos;
    double area_new = signedArea2D(A, B, C);
    if (std::abs(area_new) <= eps || area_old * area_new < 0.0) return true;
  }
  return false;
}

bool ParaMg::edgeNeighborhoodHasConsistentOrientation(
    OpenMesh::EdgeHandle e) const {
  constexpr double eps = 1e-12;
  if (!e.is_valid() || mesh_.status(e).deleted()) return false;
  const auto v0 = mesh_.to_vertex_handle(mesh_.halfedge_handle(e, 0));
  const auto v1 = mesh_.to_vertex_handle(mesh_.halfedge_handle(e, 1));
  if (!v0.is_valid() || !v1.is_valid()) return false;
  if (mesh_.status(v0).deleted() || mesh_.status(v1).deleted()) return false;
  std::unordered_set<int> fids;
  for (auto f : mesh_.vf_range(v0))
    if (!mesh_.status(f).deleted()) fids.insert(f.idx());
  for (auto f : mesh_.vf_range(v1))
    if (!mesh_.status(f).deleted()) fids.insert(f.idx());
  if (fids.empty()) return false;
  int pos = 0, neg = 0;
  for (int fid : fids) {
    OpenMesh::FaceHandle f(fid);
    std::array<OpenMesh::VertexHandle, 3> vs;
    int k = 0;
    for (auto fv : mesh_.fv_range(f)) {
      if (k < 3) vs[k++] = fv;
    }
    if (k != 3) continue;
    double area = signedArea2D(mesh_.point(vs[0]), mesh_.point(vs[1]),
                               mesh_.point(vs[2]));
    if (area > eps) pos++;
    else if (area < -eps) neg++;
  }
  return (pos == 0 || neg == 0) && (pos + neg > 0);
}

bool ParaMg::collapseWouldFlip(OpenMesh::HalfedgeHandle heh,
                               const Mesh::Point& newpos) const {
  constexpr double eps = 1e-12;
  if (!heh.is_valid()) return true;
  const auto v_from = mesh_.from_vertex_handle(heh);
  const auto v_to = mesh_.to_vertex_handle(heh);
  if (!v_from.is_valid() || !v_to.is_valid()) return true;

  auto shouldSkip = [&](OpenMesh::FaceHandle f) -> bool {
    if (!f.is_valid() || mesh_.status(f).deleted()) return true;
    bool hf = false, ht = false;
    for (auto fv : mesh_.fv_range(f)) {
      if (fv == v_from) hf = true;
      if (fv == v_to) ht = true;
    }
    return hf && ht;
  };

  std::unordered_set<int> fids;
  for (auto f : mesh_.vf_range(v_from)) fids.insert(f.idx());
  for (auto f : mesh_.vf_range(v_to)) fids.insert(f.idx());

  for (int fid : fids) {
    OpenMesh::FaceHandle f(fid);
    if (shouldSkip(f)) continue;
    std::array<OpenMesh::VertexHandle, 3> vs;
    int k = 0;
    for (auto fv : mesh_.fv_range(f)) {
      if (k < 3) vs[k++] = fv;
    }
    if (k != 3) continue;
    Mesh::Point A = mesh_.point(vs[0]);
    Mesh::Point B = mesh_.point(vs[1]);
    Mesh::Point C = mesh_.point(vs[2]);
    double area_old = signedArea2D(A, B, C);
    if (vs[0] == v_from || vs[0] == v_to) A = newpos;
    if (vs[1] == v_from || vs[1] == v_to) B = newpos;
    if (vs[2] == v_from || vs[2] == v_to) C = newpos;
    double area_new = signedArea2D(A, B, C);
    if (std::abs(area_new) <= eps || area_old * area_new < 0.0) return true;
  }
  return false;
}

// ========================================================================
// Energy
// ========================================================================

double ParaMg::quadricCostAt(const Eigen::Matrix3d& Q,
                             const Mesh::Point& p2d) {
  Eigen::Vector3d p(p2d[0], p2d[1], 1.0);
  return p.transpose() * Q * p;
}

double ParaMg::edgeCost(OpenMesh::EdgeHandle e) const {
  constexpr double INF = std::numeric_limits<double>::infinity();
  if (!e.is_valid() || mesh_.status(e).deleted()) return INF;
  const auto he0 = mesh_.halfedge_handle(e, 0);
  const auto he1 = mesh_.halfedge_handle(e, 1);
  const auto v0 = mesh_.to_vertex_handle(he0);
  const auto v1 = mesh_.to_vertex_handle(he1);
  if (!v0.is_valid() || !v1.is_valid()) return INF;
  if (mesh_.status(v0).deleted() || mesh_.status(v1).deleted()) return INF;

  const int c0 = mesh_.property(v_class_, v0);
  const int c1 = mesh_.property(v_class_, v1);
  if (c0 == c1) return INF;

  const bool b0 = mesh_.is_boundary(v0);
  const bool b1 = mesh_.is_boundary(v1);
  const Mesh::Point p0 = mesh_.point(v0);
  const Mesh::Point p1 = mesh_.point(v1);
  const Mesh::Point p_mid = (p0 + p1) * 0.5;

  // Case 1: interior–interior
  if (!b0 && !b1) {
    return quadricCostAt(vertex_quadric_[v0.idx()] + vertex_quadric_[v1.idx()],
                         p_mid);
  }

  // Case 2: interior–boundary
  if (b0 ^ b1) {
    const auto vb = b0 ? v0 : v1;
    const auto vi = b0 ? v1 : v0;
    if (isCornerVertex(vb)) return INF;
    if ((size_t)vb.idx() >= boundary_vpair_.size()) return INF;
    const auto vb_p = boundary_vpair_[vb.idx()];
    if (!vb_p.is_valid() || mesh_.status(vb_p).deleted()) return INF;
    int sid = (vb.idx() >= 0 && vb.idx() < (int)v_seg_.size())
                  ? v_seg_[vb.idx()]
                  : -1;
    if (sid < 0 || sid >= (int)segments_.size()) return INF;
    return quadricCostAt(
        vertex_quadric_[vi.idx()] + vertex_quadric_[vb.idx()], p_mid);
  }

  // Both boundary
  if (!mesh_.is_boundary(e)) return INF;
  if (isCornerVertex(v0) || isCornerVertex(v1)) return INF;
  int seg0 = (v0.idx() >= 0 && v0.idx() < (int)v_seg_.size())
                 ? v_seg_[v0.idx()]
                 : -1;
  int seg1 = (v1.idx() >= 0 && v1.idx() < (int)v_seg_.size())
                 ? v_seg_[v1.idx()]
                 : -1;
  if (seg0 < 0 || seg0 != seg1 || seg0 >= (int)segments_.size()) return INF;

  // Boundary Case: real mesh boundary, no seam mate
  if (segments_[seg0].is_free_boundary) {
    return quadricCostAt(
        vertex_quadric_[v0.idx()] + vertex_quadric_[v1.idx()], p_mid);
  }

  // Case 3: boundary–boundary (seam paired collapse)
  if ((size_t)v0.idx() >= boundary_vpair_.size() ||
      (size_t)v1.idx() >= boundary_vpair_.size())
    return INF;
  const auto v0p = boundary_vpair_[v0.idx()];
  const auto v1p = boundary_vpair_[v1.idx()];
  if (!v0p.is_valid() || !v1p.is_valid()) return INF;
  if (mesh_.status(v0p).deleted() || mesh_.status(v1p).deleted()) return INF;
  return quadricCostAt(vertex_quadric_[v0.idx()] + vertex_quadric_[v1.idx()],
                       p_mid);
}

// ========================================================================
// tryOneCollapse
// ========================================================================

bool ParaMg::tryOneCollapse() {
  OpenMesh::EdgeHandle e;
  while (!heap_.empty()) {
    const EdgeKey key = heap_.top();
    heap_.pop();
    if (!key.eh.is_valid() || mesh_.status(key.eh).deleted()) continue;
    if (key.version != edge_version_[key.eh.idx()]) continue;
    e = key.eh;
    break;
  }
  if (!e.is_valid()) return false;
  if (!edgeNeighborhoodHasConsistentOrientation(e)) return false;

  const auto he0 = mesh_.halfedge_handle(e, 0);
  const auto he1 = mesh_.halfedge_handle(e, 1);
  const auto a = mesh_.to_vertex_handle(he0);
  const auto b = mesh_.to_vertex_handle(he1);
  if (!a.is_valid() || !b.is_valid()) return false;
  if (mesh_.status(a).deleted() || mesh_.status(b).deleted()) return false;

  const bool a_bnd = mesh_.is_boundary(a);
  const bool b_bnd = mesh_.is_boundary(b);

  OpenMesh::VertexHandle v_from, v_to;
  OpenMesh::HalfedgeHandle heh_ref, heh_mate;
  Mesh::Point p_mid_ref, p_mid_mate;
  int seg_id = -1;
  OpenMesh::VertexHandle kept_ref, kept_mate, removed_mate;
  int classA = -1, classB = -1;
  std::unordered_set<int> old_face_ids;

  auto setTemp = [&](OpenMesh::VertexHandle v, const Mesh::Point& p,
                     std::function<bool()> fn) -> bool {
    Mesh::Point old = mesh_.point(v);
    mesh_.set_point(v, p);
    bool ok = fn();
    mesh_.set_point(v, old);
    return ok;
  };
  auto collectFaces = [&](OpenMesh::VertexHandle v) {
    if (!v.is_valid() || mesh_.status(v).deleted()) return;
    for (auto f : mesh_.vf_range(v))
      if (!mesh_.status(f).deleted()) old_face_ids.insert(f.idx());
  };

  // ---- Case 1: interior–interior ----
  if (!a_bnd && !b_bnd) {
    Mesh::Point pmid = (mesh_.point(a) + mesh_.point(b)) * 0.5;
    auto try_he = [&](OpenMesh::HalfedgeHandle h) -> bool {
      if (!h.is_valid()) return false;
      auto u = mesh_.from_vertex_handle(h);
      auto v = mesh_.to_vertex_handle(h);
      if (!u.is_valid() || !v.is_valid()) return false;
      if (mesh_.status(u).deleted() || mesh_.status(v).deleted()) return false;
      if (mesh_.property(v_class_, u) == mesh_.property(v_class_, v))
        return false;
      if (collapseWouldFlip(h, pmid)) return false;
      if (!setTemp(v, pmid, [&] { return mesh_.is_collapse_ok(h); }))
        return false;
      heh_ref = h;
      v_from = u;
      v_to = v;
      p_mid_ref = pmid;
      return true;
    };
    if (!try_he(he0) && !try_he(he1)) return false;
    classA = mesh_.property(v_class_, v_from);
    classB = mesh_.property(v_class_, v_to);
    kept_ref = v_to;
    collectFaces(v_from);
    collectFaces(v_to);
  }
  // ---- Case 2: interior–boundary ----
  else if (a_bnd ^ b_bnd) {
    auto vb = a_bnd ? a : b;
    auto vi = a_bnd ? b : a;
    if (isCornerVertex(vb)) return false;
    if ((size_t)vb.idx() >= boundary_vpair_.size()) return false;
    auto vb_p = boundary_vpair_[vb.idx()];
    if (!vb_p.is_valid() || mesh_.status(vb_p).deleted()) return false;
    seg_id =
        (vb.idx() >= 0 && vb.idx() < (int)v_seg_.size()) ? v_seg_[vb.idx()]
                                                           : -1;
    if (seg_id < 0 || seg_id >= (int)segments_.size()) return false;
    heh_ref = mesh_.find_halfedge(vi, vb);
    if (!heh_ref.is_valid()) return false;
    v_from = vi;
    v_to = vb;
    kept_ref = vb;
    kept_mate = vb_p;
    p_mid_ref = (mesh_.point(vi) + mesh_.point(vb)) * 0.5;
    p_mid_mate = applyRigid(segments_[seg_id].Hinv_ref_to_mate, p_mid_ref);
    if (collapseWouldFlip(heh_ref, p_mid_ref)) return false;
    if (moveWouldFlip(vb_p, p_mid_mate)) return false;
    if (!setTemp(v_to, p_mid_ref,
                 [&] { return mesh_.is_collapse_ok(heh_ref); }))
      return false;
    classA = mesh_.property(v_class_, v_from);
    classB = mesh_.property(v_class_, v_to);
    if (classA == classB) return false;
    collectFaces(v_from);
    collectFaces(v_to);
    collectFaces(kept_mate);
  }
  // ---- Case 3 / Boundary Case ----
  else {
    if (!mesh_.is_boundary(e)) return false;
    heh_ref = mesh_.halfedge_handle(e, 0);
    if (!mesh_.is_boundary(heh_ref))
      heh_ref = mesh_.halfedge_handle(e, 1);
    if (!mesh_.is_boundary(heh_ref)) return false;
    v_from = mesh_.from_vertex_handle(heh_ref);
    v_to = mesh_.to_vertex_handle(heh_ref);
    if (isCornerVertex(v_from) || isCornerVertex(v_to)) return false;
    seg_id = (v_to.idx() >= 0 && v_to.idx() < (int)v_seg_.size())
                 ? v_seg_[v_to.idx()]
                 : -1;
    int seg_from = (v_from.idx() >= 0 && v_from.idx() < (int)v_seg_.size())
                       ? v_seg_[v_from.idx()]
                       : -1;
    if (seg_id < 0 || seg_id != seg_from || seg_id >= (int)segments_.size())
      return false;

    // Boundary Case: open boundary, no seam mate
    if (segments_[seg_id].is_free_boundary) {
      p_mid_ref = (mesh_.point(v_from) + mesh_.point(v_to)) * 0.5;
      if (collapseWouldFlip(heh_ref, p_mid_ref)) return false;
      if (!setTemp(v_to, p_mid_ref,
                   [&] { return mesh_.is_collapse_ok(heh_ref); }))
        return false;
      kept_ref = v_to;
      classA = mesh_.property(v_class_, v_from);
      classB = mesh_.property(v_class_, v_to);
      if (classA == classB) return false;
      collectFaces(v_from);
      collectFaces(v_to);
    }
    // Case 3: seam paired collapse
    else {
      if ((size_t)v_from.idx() >= boundary_vpair_.size() ||
          (size_t)v_to.idx() >= boundary_vpair_.size())
        return false;
      auto v_from_p = boundary_vpair_[v_from.idx()];
      auto v_to_p = boundary_vpair_[v_to.idx()];
      if (!v_from_p.is_valid() || !v_to_p.is_valid()) return false;
      if (mesh_.status(v_from_p).deleted() || mesh_.status(v_to_p).deleted())
        return false;
      heh_mate = mesh_.find_halfedge(v_from_p, v_to_p);
      if (!heh_mate.is_valid()) return false;
      kept_ref = v_to;
      kept_mate = v_to_p;
      removed_mate = v_from_p;
      p_mid_ref = (mesh_.point(v_from) + mesh_.point(v_to)) * 0.5;
      p_mid_mate = applyRigid(segments_[seg_id].Hinv_ref_to_mate, p_mid_ref);
      if (collapseWouldFlip(heh_ref, p_mid_ref)) return false;
      if (collapseWouldFlip(heh_mate, p_mid_mate)) return false;
      if (!setTemp(v_to, p_mid_ref,
                   [&] { return mesh_.is_collapse_ok(heh_ref); }))
        return false;
      if (!setTemp(v_to_p, p_mid_mate,
                   [&] { return mesh_.is_collapse_ok(heh_mate); }))
        return false;
      classA = mesh_.property(v_class_, v_from);
      classB = mesh_.property(v_class_, v_to);
      if (classA == classB) return false;
      collectFaces(v_from);
      collectFaces(v_to);
      collectFaces(v_from_p);
      collectFaces(v_to_p);
    }
  }

  if (classA < 0 || classB < 0) return false;

  // Old patch
  std::vector<PatchTri> old_patch;
  buildCollapsePatches(v_from, v_to, removed_mate, kept_mate, seg_id,
                       old_face_ids, old_patch);

  // Quadrics
  Eigen::Matrix3d Q_from = vertex_quadric_[v_from.idx()];
  Eigen::Matrix3d Q_to = vertex_quadric_[v_to.idx()];
  Eigen::Matrix3d Q_from_m = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d Q_to_m = Eigen::Matrix3d::Zero();
  OpenMesh::VertexHandle v_from_p, v_to_p;
  if (kept_mate.is_valid()) v_to_p = kept_mate;
  if (mesh_.is_boundary(v_from) &&
      (size_t)v_from.idx() < boundary_vpair_.size())
    v_from_p = boundary_vpair_[v_from.idx()];
  if (v_from_p.is_valid() && !mesh_.status(v_from_p).deleted())
    Q_from_m = vertex_quadric_[v_from_p.idx()];
  if (v_to_p.is_valid() && !mesh_.status(v_to_p).deleted())
    Q_to_m = vertex_quadric_[v_to_p.idx()];

  // Commit
  mesh_.set_point(v_to, p_mid_ref);
  if (kept_mate.is_valid()) mesh_.set_point(kept_mate, p_mid_mate);
  mesh_.collapse(heh_ref);
  if (heh_mate.is_valid()) mesh_.collapse(heh_mate);

  vertex_quadric_[v_to.idx()] = Q_to + Q_from;
  if (kept_mate.is_valid() && !heh_mate.is_valid()) {
    // Case 2: mate absorbs transformed Q_from
    const auto& H = segments_[seg_id].H_mate_to_ref;
    vertex_quadric_[kept_mate.idx()] += H.transpose() * Q_from * H;
  }
  if (heh_mate.is_valid() && kept_mate.is_valid()) {
    // Case 3: update mate quadric
    vertex_quadric_[kept_mate.idx()] = Q_to_m + Q_from_m;
  }

  mergeClassLabels(classA, classB);
  updateBoundaryCachesAfterMerge(classA, classB);

  // New patch
  std::vector<PatchTri> new_patch;
  std::unordered_set<int> new_fids;
  if (kept_ref.is_valid() && !mesh_.status(kept_ref).deleted())
    for (auto f : mesh_.vf_range(kept_ref))
      if (!mesh_.status(f).deleted()) new_fids.insert(f.idx());
  if (kept_mate.is_valid() && !mesh_.status(kept_mate).deleted())
    for (auto f : mesh_.vf_range(kept_mate))
      if (!mesh_.status(f).deleted()) new_fids.insert(f.idx());
  buildCollapsePatches(kept_ref, OpenMesh::VertexHandle(), kept_mate,
                       OpenMesh::VertexHandle(), seg_id, new_fids, new_patch);
  updateLocatorsAfterCollapse(old_patch, new_patch);

  updateHeapForAffectedEdges(v_to);
  if (kept_mate.is_valid() && !mesh_.status(kept_mate).deleted())
    updateHeapForAffectedEdges(kept_mate);
  return true;
}

// ========================================================================
// Heap
// ========================================================================

void ParaMg::buildHeapFromScratch() {
  heap_ = decltype(heap_)();
  if (edge_version_.size() < mesh_.n_edges())
    edge_version_.resize(mesh_.n_edges(), 0);
  for (auto e : mesh_.edges()) {
    if (mesh_.status(e).deleted()) continue;
    double c = edgeCost(e);
    if (!std::isfinite(c)) continue;
    heap_.push({e, c, edge_version_[e.idx()]});
  }
}

void ParaMg::updateHeapForAffectedEdges(OpenMesh::VertexHandle v) {
  if (!v.is_valid() || mesh_.status(v).deleted()) return;
  for (auto e : mesh_.ve_range(v)) {
    if (mesh_.status(e).deleted()) continue;
    edge_version_[e.idx()]++;
    double c = edgeCost(e);
    if (!std::isfinite(c)) continue;
    heap_.push({e, c, edge_version_[e.idx()]});
  }
}

// ========================================================================
// Prolongation smoothing
// ========================================================================

ParaMg::SpMat ParaMg::smoothProlongation(const SpMat& P, const SpMat& A,
                                         double omega) const {
  int n = (int)A.rows();
  Eigen::VectorXd Dinv(n);
  for (int i = 0; i < n; ++i) {
    double d = A.coeff(i, i);
    Dinv(i) = (std::abs(d) > 1e-15) ? (1.0 / d) : 0.0;
  }
  SpMat AP = A * P;
  SpMat DinvAP = AP;
  for (int k = 0; k < DinvAP.outerSize(); ++k)
    for (SpMat::InnerIterator it(DinvAP, k); it; ++it)
      it.valueRef() *= omega * Dinv(it.row());
  SpMat Ps = P - DinvAP;
  Eigen::VectorXd rowSums = Ps * Eigen::VectorXd::Ones(Ps.cols());
  for (int k = 0; k < Ps.outerSize(); ++k)
    for (SpMat::InnerIterator it(Ps, k); it; ++it) {
      double rs = rowSums(it.row());
      if (std::abs(rs) > 1e-15) it.valueRef() /= rs;
    }
  return Ps;
}

// ========================================================================
// Public API
// ========================================================================

std::vector<ParaMg::SpMat> ParaMg::computeProlongationPyramid(
    int min_classes) {
  rebuildActiveClassList();
  int current = (int)active_classes_.size();
  if (min_classes < 2) min_classes = 2;

  ColMajorSparseMatrix lap;
  if (smooth_) lap = MeshTools::Laplacian(original_mesh_);

  std::vector<SpMat> mats;
  int level_idx = 0;
  while (true) {
    int next = nextTargetCount(current, ratio_);
    if (next < min_classes || next >= current) break;

    if (debug_)
      std::cout << "[ParaMg::Pyramid] Level " << level_idx << ": " << current
                << " -> " << next << "\n";

    initLocators();
    buildClassVerticesMap();
    buildBoundaryMultiplicityCache();
    buildBoundaryVertexPairs();
    buildHeapFromScratch();

    while ((int)active_class_set_.size() > next) {
      if (!tryOneCollapse()) {
        if (heap_.empty()) break;
        continue;
      }
    }

    rebuildActiveClassList();

    SpMat P = assembleProlongation();

    // Fix orphaned zero-column classes
    {
      const int nc = (int)P.cols();
      std::vector<int> orphan_cols;
      for (int j = 0; j < nc; ++j) {
        bool has_nz = false;
        for (SpMat::InnerIterator it(P, j); it; ++it) {
          if (std::abs(it.value()) > 1e-15) { has_nz = true; break; }
        }
        if (!has_nz) orphan_cols.push_back(j);
      }
      if (!orphan_cols.empty()) {
        if (debug_)
          std::cout << "[ParaMg::Pyramid] Fixing " << orphan_cols.size()
                    << " orphaned zero-column classes at level " << level_idx
                    << "\n";
        std::unordered_set<int> orphan_cids;
        for (int j : orphan_cols) orphan_cids.insert(active_classes_[j]);
        for (int ocid : orphan_cids) {
          auto cv_it = class_vertices_.find(ocid);
          if (cv_it == class_vertices_.end()) continue;
          for (int vidx : cv_it->second) {
            OpenMesh::VertexHandle v(vidx);
            if (!v.is_valid() || mesh_.status(v).deleted()) continue;
            int best = -1;
            for (auto vv : mesh_.vv_range(v)) {
              if (mesh_.status(vv).deleted()) continue;
              int ncid = mesh_.property(v_class_, vv);
              if (ncid != ocid && active_class_set_.count(ncid) &&
                  !orphan_cids.count(ncid)) {
                best = ncid;
                break;
              }
            }
            if (best >= 0) {
              mesh_.property(v_class_, v) = best;
              class_vertices_[best].push_back(vidx);
            }
          }
          cv_it->second.clear();
          class_vertices_.erase(ocid);
          active_class_set_.erase(ocid);
        }
        rebuildActiveClassList();
        P = assembleProlongation();
      }
    }

    if (smooth_ && lap.rows() == P.rows()) {
      P = smoothProlongation(P, lap, 2.0 / 3.0);
      lap = SpMat(P.transpose()) * lap * P;
    }
    mats.push_back(P);

    int actual = (int)active_classes_.size();
    if (actual >= current) break;
    current = actual;
    level_idx++;
  }
  return mats;
}
