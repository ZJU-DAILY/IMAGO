#ifndef HSGM_HYPERGRAPH_H_
#define HSGM_HYPERGRAPH_H_

#include <cstddef>
#include <string>
#include <vector>

#include "global.h"

namespace sgm {

struct HEdgeInput {
  std::vector<int> verts;
  std::vector<double> emb;
};

// The caller owns the float buffers for the duration of BuildFrom().
struct HEdgeView {
  std::vector<int> verts;
  const float* emb = nullptr;
  size_t emb_size = 0;
};

class Hypergraph {
 public:
  Hypergraph() = default;
  explicit Hypergraph(const std::string& f) { Load(f); }

  void Load(const std::string& filename);
  void BuildFrom(int n, int node_dim, int edge_dim,
                 std::vector<double> node_emb,
                 const std::vector<HEdgeInput>& edges);
  void BuildFrom(int n, int node_dim, int edge_dim,
                 const float* node_emb, size_t node_emb_size,
                 const std::vector<HEdgeView>& edges);

  int n() const { return n_; }
  int num_edges() const { return (int)edges_.size(); }
  int node_dim() const { return node_dim_; }
  int edge_dim() const { return edge_dim_; }

  const float* node_emb(Vertex v) const { return &node_emb_[(size_t)v * node_dim_]; }
  const float* edge_emb(int h) const { return &edge_emb_[(size_t)h * edge_dim_]; }

  const std::vector<Vertex>& edge_verts(int h) const { return edges_[h]; }
  int edge_arity(int h) const { return (int)edges_[h].size(); }
  const std::vector<int>& incident(Vertex v) const { return incident_[v]; }
  int vertex_degree(Vertex v) const { return (int)incident_[v].size(); }
#ifndef SGM_DISABLE_STRUCTURAL_FILTER
  const std::vector<int>& incident_arities(Vertex v) const {
    return incident_arities_[v];
  }
#endif

  bool edge_contains(int h, Vertex v) const;

 private:
#ifndef SGM_DISABLE_STRUCTURAL_FILTER
  void BuildIncidentProfiles();
#endif
  int n_ = 0, node_dim_ = 0, edge_dim_ = 0;
  std::vector<float> node_emb_;
  std::vector<float> edge_emb_;
  std::vector<std::vector<Vertex>> edges_;
  std::vector<std::vector<int>> incident_;
#ifndef SGM_DISABLE_STRUCTURAL_FILTER
  // Descending arities of all incident hyperedges, counting distinct edge IDs.
  std::vector<std::vector<int>> incident_arities_;
#endif
};

}

#endif
