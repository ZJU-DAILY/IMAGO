#include "hypergraph.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>

namespace sgm {

namespace {
void l2_normalize(float* v, int dim) {
  double norm = 0.0;
  for (int i = 0; i < dim; ++i) norm += (double)v[i] * (double)v[i];
  norm = std::sqrt(norm);
  if (norm > 1e-12)
    for (int i = 0; i < dim; ++i) v[i] = (float)(v[i] / norm);
}
}

#ifndef SGM_DISABLE_STRUCTURAL_FILTER
void Hypergraph::BuildIncidentProfiles() {
  incident_arities_.assign(n_, {});
  for (Vertex v = 0; v < n_; ++v) {
    auto& profile = incident_arities_[v];
    profile.reserve(incident_[v].size());
    for (int h : incident_[v]) profile.push_back((int)edges_[h].size());
    std::sort(profile.begin(), profile.end(), std::greater<int>());
  }
}
#endif

void Hypergraph::BuildFrom(int n, int node_dim, int edge_dim,
                           std::vector<double> node_emb,
                           const std::vector<HEdgeInput>& edges) {
  n_ = n;
  node_dim_ = node_dim;
  edge_dim_ = edge_dim;

  node_emb_.assign((size_t)n_ * node_dim_, 0.0f);
  for (size_t i = 0; i < node_emb.size() && i < node_emb_.size(); ++i)
    node_emb_[i] = (float)node_emb[i];
  for (Vertex v = 0; v < n_; ++v) l2_normalize(&node_emb_[(size_t)v * node_dim_], node_dim_);

  int m = (int)edges.size();
  edges_.assign(m, {});
  edge_emb_.assign((size_t)m * edge_dim_, 0.0f);
  incident_.assign(n_, {});
  for (int h = 0; h < m; ++h) {
    std::vector<Vertex> vs(edges[h].verts.begin(), edges[h].verts.end());
    std::sort(vs.begin(), vs.end());
    vs.erase(std::unique(vs.begin(), vs.end()), vs.end());
    edges_[h] = vs;
    for (Vertex v : vs) incident_[v].push_back(h);
    float* dst = &edge_emb_[(size_t)h * edge_dim_];
    for (int d = 0; d < edge_dim_; ++d)
      dst[d] = (float)(d < (int)edges[h].emb.size() ? edges[h].emb[d] : 0.0);
    l2_normalize(dst, edge_dim_);
  }
#ifndef SGM_DISABLE_STRUCTURAL_FILTER
  BuildIncidentProfiles();
#endif
}

void Hypergraph::BuildFrom(int n, int node_dim, int edge_dim,
                           const float* node_emb, size_t node_emb_size,
                           const std::vector<HEdgeView>& edges) {
  n_ = n;
  node_dim_ = node_dim;
  edge_dim_ = edge_dim;

  node_emb_.assign((size_t)n_ * node_dim_, 0.0f);
  if (node_emb && node_emb_size)
    std::copy_n(node_emb, std::min(node_emb_size, node_emb_.size()), node_emb_.begin());
  for (Vertex v = 0; v < n_; ++v) l2_normalize(&node_emb_[(size_t)v * node_dim_], node_dim_);

  int m = (int)edges.size();
  edges_.assign(m, {});
  edge_emb_.assign((size_t)m * edge_dim_, 0.0f);
  incident_.assign(n_, {});
  for (int h = 0; h < m; ++h) {
    std::vector<Vertex> vs(edges[h].verts.begin(), edges[h].verts.end());
    std::sort(vs.begin(), vs.end());
    vs.erase(std::unique(vs.begin(), vs.end()), vs.end());
    edges_[h] = vs;
    for (Vertex v : vs) incident_[v].push_back(h);
    float* dst = &edge_emb_[(size_t)h * edge_dim_];
    if (edges[h].emb && edges[h].emb_size)
      std::copy_n(edges[h].emb, std::min(edges[h].emb_size, (size_t)edge_dim_), dst);
    l2_normalize(dst, edge_dim_);
  }
#ifndef SGM_DISABLE_STRUCTURAL_FILTER
  BuildIncidentProfiles();
#endif
}

void Hypergraph::Load(const std::string& filename) {
  std::ifstream fin(filename);
  if (!fin.is_open()) {
    std::cerr << "[hsgm] hypergraph file not found: " << filename << "\n";
    std::exit(EXIT_FAILURE);
  }
  std::string tok;
  int n, m, nd, ed;
  fin >> tok >> n >> m >> nd >> ed;
  std::vector<double> node_emb((size_t)n * nd, 0.0);
  std::vector<HEdgeInput> edges;
  edges.reserve(m);
  while (fin >> tok) {
    if (tok == "v") {
      int id;
      fin >> id;
      for (int d = 0; d < nd; ++d) fin >> node_emb[(size_t)id * nd + d];
    } else if (tok == "e") {
      int arity;
      fin >> arity;
      HEdgeInput he;
      he.verts.resize(arity);
      for (int i = 0; i < arity; ++i) fin >> he.verts[i];
      he.emb.resize(ed);
      for (int d = 0; d < ed; ++d) fin >> he.emb[d];
      edges.push_back(std::move(he));
    } else {
      std::string rest;
      std::getline(fin, rest);
    }
  }
  fin.close();
  BuildFrom(n, nd, ed, std::move(node_emb), edges);
}

bool Hypergraph::edge_contains(int h, Vertex v) const {
  const std::vector<Vertex>& vs = edges_[h];
  return std::binary_search(vs.begin(), vs.end(), v);
}

}
