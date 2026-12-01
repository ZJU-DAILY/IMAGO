#ifndef HSGM_MATCHER_H_
#define HSGM_MATCHER_H_

#include <vector>
#include <utility>
#include <unordered_map>

#include "global.h"
#include "hypergraph.h"
#ifdef HSGM_USE_FAISS
#include "faiss_index.h"
#endif

namespace sgm {

struct Params {
  int k = 10;
  double tau_node = -2.0;
  double tau_edge = -2.0;
  double eps = 0.0;
  bool use_faiss = false;
  int cand_m = 200;
};

struct Embedding {
  Score raw = 0.0;
  std::vector<Vertex> vmap;
  std::vector<int> emap;
};

struct MatchResult {
  std::vector<Embedding> topk;
  long long node_count = 0;
  bool feasible = true;
  bool exact = true;
  double preprocess_ms = 0.0;
  double search_ms = 0.0;
  long long total_edge_cands = 0;
  Score root_bound = 0.0;
};

class Matcher {
 public:
  Matcher(const Hypergraph& query, const Hypergraph& data, const Params& p);
  MatchResult Run();

#ifdef HSGM_USE_FAISS

  void SetIndex(const FaissHyperIndex* idx) { index_ = idx; }
#endif

 private:
  void BuildCandidates();
  void BuildCandidatesFaiss();
  void BuildBounds();
  void BuildOrder();
  bool StructurallyCompatible(Vertex qm, Vertex dv) const {
#ifndef SGM_DISABLE_STRUCTURAL_FILTER
    const auto& required = q_.incident_arities(qm);
    const auto& available = g_.incident_arities(dv);
    if (available.size() < required.size()) return false;
    for (size_t i = 0; i < required.size(); ++i)
      if (available[i] < required[i]) return false;
#else
    (void)qm;
    (void)dv;
#endif
    return true;
  }

  Score NodeSim(Vertex qm, Vertex dv) const {
    return node_score_[qm][dv];
  }
  Score EdgeSim(int qhe, int dhe) const {
    return edge_score_[qhe][dhe];
  }
  double NodeCos(Vertex qm, Vertex dv) const {
    return dot(q_.node_emb(qm), g_.node_emb(dv), q_.node_dim());
  }
  double EdgeCos(int qhe, int dhe) const {
    return dot(q_.edge_emb(qhe), g_.edge_emb(dhe), q_.edge_dim());
  }

  void Search(int depth);
  using ScoredVertex = std::pair<Score, Vertex>;
  void AssignVertices(int depth, const std::vector<Vertex>& free,
                      const std::vector<std::vector<ScoredVertex>>& choices, int i);
  struct BoundChange { int qhe; Score previous; int previous_best; };
  bool RefreshFutureEdge(int qhe, std::vector<BoundChange>& changes);
  bool RefreshAfterEdgeUse(int dhe, int depth, std::vector<BoundChange>& changes);
  bool RefreshAfterVertexBind(Vertex qm, std::vector<BoundChange>& changes);
  void RestoreFutureBounds(const std::vector<BoundChange>& changes);
  bool RemainingVertexBound(const std::vector<Vertex>& free,
                            const std::vector<std::vector<ScoredVertex>>& choices,
                            int first) const;
  Score BoundSlack() const;
  void Record();
  Score Cut() const;
  Score RawOf(Score shifted) const {
    return shifted - (Score)(q_.n() + q_.num_edges());
  }

  const Hypergraph& q_;
  const Hypergraph& g_;
  Params p_;
  bool feasible_ = true;
#ifdef HSGM_USE_FAISS
  const FaissHyperIndex* index_ = nullptr;
#endif

  std::vector<std::vector<int>> cand_e_;
  std::vector<std::vector<char>> in_cand_v_;
  // Per-query scores: dense rows make the very common (query, data vertex)
  // lookup constant-time even when it is repeated throughout the DFS.
  std::vector<std::vector<Score>> node_score_;
  std::vector<std::vector<Score>> edge_score_;
  std::vector<Score> node_ub_;
  std::vector<Score> edge_ub_;
  std::vector<Score> future_edge_bound_;
  std::vector<int> future_edge_best_;

  std::vector<int> order_;
  // For shared-vertex edges, maps a data edge ID to its score-sorted position.
  std::vector<std::vector<int>> candidate_rank_;
#ifndef SGM_DISABLE_SUPPORT_CACHE
  // Structural support depends only on the mapped data vertices, not on
  // already-used data edges. At most |query edges|-1 candidates can be used
  // before matching any one future edge, so retaining the highest |query
  // edges| structural candidates suffices to recover its exact available max.
  struct MappedSetHash {
    size_t operator()(const std::vector<Vertex>& verts) const noexcept {
      size_t hash = 0x9e3779b97f4a7c15ULL;
      for (Vertex v : verts)
        hash ^= std::hash<Vertex>{}(v) + 0x9e3779b97f4a7c15ULL +
                (hash << 6) + (hash >> 2);
      return hash;
    }
  };
  std::vector<std::vector<int>> unbound_support_;
  std::vector<char> unbound_cached_;
  std::vector<std::unordered_map<Vertex, std::vector<int>>> single_support_;
  std::vector<std::unordered_map<std::vector<Vertex>, std::vector<int>, MappedSetHash>>
      multi_support_;
  size_t support_cache_entries_ = 0;
  size_t support_cache_ids_ = 0;
#endif
  std::vector<Vertex> vmap_;
  std::vector<Vertex> vused_;
  std::vector<int> emap_;
  std::vector<char> eused_;

  Score gscore_ = 0.0;
  Score rem_node_ub_ = 0.0;
  Score rem_edge_ub_ = 0.0;
  long long node_count_ = 0;

  struct HeapItem { Score s; std::vector<Vertex> vmap; std::vector<int> emap; };
  std::vector<HeapItem> heap_;
  void HeapPush(Score s);
};

}

#endif
