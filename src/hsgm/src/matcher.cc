#include "matcher.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <limits>

#ifdef HSGM_USE_FAISS
#include <faiss/IndexFlat.h>
#endif

namespace {
inline double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}
}

namespace sgm {

Matcher::Matcher(const Hypergraph& query, const Hypergraph& data, const Params& p)
    : q_(query), g_(data), p_(p) {}

#ifdef HSGM_USE_FAISS

void Matcher::BuildCandidatesFaiss() {
  int qn = q_.n(), gn = g_.n(), qe = q_.num_edges(), ge = g_.num_edges();
  cand_e_.assign(qe, {});
  in_cand_v_.assign(qn, std::vector<char>(gn, 0));
  edge_score_.assign(qe, std::vector<Score>(ge, 0.0));
  node_score_.assign(qn, std::vector<Score>(gn, 0.0));

  const FaissHyperIndex* idx = index_;
  FaissHyperIndex* local = nullptr;
  if (!idx) { local = new FaissHyperIndex(g_); idx = local; }

  int me = std::min(p_.cand_m, ge);
  std::vector<faiss::idx_t> Ie;
  std::vector<float> De;
  if (qe > 0 && me > 0) idx->SearchEdges(qe, q_.edge_emb(0), me, Ie, De);
  for (int qhe = 0; qhe < qe; ++qhe) {
    int ar = q_.edge_arity(qhe);
    for (int r = 0; r < me; ++r) {
      faiss::idx_t dhe = Ie[(size_t)qhe * me + r];
      if (dhe < 0) continue;
      if (g_.edge_arity((int)dhe) < ar) continue;
      if ((double)De[(size_t)qhe * me + r] < p_.tau_edge) continue;
      edge_score_[qhe][(int)dhe] = EdgeCos(qhe, (int)dhe) + SIM_SHIFT;
      cand_e_[qhe].push_back((int)dhe);
    }
    if (cand_e_[qhe].empty()) feasible_ = false;
  }

  int mv = std::min(p_.cand_m, gn);
  std::vector<faiss::idx_t> Iv;
  std::vector<float> Dv;
  if (qn > 0 && mv > 0) idx->SearchVerts(qn, q_.node_emb(0), mv, Iv, Dv);
  for (Vertex qm = 0; qm < qn; ++qm) {
    bool any = false;
    for (int r = 0; r < mv; ++r) {
      faiss::idx_t dv = Iv[(size_t)qm * mv + r];
      if (dv < 0) continue;
      if ((double)Dv[(size_t)qm * mv + r] < p_.tau_node) continue;
      if (!StructurallyCompatible(qm, (Vertex)dv)) continue;
      node_score_[qm][(int)dv] = NodeCos(qm, (int)dv) + SIM_SHIFT;
      in_cand_v_[qm][dv] = 1;
      any = true;
    }
    if (q_.vertex_degree(qm) == 0 || !any) feasible_ = false;
  }
  delete local;
}
#else
void Matcher::BuildCandidatesFaiss() {}
#endif

void Matcher::BuildCandidates() {
  if (p_.use_faiss) {
#ifdef HSGM_USE_FAISS
    BuildCandidatesFaiss();
    return;
#endif

  }
  int qn = q_.n(), gn = g_.n(), qe = q_.num_edges(), ge = g_.num_edges();

  cand_e_.assign(qe, {});
  edge_score_.assign(qe, std::vector<Score>(ge, 0.0));
  std::vector<std::vector<std::pair<double, int>>> edge_cands(qe);
  // Visiting all query edges while each large data embedding is still hot in
  // cache avoids loading the whole data embedding matrix once per query edge.
  for (int dhe = 0; dhe < ge; ++dhe) {
    const int ar = g_.edge_arity(dhe);
    for (int qhe = 0; qhe < qe; ++qhe) {
      if (ar < q_.edge_arity(qhe)) continue;
      double c = EdgeCos(qhe, dhe);
      if (c < p_.tau_edge) continue;
      edge_score_[qhe][dhe] = c + SIM_SHIFT;
      edge_cands[qhe].push_back({c, dhe});
    }
  }
  for (int qhe = 0; qhe < qe; ++qhe) {
    auto& cands = edge_cands[qhe];
    std::sort(cands.begin(), cands.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    cand_e_[qhe].reserve(cands.size());
    for (auto& cd : cands) cand_e_[qhe].push_back(cd.second);
    if (cand_e_[qhe].empty()) feasible_ = false;
  }

  in_cand_v_.assign(qn, std::vector<char>(gn, 0));
  node_score_.assign(qn, std::vector<Score>(gn, 0.0));
  std::vector<char> any(qn, 0);
  for (Vertex dv = 0; dv < gn; ++dv) {
    for (Vertex qm = 0; qm < qn; ++qm) {
      if (!StructurallyCompatible(qm, dv)) continue;
      double c = NodeCos(qm, dv);
      if (c >= p_.tau_node) {
        in_cand_v_[qm][dv] = 1;
        node_score_[qm][dv] = c + SIM_SHIFT;
        any[qm] = 1;
      }
    }
  }
  for (Vertex qm = 0; qm < qn; ++qm)
    if (q_.vertex_degree(qm) == 0 || !any[qm]) feasible_ = false;
}

void Matcher::BuildBounds() {
  int qn = q_.n(), gn = g_.n(), qe = q_.num_edges();
  node_ub_.assign(qn, 0.0);
  for (Vertex qm = 0; qm < qn; ++qm) {
    Score best = NEG_INF;
    for (Vertex dv = 0; dv < gn; ++dv)
      if (in_cand_v_[qm][dv]) best = std::max(best, NodeSim(qm, dv));
    node_ub_[qm] = (best == NEG_INF) ? 0.0 : best;
  }
  edge_ub_.assign(qe, 0.0);
  future_edge_best_.assign(qe, NONE);
  for (int qhe = 0; qhe < qe; ++qhe) {
    Score best = NEG_INF;
    for (int dhe : cand_e_[qhe]) {
      Score score = EdgeSim(qhe, dhe);
      if (score > best) {
        best = score;
        future_edge_best_[qhe] = dhe;
      }
    }
    edge_ub_[qhe] = (best == NEG_INF) ? 0.0 : best;
  }
  future_edge_bound_ = edge_ub_;
#ifndef SGM_DISABLE_SUPPORT_CACHE
  unbound_support_.assign(qe, {});
  unbound_cached_.assign(qe, 0);
  single_support_.clear();
  single_support_.resize(qe);
  multi_support_.clear();
  multi_support_.resize(qe);
  support_cache_entries_ = 0;
  support_cache_ids_ = 0;
#endif
}

void Matcher::BuildOrder() {
  int qe = q_.num_edges();
  order_.clear();
  candidate_rank_.assign(qe, {});
  if (qe == 0) return;
  std::vector<char> placed(qe, 0);

  auto shared = [&](int a, int b) {
    const auto& A = q_.edge_verts(a);
    const auto& B = q_.edge_verts(b);
    int i = 0, j = 0, c = 0;
    while (i < (int)A.size() && j < (int)B.size()) {
      if (A[i] == B[j]) { ++c; ++i; ++j; }
      else if (A[i] < B[j]) ++i; else ++j;
    }
    return c;
  };

  int start = 0;
  for (int h = 1; h < qe; ++h)
    if (cand_e_[h].size() < cand_e_[start].size()) start = h;
  order_.push_back(start);
  placed[start] = 1;

  while ((int)order_.size() < qe) {
    int best = -1, best_share = -1;
    size_t best_cand = 0;
    for (int h = 0; h < qe; ++h) {
      if (placed[h]) continue;
      int sh = 0;
      for (int p : order_) sh = std::max(sh, shared(h, p));
      bool better = (best < 0) || (sh > best_share) ||
                    (sh == best_share && cand_e_[h].size() < best_cand);
      if (better) { best = h; best_share = sh; best_cand = cand_e_[h].size(); }
    }
    order_.push_back(best);
    placed[best] = 1;
  }

  std::vector<char> seen(q_.n(), 0);
  for (int qhe : order_) {
    bool shares_vertex = false;
    for (Vertex qm : q_.edge_verts(qhe))
      if (seen[qm]) { shares_vertex = true; break; }
    if (shares_vertex) {
      auto& rank = candidate_rank_[qhe];
      rank.assign(g_.num_edges(), -1);
      for (int i = 0; i < (int)cand_e_[qhe].size(); ++i)
        rank[cand_e_[qhe][i]] = i;
    }
    for (Vertex qm : q_.edge_verts(qhe)) seen[qm] = 1;
  }
}

void Matcher::HeapPush(Score s) {
  auto cmp = [](const HeapItem& a, const HeapItem& b) { return a.s > b.s; };
  if ((int)heap_.size() < p_.k) {
    heap_.push_back({s, vmap_, emap_});
    std::push_heap(heap_.begin(), heap_.end(), cmp);
  } else if (s > heap_.front().s) {
    std::pop_heap(heap_.begin(), heap_.end(), cmp);
    heap_.back() = {s, vmap_, emap_};
    std::push_heap(heap_.begin(), heap_.end(), cmp);
  }
}

Score Matcher::Cut() const {
  if (heap_.empty() || (int)heap_.size() < p_.k) return NEG_INF;
  return heap_.front().s * (1.0 + p_.eps);
}

void Matcher::Record() {

  for (Vertex m = 0; m < q_.n(); ++m) assert(vmap_[m] != NONE);
  for (int h = 0; h < q_.num_edges(); ++h) assert(emap_[h] != NONE);
  HeapPush(gscore_);
}

Score Matcher::BoundSlack() const {
  return 128.0 * std::numeric_limits<Score>::epsilon() *
         (q_.n() + q_.num_edges() + 1);
}

bool Matcher::RefreshFutureEdge(int qhe, std::vector<BoundChange>& changes) {
  // A query edge may still have no mapped vertices (disconnected components).
  // In that case its candidates are constrained only by data edge injectivity.
  const std::vector<int>* shortest = nullptr;
#ifndef SGM_DISABLE_SUPPORT_CACHE
  std::vector<Vertex> mapped;
#endif
  for (Vertex qm : q_.edge_verts(qhe)) {
    if (vmap_[qm] == NONE) continue;
#ifndef SGM_DISABLE_SUPPORT_CACHE
    mapped.push_back(vmap_[qm]);
#endif
    const auto& incident = g_.incident(vmap_[qm]);
    if (!shortest || incident.size() < shortest->size()) shortest = &incident;
  }

  Score best = NEG_INF;
  int best_edge = NONE;
#ifndef SGM_DISABLE_SUPPORT_CACHE
  std::sort(mapped.begin(), mapped.end());
  const std::vector<int>* top = nullptr;
  if (mapped.empty() && unbound_cached_[qhe]) {
    top = &unbound_support_[qhe];
  } else if (mapped.size() == 1) {
    auto it = single_support_[qhe].find(mapped[0]);
    if (it != single_support_[qhe].end()) top = &it->second;
  } else if (mapped.size() > 1) {
    auto it = multi_support_[qhe].find(mapped);
    if (it != multi_support_[qhe].end()) top = &it->second;
  }

  std::vector<int> computed;
  if (!top) {
    const int limit = q_.num_edges();
    auto consider = [&](int dhe) {
      // Used edges are intentionally ignored here: they change at every DFS
      // branch, whereas this structural support list is immutable per key.
      for (Vertex dv : mapped)
        if (!g_.edge_contains(dhe, dv)) return;
      const Score score = EdgeSim(qhe, dhe);
      auto pos = std::find_if(computed.begin(), computed.end(),
                              [&](int other) { return score > EdgeSim(qhe, other); });
      if ((int)computed.size() < limit || pos != computed.end()) {
        computed.insert(pos, dhe);
        if ((int)computed.size() > limit) computed.pop_back();
      }
    };
    if (shortest && !candidate_rank_[qhe].empty()) {
      const auto& rank = candidate_rank_[qhe];
      for (int dhe : *shortest)
        if (rank[dhe] >= 0) consider(dhe);
    } else {
      for (int dhe : cand_e_[qhe]) consider(dhe);
    }

    // Limit memo memory on broad graphs. A miss after the cap still computes
    // the full structural support and returns the same exact maximum.
    if (support_cache_entries_ < 32768 &&
        support_cache_ids_ + computed.size() <= 200000) {
      support_cache_ids_ += computed.size();
      ++support_cache_entries_;
      if (mapped.empty()) {
        unbound_support_[qhe] = std::move(computed);
        unbound_cached_[qhe] = 1;
        top = &unbound_support_[qhe];
      } else if (mapped.size() == 1) {
        top = &single_support_[qhe].emplace(mapped[0], std::move(computed))
                   .first->second;
      } else {
        top = &multi_support_[qhe].emplace(std::move(mapped), std::move(computed))
                   .first->second;
      }
    } else {
      top = &computed;
    }
  }
  // At most |query edges|-1 data edges are occupied while this qhe remains
  // unmatched, so the first available edge among the highest |query edges|
  // structural supports is the exact best available data edge.
  for (int dhe : *top) {
    if (!eused_[dhe]) {
      best = EdgeSim(qhe, dhe);
      best_edge = dhe;
      break;
    }
  }
#else
  auto consider = [&](int dhe) {
    if (eused_[dhe]) return;
    for (Vertex qm : q_.edge_verts(qhe)) {
      if (vmap_[qm] != NONE && !g_.edge_contains(dhe, vmap_[qm])) return;
    }
    Score score = EdgeSim(qhe, dhe);
    if (score > best) { best = score; best_edge = dhe; }
  };
  if (shortest && !candidate_rank_[qhe].empty()) {
    const auto& rank = candidate_rank_[qhe];
    for (int dhe : *shortest)
      if (rank[dhe] >= 0) consider(dhe);
  } else {
    for (int dhe : cand_e_[qhe]) consider(dhe);
  }
#endif
  if (best_edge == NONE) return false;

  changes.push_back({qhe, future_edge_bound_[qhe], future_edge_best_[qhe]});
  // Each independently scored future edge remains an upper bound. Leave a
  // rounding margin when updating the running sum by subtraction/addition.
  Score safe_best = best + BoundSlack();
  rem_edge_ub_ += safe_best - future_edge_bound_[qhe];
  future_edge_bound_[qhe] = safe_best;
  future_edge_best_[qhe] = best_edge;
  return true;
}

bool Matcher::RefreshAfterEdgeUse(int dhe, int depth,
                                  std::vector<BoundChange>& changes) {
  // Edges whose current maximum differs from 'dhe' still have their best
  // candidate available; only a maximum removed by injectivity needs work.
  for (int i = depth + 1; i < (int)order_.size(); ++i) {
    int qhe = order_[i];
    if (future_edge_best_[qhe] == dhe && !RefreshFutureEdge(qhe, changes))
      return false;
  }
  return true;
}

bool Matcher::RefreshAfterVertexBind(Vertex qm,
                                     std::vector<BoundChange>& changes) {
  for (int qhe : q_.incident(qm)) {
    if (emap_[qhe] == NONE && !RefreshFutureEdge(qhe, changes)) return false;
  }
  return true;
}

void Matcher::RestoreFutureBounds(const std::vector<BoundChange>& changes) {
  for (auto it = changes.rbegin(); it != changes.rend(); ++it) {
    rem_edge_ub_ += it->previous - future_edge_bound_[it->qhe];
    future_edge_bound_[it->qhe] = it->previous;
    future_edge_best_[it->qhe] = it->previous_best;
  }
}

bool Matcher::RemainingVertexBound(
    const std::vector<Vertex>& freev,
    const std::vector<std::vector<ScoredVertex>>& choices, int first) const {
  Score bound = gscore_ + rem_node_ub_ + rem_edge_ub_;
  for (int j = first; j < (int)freev.size(); ++j) {
    Score available_best = NEG_INF;
    for (const auto& choice : choices[j]) {
      if (vused_[choice.second] == NONE) {
        available_best = choice.first;
        break;
      }
    }
    if (available_best == NEG_INF) return false;
    bound += available_best - node_ub_[freev[j]];
  }
  return bound + BoundSlack() > Cut();
}

void Matcher::Search(int depth) {
  ++node_count_;
  if (gscore_ + rem_node_ub_ + rem_edge_ub_ <= Cut()) return;
  if (depth == (int)order_.size()) { Record(); return; }

  int qhe = order_[depth];
  // Default candidates are sorted by their true double-precision EdgeSim.
  // Binding this edge can only constrain the remaining edges and vertices, so
  // once even this optimistic bound loses, all lower-ranked edges lose too.
  const bool score_ordered = !p_.use_faiss && p_.eps >= 0.0;
  const Score edge_prefix_base = gscore_ + rem_node_ub_ +
                                 (rem_edge_ub_ - future_edge_bound_[qhe]);
  auto beyond_cut = [&](int dhe) {
    return score_ordered && (int)heap_.size() >= p_.k &&
           edge_prefix_base + EdgeSim(qhe, dhe) + BoundSlack() <= Cut();
  };
  auto try_edge = [&](int dhe) {
    if (eused_[dhe]) return;

    bool ok = true;
    for (Vertex qm : q_.edge_verts(qhe)) {
      if (vmap_[qm] != NONE && !g_.edge_contains(dhe, vmap_[qm])) { ok = false; break; }
    }
    if (!ok) return;

    Score og = gscore_, oe = rem_edge_ub_;
    emap_[qhe] = dhe;
    eused_[dhe] = 1;
    gscore_ += EdgeSim(qhe, dhe);
    rem_edge_ub_ -= future_edge_bound_[qhe];

    std::vector<BoundChange> edge_changes;
    bool future_possible = RefreshAfterEdgeUse(dhe, depth, edge_changes);
    if (future_possible && !(gscore_ + rem_node_ub_ + rem_edge_ub_ <= Cut())) {
      std::vector<Vertex> freev;
      for (Vertex qm : q_.edge_verts(qhe))
        if (vmap_[qm] == NONE) freev.push_back(qm);

      // Every free query vertex must map to a distinct, currently unused
      // member of this data edge. The independent maximum for each row is an
      // upper bound on all such assignments, including the injectivity rule.
      std::vector<Score> local_best(freev.size(), NEG_INF);
      int available = 0;
      for (Vertex dv : g_.edge_verts(dhe)) {
        if (vused_[dv] != NONE) continue;
        bool usable = false;
        for (size_t j = 0; j < freev.size(); ++j) {
          Vertex qm = freev[j];
          if (!in_cand_v_[qm][dv]) continue;
          local_best[j] = std::max(local_best[j], NodeSim(qm, dv));
          usable = true;
        }
        if (usable) ++available;
      }
      bool possible = available >= (int)freev.size();
      Score local_bound = gscore_ + rem_node_ub_ + rem_edge_ub_;
      if (possible) {
        for (size_t j = 0; j < freev.size(); ++j) {
          if (local_best[j] == NEG_INF) { possible = false; break; }
          local_bound += local_best[j] - node_ub_[freev[j]];
        }
      }
      // Rounding when combining independent upper bounds must not discard a
      // solution tied at the current cutoff.
      if (possible && local_bound + BoundSlack() > Cut()) {
        std::vector<std::vector<ScoredVertex>> choices(freev.size());
        for (size_t j = 0; j < freev.size(); ++j) {
          auto& row = choices[j];
          for (Vertex dv : g_.edge_verts(dhe)) {
            if (vused_[dv] == NONE && in_cand_v_[freev[j]][dv])
              row.push_back({NodeSim(freev[j], dv), dv});
          }
          std::sort(row.begin(), row.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        AssignVertices(depth, freev, choices, 0);
      }
    }

    RestoreFutureBounds(edge_changes);
    gscore_ = og;
    rem_edge_ub_ = oe;
    emap_[qhe] = NONE;
    eused_[dhe] = 0;
  };

  const auto& ranked = candidate_rank_[qhe];
  const std::vector<int>* shortest_incident = nullptr;
  if (!ranked.empty()) {
    for (Vertex qm : q_.edge_verts(qhe)) {
      if (vmap_[qm] == NONE) continue;
      const auto& incident = g_.incident(vmap_[qm]);
      if (!shortest_incident || incident.size() < shortest_incident->size())
        shortest_incident = &incident;
    }
  }
  if (shortest_incident && shortest_incident->size() < cand_e_[qhe].size() / 2) {
    std::vector<int> positions;
    positions.reserve(shortest_incident->size());
    for (int dhe : *shortest_incident)
      if (ranked[dhe] >= 0) positions.push_back(ranked[dhe]);
    std::sort(positions.begin(), positions.end());
    for (int pos : positions) {
      int dhe = cand_e_[qhe][pos];
      if (beyond_cut(dhe)) break;
      try_edge(dhe);
    }
  } else {
    for (int dhe : cand_e_[qhe]) {
      if (beyond_cut(dhe)) break;
      try_edge(dhe);
    }
  }
}

void Matcher::AssignVertices(int depth, const std::vector<Vertex>& freev,
                             const std::vector<std::vector<ScoredVertex>>& choices,
                             int i) {
  if (i == (int)freev.size()) { Search(depth + 1); return; }
  Vertex qm = freev[i];

  for (const auto& cd : choices[i]) {
    Vertex dv = cd.second;
    if (vused_[dv] != NONE) continue;
    Score og = gscore_, on = rem_node_ub_;
    vmap_[qm] = dv;
    vused_[dv] = qm;
    gscore_ += cd.first;
    rem_node_ub_ -= node_ub_[qm];

    Score oe = rem_edge_ub_;
    std::vector<BoundChange> vertex_changes;
    bool future_possible = RefreshAfterVertexBind(qm, vertex_changes);
    if (future_possible && !(gscore_ + rem_node_ub_ + rem_edge_ub_ <= Cut()) &&
        ((int)heap_.size() < p_.k || i + 1 == (int)freev.size() ||
         RemainingVertexBound(freev, choices, i + 1)))
      AssignVertices(depth, freev, choices, i + 1);

    RestoreFutureBounds(vertex_changes);
    rem_edge_ub_ = oe;
    gscore_ = og;
    rem_node_ub_ = on;
    vmap_[qm] = NONE;
    vused_[dv] = NONE;
  }
}

MatchResult Matcher::Run() {
  MatchResult r;
  feasible_ = true;
  if (p_.k <= 0) return r;

  double t_pre = NowMs();
  BuildCandidates();
  BuildBounds();
  for (auto& c : cand_e_) r.total_edge_cands += (long long)c.size();
  const bool exact_config =
      (p_.eps == 0.0 && p_.tau_node <= -1.0 && p_.tau_edge <= -1.0 &&
       (!p_.use_faiss || (p_.cand_m >= g_.n() && p_.cand_m >= g_.num_edges())));
  if (!feasible_) {
    r.feasible = false;
    r.preprocess_ms = NowMs() - t_pre;
    return r;
  }
  BuildOrder();
  r.preprocess_ms = NowMs() - t_pre;

  vmap_.assign(q_.n(), NONE);
  vused_.assign(g_.n(), NONE);
  emap_.assign(q_.num_edges(), NONE);
  eused_.assign(g_.num_edges(), 0);
  gscore_ = 0.0;
  rem_node_ub_ = 0.0;
  for (Score s : node_ub_) rem_node_ub_ += s;
  rem_edge_ub_ = 0.0;
  for (Score s : future_edge_bound_) rem_edge_ub_ += s;
  r.root_bound = rem_node_ub_ + rem_edge_ub_;
  node_count_ = 0;
  heap_.clear();

  double t_s = NowMs();
  Search(0);
  r.search_ms = NowMs() - t_s;

  std::vector<HeapItem> items = heap_;
  std::sort(items.begin(), items.end(),
            [](const HeapItem& a, const HeapItem& b) { return a.s > b.s; });
  for (auto& it : items) {
    Embedding e;
    e.raw = RawOf(it.s);
    e.vmap = it.vmap;
    e.emap = it.emap;
    r.topk.push_back(std::move(e));
  }
  r.node_count = node_count_;
  r.exact = exact_config;
  r.feasible = true;
  return r;
}

}
