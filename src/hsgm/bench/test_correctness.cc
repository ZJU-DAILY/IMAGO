// Independent exhaustive oracle: enumerate every injective node and hyperedge
// map and score it using a scalar implementation, without Matcher internals.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hypergraph.h"
#include "matcher.h"

namespace {

double ScalarDot(const float* a, const float* b, int dim) {
  double value = 0;
  for (int d = 0; d < dim; ++d) value += double(a[d]) * double(b[d]);
  return value;
}

std::vector<double> Embeddings(int count, int dim, std::mt19937& rng, int mode) {
  std::uniform_real_distribution<double> draw(-1.0, 1.0);
  std::vector<double> result(size_t(count) * dim);
  for (int i = 0; i < count; ++i) {
    for (int d = 0; d < dim; ++d) {
      double x = draw(rng);
      if (mode == 1) x = (i % 2 ? -1.0 : 1.0) * (d == 0 ? 1.0 : 0.0); // negative similarities
      if (mode == 2) x = (d == i % dim ? 1.0 : 0.0); // exact orthogonality/zero
      if (mode == 3) x = (d == 0 ? 1.0 : 0.0); // ties
      if (mode == 4) x = (d == 0 ? 1.0 : d == 1 ? 1e-5 * i : 0.0); // near ties
      if (mode == 5) x = (i % 3 ? (d == (i % dim) ? 1.0 : 0.0) : 0.0); // true zero rows
      if (mode == 6) x = (i % 2 ? -1.0 : 1.0) * (d == 0 ? 1.0 : 0.0)
                           + 0.02 * draw(rng); // two correlated cosine peaks
      result[size_t(i) * dim + d] = x;
    }
  }
  return result;
}

std::vector<sgm::HEdgeInput> Edges(const std::vector<std::vector<int>>& membership,
                                   int dim, std::mt19937& rng, int mode) {
  auto embeddings = Embeddings(int(membership.size()), dim, rng, mode);
  std::vector<sgm::HEdgeInput> edges;
  for (size_t i = 0; i < membership.size(); ++i)
    edges.push_back({membership[i], std::vector<double>(embeddings.begin() + i * dim,
                                                         embeddings.begin() + (i + 1) * dim)});
  return edges;
}

std::vector<double> Oracle(const sgm::Hypergraph& q, const sgm::Hypergraph& g,
                           const sgm::Params& p) {
  std::vector<double> scores;
  std::vector<int> vmap(q.n(), -1), emap(q.num_edges(), -1);
  std::vector<char> used_v(g.n()), used_e(g.num_edges());
  std::function<void(int, double)> choose_edges = [&](int depth, double score) {
    if (depth == q.num_edges()) {
      scores.push_back(score);
      return;
    }
    for (int h = 0; h < g.num_edges(); ++h) {
      if (used_e[h]) continue;
      if (g.edge_arity(h) < q.edge_arity(depth)) continue;
      const double cos = ScalarDot(q.edge_emb(depth), g.edge_emb(h), q.edge_dim());
      if (cos < p.tau_edge) continue;
      bool contained = true;
      for (int v : q.edge_verts(depth))
        if (!g.edge_contains(h, vmap[v])) { contained = false; break; }
      if (!contained) continue;
      used_e[h] = 1;
      emap[depth] = h;
      choose_edges(depth + 1, score + cos);
      used_e[h] = 0;
    }
  };
  std::function<void(int, double)> choose_vertices = [&](int depth, double score) {
    if (depth == q.n()) {
      choose_edges(0, score);
      return;
    }
    for (int v = 0; v < g.n(); ++v) {
      if (used_v[v]) continue;
      const double cos = ScalarDot(q.node_emb(depth), g.node_emb(v), q.node_dim());
      if (cos < p.tau_node) continue;
      used_v[v] = 1;
      vmap[depth] = v;
      choose_vertices(depth + 1, score + cos);
      used_v[v] = 0;
    }
  };
  choose_vertices(0, 0.0);
  std::sort(scores.begin(), scores.end(), std::greater<double>());
  if (scores.size() > size_t(p.k)) scores.resize(p.k);
  return scores;
}

void Check(const sgm::Hypergraph& q, const sgm::Hypergraph& g,
           sgm::Params p, const std::string& label) {
  p.eps = 0;
  const auto expected = Oracle(q, g, p);
  const auto result = sgm::Matcher(q, g, p).Run();
  if ((p.tau_node <= -1 && p.tau_edge <= -1 && result.feasible && !result.exact) ||
      result.topk.size() != expected.size()) {
    throw std::runtime_error(label + " completion/topk size mismatch: expected " +
                             std::to_string(expected.size()) + " got " +
                             std::to_string(result.topk.size()));
  }
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto& hit = result.topk[i];
    if (std::fabs(expected[i] - hit.raw) > 1e-11)
      throw std::runtime_error(label + " score mismatch at rank " + std::to_string(i) +
                               " expected " + std::to_string(expected[i]) +
                               " got " + std::to_string(hit.raw));
    if (int(hit.vmap.size()) != q.n() || int(hit.emap.size()) != q.num_edges())
      throw std::runtime_error(label + " incomplete embedding");
    std::vector<char> seen_v(g.n(), 0), seen_e(g.num_edges(), 0);
    double score = 0;
    for (int j = 0; j < q.n(); ++j) {
      const int v = hit.vmap[j];
      if (v < 0 || v >= g.n() || seen_v[v]) throw std::runtime_error(label + " non-injective vertex mapping");
      seen_v[v] = 1;
      const double cos = ScalarDot(q.node_emb(j), g.node_emb(v), q.node_dim());
      if (cos < p.tau_node) throw std::runtime_error(label + " vertex threshold violation");
      score += cos;
    }
    for (int j = 0; j < q.num_edges(); ++j) {
      const int h = hit.emap[j];
      if (h < 0 || h >= g.num_edges() || seen_e[h]) throw std::runtime_error(label + " non-injective edge mapping");
      seen_e[h] = 1;
      const double cos = ScalarDot(q.edge_emb(j), g.edge_emb(h), q.edge_dim());
      if (cos < p.tau_edge) throw std::runtime_error(label + " edge threshold violation");
      score += cos;
      for (int v : q.edge_verts(j))
        if (!g.edge_contains(h, hit.vmap[v]))
          throw std::runtime_error(label + " topology containment violation");
    }
    if (std::fabs(score - hit.raw) > 1e-11) throw std::runtime_error(label + " mapping score mismatch");
  }
}

} // namespace

int main() {
  try {
    std::mt19937 rng(9217);
    const std::vector<std::vector<int>> topology = {{0, 1, 2}, {1, 2, 3}, {0, 3, 4}, {0, 2, 4}, {1, 4}};
    const std::vector<std::vector<int>> shared_query = {{0, 1}, {1, 2}};
    int trials = 0;
    for (int dimension : {2, 7, 32, 1024, 4096}) {
      for (int mode = 0; mode < 6; ++mode) {
        sgm::Hypergraph g, q;
        g.BuildFrom(5, dimension, dimension, Embeddings(5, dimension, rng, mode),
                    Edges(topology, dimension, rng, mode));
        q.BuildFrom(3, dimension, dimension, Embeddings(3, dimension, rng, mode),
                    Edges(shared_query, dimension, rng, mode));
        for (int k : {1, 3, 10, 200}) {
          sgm::Params p;
          p.k = k;
          Check(q, g, p, "mode=" + std::to_string(mode) + " dim=" + std::to_string(dimension));
          ++trials;
        }
        for (double threshold : {-0.5, 0.2, 0.8, 1.1}) {
          sgm::Params p;
          p.k = 5;
          p.tau_node = p.tau_edge = threshold;
          Check(q, g, p, "threshold=" + std::to_string(threshold) + " dim=" + std::to_string(dimension));
          ++trials;
        }
      }
    }
    // Every topology is newly sampled; half have a guaranteed planted
    // containment and the remainder include disconnected/no-solution cases.
    std::uniform_int_distribution<int> arity(1, 4);
    for (int trial = 0; trial < 120; ++trial) {
      std::vector<std::vector<int>> random_edges;
      for (int h = 0; h < 6; ++h) {
        std::vector<int> ids(6);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(arity(rng));
        std::sort(ids.begin(), ids.end());
        random_edges.push_back(ids);
      }
      if (trial % 2 == 0) {
        random_edges[0] = {0, 1};
        random_edges[1] = {1, 2};
      }
      // Intentional parallel hyperedges: distinct edge IDs, same members.
      if (trial % 7 == 0) random_edges[5] = random_edges[0];
      const int dim = trial % 17 == 0 ? 1024 : trial % 2 ? 7 : 32;
      const int mode = trial % 11 == 0 ? 4 : trial % 13 == 0 ? 5 : 0;
      sgm::Hypergraph random_graph, random_query;
      random_graph.BuildFrom(6, dim, dim, Embeddings(6, dim, rng, mode),
                             Edges(random_edges, dim, rng, mode));
      random_query.BuildFrom(3, dim, dim, Embeddings(3, dim, rng, mode),
                             Edges({{0, 1}, {1, 2}}, dim, rng, mode));
      sgm::Params p;
      p.k = 1 + trial % 8;
      if (trial % 5 == 0) p.tau_node = p.tau_edge = 0.2;
      Check(random_query, random_graph, p, "random topology trial=" + std::to_string(trial));
      ++trials;
    }
    // Exercise both SIMD vector blocks and the scalar tail in the *same* dot
    // (multiple dimensions not divisible by AVX2/AVX-512 block widths).
    for (int dim : {33, 47, 65, 1025}) {
      std::vector<std::vector<int>> random_edges;
      for (int h = 0; h < 5; ++h) {
        std::vector<int> ids(6);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(arity(rng));
        std::sort(ids.begin(), ids.end());
        random_edges.push_back(ids);
      }
      random_edges[0] = {0, 1, 2};
      random_edges[1] = {1, 2, 3};
      sgm::Hypergraph mixed_width_graph, mixed_width_query;
      mixed_width_graph.BuildFrom(6, dim, dim, Embeddings(6, dim, rng, 0),
                                  Edges(random_edges, dim, rng, 0));
      mixed_width_query.BuildFrom(4, dim, dim, Embeddings(4, dim, rng, 0),
                                  Edges({{0, 1, 2}, {1, 2, 3}}, dim, rng, 0));
      sgm::Params p;
      p.k = 4;
      Check(mixed_width_query, mixed_width_graph, p,
            "mixed SIMD/scalar tail dim=" + std::to_string(dim));
      ++trials;
    }
    // Query components may each map to a separate part of the data graph.
    sgm::Hypergraph disconnected_graph, disconnected_query;
    disconnected_graph.BuildFrom(6, 9, 9, Embeddings(6, 9, rng, 5),
                                 Edges({{0, 1}, {2, 3}, {4, 5}, {0, 1}}, 9, rng, 5));
    disconnected_query.BuildFrom(4, 9, 9, Embeddings(4, 9, rng, 5),
                                 Edges({{0, 1}, {2, 3}}, 9, rng, 5));
    Check(disconnected_query, disconnected_graph, sgm::Params{}, "disconnected query and graph");
    ++trials;
    // Demonstrate an actual near-tie at ~1e-10, small enough that a 1e-5
    // assertion would fail to detect a reversed rank order.
    sgm::Hypergraph near_graph, near_query;
    near_graph.BuildFrom(3, 2, 2, {1, 0, 1, 1e-5, 1, 2e-5},
                         {{{0, 1}, {1, 0}}, {{0, 2}, {1, 0}}});
    near_query.BuildFrom(2, 2, 2, {1, 0, 1, 3e-5}, {{{0, 1}, {1, 0}}});
    sgm::Params near_params;
    near_params.k = 8;
    const auto near_scores = Oracle(near_query, near_graph, near_params);
    bool observed_small_gap = false;
    for (size_t i = 1; i < near_scores.size(); ++i) {
      const double gap = near_scores[i - 1] - near_scores[i];
      if (gap > 1e-11 && gap < 1e-9) observed_small_gap = true;
    }
    if (!observed_small_gap) throw std::runtime_error("near-tie fixture lacks 1e-10 score gap");
    Check(near_query, near_graph, near_params, "explicit 1e-10 near-tie ordering");
    ++trials;
    // An impossible structural query: data contains edges of arity <=2 only.
    sgm::Hypergraph g, q;
    g.BuildFrom(4, 3, 3, Embeddings(4, 3, rng, 0),
                Edges({{0, 1}, {1, 2}, {2, 3}}, 3, rng, 0));
    q.BuildFrom(3, 3, 3, Embeddings(3, 3, rng, 0),
                Edges({{0, 1, 2}}, 3, rng, 0));
    Check(q, g, sgm::Params{}, "no solution: structural arity");
    ++trials;
    // Single-vertex edges and a shared query vertex exercise edge injectivity.
    q.BuildFrom(2, 3, 3, Embeddings(2, 3, rng, 0),
                Edges({{0}, {0, 1}}, 3, rng, 0));
    Check(q, g, sgm::Params{}, "single-vertex edge");
    ++trials;

    // A high-cosine center with insufficient degree and another with enough
    // edges but the wrong incident arity profile must be rejected. The true
    // center uses three distinct containing edges with EXTRA data vertices;
    // requiring equal-sized edges would incorrectly lose valid embeddings.
    const std::vector<std::vector<int>> distractor_topology = {
        {1, 2, 3, 4, 6}, {1, 2, 3, 5}, {1, 3, 4},
        {0, 2, 3, 4}, {0, 2}, {6, 2}, {6, 3}, {1, 2, 3, 5}};
    const std::vector<std::vector<int>> profile_query = {
        {0, 1, 2, 3}, {0, 1, 2}, {0, 2}};
    const int profile_dim = 8;
    std::vector<double> profile_nodes = Embeddings(7, profile_dim, rng, 0);
    std::vector<double> profile_qnodes = Embeddings(4, profile_dim, rng, 0);
    // Vertex 0: perfect semantic lure, degree 2 < required degree 3.
    // Vertex 6: equally attractive, degree 3 but incident sizes [5,2,2],
    // which cannot injectively support query incident sizes [4,3,2].
    for (int d = 0; d < profile_dim; ++d) {
      profile_nodes[d] = profile_qnodes[d];
      profile_nodes[6 * profile_dim + d] = profile_qnodes[d];
      profile_nodes[profile_dim + d] =
          0.9 * profile_qnodes[d] + 0.1 * profile_nodes[profile_dim + d];
    }
    sgm::Hypergraph profile_data, profile_pattern;
    profile_data.BuildFrom(7, profile_dim, profile_dim, profile_nodes,
                           Edges(distractor_topology, profile_dim, rng, 4));
    profile_pattern.BuildFrom(4, profile_dim, profile_dim, profile_qnodes,
                              Edges(profile_query, profile_dim, rng, 4));
    if (profile_pattern.vertex_degree(0) != 3 || profile_data.vertex_degree(0) != 2 ||
        profile_data.vertex_degree(6) != 3 ||
        profile_data.edge_arity(0) <= profile_pattern.edge_arity(0))
      throw std::runtime_error("degree/arity lure fixture malformed");
    for (int k : {1, 3, 10, 50}) {
      sgm::Params p;
      p.k = k;
      if (Oracle(profile_pattern, profile_data, p).empty())
        throw std::runtime_error("extra-member topology should have valid mapping");
      Check(profile_pattern, profile_data, p, "degree/arity lure k=" + std::to_string(k));
      ++trials;
    }

    // The tempting high-degree center has enough *incident edges* but not
    // enough incident edges of arity >= 3. Without the true center, no map.
    sgm::Hypergraph profile_no_solution;
    profile_no_solution.BuildFrom(5, profile_dim, profile_dim,
                                  Embeddings(5, profile_dim, rng, 3),
                                  Edges({{0, 1, 2, 3, 4}, {0, 1}, {0, 2}},
                                        profile_dim, rng, 3));
    sgm::Hypergraph impossible_pattern;
    impossible_pattern.BuildFrom(4, profile_dim, profile_dim,
                                 Embeddings(4, profile_dim, rng, 3),
                                 Edges(profile_query, profile_dim, rng, 3));
    if (!Oracle(impossible_pattern, profile_no_solution, sgm::Params{}).empty())
      throw std::runtime_error("arity profile no-solution fixture malformed");
    Check(impossible_pattern, profile_no_solution, sgm::Params{}, "arity-profile no solution");
    ++trials;

    // Every individual future query edge has a containing data edge, but
    // there are only two parallel edge IDs for three query edge IDs. A third
    // disjoint edge cannot be reused to satisfy injectivity.
    sgm::Hypergraph edge_hall_data, edge_hall_query;
    edge_hall_data.BuildFrom(4, 7, 7, Embeddings(4, 7, rng, 3),
                             Edges({{0, 1}, {0, 1}, {2, 3}}, 7, rng, 3));
    edge_hall_query.BuildFrom(2, 7, 7, Embeddings(2, 7, rng, 3),
                              Edges({{0, 1}, {0, 1}, {0, 1}}, 7, rng, 3));
    if (!Oracle(edge_hall_query, edge_hall_data, sgm::Params{}).empty())
      throw std::runtime_error("future edge-injectivity fixture malformed");
    Check(edge_hall_query, edge_hall_data, sgm::Params{}, "future eused/no Hall support");
    ++trials;

    // All four future edge candidates have identical vertex membership. For
    // a fixed vertex mapping, different earlier edge permutations revisit
    // the same structural cache key with different live eused sets; by the
    // last query edge L-1 of its top L=4 candidates are already occupied.
    // Every one of the 3P2 * 4P4 = 144 dual maps must remain reachable.
    for (int mode : {4, 6}) {
      sgm::Hypergraph cache_data, cache_query;
      cache_data.BuildFrom(3, 9, 9, Embeddings(3, 9, rng, mode),
                           Edges({{0, 1, 2}, {0, 1, 2},
                                  {0, 1, 2}, {0, 1, 2}}, 9, rng, mode));
      cache_query.BuildFrom(2, 9, 9, Embeddings(2, 9, rng, mode),
                            Edges({{0, 1}, {0, 1}, {0, 1}, {0, 1}},
                                  9, rng, mode));
      for (int k : {1, 200}) {
        sgm::Params p;
        p.k = k;
        if (k == 200 && Oracle(cache_query, cache_data, p).size() != 144)
          throw std::runtime_error("parallel-edge cache test must have 144 embeddings");
        Check(cache_query, cache_data, p,
              "same cache key/different eused mode=" + std::to_string(mode) +
              " k=" + std::to_string(k));
        ++trials;
      }
    }

    // Backtracking must restore support and eused state after a locally
    // attractive but globally incompatible edge; several future edges share
    // TWO already-bound vertices and parallel data edges are distinct IDs.
    for (int mode : {0, 1, 3, 4}) {
      sgm::Hypergraph support_data, support_query;
      support_data.BuildFrom(6, 11, 11, Embeddings(6, 11, rng, mode),
                             Edges({{0, 1, 2}, {0, 1, 3}, {0, 1, 2, 3},
                                    {1, 2, 3}, {0, 1, 2}, {0, 1, 4}}, 11, rng, mode));
      support_query.BuildFrom(4, 11, 11, Embeddings(4, 11, rng, mode),
                              Edges({{0, 1, 2}, {0, 1, 3},
                                     {0, 1, 2, 3}, {1, 2, 3}}, 11, rng, mode));
      for (int k : {1, 3, 20}) {
        sgm::Params p;
        p.k = k;
        if (Oracle(support_query, support_data, p).empty())
          throw std::runtime_error("backtracking support fixture malformed");
        Check(support_query, support_data, p,
              "future support/backtracking mode=" + std::to_string(mode) +
              " k=" + std::to_string(k));
        ++trials;
      }
    }

    // Repeated random higher-overlap topology plus flat/highly correlated
    // embeddings stresses propagation without relying on a unique easy score.
    for (int case_id = 0; case_id < 48; ++case_id) {
      std::vector<std::vector<int>> random_overlap;
      for (int h = 0; h < 6; ++h) {
        std::vector<int> ids(6);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(1 + (rng() % 5));
        std::sort(ids.begin(), ids.end());
        random_overlap.push_back(ids);
      }
      if (case_id % 2 == 0) {
        random_overlap[0] = {0, 1, 2, 4};
        random_overlap[1] = {0, 1, 3, 5};
        random_overlap[2] = {0, 2, 3, 4};
      }
      if (case_id % 8 == 0) random_overlap[5] = random_overlap[0];
      const int mode = case_id % 5 == 0 ? 3 : case_id % 5 == 1 ? 4 :
                       case_id % 5 == 2 ? 1 : case_id % 5 == 3 ? 6 : 0;
      sgm::Hypergraph overlap_data, overlap_query;
      overlap_data.BuildFrom(6, 16, 16, Embeddings(6, 16, rng, mode),
                             Edges(random_overlap, 16, rng, mode));
      overlap_query.BuildFrom(4, 16, 16, Embeddings(4, 16, rng, mode),
                              Edges({{0, 1, 2}, {0, 1, 3}, {0, 2, 3}}, 16, rng, mode));
      sgm::Params p;
      p.k = 1 + case_id % 11;
      if (case_id % 7 == 0) p.tau_node = p.tau_edge = 0.2;
      Check(overlap_query, overlap_data, p,
            "random future-overlap/flat scores case=" + std::to_string(case_id));
      ++trials;
    }
    std::cout << "independent exhaustive oracle: " << trials << " cases passed\n";
  } catch (const std::exception& exc) {
    std::cerr << "independent exhaustive oracle: FAIL: " << exc.what() << '\n';
    return EXIT_FAILURE;
  }
}
