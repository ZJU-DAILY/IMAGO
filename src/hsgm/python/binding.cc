

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <utility>
#include <vector>

#include "hypergraph.h"
#include "matcher.h"

namespace py = pybind11;
using namespace sgm;

using EdgeList = std::vector<std::pair<std::vector<int>, std::vector<double>>>;
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

static std::vector<HEdgeInput> to_edges(const EdgeList& e) {
  std::vector<HEdgeInput> out;
  out.reserve(e.size());
  for (const auto& it : e) out.push_back(HEdgeInput{it.first, it.second});
  return out;
}

// Keep every NumPy array alive until BuildFrom finishes copying and normalizing
// its values; the edge vectors never become Python lists or double arrays.
static std::vector<HEdgeView> to_edge_views(
    const py::list& edges, std::vector<FloatArray>& owners) {
  std::vector<HEdgeView> out;
  out.reserve(edges.size());
  owners.reserve(edges.size());
  for (py::handle item : edges) {
    py::sequence pair = py::cast<py::sequence>(item);
    if (pair.size() != 2) throw py::value_error("each edge must contain members and an embedding");
    std::vector<int> members = py::cast<std::vector<int>>(pair[0]);
    owners.push_back(py::cast<FloatArray>(pair[1]));
    const auto& emb = owners.back();
    out.push_back({std::move(members), emb.data(), (size_t)emb.size()});
  }
  return out;
}

static Params make_params(int k, double eps, double tau_node, double tau_edge) {
  Params p;
  p.k = k; p.eps = eps; p.tau_node = tau_node; p.tau_edge = tau_edge;
  return p;
}

static py::dict to_dict(const MatchResult& r) {
  py::list topk;
  for (const auto& e : r.topk) {
    py::dict d;
    d["raw"] = e.raw;
    d["vmap"] = e.vmap;
    d["emap"] = e.emap;
    topk.append(std::move(d));
  }
  py::dict out;
  out["topk"] = std::move(topk);
  out["feasible"] = r.feasible;
  out["exact"] = r.exact;
  out["node_count"] = r.node_count;
  out["preprocess_ms"] = r.preprocess_ms;
  out["search_ms"] = r.search_ms;
  out["total_edge_cands"] = r.total_edge_cands;
  return out;
}

class HsgmIndex {
 public:
  HsgmIndex(int n, int node_dim, int edge_dim, std::vector<double> node_emb, EdgeList edges)
      : node_dim_(node_dim), edge_dim_(edge_dim) {
    data_.BuildFrom(n, node_dim, edge_dim, std::move(node_emb), to_edges(edges));
  }

  HsgmIndex(int n, int node_dim, int edge_dim, FloatArray node_emb, py::list edges)
      : node_dim_(node_dim), edge_dim_(edge_dim) {
    std::vector<FloatArray> owners;
    auto views = to_edge_views(edges, owners);
    py::gil_scoped_release release;
    data_.BuildFrom(n, node_dim, edge_dim, node_emb.data(), (size_t)node_emb.size(), views);
  }

  py::dict match(int qn, std::vector<double> qnode_emb, EdgeList qedges,
                 int k, double eps, double tau_node, double tau_edge) {
    Hypergraph q;
    {
      py::gil_scoped_release release;
      q.BuildFrom(qn, node_dim_, edge_dim_, std::move(qnode_emb), to_edges(qedges));
    }
    return run(q, make_params(k, eps, tau_node, tau_edge));
  }

  py::dict match_array(int qn, FloatArray qnode_emb, py::list qedges,
                       int k, double eps, double tau_node, double tau_edge) {
    std::vector<FloatArray> owners;
    auto views = to_edge_views(qedges, owners);
    Hypergraph q;
    {
      py::gil_scoped_release release;
      q.BuildFrom(qn, node_dim_, edge_dim_, qnode_emb.data(),
                  (size_t)qnode_emb.size(), views);
    }
    return run(q, make_params(k, eps, tau_node, tau_edge));
  }

  int n() const { return data_.n(); }
  int num_edges() const { return data_.num_edges(); }
  int node_dim() const { return node_dim_; }
  int edge_dim() const { return edge_dim_; }

 private:
  py::dict run(const Hypergraph& q, const Params& p) {
    MatchResult r;
    {
      py::gil_scoped_release release;
      r = Matcher(q, data_, p).Run();
    }
    return to_dict(r);
  }

  Hypergraph data_;
  int node_dim_, edge_dim_;
};

PYBIND11_MODULE(_hsgm, m) {
  m.doc() = "HyperSubgraphMatching: semantic-approximate top-k hypergraph subgraph containment";
  py::class_<HsgmIndex>(m, "HsgmIndex")
      .def(py::init<int, int, int, FloatArray, py::list>(),
           py::arg("n"), py::arg("node_dim"), py::arg("edge_dim"),
           py::arg("node_emb"), py::arg("edges"))
      .def(py::init<int, int, int, std::vector<double>, EdgeList>(),
           py::arg("n"), py::arg("node_dim"), py::arg("edge_dim"),
           py::arg("node_emb"), py::arg("edges"),
           "Build the data hypergraph: n vertices (node_emb is n*node_dim, row-major), "
           "edges = list of (member_vertex_ids, edge_emb[edge_dim]).")
      .def("match", &HsgmIndex::match_array,
           py::arg("qn"), py::arg("qnode_emb"), py::arg("qedges"),
           py::arg("k") = 10, py::arg("eps") = 0.0,
           py::arg("tau_node") = -2.0, py::arg("tau_edge") = -2.0)
      .def("match", &HsgmIndex::match,
           py::arg("qn"), py::arg("qnode_emb"), py::arg("qedges"),
           py::arg("k") = 10, py::arg("eps") = 0.0,
           py::arg("tau_node") = -2.0, py::arg("tau_edge") = -2.0,
           "Run top-k containment match of a query hypergraph; returns "
           "{topk:[{raw,vmap,emap}], feasible, exact, node_count, search_ms, ...}.")
      .def("n", &HsgmIndex::n)
      .def("num_edges", &HsgmIndex::num_edges)
      .def("node_dim", &HsgmIndex::node_dim)
      .def("edge_dim", &HsgmIndex::edge_dim);
}
