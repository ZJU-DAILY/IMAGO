#ifndef HSGM_FAISS_INDEX_H_
#define HSGM_FAISS_INDEX_H_
#ifdef HSGM_USE_FAISS

#include <vector>

#include <faiss/IndexFlat.h>

#include "hypergraph.h"

namespace sgm {

class FaissHyperIndex {
 public:
  explicit FaissHyperIndex(const Hypergraph& g)
      : vindex_(g.node_dim()), eindex_(g.edge_dim()) {
    if (g.n() > 0) vindex_.add(g.n(), g.node_emb(0));
    if (g.num_edges() > 0) eindex_.add(g.num_edges(), g.edge_emb(0));
  }

  void SearchVerts(int qn, const float* xq, int m, std::vector<faiss::idx_t>& I,
                   std::vector<float>& D) const {
    I.assign((size_t)qn * m, -1);
    D.assign((size_t)qn * m, 0.0f);
    if (vindex_.ntotal > 0) vindex_.search(qn, xq, m, D.data(), I.data());
  }
  void SearchEdges(int qe, const float* xq, int m, std::vector<faiss::idx_t>& I,
                   std::vector<float>& D) const {
    I.assign((size_t)qe * m, -1);
    D.assign((size_t)qe * m, 0.0f);
    if (eindex_.ntotal > 0) eindex_.search(qe, xq, m, D.data(), I.data());
  }

 private:
  faiss::IndexFlatIP vindex_;
  faiss::IndexFlatIP eindex_;
};

}

#endif
#endif
