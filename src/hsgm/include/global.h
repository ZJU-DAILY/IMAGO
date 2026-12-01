#ifndef SGM_GLOBAL_H_
#define SGM_GLOBAL_H_

#include <cstdint>
#include <limits>
#include <vector>

#if !defined(SGM_DISABLE_SIMD) && \
    (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SGM_HAS_AVX2_DOT 1
#endif

namespace sgm {

using Vertex = int;
using Score = double;

constexpr Vertex NONE = -1;
constexpr Score NEG_INF = -std::numeric_limits<Score>::infinity();

constexpr Score SIM_SHIFT = 1.0;

#ifdef SGM_HAS_AVX2_DOT
#ifndef SGM_DISABLE_AVX512
__attribute__((target("avx512f,avx2"))) inline double dot_avx512(
    const float* a, const float* b, int dim) {
  __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
  __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
  int i = 0;
  for (; i + 31 < dim; i += 32) {
    s0 = _mm512_add_pd(s0, _mm512_mul_pd(
        _mm512_cvtps_pd(_mm256_loadu_ps(a + i)),
        _mm512_cvtps_pd(_mm256_loadu_ps(b + i))));
    s1 = _mm512_add_pd(s1, _mm512_mul_pd(
        _mm512_cvtps_pd(_mm256_loadu_ps(a + i + 8)),
        _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 8))));
    s2 = _mm512_add_pd(s2, _mm512_mul_pd(
        _mm512_cvtps_pd(_mm256_loadu_ps(a + i + 16)),
        _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 16))));
    s3 = _mm512_add_pd(s3, _mm512_mul_pd(
        _mm512_cvtps_pd(_mm256_loadu_ps(a + i + 24)),
        _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 24))));
  }
  alignas(64) double lanes[8];
  _mm512_store_pd(lanes, _mm512_add_pd(_mm512_add_pd(s0, s1),
                                      _mm512_add_pd(s2, s3)));
  double s = 0.0;
  for (double v : lanes) s += v;
  for (; i < dim; ++i) s += (double)a[i] * (double)b[i];
  return s;
}
#endif

// Accumulate in double, as in the scalar implementation. Multiplying two
// float inputs is exact in double; only the order of the additions changes.
__attribute__((target("avx2"))) inline double dot_avx2(const float* a,
                                                         const float* b,
                                                         int dim) {
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
  int i = 0;
  for (; i + 15 < dim; i += 16) {
    s0 = _mm256_add_pd(s0, _mm256_mul_pd(
        _mm256_cvtps_pd(_mm_loadu_ps(a + i)),
        _mm256_cvtps_pd(_mm_loadu_ps(b + i))));
    s1 = _mm256_add_pd(s1, _mm256_mul_pd(
        _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4)),
        _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4))));
    s2 = _mm256_add_pd(s2, _mm256_mul_pd(
        _mm256_cvtps_pd(_mm_loadu_ps(a + i + 8)),
        _mm256_cvtps_pd(_mm_loadu_ps(b + i + 8))));
    s3 = _mm256_add_pd(s3, _mm256_mul_pd(
        _mm256_cvtps_pd(_mm_loadu_ps(a + i + 12)),
        _mm256_cvtps_pd(_mm_loadu_ps(b + i + 12))));
  }
  alignas(32) double lanes[4];
  _mm256_store_pd(lanes, _mm256_add_pd(_mm256_add_pd(s0, s1),
                                      _mm256_add_pd(s2, s3)));
  double s = lanes[0] + lanes[1] + lanes[2] + lanes[3];
  for (; i < dim; ++i) s += (double)a[i] * (double)b[i];
  return s;
}
#endif

inline double dot(const float* a, const float* b, int dim) {
#ifdef SGM_HAS_AVX2_DOT
  if (dim >= 32) {
#ifndef SGM_DISABLE_AVX512
    static const bool avx512_available = __builtin_cpu_supports("avx512f");
    if (avx512_available) return dot_avx512(a, b, dim);
#endif
    static const bool avx2_available = __builtin_cpu_supports("avx2");
    if (avx2_available) return dot_avx2(a, b, dim);
  }
#endif
  double s = 0.0;
  for (int i = 0; i < dim; ++i) s += (double)a[i] * (double)b[i];
  return s;
}

}

#endif
