/*-
 * -\-\-
 * voyager
 * --
 * Copyright (C) 2016 - 2023 Spotify AB
 *
 * This file is includes code from hnswlib (https://github.com/nmslib/hnswlib,
 * Apache 2.0-licensed, no copyright author listed)
 * --
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * -/-/-
 */

#pragma once
#include "Space.h"
#include <ratio>

namespace hnswlib {
/**
 * For a given loop unrolling factor K, distance type dist_t, and data type
 * data_t, calculate the L2 squared distance between two vectors. The compiler
 * should automatically do the loop unrolling for us here and vectorize as
 * appropriate.
 */
template <typename dist_t, typename data_t = dist_t, int K = 1,
          typename scalefactor = std::ratio<1, 1>>
static dist_t L2Sqr(const data_t *__restrict pVect1,
                    const data_t *__restrict pVect2, const size_t qty) {
  dist_t res = 0;

  for (size_t i = 0; i < qty / K; i++) {
    for (size_t j = 0; j < K; j++) {
      const size_t index = (i * K) + j;
      dist_t _a = pVect1[index];
      dist_t _b = pVect2[index];
      res += (_a - _b) * (_a - _b);
    }
  }

  constexpr dist_t scale = (dist_t)scalefactor::num / (dist_t)scalefactor::den;
  return (res * scale * scale);
}

template <typename dist_t, typename data_t = dist_t, int K,
          typename scalefactor = std::ratio<1, 1>>
static dist_t L2SqrAtLeast(const data_t *__restrict pVect1,
                           const data_t *__restrict pVect2, const size_t qty) {
  size_t remainder = qty - K;

  return L2Sqr<dist_t, data_t, K, scalefactor>(pVect1, pVect2, K) +
         L2Sqr<dist_t, data_t, 1, scalefactor>(pVect1 + K, pVect2 + K,
                                               remainder);
}

#if defined(USE_SSE)
static inline float l2_hsum_ps_sse(__m128 v) {
  __m128 shuf = _mm_movehl_ps(v, v);
  __m128 sums = _mm_add_ps(v, shuf);
  shuf = _mm_shuffle_ps(sums, sums, 1);
  return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
#endif

#if defined(USE_AVX)
static inline float l2_hsum_ps_avx(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  return l2_hsum_ps_sse(_mm_add_ps(lo, hi));
}
#endif

#if defined(USE_AVX512)

// Favor using AVX512 if available.
static float L2SqrSIMD16Ext(const float *pVect1, const float *pVect2,
                            const size_t qty) {
  size_t qty64 = qty >> 6;
  size_t qty16 = qty >> 4;

  const float *pEnd64 = pVect1 + (qty64 << 6);
  const float *pEnd16 = pVect1 + (qty16 << 4);

  __m512 sum0 = _mm512_setzero_ps();
  __m512 sum1 = _mm512_setzero_ps();
  __m512 sum2 = _mm512_setzero_ps();
  __m512 sum3 = _mm512_setzero_ps();

  while (pVect1 < pEnd64) {
    __m512 diff0 =
        _mm512_sub_ps(_mm512_loadu_ps(pVect1), _mm512_loadu_ps(pVect2));
    sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);

    __m512 diff1 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 16),
                                 _mm512_loadu_ps(pVect2 + 16));
    sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);

    __m512 diff2 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 32),
                                 _mm512_loadu_ps(pVect2 + 32));
    sum2 = _mm512_fmadd_ps(diff2, diff2, sum2);

    __m512 diff3 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 48),
                                 _mm512_loadu_ps(pVect2 + 48));
    sum3 = _mm512_fmadd_ps(diff3, diff3, sum3);

    pVect1 += 64;
    pVect2 += 64;
  }

  while (pVect1 < pEnd16) {
    __m512 diff =
        _mm512_sub_ps(_mm512_loadu_ps(pVect1), _mm512_loadu_ps(pVect2));
    sum0 = _mm512_fmadd_ps(diff, diff, sum0);
    pVect1 += 16;
    pVect2 += 16;
  }

  __m512 sum =
      _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));
  return _mm512_reduce_add_ps(sum);
}

#elif defined(USE_AVX)

// Favor using AVX if available.
static float L2SqrSIMD16Ext(const float *pVect1, const float *pVect2,
                            const size_t qty) {
  size_t qty32 = qty >> 5;
  size_t qty16 = qty >> 4;

  const float *pEnd32 = pVect1 + (qty32 << 5);
  const float *pEnd16 = pVect1 + (qty16 << 4);

  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();
  __m256 sum2 = _mm256_setzero_ps();
  __m256 sum3 = _mm256_setzero_ps();

  while (pVect1 < pEnd32) {
    __m256 diff0 =
        _mm256_sub_ps(_mm256_loadu_ps(pVect1), _mm256_loadu_ps(pVect2));
    __m256 diff1 =
        _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
    __m256 diff2 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 16),
                                 _mm256_loadu_ps(pVect2 + 16));
    __m256 diff3 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 24),
                                 _mm256_loadu_ps(pVect2 + 24));
#if defined(__FMA__)
    sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
    sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
    sum2 = _mm256_fmadd_ps(diff2, diff2, sum2);
    sum3 = _mm256_fmadd_ps(diff3, diff3, sum3);
#else
    sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(diff0, diff0));
    sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(diff1, diff1));
    sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(diff2, diff2));
    sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(diff3, diff3));
#endif
    pVect1 += 32;
    pVect2 += 32;
  }

  if (pVect1 < pEnd16) {
    __m256 diff0 =
        _mm256_sub_ps(_mm256_loadu_ps(pVect1), _mm256_loadu_ps(pVect2));
    __m256 diff1 =
        _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
#if defined(__FMA__)
    sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
    sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
#else
    sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(diff0, diff0));
    sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(diff1, diff1));
#endif
    pVect1 += 16;
    pVect2 += 16;
  }

  __m256 sum =
      _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
  return l2_hsum_ps_avx(sum);
}

#elif defined(USE_SSE)

static float L2SqrSIMD16Ext(const float *pVect1, const float *pVect2,
                            const size_t qty) {
  size_t qty16 = qty >> 4;
  const float *pEnd1 = pVect1 + (qty16 << 4);

  __m128 sum0 = _mm_setzero_ps();
  __m128 sum1 = _mm_setzero_ps();
  __m128 sum2 = _mm_setzero_ps();
  __m128 sum3 = _mm_setzero_ps();

  while (pVect1 < pEnd1) {
    __m128 diff0 = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
    __m128 diff1 =
        _mm_sub_ps(_mm_loadu_ps(pVect1 + 4), _mm_loadu_ps(pVect2 + 4));
    __m128 diff2 =
        _mm_sub_ps(_mm_loadu_ps(pVect1 + 8), _mm_loadu_ps(pVect2 + 8));
    __m128 diff3 =
        _mm_sub_ps(_mm_loadu_ps(pVect1 + 12), _mm_loadu_ps(pVect2 + 12));
#if defined(__FMA__)
    sum0 = _mm_fmadd_ps(diff0, diff0, sum0);
    sum1 = _mm_fmadd_ps(diff1, diff1, sum1);
    sum2 = _mm_fmadd_ps(diff2, diff2, sum2);
    sum3 = _mm_fmadd_ps(diff3, diff3, sum3);
#else
    sum0 = _mm_add_ps(sum0, _mm_mul_ps(diff0, diff0));
    sum1 = _mm_add_ps(sum1, _mm_mul_ps(diff1, diff1));
    sum2 = _mm_add_ps(sum2, _mm_mul_ps(diff2, diff2));
    sum3 = _mm_add_ps(sum3, _mm_mul_ps(diff3, diff3));
#endif
    pVect1 += 16;
    pVect2 += 16;
  }

  __m128 sum = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
  return l2_hsum_ps_sse(sum);
}

#elif defined(USE_NEON)

static float L2SqrSIMD16Ext(const float *pVect1, const float *pVect2,
                            const size_t qty) {
  size_t qty16 = qty >> 4;
  const float *pEnd1 = pVect1 + (qty16 << 4);

  float32x4_t sum0 = vdupq_n_f32(0);
  float32x4_t sum1 = vdupq_n_f32(0);
  float32x4_t sum2 = vdupq_n_f32(0);
  float32x4_t sum3 = vdupq_n_f32(0);

  while (pVect1 < pEnd1) {
    float32x4_t v1_0 = vld1q_f32(pVect1);
    float32x4_t v2_0 = vld1q_f32(pVect2);
    float32x4_t diff0 = vsubq_f32(v1_0, v2_0);
    sum0 = vfmaq_f32(sum0, diff0, diff0);

    float32x4_t v1_1 = vld1q_f32(pVect1 + 4);
    float32x4_t v2_1 = vld1q_f32(pVect2 + 4);
    float32x4_t diff1 = vsubq_f32(v1_1, v2_1);
    sum1 = vfmaq_f32(sum1, diff1, diff1);

    float32x4_t v1_2 = vld1q_f32(pVect1 + 8);
    float32x4_t v2_2 = vld1q_f32(pVect2 + 8);
    float32x4_t diff2 = vsubq_f32(v1_2, v2_2);
    sum2 = vfmaq_f32(sum2, diff2, diff2);

    float32x4_t v1_3 = vld1q_f32(pVect1 + 12);
    float32x4_t v2_3 = vld1q_f32(pVect2 + 12);
    float32x4_t diff3 = vsubq_f32(v1_3, v2_3);
    sum3 = vfmaq_f32(sum3, diff3, diff3);

    pVect1 += 16;
    pVect2 += 16;
  }

  return vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3)));
}

#endif

#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512) ||             \
    defined(USE_NEON)
static float L2SqrSIMD16ExtResiduals(const float *pVect1, const float *pVect2,
                                     const size_t qty) {
  size_t qty16 = qty >> 4 << 4;
  float res = L2SqrSIMD16Ext(pVect1, pVect2, qty16);

  size_t qty_left = qty - qty16;
  float res_tail =
      L2Sqr<float, float>(pVect1 + qty16, pVect2 + qty16, qty_left);
  return (res + res_tail);
}
#endif

#if defined(USE_SSE)
static float L2SqrSIMD4Ext(const float *pVect1, const float *pVect2,
                           const size_t qty) {
  size_t qty4 = qty >> 2;
  const float *pEnd1 = pVect1 + (qty4 << 2);

  __m128 sum = _mm_setzero_ps();

  while (pVect1 < pEnd1) {
    __m128 diff = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
    pVect1 += 4;
    pVect2 += 4;
#if defined(__FMA__)
    sum = _mm_fmadd_ps(diff, diff, sum);
#else
    sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
#endif
  }
  return l2_hsum_ps_sse(sum);
}

#elif defined(USE_NEON)

static float L2SqrSIMD4Ext(const float *pVect1, const float *pVect2,
                           const size_t qty) {
  size_t qty4 = qty >> 2;
  const float *pEnd1 = pVect1 + (qty4 << 2);

  float32x4_t sum = vdupq_n_f32(0);

  while (pVect1 < pEnd1) {
    float32x4_t v1 = vld1q_f32(pVect1);
    pVect1 += 4;
    float32x4_t v2 = vld1q_f32(pVect2);
    pVect2 += 4;
    float32x4_t diff = vsubq_f32(v1, v2);
    sum = vfmaq_f32(sum, diff, diff);
  }

  return vaddvq_f32(sum);
}

#endif

#if defined(USE_SSE) || defined(USE_NEON)
static float L2SqrSIMD4ExtResiduals(const float *pVect1, const float *pVect2,
                                    const size_t qty) {
  size_t qty4 = qty >> 2 << 2;

  float res = L2SqrSIMD4Ext(pVect1, pVect2, qty4);
  size_t qty_left = qty - qty4;

  float res_tail = L2Sqr<float, float>(pVect1 + qty4, pVect2 + qty4, qty_left);

  return (res + res_tail);
}
#endif

template <typename dist_t, typename data_t = dist_t,
          typename scalefactor = std::ratio<1, 1>>
class EuclideanSpace : public Space<dist_t, data_t> {
  DISTFUNC<dist_t, data_t> fstdistfunc_;
  size_t data_size_;
  size_t dim_;

public:
  EuclideanSpace(size_t dim) : data_size_(dim * sizeof(data_t)), dim_(dim) {
    if (dim % 128 == 0)
      fstdistfunc_ = L2Sqr<dist_t, data_t, 128, scalefactor>;
    else if (dim % 64 == 0)
      fstdistfunc_ = L2Sqr<dist_t, data_t, 64, scalefactor>;
    else if (dim % 32 == 0)
      fstdistfunc_ = L2Sqr<dist_t, data_t, 32, scalefactor>;
    else if (dim % 16 == 0)
      fstdistfunc_ = L2Sqr<dist_t, data_t, 16, scalefactor>;
    else if (dim % 8 == 0)
      fstdistfunc_ = L2Sqr<dist_t, data_t, 8, scalefactor>;
    else if (dim % 4 == 0)
      fstdistfunc_ = L2Sqr<dist_t, data_t, 4, scalefactor>;

    else if (dim > 128)
      fstdistfunc_ = L2SqrAtLeast<dist_t, data_t, 128, scalefactor>;
    else if (dim > 64)
      fstdistfunc_ = L2SqrAtLeast<dist_t, data_t, 64, scalefactor>;
    else if (dim > 32)
      fstdistfunc_ = L2SqrAtLeast<dist_t, data_t, 32, scalefactor>;
    else if (dim > 16)
      fstdistfunc_ = L2SqrAtLeast<dist_t, data_t, 16, scalefactor>;
    else if (dim > 8)
      fstdistfunc_ = L2SqrAtLeast<dist_t, data_t, 8, scalefactor>;
    else if (dim > 4)
      fstdistfunc_ = L2SqrAtLeast<dist_t, data_t, 4, scalefactor>;
    else
      fstdistfunc_ = L2Sqr<dist_t, data_t, 1, scalefactor>;
  }

  size_t get_data_size() { return data_size_; }

  DISTFUNC<dist_t, data_t> get_dist_func() { return fstdistfunc_; }

  size_t get_dist_func_param() { return dim_; }

  ~EuclideanSpace() {}
};

template <>
EuclideanSpace<float, float>::EuclideanSpace(size_t dim)
    : data_size_(dim * sizeof(float)), dim_(dim) {
  fstdistfunc_ = L2Sqr<float, float>;
#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512) ||             \
    defined(USE_NEON)
  if (dim % 16 == 0)
    fstdistfunc_ = L2SqrSIMD16Ext;
  else if (dim % 4 == 0)
    fstdistfunc_ = L2SqrSIMD4Ext;
  else if (dim > 16)
    fstdistfunc_ = L2SqrSIMD16ExtResiduals;
  else if (dim > 4)
    fstdistfunc_ = L2SqrSIMD4ExtResiduals;
#endif
}
} // namespace hnswlib
