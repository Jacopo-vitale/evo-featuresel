# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
cimport cython
from libc.stdint cimport uint8_t, int8_t, uint64_t, int32_t, int64_t
from libc.math cimport sqrt
from cython.parallel import prange


cdef inline uint64_t _splitmix64(uint64_t* state) noexcept nogil:
    cdef uint64_t z = state[0] + <uint64_t>0x9E3779B97F4A7C15ULL
    state[0] = z
    z = (z ^ (z >> 30)) * <uint64_t>0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * <uint64_t>0x94D049BB133111EBULL
    return z ^ (z >> 31)


cdef inline double _rand_uniform(uint64_t* state) noexcept nogil:
    return (_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0)


cdef inline long long _extract_bits_nogil(const uint8_t[:] packed, int start_bit, int n_bits) noexcept nogil:
    cdef long long res = 0
    cdef int i, byte_idx, bit_idx
    for i in range(n_bits):
        byte_idx = (start_bit + i) >> 3
        bit_idx = (start_bit + i) & 7
        res = (res << 1) | ((packed[byte_idx] >> (7 - bit_idx)) & 1)
    return res


# --- Bit-Packed Operations ---

def pack_bits(const int8_t[:] unpacked):
    """Packs an int8 array of 0s and 1s into an MSB-first uint8 array."""
    cdef int n = unpacked.shape[0]
    cdef int packed_n = (n + 7) >> 3
    cdef uint8_t[:] packed = np.zeros(packed_n, dtype=np.uint8)
    cdef int j, byte_idx
    cdef uint8_t byte_val

    for byte_idx in range(n >> 3):
        byte_val = 0
        for j in range(8):
            if unpacked[(byte_idx << 3) + j]:
                byte_val |= (1 << (7 - j))
        packed[byte_idx] = byte_val

    if n & 7:
        byte_idx = n >> 3
        byte_val = 0
        for j in range(n & 7):
            if unpacked[(byte_idx << 3) + j]:
                byte_val |= (1 << (7 - j))
        packed[byte_idx] = byte_val

    return np.asarray(packed)


def unpack_bits(const uint8_t[:] packed, int original_n):
    """Unpacks an MSB-first uint8 array back into an int8 array of 0s and 1s."""
    cdef int8_t[:] unpacked = np.zeros(original_n, dtype=np.int8)
    cdef int i, byte_idx, bit_idx
    cdef uint8_t byte_val

    for byte_idx in range(packed.shape[0]):
        byte_val = packed[byte_idx]
        for bit_idx in range(8):
            i = (byte_idx << 3) + bit_idx
            if i < original_n:
                unpacked[i] = (byte_val >> (7 - bit_idx)) & 1

    return np.asarray(unpacked)


def fast_binary_to_decimal_packed(const uint8_t[:] packed, int start_bit, int n_bits):
    """Extracts an unsigned decimal value from a bit-packed array."""
    if n_bits <= 0:
        return 0
    return _extract_bits_nogil(packed, start_bit, n_bits)


# --- Unified Dynamic Decoder ---

def decode_individual(const uint8_t[:] packed,
                      int feat_bits,
                      int model_sel_bits,
                      list param_names,
                      list param_categories,
                      const int32_t[:, :] model_layouts):
    """
    Decodes phenotype parameters dynamically based on a layout array.
    model_layouts row: [num_params, p1_name_idx, p1_bits, p1_type, p1_e1, p1_e2, p1_e3, ...]
    """
    cdef int n_models = model_layouts.shape[0]
    cdef int model_selection = 0
    if model_sel_bits > 0 and n_models > 0:
        model_selection = <int>(_extract_bits_nogil(packed, feat_bits, model_sel_bits) % n_models)

    cdef int num_params = model_layouts[model_selection, 0]
    cdef dict model_param = {}
    cdef int current_bit = feat_bits + model_sel_bits

    cdef int i, name_idx, p_bits, p_type, e1, e2, e3, n_cats
    cdef long long val, max_code, m_val, e_val, s_bit
    cdef double s_val
    cdef list cat_list

    for i in range(num_params):
        name_idx = model_layouts[model_selection, 1 + i * 6]
        p_bits = model_layouts[model_selection, 2 + i * 6]
        p_type = model_layouts[model_selection, 3 + i * 6]
        e1 = model_layouts[model_selection, 4 + i * 6]
        e2 = model_layouts[model_selection, 5 + i * 6]
        e3 = model_layouts[model_selection, 6 + i * 6]

        # 0 = INT (e1 = min_val, e2 = max_val if > min_val)
        if p_type == 0:
            val = _extract_bits_nogil(packed, current_bit, p_bits)
            max_code = (<long long>1 << p_bits) - 1
            if e2 > e1 and max_code > 0 and (e1 + max_code) != e2:
                model_param[param_names[name_idx]] = int(e1 + (val * (e2 - e1)) // max_code)
            else:
                model_param[param_names[name_idx]] = int(val + e1)
            current_bit += p_bits

        # 1 = CATEGORICAL (e1 = category_list_idx)
        elif p_type == 1:
            val = _extract_bits_nogil(packed, current_bit, p_bits)
            cat_list = param_categories[e1]
            n_cats = len(cat_list)
            model_param[param_names[name_idx]] = cat_list[val % n_cats] if n_cats > 0 else None
            current_bit += p_bits

        # 2 = FLOAT (e1 = m_bits, e2 = e_bits, e3 = s_bits)
        elif p_type == 2:
            m_val = _extract_bits_nogil(packed, current_bit, e1)
            current_bit += e1
            s_val = 1.0
            if e3 > 0:
                s_bit = _extract_bits_nogil(packed, current_bit, e3)
                s_val = 1.0 if s_bit == 0 else -1.0
                current_bit += e3
            e_val = _extract_bits_nogil(packed, current_bit, e2)
            if e_val > 300:
                e_val = 300
            current_bit += e2
            model_param[param_names[name_idx]] = (1.0 + m_val * 0.1) * (10.0 ** (s_val * e_val))

    return model_selection, model_param


# --- Evolution Operations on Packed Data ---

def fast_crossover_packed(const uint8_t[:] p1,
                          const uint8_t[:] p2,
                          int crossover_bit,
                          int total_bits):
    """Single-point bit-level crossover on packed uint8 arrays."""
    cdef int n_bytes = p1.shape[0]
    cdef uint8_t[:] child = np.empty(n_bytes, dtype=np.uint8)
    cdef int i
    cdef int cross_byte = crossover_bit >> 3
    cdef int cross_bit = crossover_bit & 7
    cdef uint8_t mask

    for i in range(min(cross_byte, n_bytes)):
        child[i] = p1[i]

    if cross_byte < n_bytes:
        mask = <uint8_t>(0xFF << (8 - cross_bit)) if cross_bit > 0 else 0
        child[cross_byte] = (p1[cross_byte] & mask) | (p2[cross_byte] & (<uint8_t>~mask))

    for i in range(cross_byte + 1, n_bytes):
        child[i] = p2[i]

    return np.asarray(child)


def fast_mutation_packed(uint8_t[:] packed,
                         double mutation_rate,
                         const double[:] random_values,
                         int total_bits):
    """Bit-level mutation on packed uint8 arrays given uniform random values."""
    cdef int i, byte_idx, bit_idx
    for i in range(total_bits):
        if random_values[i] < mutation_rate:
            byte_idx = i >> 3
            bit_idx = i & 7
            packed[byte_idx] ^= (1 << (7 - bit_idx))
    return np.asarray(packed)


# --- Parallel Batch Operations (OpenMP) ---

def batch_crossover_packed(const uint8_t[:, :] parents_pool,
                           const int32_t[:] p1_indices,
                           const int32_t[:] p2_indices,
                           const int32_t[:] crossover_bits,
                           int total_bits):
    """Parallel single-point crossover using OpenMP (kept for compatibility)."""
    cdef int n_offspring = p1_indices.shape[0]
    cdef int n_bytes = parents_pool.shape[1]
    cdef uint8_t[:, :] offspring = np.empty((n_offspring, n_bytes), dtype=np.uint8)
    cdef int i, j, cross_byte, cross_bit, limit_byte
    cdef uint8_t mask

    with nogil:
        for i in prange(n_offspring, schedule='static'):
            cross_byte = crossover_bits[i] >> 3
            cross_bit = crossover_bits[i] & 7
            mask = <uint8_t>(0xFF << (8 - cross_bit)) if cross_bit > 0 else 0
            limit_byte = cross_byte if cross_byte < n_bytes else n_bytes

            for j in range(limit_byte):
                offspring[i, j] = parents_pool[p1_indices[i], j]

            if cross_byte < n_bytes:
                offspring[i, cross_byte] = (parents_pool[p1_indices[i], cross_byte] & mask) | \
                                            (parents_pool[p2_indices[i], cross_byte] & (<uint8_t>~mask))

            for j in range(cross_byte + 1, n_bytes):
                offspring[i, j] = parents_pool[p2_indices[i], j]

    return np.asarray(offspring)


def batch_segment_crossover_packed(const uint8_t[:, :] parents_pool,
                                   const int32_t[:] p1_indices,
                                   const int32_t[:] p2_indices,
                                   const uint64_t[:] seeds,
                                   int feat_bits,
                                   int model_sel_bits,
                                   int total_bits):
    """
    Segment-aware OpenMP crossover:
    - Feature mask [0 .. feat_bits): uniform bit-level crossover (zero positional bias).
    - Model + Params [feat_bits .. total_bits): uniform param crossover when parents share model_id,
      otherwise 50/50 intact block inheritance from p1 or p2 so parameters match their model architecture.
    """
    cdef int n_offspring = p1_indices.shape[0]
    cdef int n_bytes = parents_pool.shape[1]
    cdef uint8_t[:, :] offspring = np.zeros((n_offspring, n_bytes), dtype=np.uint8)
    cdef int i, j, b, byte_idx, bit_idx, p1_idx, p2_idx, chosen_idx
    cdef uint64_t st
    cdef uint8_t rmask, bit_mask
    cdef long long m1, m2
    cdef int tail_Bits = total_bits & 7
    cdef uint8_t last_byte_mask = <uint8_t>(0xFF << (8 - tail_Bits)) if tail_Bits > 0 else 0xFF

    with nogil:
        for i in prange(n_offspring, schedule='static'):
            st = seeds[i]
            p1_idx = p1_indices[i]
            p2_idx = p2_indices[i]

            # 1. Uniform byte-wise crossover across full array first
            for j in range(n_bytes):
                rmask = <uint8_t>(_splitmix64(&st) & 0xFF)
                offspring[i, j] = (parents_pool[p1_idx, j] & rmask) | (parents_pool[p2_idx, j] & (<uint8_t>~rmask))

            # 2. If parents represent different model families, inherit intact [model | params] block 50/50
            if feat_bits < total_bits and model_sel_bits > 0:
                m1 = 0
                m2 = 0
                for b in range(model_sel_bits):
                    byte_idx = (feat_bits + b) >> 3
                    bit_idx = (feat_bits + b) & 7
                    m1 = (m1 << 1) | ((parents_pool[p1_idx, byte_idx] >> (7 - bit_idx)) & 1)
                    m2 = (m2 << 1) | ((parents_pool[p2_idx, byte_idx] >> (7 - bit_idx)) & 1)
                if m1 != m2:
                    chosen_idx = p1_idx if (_splitmix64(&st) & 1) == 0 else p2_idx
                    for b in range(feat_bits, total_bits):
                        byte_idx = b >> 3
                        bit_idx = b & 7
                        bit_mask = <uint8_t>(1 << (7 - bit_idx))
                        if parents_pool[chosen_idx, byte_idx] & bit_mask:
                            offspring[i, byte_idx] |= bit_mask
                        else:
                            offspring[i, byte_idx] &= (<uint8_t>~bit_mask)

            # 3. Zero padding bits past total_bits
            if n_bytes > 0:
                offspring[i, n_bytes - 1] &= last_byte_mask

    return np.asarray(offspring)


def batch_mutation_packed(uint8_t[:, :] offspring_pool,
                          double mutation_rate,
                          const double[:, :] random_matrix,
                          int total_bits):
    """Parallel mutation given an explicit float64 random_matrix (compatibility)."""
    cdef int n_pop = offspring_pool.shape[0]
    cdef int i, j, byte_idx, bit_idx

    with nogil:
        for i in prange(n_pop, schedule='static'):
            for j in range(total_bits):
                if random_matrix[i, j] < mutation_rate:
                    byte_idx = j >> 3
                    bit_idx = j & 7
                    offspring_pool[i, byte_idx] ^= (1 << (7 - bit_idx))

    return np.asarray(offspring_pool)


def batch_mutation_prng_packed(uint8_t[:, :] offspring_pool,
                               double mutation_rate,
                               const uint64_t[:] seeds,
                               int total_bits):
    """Zero-allocation OpenMP mutation drawing SplitMix64 random uniforms in C registers."""
    cdef int n_pop = offspring_pool.shape[0]
    cdef int i, j, byte_idx, bit_idx
    cdef uint64_t st

    with nogil:
        for i in prange(n_pop, schedule='static'):
            st = seeds[i]
            for j in range(total_bits):
                if _rand_uniform(&st) < mutation_rate:
                    byte_idx = j >> 3
                    bit_idx = j & 7
                    offspring_pool[i, byte_idx] ^= (1 << (7 - bit_idx))

    return np.asarray(offspring_pool)


# --- Legacy int8 Helpers (kept for test_core.py compatibility) ---

def fast_binary_to_decimal(const int8_t[:] binary):
    cdef long long res = 0
    cdef int i, n = binary.shape[0]
    for i in range(n):
        res = (res << 1) | binary[i]
    return res


def fast_crossover(const int8_t[:] parent1,
                   const int8_t[:] parent2,
                   int crossover_point):
    cdef int n = parent1.shape[0]
    cdef int8_t[:] child = np.empty(n, dtype=np.int8)
    cdef int i
    for i in range(crossover_point):
        child[i] = parent1[i]
    for i in range(crossover_point, n):
        child[i] = parent2[i]
    return np.asarray(child)


def fast_mutation(int8_t[:] genes,
                  double mutation_rate,
                  const double[:] random_values):
    cdef int n = genes.shape[0]
    cdef int i
    for i in range(n):
        if random_values[i] < mutation_rate:
            genes[i] = 1 - genes[i]
    return np.asarray(genes)


# --- Classification Metrics (Binary & Multiclass) ---

def fast_binary_metrics(const int64_t[:] y_true, const int64_t[:] y_pred):
    """Single-pass C binary classification metrics assuming labels in {0, 1}."""
    cdef int n = y_true.shape[0]
    cdef long long tp = 0, tn = 0, fp = 0, fn = 0
    cdef int i

    with nogil:
        for i in range(n):
            if y_true[i] == 1:
                if y_pred[i] == 1:
                    tp += 1
                else:
                    fn += 1
            else:
                if y_pred[i] == 1:
                    fp += 1
                else:
                    tn += 1

    cdef double acc = (tp + tn) / float(n) if n > 0 else 0.0
    cdef double prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    cdef double recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    cdef double f1 = (2.0 * prec * recall) / (prec + recall) if (prec + recall) > 0 else 0.0
    cdef double mcc_num = <double>((tp * tn) - (fp * fn))
    cdef double mcc_den_sq = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    cdef double mcc = mcc_num / sqrt(mcc_den_sq) if mcc_den_sq > 0 else 0.0

    return mcc, acc, f1, prec, recall, [[tn, fp], [fn, tp]]


def fast_classification_metrics(const int64_t[:] y_true, const int64_t[:] y_pred, int n_classes=2):
    """
    Single-pass C metrics for binary (n_classes == 2) or multiclass (n_classes > 2) encoded labels 0..K-1.
    Uses Gorodkin's R_K multiclass MCC and macro-averaged precision, recall, F1 for K > 2.
    """
    if n_classes <= 2:
        return fast_binary_metrics(y_true, y_pred)

    cdef int n = y_true.shape[0]
    cdef int64_t[:, :] cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    cdef int64_t[:] t_sum = np.zeros(n_classes, dtype=np.int64)
    cdef int64_t[:] p_sum = np.zeros(n_classes, dtype=np.int64)
    cdef int i, k
    cdef int64_t yt, yp, correct = 0

    with nogil:
        for i in range(n):
            yt = y_true[i]
            yp = y_pred[i]
            if 0 <= yt < n_classes and 0 <= yp < n_classes:
                cm[yt, yp] += 1
                t_sum[yt] += 1
                p_sum[yp] += 1
                if yt == yp:
                    correct += 1

    cdef double acc = correct / float(n) if n > 0 else 0.0
    cdef double prec_sum = 0.0, rec_sum = 0.0, f1_sum = 0.0
    cdef double pk, rk
    for k in range(n_classes):
        pk = cm[k, k] / float(p_sum[k]) if p_sum[k] > 0 else 0.0
        rk = cm[k, k] / float(t_sum[k]) if t_sum[k] > 0 else 0.0
        prec_sum += pk
        rec_sum += rk
        if (pk + rk) > 0:
            f1_sum += (2.0 * pk * rk) / (pk + rk)

    cdef double prec = prec_sum / n_classes
    cdef double recall = rec_sum / n_classes
    cdef double f1 = f1_sum / n_classes

    # Gorodkin multiclass MCC: (c*s - sum(p_k * t_k)) / sqrt((s^2 - sum(p_k^2)) * (s^2 - sum(t_k^2)))
    cdef double s = float(n)
    cdef double sum_pt = 0.0, sum_p2 = 0.0, sum_t2 = 0.0
    for k in range(n_classes):
        sum_pt += float(p_sum[k]) * float(t_sum[k])
        sum_p2 += float(p_sum[k]) * float(p_sum[k])
        sum_t2 += float(t_sum[k]) * float(t_sum[k])

    cdef double mcc_num = float(correct) * s - sum_pt
    cdef double mcc_den_sq = (s * s - sum_p2) * (s * s - sum_t2)
    cdef double mcc = mcc_num / sqrt(mcc_den_sq) if mcc_den_sq > 0 else 0.0

    return mcc, acc, f1, prec, recall, np.asarray(cm).tolist()
