# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
cimport cython
from libc.stdint cimport uint8_t, int8_t, uint64_t, int32_t, int64_t
from libc.math cimport sqrt, log, pow as c_pow
from libc.string cimport memcpy
from cython.parallel import prange


cdef inline uint64_t _splitmix64(uint64_t* state) noexcept nogil:
    cdef uint64_t z = state[0] + <uint64_t>0x9E3779B97F4A7C15ULL
    state[0] = z
    z = (z ^ (z >> 30)) * <uint64_t>0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * <uint64_t>0x94D049BB133111EBULL
    return z ^ (z >> 31)


cdef inline double _rand_uniform(uint64_t* state) noexcept nogil:
    return (_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0)


cdef inline uint64_t _extract_bits_ptr(const uint8_t* ptr, int start_bit, int n_bits) noexcept nogil:
    cdef uint64_t res = 0
    cdef int bit_pos = start_bit
    cdef int rem = n_bits
    cdef int byte_idx, bit_off, take
    cdef uint8_t b

    while rem > 0:
        byte_idx = bit_pos >> 3
        bit_off = bit_pos & 7
        take = 8 - bit_off
        if take > rem:
            take = rem
        b = (ptr[byte_idx] >> (8 - bit_off - take)) & <uint8_t>((1 << take) - 1)
        res = (res << take) | <uint64_t>b
        bit_pos += take
        rem -= take
    return res


cdef inline uint64_t _extract_bits_nogil(const uint8_t[:] packed, int start_bit, int n_bits) noexcept nogil:
    cdef uint64_t res = 0
    cdef int i, byte_idx, bit_idx
    for i in range(n_bits):
        byte_idx = (start_bit + i) >> 3
        bit_idx = (start_bit + i) & 7
        res = (res << 1) | <uint64_t>((packed[byte_idx] >> (7 - bit_idx)) & 1)
    return res


cdef inline int _popcount_byte(uint8_t b) noexcept nogil:
    cdef uint8_t v = b
    v = v - ((v >> 1) & 0x55)
    v = (v & 0x33) + ((v >> 2) & 0x33)
    return <int>(((v + (v >> 4)) & 0x0F))


# --- Bit-Packed Operations ---

def pack_bits(const int8_t[:] unpacked):
    """Packs an int8 array of 0s and 1s into an MSB-first uint8 array."""
    cdef int n = unpacked.shape[0]
    cdef int packed_n = (n + 7) >> 3
    packed_arr = np.zeros(packed_n, dtype=np.uint8)
    cdef uint8_t[::1] packed = packed_arr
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

    return packed_arr


def unpack_bits(const uint8_t[:] packed, int original_n):
    """Unpacks an MSB-first uint8 array back into an int8 array of 0s and 1s."""
    if original_n < 0:
        raise ValueError(f"original_n must be >= 0, got {original_n}")
    cdef int n_bytes = packed.shape[0]
    if original_n > n_bytes * 8:
        raise ValueError(f"original_n ({original_n}) exceeds packed capacity ({n_bytes * 8} bits)")

    unpacked_arr = np.zeros(original_n, dtype=np.int8)
    cdef int8_t[::1] unpacked = unpacked_arr
    cdef int i, byte_idx, bit_idx
    cdef uint8_t byte_val

    for byte_idx in range(n_bytes):
        byte_val = packed[byte_idx]
        for bit_idx in range(8):
            i = (byte_idx << 3) + bit_idx
            if i < original_n:
                unpacked[i] = (byte_val >> (7 - bit_idx)) & 1

    return unpacked_arr


def count_set_bits_packed(const uint8_t[:] packed, int n_bits):
    """Counts set bits in the first n_bits of an MSB-first packed uint8 array without unpacking."""
    if n_bits < 0:
        raise ValueError(f"n_bits must be >= 0, got {n_bits}")
    cdef int n_bytes = packed.shape[0]
    if n_bits > n_bytes * 8:
        raise ValueError(f"n_bits ({n_bits}) exceeds packed capacity ({n_bytes * 8} bits)")

    cdef int full_bytes = n_bits >> 3
    cdef int rem_bits = n_bits & 7
    cdef int total = 0
    cdef int i
    cdef uint8_t mask

    with nogil:
        for i in range(full_bytes):
            total += _popcount_byte(packed[i])
        if rem_bits > 0:
            mask = <uint8_t>(0xFF << (8 - rem_bits))
            total += _popcount_byte(packed[full_bytes] & mask)
    return total


def fast_binary_to_decimal_packed(const uint8_t[::1] packed, int start_bit, int n_bits):
    """Extracts an unsigned decimal value from a bit-packed array."""
    if n_bits <= 0:
        return 0
    if start_bit < 0 or n_bits > 62:
        raise ValueError(f"Invalid bit slice start_bit={start_bit}, n_bits={n_bits} (max 62 bits).")
    if start_bit + n_bits > packed.shape[0] * 8:
        raise ValueError(
            f"Bit slice [{start_bit}, {start_bit + n_bits}) exceeds packed buffer ({packed.shape[0] * 8} bits)."
        )
    return <long long>_extract_bits_ptr(&packed[0], start_bit, n_bits)


# --- Unified Dynamic Decoder ---

def decode_individual(const uint8_t[::1] packed,
                      int feat_bits,
                      int model_sel_bits,
                      list param_names,
                      list param_categories,
                      const int32_t[:, ::1] model_layouts):
    """
    Decodes phenotype parameters dynamically based on a layout array.
    model_layouts row: [num_params, p1_name_idx, p1_bits, p1_type, p1_e1, p1_e2, p1_e3, ...]
    """
    cdef int n_models = model_layouts.shape[0]
    cdef int layout_cols = model_layouts.shape[1]
    cdef int total_cap_bits = packed.shape[0] * 8

    if n_models <= 0 or layout_cols < 1:
        raise ValueError("model_layouts must have at least 1 model row and 1 column.")
    if feat_bits < 0 or model_sel_bits < 0 or model_sel_bits > 62:
        raise ValueError(f"Invalid feat_bits={feat_bits}, model_sel_bits={model_sel_bits}.")
    if feat_bits + model_sel_bits > total_cap_bits:
        raise ValueError("Packed buffer too small for feature + model_selection bits.")

    cdef const uint8_t* ptr = &packed[0] if packed.shape[0] > 0 else NULL
    cdef int model_selection = 0
    if model_sel_bits > 0:
        model_selection = <int>(_extract_bits_ptr(ptr, feat_bits, model_sel_bits) % <uint64_t>n_models)

    cdef int num_params = model_layouts[model_selection, 0]
    if num_params < 0 or (1 + num_params * 6) > layout_cols:
        raise ValueError(f"Invalid num_params={num_params} for layout width {layout_cols}.")

    cdef dict model_param = {}
    cdef int current_bit = feat_bits + model_sel_bits

    cdef int i, name_idx, p_bits, p_type, e1, e2, e3, n_cats
    cdef uint64_t val, max_code, m_val, e_val, s_bit
    cdef double s_val, frac
    cdef list cat_list

    for i in range(num_params):
        name_idx = model_layouts[model_selection, 1 + i * 6]
        p_bits = model_layouts[model_selection, 2 + i * 6]
        p_type = model_layouts[model_selection, 3 + i * 6]
        e1 = model_layouts[model_selection, 4 + i * 6]
        e2 = model_layouts[model_selection, 5 + i * 6]
        e3 = model_layouts[model_selection, 6 + i * 6]

        if p_bits < 0 or p_bits > 62 or (current_bit + p_bits) > total_cap_bits:
            raise ValueError(
                f"Parameter {i} bit slice [{current_bit}, {current_bit + p_bits}) out of bounds ({total_cap_bits})."
            )

        # 0 = INT (e1 = min_val, e2 = max_val if > min_val)
        if p_type == 0:
            val = _extract_bits_ptr(ptr, current_bit, p_bits)
            max_code = (<uint64_t>1 << p_bits) - 1 if p_bits > 0 else 0
            if e2 > e1 and max_code > 0 and (<uint64_t>e1 + max_code) != <uint64_t>e2:
                model_param[param_names[name_idx]] = <long long>(e1 + <long long>((val * <uint64_t>(e2 - e1)) // max_code))
            else:
                model_param[param_names[name_idx]] = <long long>val + e1
            current_bit += p_bits

        # 1 = CATEGORICAL (e1 = category_list_idx)
        elif p_type == 1:
            val = _extract_bits_ptr(ptr, current_bit, p_bits)
            cat_list = param_categories[e1]
            n_cats = len(cat_list)
            model_param[param_names[name_idx]] = cat_list[<int>(val % <uint64_t>n_cats)] if n_cats > 0 else None
            current_bit += p_bits

        # 2 = FLOAT (e1 = m_bits, e2 = e_bits, e3 = s_bits) — log-uniform decade coverage
        elif p_type == 2:
            if e1 < 0 or e2 < 0 or e3 < 0 or e1 > 30 or e2 > 16 or e3 > 16:
                raise ValueError(f"Invalid float bit widths (m={e1}, e={e2}, s={e3}).")
            m_val = _extract_bits_ptr(ptr, current_bit, e1) if e1 > 0 else 0
            current_bit += e1
            s_val = 1.0
            if e3 > 0:
                s_bit = _extract_bits_ptr(ptr, current_bit, e3)
                s_val = 1.0 if s_bit == 0 else -1.0
                current_bit += e3
            e_val = _extract_bits_ptr(ptr, current_bit, e2) if e2 > 0 else 0
            if e_val > 300:
                e_val = 300
            current_bit += e2
            frac = (<double>m_val / <double>(<uint64_t>1 << e1)) if e1 > 0 else 0.0
            model_param[param_names[name_idx]] = c_pow(10.0, s_val * (<double>e_val + frac))

    return model_selection, model_param


# --- Evolution Operations on Packed Data ---

def fast_crossover_packed(const uint8_t[::1] p1,
                          const uint8_t[::1] p2,
                          int crossover_bit,
                          int total_bits):
    """Single-point bit-level crossover on packed uint8 arrays using memcpy."""
    cdef int n_bytes = p1.shape[0]
    if p2.shape[0] < n_bytes:
        raise ValueError("p2 buffer shorter than p1.")
    if total_bits < 0 or ((total_bits + 7) >> 3) > n_bytes:
        raise ValueError(f"total_bits ({total_bits}) exceeds buffer size ({n_bytes * 8}).")
    if crossover_bit < 0 or crossover_bit > total_bits:
        raise ValueError(f"crossover_bit ({crossover_bit}) out of [0, {total_bits}].")

    child_arr = np.empty(n_bytes, dtype=np.uint8)
    if n_bytes == 0:
        return child_arr
    cdef uint8_t[::1] child = child_arr
    cdef int cross_byte = crossover_bit >> 3
    cdef int cross_bit = crossover_bit & 7
    cdef int prefix = cross_byte if cross_byte < n_bytes else n_bytes
    cdef uint8_t mask

    if prefix > 0:
        memcpy(&child[0], &p1[0], prefix)

    if cross_byte < n_bytes:
        mask = <uint8_t>(0xFF << (8 - cross_bit)) if cross_bit > 0 else 0
        child[cross_byte] = (p1[cross_byte] & mask) | (p2[cross_byte] & (<uint8_t>~mask))
        if cross_byte + 1 < n_bytes:
            memcpy(&child[cross_byte + 1], &p2[cross_byte + 1], n_bytes - cross_byte - 1)

    return child_arr


def fast_mutation_packed(uint8_t[::1] packed,
                         double mutation_rate,
                         const double[::1] random_values,
                         int total_bits):
    """Bit-level mutation on packed uint8 arrays given uniform random values."""
    if total_bits < 0 or ((total_bits + 7) >> 3) > packed.shape[0]:
        raise ValueError(f"total_bits ({total_bits}) exceeds packed buffer ({packed.shape[0] * 8}).")
    if random_values.shape[0] < total_bits:
        raise ValueError("random_values shorter than total_bits.")

    cdef int i
    cdef uint8_t* p_ptr = &packed[0] if total_bits > 0 else NULL
    cdef const double* r_ptr = &random_values[0] if total_bits > 0 else NULL
    for i in range(total_bits):
        if r_ptr[i] < mutation_rate:
            p_ptr[i >> 3] ^= <uint8_t>(1 << (7 - (i & 7)))
    return packed.base if packed.base is not None else np.asarray(packed)


# --- Parallel Batch Operations (OpenMP) ---

def batch_crossover_packed(const uint8_t[:, :] parents_pool,
                           const int32_t[:] p1_indices,
                           const int32_t[:] p2_indices,
                           const int32_t[:] crossover_bits,
                           int total_bits):
    """Parallel single-point crossover using OpenMP (kept for compatibility)."""
    cdef int n_parents = parents_pool.shape[0]
    cdef int n_offspring = p1_indices.shape[0]
    cdef int n_bytes = parents_pool.shape[1]

    if p2_indices.shape[0] < n_offspring or crossover_bits.shape[0] < n_offspring:
        raise ValueError("p2_indices and crossover_bits must match p1_indices length.")
    if total_bits < 0 or ((total_bits + 7) >> 3) > n_bytes:
        raise ValueError(f"total_bits ({total_bits}) exceeds parents_pool width ({n_bytes * 8}).")

    cdef int i
    for i in range(n_offspring):
        if p1_indices[i] < 0 or p1_indices[i] >= n_parents or p2_indices[i] < 0 or p2_indices[i] >= n_parents:
            raise IndexError(f"Parent index out of range at offspring {i}.")
        if crossover_bits[i] < 0 or crossover_bits[i] > total_bits:
            raise ValueError(f"crossover_bits[{i}]={crossover_bits[i]} out of [0, {total_bits}].")

    offspring_arr = np.empty((n_offspring, n_bytes), dtype=np.uint8)
    cdef uint8_t[:, ::1] offspring = offspring_arr
    cdef int j, cross_byte, cross_bit, limit_byte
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

    return offspring_arr


def batch_segment_crossover_packed(const uint8_t[:, :] parents_pool,
                                   const int32_t[:] p1_indices,
                                   const int32_t[:] p2_indices,
                                   const uint64_t[:] seeds,
                                   int feat_bits,
                                   int model_sel_bits,
                                   int total_bits,
                                   int n_models=0):
    """
    Segment-aware OpenMP crossover using 64-bit SplitMix64 chunks:
    - Feature mask [0 .. feat_bits): uniform bit-level crossover (zero positional bias).
    - Model + Params [feat_bits .. total_bits): uniform param crossover when parents share model_id
      (mod n_models when n_models > 0), otherwise 50/50 intact block inheritance from p1 or p2.
    """
    cdef int n_parents = parents_pool.shape[0]
    cdef int n_offspring = p1_indices.shape[0]
    cdef int n_bytes = parents_pool.shape[1]

    if p2_indices.shape[0] < n_offspring or seeds.shape[0] < n_offspring:
        raise ValueError("p2_indices and seeds must match p1_indices length.")
    if feat_bits < 0 or model_sel_bits < 0 or model_sel_bits > 62 or total_bits < feat_bits:
        raise ValueError("Invalid bit segment boundaries.")
    if ((total_bits + 7) >> 3) > n_bytes:
        raise ValueError(f"total_bits ({total_bits}) exceeds parents_pool width ({n_bytes * 8}).")

    cdef int i
    for i in range(n_offspring):
        if p1_indices[i] < 0 or p1_indices[i] >= n_parents or p2_indices[i] < 0 or p2_indices[i] >= n_parents:
            raise IndexError(f"Parent index out of range at offspring {i}.")

    offspring_arr = np.zeros((n_offspring, n_bytes), dtype=np.uint8)
    cdef uint8_t[:, ::1] offspring = offspring_arr
    cdef int j, k, b, byte_idx, bit_idx, p1_idx, p2_idx, chosen_idx
    cdef uint64_t st, rword, m1, m2
    cdef uint8_t rmask, bit_mask
    cdef int tail_bits = total_bits & 7
    cdef uint8_t last_byte_mask = <uint8_t>(0xFF << (8 - tail_bits)) if tail_bits > 0 else 0xFF
    cdef bint diff_model

    with nogil:
        for i in prange(n_offspring, schedule='static'):
            st = seeds[i]
            p1_idx = p1_indices[i]
            p2_idx = p2_indices[i]

            # 1. Uniform crossover consuming all 64 bits (8 bytes) per SplitMix64 draw
            j = 0
            while j < n_bytes:
                rword = _splitmix64(&st)
                for k in range(8):
                    if j >= n_bytes:
                        break
                    rmask = <uint8_t>((rword >> (k * 8)) & 0xFF)
                    offspring[i, j] = (parents_pool[p1_idx, j] & rmask) | (parents_pool[p2_idx, j] & (<uint8_t>~rmask))
                    j = j + 1

            # 2. If parents represent different model families, inherit intact [model | params] block 50/50
            if feat_bits < total_bits and model_sel_bits > 0:
                m1 = 0
                m2 = 0
                for b in range(model_sel_bits):
                    byte_idx = (feat_bits + b) >> 3
                    bit_idx = (feat_bits + b) & 7
                    m1 = (m1 << 1) | <uint64_t>((parents_pool[p1_idx, byte_idx] >> (7 - bit_idx)) & 1)
                    m2 = (m2 << 1) | <uint64_t>((parents_pool[p2_idx, byte_idx] >> (7 - bit_idx)) & 1)
                if n_models > 0:
                    diff_model = (m1 % <uint64_t>n_models) != (m2 % <uint64_t>n_models)
                else:
                    diff_model = m1 != m2
                if diff_model:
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

    return offspring_arr


def batch_mutation_packed(uint8_t[:, :] offspring_pool,
                          double mutation_rate,
                          const double[:, :] random_matrix,
                          int total_bits):
    """Parallel mutation given an explicit float64 random_matrix (compatibility)."""
    cdef int n_pop = offspring_pool.shape[0]
    if total_bits < 0 or ((total_bits + 7) >> 3) > offspring_pool.shape[1]:
        raise ValueError(f"total_bits ({total_bits}) exceeds offspring_pool width.")
    if random_matrix.shape[0] < n_pop or random_matrix.shape[1] < total_bits:
        raise ValueError("random_matrix dimensions smaller than (n_pop, total_bits).")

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
    """
    Zero-allocation OpenMP mutation drawing SplitMix64 random uniforms in C registers.
    Uses O(L * p_m) geometric-skip jumping when 0 < mutation_rate < 0.05 (100x+ faster on wide genomes).
    """
    cdef int n_pop = offspring_pool.shape[0]
    if total_bits < 0 or ((total_bits + 7) >> 3) > offspring_pool.shape[1]:
        raise ValueError(f"total_bits ({total_bits}) exceeds offspring_pool width.")
    if seeds.shape[0] < n_pop:
        raise ValueError("seeds length smaller than n_pop.")
    if mutation_rate <= 0.0 or total_bits == 0:
        return np.asarray(offspring_pool)

    cdef int i, j, byte_idx, bit_idx, skip
    cdef uint64_t st
    cdef double u, inv_log_1mp
    cdef bint use_geom = mutation_rate < 0.05

    if use_geom:
        inv_log_1mp = 1.0 / log(1.0 - mutation_rate)
    else:
        inv_log_1mp = 0.0

    with nogil:
        for i in prange(n_pop, schedule='static'):
            st = seeds[i]
            if use_geom:
                j = -1
                while True:
                    u = _rand_uniform(&st)
                    if u <= 1e-16:
                        u = 1e-16
                    skip = 1 + <int>(log(u) * inv_log_1mp)
                    j = j + skip
                    if j >= total_bits:
                        break
                    byte_idx = j >> 3
                    bit_idx = j & 7
                    offspring_pool[i, byte_idx] ^= (1 << (7 - bit_idx))
            else:
                for j in range(total_bits):
                    if _rand_uniform(&st) < mutation_rate:
                        byte_idx = j >> 3
                        bit_idx = j & 7
                        offspring_pool[i, byte_idx] ^= (1 << (7 - bit_idx))

    return np.asarray(offspring_pool)


# --- Legacy int8 Helpers (kept for test_core.py compatibility) ---

def fast_binary_to_decimal(const int8_t[:] binary):
    cdef uint64_t res = 0
    cdef int i, n = binary.shape[0]
    if n > 62:
        raise ValueError(f"binary length ({n}) exceeds 62 bits.")
    for i in range(n):
        res = (res << 1) | <uint64_t>(1 if binary[i] else 0)
    return <long long>res


def fast_crossover(const int8_t[:] parent1,
                   const int8_t[:] parent2,
                   int crossover_point):
    cdef int n = parent1.shape[0]
    if parent2.shape[0] < n:
        raise ValueError("parent2 shorter than parent1.")
    if crossover_point < 0 or crossover_point > n:
        raise ValueError(f"crossover_point ({crossover_point}) out of [0, {n}].")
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
    if random_values.shape[0] < n:
        raise ValueError("random_values shorter than genes.")
    cdef int i
    for i in range(n):
        if random_values[i] < mutation_rate:
            genes[i] = 1 - genes[i]
    return np.asarray(genes)


# --- Classification Metrics (Binary & Multiclass) ---

def fast_binary_metrics(const int64_t[:] y_true, const int64_t[:] y_pred):
    """Single-pass C binary classification metrics assuming labels in {0, 1}."""
    cdef int n = y_true.shape[0]
    if y_pred.shape[0] != n:
        raise ValueError(f"y_true ({n}) and y_pred ({y_pred.shape[0]}) length mismatch.")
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
    if n_classes < 1:
        raise ValueError(f"n_classes must be >= 1, got {n_classes}.")
    cdef int n = y_true.shape[0]
    if y_pred.shape[0] != n:
        raise ValueError(f"y_true ({n}) and y_pred ({y_pred.shape[0]}) length mismatch.")
    if n_classes <= 2:
        return fast_binary_metrics(y_true, y_pred)

    cdef int64_t[:, :] cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    cdef int64_t[:] t_sum = np.zeros(n_classes, dtype=np.int64)
    cdef int64_t[:] p_sum = np.zeros(n_classes, dtype=np.int64)
    cdef int i, k
    cdef int64_t yt, yp, correct = 0, valid_n = 0

    with nogil:
        for i in range(n):
            yt = y_true[i]
            yp = y_pred[i]
            if 0 <= yt < n_classes and 0 <= yp < n_classes:
                cm[yt, yp] += 1
                t_sum[yt] += 1
                p_sum[yp] += 1
                valid_n += 1
                if yt == yp:
                    correct += 1

    cdef double s = float(valid_n)
    cdef double acc = correct / s if valid_n > 0 else 0.0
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

    # Gorodkin multiclass MCC using valid_n so out-of-range labels cannot corrupt denominator
    cdef double sum_pt = 0.0, sum_p2 = 0.0, sum_t2 = 0.0
    for k in range(n_classes):
        sum_pt += float(p_sum[k]) * float(t_sum[k])
        sum_p2 += float(p_sum[k]) * float(p_sum[k])
        sum_t2 += float(t_sum[k]) * float(t_sum[k])

    cdef double mcc_num = float(correct) * s - sum_pt
    cdef double mcc_den_sq = (s * s - sum_p2) * (s * s - sum_t2)
    cdef double mcc = mcc_num / sqrt(mcc_den_sq) if mcc_den_sq > 0 else 0.0

    return mcc, acc, f1, prec, recall, np.asarray(cm).tolist()
