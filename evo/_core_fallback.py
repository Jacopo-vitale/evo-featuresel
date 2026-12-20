"""Pure-NumPy fallback matching evo.core MSB-first bit-packed semantics when Cython extension is unbuilt."""
import math
import numpy as np

_MASK64 = (1 << 64) - 1
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _splitmix64(state: int):
    z = (state + 0x9E3779B97F4A7C15) & _MASK64
    new_state = z
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64, new_state


def _rand_uniform(state: int):
    val, new_state = _splitmix64(state)
    return (val >> 11) * (1.0 / 9007199254740992.0), new_state


def pack_bits(unpacked) -> np.ndarray:
    arr = np.asarray(unpacked, dtype=np.uint8)
    return np.packbits(arr, bitorder="big")


def unpack_bits(packed, original_n: int) -> np.ndarray:
    if original_n < 0:
        raise ValueError(f"original_n must be >= 0, got {original_n}")
    arr = np.asarray(packed, dtype=np.uint8)
    if original_n > len(arr) * 8:
        raise ValueError(f"original_n ({original_n}) exceeds packed capacity ({len(arr) * 8} bits)")
    return np.unpackbits(arr, count=original_n, bitorder="big").astype(np.int8)


def count_set_bits_packed(packed, n_bits: int) -> int:
    if n_bits < 0:
        raise ValueError(f"n_bits must be >= 0, got {n_bits}")
    arr = np.asarray(packed, dtype=np.uint8)
    if n_bits > len(arr) * 8:
        raise ValueError(f"n_bits ({n_bits}) exceeds packed capacity ({len(arr) * 8} bits)")
    full_bytes = n_bits >> 3
    rem_bits = n_bits & 7
    total = int(_POPCOUNT_LUT[arr[:full_bytes]].sum()) if full_bytes > 0 else 0
    if rem_bits > 0:
        mask = np.uint8((0xFF << (8 - rem_bits)) & 0xFF)
        total += int(_POPCOUNT_LUT[arr[full_bytes] & mask])
    return total


def fast_binary_to_decimal_packed(packed, start_bit: int, n_bits: int) -> int:
    if n_bits <= 0:
        return 0
    arr = np.asarray(packed, dtype=np.uint8)
    if start_bit < 0 or n_bits > 62:
        raise ValueError(f"Invalid bit slice start_bit={start_bit}, n_bits={n_bits} (max 62 bits).")
    if start_bit + n_bits > len(arr) * 8:
        raise ValueError(f"Bit slice [{start_bit}, {start_bit + n_bits}) exceeds packed buffer ({len(arr) * 8} bits).")
    bits = unpack_bits(arr, start_bit + n_bits)[start_bit : start_bit + n_bits]
    res = 0
    for b in bits:
        res = (res << 1) | int(b)
    return res


def decode_individual(packed, feat_bits: int, model_sel_bits: int, param_names: list, param_categories: list, model_layouts):
    arr = np.asarray(packed, dtype=np.uint8)
    n_models = model_layouts.shape[0]
    layout_cols = model_layouts.shape[1]
    total_cap_bits = len(arr) * 8

    if n_models <= 0 or layout_cols < 1:
        raise ValueError("model_layouts must have at least 1 model row and 1 column.")
    if feat_bits < 0 or model_sel_bits < 0 or model_sel_bits > 62:
        raise ValueError(f"Invalid feat_bits={feat_bits}, model_sel_bits={model_sel_bits}.")
    if feat_bits + model_sel_bits > total_cap_bits:
        raise ValueError("Packed buffer too small for feature + model_selection bits.")

    model_selection = 0
    if model_sel_bits > 0:
        model_selection = fast_binary_to_decimal_packed(arr, feat_bits, model_sel_bits) % n_models

    num_params = int(model_layouts[model_selection, 0])
    if num_params < 0 or (1 + num_params * 6) > layout_cols:
        raise ValueError(f"Invalid num_params={num_params} for layout width {layout_cols}.")

    model_param = {}
    current_bit = feat_bits + model_sel_bits

    for i in range(num_params):
        name_idx = int(model_layouts[model_selection, 1 + i * 6])
        p_bits = int(model_layouts[model_selection, 2 + i * 6])
        p_type = int(model_layouts[model_selection, 3 + i * 6])
        e1 = int(model_layouts[model_selection, 4 + i * 6])
        e2 = int(model_layouts[model_selection, 5 + i * 6])
        e3 = int(model_layouts[model_selection, 6 + i * 6])

        if p_bits < 0 or p_bits > 62 or (current_bit + p_bits) > total_cap_bits:
            raise ValueError(
                f"Parameter {i} bit slice [{current_bit}, {current_bit + p_bits}) out of bounds ({total_cap_bits})."
            )

        if p_type == 0:
            val = fast_binary_to_decimal_packed(arr, current_bit, p_bits)
            max_code = (1 << p_bits) - 1 if p_bits > 0 else 0
            if e2 > e1 and max_code > 0 and (e1 + max_code) != e2:
                model_param[param_names[name_idx]] = int(e1 + (val * (e2 - e1)) // max_code)
            else:
                model_param[param_names[name_idx]] = int(val + e1)
            current_bit += p_bits
        elif p_type == 1:
            val = fast_binary_to_decimal_packed(arr, current_bit, p_bits)
            cat_list = param_categories[e1]
            model_param[param_names[name_idx]] = cat_list[val % len(cat_list)] if cat_list else None
            current_bit += p_bits
        elif p_type == 2:
            if e1 < 0 or e2 < 0 or e3 < 0 or e1 > 30 or e2 > 16 or e3 > 16:
                raise ValueError(f"Invalid float bit widths (m={e1}, e={e2}, s={e3}).")
            m_val = fast_binary_to_decimal_packed(arr, current_bit, e1) if e1 > 0 else 0
            current_bit += e1
            s_val = 1.0
            if e3 > 0:
                s_bit = fast_binary_to_decimal_packed(arr, current_bit, e3)
                s_val = 1.0 if s_bit == 0 else -1.0
                current_bit += e3
            e_val = min(300, fast_binary_to_decimal_packed(arr, current_bit, e2)) if e2 > 0 else 0
            current_bit += e2
            frac = (float(m_val) / float(1 << e1)) if e1 > 0 else 0.0
            model_param[param_names[name_idx]] = math.pow(10.0, s_val * (float(e_val) + frac))

    return model_selection, model_param


def fast_crossover_packed(p1, p2, crossover_bit: int, total_bits: int) -> np.ndarray:
    a1 = np.asarray(p1, dtype=np.uint8)
    a2 = np.asarray(p2, dtype=np.uint8)
    n_bytes = len(a1)
    if len(a2) < n_bytes:
        raise ValueError("p2 buffer shorter than p1.")
    if total_bits < 0 or ((total_bits + 7) >> 3) > n_bytes:
        raise ValueError(f"total_bits ({total_bits}) exceeds buffer size ({n_bytes * 8}).")
    if crossover_bit < 0 or crossover_bit > total_bits:
        raise ValueError(f"crossover_bit ({crossover_bit}) out of [0, {total_bits}].")

    u1 = unpack_bits(a1, total_bits)
    u2 = unpack_bits(a2, total_bits)
    child = np.concatenate([u1[:crossover_bit], u2[crossover_bit:]])
    out = np.zeros(n_bytes, dtype=np.uint8)
    packed = pack_bits(child)
    out[: len(packed)] = packed
    return out


def fast_mutation_packed(packed, mutation_rate: float, random_values, total_bits: int) -> np.ndarray:
    arr = np.asarray(packed, dtype=np.uint8)
    if total_bits < 0 or ((total_bits + 7) >> 3) > len(arr):
        raise ValueError(f"total_bits ({total_bits}) exceeds packed buffer ({len(arr) * 8}).")
    rv = np.asarray(random_values)
    if len(rv) < total_bits:
        raise ValueError("random_values shorter than total_bits.")
    u = unpack_bits(arr, total_bits)
    flip = rv[:total_bits] < mutation_rate
    u[flip] = 1 - u[flip]
    out = pack_bits(u)
    packed[: len(out)] = out
    return np.asarray(packed)


def batch_crossover_packed(parents_pool, p1_indices, p2_indices, crossover_bits, total_bits: int) -> np.ndarray:
    n_parents, n_bytes = parents_pool.shape
    n_off = len(p1_indices)
    if len(p2_indices) < n_off or len(crossover_bits) < n_off:
        raise ValueError("p2_indices and crossover_bits must match p1_indices length.")
    out = np.empty((n_off, n_bytes), dtype=np.uint8)
    for i in range(n_off):
        i1, i2 = int(p1_indices[i]), int(p2_indices[i])
        if not (0 <= i1 < n_parents and 0 <= i2 < n_parents):
            raise IndexError(f"Parent index out of range at offspring {i}.")
        out[i] = fast_crossover_packed(parents_pool[i1], parents_pool[i2], int(crossover_bits[i]), total_bits)
    return out


def batch_segment_crossover_packed(
    parents_pool,
    p1_indices,
    p2_indices,
    seeds,
    feat_bits: int,
    model_sel_bits: int,
    total_bits: int,
    n_models: int = 0,
) -> np.ndarray:
    n_parents, n_bytes = parents_pool.shape
    n_off = len(p1_indices)
    if len(p2_indices) < n_off or len(seeds) < n_off:
        raise ValueError("p2_indices and seeds must match p1_indices length.")
    if feat_bits < 0 or model_sel_bits < 0 or model_sel_bits > 62 or total_bits < feat_bits:
        raise ValueError("Invalid bit segment boundaries.")
    if ((total_bits + 7) >> 3) > n_bytes:
        raise ValueError(f"total_bits ({total_bits}) exceeds parents_pool width ({n_bytes * 8}).")

    tail_bits = total_bits & 7
    last_byte_mask = np.uint8((0xFF << (8 - tail_bits)) & 0xFF) if tail_bits > 0 else np.uint8(0xFF)
    out = np.zeros((n_off, n_bytes), dtype=np.uint8)

    for i in range(n_off):
        p1_idx, p2_idx = int(p1_indices[i]), int(p2_indices[i])
        if not (0 <= p1_idx < n_parents and 0 <= p2_idx < n_parents):
            raise IndexError(f"Parent index out of range at offspring {i}.")
        st = int(seeds[i]) & _MASK64
        p1 = parents_pool[p1_idx]
        p2 = parents_pool[p2_idx]

        j = 0
        while j < n_bytes:
            rword, st = _splitmix64(st)
            for k in range(8):
                if j >= n_bytes:
                    break
                rmask = np.uint8((rword >> (k * 8)) & 0xFF)
                out[i, j] = (p1[j] & rmask) | (p2[j] & np.uint8(~rmask & 0xFF))
                j += 1

        if feat_bits < total_bits and model_sel_bits > 0:
            m1 = fast_binary_to_decimal_packed(p1, feat_bits, model_sel_bits)
            m2 = fast_binary_to_decimal_packed(p2, feat_bits, model_sel_bits)
            diff_model = ((m1 % n_models) != (m2 % n_models)) if n_models > 0 else (m1 != m2)
            if diff_model:
                rpick, st = _splitmix64(st)
                chosen = p1 if (rpick & 1) == 0 else p2
                for b in range(feat_bits, total_bits):
                    byte_idx = b >> 3
                    bit_mask = np.uint8(1 << (7 - (b & 7)))
                    if chosen[byte_idx] & bit_mask:
                        out[i, byte_idx] |= bit_mask
                    else:
                        out[i, byte_idx] &= np.uint8(~bit_mask & 0xFF)

        if n_bytes > 0:
            out[i, n_bytes - 1] &= last_byte_mask
    return out


def batch_mutation_packed(offspring_pool, mutation_rate: float, random_matrix, total_bits: int) -> np.ndarray:
    n_pop = offspring_pool.shape[0]
    if total_bits < 0 or ((total_bits + 7) >> 3) > offspring_pool.shape[1]:
        raise ValueError(f"total_bits ({total_bits}) exceeds offspring_pool width.")
    if random_matrix.shape[0] < n_pop or random_matrix.shape[1] < total_bits:
        raise ValueError("random_matrix dimensions smaller than (n_pop, total_bits).")
    for i in range(n_pop):
        fast_mutation_packed(offspring_pool[i], mutation_rate, random_matrix[i], total_bits)
    return np.asarray(offspring_pool)


def batch_mutation_prng_packed(offspring_pool, mutation_rate: float, seeds, total_bits: int) -> np.ndarray:
    n_pop = offspring_pool.shape[0]
    if total_bits < 0 or ((total_bits + 7) >> 3) > offspring_pool.shape[1]:
        raise ValueError(f"total_bits ({total_bits}) exceeds offspring_pool width.")
    if len(seeds) < n_pop:
        raise ValueError("seeds length smaller than n_pop.")
    if mutation_rate <= 0.0 or total_bits == 0:
        return np.asarray(offspring_pool)

    use_geom = mutation_rate < 0.05
    inv_log_1mp = (1.0 / math.log(1.0 - mutation_rate)) if use_geom else 0.0

    for i in range(n_pop):
        st = int(seeds[i]) & _MASK64
        if use_geom:
            j = -1
            while True:
                u, st = _rand_uniform(st)
                if u <= 1e-16:
                    u = 1e-16
                j += 1 + int(math.log(u) * inv_log_1mp)
                if j >= total_bits:
                    break
                offspring_pool[i, j >> 3] ^= np.uint8(1 << (7 - (j & 7)))
        else:
            for j in range(total_bits):
                u, st = _rand_uniform(st)
                if u < mutation_rate:
                    offspring_pool[i, j >> 3] ^= np.uint8(1 << (7 - (j & 7)))
    return np.asarray(offspring_pool)


def fast_binary_to_decimal(binary) -> int:
    if len(binary) > 62:
        raise ValueError(f"binary length ({len(binary)}) exceeds 62 bits.")
    res = 0
    for b in binary:
        res = (res << 1) | (1 if int(b) else 0)
    return res


def fast_crossover(parent1, parent2, crossover_point: int) -> np.ndarray:
    n = len(parent1)
    if len(parent2) < n:
        raise ValueError("parent2 shorter than parent1.")
    if crossover_point < 0 or crossover_point > n:
        raise ValueError(f"crossover_point ({crossover_point}) out of [0, {n}].")
    return np.concatenate([parent1[:crossover_point], parent2[crossover_point:]]).astype(np.int8)


def fast_mutation(genes, mutation_rate: float, random_values) -> np.ndarray:
    if len(random_values) < len(genes):
        raise ValueError("random_values shorter than genes.")
    flip = np.asarray(random_values)[: len(genes)] < mutation_rate
    genes[flip] = 1 - genes[flip]
    return np.asarray(genes)


def fast_binary_metrics(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if len(yt) != len(yp):
        raise ValueError(f"y_true ({len(yt)}) and y_pred ({len(yp)}) length mismatch.")
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt != 1) & (yp != 1)))
    fp = int(np.sum((yt != 1) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp != 1)))
    n = len(yt)
    acc = (tp + tn) / n if n > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    den = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    mcc = ((tp * tn) - (fp * fn)) / np.sqrt(den) if den > 0 else 0.0
    return float(mcc), float(acc), float(f1), float(prec), float(rec), [[tn, fp], [fn, tp]]


def fast_classification_metrics(y_true, y_pred, n_classes: int = 2):
    if n_classes < 1:
        raise ValueError(f"n_classes must be >= 1, got {n_classes}.")
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if len(yt) != len(yp):
        raise ValueError(f"y_true ({len(yt)}) and y_pred ({len(yp)}) length mismatch.")
    if n_classes <= 2:
        return fast_binary_metrics(yt, yp)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    valid = (yt >= 0) & (yt < n_classes) & (yp >= 0) & (yp < n_classes)
    np.add.at(cm, (yt[valid], yp[valid]), 1)
    t_sum = cm.sum(axis=1).astype(np.float64)
    p_sum = cm.sum(axis=0).astype(np.float64)
    diag = np.diag(cm).astype(np.float64)
    correct = float(diag.sum())
    s = float(t_sum.sum())
    acc = correct / s if s > 0 else 0.0
    pk = np.divide(diag, p_sum, out=np.zeros_like(diag), where=p_sum > 0)
    rk = np.divide(diag, t_sum, out=np.zeros_like(diag), where=t_sum > 0)
    f1k = np.divide(2.0 * pk * rk, pk + rk, out=np.zeros_like(diag), where=(pk + rk) > 0)
    mcc_num = correct * s - float(np.dot(p_sum, t_sum))
    mcc_den_sq = (s * s - float(np.dot(p_sum, p_sum))) * (s * s - float(np.dot(t_sum, t_sum)))
    mcc = mcc_num / np.sqrt(mcc_den_sq) if mcc_den_sq > 0 else 0.0
    return float(mcc), float(acc), float(f1k.mean()), float(pk.mean()), float(rk.mean()), cm.tolist()
