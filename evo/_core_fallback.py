"""Pure-NumPy fallback matching evo.core MSB-first bit-packed semantics when Cython extension is unbuilt."""
import numpy as np


def pack_bits(unpacked) -> np.ndarray:
    arr = np.asarray(unpacked, dtype=np.uint8)
    return np.packbits(arr, bitorder="big")


def unpack_bits(packed, original_n: int) -> np.ndarray:
    arr = np.asarray(packed, dtype=np.uint8)
    return np.unpackbits(arr, count=original_n, bitorder="big").astype(np.int8)


def fast_binary_to_decimal_packed(packed, start_bit: int, n_bits: int) -> int:
    if n_bits <= 0:
        return 0
    bits = unpack_bits(packed, start_bit + n_bits)[start_bit : start_bit + n_bits]
    res = 0
    for b in bits:
        res = (res << 1) | int(b)
    return res


def decode_individual(packed, feat_bits: int, model_sel_bits: int, param_names: list, param_categories: list, model_layouts):
    n_models = model_layouts.shape[0]
    model_selection = 0
    if model_sel_bits > 0 and n_models > 0:
        model_selection = fast_binary_to_decimal_packed(packed, feat_bits, model_sel_bits) % n_models

    num_params = int(model_layouts[model_selection, 0])
    model_param = {}
    current_bit = feat_bits + model_sel_bits

    for i in range(num_params):
        name_idx = int(model_layouts[model_selection, 1 + i * 6])
        p_bits = int(model_layouts[model_selection, 2 + i * 6])
        p_type = int(model_layouts[model_selection, 3 + i * 6])
        e1 = int(model_layouts[model_selection, 4 + i * 6])
        e2 = int(model_layouts[model_selection, 5 + i * 6])
        e3 = int(model_layouts[model_selection, 6 + i * 6])

        if p_type == 0:
            val = fast_binary_to_decimal_packed(packed, current_bit, p_bits)
            max_code = (1 << p_bits) - 1
            if e2 > e1 and max_code > 0 and (e1 + max_code) != e2:
                model_param[param_names[name_idx]] = int(e1 + (val * (e2 - e1)) // max_code)
            else:
                model_param[param_names[name_idx]] = int(val + e1)
            current_bit += p_bits
        elif p_type == 1:
            val = fast_binary_to_decimal_packed(packed, current_bit, p_bits)
            cat_list = param_categories[e1]
            model_param[param_names[name_idx]] = cat_list[val % len(cat_list)] if cat_list else None
            current_bit += p_bits
        elif p_type == 2:
            m_val = fast_binary_to_decimal_packed(packed, current_bit, e1)
            current_bit += e1
            s_val = 1.0
            if e3 > 0:
                s_bit = fast_binary_to_decimal_packed(packed, current_bit, e3)
                s_val = 1.0 if s_bit == 0 else -1.0
                current_bit += e3
            e_val = min(300, fast_binary_to_decimal_packed(packed, current_bit, e2))
            current_bit += e2
            model_param[param_names[name_idx]] = (1.0 + m_val * 0.1) * (10.0 ** (s_val * e_val))

    return model_selection, model_param


def fast_crossover_packed(p1, p2, crossover_bit: int, total_bits: int) -> np.ndarray:
    u1 = unpack_bits(p1, total_bits)
    u2 = unpack_bits(p2, total_bits)
    child = np.concatenate([u1[:crossover_bit], u2[crossover_bit:]])
    return pack_bits(child)


def fast_mutation_packed(packed, mutation_rate: float, random_values, total_bits: int) -> np.ndarray:
    u = unpack_bits(packed, total_bits)
    flip = np.asarray(random_values)[:total_bits] < mutation_rate
    u[flip] = 1 - u[flip]
    out = pack_bits(u)
    packed[:] = out
    return np.asarray(packed)


def batch_crossover_packed(parents_pool, p1_indices, p2_indices, crossover_bits, total_bits: int) -> np.ndarray:
    n_off = len(p1_indices)
    out = np.empty((n_off, parents_pool.shape[1]), dtype=np.uint8)
    for i in range(n_off):
        out[i] = fast_crossover_packed(parents_pool[p1_indices[i]], parents_pool[p2_indices[i]], int(crossover_bits[i]), total_bits)
    return out


def batch_segment_crossover_packed(parents_pool, p1_indices, p2_indices, seeds, feat_bits: int, model_sel_bits: int, total_bits: int) -> np.ndarray:
    n_off = len(p1_indices)
    n_bytes = parents_pool.shape[1]
    out = np.zeros((n_off, n_bytes), dtype=np.uint8)
    for i in range(n_off):
        rng = np.random.default_rng(int(seeds[i]))
        u1 = unpack_bits(parents_pool[p1_indices[i]], total_bits)
        u2 = unpack_bits(parents_pool[p2_indices[i]], total_bits)
        mask = rng.integers(0, 2, size=total_bits, dtype=np.int8)
        child = np.where(mask == 1, u1, u2).astype(np.int8)
        if feat_bits < total_bits and model_sel_bits > 0:
            if not np.array_equal(u1[feat_bits : feat_bits + model_sel_bits], u2[feat_bits : feat_bits + model_sel_bits]):
                src = u1 if rng.integers(0, 2) == 0 else u2
                child[feat_bits:total_bits] = src[feat_bits:total_bits]
        out[i] = pack_bits(child)
    return out


def batch_mutation_packed(offspring_pool, mutation_rate: float, random_matrix, total_bits: int) -> np.ndarray:
    for i in range(offspring_pool.shape[0]):
        fast_mutation_packed(offspring_pool[i], mutation_rate, random_matrix[i], total_bits)
    return np.asarray(offspring_pool)


def batch_mutation_prng_packed(offspring_pool, mutation_rate: float, seeds, total_bits: int) -> np.ndarray:
    for i in range(offspring_pool.shape[0]):
        rng = np.random.default_rng(int(seeds[i]))
        rv = rng.random(total_bits)
        fast_mutation_packed(offspring_pool[i], mutation_rate, rv, total_bits)
    return np.asarray(offspring_pool)


def fast_binary_to_decimal(binary) -> int:
    res = 0
    for b in binary:
        res = (res << 1) | int(b)
    return res


def fast_crossover(parent1, parent2, crossover_point: int) -> np.ndarray:
    return np.concatenate([parent1[:crossover_point], parent2[crossover_point:]]).astype(np.int8)


def fast_mutation(genes, mutation_rate: float, random_values) -> np.ndarray:
    flip = np.asarray(random_values) < mutation_rate
    genes[flip] = 1 - genes[flip]
    return np.asarray(genes)


def fast_binary_metrics(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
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
    if n_classes <= 2:
        return fast_binary_metrics(y_true, y_pred)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = len(yt)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    valid = (yt >= 0) & (yt < n_classes) & (yp >= 0) & (yp < n_classes)
    np.add.at(cm, (yt[valid], yp[valid]), 1)
    t_sum = cm.sum(axis=1).astype(np.float64)
    p_sum = cm.sum(axis=0).astype(np.float64)
    diag = np.diag(cm).astype(np.float64)
    correct = float(diag.sum())
    acc = correct / n if n > 0 else 0.0
    pk = np.divide(diag, p_sum, out=np.zeros_like(diag), where=p_sum > 0)
    rk = np.divide(diag, t_sum, out=np.zeros_like(diag), where=t_sum > 0)
    f1k = np.divide(2.0 * pk * rk, pk + rk, out=np.zeros_like(diag), where=(pk + rk) > 0)
    s = float(n)
    mcc_num = correct * s - float(np.dot(p_sum, t_sum))
    mcc_den_sq = (s * s - float(np.dot(p_sum, p_sum))) * (s * s - float(np.dot(t_sum, t_sum)))
    mcc = mcc_num / np.sqrt(mcc_den_sq) if mcc_den_sq > 0 else 0.0
    return float(mcc), float(acc), float(f1k.mean()), float(pk.mean()), float(rk.mean()), cm.tolist()
