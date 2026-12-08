"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError(f"Invalid pass@k parameters: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, and families must be non-empty dicts with identical keys")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    by_fam: dict[str, list[float]] = {}
    total_delta = 0.0
    for rid in sorted(a.keys()):
        if not isinstance(rid, str) or not rid:
            raise ValueError("All IDs must be non-empty strs")
        va, vb, fam = a[rid], b[rid], families[rid]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError("Values in a and b must be finite numbers")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Family names must be non-empty strs")
        delta = float(va) - float(vb)
        total_delta += delta
        by_fam.setdefault(fam, []).append(delta)

    fam_deltas = [by_fam[fam] for fam in sorted(by_fam.keys())]
    total_ids = len(a)
    point_mean = total_delta / total_ids

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        s = 0.0
        for deltas in fam_deltas:
            m = len(deltas)
            for _ in range(m):
                s += deltas[rng.randrange(m)]
        boot_means.append(s / total_ids)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_mean, boot_means[lo_idx], boot_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence of unique positive ints")
    k_vals = list(k_list)
    if not all(_is_int(k) and k > 0 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list must contain unique positive ints")
    max_k = max(k_vals)

    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_families: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = {}
    pair_greedy_count: dict[tuple[str, str], int] = {}
    pair_normal_count: dict[tuple[str, str], int] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        rid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint must be a non-empty str")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family must be a non-empty str")
        if not isinstance(rid, str) or not rid:
            raise ValueError("id must be a non-empty str")
        if not _is_int(sidx) or sidx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not isinstance(greedy, bool) or not isinstance(formatted, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, rid)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError(f"Inconsistent family for {pair}")
        pair_families[pair] = fam

        seen_sidx = pair_sample_idxs.setdefault(pair, set())
        if sidx in seen_sidx:
            raise ValueError(f"Duplicate sample_idx {sidx} for {pair}")
        seen_sidx.add(sidx)

        if greedy:
            pair_greedy_count[pair] = pair_greedy_count.get(pair, 0) + 1
        else:
            pair_normal_count[pair] = pair_normal_count.get(pair, 0) + 1

        by_ckpt.setdefault(ckpt, []).append(row)

    for pair in pair_families:
        if pair_greedy_count.get(pair, 0) != 1:
            raise ValueError(f"Pair {pair} must have exactly one greedy row")
        n_normal = pair_normal_count.get(pair, 0)
        if n_normal < 1 or max_k > n_normal:
            raise ValueError(f"Pair {pair} has {n_normal} normal rows, need >= {max_k}")

    def compute_metrics(group_rows: list[dict]) -> dict:
        normal_by_id: dict[str, list[int]] = {}
        greedy_corrects: list[int] = []
        for r in group_rows:
            if r["greedy"]:
                greedy_corrects.append(r["correct"])
            else:
                normal_by_id.setdefault(r["id"], []).append(r["correct"])

        out: dict = {}
        num_ids = len(normal_by_id)
        for k in k_vals:
            out[f"pass_at_{k}"] = sum(
                pass_at_k(len(c_list), sum(c_list), k) for c_list in normal_by_id.values()
            ) / num_ids
        n_total = len(group_rows)
        out["greedy_accuracy"] = sum(greedy_corrects) / len(greedy_corrects)
        out["format_rate"] = sum(1 for r in group_rows if r["formatted"]) / n_total
        out["truncation_rate"] = sum(1 for r in group_rows if r["truncated"]) / n_total
        out["mean_length"] = sum(r["length"] for r in group_rows) / n_total
        return out

    result: dict = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        summary = compute_metrics(ckpt_rows)
        by_fam: dict[str, list[dict]] = {}
        for r in ckpt_rows:
            by_fam.setdefault(r["family"], []).append(r)
        summary["by_family"] = {fam: compute_metrics(by_fam[fam]) for fam in sorted(by_fam.keys())}
        result[ckpt] = summary

    return result
