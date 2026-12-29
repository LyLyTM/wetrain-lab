"""Kiểm chứng số học chính xác (Fraction) các con số trong abstract
arXiv:2612.45090 — "WeTrain: Decoupling an Agent-Native Training Control
Plane from Heterogeneous Execution Engines" (Xu Lin, nộp 28/12/2026).

Chỉ đọc abstract chính thức; không tái lập control plane, adapter hay
thí nghiệm TRL/GSM8K gốc. Mọi mô hình đồ chơi đều ghi rõ là đồ chơi.
"""

from fractions import Fraction
import math

# --- Số liệu gốc từ abstract ---
ADAPTER_TARGETS = 19
PROXY_TARGETS = 12            # trong 19 target, 12 đánh giá bằng proxy workload
FAULT_INJECTIONS = 3          # worker tự quyết bất đồng ở cả 3 lần
DISCREPANCY_BEFORE = Fraction(461, 10_000_000)   # 4,61e-5, max final discrepancy
DISCREPANCY_AFTER = Fraction(0)                  # broadcast một quyết định
SHARDED_RUNS = 3
GATE_STEPS = 180              # gate reject 0/180 bước, 3 sharded run không fault
GATE_REJECTS = 0
GATE_ACCURACY_DELTA_PP = Fraction(26, 10)        # gated thấp hơn ungated 2,60 điểm
SFT_RUNS = 72                 # nghiên cứu SFT GSM8K 72 run
BLOCKED_LR_PROPOSALS = 19     # chặn toàn bộ 19 đề xuất LR ở điều kiện high-rate
ACC_BLOCKED = Fraction(267, 100)    # 2,67% (ngữ cảnh: trước khi nới trần)
ACC_RELAXED = Fraction(1083, 100)   # 10,83% sau khi tạm nới trần tuyệt đối
ACC_PLATEAU = Fraction(1383, 100)   # 13,83% plateau rule
GPUS = 2                      # thí nghiệm TRL 2 GPU


def share(part, whole):
    return Fraction(part, whole)


def ratio(a, b):
    return a / b


def gap_recovered(start, improved, reference):
    """Phần khoảng cách start->reference đã lấy lại khi tới `improved`."""
    return (improved - start) / (reference - start)


def error_cut(before_acc, after_acc):
    """Mức cắt tương đối của phần sai (100 - accuracy), theo điểm phần trăm."""
    return (after_acc - before_acc) / (100 - before_acc)


def wilson(k, n, z=1.959964):
    """Khoảng Wilson 95% cho tỉ lệ k/n (đồ chơi thống kê, mẫu độc lập)."""
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def prob_all(n, p):
    """Đồ chơi nhị thức: P(cả n lần đều xảy ra) với xác suất p mỗi lần."""
    return p ** n


def ulp_ratio(value, mantissa_bits):
    """Đồ chơi: `value` gấp bao nhiêu ulp của số dấu phẩy động quanh 1,0
    với `mantissa_bits` bit mantissa tường minh (fp32: 23, fp16: 10,
    bf16: 7). Chỉ có nghĩa nếu discrepancy là hiệu tuyệt đối quanh thang
    tham số ~1 — abstract không nêu định nghĩa metric hay dtype."""
    return value / Fraction(1, 2 ** mantissa_bits)


def rounding_ratio_bounds(a, b, step=Fraction(1, 100)):
    """Khoảng tỉ lệ a/b thật khi a, b đã làm tròn tới bội của `step`
    (ở đây 0,01 điểm phần trăm)."""
    return (a - step / 2) / (b + step / 2), (a + step / 2) / (b - step / 2)


def relative_delta_pp(delta_pp, baseline):
    """Đồ chơi: chênh lệch điểm phần trăm đổi thành % tương đối so với
    baseline giả định (abstract không nêu accuracy tuyệt đối của gate)."""
    return delta_pp / baseline
