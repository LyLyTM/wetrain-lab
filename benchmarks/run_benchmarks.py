"""In các bảng kiểm chứng số học cho abstract arXiv:2612.45090."""

from fractions import Fraction

from wetrain_lab import (
    ACC_BLOCKED, ACC_PLATEAU, ACC_RELAXED, DISCREPANCY_BEFORE,
    GATE_ACCURACY_DELTA_PP, error_cut, gap_recovered, prob_all, ratio,
    relative_delta_pp, rounding_ratio_bounds, ulp_ratio, wilson,
)


def pct(x):
    return f"{float(x) * 100:.2f}%"


print("== Adapter target ==")
print(f"proxy 12/19 = {pct(Fraction(12, 19))}; còn lại 7/19 = {pct(Fraction(7, 19))} (cách đánh giá không nêu)")
lo, hi = wilson(12, 12)
print(f"Wilson đồ chơi nếu 12/12 proxy đạt: [{lo:.3f}; {hi:.3f}]")

print("\n== Bất đồng replica (3 fault injection, 2 GPU) ==")
lo, hi = wilson(3, 3)
print(f"3/3 bất đồng, Wilson 95%: [{lo:.3f}; {hi:.3f}]")
for p in (Fraction(1, 2), Fraction(7, 10), Fraction(9, 10)):
    print(f"  đồ chơi p={float(p)}: P(3/3) = {pct(prob_all(3, p))}")
print(f"discrepancy {float(DISCREPANCY_BEFORE):.2e} -> 0 (cắt 100% tương đối)")
print(f"  đồ chơi thang 1,0: {float(DISCREPANCY_BEFORE * 100):.5f}% của thang")
for name, bits in (("fp32", 23), ("fp16", 10), ("bf16", 7)):
    print(f"  đồ chơi ulp {name} quanh 1,0: {float(ulp_ratio(DISCREPANCY_BEFORE, bits)):.4f} ulp")

print("\n== Gate: 0/180 reject nhưng -2,60 điểm ==")
lo, hi = wilson(0, 180)
print(f"Wilson tỉ lệ reject: [{lo:.4f}; {hi:.4f}]; rule of three {3/180:.4f}")
for base in (10, 20, 30, 50, 80):
    print(f"  đồ chơi baseline {base}%: -2,60 điểm = -{pct(relative_delta_pp(GATE_ACCURACY_DELTA_PP, Fraction(base)))} tương đối")

print("\n== Chặn đề xuất LR (72 run SFT GSM8K) ==")
lo, hi = wilson(19, 19)
print(f"19/19 đề xuất high-rate bị chặn, Wilson: [{lo:.3f}; {hi:.3f}]")
print(f"đồ chơi p chặn thật 90%: P(19/19) = {pct(prob_all(19, Fraction(9, 10)))}")

print("\n== Accuracy: nới trần vs plateau ==")
print(f"2,67 -> 10,83: +8,16 điểm, {float(ratio(ACC_RELAXED, ACC_BLOCKED)):.3f}x, "
      f"cắt lỗi {pct(error_cut(ACC_BLOCKED, ACC_RELAXED))}")
print(f"10,83 -> 13,83 (plateau): +3,00 điểm, {float(ratio(ACC_PLATEAU, ACC_RELAXED)):.3f}x, "
      f"cắt lỗi thêm {pct(error_cut(ACC_RELAXED, ACC_PLATEAU))}")
g = gap_recovered(ACC_BLOCKED, ACC_RELAXED, ACC_PLATEAU)
print(f"nới trần lấy lại {g} = {pct(g)} khoảng cách tới plateau; còn {pct(1 - g)}")
lo, hi = rounding_ratio_bounds(ACC_RELAXED, ACC_BLOCKED)
print(f"tỉ lệ 4,056x tính làm tròn 0,01: [{float(lo):.3f}; {float(hi):.3f}]")
