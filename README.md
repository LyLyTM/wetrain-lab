# wetrain-lab

Kiểm chứng số học chính xác (Fraction) các con số trong abstract về
**control plane huấn luyện cho agent** (arXiv:2612.45090, Xu Lin, nộp
28/12/2026). Chỉ đọc abstract chính thức; repo này **không** tái lập
WeTrain, adapter hay thí nghiệm TRL/GSM8K gốc. Mọi mô hình đồ chơi đều
ghi rõ là đồ chơi.

## Bối cảnh từ abstract

- WeTrain tách control plane (agent-native) khỏi execution engine dị
  thể, với adapter contract cho **19 target**, trong đó **12** được
  đánh giá bằng proxy workload (7 còn lại đánh giá bằng gì không nêu).
- Thí nghiệm TRL **2 GPU**: worker tự quyết độc lập thì bất đồng ở cả
  **3/3 lần fault injection**; broadcast một quyết định duy nhất đưa
  maximum final parameter discrepancy giữa các replica từ
  **4,61×10⁻⁵ xuống 0**.
- Qua **3 sharded run không fault**, safety gate reject **0/180 bước**
  nhưng mean greedy accuracy vẫn thấp hơn ungated baseline **2,60 điểm
  phần trăm** (accuracy tuyệt đối hai phía không nêu).
- Nghiên cứu SFT GSM8K **72 run**: bound không tương thích chặn toàn bộ
  **19 đề xuất learning rate** ở điều kiện high-rate. Tạm nới trần
  tuyệt đối cho phép giảm LR có giới hạn: mean accuracy **2,67% →
  10,83%**, so với **13,83%** của plateau rule.
- Dưới AdamW, khôi phục tham số sau update lỗi vẫn để cả hai moment
  estimate bị nhiễm; shared veto trước update giữ nguyên tham số,
  moment và step counter (không con số).

Abstract không nêu: mẫu số/split/seed/phương sai của mọi mean, accuracy
tuyệt đối của gated/ungated, định nghĩa metric discrepancy và dtype,
loại fault, cơ chế khiến gate không reject mà accuracy vẫn giảm, danh
sách 19 target và tiêu chí đạt, tham số LR/plateau rule, hay overhead.

## Phát hiện

- **Gate không reject mà vẫn mất 2,60 điểm là nghịch lý trung tâm:**
  0/180 reject (Wilson trần tỉ lệ reject ~2,09%, rule of three 1,67%)
  nghĩa là khoản mất accuracy không thể đến từ hành động reject đã
  ghi nhận — nó phải đến từ can thiệp dạng khác, khác biệt cấu hình
  gated/ungated, hay nhiễu giữa 3 run. Abstract không giải thích, và
  không có accuracy tuyệt đối nên độ lớn tương đối không xác định:
  đồ chơi baseline 20% thì -2,60 điểm là -13,0% tương đối, baseline
  50% thì -5,2%, baseline 10% thì -26,0%.
- **Nới trần lấy lại 68/93 ≈ 73,12% khoảng cách tới plateau, không
  thắng plateau:** 2,67% → 10,83% là +8,16 điểm, **361/89 ≈ 4,056x**
  (tính làm tròn 0,01 vẫn trong [4,047; 4,066]x), nhưng còn kém
  plateau rule đúng **3,00 điểm** (13,83/10,83 = 461/361 ≈ 1,277x).
  Theo thang lỗi, mức tăng ấn tượng 4x chỉ cắt **8,38%** phần sai
  (97,33% → 89,17%); plateau cắt 11,47%. Cả ba con số đều ở vùng
  accuracy thấp tuyệt đối — abstract không nêu split/mẫu số nên
  không đặt được cạnh mức ngẫu nhiên hay trần khả thi.
- **19/19 bị chặn là đếm nhỏ có điều kiện:** Wilson 95% cho tỉ lệ
  chặn ở điều kiện high-rate là **[83,2%; 100%]**; đồ chơi tỉ lệ
  chặn thật 90% vẫn cho 19/19 với xác suất ~13,5%. Và 19 đề xuất
  trên 72 run (19/72 ≈ 0,264/run nếu trải đều) không nói được tần
  suất đề xuất, vì phân bổ run theo điều kiện không nêu — 19 đề xuất
  có thể dồn trong vài run high-rate.
- **3/3 bất đồng chứng minh tồn tại, không chứng minh luôn luôn:**
  Wilson **[43,9%; 100%]**; đồ chơi xác suất bất đồng thật 50% cho
  3/3 với 12,5%, thật 70% cho 34,3%. Bằng chứng mạnh về cơ chế
  (broadcast → discrepancy 0) nhưng mẫu 3 lần, 2 GPU, một engine.
- **4,61×10⁻⁵ → 0: cắt 100% của một số rất nhỏ, thang không nêu.**
  Đồ chơi nếu discrepancy là hiệu tuyệt đối quanh thang tham số 1,0:
  nó bằng 0,00461% của thang, ~386,7 ulp fp32 nhưng chỉ ~0,047 ulp
  fp16 và ~0,0059 ulp bf16 quanh 1,0 — tức ở độ chính xác huấn luyện
  hỗn hợp thông thường, độ lệch này dưới một bước lượng tử. "Zero"
  là bitwise hay làm tròn, abstract không nói; giá trị của kết quả
  nằm ở tính xác định (mọi replica cùng quyết định), không ở độ lớn.
- **12/19 target là proxy:** 63,16% bằng chứng adapter là proxy
  workload, 7/19 ≈ 36,84% còn lại không rõ cách đánh giá. Đồ chơi
  nếu cả 12 proxy đều đạt, Wilson vẫn chỉ [75,8%; 100%] cho tỉ lệ
  đạt trên quần thể proxy — và proxy đạt không đồng nghĩa engine
  thật đạt.
- **Đếm trạng thái AdamW:** khôi phục tham số chạm 1 trong 4 thành
  phần trạng thái được abstract nhắc (tham số, moment 1, moment 2,
  step counter); hai moment nhiễm còn lại là lý do veto-trước-update
  khác khôi-phục-sau-update về cấu trúc, dù abstract không cho độ
  lớn hay thời gian nhiễm.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 -m benchmarks.run_benchmarks
```

Thư viện chuẩn thuần Python, không phụ thuộc ngoài.

## English summary

Exact-arithmetic (Fraction) audit of the numbers in the abstract of
arXiv:2612.45090 (WeTrain, Xu Lin, submitted 2026-12-28), abstract
only — no reimplementation. Findings: the safety gate rejected 0/180
steps yet mean greedy accuracy fell 2.60 points vs the ungated
baseline, so the loss cannot come from recorded rejections and its
relative size is unidentified without absolute accuracies; relaxing
the LR ceiling recovers 68/93 ≈ 73.12% of the gap to the plateau rule
(2.67% → 10.83% vs 13.83%, a 4.056x ratio but only an 8.38% error
cut); 19/19 blocked high-rate LR proposals carry a Wilson interval
of [83.2%, 100%]; 3/3 replica disagreements give [43.9%, 100%]; the
4.61e-5 → 0 discrepancy is a 100% cut of a sub-ulp quantity at
mixed precision (toy scale); 12/19 adapter targets are proxy
workloads.
