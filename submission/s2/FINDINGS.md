# S2 · Findings

Máy đo: laptop Windows 11, **AMD Ryzen 5 5600H: 6 core vật lý / 12 luồng**, Python 3.13.17 (có GIL), start method `spawn`. Dự đoán ở [predictions.yaml](predictions.yaml) được commit tại `2a87bc5` (18:48:04), trước khi chạy matrix (`predictions_mtime` < `time` trong [matrix.json](../../results/s2/matrix.json)). Số liệu: [results/s2.json](../../results/s2.json).

## 1. Dự đoán so với số đo (n = 8 worker)

Speed-up so với chạy tuần tự. Thời gian tuần tự: W1 2.16 s (16 task), W2 1.33 s (16 task), W3 6.67 s (96 task × 60 ms).

| Ô | Dự đoán | Đo | Thời gian (s) | Đúng/sai |
|---|---:|---:|---:|---|
| W1 threads | 0.9 | 1.04 | 2.08 | đúng hướng (≈ 1) |
| W1 processes | 3.5 | **2.36** | 0.92 | **sai, đoán cao** |
| W1 async | 1.0 | 1.10 | 1.97 | đúng (≈ 1, phần dư là nhiễu) |
| W2 threads | 5.0 | **7.06** | 0.19 | **sai, đoán thấp** |
| W2 processes | 4.5 | **2.02** | 0.66 | **sai, đoán cao** |
| W2 async | 1.0 | 0.99 | 1.34 | đúng |
| W3 threads | 7.5 | 8.18 | 0.82 | đúng |
| W3 processes | 4.5 | 5.29 | 1.26 | gần đúng |
| W3 async | 7.8 | 7.66 | 0.87 | đúng |

Phần đúng: **GIL** quyết định W1. Python thuần giữ GIL nên threads và async đều khoảng 1×. W3 chủ yếu là chờ mạng nên cả threads lẫn async đều chồng được 8 lần chờ (lý thuyết 8×). W2 async khoảng 1× vì `sha256` chạy đồng bộ trong một event loop.

### Giải thích các ô đoán sai

**Nguyên nhân chung: chi phí khởi động pool process trên Windows khoảng 0.5 s.** Với `spawn`, mỗi process con phải khởi động Python mới, import lại module `lab.s2.*`, rồi mới nhận task qua pickle. So thời gian đo với lý tưởng (tuần tự / 8):

| | Lý tưởng | Đo | Chênh lệch ≈ chi phí cố định |
|---|---:|---:|---:|
| W1 processes | 0.27 s | 0.92 s | 0.65 s |
| W2 processes | 0.17 s | 0.66 s | 0.49 s |
| W3 processes | 0.83 s | 1.26 s | 0.43 s |

Chênh lệch gần như không đổi (khoảng 0.4–0.65 s) dù tải rất khác nhau. Đó là dấu hiệu của **chi phí cố định**, không phải chi phí tỉ lệ theo việc.

- **W1 processes (đoán 3.5, đo 2.36):** mình có tính đến spawn nhưng đánh giá thấp. Tổng việc chỉ 2.16 s, nên chi phí cố định 0.5–0.6 s chiếm phần lớn thời gian song song. Ngoài ra máy chỉ có 6 core vật lý: 8 process thì có 2 cặp phải chia core qua SMT, nên phần tính không đạt 8×.
- **W2 processes (đoán 4.5, đo 2.02):** mỗi task W2 chỉ 83 ms (nhanh hơn mình nghĩ), tổng việc 1.33 s. Chi phí khởi động pool 0.49 s gần gấp 3 thời gian tính lý tưởng 0.17 s. Việc càng ngắn thì process càng không đáng.
- **W2 threads (đoán 5.0, đo 7.06):** mình nghĩ băng thông bộ nhớ và SMT sẽ chặn sớm. Thực tế mỗi thread hash cùng một block 1 MB (`_BLOCK` dùng chung), nằm vừa trong L2/L3, nên gần như không tốn băng thông RAM. `hashlib` nhả GIL khi hash buffer lớn, và threads không tốn chi phí khởi động, nên đạt 7.06/8 = 88% hiệu suất.

**Bài học:** chọn kiểu chạy song song theo **bản chất việc** (giữ GIL, nhả GIL hay chờ IO) và theo **độ dài việc so với chi phí khởi động**. Process chỉ đáng khi việc thuần Python và đủ dài để bù chi phí khởi động. Thư viện C nhả GIL thì dùng threads. IO thì dùng threads hoặc async; async nhẹ nhất khi số request lớn.

## 2. Amdahl cho W1 · processes

[scale_w1_processes.json](../../results/s2/scale_w1_processes.json):

| n | Thời gian (s) | S(n) đo | Hiệu suất S/n | Amdahl fit (s = 0.263) |
|---:|---:|---:|---:|---:|
| 1 | 2.28 | 1.00 | 100% | 1.00 |
| 2 | 1.37 | 1.66 | 83% | 1.58 |
| 4 | 0.94 | 2.42 | 61% | 2.24 |
| 8 | 0.84 | 2.70 | 34% | 2.82 |

- Fit bình phương tối thiểu `S(n) = 1 / (s + (1−s)/n)` cho **s ≈ 0.26**. Giải riêng từng điểm bằng `s = (n/S − 1)/(n − 1)` cho 0.20 (n=2), 0.22 (n=4), 0.28 (n=8).
- **Ý nghĩa:** khoảng 26% thời gian (tính theo lần chạy 1 process) không song song được, nên **S tối đa ≈ 1/s ≈ 3.8×** dù thêm bao nhiêu process.
- **Phần "tuần tự" ở đây không nằm trong thuật toán.** W1 là 16 task độc lập. Phần tuần tự thật là **chi phí cố định**: tạo pool, spawn và import lại module (khoảng 0.5 s, mục 1), pickle task và kết quả, và task cuối cùng (16 task không chia đều cho mọi n).
- `s` **tăng theo n** (0.20 → 0.28), nghĩa là mô hình Amdahl thuần chưa đủ: từ n = 8 trở đi vượt **6 core vật lý**, các process phải chia core qua SMT, và chi phí khởi động cũng tăng theo số process. Muốn W1 scale tốt hơn thì: giữ pool sống lâu (khởi động một lần, dùng cho nhiều lô), giao việc lớn hơn cho mỗi task, và không dùng quá số core vật lý.

## 3. Policy A (CPU, kiểu HPA) so với policy B (queue)

Cùng trace (seed 1057), cùng `T_cold = 0.21 s` lấy từ [results/s1.json](../../results/s1.json), capacity 8 task/s mỗi worker, cost = worker-giây + 0.2 × số giây chờ vượt SLO 2 s.

| | A · cpu | B · queue |
|---|---:|---:|
| p95 thời gian chờ | **221 s** | **0 s** |
| Tỉ lệ vi phạm SLO (chờ > 2 s) | 97.8% | 0% |
| worker-giây | 306 | 540 |
| task-giây trễ quá SLO | 267,837 | 0 |
| **cost** | **53,873** | **540** |
| Số lần đổi quy mô | 0 | 13 |
| Task phục vụ | 2,428 | 2,428 |

- **Vì sao A không phản ứng:** việc của worker là IO-bound. Worker bận 100% chỉ dùng khoảng 15% CPU (`cpu 15%` trong timeline), luôn dưới target 60% của HPA. Vì vậy `desired = ceil(current × 0.15/0.6)` không bao giờ lớn hơn số hiện có: **0 lần scale**, 1 worker gánh cả đợt burst, hàng đợi dồn tới hơn 200 s. A tốn ít worker-giây hơn (306 so với 540), nhưng cái giá là khách chờ trung bình vài phút. **CPU không phản ánh hàng đợi của việc IO.**
- **B làm gì** ([policy.py](../../lab/s2/policy.py)): ước lượng tốc độ đến λ ≈ số task đang phục vụ + mức tăng của hàng đợi mỗi giây, có làm mượt. Số worker cần = λ × 1.5 / capacity + backlog / (capacity × 0.3 × T_cold), so với `ready + starting`, tức worker đang khởi động được đếm đúng một lần. Scale-down chỉ xuống mức cao nhất trong cửa sổ 0.5 × T_cold, để không phải trả cold start lần nữa.
- **Đánh đổi:** B trả thêm 234 worker-giây (+76%) để loại bỏ hoàn toàn thời gian chờ quá SLO. Cost tổng giảm 100 lần vì mỗi giây khách chờ đắt hơn nhiều so với một worker-giây.
- **Giới hạn của lần đo này:** T_cold của mình chỉ 0.21 s (không compile), nên gần như không có độ trễ khởi động. Grader replay trên T_cold 10 s và 40 s. Trên 6 seed công khai, cost của B bằng **0.46–0.87 lần cost của policy tham chiếu** (≤ 1.25 là đủ điểm). Mình cũng kiểm thêm 60 seed chưa thấy (200–259) × T_cold ∈ {10, 15, 25, 40}: B rẻ hơn A ở cả 240 trường hợp. Tham số (1.5, 0.3, 0.5) được chọn trên các seed khác seed công khai để tránh khớp theo trace công khai.
