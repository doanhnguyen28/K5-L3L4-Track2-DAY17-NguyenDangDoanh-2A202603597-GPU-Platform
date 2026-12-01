# S1 · Tối ưu pipeline trên Tesla T4 (Colab)

Máy đo: Tesla T4, 2 vCPU, PyTorch 2.14.1+cu130 ([STACK.md](STACK.md)). Mỗi tag là một commit chỉ thay **một** thứ trong [lab/s1/pipeline.py](../../lab/s1/pipeline.py). Số liệu lấy từ `results/s1/bench_<tag>.json` và `python run.py s1 report`. Tập infer có 2,000 ảnh; agreement so với bản tham chiếu fp32 phải ≥ 0.98.

## Bảng tổng hợp

| Tag | Commit | Train img/s | Epoch (s) | Loss tail | Infer img/s | Batch | p50 / p95 mỗi batch (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 7aae460 | 845 | 11.84 | 1.906 | 1,461 | 16 | 3.61 / 4.60 | 0.19 | 1.0000 |
| gpu_preproc | 85f7973 | 1,090 | 9.18 | 1.935 | 4,085 | 16 | 3.49 / 3.68 | 0.17 | 0.9980 |
| infer_bs512 | 28f0334 | 1,088 | 9.19 | 1.914 | 9,027 | 512 | 51.35 / 52.77 | 0.22 | 0.9940 |
| no_item_sync | 70b134a | **1,123** | 8.90 | 1.809 | 8,760 | 512 | 52.28 / 53.73 | 0.21 | 0.9960 |
| amp | 762b07a | 1,061 | 9.43 | 1.905 | 19,661 | 512 | 21.27 / 21.94 | 0.29 | 0.9960 |
| channels_last | a780293 | 1,098 | 9.11 | 1.837 | 22,509 | 512 | 19.04 / 19.86 | 0.22 | 0.9935 |
| **batched_fetch** | 2a9f0c1 | 1,098 | 9.11 | 1.837 | **26,967** | 512 | 14.67 / 17.16 | 0.21 | 0.9935 |
| workers4 | 5d7f87e | 1,046 | 9.56 | 1.837 | 9,446 | 512 | 14.89 / 16.60 | 0.34 | 0.9935 |

**Kết quả:** infer **18.5×** (1,461 → 26,967 img/s), train **1.33×** (845 → 1,123 img/s), mọi lượt đều hợp lệ, loss không tệ hơn baseline quá 1.15×. Export: `batched_fetch` → [results/s1.json](../../results/s1.json) (X_gpu = 26,967 img/s, T_cold = 0.21 s).

## Chẩn đoán trước khi sửa (profile baseline)

`python run.py s1 profile --tag baseline` ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)), trung vị mỗi step train (batch 16):

- **chờ dữ liệu 6.1 ms**, **chuyển + tính 17.7 ms**. Cứ khoảng 24 ms thì có 6 ms GPU ngồi chờ CPU.
- Trong bảng operator: conv backward + conv forward + SGD chiếm phần lớn CUDA time (457 ms cho 35 step, tức khoảng 13 ms GPU/step), nhưng CPU time tổng là 1.18 s, lớn hơn nhiều. Như vậy với batch 16, **CPU là bên phát lệnh chậm** (Python, PIL, launch kernel), còn GPU thường rảnh.
- Đọc code: `__getitem__` resize 32→64 bằng PIL **trên CPU, từng ảnh**, `NUM_WORKERS = 0`, trên máy chỉ có 2 vCPU. Inference cũng đi qua cùng Dataset đó, với batch 16.

Thứ tự sửa: (1) bỏ việc tiền xử lý trên CPU, (2) tăng batch inference, (3) bỏ đồng bộ thừa, (4) giảm thời gian tính bằng fp16, (5) tối ưu layout, (6) giảm chi phí lấy batch.

## Từng lượt

### 1. `gpu_preproc`: nút thắt dữ liệu
- **Thấy:** 6.1 ms/step chờ dữ liệu, do PIL resize + ToTensor + Normalize từng ảnh trên 2 vCPU.
- **Đổi:** Dataset trả về tensor `uint8` 32×32. Resize bilinear (`F.interpolate`) và normalize chạy **trên GPU** (`gpu_preprocess`). Qua PCIe chỉ gửi uint8 32×32, nhỏ hơn 12 lần so với float32 64×64.
- **Trước → sau:** train 845 → 1,090 img/s (1.29×); infer 1,461 → 4,085 img/s (2.8×). p95 mỗi batch gần như không đổi (4.60 → 3.68 ms), tức GPU tính nhanh như cũ, chỉ hết phải chờ.
- **Vì sao:** thời gian chờ CPU biến mất. Agreement 0.998 cho thấy bilinear trên GPU gần như trùng với PIL.

### 2. `infer_bs512`: GPU chưa được dùng hết
- **Thấy:** sau lượt 1, inference đã bị giới hạn bởi GPU ở batch 16: 3.5 ms/batch, tức khoảng 4,600 img/s. Batch 16 chỉ dùng một phần rất nhỏ của 15 GB VRAM, và mỗi lần gọi kernel xử lý quá ít việc.
- **Đổi:** `INFER_BATCH = 16 → 512`.
- **Trước → sau:** 4,085 → 9,027 img/s (2.2×). Nhưng **p95 mỗi batch tăng từ 3.7 lên 52.8 ms**.
- **Vì sao:** chi phí cố định mỗi lần gọi kernel được chia cho 512 ảnh. Đổi lại, độ trễ mỗi batch tăng. Đây là đánh đổi throughput/latency dùng lại trong S3: với SLO 200 ms, batch 512 vẫn chấp nhận được (dưới 55 ms), nhưng dịch vụ thật dùng dynamic batch nhỏ hơn.

### 3. `no_item_sync`: đồng bộ CPU↔GPU ở mỗi step
- **Thấy:** `losses.append(loss.item())` buộc CPU chờ GPU ở **mỗi** step (625 lần/epoch), làm mất khả năng CPU phát lệnh trước GPU.
- **Đổi:** giữ `loss.detach()` trên GPU, chỉ `.item()` khi in log mỗi 100 step, và `torch.stack(...).tolist()` một lần ở cuối.
- **Trước → sau:** train 1,088 → **1,123 img/s** (+3%). Infer không đổi (8,760 so với 9,027 là nhiễu, vì code infer không thay đổi).
- **Vì sao:** lợi ích nhỏ vì ở batch 16 mỗi step GPU vẫn chỉ khoảng 13 ms. Thời gian chờ do sync có thật, nhưng không phải phần lớn.

### 4. `amp`: thời gian tính fp32
- **Thấy:** ở batch 512 inference đã bị giới hạn bởi tính toán (51 ms/batch). T4 có tensor core fp16, mà fp32 không dùng được.
- **Đổi:** `torch.autocast(float16)` + `GradScaler` cho train; autocast cho `infer_step`.
- **Trước → sau:** infer 8,760 → **19,661 img/s** (2.2×), mỗi batch 52 → 21 ms. **Train lại chậm đi: 1,123 → 1,061 img/s.**
- **Vì sao:** *(đây là thay đổi không giúp gì cho train, xem mục cuối)*. Với inference, conv fp16 chạy trên tensor core. Agreement 0.996 cho thấy fp16 không làm đổi dự đoán.

### 5. `channels_last`: layout bộ nhớ
- **Thấy:** cuDNN trên tensor core ưu tiên NHWC; với NCHW, PyTorch phải chuyển layout bên trong.
- **Đổi:** model và input dùng `torch.channels_last`.
- **Trước → sau:** infer 19,661 → 22,509 img/s (+14%), mỗi batch 21.3 → 19.0 ms. Train 1,061 → 1,098.
- **Vì sao:** chỉ có lợi **sau khi** đã dùng fp16, vì kernel NHWC fp16 ánh xạ trực tiếp lên tensor core.

### 6. `batched_fetch`: chi phí lấy batch
- **Thấy:** DataLoader vẫn gọi `__getitem__` 512 lần rồi collate, sau đó copy từ bộ nhớ thường (không pinned) sang GPU.
- **Đổi:** `BatchSampler` + `batch_size=None`: lấy cả batch bằng **một** lần index `x[list_ids]`; `pin_memory=True`, `non_blocking=True`.
- **Trước → sau:** infer 22,509 → **26,967 img/s** (+20%), p50 mỗi batch 19.0 → 14.7 ms (thời gian đo mỗi batch có cả lần copy H2D, và copy từ pinned memory nhanh hơn).
- **Vì sao:** bớt 512 lần gọi Python mỗi batch, và DMA từ pinned memory không phải copy qua bộ đệm trung gian.

## Thay đổi không giúp gì

### A. `workers4`: thêm DataLoader worker làm **chậm** đi
- **Giả thuyết:** thêm worker để chuẩn bị batch song song.
- **Đo:** infer **26,967 → 9,446 img/s (giảm 2.9×)**, train 1,098 → 1,046 img/s, cold 0.21 → 0.34 s. Đáng chú ý: **p50 mỗi batch gần như không đổi (14.7 → 14.9 ms)**, tức GPU vẫn tính nhanh như cũ. Thời gian mất nằm **giữa** các batch.
- **Vì sao:** sau `batched_fetch`, lấy một batch chỉ là một lần index tensor đã nằm sẵn trong RAM, gần như không tốn gì. Thêm worker thì phải khởi động 4 process mỗi lần tạo iterator, pickle từng batch qua IPC, và tranh 2 vCPU với main process. Tập infer chỉ có 4 batch, nên chi phí khởi động không được bù lại. **Worker chỉ có lợi khi việc chuẩn bị mỗi batch tốn nhiều CPU**, như ở baseline với PIL. Commit `fed14d0` đã revert về `NUM_WORKERS = 0`.

### B. `amp` cho **train** ở batch 16
- **Đo:** train 1,123 → 1,061 img/s (chậm hơn 6%), trong khi inference ở batch 512 nhanh hơn 2.2×.
- **Vì sao:** ở batch 16, mỗi conv quá nhỏ nên tensor core không làm GPU nhanh hơn đáng kể; step train bị giới hạn bởi tốc độ CPU phát lệnh (profile: CPU time lớn hơn CUDA time). Autocast thêm các kernel cast fp32↔fp16, `GradScaler` thêm unscale và kiểm tra inf/nan, tức thêm kernel launch trên CPU vốn đã chậm. Muốn AMP có lợi cho train cần batch lớn hơn, nhưng tăng batch train thì phải kiểm lại loss (tail loss baseline là 1.906, ngưỡng là 1.15×).

## Trả lời câu hỏi tự kiểm

- **Nếu chỉ được sửa một thứ:** `gpu_preproc`, vì profile cho thấy 6.1 ms/step chờ dữ liệu, và nếu không sửa nó thì mọi tối ưu GPU phía sau đều bị chặn bởi CPU.
- **Throughput và p95:** tăng batch 16 → 512 làm throughput tăng 2.2× nhưng p95 mỗi batch tăng 14× (3.7 → 52.8 ms). Với SLO 200 ms, dịch vụ ở S3 dùng dynamic batch nhỏ, và lấy X ở batch 16 (4,085 img/s) làm ước lượng an toàn.
- **Cold start:** 0.21 s, gồm load weight + `prepare_for_inference` + batch đầu. Rất nhỏ vì không dùng `torch.compile`. Nếu bật compile, cold start sẽ lên hàng chục giây và headroom `λ·T_cold` ở S3 phải tính lại.
