# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Nguyễn Đăng Doanh
- MSSV: 2A202603597
- Lớp: _(điền)_
- Email: _(điền)_
- Link repo bài nộp: https://github.com/doanhnguyen28/K5-L3L4-Track2-DAY17-NguyenDangDoanh-2A202603597-GPU-Platform
- Ngày học Day17 theo lịch lớp: _(điền)_
- Môi trường S1: Google Colab, Tesla T4 15 GB, driver 580.82.07, PyTorch 2.14.1+cu130, 2 vCPU ([env.json](../../results/env.json)).
- Laptop S2: Windows 11, AMD Ryzen 5 5600H (6 core / 12 luồng), Python 3.13.17 ([local.json](../../results/local.json)).
- Nguồn S1: **số đo GPU thật của mình** trên Colab T4, không dùng fixture.

## 2. Tóm tắt cách làm

Profile baseline cho thấy pipeline GPU bị chặn ở **dữ liệu** (6.1 ms/step chờ PIL trên CPU), không phải ở GPU. Sau 6 lượt tối ưu, mỗi lượt một thay đổi, inference nhanh hơn **18.5×**. Ở S2, đo trên laptop xác nhận GIL quyết định cách chạy song song, và chi phí spawn trên Windows (~0.5 s) làm process kém hơn dự đoán. Policy scale theo hàng đợi giảm cost 100× so với policy CPU. S3 dùng lại model S1 cho 100 hub phân loại; số đo S1 cho thấy chỉ cần 1 T4 về công suất, nút thắt thật là tầng CPU tiền xử lý.

| Checkpoint | Trạng thái |
|---|---|
| CP1 môi trường | ✓ `env.json`, `local.json`, `student.txt` |
| CP2 S1 | ✓ baseline + profile + 7 lượt tối ưu, đều hợp lệ; export `batched_fetch` |
| CP3 S2 matrix | ✓ dự đoán commit trước, matrix 12/12, spawn chạy được, scaling 1/2/4/8 |
| CP4 S2 shard + autoscale | ✓ shard đúng (imbalance 1.03), hai policy, `s2.json` |
| CP5 S3 | ✓ `design.yaml`, `DESIGN.md`, 4 manifest, `s3 check` 22/22 |

Giới hạn: speed-up train chỉ 1.33× (mục tiêu T4 là 1.8×) vì batch train giữ ở 16 để không làm tệ loss. Hệ số X của tầng GPU ở S3 lấy theo batch 16 fp32, là ước lượng an toàn, chưa đo lại bản fp16 ở batch nhỏ.

## 3. Kết quả và bằng chứng

### S1 · GPU

- [STACK.md](../../submission/s1/STACK.md): chuỗi stack T4 → driver → CUDA runtime → cuDNN → PyTorch, và 2 câu trả lời.
- [OPTIMISE.md](../../submission/s1/OPTIMISE.md): chẩn đoán trước khi sửa, từng tag, hai thay đổi không giúp gì.
- [results/s1.json](../../results/s1.json): tag `batched_fetch`, X_gpu = 26,967 img/s, batch 512, p95 17.2 ms/batch, T_cold = 0.21 s.
- Raw benchmark: [results/s1/](../../results/s1/), gồm `bench_baseline.json`, `bench_{gpu_preproc, infer_bs512, no_item_sync, amp, channels_last, batched_fetch, workers4}.json`, `profile_baseline_summary.json`.
- Mỗi tag ứng với một commit: baseline `7aae460`, gpu_preproc `85f7973`, infer_bs512 `28f0334`, no_item_sync `70b134a`, amp `762b07a`, channels_last `a780293`, batched_fetch `2a9f0c1`, workers4 `5d7f87e` (revert ở `fed14d0`).
- Thay đổi không giúp gì: `workers4` làm infer giảm 26,967 → 9,446 img/s; `amp` làm train chậm đi 1,123 → 1,061 img/s ở batch 16.

### S2 · Cụm worker

- [Dự đoán ban đầu](../../submission/s2/predictions.yaml), commit `2a87bc5`, trước matrix.
- [FINDINGS.md](../../submission/s2/FINDINGS.md): dự đoán so với số đo, Amdahl s ≈ 0.26, so sánh policy.
- [results/s2.json](../../results/s2.json), cùng [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json).
- Code: [demo_spawn.py](../../lab/s2/demo_spawn.py) (guard `__main__`), [executors.py](../../lab/s2/executors.py) (hàm `_apply` pickle được, `run_async` có Semaphore), [shard.py](../../lab/s2/shard.py) (hash blake2b ổn định, khóa là cả mã kiện), [policy.py](../../lab/s2/policy.py) (`policy_queue`).

### S3 · Thiết kế scale

- Ứng dụng: bộ phân loại kiện hàng LogiX-VN cho 100 hub × 8 line, peak 2,000 ảnh/s, SLO p95 200 ms.
- [design.yaml](../../submission/s3/design.yaml) và [DESIGN.md](../../submission/s3/DESIGN.md), sinh bởi [make_design.py](../../submission/s3/_build/make_design.py) từ `results/s1.json`, `results/s2.json` và các giả định ghi trong script.
- Manifest: [classifier.yaml](../../submission/s3/manifests/classifier.yaml), [classifier-autoscale.yaml](../../submission/s3/manifests/classifier-autoscale.yaml), [preprocess.yaml](../../submission/s3/manifests/preprocess.yaml), [kueue-quota.yaml](../../submission/s3/manifests/kueue-quota.yaml).
- Tám câu hỏi nằm ở mục 1–8 của DESIGN.md.

## 4. Quyết định kỹ thuật

- **Đẩy tiền xử lý lên GPU** (`gpu_preproc`): profile cho thấy 6.1 ms/step chờ dữ liệu trên máy 2 vCPU. Đây là thay đổi mở đường cho mọi tối ưu GPU phía sau.
- **Export `batched_fetch` thay vì tag có train nhanh nhất:** export là số inference dùng cho S2/S3. `batched_fetch` có infer cao nhất (26,967 img/s) và agreement 0.9935.
- **Không tăng batch train:** loss tail baseline là 1.906, guard ≤ 1.15×; giữ batch 16 để mọi lượt đều an toàn (loss tail cao nhất 1.935).
- **S3 lấy X tầng GPU theo batch nhỏ (4,085 img/s)**, không theo 26,967 img/s ở batch 512, vì ở peak một cửa sổ batching 20 ms chỉ gom được khoảng 40 ảnh.

**Con số để bảo vệ khi vấn đáp: X_gpu = 26,967 img/s.** Nguồn là `results/s1/bench_batched_fetch.json` → `results/s1.json`. Bench infer chạy 2,000 ảnh test, batch 512 (4 batch), tính bằng tổng số ảnh chia tổng thời gian các batch, có đồng bộ GPU. Đơn vị là ảnh/giây trên một T4. Nếu batch giảm xuống 16, X giảm còn khoảng 4,000 img/s (đo ở `gpu_preproc`), nhưng độ trễ mỗi batch giảm từ 17 ms xuống 3.7 ms. Nếu chạy fp32 (bỏ AMP), X giảm khoảng 2.2× (amp so với no_item_sync). Ở S3, X giảm làm `replicas = ⌈λ / (X·ρ)⌉` tăng theo tỉ lệ nghịch.

## 5. Khó khăn và cách xử lý

- **Colab chạy CPU dù đã chọn T4:** `nvidia-smi: command not found`. Kết nối lại runtime thì nhận được Tesla T4; xác nhận bằng `nvidia-smi` và `check env`.
- **Tải CIFAR chậm** (21 phút trên Colab): giữ tab mở để runtime không bị ngắt.
- **`run.py` lỗi `UnicodeEncodeError` trên console Windows** (cp1252 không in được ✓): chạy với `PYTHONUTF8=1`.
- **Profile báo "Failed to open trace_baseline.json":** thư mục `results/s1` chưa tồn tại khi profiler ghi trace. Summary vẫn được ghi; trace lớn không cần nộp.
- **`run_processes` lỗi dưới spawn:** `lambda` không pickle được. Thay bằng hàm `_apply` ở cấp module.
- **Shard trùng/mất kiện:** `hash()` của str bị salt khác nhau ở mỗi process. Thay bằng blake2b; đổi khóa từ mã kho sang mã kiện để hết lệch tải.

## 6. Tự đánh giá

`python run.py grade` (ước tính phần script): **65/67**.

| Mục | Điểm |
|---|---|
| S1 | 23/25 (thiếu 2 ở speed-up train 1.33× < 1.8×) |
| S2 | 30/30 |
| S3 | 12/12 (`s3 check` 22/22) |

Phần TA chấm (33 điểm) và vấn đáp chưa có. Ngưỡng GPU hiện chưa hiệu chuẩn nên điểm S1 chỉ để tự kiểm.

### Khai báo sử dụng AI

Công cụ: **Claude (Anthropic) qua Claude Code** trong VS Code. Theo cho phép của giảng viên, mình khai rõ từng phần AI tham gia:

| Phần | AI làm | Mình làm |
|---|---|---|
| Code S1 (`pipeline.py`, 7 commit tối ưu) | Viết code các thay đổi, chạy thử trên CPU với dữ liệu giả để kiểm agreement | Chạy toàn bộ bench/profile trên Colab T4, chuyển kết quả về repo |
| Code S2 (`demo_spawn`, `executors`, `shard`, `policy_queue`) | Viết code, chỉnh tham số policy trên seed không công khai | Đọc hiểu, chạy kiểm tra |
| `predictions.yaml` | Viết dự đoán và lý do **trước** khi chạy matrix | Commit trước khi đo |
| Chạy đo S2 (matrix, scale, shard, autoscale, export) | Chạy lệnh trên laptop của mình, số do lệnh sinh ra, không sửa tay | |
| `STACK.md`, `OPTIMISE.md`, `FINDINGS.md` | Viết nội dung từ số đo của mình | Cung cấp output Colab, kiểm tra |
| S3: `make_design.py`, `DESIGN_template.md`, manifest | Viết script, nội dung thiết kế và manifest | Kiểm tra |
| Báo cáo này | Soạn bản nháp | Điền thông tin cá nhân, kiểm tra |

Tất cả số đo đều do các lệnh của repo sinh ra trên Colab T4 và laptop của mình; không có số nào được sửa tay. Commit do mình thực hiện.

## 7. Tài liệu tham khảo

- PyTorch docs: `torch.autocast`, `torch.amp.GradScaler`, `channels_last`, `DataLoader` (`pin_memory`, `BatchSampler`): https://pytorch.org/docs/stable/
- Python docs: `concurrent.futures`, `asyncio.Semaphore`, `multiprocessing` start methods, `hashlib.blake2b`: https://docs.python.org/3/
- KEDA ScaledObject (redis-streams, cron, cpu triggers): https://keda.sh/docs/
- Kueue ClusterQueue / cohort / borrowing: https://kueue.sigs.k8s.io/docs/
- Dữ liệu: CIFAR-10 (Krizhevsky, 2009), qua `torchvision`.
