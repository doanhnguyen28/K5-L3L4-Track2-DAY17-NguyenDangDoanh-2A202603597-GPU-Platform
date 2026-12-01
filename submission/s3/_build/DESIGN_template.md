# S3 · Scale bộ phân loại kiện hàng LogiX-VN lên 100 hub

> File này được sinh bởi `submission/s3/_build/make_design.py` từ `results/s1.json`, `results/s2.json` và các giả định ghi trong script. Đổi một giả định, chạy lại script thì toàn bộ sizing và chi phí cập nhật theo. Số máy kiểm nằm ở [design.yaml](design.yaml), manifest ở [manifests/](manifests/).

**Tóm tắt 30 giây:** mỗi ảnh kiện hàng đi qua 3 tầng: tiền xử lý CPU → phân loại GPU (ResNet-18 từ S1, T4, dynamic batch) → ghi kết quả async. Peak {lam:.0f} ảnh/s **chỉ cần {classifier_replicas_peak} T4 về công suất**, nhưng chạy {gpu_peak} T4 (mỗi zone một cái) để chịu được hỏng hóc. **Nút thắt thật là tầng CPU tiền xử lý: {preprocess_replicas_peak} pod / {pre_vcpu_peak} vCPU ở peak.** Tầng GPU scale theo **độ sâu hàng đợi**, không theo CPU (S2: policy CPU có p95 chờ {c_p95} s, policy queue {q_p95} s). Chi phí ước tính **${usd_1m} cho mỗi 1 triệu ảnh**.

## 1. Ứng dụng và tải

Camera ở mỗi line phân loại chụp kiện hàng, gửi crop 32×32 lên dịch vụ; nhãn trả về điều khiển cửa gạt (diverter). Hôm nay chạy cho 1 line thử nghiệm; mục tiêu là 100 hub × 8 line = 800 line.

| Đại lượng | Giá trị | Vì sao tin |
|---|---|---|
| λ peak | **{lam:.0f} ảnh/s** = {hubs} hub × {lines_per_hub} line × {parcels_per_line_s} kiện/s | Tốc độ băng chuyền giới hạn số kiện/line/s; peak là đầu ca |
| peak / trung bình | {peak_to_avg} | 2 ca/ngày, đêm gần như nghỉ → trung bình {avg:.0f} ảnh/s |
| SLO p95 | {slo_p95_ms} ms | Khoảng cách camera → cửa gạt ở tốc độ băng chuyền cho ~250 ms; giữ 50 ms dự phòng |

**Nếu giả định sai:** nếu mỗi line nhanh gấp đôi (5 kiện/s), λ = {lam:.0f} × 2; sizing tuyến tính theo λ nên chỉ cần chạy lại script — số T4 gần gấp đôi, chi phí/ảnh gần như không đổi vì GPU vẫn chạy ở ρ = {rho_gpu}.

## 2. Nút thắt

| Bước | Loại | Bằng chứng |
|---|---|---|
| Decode JPEG + crop | CPU (thư viện C) | S2 W2: thư viện C nhả GIL nên threads scale được trong một pod |
| ResNet-18 forward | **GPU** | S1: **X_gpu = {X_gpu} img/s** ở batch {s1_batch} (p95 {s1_p95} ms/batch), cold start **T_cold = {T_cold} s** |
| Ghi kết quả (DB/queue) | IO | S2 W3: async chồng các lần chờ 60 ms; một pod giữ {io_inflight} request song song |
| Autoscaling | tín hiệu | S2 autoscale: policy CPU p95 chờ **{c_p95} s**, cost {c_cost}; policy queue p95 chờ **{q_p95} s**, cost {q_cost} |

Bài học từ S1: pipeline gốc bị chặn ở **dữ liệu** (PIL resize từng ảnh trên CPU), không phải ở GPU. Vì vậy thiết kế đẩy resize/normalize lên GPU (như `gpu_preprocess` trong S1) và chỉ gửi uint8 32×32 qua mạng/PCIe. Nếu phần tiền xử lý là Python thuần, đường scaling W1 ở S2 cho thấy phải scale bằng **process/pod**, không phải thread.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, Little `L = λ·W`, headroom `λ·T_cold`.

| Tầng | X (req/s/replica) | ρ | replicas peak | replicas min | W (s) | L = λW | cold (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| preprocess (CPU) | {preprocess_per_replica_rps} | {rho_cpu} | {preprocess_replicas_peak} | {preprocess_replicas_min} | {pre_latency_s} | {preprocess_in_flight} | {pre_cold_s} |
| classifier (T4) | {classifier_per_replica_rps} | {rho_gpu} | **{classifier_replicas_peak}** | {classifier_replicas_min} | {gpu_latency_s} | {classifier_in_flight} | {gpu_cold} |
| result-writer (IO) | {result_writer_per_replica_rps} | {rho_io} | {result_writer_replicas_peak} | {result_writer_replicas_min} | {io_latency_s} | {result_writer_in_flight} | {io_cold_s} |

- **X của tầng GPU** = {X_serve} img/s, lấy từ **số đo S1 ở batch nhỏ** (tag `gpu_preproc`, batch {small_batch}, fp32). Tag export đạt {X_gpu} img/s nhưng ở batch {s1_batch}; ở peak một cửa sổ batching 20 ms chỉ gom được khoảng {lam:.0f} × 0.02 = 40 ảnh, nên dùng số batch nhỏ là ước lượng an toàn (bản fp16 + channels_last ở batch nhỏ chắc chắn không chậm hơn).
- **Kết luận sizing:** công thức cho {classifier_replicas_peak} T4. Ở peak, {gpu_peak} T4 chỉ bận khoảng {gpu_util_peak} % (theo X batch nhỏ), hoặc {gpu_util_exported} % (theo X của tag export). GPU **không** phải nút thắt sau khi tối ưu S1; tầng CPU tiền xử lý mới tốn nhiều máy nhất. Đó cũng là lý do S1 đẩy resize/normalize lên GPU: mỗi ms CPU tiết kiệm được ở đây nhân với {lam:.0f} ảnh/s.
- **X của tầng IO** = {io_inflight} request song song / {io_latency_s} s = {X_io} req/s (Little đảo ngược, giống W3 ở S2).
- **Cold start GPU** = T_cold (S1, {T_cold} s: load weight + chuẩn bị + batch đầu) + {pod_overhead_cold_s} s pull image/khởi pod = {gpu_cold} s.
- **Headroom:** trong {gpu_cold} s chờ một pod GPU mới, {head_gpu} ảnh dồn lại (λ·T_cold). Không thể để tầng GPU chạy sát nút: hàng đợi phải chứa được lượng này, và đầu ca phải **pre-scale theo lịch** thay vì đợi autoscaler.
- Không có LLM nên không cần tính KV cache; ResNet-18 ~45 MB weight fp32, một T4 16 GB dư nhiều VRAM.

## 4. Kiến trúc

```mermaid
flowchart LR
  CAM[800 camera] --> GW[Ingress] --> PRE[preprocess · Deployment · KEDA CPU + cron]
  PRE --> Q[(hàng đợi ảnh)]
  Q --> CLS[classifier · Deployment T4 · KEDA theo queue depth]
  CLS --> W[result-writer · Deployment · scale theo concurrency]
  W --> DIV[PLC cửa gạt] & DB[(DB audit)]
```

| Tầng | Loại | Tín hiệu scale | Vì sao |
|---|---|---|---|
| preprocess | Deployment | CPU | Việc thuần CPU nên CPU phản ánh đúng tải |
| classifier | Deployment (có thể là InferenceService) | **queue depth** | GPU-bound: CPU của pod gần như rảnh khi GPU bận, nên scale theo CPU sẽ không phản ứng (đúng hiện tượng S2: p95 {c_p95} s so với {q_p95} s) |
| result-writer | Deployment | concurrency | IO-bound: CPU thấp dù đang nghẽn, giống W3 |

Pre-scale **tầng preprocess** lên {preprocess_replicas_peak} pod theo lịch 10 phút trước mỗi ca (KEDA cron trigger) vì một đợt tăng ngắn hơn cold start ({gpu_cold} s) thì autoscaler phản ứng không kịp. T_cold của model chỉ {T_cold} s (không dùng `torch.compile`), nên phần lớn cold start là pull image và khởi pod, không phải model; nếu sau này bật compile, T_cold tăng và headroom phải tính lại.

## 5. GPU

- **Loại:** T4 16 GB. Model nhỏ, fp16 tensor core (S1 dùng AMP). A100/H100 thừa và đắt cho ResNet-18 64×64.
- **Số lượng:** công thức cho {classifier_replicas_peak}; triển khai **{gpu_peak}** (sàn sẵn sàng: mất một node/zone thì T4 còn lại vẫn gánh đủ peak). KEDA cho phép lên tới 12 nếu tải tăng ngoài dự kiến hoặc model sau này nặng hơn.
- **Chia sẻ:** **dedicated**, 1 GPU/pod. T4 không hỗ trợ MIG; time-slicing không cô lập bộ nhớ và làm p95 dao động, nên chỉ dùng cho môi trường dev. MPS là lựa chọn nếu sau này chạy thêm model nhỏ thứ hai trên cùng GPU.
- **Quota:** team vận hành phân loại và team data-science chia chung cụm. Kueue `ClusterQueue` cấp cho serving một quota đảm bảo bằng replicas peak; job train/batch của data-science chỉ mượn phần GPU dư, và bị preempt khi serving cần (xem [manifests/kueue-quota.yaml](manifests/kueue-quota.yaml)).

## 6. Manifest

- [classifier.yaml](manifests/classifier.yaml): Deployment T4 (`nvidia.com/gpu: 1`), `readinessProbe` gọi `/ready`, endpoint chỉ trả 200 sau khi load weight **và** chạy xong một batch warm-up; `startupProbe` cho phép tới {gpu_cold} s; Service; PodDisruptionBudget.
- [classifier-autoscale.yaml](manifests/classifier-autoscale.yaml): KEDA ScaledObject cho GPU theo độ dài hàng đợi (min 2, max 12), và ScaledObject cho preprocess theo CPU + cron pre-scale đầu ca.
- [preprocess.yaml](manifests/preprocess.yaml): Deployment CPU (autoscale do KEDA ở file trên quản lý).
- [kueue-quota.yaml](manifests/kueue-quota.yaml): ResourceFlavor, ClusterQueue, LocalQueue.

## 7. Khi nó hỏng

| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Camera một hub bị lóa/bẩn: ảnh vẫn tới, dự đoán sai mà không báo lỗi | Độ tin cậy max-softmax trung bình theo hub giảm > 15 % so với 7 ngày trước | Chuyển line đó sang làn thủ công, báo hub vệ sinh camera; các hub khác không ảnh hưởng |
| Đầu ca, tải tăng nhanh hơn tốc độ khởi pod (nhất là {preprocess_replicas_peak} pod CPU) | queue age p95 > 0.5 s trong khi `starting > 0` | Pre-scale preprocess theo lịch; hàng đợi giữ ảnh (không drop); cửa gạt giữ băng nếu nhãn trễ |
| Model mới lệch số (fp16/channels_last) hoặc lệch dữ liệu | Canary: agreement với tham chiếu fp32 < 98 % (cùng ngưỡng bench S1) | Tự rollback canary, giữ image cũ |
| Node spot T4 bị thu hồi lúc peak | ready < desired, node NotReady | PDB minAvailable 2, sàn on-demand, KEDA tạo lại pod; hàng đợi đỡ khoảng {gpu_cold} s |

## 8. Chi phí

| | Giá trị |
|---|---|
| Giá T4 | ${gpu_hour_usd}/giờ (on-demand, giả định) |
| GPU-giờ/ngày tối thiểu | {gh_min} ({gpu_min} × 24) |
| GPU-giờ/ngày nếu chạy peak cả ngày | {gh_peak} |
| GPU-giờ/ngày thực tế ({peak_hours_per_day} giờ peak) | {gh_real} |
| Chi phí/ngày (GPU + CPU preprocess) | ${usd_day} cho {req_day_m} triệu ảnh |
| **Chi phí / 1,000 request** | **${usd_1k}** (≈ ${usd_1m} / 1 triệu) |

**Phương án rẻ hơn 1: một T4 spot thay cho T4 thứ hai.** Một T4 on-demand gánh đủ peak; T4 dự phòng chạy spot (~{spot_factor} giá) → tiết kiệm khoảng ${spot_save_usd_day}/ngày. Cái giá: khi spot bị thu hồi đúng lúc T4 on-demand cũng hỏng thì mất dự phòng; hàng đợi giữ ảnh trong lúc tạo lại pod (failure mode 4).

**Phương án rẻ hơn 2: ban đêm chạy CPU.** Pod CPU {cpu_infer_vcpu} vCPU (${cpu_pod_usd_h}/giờ, giả định {cpu_infer_rps} img/s) tốn ${cpu_usd_1m_img}/triệu ảnh, GPU ở ρ = {rho_gpu} chỉ tốn ${gpu_usd_1m_img}/triệu ảnh. Nhưng một T4 là chi phí cố định theo giờ, nên **điểm hòa vốn ở khoảng {breakeven_rps} ảnh/s**: dưới mức này (ban đêm, ngày lễ), tắt hẳn GPU và phục vụ bằng CPU rẻ hơn; trên mức này GPU rẻ hơn hẳn. Cái giá: hai đường phục vụ phải cho cùng kết quả (cần kiểm agreement giữa hai backend) và chuyển đổi tốn một lần cold start.
