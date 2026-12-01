# S3 · Scale bộ phân loại kiện hàng LogiX-VN lên 100 hub


**Tóm tắt 30 giây:** mỗi ảnh kiện hàng đi qua 3 tầng: tiền xử lý CPU → phân loại GPU (ResNet-18 từ S1, T4, dynamic batch) → ghi kết quả async. Peak 2000 ảnh/s **chỉ cần 1 T4 về công suất**, nhưng chạy 2 T4 (mỗi zone một cái) để chịu được hỏng hóc. **Nút thắt thật là tầng CPU tiền xử lý: 23 pod / 46 vCPU ở peak.** Tầng GPU scale theo **độ sâu hàng đợi**, không theo CPU (S2: policy CPU có p95 chờ 221 s, policy queue 0 s). Chi phí ước tính **$0.53 cho mỗi 1 triệu ảnh**.

## 1. Ứng dụng và tải

Camera ở mỗi line phân loại chụp kiện hàng, gửi crop 32×32 lên dịch vụ; nhãn trả về điều khiển cửa gạt (diverter). Hôm nay chạy cho 1 line thử nghiệm; mục tiêu là 100 hub × 8 line = 800 line.

| Đại lượng | Giá trị | Vì sao tin |
|---|---|---|
| λ peak | **2000 ảnh/s** = 100 hub × 8 line × 2.5 kiện/s | Tốc độ băng chuyền giới hạn số kiện/line/s; peak là đầu ca |
| peak / trung bình | 2.5 | 2 ca/ngày, đêm gần như nghỉ → trung bình 800 ảnh/s |
| SLO p95 | 200 ms | Khoảng cách camera → cửa gạt ở tốc độ băng chuyền cho ~250 ms; giữ 50 ms dự phòng |

**Nếu giả định sai:** nếu mỗi line nhanh gấp đôi (5 kiện/s), λ = 2000 × 2; sizing tuyến tính theo λ nên chỉ cần chạy lại script — số T4 gần gấp đôi, chi phí/ảnh gần như không đổi vì GPU vẫn chạy ở ρ = 0.6.

## 2. Nút thắt

| Bước | Loại | Bằng chứng |
|---|---|---|
| Decode JPEG + crop | CPU (thư viện C) | S2 W2: thư viện C nhả GIL nên threads scale được trong một pod |
| ResNet-18 forward | **GPU** | S1: **X_gpu = 26966.665789779814 img/s** ở batch 512 (p95 17.161928999939846 ms/batch), cold start **T_cold = 0.21074658899988208 s** |
| Ghi kết quả (DB/queue) | IO | S2 W3: async chồng các lần chờ 60 ms; một pod giữ 64 request song song |
| Autoscaling | tín hiệu | S2 autoscale: policy CPU p95 chờ **221 s**, cost 53873.4; policy queue p95 chờ **0 s**, cost 540.0 |

Bài học từ S1: pipeline gốc bị chặn ở **dữ liệu** (PIL resize từng ảnh trên CPU), không phải ở GPU. Vì vậy thiết kế đẩy resize/normalize lên GPU (như `gpu_preprocess` trong S1) và chỉ gửi uint8 32×32 qua mạng/PCIe. Nếu phần tiền xử lý là Python thuần, đường scaling W1 ở S2 cho thấy phải scale bằng **process/pod**, không phải thread.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, Little `L = λ·W`, headroom `λ·T_cold`.

| Tầng | X (req/s/replica) | ρ | replicas peak | replicas min | W (s) | L = λW | cold (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| preprocess (CPU) | 150 | 0.6 | 23 | 4 | 0.02 | 40.0 | 5 |
| classifier (T4) | 4085.2 | 0.6 | **1** | 1 | 0.08 | 160.0 | 30.2 |
| result-writer (IO) | 1066.7 | 0.7 | 3 | 2 | 0.06 | 120.0 | 3 |

- **X của tầng GPU** = 4085.2 img/s, lấy từ **số đo S1 ở batch nhỏ** (tag `gpu_preproc`, batch 16, fp32). Tag export đạt 26966.665789779814 img/s nhưng ở batch 512; ở peak một cửa sổ batching 20 ms chỉ gom được khoảng 2000 × 0.02 = 40 ảnh, nên dùng số batch nhỏ là ước lượng an toàn (bản fp16 + channels_last ở batch nhỏ chắc chắn không chậm hơn).
- **Kết luận sizing:** công thức cho 1 T4. Ở peak, 2 T4 chỉ bận khoảng 24.5 % (theo X batch nhỏ), hoặc 3.7 % (theo X của tag export). GPU **không** phải nút thắt sau khi tối ưu S1; tầng CPU tiền xử lý mới tốn nhiều máy nhất. Đó cũng là lý do S1 đẩy resize/normalize lên GPU: mỗi ms CPU tiết kiệm được ở đây nhân với 2000 ảnh/s.
- **X của tầng IO** = 64 request song song / 0.06 s = 1066.7 req/s (Little đảo ngược, giống W3 ở S2).
- **Cold start GPU** = T_cold (S1, 0.21074658899988208 s: load weight + chuẩn bị + batch đầu) + 30 s pull image/khởi pod = 30.2 s.
- **Headroom:** trong 30.2 s chờ một pod GPU mới, 60421 ảnh dồn lại (λ·T_cold). Không thể để tầng GPU chạy sát nút: hàng đợi phải chứa được lượng này, và đầu ca phải **pre-scale theo lịch** thay vì đợi autoscaler.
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
| classifier | Deployment (có thể là InferenceService) | **queue depth** | GPU-bound: CPU của pod gần như rảnh khi GPU bận, nên scale theo CPU sẽ không phản ứng (đúng hiện tượng S2: p95 221 s so với 0 s) |
| result-writer | Deployment | concurrency | IO-bound: CPU thấp dù đang nghẽn, giống W3 |

Pre-scale **tầng preprocess** lên 23 pod theo lịch 10 phút trước mỗi ca (KEDA cron trigger) vì một đợt tăng ngắn hơn cold start (30.2 s) thì autoscaler phản ứng không kịp. T_cold của model chỉ 0.21074658899988208 s (không dùng `torch.compile`), nên phần lớn cold start là pull image và khởi pod, không phải model; nếu sau này bật compile, T_cold tăng và headroom phải tính lại.

## 5. GPU

- **Loại:** T4 16 GB. Model nhỏ, fp16 tensor core (S1 dùng AMP). A100/H100 thừa và đắt cho ResNet-18 64×64.
- **Số lượng:** công thức cho 1; triển khai **2** (sàn sẵn sàng: mất một node/zone thì T4 còn lại vẫn gánh đủ peak). KEDA cho phép lên tới 12 nếu tải tăng ngoài dự kiến hoặc model sau này nặng hơn.
- **Chia sẻ:** **dedicated**, 1 GPU/pod. T4 không hỗ trợ MIG; time-slicing không cô lập bộ nhớ và làm p95 dao động, nên chỉ dùng cho môi trường dev. MPS là lựa chọn nếu sau này chạy thêm model nhỏ thứ hai trên cùng GPU.
- **Quota:** team vận hành phân loại và team data-science chia chung cụm. Kueue `ClusterQueue` cấp cho serving một quota đảm bảo bằng replicas peak; job train/batch của data-science chỉ mượn phần GPU dư, và bị preempt khi serving cần (xem [manifests/kueue-quota.yaml](manifests/kueue-quota.yaml)).

## 6. Manifest

- [classifier.yaml](manifests/classifier.yaml): Deployment T4 (`nvidia.com/gpu: 1`), `readinessProbe` gọi `/ready`, endpoint chỉ trả 200 sau khi load weight **và** chạy xong một batch warm-up; `startupProbe` cho phép tới 30.2 s; Service; PodDisruptionBudget.
- [classifier-autoscale.yaml](manifests/classifier-autoscale.yaml): KEDA ScaledObject cho GPU theo độ dài hàng đợi (min 2, max 12), và ScaledObject cho preprocess theo CPU + cron pre-scale đầu ca.
- [preprocess.yaml](manifests/preprocess.yaml): Deployment CPU (autoscale do KEDA ở file trên quản lý).
- [kueue-quota.yaml](manifests/kueue-quota.yaml): ResourceFlavor, ClusterQueue, LocalQueue.

## 7. Khi nó hỏng

| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Camera một hub bị lóa/bẩn: ảnh vẫn tới, dự đoán sai mà không báo lỗi | Độ tin cậy max-softmax trung bình theo hub giảm > 15 % so với 7 ngày trước | Chuyển line đó sang làn thủ công, báo hub vệ sinh camera; các hub khác không ảnh hưởng |
| Đầu ca, tải tăng nhanh hơn tốc độ khởi pod (nhất là 23 pod CPU) | queue age p95 > 0.5 s trong khi `starting > 0` | Pre-scale preprocess theo lịch; hàng đợi giữ ảnh (không drop); cửa gạt giữ băng nếu nhãn trễ |
| Model mới lệch số (fp16/channels_last) hoặc lệch dữ liệu | Canary: agreement với tham chiếu fp32 < 98 % (cùng ngưỡng bench S1) | Tự rollback canary, giữ image cũ |
| Node spot T4 bị thu hồi lúc peak | ready < desired, node NotReady | PDB minAvailable 2, sàn on-demand, KEDA tạo lại pod; hàng đợi đỡ khoảng 30.2 s |

## 8. Chi phí

| | Giá trị |
|---|---|
| Giá T4 | $0.35/giờ (on-demand, giả định) |
| GPU-giờ/ngày tối thiểu | 48 (2 × 24) |
| GPU-giờ/ngày nếu chạy peak cả ngày | 48 |
| GPU-giờ/ngày thực tế (8 giờ peak) | 48 |
| Chi phí/ngày (GPU + CPU preprocess) | $36.64 cho 69.1 triệu ảnh |
| **Chi phí / 1,000 request** | **$0.00053** (≈ $0.53 / 1 triệu) |

**Phương án rẻ hơn 1: một T4 spot thay cho T4 thứ hai.** Một T4 on-demand gánh đủ peak; T4 dự phòng chạy spot (~0.35 giá) → tiết kiệm khoảng $5.46/ngày. Cái giá: khi spot bị thu hồi đúng lúc T4 on-demand cũng hỏng thì mất dự phòng; hàng đợi giữ ảnh trong lúc tạo lại pod (failure mode 4).

**Phương án rẻ hơn 2: ban đêm chạy CPU.** Pod CPU 4 vCPU ($0.16/giờ, giả định 100 img/s) tốn $0.741/triệu ảnh, GPU ở ρ = 0.6 chỉ tốn $0.04/triệu ảnh. Nhưng một T4 là chi phí cố định theo giờ, nên **điểm hòa vốn ở khoảng 131.2 ảnh/s**: dưới mức này (ban đêm, ngày lễ), tắt hẳn GPU và phục vụ bằng CPU rẻ hơn; trên mức này GPU rẻ hơn hẳn. Cái giá: hai đường phục vụ phải cho cùng kết quả (cần kiểm agreement giữa hai backend) và chuyển đổi tốn một lần cold start.
