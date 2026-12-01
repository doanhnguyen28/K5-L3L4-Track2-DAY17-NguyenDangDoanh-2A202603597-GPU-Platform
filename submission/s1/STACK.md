# S1 · Stack GPU của máy đo (Colab T4)

Nguồn: [results/env.json](../../results/env.json), lệnh `python run.py check env`.

```
┌──────────────────────────────────────────────────────────────┐
│ lab/s1/pipeline.py  (ResNet-18, AMP fp16, channels_last)      │  code của mình
├──────────────────────────────────────────────────────────────┤
│ torchvision  ·  PyTorch 2.14.1+cu130  (Python 3.13.16)        │  framework
├──────────────────────────────────────────────────────────────┤
│ cuDNN 9.28 (92800) · cuBLAS  — kernel conv/GEMM cho sm_75     │  thư viện tăng tốc (đi kèm wheel)
├──────────────────────────────────────────────────────────────┤
│ CUDA runtime 13.0  (libcudart, đóng gói trong wheel cu130)    │  user-space runtime
├──────────────────────────────────────────────────────────────┤
│ NVIDIA driver 580.82.07  (libcuda + kernel module)            │  driver: hỗ trợ tối đa CUDA 13.0
│ Linux 6.6.159+ x86_64, 2 vCPU                                 │
├──────────────────────────────────────────────────────────────┤
│ Tesla T4 · Turing · compute capability 7.5 (sm_75)            │  phần cứng
│ 15360 MiB GDDR6 · tensor core fp16/int8 (không có bf16 nhanh) │
└──────────────────────────────────────────────────────────────┘
```

Quy tắc ghép tầng: driver phải **mới bằng hoặc hơn** CUDA runtime mà wheel được build (ở đây driver 580 hỗ trợ CUDA 13.0, wheel là cu130, vừa khớp). Binary kernel trong wheel phải có SASS cho `sm_75` hoặc PTX từ kiến trúc ≤ 7.5.

Hệ quả cho S1: chỉ có **2 vCPU**, nên mọi việc tiền xử lý trên CPU (PIL resize từng ảnh) là nút thắt tiềm năng. T4 có tensor core fp16, nên AMP fp16 có lợi cho inference; bf16 thì không có lợi trên Turing.

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: cài wheel `cu130` trên máy có driver chỉ hỗ trợ CUDA 12.2.
- `torch.cuda.is_available()` trả `False` kèm cảnh báo *"The NVIDIA driver on your system is too old (found version 12020)…"*.
- Khi cố dùng GPU thì gặp `RuntimeError: CUDA driver version is insufficient for CUDA runtime version` (`cudaErrorInsufficientDriver`).
- **Tầng lỗi:** ranh giới giữa **CUDA runtime** (trong wheel) và **driver** (libcuda do hệ thống cài). Phần cứng và code không có lỗi.
- Cách sửa: nâng driver, hoặc cài wheel build cho CUDA cũ hơn (`cu126`…) mà driver hiện tại hỗ trợ.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên T4 (`sm_75`)

- `sm_90` là Hopper (H100). Binary SASS cho sm_90 không chạy được trên Turing. PTX chỉ JIT được **lên** kiến trúc mới hơn, không xuống kiến trúc cũ hơn, nên cũng không cứu được.
- PyTorch vẫn import được và có thể cảnh báo *"Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation"*. Kernel đầu tiên chạy trên GPU sẽ lỗi `CUDA error: no kernel image is available for execution on the device`.
- **Tầng lỗi:** tầng **binary kernel của framework/thư viện** (cách build image) không khớp với **phần cứng**. Driver và runtime vẫn bình thường.
- Cách sửa: build với `TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;9.0"` (hoặc dùng wheel chính thức có fat binary), hoặc chạy image đó trên GPU sm_90.
