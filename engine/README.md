# Dora engine

Inference của Dora (Flash 20,6M: Mamba-3 + MLA) viết từ đầu bằng C++ và NEON cho Apple silicon, không dùng
MLX, onnxruntime hay BLAS. Đọc thẳng checkpoint `.pth` và lượng tử hóa int8 lúc nạp (~60 ms): không cần export.

```bash
engine/build.sh                                           # cần Xcode command line tools
engine/dora_web_native out/dora_edge                      # web chat, http://localhost:7860, không cần Python
engine/dora_web_native out/dora_edge --hot 10             # giữ CPU "nóng" 10 giây sau mỗi tin nhắn
engine/dora_web_native out/dora_edge --bench
python scripts/dora_web.py out/dora_edge                  # bản Python, tự dùng engine này trên máy Mac
```

`out/dora_edge` chứa `tokenizer.json` và `config.json`; checkpoint là file `source` trong `config.json`
(nằm trong thư mục đó hoặc ngay bên cạnh), hoặc chỉ định bằng `--weights`.

## Ubuntu / x86_64

Trên Ubuntu 24.04 cần `g++`, `make` và `libutf8proc-dev`:

```bash
apt-get install -y --no-install-recommends g++ make libutf8proc-dev
engine/build.sh
engine/dora_web_native out/dora_edge --threads 1 --host 0.0.0.0 --port 7860 --bench
```

Bản Linux dùng AVX2/FMA/F16C (CPU phải có các cờ này), int8 weights, tokenizer utf8proc và
không cần Python/ONNX. Benchmark trên DigitalOcean 1 vCPU 2 GHz, 458 MB RAM:

| | tok/s |
|---|---:|
| native AVX2, 1 luồng, decode | **461 trung vị**, 534 cao nhất |
| native AVX2, 1 luồng, tính cả đọc prompt | 321 trung vị |

Kiểm tra trên VPS: tokenizer khớp từng token với `tokenizers`, top-1 logits int8 khớp 9/9 so với
float32, HTTP `/info` và `/chat` chạy đúng.

## Tốc độ

M1 Pro, tốc độ decode trên cùng 6 câu hỏi, temperature 0.7, top-p 0.9, top-k 50, trung vị 8 vòng chạy xen kẽ:

| | tok/s |
|---|---|
| **engine int8, 4 nhân** | **6576** |
| **engine int8, 1 nhân** | **2929** |
| MLX int4 + MTP, GPU | 1062 |
| MLX int4, GPU | 980 |
| onnxruntime int4, 4 nhân | 825 |

NLL trên 3 hàng dữ liệu chat dài 1024 token: fp32 (PyTorch) 2,020; engine int8 2,019.

Sau một lúc nghỉ, nhân CPU hạ xung nên câu kế tiếp chỉ đạt khoảng 3500 tok/s. `--hot` giữ mức khoảng 5800,
đổi lại 4 nhân chạy liên tục trong số giây đó, nên mặc định tắt. 4 luồng là mức tốt nhất trên máy đang dùng việc khác.

## Vì sao nhanh

- **CPU thay vì GPU.** Mỗi token là 41 phép nhân ma trận nhỏ nối tiếp nhau; một lượt CPU-GPU đã mất ~150 µs, bằng
  thời gian engine tính xong một token.
- **Int8 + SDOT**, ma trận xếp thành khối 32 hàng x 4 cột; mỗi luồng luôn đọc đúng phần trọng số của mình.
- **Hai token một lượt.** Đọc trọng số từ bộ nhớ chậm hơn tính toán, nên một lượt đọc phục vụ hai token: đầu MTP đoán
  trước token kế tiếp, model kiểm tra lại (đúng khoảng 64%). Phân phối câu trả lời không đổi.
- **Luồng đi theo nhịp** bằng spin barrier; norm, silu và cập nhật trạng thái Mamba gộp ngay vào vòng lặp.
- **Attention** của nhiều head và hai token dùng chung một lượt đọc cache fp16; top-k chạy song song trong từng luồng.

## File

- `dora.cpp`, `dora.h`: engine và giao diện C
- `checkpoint.h`: đọc `.pth` không cần PyTorch
- `tokenizer.h`, `json.h`: tokenizer BPE, cho kết quả giống thư viện `tokenizers`
- `web.cpp`: máy chủ web (trang ở `scripts/dora_web.html`)
