# Dora engine

Inference của Dora (Flash 20,6M: Mamba-3 + MLA) viết từ đầu bằng C++ và NEON cho Apple silicon, không dùng
MLX, onnxruntime hay BLAS. Đọc thẳng checkpoint `.pth` và lượng tử hóa lúc nạp (~0,2 giây): không cần export.

```bash
engine/build.sh                                           # cần Xcode command line tools
engine/dora_web_native out/dora_edge                      # web chat, http://localhost:7860, không cần Python
engine/dora_web_native out/dora_edge --hot 10             # giữ CPU "nóng" 10 giây sau mỗi tin nhắn
engine/dora_web_native out/dora_edge --bits 8             # mọi ma trận int8 (mặc định 4: một phần ở 4 bit, nhanh hơn)
engine/dora_web_native out/dora_edge --batch 4            # nhiều người cùng lúc: mỗi nhân ghép tới 4 hội thoại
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

Bản Linux dùng AVX2/FMA/F16C (CPU phải có các cờ này), trọng số int8 và 4 bit như bản Mac, tokenizer utf8proc và
không cần Python/ONNX. Benchmark trên DigitalOcean 1 vCPU 2 GHz, 458 MB RAM:

| | tok/s |
|---|---:|
| native AVX2, 1 luồng, decode | **461 trung vị**, 534 cao nhất |
| native AVX2, 1 luồng, tính cả đọc prompt | 321 trung vị |

Kiểm tra trên VPS: tokenizer khớp từng token với `tokenizers`, top-1 logits int8 khớp 9/9 so với
float32, HTTP `/info` và `/chat` chạy đúng.

Bản engine hiện tại trên cùng VPS (L2 4 MB), decode trung vị, trung bình 4 vòng đo xen kẽ: `--bits 4` (mặc định)
516 tok/s, `--bits 8` 448 tok/s.

## Tốc độ

M1 Pro, 6 câu hỏi nối tiếp trong một hội thoại, temperature 0.7, top-p 0.9, top-k 50, trung vị 14 vòng chạy xen kẽ
(máy đang dùng việc khác, nên chỉ so sánh các dòng trong cùng một lượt đo):

| | tok/s |
|---|---|
| **engine, 4 nhân, `--bits 4` (mặc định)** | **7339** |
| engine, 4 nhân, `--bits 8` | 6534 |
| engine bản trước (int8), 4 nhân | 5174 |
| engine, 1 nhân | 2983 |

Lượt đo trước đó, khi engine bản trước đạt 6576: MLX int4 + MTP trên GPU 1062, MLX int4 trên GPU 980,
onnxruntime int4 4 nhân 825 tok/s.

Loss trên 16 hàng dữ liệu chat dài 1024 token: float 2,131; `--bits 8` 2,132; `--bits 4` 2,138.

Sau một lúc nghỉ, nhân CPU hạ xung nên câu kế tiếp chậm hơn khoảng 1,5 lần. `--hot` giữ nhân ở xung cao, đổi lại 4 nhân
chạy liên tục trong số giây đó, nên mặc định tắt. 4 luồng là mức tốt nhất trên máy đang dùng việc khác (5, 6, 8 đều chậm hơn).

## Nhiều người cùng lúc (`--batch`)

Mặc định máy chủ trả lời từng câu một, dồn 4 nhân cho mỗi câu. Với `--batch 4`, mỗi nhân chạy riêng và ghép tới 4 hội
thoại vào một lượt đọc trọng số; hội thoại vào và ra giữa hai lượt (continuous batching). Các nhân dùng chung trọng số và
một hàng đợi. Token sinh ra giống hệt khi chạy riêng từng hội thoại trên 1 nhân.

Đo qua HTTP trên M1 Pro (8 nhân nhanh), người dùng gửi liên tục, chương trình giả lập chạy trên cùng máy:

| Số người | Mặc định | Chờ chữ đầu | `--batch 4` | Chờ chữ đầu |
|---|---|---|---|---|
| 8 | 3824 tok/s | 51 ms | **7127 tok/s** | 9 ms |
| 32 | 4411 tok/s | 210 ms | **11942 tok/s** | 26 ms |
| 96 | 4541 tok/s | 662 ms | **13171 tok/s** | 91 ms |

Đổi lại, khi chỉ có một người thì mỗi câu chạy trên 1 nhân: khoảng 3000 thay vì 7000-8000 tok/s. `--hot` không có tác
dụng trong chế độ này. Nhớ tăng `--max_sessions` nếu có hơn 64 người.

## Vì sao nhanh

- **CPU thay vì GPU.** Một lượt CPU-GPU (Metal) mất 140-220 µs kể cả với việc nhỏ nhất, trong khi engine tính xong cả
  một lượt hai token trong khoảng 150-200 µs. Chia việc giữa CPU và GPU theo từng token vì thế luôn chậm hơn.
- **Int8 + SDOT**, ma trận xếp thành khối 32 hàng x 4 cột. Trọng số được lưu riêng cho từng luồng, đúng thứ tự một lượt
  đọc, nên mỗi nhân chỉ đọc tuần tự một vùng nhớ của mình.
- **Hai token một lượt.** Đọc trọng số từ bộ nhớ chậm hơn tính toán, nên một lượt đọc phục vụ hai token: đầu MTP đoán
  trước token kế tiếp, model kiểm tra lại (đúng khoảng 60%). Phân phối câu trả lời không đổi.
- **20 MB trọng số không vừa 12 MB cache L2** của một cụm 4 nhân, nên `--bits 4` lưu đầu MTP và MLP của nửa số lớp đầu
  ở 4 bit: mỗi lượt đọc ít hơn 3 MB, nhanh hơn khoảng 12-20%, loss tăng 0,005. Lỗi của đầu MTP chỉ làm giảm số lần đoán
  trúng, không đổi câu trả lời. Nửa số lớp sau tốn loss gấp ba nên giữ int8.
- **Các luồng gặp nhau mỗi lớp con một lần** (21 lần mỗi lượt thay vì 51): mỗi luồng giữ bản sao riêng của dòng
  residual, tính phần hàng của mình, đẩy qua phần cột của mình trong ma trận ra, rồi công bố một tổng riêng phần.
- **Trạng thái Mamba cập nhật lười:** các cập nhật hạng 1 được giữ lại dưới dạng vài vector và gộp vào ma trận mỗi
  16 token, nên mỗi token chỉ tốn một tích vô hướng cho mỗi hàng, và bỏ một token đoán sai không tốn gì.
- **Attention** của nhiều head và hai token dùng chung một lượt đọc cache fp16; các khối cache đang ghi là bản riêng
  của từng luồng. Top-k chạy song song trong từng luồng.

## File

- `dora.cpp`, `dora.h`: engine và giao diện C
- `checkpoint.h`: đọc `.pth` không cần PyTorch
- `tokenizer.h`, `json.h`: tokenizer BPE, cho kết quả giống thư viện `tokenizers`
- `web.cpp`: máy chủ web (trang ở `scripts/dora_web.html`)
