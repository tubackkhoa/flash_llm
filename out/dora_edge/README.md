# Dora 20M: trò chuyện tiếng Việt trên CPU

Dora là trợ lý trò chuyện tiếng Việt cho vòng giọng nói STT → LLM → TTS. Model nhỏ: 20,6 triệu
tham số, kiến trúc lai Mamba-3 + MLA, xuất ra ONNX để chạy trên CPU không cần GPU.

| File | Dung lượng | Ghi chú |
|---|---|---|
| `model_int4.onnx` + `model_int4_decode.onnx` | 16 + 16 MB | nhỏ nhất, nhanh nhất trên máy ARM (Mac M1/M2, Raspberry Pi) |
| `model_int8.onnx` + `model_int8_decode.onnx` | 33 + 32 MB | chính xác hơn một chút, nhanh trên máy chủ x86 |
| `tokenizer.json`, `config.json` | | tokenizer tiếng Việt, cấu hình sinh câu |

## Chạy thử

Cần Python 3.9 trở lên.

```bash
git clone https://github.com/tubackkhoa/flash_llm.git
cd flash_llm
pip install onnxruntime numpy tokenizers

# chat trên trang web: mở http://localhost:7860
python scripts/dora_web.py out/dora_edge --model model_int4.onnx

# hoặc chat ngay trong terminal
python scripts/dora_runtime.py out/dora_edge --model model_int4.onnx

# đo tốc độ trên máy của bạn
python scripts/dora_runtime.py out/dora_edge --bench
```

Trang web có nút mic (nhận giọng nói tiếng Việt) và "Đọc to" (giọng đọc của trình duyệt). Trình duyệt
chỉ cho dùng mic trên `localhost` hoặc `https://`. Muốn đặt lên máy chủ có https, xem `deploy/Caddyfile`
và `deploy/dora-web.service`.

## Dùng trong code

```python
import sys; sys.path.insert(0, "scripts")
from dora_runtime import Dora

dora = Dora("out/dora_edge", model="model_int4.onnx", threads=2)
for sentence in dora.chat("hôm nay mình hơi mệt"):   # trả từng câu một: đưa ngay cho TTS
    print(sentence)
dora.reset()                                          # bắt đầu hội thoại mới
```

## Số đo

| Máy | Tốc độ | Câu đầu tiên | RAM |
|---|---|---|---|
| Máy chủ 1 vCPU x86, 2 GB RAM (int8, 1 luồng) | ~160 token/giây | ~0,1 s | ~180 MB |
| MacBook M1 Pro (int4, 4 luồng) | ~550–700 token/giây | ~20 ms | ~150 MB |

Trên 24 hội thoại 4 lượt, do deepseek-flash chấm, Dora 20M thắng minimind-3 (64M) 23 trận, hòa 1,
không thua: minimind-3 gần như không nói được tiếng Việt.

Dora giỏi trò chuyện hằng ngày nhưng biết ít kiến thức: model nhỏ cỡ này có thể trả lời sai sự thật.
