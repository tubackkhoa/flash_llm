# Dora: trợ lý trò chuyện tiếng Việt 20M chạy trên CPU

Dora là một mô hình ngôn ngữ nhỏ (**20,6 triệu tham số**) được train từ đầu cho **trò chuyện tiếng Việt
bằng giọng nói**. Bản chính hiện tại là **voice2**. Dora được làm cho robot và thiết bị yếu:

```
nghe (STT)  →  Dora trả lời  →  nói (TTS)
```

Dora chạy hoàn toàn trên CPU, không cần GPU hay internet. Model chỉ nặng 16 MB, ra câu đầu tiên trong
khoảng 0,1 giây trên một máy chủ 1 nhân CPU. Câu trả lời ngắn, tự nhiên, đọc to được: không markdown,
không danh sách, không emoji.

Dự án phát triển từ [MiniMind](https://github.com/jingyaogong/minimind) (README gốc: [README_en.md](README_en.md)).

## Ví dụ hội thoại

<p align="center"><img src="images/dora_demo.gif" width="560" alt="Dora trò chuyện 5 lượt qua giọng nói"></p>

Video quay thật, nói bằng micro: mỗi câu nhận dạng giọng nói xong được gửi thẳng cho Dora. Model là bản
int8 chạy trên máy chủ 1 nhân CPU, ra chữ đầu tiên trong khoảng 80-125 ms. Nhận dạng giọng nói đôi khi
nghe nhầm (ví dụ "Dora" thành "đôla") mà Dora vẫn hiểu ý. Mỗi lần chạy câu trả lời khác đi một chút.

## Chạy thử trong 1 phút

Model ONNX có sẵn trong repo (`out/dora_edge/`). Cần Python 3.9 trở lên.

```bash
git clone https://github.com/tubackkhoa/flash_llm.git
cd flash_llm
pip install onnxruntime numpy tokenizers

python scripts/dora_web.py out/dora_edge --model model_int4.onnx    # trang web: http://localhost:7860
python scripts/dora_runtime.py out/dora_edge --model model_int4.onnx  # chat trong terminal
python scripts/dora_runtime.py out/dora_edge --bench                  # đo tốc độ trên máy bạn
```

### Bản nhanh nhất: engine C++ viết riêng

Thư mục [`engine/`](engine/README.md) là engine viết từ đầu cho Dora, không cần Python, onnxruntime hay MLX. Chạy trên
Mac Apple silicon và Linux x86_64 có AVX2. Engine đọc thẳng checkpoint `out/flash_dora_voice2.pth` (39 MB, có sẵn
trong repo); model tự train thì chỉ đường dẫn bằng `--weights`. Mac cần Xcode command line tools, Ubuntu cần
`g++` và `libutf8proc-dev`.

```bash
engine/build.sh
engine/dora_web_native out/dora_edge           # http://localhost:7860
engine/dora_web_native out/dora_edge --bench   # đo tốc độ
```

Trang web có:
- **mic**: bấm một lần là nghe liên tục, nói xong câu thì tự gửi, tạm dừng khi Dora đang nói;
- **Đọc to**: dùng giọng tiếng Việt của trình duyệt;
- số token, tốc độ và RAM của từng câu trả lời.

Trình duyệt chỉ cho dùng mic trên `localhost` hoặc `https://`.

Dùng trong code:

```python
import sys; sys.path.insert(0, "scripts")
from dora_runtime import Dora

dora = Dora("out/dora_edge", model="model_int4.onnx", threads=2)
for sentence in dora.chat("hôm nay mình hơi mệt"):   # trả từng câu: đưa ngay cho TTS
    print(sentence)
dora.reset()                                          # hội thoại mới
```

## Số đo

| | Kết quả |
|---|---|
| Tham số | 20,6M |
| Dung lượng ONNX | 16,5 MB (int4), 35 MB (int8) |
| Bộ nhớ mỗi hội thoại (ONNX) | ~0,9 MB + ~2,5 KB mỗi token |

**Tốc độ sinh chữ** (token/giây):

| Máy | Engine C++ | ONNX |
|---|---|---|
| MacBook M1 Pro, 4 luồng | **~7.300** | ~550–730 (int4) |
| Máy chủ 1 vCPU x86, 1 luồng | **~516** | ~160 (int8) |

Hai cột đo ở những lần khác nhau, và hai bản trên máy chủ chạy ở hai VPS khác nhau (458 MB và 2 GB RAM), nên chỉ để so
tương đối. Engine C++ trên máy chủ ra chữ đầu tiên sau ~30 ms và dùng ~35 MB RAM; bản ONNX là ~0,1 s và ~180 MB.
Engine lưu một phần trọng số ở 4 bit, phần còn lại int8: loss 2,138 so với 2,131 của bản float. Cách đo và lý do nhanh:
[`engine/README.md`](engine/README.md).

**Chất lượng hội thoại.** Bộ đo gồm 24 kịch bản, mỗi kịch bản 4 lượt nói kiểu STT. Giám khảo
deepseek-flash đọc cả hai đoạn hội thoại theo hai thứ tự để triệt tiêu thiên vị vị trí
(`scripts/judge_chat_vi.py`; 50% nghĩa là ngang nhau).

| So sánh | Thắng / thua / hòa | Điểm |
|---|---|---|
| voice2 với minimind-3 (64M, MiniMind chính thức) | 23 / 0 / 1 | **98%** |
| voice2 với voice (bản trước) | 12 / 0 / 12 | 75% |

minimind-3 gần như không nói được tiếng Việt: tokenizer 6.400 từ Trung/Anh chỉ được khoảng 1,1 ký
tự/token, nên câu trả lời thành chữ vô nghĩa.

## Bản 41M (f40) và so sánh với Qwen3

f40 cùng kiến trúc Flash nhưng to gấp đôi: d=512, 10 lớp `MAMAMAMAMA`, MLP 1408, **41,2M tham số**. Train bằng
PyTorch trên một GPU RTX PRO 4000 (24 GB) trong khoảng 3,6 giờ, cùng ba bước như voice2 (`scripts/train_f40.sh`):

| Bước | Token | Thời gian | Val loss |
|---|---|---|---|
| Pretrain (toàn bộ `vi` + `vi_mix`) | 560M | 200 phút | 2,212 |
| Anneal (`vi_chat2`) | 39M | 11 phút | 1,832 |
| SFT giọng nói (cùng dữ liệu và số token như voice2) | 10,2M | 3 phút | 1,685 |

**Độ chính xác: bit trên mỗi ký tự** (càng thấp càng tốt; so được giữa các tokenizer khác nhau,
`scripts/eval_bpc.py`). "Câu trả lời của Dora" là câu trả lời trong 1% hội thoại SFT không dùng để train.

| Model | Câu trả lời của Dora | Hội thoại `vi_chat2` | Văn bản chung `vi_mix` |
|---|---|---|---|
| voice2 (20,6M) | 0,800 | 0,916 | 1,259 |
| **f40 (41,2M)** | **0,657** | **0,720** | 1,019 |
| Qwen3-0.6B | 1,240 | 1,148 | 1,221 |
| Qwen3-4B-Instruct-2507 | 1,255 | 0,984 | **1,006** |

`vi_chat2` và `vi_mix` cùng nguồn với dữ liệu train của Dora nên hai cột này có lợi cho Dora.

**Chất lượng hội thoại** (24 kịch bản như trên, giám khảo Qwen3-4B-Instruct-2507 4-bit chạy trên máy). Qwen được cho
system prompt đóng vai Dora: trả lời ngắn, văn nói, không markdown hay emoji.

| So sánh | Thắng / thua / hòa | Điểm |
|---|---|---|
| f40 với voice2 | 13 / 4 / 7 | **69%** |
| f40 với Qwen3-0.6B (có system prompt) | 23 / 0 / 1 | **98%** |
| voice2 với Qwen3-0.6B (không system prompt) | 23 / 0 / 1 | 98% |
| f40 với Qwen3-4B-Instruct (có system prompt) | 2 / 18 / 4 | 17% |

Giám khảo cũng chính là Qwen3-4B nên có thể thiên vị câu trả lời của chính nó, dù nó vẫn dùng emoji. Qwen3-0.6B trả
lời kiểu trợ lý chung chung, lặp "Chào bạn! Mình cảm ơn nhé!" và hay dùng emoji.

**Tốc độ và bộ nhớ** (1 người dùng, token/giây; Dora khoảng 3,8 ký tự/token, Qwen3 khoảng 3,4 ký tự/token tiếng Việt):

| Model | Mac M1 Pro | Bộ nhớ trên Mac | GPU RTX PRO 4000 (vLLM, bf16) | VRAM trọng số |
|---|---|---|---|---|
| voice2 20,6M | ~8.100 (engine C++, CPU 4 luồng) | ~90 MB | | |
| f40 41,2M | ~3.200 (engine C++, CPU 4 luồng) | ~160 MB | | |
| Qwen3-0.6B | 228 (MLX 4-bit, GPU) | 0,6 GB | 365 (16 người: 4.461 tổng) | 1,1 GB |
| Qwen3-4B-Instruct | 61 (MLX 4-bit, GPU) | 2,5 GB | 71 (16 người: 737 tổng) | 7,6 GB |

Engine C++ chạy f40 trên CPU vẫn nhanh hơn Qwen3-0.6B chạy trên GPU của Mac hơn 10 lần.

## Mô hình

- **Kiến trúc Flash:** lai Mamba-3 và MLA (Multi-head Latent Attention), d=384, 8 lớp xen kẽ
  `MAMAMAMA`, thêm đầu MTP (dự đoán token kế tiếp). Lớp Mamba giữ trạng thái cố định; lớp attention chỉ
  lưu một bộ nhớ nén nhỏ. Vì vậy hội thoại dài thêm thì RAM gần như không tăng.
- **Tokenizer riêng cho tiếng Việt** (8.192 từ, `model_vi/`): ít token hơn cho cùng một câu.
- **Huấn luyện trên một MacBook M1 Pro bằng MLX**, optimizer Muon. Tổng cộng khoảng 1,5 giờ:
  1. pretrain 60 phút trên 44,8 triệu token tiếng Việt (truyện, hỏi đáp wiki, sách giáo khoa, web, hội thoại);
  2. anneal 20 phút trên 39 triệu token, 79% là hội thoại kiểu nói;
  3. SFT 15 phút trên 41,9 nghìn hội thoại do deepseek-flash viết theo văn nói: 11,3 nghìn hội thoại nhiều
     lượt về 50 chủ đề, chuyện phiếm, trả lời có tài liệu kèm theo (cho RAG sau này) và câu lệnh. Lời người
     dùng được đổi sang dạng STT. Câu trả lời không đọc to được (markdown, danh sách, emoji) bị loại.
- **Xuất cho CPU** (`scripts/export_flash.py`):
  - ONNX int8 và int4 (int4 lượng tử hoá cả embedding);
  - một đồ thị riêng cho bước sinh 1 token;
  - ghép trước trọng số MLA.

  Runtime (`scripts/dora_runtime.py`) giữ trạng thái giữa các lượt nên mỗi lượt chỉ nạp vài chục token
  mới, và trả lời theo từng câu để TTS đọc ngay.

## Đã thử nhưng không dùng

Tất cả đều đo bằng cùng bộ 24 kịch bản, so với voice2:

| Thử | Kết quả |
|---|---|
| Distilling step-by-step (thêm "suy nghĩ" khi train) | 50% và 42%: không hơn |
| Giảm độ ngẫu nhiên (temperature 0.3 / 0.5) | trung bình ~54–55%, dao động trong khoảng nhiễu |
| Thêm system prompt của Dora | ~48%: không hơn |
| Chỉ nhớ 4 lượt gần nhất | 44–50%: không hơn |
| Qwen3-0.6B tinh chỉnh LoRA (`lora-0.6b`) | 56%, nhưng chậm hơn ~14 lần (11 token/giây trên máy chủ 1 nhân) và tốn RAM gấp ~5 lần |
| Speculative decoding bằng đầu MTP trong bản ONNX (engine C++ có dùng) | +12% tốc độ với int4 trên máy chủ, không lợi với int8, tốn thêm 47 MB: tắt mặc định (`--spec`) |

Code của các thử nghiệm này vẫn còn trong repo:
- LoRA: `trainer/train_qwen_lora_mlx.py`, `scripts/export_qwen.py`, `scripts/qwen_runtime.py`;
- trang web chạy được nhiều model cùng lúc, có menu để chọn.

## Đặt lên máy chủ

- `deploy/dora-web.service`: chạy trang web bằng systemd, tự khởi động lại.
- `deploy/dora-web-native.service`: như trên, cho engine C++.
- `deploy/Caddyfile`: https miễn phí bằng Caddy với tên miền `sslip.io`, không cần mua domain. Có https
  thì mic mới dùng được.
- `web/dora/`: ứng dụng sinh câu tiếng Việt ngẫu nhiên chạy hoàn toàn trong trình duyệt bằng WebGPU
  int4, không cần backend.

## Huấn luyện lại

| Bước | Script |
|---|---|
| Chuẩn bị dữ liệu, trộn dữ liệu pretrain/anneal | `scripts/prepare_vi_data.py` |
| Sinh dữ liệu hội thoại bằng model thầy (API tương thích OpenAI) | `scripts/distill_vi.py` |
| Train bằng MLX (pretrain, anneal, SFT) | `trainer/train_flash_mlx.py` |
| Tích hợp nhiều giáo viên tiếng Việt bằng MOPD on-policy (MLX) | `trainer/train_flash_mopd_mlx.py` |
| Chấm hội thoại nhiều lượt | `scripts/judge_chat_vi.py` |
| Build engine C++ (không cần xuất model) | `engine/build.sh` |
| Xuất ONNX | `scripts/export_flash.py out/<checkpoint>.pth --out out/dora_edge` |

Mỗi script có `--help`. Khóa API của model thầy đặt ngoài repo, nạp qua biến môi trường.

## Giới hạn

Dora giỏi trò chuyện hằng ngày, hỏi han và an ủi. Nhưng 20 triệu tham số thì biết rất ít kiến thức:
model có thể nói sai sự thật, đôi khi hiểu nhầm ý hoặc trả lời chung chung. Phần kiến thức nên lấy từ RAG:
tìm tài liệu rồi để Dora diễn đạt lại.

## Giấy phép

Apache-2.0, như MiniMind gốc (`LICENSE`).
