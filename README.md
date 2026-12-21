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

> **Bạn:** chào dora  
> **Dora:** Chào bạn, mình là Dora đây. Hôm nay bạn thế nào?  
> **Bạn:** hôm nay mình hơi mệt  
> **Dora:** Ôi, bạn mệt vậy à? Bạn thấy trong người thế nào rồi? Kể mình nghe chút đi.  
> **Bạn:** công việc nhiều quá làm không xuể  
> **Dora:** Ôi, nghe bạn nói vậy mình thấy thương quá. Làm nhiều quá thì ai cũng kiệt sức thôi. Bạn đang phải chịu chuyện gì mà vất vả thế?  
> **Bạn:** chắc tối nay mình nghỉ ngơi sớm thôi  
> **Dora:** Ừ, bạn nghỉ sớm cho khỏe nhé. Tối nay nhớ uống nước ấm và ngủ đủ giấc nha.  
> **Bạn:** cảm ơn dora nhé chúc ngủ ngon  
> **Dora:** Cảm ơn bạn nhiều nha, mình cũng chúc bạn một giấc ngủ thật ngon. Hẹn gặp lại bạn ngày mai!

Đây là một lần chạy thật, nguyên văn. Lời người dùng viết thường, không dấu câu, giống văn bản từ nhận
dạng giọng nói. Mỗi lần chạy câu trả lời khác đi một chút.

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
| Dung lượng | 16,5 MB (int4), 35 MB (int8) |
| Tốc độ, máy chủ 1 vCPU x86, 2 GB RAM (int8, 1 luồng) | ~160 token/giây, câu đầu ~0,1 s, RAM ~180 MB |
| Tốc độ, MacBook M1 Pro (int4, 4 luồng) | ~550–730 token/giây, RAM ~150 MB |
| Bộ nhớ mỗi hội thoại | ~0,9 MB + ~2,5 KB mỗi token |

**Chất lượng hội thoại.** Bộ đo gồm 24 kịch bản, mỗi kịch bản 4 lượt nói kiểu STT. Giám khảo
deepseek-flash đọc cả hai đoạn hội thoại theo hai thứ tự để triệt tiêu thiên vị vị trí
(`scripts/judge_chat_vi.py`; 50% nghĩa là ngang nhau).

| So sánh | Thắng / thua / hòa | Điểm |
|---|---|---|
| voice2 với minimind-3 (64M, MiniMind chính thức) | 23 / 0 / 1 | **98%** |
| voice2 với voice (bản trước) | 12 / 0 / 12 | 75% |

minimind-3 gần như không nói được tiếng Việt: tokenizer 6.400 từ Trung/Anh chỉ được khoảng 1,1 ký
tự/token, nên câu trả lời thành chữ vô nghĩa.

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
| Speculative decoding bằng đầu MTP | +12% tốc độ với int4 trên máy chủ, không lợi với int8, tốn thêm 47 MB: tắt mặc định (`--spec`) |

Code của các thử nghiệm này vẫn còn trong repo:
- LoRA: `trainer/train_qwen_lora_mlx.py`, `scripts/export_qwen.py`, `scripts/qwen_runtime.py`;
- trang web chạy được nhiều model cùng lúc, có menu để chọn.

## Đặt lên máy chủ

- `deploy/dora-web.service`: chạy trang web bằng systemd, tự khởi động lại.
- `deploy/Caddyfile`: https miễn phí bằng Caddy với tên miền `sslip.io`, không cần mua domain. Có https
  thì mic mới dùng được.

## Huấn luyện lại

| Bước | Script |
|---|---|
| Chuẩn bị dữ liệu, trộn dữ liệu pretrain/anneal | `scripts/prepare_vi_data.py` |
| Sinh dữ liệu hội thoại bằng model thầy (API tương thích OpenAI) | `scripts/distill_vi.py` |
| Train bằng MLX (pretrain, anneal, SFT) | `trainer/train_flash_mlx.py` |
| Chấm hội thoại nhiều lượt | `scripts/judge_chat_vi.py` |
| Xuất ONNX | `scripts/export_flash.py out/<checkpoint>.pth --out out/dora_edge` |

Mỗi script có `--help`. Khóa API của model thầy đặt ngoài repo, nạp qua biến môi trường.

## Giới hạn

Dora giỏi trò chuyện hằng ngày, hỏi han và an ủi. Nhưng 20 triệu tham số thì biết rất ít kiến thức:
model có thể nói sai sự thật, đôi khi hiểu nhầm ý hoặc trả lời chung chung. Phần kiến thức nên lấy từ RAG:
tìm tài liệu rồi để Dora diễn đạt lại.

## Giấy phép

Apache-2.0, như MiniMind gốc (`LICENSE`).
