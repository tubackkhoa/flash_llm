# Alpha-Trans: dịch hội thoại Anh ↔ Việt trong 10 MB

Alpha-Trans là model dịch song ngữ Anh ↔ Việt cỡ nhỏ, làm cho **hội thoại nói** (thiết bị hỗ trợ giao tiếp): một file
khoảng 10 MB dịch cả hai chiều, chạy trên CPU một luồng trong vài mili giây mỗi câu, và chạy thẳng trong trình duyệt
bằng engine WebAssembly riêng nặng 30 KB.

Dùng thử (trang tĩnh, không có backend): https://tubackkhoa.github.io/flash_llm/

## Các bản model

| Bản | Tham số | Kiến trúc | File int8 | Trên trang |
|---|---|---|---|---|
| 10M | 10,0M | encoder 12 lớp + decoder 2 lớp, d 256, FFN 512 | 10,3 MB | mặc định |
| 8,9M | 8,9M | encoder 6 lớp + decoder 2 lớp, d 256, FFN 1024 | 9,1 MB | tuỳ chọn |
| 10M + DeepSeek | 10,0M | như bản 10M; 627 nghìn câu đời thường lấy bản dịch của DeepSeek-flash thay cho EnViT5 | 10,3 MB | tuỳ chọn, để so độ tự nhiên |

Cả ba dùng chung từ vựng SentencePiece 8k cho hai ngôn ngữ, một bảng embedding cho nguồn, đích và lớp ra, không dropout.
Hướng dịch chọn bằng thẻ đầu câu nguồn (`>>vi<<`, `>>en<<`).

## Kết quả

BLEU trên từ viết thường, bỏ dấu câu (để câu phụ đề, câu kiểu nhận dạng giọng nói và câu viết thường so được với nhau).
Mỗi ô: **en→vi greedy / vi→en beam 4**, đúng cách trang web đang chạy. Model của mình đo bằng engine int8.

| Model | Tham số | Thoại phim (3.000 câu) | Câu lệnh nói, MASSIVE (2.393) | Thoại XNLI (1.302) | ms mỗi câu: greedy / beam 4 |
|---|---|---|---|---|---|
| **Alpha-Trans 10M** | 10,0M, 2 chiều | 25,21 / 27,38 | 29,67 / 30,98 | 45,47 / 35,15 | 3,0 / 6,9 |
| Alpha-Trans 8,9M | 8,9M, 2 chiều | 24,89 / 26,77 | 28,43 / 30,54 | 44,32 / 34,07 | 2,6 / 6,8 |
| Alpha-Trans 10M + DeepSeek | 10,0M, 2 chiều | 25,20 / 27,57 | 29,99 / 31,13 | 45,70 / 34,66 | 3,0 / 7,0 |
| OPUS-MT | khoảng 72M mỗi chiều | 28,47 / 33,38 (đã thấy bộ test) | 25,33 / 30,23 | 41,06 / 34,96 | 40,5 / 49,2 |
| HPLT-v2 | 77M mỗi chiều | 21,49 / 25,79 | 31,21 / 36,94 | 50,26 / 36,38 | 46,7 / 48,7 |
| EnViT5 (giáo viên) | 275M, 2 chiều | 28,83 / 33,41 | 30,99 / 37,83 | 45,02 / 39,26 | chạy GPU |

Tốc độ đo trên MacBook M1 Pro, một luồng, từng câu một, trên bộ MASSIVE: Alpha-Trans bằng engine riêng, OPUS-MT và
HPLT-v2 bằng CTranslate2 int8.

Đọc bảng:

- Alpha-Trans 10M nhỏ hơn OPUS-MT và HPLT-v2 khoảng 14–15 lần (tính cả hai chiều) và nhanh hơn khoảng 13–16 lần.
- Trên thoại phim nó hơn HPLT-v2 3,7 / 1,6 điểm. Điểm của OPUS-MT ở cột này không so được: 84% câu của bộ test nằm
  trong dữ liệu OpenSubtitles mà OPUS-MT đã học.
- Trên câu lệnh nói nó hơn OPUS-MT 4,3 / 0,8 điểm, kém HPLT-v2 1,5 / 6,0 điểm.
- Chiều Việt→Anh là chỗ còn kém giáo viên nhiều nhất (4–7 điểm).
- Bản có DeepSeek-flash và bản không có gần như ngang nhau (chênh từ -0,5 đến +0,3 điểm tuỳ ô). BLEU không đo độ tự
  nhiên, nên cả hai được để trên trang cho người dùng tự so.
- Bản 10M hơn bản 8,9M 0,3–1,2 điểm; bản 8,9M mới train 60.000 bước, bản 10M train 120.000 bước.

### Các cách train bản 10M đã thử

| Dữ liệu đời thường | Số bước | Thoại phim | MASSIVE | XNLI |
|---|---|---|---|---|
| không có (chỉ thoại phim) | 45.000 | 25,21 / 27,41 | 27,21 / 28,95 | 44,33 / 33,19 |
| 3,2 triệu câu, EnViT5 dịch | 60.000 | 25,22 / 27,75 | 28,84 / 31,22 | 45,09 / 34,70 |
| như trên, cộng thêm 600 nghìn câu DeepSeek (trộn hai giáo viên, trọng số gấp đôi) | 60.000 | 25,11 / 27,00 | 29,22 / 31,37 | 45,26 / 34,80 |
| 3,2 triệu câu, EnViT5 dịch (**bản 10M trên trang**) | 120.000 | 25,21 / 27,38 | 29,67 / 30,98 | 45,47 / 35,15 |
| cùng 3,2 triệu câu, 627 nghìn câu trong đó do DeepSeek dịch thay EnViT5 (**bản 10M + DeepSeek**) | 120.000 | 25,20 / 27,57 | 29,99 / 31,13 | 45,70 / 34,66 |

Train dài gấp đôi chủ yếu giúp văn bản chung (PhoMT tăng khoảng 1 điểm mỗi chiều), còn trên hội thoại chỉ nhích nhẹ.

### Bản 8,9M trước và sau khi thêm dữ liệu đời thường

| Bản | Dữ liệu chưng cất | Thoại phim | MASSIVE | XNLI |
|---|---|---|---|---|
| 8,9M | chỉ thoại phim | 24,83 / 26,98 | 26,93 / 27,80 | 43,88 / 32,58 |
| 8,9M | thêm 3,2 triệu câu đời thường | 24,89 / 26,77 | 28,43 / 30,54 | 44,32 / 34,07 |

### Các bộ test

- **Thoại phim**: 3.000 câu phụ đề phim giữ riêng, không có trong dữ liệu train của Alpha-Trans.
- **MASSIVE 1.1** (Amazon): phần test, câu nói với trợ lý giọng nói và bản dịch tiếng Việt của người; bỏ các câu có
  tên riêng đổi theo địa phương. Chữ thường, không dấu câu, giống đầu ra nhận dạng giọng nói.
- **XNLI**: câu thuộc thể loại điện thoại và trò chuyện trực tiếp trong phần test, có bản dịch tiếng Việt của người.

Không bộ nào có trong dữ liệu train của Alpha-Trans (đã kiểm tra trùng lặp: 77/2.393 câu MASSIVE và 17/1.302 câu XNLI
trùng phía tiếng Anh với câu nguồn, đều là câu ngắn thông dụng). Với model công khai thì không kiểm tra được ngoài
trường hợp OPUS-MT nêu trên. Tatoeba không dùng làm test vì 99% câu của nó nằm trong dữ liệu train.

## Dữ liệu và cách train

1. `prep_mt.py`, `conv_prep.py`: gom cặp câu (PhoMT, OpenSubtitles, Tatoeba, TED, QED, CCMatrix), giữ riêng valid/test,
   đánh dấu phần hội thoại, train từ vựng 8k.
2. `kd_gen.py`: giáo viên EnViT5 dịch 2,65 triệu câu tiếng Anh và 2,72 triệu câu tiếng Việt của phần hội thoại.
3. `more_dialogue.py`: thêm câu đời thường ngoài phim: 2,5 triệu câu tiếng Anh (SODA, Schema-Guided Dialogue) và
   721 nghìn câu tiếng Việt (dữ liệu trò chuyện của dự án), cũng do EnViT5 dịch. Mỗi cặp dùng hai chiều: câu nguồn →
   bản dịch của giáo viên, và bản dịch → câu nguồn (đích là câu thật).
4. `kd_llm.py`: tuỳ chọn, một LLM qua API làm giáo viên cho một phần (gom 25 câu mỗi request, luân phiên nhiều nhà
   cung cấp, chạy tiếp được khi đứt). Với `EXCLUDE=...`, `build_student_data.py` bỏ các câu đó khỏi phần EnViT5 để mỗi
   câu chỉ có một giáo viên.
5. `build_student_data.py`, `train_student.py`: ghép các phần và train học trò; 25% câu nguồn được đưa về dạng nhận
   dạng giọng nói (chữ thường, không dấu câu). 120.000 bước, khoảng 2 giờ trên một GPU 24 GB.

## Engine và trang web

- `engine/alpha_trans.c`: engine một file C, không thư viện ngoài; trọng số int8, tích vô hướng số nguyên (SIMD của
  WebAssembly, NEON khi chạy native), greedy và beam search nằm trong engine. `engine/build.sh` dựng bản WASM và native.
- `export_engine.py`: xuất checkpoint thành `model.atm` + `vocab.json`; `export_engine.py check` so engine với PyTorch.
- `web.py`: trang dịch (gõ hoặc nói, đọc bản dịch bằng Flash-TTS). `build_web.py` dựng bản tĩnh, `deploy_pages.sh` đẩy
  lên nhánh `gh-pages`. Mặc định trang dùng greedy cho Anh→Việt và beam 4 cho Việt→Anh.

## Đo lại

```sh
# model của mình, trên máy có engine native (engine/build.sh)
python alpha_trans/bench_engine.py MODEL_DIR TOK_DIR film=EN,VI massive=EN,VI xnli=EN,VI
# model công khai và giáo viên, trên máy train
python alpha_trans/bench_public.py film=EN,VI massive=EN,VI xnli=EN,VI
# tốc độ từng câu của model công khai so với engine
python alpha_trans/bench_massive.py MASSIVE_DATA_DIR marian NAME CT2_EN_VI CT2_VI_EN
```

## Giấy phép dữ liệu

Model được train trên PhoMT (chỉ cho nghiên cứu, không phân phối lại) cùng các nguồn mở khác, nên các file model ở đây
chỉ nên dùng cho nghiên cứu và thử nghiệm.
