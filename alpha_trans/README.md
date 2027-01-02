# Alpha-Trans: dịch hội thoại Anh ↔ Việt trong 5,8 MB

Alpha-Trans là model dịch song ngữ Anh ↔ Việt cỡ nhỏ, làm cho **hội thoại nói** (thiết bị hỗ trợ giao tiếp): một file
5,8 MB dịch cả hai chiều, chạy trên CPU một luồng trong vài mili giây mỗi câu, và chạy thẳng trong trình duyệt
bằng engine WebAssembly riêng nặng khoảng 33 KB.

Dùng thử (trang tĩnh, không có backend): https://tubackkhoa.github.io/flash_llm/

## Các bản model

| Bản | Tham số | Kiến trúc | File | Trên trang |
|---|---|---|---|---|
| 10M | 10,0M | encoder 12 lớp + decoder 2 lớp, d 256, FFN 512; 627 nghìn câu đời thường do DeepSeek-flash dịch thay EnViT5 | 10,3 MB int8 | không (đã gỡ) |
| 5M (10M 4 bit) | 10,0M | bản trên, tinh chỉnh thêm 15.000 bước với trọng số 4 bit (nhóm 32, một hệ số mỗi nhóm) | 5,8 MB | **model duy nhất** |

Bản 4 bit được engine đổi sang int8 lúc nạp, nên chạy nhanh bằng bản int8; lợi ích là tải về và lưu trữ chỉ bằng khoảng một nửa.
(Tính trực tiếp trên 4 bit chậm hơn khoảng 60% trong thử nghiệm, vì mỗi nhóm 32 trọng số phải nhân thêm hệ số riêng.)

Các bản dùng chung từ vựng SentencePiece 8k cho hai ngôn ngữ, một bảng embedding cho nguồn, đích và lớp ra, không dropout.
Hướng dịch chọn bằng thẻ đầu câu nguồn (`>>vi<<`, `>>en<<`).

## Kết quả

BLEU trên từ viết thường, bỏ dấu câu (để câu phụ đề, câu kiểu nhận dạng giọng nói và câu viết thường so được với nhau).
Mỗi ô: **en→vi greedy / vi→en beam 4**, đúng cách trang web đang chạy. Model của mình đo bằng engine int8.

| Model | Tham số | Thoại phim (3.000 câu) | Câu lệnh nói, MASSIVE (2.393) | Thoại XNLI (1.302) | ms mỗi câu: greedy / beam 4 |
|---|---|---|---|---|---|
| **Alpha-Trans 5M** (10M 4 bit, 5,8 MB, trên trang) | 10,0M, 2 chiều | 24,95 / 27,56 | 36,16 / 34,42 | 44,61 / 34,56 | 1,8 / 4,4 |
| Alpha-Trans 10M (int8, 10,3 MB) | 10,0M, 2 chiều | 25,15 / 27,59 | 37,07 / 34,19 | 45,59 / 34,54 | 1,7 / 4,2 |
| Alpha-Trans 10M không DeepSeek | 10,0M, 2 chiều | 25,21 / 27,38 | 37,07 / 34,25 | 45,47 / 35,15 | 1,7 / 4,2 |
| Alpha-Trans 8,9M | 8,9M, 2 chiều | 24,89 / 26,77 | 35,51 / 33,48 | 44,32 / 34,07 | 1,5 / 4,3 |
| OPUS-MT | khoảng 72M mỗi chiều | 28,47 / 33,38 (đã thấy bộ test) | 31,70 / 30,74 | 41,06 / 34,96 | 40,5 / 49,2 |
| HPLT-v2 | 77M mỗi chiều | 21,49 / 25,79 | 38,62 / 37,27 | 50,26 / 36,38 | 46,7 / 48,7 |
| EnViT5 (giáo viên) | 275M, 2 chiều | 28,83 / 33,41 | 38,87 / 38,15 | 45,02 / 39,26 | chạy GPU |

Tốc độ đo trên MacBook M1 Pro, một luồng, từng câu một, trên bộ MASSIVE: Alpha-Trans bằng engine riêng, OPUS-MT và
HPLT-v2 bằng CTranslate2 int8.

Đọc bảng:

- Bản 5,8 MB nhỏ hơn OPUS-MT và HPLT-v2 khoảng 15 lần về số tham số (tính cả hai chiều) và nhanh hơn trên 20 lần.
- Trên câu lệnh nói nó hơn OPUS-MT 4,5 / 3,7 điểm, kém HPLT-v2 2,5 / 2,9 điểm. Trên XNLI hơn OPUS-MT 3,6 điểm chiều
  Anh→Việt, gần bằng ở chiều kia.
- Điểm của OPUS-MT trên thoại phim không so được: 84% câu của bộ test nằm trong dữ liệu OpenSubtitles mà nó đã học.
- Bản 4 bit kém bản int8 chủ yếu ở chiều Anh→Việt trên hai bộ hội thoại (khoảng 1 điểm), với file nhỏ bằng khoảng một nửa.
- Nén xuống 3 bit (4,3 MB) hoặc encoder 3 bit (4,8 MB) mất thêm tới 2–3 điểm mỗi ô nên không dùng.
- Cắt hàng embedding của token hiếm (không train lại) cũng không đáng: còn 7.000 token chỉ bớt 0,14 MB mà mất 0,4–0,8 điểm
  mỗi ô; còn 6.000 token bớt 0,29 MB, mất tới 3 điểm.
- Bản có DeepSeek-flash và bản không có gần như ngang nhau. Giám khảo SEA-LION 9B chấm mù cũng cho hoà về độ tự nhiên
  (364 cặp so với 370).

**Sửa lỗi đo:** 554/2.393 câu tiếng Việt của MASSIVE viết dấu rời (Unicode NFD), trong khi tokenizer phía Python không
ghép lại. Các số MASSIVE trong bảng trên đã chấm lại sau khi ghép (NFC); số cũ thấp hơn tới 7 điểm, cho mọi model.
Dữ liệu train và tokenizer trên trang web không bị ảnh hưởng. Cột MASSIVE trong hai bảng dưới đây vẫn là số cũ, chỉ
nên so trong cùng bảng.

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

- `engine/alpha_trans.c`: engine một file C, không thư viện ngoài; trọng số int8, SIMD cho cả tích số nguyên lẫn phép
  tính số thực (WebAssembly SIMD, NEON và dot-product khi chạy native), greedy và beam search nằm trong engine. `engine/build.sh` dựng bản WASM và native.
- `export_engine.py`: xuất checkpoint thành `model.atm` + `vocab.json`; `export_engine.py check` so engine với PyTorch.
- `web.py`: trang dịch (gõ hoặc nói, đọc bản dịch bằng Flash-TTS). `build_web.py` dựng bản tĩnh, `deploy_pages.sh` đẩy
  lên nhánh `gh-pages`. Mặc định trang dùng beam 4 (thêm khoảng 1 điểm, chậm gấp đôi), trừ câu chỉ vài từ
  (tối đa 2 từ tiếng Anh, 3 tiếng tiếng Việt) dùng greedy. Mỗi bản dựng có mã riêng trong `version.json`; trang đang mở
  hoặc còn trong cache tự tải lại khi có bản mới.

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
