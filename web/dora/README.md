# Dora WebGPU · ứng dụng sinh câu tiếng Việt

Ứng dụng tĩnh dùng Dora voice2 int4 ngay trong trình duyệt:

- không có backend suy luận;
- chỉ dùng `model_int4.onnx` và `model_int4_decode.onnx` trên WebGPU;
- không có fallback sang model int8/WASM;
- chọn ngẫu nhiên chủ đề và ngữ cảnh hội thoại tiếng Việt, sau đó lấy câu trả lời nói tự nhiên
  đầu tiên của Dora;
- lưu model int4 vào Cache Storage sau lần tải đầu tiên.

WebGPU yêu cầu Chrome/Edge mới trên desktop hoặc Android và trang phải chạy bằng `https://` hoặc
`localhost`. `onnxruntime-web/webgpu` vẫn dùng runtime WebAssembly của ONNX Runtime để điều phối
WebGPU, nhưng ứng dụng này không nạp model int8 và không chạy suy luận bằng WebAssembly.

## Chạy ngay trong repo

```bash
python3 -m http.server 8765
```

Mở <http://localhost:8765/web/dora/>.

Ứng dụng tự dùng `out/dora_edge/`. Có thể chỉ định thư mục model khác bằng query:

```text
http://localhost:8765/web/dora/?assets=/duong-dan/dora_edge/
```

## Đóng gói thành thư mục tĩnh

```bash
mkdir -p dist/dora-web
cp web/dora/index.html web/dora/app.js web/dora/worker.js dist/dora-web/
cp out/dora_edge/config.json out/dora_edge/tokenizer.json \
   out/dora_edge/model_int4.onnx out/dora_edge/model_int4_decode.onnx dist/dora-web/
python3 -m http.server 8765 --directory dist/dora-web
```

Mở <http://localhost:8765/>. Có thể đưa toàn bộ `dist/dora-web/` lên bất kỳ static host nào có
HTTPS; không cần server ứng dụng.

Thư viện JavaScript đang được ghim phiên bản từ jsDelivr:

- `onnxruntime-web@1.31.1` (`webgpu` build);
- `@huggingface/tokenizers@0.3.0`.

Âm thanh đọc to dùng `speechSynthesis` của trình duyệt. Nội dung hội thoại và quá trình sinh token
không rời khỏi tab hiện tại.
