"""
Pairwise comparison of two MiniMind-Flash chat checkpoints on Vietnamese, judged by a larger
local model (LLM-as-a-judge, run with mlx-lm). Both models answer the same 40 new prompts
(not in the training data); the judge sees each pair twice with A/B swapped, to cancel its
position bias, and picks the better answer or a tie. Writes a report with all answers.

    python scripts/judge_vi.py out/flash_distill_small.pth out/flash_sft_small.pth
"""

import argparse
import os
import sys

import mlx.core as mx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model.model_flash_mlx import load_flash_mlx  # noqa: E402

PROMPTS = [
    "Chào bạn, hôm nay bạn thế nào?", "Bạn tên là gì?", "Mình đang thấy hơi cô đơn, nói chuyện với mình chút được không?",
    "Mình vừa thi trượt, buồn quá.", "Cuối tuần này nên làm gì cho vui?", "Làm sao để ngủ ngon hơn?",
    "Mình hay bị căng thẳng khi đi làm, có cách nào không?", "Kể cho mình một câu chuyện ngắn vui vẻ đi.",
    "Thủ đô của Việt Nam là thành phố nào?", "Việt Nam có bao nhiêu tỉnh thành?", "Sông nào dài nhất Việt Nam?",
    "Phở là món ăn của vùng nào?", "Tết Nguyên Đán thường có những phong tục gì?", "Vì sao lá cây có màu xanh?",
    "Nước sôi ở bao nhiêu độ C?", "Trái Đất quay quanh Mặt Trời mất bao lâu?", "Mưa được hình thành như thế nào?",
    "Vì sao cần uống đủ nước mỗi ngày?", "Ăn sáng có quan trọng không?", "Làm thế nào để học tiếng Anh hiệu quả?",
    "Cho mình vài mẹo tiết kiệm tiền khi còn là sinh viên.", "Nên nuôi chó hay mèo?",
    "Viết một lời chúc sinh nhật ngắn cho mẹ.", "Viết một đoạn văn ngắn tả mùa thu Hà Nội.",
    "Giải thích trí tuệ nhân tạo là gì cho học sinh lớp 5.", "Internet hoạt động như thế nào?",
    "2 cộng 3 nhân 4 bằng bao nhiêu?", "Một tuần có bao nhiêu giờ?", "Hãy liệt kê 3 lợi ích của việc đọc sách.",
    "Làm sao để nấu cơm ngon bằng nồi cơm điện?", "Mình nên chuẩn bị gì cho buổi phỏng vấn xin việc?",
    "Cách giữ gìn sức khỏe khi trời lạnh?", "Tại sao chúng ta cần bảo vệ môi trường?",
    "Bạn có thể giúp mình đặt tên cho con mèo mới không?", "Mình muốn tập thể dục nhưng lười quá, làm sao đây?",
    "Dịch sang tiếng Việt: Good morning, have a nice day!", "Hãy giải thích ngắn gọn câu tục ngữ 'Uống nước nhớ nguồn'.",
    "Hồ Chí Minh là ai?", "Vịnh Hạ Long nằm ở tỉnh nào?", "Cảm ơn bạn đã nói chuyện với mình nhé!",
]
JUDGE_SYSTEM = ("Bạn là giám khảo công tâm, đánh giá câu trả lời của trợ lý AI tiếng Việt. Tiêu chí, theo thứ tự quan trọng: "
                "đúng sự thật và đúng trọng tâm câu hỏi; tiếng Việt tự nhiên, mạch lạc, không lặp lại; thái độ thân thiện. "
                "Câu trả lời sẽ được đọc thành giọng nói, nên văn nói tự nhiên là ưu điểm, còn ký hiệu markdown, gạch đầu dòng, "
                "đánh số hay emoji là nhược điểm. Độ dài không phải là ưu điểm.")


def answers(path, tok, args):
    model = load_flash_mlx(path, bits=4)
    out = []
    for i, q in enumerate(PROMPTS):
        mx.random.seed(args.seed + i)
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        gen = model.generate(ids, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=0.9,
                             repetition_penalty=args.repetition_penalty, eos_token_id=tok.eos_token_id)
        out.append(tok.decode(gen[len(ids):], skip_special_tokens=True).strip())
    return out


def judge(a_list, b_list, args):
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(args.judge)
    prompts, keys = [], []
    for i, q in enumerate(PROMPTS):
        for swap in (False, True):
            x, y = (b_list[i], a_list[i]) if swap else (a_list[i], b_list[i])
            user = (f"Câu hỏi của người dùng:\n{q}\n\nCâu trả lời A:\n{x}\n\nCâu trả lời B:\n{y}\n\n"
                    "Câu trả lời nào tốt hơn? Chỉ trả lời đúng một chữ: A, B, hoặc H nếu ngang nhau.")
            msgs = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]
            prompts.append(tok.apply_chat_template(msgs, add_generation_prompt=True))
            keys.append((i, swap))
    texts = batch_generate(model, tok, prompts, max_tokens=4, sampler=make_sampler(temp=0.0),
                           completion_batch_size=16).texts
    score = [0.0] * len(PROMPTS)  # points for the first model, out of 2 per prompt
    for (i, swap), t in zip(keys, texts):
        v = t.strip().upper()[:1]
        if v == "H" or v not in "AB":
            score[i] += 0.5
        elif (v == "A") != swap:
            score[i] += 1.0
    return score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_a")
    ap.add_argument("model_b")
    ap.add_argument("--judge", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", default=os.path.join(ROOT, "out", "judge_vi.md"))
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    a, b = answers(args.model_a, tok, args), answers(args.model_b, tok, args)
    score = judge(a, b, args)
    na, nb = os.path.basename(args.model_a), os.path.basename(args.model_b)
    wins = sum(s > 1 for s in score)
    losses = sum(s < 1 for s in score)
    rate = sum(score) / (2 * len(score))
    summary = (f"{na} vs {nb}: {na} wins {wins}, loses {losses}, ties {len(score) - wins - losses} "
               f"of {len(score)} prompts; score {rate:.0%} (50% = equal), judge {args.judge}")
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(f"# {summary}\n\n")
        for q, x, y, s in zip(PROMPTS, a, b, score):
            f.write(f"## {q}\n\n**{na}** ({s:.1f}/2):\n\n{x}\n\n**{nb}** ({2 - s:.1f}/2):\n\n{y}\n\n")
    print(summary)
    print(f"report with all answers: {args.report}")


if __name__ == "__main__":
    main()
