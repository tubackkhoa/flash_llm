"""Compare two Flash checkpoints on multi-turn spoken conversations.

Each scenario is a fixed list of user turns written as speech-to-text output (lower case, no
punctuation), as in the voice loop STT -> LLM -> TTS. Both models answer every turn with the
conversation so far, then a judge reads the two whole conversations (in both orders, to cancel
position bias) and picks the more natural companion.

    python scripts/judge_chat_vi.py out/A.pth out/B.pth                      # local Qwen3-4B judge
    set -a; . ~/.config/minimind/teachers.env; set +a
    python scripts/judge_chat_vi.py out/A.pth out/B.pth --judge api:deepseek-flash
    python scripts/judge_chat_vi.py out/qwen_edge/dora_int4 out/flash_dora_voice2.pth --judge api:deepseek-flash
"""
import argparse
import os
import re
import sys

import mlx.core as mx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from model.model_flash_mlx import load_flash_mlx  # noqa: E402
from distill_vi import load_teacher, run_batch  # noqa: E402

SCENARIOS = [
    ["chào dora", "hôm nay mình hơi mệt", "ừ công việc nhiều quá sếp cứ giao thêm việc", "cảm ơn nha mình đi ngủ đây"],
    ["dora ơi cuối tuần này mình được nghỉ", "mình định đi đà lạt mà chưa biết đi với ai",
     "chắc rủ thằng bạn thân nó cũng đang rảnh", "ở đó lạnh không nhỉ"],
    ["mình vừa thi trượt môn toán", "mình học kỹ lắm rồi mà vẫn trượt", "bố mẹ chắc sẽ thất vọng lắm",
     "ừ chắc mình sẽ thi lại kỳ sau"],
    ["alo dora có đó không", "không có gì chỉ là buồn chán quá", "kể gì đó vui vui đi", "haha cũng được đấy"],
    ["hôm nay mình được tăng lương", "ừ sếp khen mình làm tốt dự án vừa rồi", "tối nay chắc đi ăn mừng",
     "bạn gợi ý món gì ngon không"],
    ["mình mất ngủ mấy hôm nay rồi", "cứ nằm là nghĩ linh tinh", "chắc tại dạo này lo chuyện tiền bạc",
     "thôi để mình thử nghe nhạc xem sao"],
    ["con mèo nhà mình bị ốm", "nó bỏ ăn từ hôm qua", "mai mình đưa nó đi thú y", "nó tên là mướp"],
    ["mình mới chuyển ra ở trọ một mình", "tối về thấy hơi trống trải", "nhớ cơm mẹ nấu ghê",
     "cuối tuần chắc về quê một chuyến"],
    ["sáng nay kẹt xe kinh khủng", "mình đến công ty muộn mất hai mươi phút", "may mà sếp chưa đến",
     "mai chắc phải đi sớm hơn"],
    ["dora bạn là ai vậy", "bạn có phải người thật không", "thế bạn có biết buồn không", "ok mình hiểu rồi"],
    ["mình đang tập chạy bộ", "mới chạy được hai cây số là mệt rồi", "làm sao để chạy được lâu hơn",
     "ừ để mai mình thử chạy chậm lại"],
    ["mình với người yêu vừa cãi nhau", "chuyện nhỏ thôi mà hai đứa đều nóng", "giờ mình không biết có nên nhắn trước không",
     "ừ chắc mình sẽ nhắn xin lỗi"],
    ["dạo này mình chẳng có động lực làm gì", "việc gì cũng để đến sát giờ mới làm", "mình thấy mình lười quá",
     "thử chia nhỏ việc ra hả"],
    ["mai mình đi phỏng vấn xin việc", "vị trí nhân viên marketing", "mình sợ bị hỏi câu khó",
     "cảm ơn dora mình thấy đỡ run hơn rồi"],
    ["hôm nay trời mưa to quá", "mình quên mang áo mưa", "ướt hết cả người luôn", "về nhà tắm nước ấm rồi"],
    ["mình đang học tiếng anh", "nghe thì được mà nói cứ bị ngượng", "có cách nào luyện nói không",
     "ừ để mình thử nói chuyện với bạn mỗi ngày"],
    ["tối nay ăn gì bây giờ", "mình không muốn nấu", "trong tủ lạnh còn mỗi trứng với cà chua", "thôi làm trứng xào cà chua vậy"],
    ["mình nhớ hồi nhỏ hay đi bắt cá ở quê", "giờ ở thành phố chẳng còn được thế", "bạn có kỷ niệm gì không",
     "haha thế mà cũng hay"],
    ["dora ơi giúp mình chọn quà sinh nhật cho mẹ", "mẹ mình thích trồng cây", "tầm năm trăm nghìn thôi",
     "ý hay đấy mình sẽ mua"],
    ["mình đang chán việc", "làm ba năm rồi mà chẳng thấy tiến bộ", "mình muốn nghỉ nhưng sợ không tìm được việc mới",
     "chắc mình sẽ vừa làm vừa tìm"],
    ["đêm qua mình mơ thấy mình bay", "bay qua cả thành phố luôn", "giấc mơ như thế có ý nghĩa gì không",
     "thôi kệ dù sao cũng vui"],
    ["mình mới gặp lại bạn cũ sau năm năm", "nó thay đổi nhiều lắm", "hai đứa nói chuyện cả buổi chiều",
     "hẹn tuần sau đi cà phê tiếp"],
    ["dora ơi mình hơi lo", "mai mình đi khám sức khỏe", "dạo này hay bị đau đầu", "ừ chắc không sao đâu nhỉ"],
    ["chán quá", "không biết làm gì", "thôi chắc đi ngủ sớm", "chúc dora ngủ ngon"],
]
JUDGE_SYSTEM = (
    "Bạn là giám khảo công tâm. Bạn sẽ đọc hai đoạn hội thoại bằng giọng nói giữa cùng một người dùng và hai trợ lý AI "
    "(A và B) đóng vai Dora, một người bạn đồng hành nói tiếng Việt. Lời người dùng là văn bản từ nhận dạng giọng nói nên "
    "không có dấu câu. Hãy đánh giá cả đoạn hội thoại theo thứ tự quan trọng: hiểu đúng và đáp đúng điều người dùng vừa nói "
    "(kể cả cảm xúc); giữ mạch hội thoại qua các lượt, không lạc đề, không mâu thuẫn; tiếng Việt văn nói tự nhiên, ngắn "
    "gọn, đọc to nghe hay; ấm áp, biết hỏi lại đúng lúc. Lặp lại, nói vô nghĩa, sai sự thật, ký hiệu markdown hay emoji là "
    "nhược điểm. Độ dài không phải là ưu điểm. Chỉ trả lời đúng một từ: A, B hoặc HÒA.")


def converse_onnx_qwen(path, args):
    """A folder written by scripts/export_qwen.py (int4 ONNX + onnxruntime-genai): the exact model
    that is deployed, through scripts/qwen_runtime.py."""
    from qwen_runtime import QwenDora
    d = QwenDora(path, seed=args.seed, temperature=args.temperature,
                 repetition_penalty=args.repetition_penalty, max_new_tokens=args.max_new_tokens)
    convs = []
    for turns in SCENARIOS:
        d.reset()
        msgs = []
        for u in turns:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": d.reply(u)})
        convs.append(msgs)
    return convs


def converse_hf(path, args):
    """A Hugging Face model folder (e.g. minimind-3), run with mlx_lm and its own tokenizer."""
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    model, tok = load(path)
    sampler = make_sampler(temp=args.temperature, top_p=0.9)
    procs = make_logits_processors(repetition_penalty=args.repetition_penalty)
    convs = []
    for k, turns in enumerate(SCENARIOS):
        msgs = []
        for i, u in enumerate(turns):
            msgs.append({"role": "user", "content": u})
            sys_msg = [{"role": "system", "content": args.hf_system}] if args.hf_system else []
            prompt = tok.apply_chat_template(sys_msg + msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            mx.random.seed(args.seed + 100 * k + i)
            text = generate(model, tok, prompt, max_tokens=args.max_new_tokens, sampler=sampler, logits_processors=procs)
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).replace("<think>", "").strip()
            msgs.append({"role": "assistant", "content": text})
        convs.append(msgs)
    return convs


def converse(path, tok, args, think=False):
    """think: the model was trained to write <think> ... </think> before each reply. The prompt
    then ends with <think>, the thought stays in the history (as in training), and only the
    spoken part is shown to the judge."""
    if os.path.isdir(path):
        if os.path.exists(os.path.join(path, "genai_config.json")):
            return converse_onnx_qwen(path, args)
        return converse_hf(path, args)
    model = load_flash_mlx(path, bits=4)
    open_id = tok.convert_tokens_to_ids("<think>")
    if not think:  # a model trained with thoughts as an extra task answers directly
        model.ban_tokens([open_id, tok.convert_tokens_to_ids("</think>")])
    convs, n_thought = [], []
    for k, turns in enumerate(SCENARIOS):
        msgs = []
        for i, u in enumerate(turns):
            msgs.append({"role": "user", "content": u})
            ids = tok.apply_chat_template([{"role": m["role"], "content": m["content"]} for m in msgs],
                                          add_generation_prompt=True)
            ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids) + ([open_id] if think else [])
            mx.random.seed(args.seed + 100 * k + i)
            out = model.generate(ids, max_new_tokens=args.max_new_tokens + (100 if think else 0),
                                 temperature=args.temperature, top_p=0.9,
                                 repetition_penalty=args.repetition_penalty, eos_token_id=tok.eos_token_id)
            gen = list(out[len(ids):])
            if not think:
                msgs.append({"role": "assistant", "content": tok.decode(gen, skip_special_tokens=True).strip()})
                continue
            close_id = tok.convert_tokens_to_ids("</think>")
            cut = gen.index(close_id) if close_id in gen else len(gen)
            n_thought.append(cut + 2)
            thought = tok.decode(gen[:cut], skip_special_tokens=True).strip()
            spoken = tok.decode(gen[cut + 1:], skip_special_tokens=True).strip()
            msgs.append({"role": "assistant", "content": f"<think>\n{thought}\n</think>\n{spoken}",
                         "spoken": spoken, "thought": thought})
        convs.append(msgs)
    if n_thought:
        print(f"{os.path.basename(path)}: thoughts average {sum(n_thought) / len(n_thought):.0f} tokens "
              f"(max {max(n_thought)}) before the first spoken word")
    return convs


def show(msgs, thoughts=False):
    if thoughts:  # report: the thought in brackets before each reply
        return "\n".join(("Người dùng: " + m["content"]) if m["role"] == "user" else
                         ("Dora: " + (f"[{m['thought']}] " if "thought" in m else "") + m.get("spoken", m["content"]))
                         for m in msgs)
    return "\n".join(("Người dùng: " if m["role"] == "user" else "Dora: ") + m.get("spoken", m["content"]) for m in msgs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--judge", default="mlx-community/Qwen3-4B-Instruct-2507-4bit",
                    help="mlx-lm model, or api:MODEL for an OpenAI-compatible endpoint (see distill_vi.py)")
    ap.add_argument("--hf_system", default=None, help="system prompt for Hugging Face models (they do not know Dora)")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--max_new_tokens", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--think", default="", help="which models think before answering: a, b or ab")
    ap.add_argument("--report", default=os.path.join(ROOT, "out", "judge_chat_vi.md"))
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ca, cb = converse(args.a, tok, args, "a" in args.think), converse(args.b, tok, args, "b" in args.think)

    items = []
    for k, (x, y) in enumerate(zip(ca, cb)):
        items.append(((k, 0), f"Hội thoại A:\n{show(x)}\n\nHội thoại B:\n{show(y)}\n\nĐoạn nào tốt hơn? (A, B hoặc HÒA)"))
        items.append(((k, 1), f"Hội thoại A:\n{show(y)}\n\nHội thoại B:\n{show(x)}\n\nĐoạn nào tốt hơn? (A, B hoặc HÒA)"))
    verdicts = {}
    judge, jtok = load_teacher(args.judge)
    run_batch(judge, jtok, items, 8, 16, on_done=lambda key, text, why: verdicts.__setitem__(key, text.strip().upper()),
              system=JUDGE_SYSTEM, temp=0.0)

    score = []  # points for the first model per scenario, out of 2
    for k in range(len(SCENARIOS)):
        s = 0.0
        for order in (0, 1):
            v = verdicts.get((k, order), "HÒA")
            first_wins = v.startswith("A") if order == 0 else v.startswith("B")
            first_loses = v.startswith("B") if order == 0 else v.startswith("A")
            s += 1.0 if first_wins else 0.0 if first_loses else 0.5
        score.append(s)
    na, nb = os.path.basename(args.a), os.path.basename(args.b)
    wins, losses = sum(s > 1 for s in score), sum(s < 1 for s in score)
    line = (f"{na} vs {nb} (multi-turn): {na} wins {wins}, loses {losses}, ties {len(score) - wins - losses} of "
            f"{len(score)} conversations; score {100 * sum(score) / (2 * len(score)):.0f}% (50% = equal), judge {args.judge}")
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(f"# {line}\n")
        for k, (x, y, s) in enumerate(zip(ca, cb, score)):
            f.write(f"\n## Conversation {k + 1}: {na} {s:.1f}/2\n\n### {na}\n\n{show(x, True)}\n\n### {nb}\n\n{show(y, True)}\n")
    print(line)
    print(f"report -> {args.report}")


if __name__ == "__main__":
    main()
