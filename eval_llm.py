import os
import time
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import *
from trainer.trainer_utils import setup_seed, get_model_params
warnings.filterwarnings('ignore')

PROMPTS = {
    'en': [
        'What are you good at?',
        'Why is the sky blue?',
        'Write a Python function that computes the Fibonacci sequence',
        'Explain the basic process of photosynthesis',
        'If it rains tomorrow, how should I prepare before going out?',
        'Compare the pros and cons of cats and dogs as pets',
        'Explain what machine learning is',
        'Recommend some famous dishes from around the world',
    ],
    'vi': [
        'Bạn giỏi về lĩnh vực gì?',
        'Tại sao bầu trời có màu xanh?',
        'Hãy viết một hàm Python tính dãy Fibonacci',
        'Giải thích quá trình cơ bản của quang hợp',
        'Nếu ngày mai trời mưa, tôi nên chuẩn bị gì khi ra ngoài?',
        'So sánh ưu và nhược điểm của mèo và chó khi nuôi làm thú cưng',
        'Giải thích học máy là gì',
        'Gợi ý một số món ăn nổi tiếng của Việt Nam',
    ],
    'zh': [
        '你有什么特长？',
        '为什么天空是蓝色的',
        '请用Python写一个计算斐波那契数列的函数',
        '解释一下"光合作用"的基本过程',
        '如果明天下雨，我应该如何出门',
        '比较一下猫和狗作为宠物的优缺点',
        '解释什么是机器学习',
        '推荐一些中国的美食',
    ],
}

class MLXFlash:
    """MiniMind-Flash on MLX (model/model_flash_mlx.py) behind the same generate() call as the
    PyTorch models, with a transformers streamer."""

    def __init__(self, path, bits):
        from model.model_flash_mlx import load_flash_mlx
        self.model = load_flash_mlx(path, dtype='float16', bits=bits)

    @property
    def last_stats(self):
        return self.model.last_stats

    def generate(self, inputs, max_new_tokens, streamer=None, eos_token_id=None, temperature=0.85, top_p=0.85,
                 repetition_penalty=1.0, do_sample=True, speculative=True, **kwargs):
        if streamer:
            streamer.put(inputs.cpu())
        put = (lambda t: streamer.put(torch.tensor([t]))) if streamer else None
        ids = self.model.generate(inputs[0].tolist(), max_new_tokens=max_new_tokens, temperature=temperature,
                                  top_p=top_p, eos_token_id=eos_token_id, do_sample=do_sample,
                                  repetition_penalty=repetition_penalty, speculative=speculative, stream=put)
        if streamer:
            streamer.end()
        return torch.tensor([ids])


def init_model(args):
    if args.flash and args.mlx:
        arch = torch.load(args.flash, map_location='cpu').get('arch', 'flash')
        assert arch == 'flash', '--mlx supports MiniMind-Flash checkpoints only'
        from model.model_flash import load_flash
        _, used = load_flash(args.flash).param_counts()
        print(f'MiniMind-Flash: {used / 1e6:.1f}M params at inference on MLX '
              f'({f"int{args.bits}" if args.bits else "fp16"})')
        args.device = 'cpu'  # token ids stay on the CPU; MLX runs on the GPU
        return MLXFlash(args.flash, args.bits), AutoTokenizer.from_pretrained(args.tokenizer)
    if args.flash:  # checkpoint from trainer/train_flash.py (MiniMind-Flash or MiniMind)
        from model.model_flash import load_flash, quantize_int8
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        int8 = bool(args.int8) and torch.device(args.device).type == 'cpu'
        arch = torch.load(args.flash, map_location='cpu').get('arch', 'flash')
        if arch == 'flash':
            total, used = load_flash(args.flash).param_counts()  # counted before int8 packing
            model = load_flash(args.flash, device=args.device, int8=int8)
            name = 'MiniMind-Flash'
        else:
            from bench_speed import load_minimind
            model = load_minimind(args.flash)
            used = sum(p.numel() for p in model.parameters())
            model = quantize_int8(model) if int8 else model.to(args.device)
            name = 'MiniMind'
        if torch.device(args.device).type == 'mps': model = model.half()
        print(f'{name}: {used / 1e6:.1f}M params at inference on {args.device}{" (int8)" if int8 else ""}')
        return model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            use_moe=bool(args.use_moe),
            inference_rope_scaling=args.inference_rope_scaling
        ))
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = os.path.join(args.save_dir, f'{args.weight}_{args.hidden_size}{moe_suffix}.pth')
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)
        if args.lora_weight != 'None':
            apply_lora(model, rank=args.lora_rank)
            load_lora(model, os.path.join(args.save_dir, f'{args.lora_weight}_{args.hidden_size}{moe_suffix}.pth'))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    get_model_params(model, model.config)
    if torch.device(args.device).type == 'cuda': model = model.half()
    return model.eval().to(args.device), tokenizer

def main():
    parser = argparse.ArgumentParser(description="MiniMind model inference and chat")
    parser.add_argument('--load_from', default='model', type=str, help="Load path (model = native torch weights, any other path = transformers format)")
    parser.add_argument('--save_dir', default='out', type=str, help="Directory containing model weights")
    parser.add_argument('--weight', default='full_sft', type=str, help="Weight name prefix (pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo)")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA weight name (None = disabled; e.g. lora_identity, lora_medical)")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank, must match training (default 16)")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0 = no, 1 = yes)")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="Enable RoPE extrapolation (4x; only fixes positional encoding, not long-context ability)")
    parser.add_argument('--max_new_tokens', default=8192, type=int, help="Max new tokens (not the model's real long-text ability)")
    parser.add_argument('--temperature', default=0.85, type=float, help="Sampling temperature (0-1, higher = more random)")
    parser.add_argument('--top_p', default=0.95, type=float, help="Nucleus sampling threshold (0-1)")
    parser.add_argument('--open_thinking', default=0, type=int, help="Enable adaptive thinking (0 = no, 1 = yes)")
    parser.add_argument('--historys', default=0, type=int, help="Number of history messages to keep (even number, 0 = no history)")
    parser.add_argument('--show_speed', default=1, type=int, help="Show decode speed (tokens/s)")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="Device")
    parser.add_argument('--lang', default='en', type=str, choices=list(PROMPTS), help="Language of the auto-test prompts")
    parser.add_argument('--flash', default=None, type=str, help="checkpoint from trainer/train_flash.py, Flash or MiniMind (e.g. out/flash_sft_small.pth, out/minimind_sft_small.pth); overrides --load_from")
    parser.add_argument('--tokenizer', default='model_vi', type=str, help="Tokenizer for --flash checkpoints")
    parser.add_argument('--int8', default=1, type=int, help="--flash on CPU: int8 weights (faster, 4x less RAM)")
    parser.add_argument('--speculative', default=1, type=int, help="--flash: MTP speculative decoding (same output distribution)")
    parser.add_argument('--mlx', default=0, type=int, help="--flash: run MiniMind-Flash with MLX on the Apple GPU (fastest on a Mac)")
    parser.add_argument('--bits', default=4, type=int, choices=[0, 4, 8], help="--mlx: weight quantization (0 = fp16)")
    args = parser.parse_args()
    
    prompts = PROMPTS[args.lang]

    conversation = []
    model, tokenizer = init_model(args)
    input_mode = int(input('[0] Auto test\n[1] Manual input\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('💬: '), '')
    for prompt in prompt_iter:
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0: print(f'💬: {prompt}')
        conversation = conversation[-args.historys:] if args.historys else []
        conversation.append({"role": "user", "content": prompt})
        if 'pretrain' in (args.flash or args.weight):
            inputs = prompt if args.flash else tokenizer.bos_token + prompt
        else:
            inputs = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, open_thinking=bool(args.open_thinking))
        
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

        print('🧠: ', end='')
        st = time.time()
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p, temperature=args.temperature, repetition_penalty=1,
            **({'speculative': bool(args.speculative)} if args.flash else {})
        )
        response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
        acc = getattr(model, 'last_stats', {}).get('draft_acceptance')
        acc = f', MTP draft acceptance {acc:.0%}' if acc is not None else ''
        print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s{acc}\n\n') if args.show_speed else print('\n\n')

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()