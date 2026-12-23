# Note: It is not recommended to re-train the tokenizer. MiniMind already includes one. This script is for learning and reference only. Training models with different tokenizers will lead to inconsistent outputs and reduce model reusability in the community.
import os
import json
import sys
import argparse
from tokenizers import decoders, models, normalizers, pre_tokenizers, trainers, Tokenizer

DATA_PATH = '../dataset/sft_t2t_mini.jsonl'
TOKENIZER_DIR = '../model_learn_tokenizer/'
VOCAB_SIZE = 6400
SPECIAL_TOKENS_NUM = 36
MAX_LINES = 0  # 0 reads all lines; set to a positive number to use only the first N lines for a quick test.

def get_texts(data_path, max_lines=MAX_LINES):
    """Yield training text line by line, supporting both main data formats.

    pretrain_t2t(_mini).jsonl contains {"text": ...},
    sft_t2t(_mini).jsonl contains {"conversations": [{"role":..., "content":...}, ...]}.
    The previous implementation parsed only conversations, so pointing DATA_PATH at a
    pretraining corpus yielded no text and trained BPE only on initial_alphabet,
    producing a vocabulary with no merges and no error.
    """
    used = 0
    with open(data_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if max_lines and used >= max_lines:
                break
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if 'text' in data:
                text = str(data['text'])
            else:
                contents = [item.get('content') for item in data.get('conversations', []) if item.get('content')]
                text = "\n".join(contents) if contents else ''
            if text.strip():
                used += 1
                yield text
    if used == 0:
        raise ValueError(
            f'{data_path}: no usable text found; each line must contain {{"text": ...}} or '
            f'{{"conversations": [{{"role":..., "content":...}}, ...]}}.'
            f'Continuing would only produce an empty vocabulary.'
        )

def train_tokenizer(data_path, tokenizer_dir, vocab_size, special_tokens_num=SPECIAL_TOKENS_NUM,
                    texts=None, normalize_nfc=False, chat_template=None):
    tokenizer = Tokenizer(models.BPE())
    if normalize_nfc:  # Vietnamese diacritics: one code point instead of base + combining marks
        tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    special_tokens_list = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", 
        "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", 
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", 
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"
    ]
    
    additional_tokens_list = [
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>"
    ]
    num_buffer = special_tokens_num - len(special_tokens_list + additional_tokens_list)
    buffer_tokens = [f"<|buffer{i}|>" for i in range(1, num_buffer + 1)]  # Reserve a number of token slots.
    all_special_tokens = special_tokens_list + additional_tokens_list + buffer_tokens
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=all_special_tokens
    )
    texts = texts if texts is not None else get_texts(data_path)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special_tokens_list)

    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))
    tokenizer.model.save(tokenizer_dir)
    tokenizer_json_path = os.path.join(tokenizer_dir, "tokenizer.json")
    with open(tokenizer_json_path, 'r', encoding='utf-8') as f:
        tokenizer_data = json.load(f)
    for token_info in tokenizer_data.get('added_tokens', []):
        if token_info['content'] not in special_tokens_list:
            token_info['special'] = False
    with open(tokenizer_json_path, 'w', encoding='utf-8') as f:
        json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)
    
    added_tokens_decoder = {}
    for i, token in enumerate(all_special_tokens):
        idx = tokenizer.token_to_id(token)
        added_tokens_decoder[str(idx)] = {
            "content": token,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True if token in special_tokens_list else False
        }

    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens_decoder,
        "additional_special_tokens": [t for t in special_tokens_list if t not in ["<|endoftext|>"]],
        "bos_token": "<|im_start|>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "legacy": True,
        "model_max_length": 131072,
        "pad_token": "<|endoftext|>",
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "unk_token": "<|endoftext|>",
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
        "chat_template": "{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if message.content is string %}\n        {%- set content = message.content %}\n    {%- else %}\n        {%- set content = '' %}\n    {%- endif %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in content %}\n                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if true %}\n            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if open_thinking is defined and open_thinking is true %}\n        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}",
        "tokenizer_class": "PreTrainedTokenizerFast"
    }
    if chat_template is not None:
        config["chat_template"] = chat_template

    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print("Tokenizer training completed.")

def eval_tokenizer(tokenizer_dir):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    messages = [
        {"role": "system", "content": "You are an excellent chatbot who always gives me correct responses!"},
        {"role": "user", "content": 'Where are you from?'},
        {"role": "assistant", "content": 'I am from the Moon'},
        {"role": "user", "content": 'Where are you really from?'},
        {"role": "assistant", "content": 'I am from Earth'}
    ]
    new_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False
    )
    print('-'*100)
    print(new_prompt)
    print('-'*100)
    print('Tokenizer vocabulary size:', len(tokenizer))
    model_inputs = tokenizer(new_prompt)
    print('Encoder length:', len(model_inputs['input_ids']))
    response = tokenizer.decode(model_inputs['input_ids'], skip_special_tokens=False)
    print('Decoder consistency:', response == new_prompt, "\n")
    print('-'*100)
    print('Compression test (Chars/Tokens):')
    test_texts = [
        # English sample 1
        "Artificial intelligence is a branch of computer science that seeks to understand the nature of intelligence and build machines capable of responding in ways that resemble human intelligence. Research in the field includes robotics, speech recognition, image recognition, natural language processing, and expert systems. Since its emergence, AI theory and technology have matured, and its applications have continued to expand. Future AI products may become a vessel of human wisdom. AI can simulate aspects of human consciousness and thought; it is not human intelligence, yet it can think like a human and may even surpass it.",
        # English sample 2
        "Interstellar travel means traveling within a galaxy or even between galaxies. Because space is vast, conventional chemical rockets are inadequate for journeys between stars. Scientists have proposed ion thrusters, nuclear thermal rockets, and even antimatter as an energy source. Science-fiction concepts such as warp drives and wormholes are also studied in theoretical physics. Although human footprints remain limited to the Moon, breakthroughs in fusion and materials science may eventually make travel to Mars and the outer solar system possible.",
        # English samples (about 200 words/characters)
        "Large language models (LLMs) are a type of artificial intelligence (AI) trained on vast amounts of text data to understand and generate human-like language. These models use deep learning techniques, specifically transformers, to process and predict the next word in a sequence. LLMs like GPT-4, Llama, and Claude have demonstrated remarkable capabilities in coding, translation, and creative writing. However, they also face challenges such as hallucinations, where the model generates factually incorrect information, and the need for significant computational resources.",
        "The development of sustainable energy is crucial for the future of our planet. As climate change continues to impact global weather patterns, transitioning from fossil fuels to renewable sources like solar, wind, and hydroelectric power has become an urgent priority. Innovations in battery storage technology and smart grid management are essential to ensure a reliable energy supply. International cooperation and policy frameworks are also necessary to drive the global shift towards a greener economy and reduce carbon emissions.",
        # Mixed-language sample
        "Python is a high-level programming language known for its concise syntax and powerful ecosystem. It is widely used in data science, machine learning, and web development. Developers can quickly build complex applications with libraries such as NumPy, Pandas, and PyTorch. Learning Python is enjoyable because its code reads almost like English. Whether you are a beginner or an expert, Python offers something for everyone.",
    ]
    
    total_compression = 0
    for i, text in enumerate(test_texts):
        encoded = tokenizer.encode(text)
        token_count = len(encoded)
        char_count = len(text)
        compression_ratio = char_count / token_count
        total_compression += compression_ratio
        print(f"Sample {i+1} | Chars: {char_count:4} | Tokens: {token_count:3} | Compression: {compression_ratio:.2f}")
    
    print(f"Average compression ratio: {total_compression / len(test_texts):.2f}")
    print('-'*100)
    print('Streaming decode (byte buffer) test:')
    input_ids = model_inputs['input_ids']
    token_cache = []
    for tid in input_ids:
        token_cache.append(tid)
        current_decode = tokenizer.decode(token_cache)
        if current_decode and '\ufffd' not in current_decode:
            display_ids = token_cache[0] if len(token_cache) == 1 else token_cache
            raw_tokens = [tokenizer.convert_ids_to_tokens(int(t)) for t in (token_cache if isinstance(token_cache, list) else [token_cache])]
            print(f'Token ID: {str(display_ids):15} -> Raw: {str(raw_tokens):20} -> Decode Str: {current_decode}')
            token_cache = []

# Plain ChatML (no <think> block), used by the Vietnamese preset and MiniMind-Flash
CHATML_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)

VI_TEST_TEXTS = [
    "Trí tuệ nhân tạo là một lĩnh vực của khoa học máy tính, nghiên cứu cách tạo ra những cỗ máy có khả năng "
    "suy nghĩ và học hỏi như con người. Ngày nay, trí tuệ nhân tạo được ứng dụng rộng rãi trong y tế, giáo dục, "
    "giao thông và nhiều ngành nghề khác, giúp con người làm việc hiệu quả hơn.",
    "Chào bạn! Hôm nay trời Hà Nội se lạnh, mình vừa pha một tách cà phê sữa nóng. Bạn có muốn nghe mình kể "
    "về chuyến đi Đà Lạt cuối tuần trước không? Ở đó có rất nhiều hoa và những con dốc thơ mộng.",
]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer")
    ap.add_argument("--preset", choices=["default", "vi"], default="default",
                    help="vi: Vietnamese-first tokenizer from dataset/vi (see scripts/prepare_vi_data.py)")
    ap.add_argument("--vocab_size", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--max_chars", type=int, default=300_000_000, help="vi preset: characters of text to train on")
    args = ap.parse_args()
    if args.preset == "default":
        train_tokenizer(DATA_PATH, args.out_dir or TOKENIZER_DIR, args.vocab_size or VOCAB_SIZE)
        eval_tokenizer(args.out_dir or TOKENIZER_DIR)
    else:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        sys.path.insert(0, root)
        from scripts.prepare_vi_data import iter_texts
        raw = os.path.join(root, "dataset", "vi", "raw")
        vi = sorted(os.path.join(raw, f) for f in os.listdir(raw) if f.startswith("vi_") and f.endswith(".parquet"))
        en = [os.path.join(raw, "en_000.parquet")] if os.path.exists(os.path.join(raw, "en_000.parquet")) else []
        sft = os.path.join(root, "dataset", "vi", "sft.jsonl")

        def texts():  # ~80% Vietnamese web, ~10% English, ~10% chat
            yield from iter_texts(vi, int(args.max_chars * 0.8))
            yield from iter_texts(en, int(args.max_chars * 0.1))
            yield from iter_texts([sft], int(args.max_chars * 0.1))

        out_dir = args.out_dir or os.path.join(root, "model_vi")
        train_tokenizer(None, out_dir, args.vocab_size or 16384, texts=texts(), normalize_nfc=True,
                        chat_template=CHATML_TEMPLATE)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(out_dir)
        print(f"vocab {len(tok)}")
        for t in VI_TEST_TEXTS:
            print(f"Vietnamese: {len(t)} chars -> {len(tok.encode(t))} tokens ({len(t) / len(tok.encode(t)):.2f} chars/token)")
        msgs = [{"role": "user", "content": "Xin chào"}, {"role": "assistant", "content": "Chào bạn!"}]
        print(repr(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)))
