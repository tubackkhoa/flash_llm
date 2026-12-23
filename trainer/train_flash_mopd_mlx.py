"""
Vietnamese-only Multi-Teacher On-Policy Distillation (MOPD) for MiniMind-Flash on Apple silicon.

The student samples its own Vietnamese replies, each prompt is routed to a frozen same-origin
domain teacher, and the student is updated with a dense token-level MOPD loss:

    topk        bias-corrected teacher top-k reverse KL (paper default, k=64)
    pg          clipped policy-gradient form
    reverse_kl  exact full-vocabulary reverse KL

Inputs are Vietnamese JSONL conversations under dataset/vi. Both conversation-style records
({"conversations": [...]}) and flat records ({"user": ..., "reply": ...}) are supported. Teacher
and student checkpoints must use the Vietnamese model_vi tokenizer and the same vocabulary.

Example:

    python trainer/train_flash_mopd_mlx.py \\
      --init out/flash_dora_voice2.pth \\
      --teacher chat=out/flash_dora_chat.pth \\
      --data chat=dataset/vi/distill/dialogues.jsonl \\
      --teacher voice=out/flash_dora_voice.pth \\
      --data voice=dataset/vi/distill/sft.jsonl \\
      --minutes 30

Output checkpoints use the normal MiniMind-Flash .pth format and load with
model_flash_mlx.load_flash_mlx().
"""

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import torch
from mlx.utils import tree_flatten

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "trainer"))
from model.model_flash_mlx import FlashMLX, load_flash_mlx  # noqa: E402
from train_flash import lr_at  # noqa: E402


@dataclass
class Rollout:
    domain: str
    ids: list
    prompt_len: int


@dataclass(frozen=True)
class PromptRef:
    file_index: int
    offset: int
    prefix_index: int


def parse_assignments(items, option, allow_duplicate=False):
    """Parse repeated NAME=VALUE options."""
    result = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"{option} must be NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        name, value = name.strip(), value.strip()
        if not name or not value:
            raise ValueError(f"{option} must be NAME=VALUE, got {item!r}")
        if name in result and not allow_duplicate:
            raise ValueError(f"duplicate {option} name: {name!r}")
        if allow_duplicate:
            result.setdefault(name, []).append(value)
        else:
            result[name] = value
    return result


def resolve_data_files(value):
    """Resolve one JSONL file or a directory of JSONL files."""
    path = os.path.abspath(os.path.expanduser(value))
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.jsonl")))
        if not files:
            raise FileNotFoundError(f"no .jsonl files in directory: {path}")
        return files
    if os.path.isfile(path):
        return [path]
    raise FileNotFoundError(f"Vietnamese data path not found: {path}")


def _clean_messages(raw):
    if not isinstance(raw, list):
        return []
    messages = []
    for message in raw:
        if not isinstance(message, dict):
            return []
        role, content = message.get("role"), message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            return []
        if content.strip():
            messages.append({"role": role, "content": content})
    return messages


def conversation_prefixes(record):
    """Return chat prefixes that end with a prompt for an assistant reply."""
    messages = _clean_messages(record.get("conversations") or record.get("messages"))
    if not messages and isinstance(record.get("user"), str):
        messages = []
        if isinstance(record.get("system"), str) and record["system"].strip():
            messages.append({"role": "system", "content": record["system"]})
        messages.append({"role": "user", "content": record["user"]})
        reply = record.get("reply", record.get("assistant"))
        if isinstance(reply, str):
            messages.append({"role": "assistant", "content": reply})

    prefixes = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = messages[:i]
        if any(m["role"] == "user" and m["content"].strip() for m in prefix):
            prefixes.append(prefix)
    if messages and messages[-1]["role"] == "user":
        prefixes.append(messages)
    return prefixes


class DomainPromptStore:
    """Index Vietnamese assistant-turn prompts by file offset instead of retaining rendered text."""

    def __init__(self, domain, files, tokenizer):
        self.domain = domain
        self.files = files
        self.tokenizer = tokenizer
        self.refs = []
        for file_index, path in enumerate(files):
            with open(path, "rb") as handle:
                line_no = 0
                while True:
                    offset = handle.tell()
                    raw = handle.readline()
                    if not raw:
                        break
                    line_no += 1
                    if not raw.strip():
                        continue
                    try:
                        record = json.loads(raw)
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
                    if not isinstance(record, dict):
                        continue
                    for prefix_index in range(len(conversation_prefixes(record))):
                        self.refs.append(PromptRef(file_index, offset, prefix_index))
        if not self.refs:
            raise ValueError(f"domain {domain!r} has no usable Vietnamese prompts in {files}")

    def __len__(self):
        return len(self.refs)

    def render(self, index):
        ref = self.refs[index]
        with open(self.files[ref.file_index], "rb") as handle:
            handle.seek(ref.offset)
            record = json.loads(handle.readline())
        prefixes = conversation_prefixes(record)
        if ref.prefix_index >= len(prefixes):
            raise ValueError(f"data file changed during training: {self.files[ref.file_index]}")
        return self.tokenizer.apply_chat_template(
            prefixes[ref.prefix_index], tokenize=False, add_generation_prompt=True)


class MOPDPromptSampler:
    """Shuffle each domain independently and sample prompts with configurable domain weights."""

    def __init__(self, prompts_by_domain, weights_by_domain, tokenizer, max_prompt_tokens, seed):
        self.names = list(prompts_by_domain)
        self.prompts = prompts_by_domain
        self.tokenizer = tokenizer
        self.max_prompt_tokens = max_prompt_tokens
        self.rng = np.random.default_rng(seed)
        self.orders = {
            name: self.rng.permutation(len(prompts_by_domain[name])) for name in self.names
        }
        self.positions = {name: 0 for name in self.names}
        weights = np.array([weights_by_domain[name] for name in self.names], dtype=np.float64)
        self.probabilities = weights / weights.sum()

    def _next_prompt(self, name):
        store = self.prompts[name]
        position = self.positions[name]
        if position >= len(store):
            self.orders[name] = self.rng.permutation(len(store))
            position = 0
        self.positions[name] = position + 1
        return store.render(int(self.orders[name][position]))

    def sample(self, batch_size):
        picked = self.rng.choice(len(self.names), size=batch_size, p=self.probabilities)
        examples = []
        for domain_index in picked:
            domain = self.names[int(domain_index)]
            text = self._next_prompt(domain)
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) > self.max_prompt_tokens:
                cutoff = len(ids) - self.max_prompt_tokens
                turn_starts = [i for i in range(cutoff, len(ids))
                               if ids[i] == self.tokenizer.bos_token_id]
                ids = ids[turn_starts[0]:] if turn_starts else ids[cutoff:]
            if ids:
                examples.append((domain, ids))
        return examples


def validate_config(config, name, vocab_size, tokenizer):
    if int(config.get("vocab_size", -1)) != vocab_size:
        raise ValueError(
            f"{name} vocab_size={config.get('vocab_size')} does not match tokenizer ({vocab_size}); "
            "MOPD teachers must share the Vietnamese model_vi vocabulary")
    expected_eos = tokenizer.eos_token_id
    if int(config.get("eos_token_id", -1)) != expected_eos:
        raise ValueError(
            f"{name} eos_token_id={config.get('eos_token_id')} != tokenizer ({expected_eos})")


def prepare_decoder(model):
    """Refresh the absorbed MLA cache weights used by one-token decoding."""
    for block in model.layers:
        if block.kind == "A":
            mixer = block.mixer
            # Keep this derived decode-only view out of the trainable/saved parameter tree.
            object.__setattr__(
                mixer, "w_abs",
                mixer.kv_up.weight.reshape(mixer.H, mixer.Dn + mixer.Dv, mixer.Dc))


def load_student(path, tokenizer):
    if str(path).endswith(".safetensors"):
        raise ValueError("--init must be a trainable .pth checkpoint, not a quantized .safetensors")
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "model" not in checkpoint:
        raise ValueError(f"{path} is not a MiniMind-Flash checkpoint")
    config, state = dict(checkpoint["config"]), checkpoint["model"]
    validate_config(config, f"student {path}", len(tokenizer), tokenizer)
    model = FlashMLX(config)
    weights = [(k, mx.array(v.float().numpy())) for k, v in state.items() if k != "lm_head.weight"]
    model.load_weights(weights, strict=True)
    if model.mtp is not None:
        model.mtp.freeze()  # MOPD trains the main token policy; keep the existing MTP draft head intact
    mx.eval(model.parameters())
    prepare_decoder(model)
    return model, config


def load_teachers(specs, configs, vocab_size, tokenizer, args):
    teachers, cache = {}, {}
    for domain, raw_path in specs.items():
        path = os.path.abspath(os.path.expanduser(raw_path))
        if path not in cache:
            model = load_flash_mlx(path, dtype=args.teacher_dtype, bits=args.teacher_bits,
                                   group_size=args.teacher_group_size, fused=False)
            validate_config(model.c, f"teacher {domain} ({path})", vocab_size, tokenizer)
            model.freeze()
            cache[path] = model
        teachers[domain] = cache[path]
        configs[domain] = cache[path].c
    return teachers


def pad_rollouts(rollouts, pad_token_id):
    """Right-pad rollouts; MOPD targets cover only the sampled completion tokens."""
    max_len = max(len(rollout.ids) for rollout in rollouts)
    ids = np.full((len(rollouts), max_len), pad_token_id, dtype=np.int32)
    mask = np.zeros((len(rollouts), max_len - 1), dtype=bool)
    for row, rollout in enumerate(rollouts):
        length = len(rollout.ids)
        ids[row, :length] = rollout.ids
        mask[row, rollout.prompt_len - 1:length - 1] = True
    return mx.array(ids), mx.array(mask)


def make_teacher_signal(teacher_logits, ids, objective, top_k):
    """Compress frozen teacher logits into the signal needed by one MOPD objective."""
    teacher_logp = mx.stop_gradient(
        nn.log_softmax(teacher_logits[:, :-1].astype(mx.float32), axis=-1))
    if objective == "reverse_kl":
        return teacher_logp
    if objective == "pg":
        targets = ids[:, 1:, None]
        return mx.stop_gradient(mx.take_along_axis(teacher_logp, targets, axis=-1)[..., 0])
    if objective != "topk":
        raise ValueError(f"unknown objective: {objective}")

    vocab_size = teacher_logp.shape[-1]
    k = min(top_k, vocab_size)
    if k == vocab_size:
        indices = mx.broadcast_to(mx.arange(vocab_size, dtype=mx.int32), teacher_logp.shape[:-1] + (k,))
    else:
        indices = mx.argpartition(-teacher_logp, k - 1, axis=-1)[..., :k].astype(mx.int32)
    q_log = mx.stop_gradient(mx.take_along_axis(teacher_logp, indices, axis=-1))
    return {"indices": indices, "q_log": q_log, "q": mx.stop_gradient(mx.exp(q_log))}


def _masked_row_mean(per_token, mask):
    weights = mask.astype(mx.float32)
    counts = weights.sum(axis=-1)
    row_means = (per_token * weights).sum(axis=-1) / mx.maximum(counts, 1.0)
    valid = (counts > 0).astype(mx.float32)
    return (row_means * valid).sum() / mx.maximum(valid.sum(), 1.0)


def mopd_loss(model, ids, mask, teacher_signal, objective, advantage_clip):
    """Per-token MOPD loss on the student's own rollout."""
    hidden, _ = model(ids, 0, [None] * len(model.layers))
    student_logp = nn.log_softmax(model.logits(hidden[:, :-1]).astype(mx.float32), axis=-1)

    if objective == "topk":
        indices = teacher_signal["indices"]
        student_top_logp = mx.take_along_axis(student_logp, indices, axis=-1)
        student_top = mx.exp(student_top_logp)
        per_token = (
            student_top * (student_top_logp - teacher_signal["q_log"])
            - student_top + teacher_signal["q"]
        ).sum(axis=-1)
    elif objective == "pg":
        targets = ids[:, 1:, None]
        student_token_logp = mx.take_along_axis(student_logp, targets, axis=-1)[..., 0]
        advantage = mx.stop_gradient(teacher_signal - student_token_logp)
        advantage = mx.clip(advantage, -advantage_clip, advantage_clip)
        per_token = -advantage * student_token_logp
    elif objective == "reverse_kl":
        student_prob = mx.exp(student_logp)
        per_token = (student_prob * (student_logp - teacher_signal)).sum(axis=-1)
    else:
        raise ValueError(f"unknown objective: {objective}")
    return _masked_row_mean(per_token, mask)


def save_checkpoint(model, config, path, step, tokens, loss, args):
    state = {
        key: torch.from_numpy(np.array(value.astype(mx.float32))).half()
        for key, value in tree_flatten(model.parameters())
    }
    state["lm_head.weight"] = state["embed_tokens.weight"]
    metadata = {
        "config": config,
        "model": state,
        "step": step,
        "tokens": tokens,
        "val_loss": loss,
        "arch": "flash",
        "mopd_objective": args.objective,
    }
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(metadata, path + ".tmp")
    os.replace(path + ".tmp", path)


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", default=os.path.join(ROOT, "out", "flash_dora_voice2.pth"),
                        help="student Vietnamese checkpoint (.pth)")
    parser.add_argument("--teacher", action="append", required=True, metavar="DOMAIN=PATH",
                        help="frozen domain teacher checkpoint; repeat for MOPD")
    parser.add_argument("--data", action="append", required=True, metavar="DOMAIN=PATH",
                        help="Vietnamese conversation JSONL (or directory); repeat to add files")
    parser.add_argument("--domain_weight", action="append", default=[], metavar="DOMAIN=WEIGHT",
                        help="optional sampling weight for each domain")
    parser.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    parser.add_argument("--minutes", type=float, default=30, help="wall-clock training budget")
    parser.add_argument("--max_steps", type=int, default=0, help="optional optimizer-step limit")
    parser.add_argument("--batch_size", type=int, default=4, help="rollouts per optimizer step")
    parser.add_argument("--max_prompt_tokens", type=int, default=384)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--objective", choices=["topk", "pg", "reverse_kl"], default="topk")
    parser.add_argument("--top_k", type=int, default=64, help="teacher top-k for --objective topk")
    parser.add_argument("--advantage_clip", type=float, default=5.0,
                        help="advantage clipping for --objective pg")
    parser.add_argument("--rollout_temperature", type=float, default=1.0,
                        help="1.0 keeps rollouts on-policy; Dora serving uses about 0.7")
    parser.add_argument("--rollout_top_p", type=float, default=1.0)
    parser.add_argument("--rollout_top_k", type=int, default=0)
    parser.add_argument("--rollout_repetition_penalty", type=float, default=1.0)
    parser.add_argument("--speculative", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--teacher_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--teacher_bits", type=int, choices=[0, 4, 8], default=0)
    parser.add_argument("--teacher_group_size", type=int, default=64)
    parser.add_argument("--out_dir", default=os.path.join(ROOT, "out"))
    parser.add_argument("--name", default="flash_mopd_vi_mlx")
    parser.add_argument("--save_minutes", type=float, default=5)
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.minutes <= 0 and args.max_steps <= 0:
        parser.error("set --minutes > 0 or --max_steps > 0")
    if args.max_prompt_tokens <= 0 or args.max_new_tokens <= 0:
        parser.error("--max_prompt_tokens and --max_new_tokens must be positive")
    if args.max_seq_len <= args.max_prompt_tokens:
        parser.error("--max_seq_len must be greater than --max_prompt_tokens")
    if args.batch_size <= 0:
        parser.error("--batch_size must be positive")
    if args.rollout_temperature <= 0:
        parser.error("--rollout_temperature must be positive")
    if args.objective == "topk" and args.top_k <= 0:
        parser.error("--top_k must be positive for --objective topk")
    if args.objective == "pg" and args.advantage_clip <= 0:
        parser.error("--advantage_clip must be positive for --objective pg")
    if args.log_every <= 0:
        parser.error("--log_every must be positive")

    try:
        teacher_specs = parse_assignments(args.teacher, "--teacher")
        data_specs = parse_assignments(args.data, "--data", allow_duplicate=True)
        weight_specs = parse_assignments(args.domain_weight, "--domain_weight") if args.domain_weight else {}
    except ValueError as exc:
        parser.error(str(exc))
    if set(teacher_specs) != set(data_specs):
        missing_teachers = sorted(set(data_specs) - set(teacher_specs))
        missing_data = sorted(set(teacher_specs) - set(data_specs))
        parser.error(f"teacher/data domains must match; missing teachers={missing_teachers}, "
                     f"missing data={missing_data}")
    if not set(weight_specs).issubset(data_specs):
        parser.error(f"unknown --domain_weight domains: {sorted(set(weight_specs) - set(data_specs))}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    vocab_size = len(tokenizer)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    prompts_by_domain = {}
    try:
        for domain, values in data_specs.items():
            files = []
            for value in values:
                files.extend(resolve_data_files(value))
            prompts_by_domain[domain] = DomainPromptStore(domain, files, tokenizer)
            print(f"domain {domain}: {len(prompts_by_domain[domain])} Vietnamese prompts "
                  f"from {len(files)} file(s)", flush=True)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    weights_by_domain = {}
    for domain in data_specs:
        try:
            weight = float(weight_specs.get(domain, 1.0))
        except ValueError as exc:
            parser.error(f"invalid --domain_weight for {domain!r}: {exc}")
        if weight < 0:
            parser.error(f"--domain_weight for {domain!r} must be non-negative")
        weights_by_domain[domain] = weight
    if sum(weights_by_domain.values()) <= 0:
        parser.error("at least one --domain_weight must be positive")

    try:
        model, config = load_student(args.init, tokenizer)
        teacher_configs = {}
        teachers = load_teachers(teacher_specs, teacher_configs, vocab_size, tokenizer, args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    if args.max_seq_len > int(config.get("max_position", args.max_seq_len)):
        parser.error(f"--max_seq_len exceeds model max_position ({config['max_position']})")

    mx.random.seed(args.seed)
    sampler = MOPDPromptSampler(prompts_by_domain, weights_by_domain, tokenizer,
                                args.max_prompt_tokens, args.seed)
    optimizer = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], eps=1e-8,
                            weight_decay=args.weight_decay)
    grad_fn = nn.value_and_grad(model, mopd_loss)

    name = args.name or "flash_mopd_vi_mlx"
    out_path = os.path.join(args.out_dir, f"{name}.pth")
    trainable = sum(value.size for _, value in tree_flatten(model.trainable_parameters())) / 1e6
    total = sum(value.size for _, value in tree_flatten(model.parameters())) / 1e6
    print(f"student {config['layer_pattern']} d={config['hidden_size']}: {total:.1f}M params "
          f"({trainable:.1f}M trainable), objective={args.objective}, lr={args.lr}, "
          f"budget={args.minutes} min", flush=True)
    for domain, teacher in teachers.items():
        c = teacher_configs[domain]
        print(f"teacher {domain}: {teacher_specs[domain]} "
              f"({c['layer_pattern']} d={c['hidden_size']}, vocab={c['vocab_size']})", flush=True)

    budget = max(args.minutes * 60.0, 0.0)
    started = last_save = time.time()
    step = tokens = 0
    recent_losses = []
    last_loss = None

    while True:
        elapsed = time.time() - started
        if args.max_steps and step >= args.max_steps:
            break
        if budget and elapsed >= budget:
            break

        sampled = sampler.sample(args.batch_size)
        rollouts = []
        for domain, prompt_ids in sampled:
            room = args.max_seq_len - len(prompt_ids)
            if room <= 0:
                continue
            generated = model.generate(
                prompt_ids,
                max_new_tokens=min(args.max_new_tokens, room),
                temperature=args.rollout_temperature,
                top_p=args.rollout_top_p,
                top_k=args.rollout_top_k,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=True,
                repetition_penalty=args.rollout_repetition_penalty,
                speculative=args.speculative,
            )
            generated = [int(token) for token in generated]
            if len(generated) > len(prompt_ids):
                rollouts.append(Rollout(domain, generated, len(prompt_ids)))
        if not rollouts:
            continue

        domain_order = [domain for domain in data_specs if any(r.domain == domain for r in rollouts)]
        rollouts.sort(key=lambda rollout: domain_order.index(rollout.domain))
        ids, mask = pad_rollouts(rollouts, pad_token_id)

        teacher_parts, offset = [], 0
        for domain in domain_order:
            count = sum(rollout.domain == domain for rollout in rollouts)
            group_ids = ids[offset:offset + count]
            teacher = teachers[domain]
            hidden, _ = teacher(group_ids, 0, [None] * len(teacher.layers))
            teacher_parts.append(teacher.logits(hidden))
            offset += count
        teacher_logits = teacher_parts[0] if len(teacher_parts) == 1 else mx.concatenate(teacher_parts, axis=0)
        signal = make_teacher_signal(teacher_logits, ids, args.objective, args.top_k)
        if args.objective == "topk":
            mx.eval(signal["indices"], signal["q_log"], signal["q"])
        else:
            mx.eval(signal)

        progress = max(elapsed / budget if budget else 0.0,
                       step / args.max_steps if args.max_steps else 0.0)
        optimizer.learning_rate = mx.array(lr_at(min(progress, 1.0), args.lr))
        loss, grads = grad_fn(model, ids, mask, signal, args.objective, args.advantage_clip)
        grads, _ = optim.clip_grad_norm(grads, args.grad_clip)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        prepare_decoder(model)
        model.__dict__.pop("_compiled", None)  # compiled decode must not keep pre-update weights

        step += 1
        new_tokens = sum(len(rollout.ids) - rollout.prompt_len for rollout in rollouts)
        tokens += new_tokens
        last_loss = loss.item()
        recent_losses.append(last_loss)
        if len(recent_losses) > 20:
            recent_losses.pop(0)

        if step % args.log_every == 0:
            elapsed = time.time() - started
            counts = ", ".join(
                f"{domain}:{sum(rollout.domain == domain for rollout in rollouts)}"
                for domain in domain_order
            )
            budget_text = f"{elapsed / 60:.1f}/{args.minutes:.0f} min" if budget else f"{elapsed / 60:.1f} min"
            print(f"step {step} | {args.objective} loss {sum(recent_losses) / len(recent_losses):.4f} | "
                  f"lr {optimizer.learning_rate.item():.2e} | {tokens:,} reply tokens, "
                  f"{tokens / max(elapsed, 1e-9):.1f} tok/s | domains {counts} | {budget_text}",
                  flush=True)
        if args.save_minutes > 0 and time.time() - last_save >= args.save_minutes * 60:
            save_checkpoint(model, config, out_path, step, tokens, last_loss, args)
            last_save = time.time()
            print(f"checkpoint -> {out_path}", flush=True)

    save_checkpoint(model, config, out_path, step, tokens, last_loss, args)
    print(f"final checkpoint -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
