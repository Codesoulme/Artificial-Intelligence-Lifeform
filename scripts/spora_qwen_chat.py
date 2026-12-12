"""Local Qwen2.5 chat with an optional migrated SPORA memory sidecar."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from dataclasses import replace

import torch

from scripts.deepseek_spora_full_stream_loader import load_qwen_streamed
from spora.integrated_checkpoint import load_integrated_runtime
from spora.qwen_memory_router import (
    is_explicit_memory_query,
    is_personal_memory_query,
    needs_persistent_memory,
)
from spora.qwen_response_budget import (
    CONTINUE_REQUEST,
    CONTINUATION_INSTRUCTION,
    STAGED_NOTICE,
    generation_budget,
    merge_continuation,
    trim_incomplete,
)
from spora.research_behavior_adapter import conversation_control_answer
from spora.research_revision_state import RevisionState
from spora.structured_fact_router import (
    best_stored_fact,
    compact_fact,
    fact_relation,
    remember_fact,
    render_fact_answer,
)
from spora.structured_text_memory import (
    StructuredTextMemoryCodec,
    StructuredTextMemoryState,
)
from spora.verified_task_protocol import execute_verified_task


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / 'runs/open-base-qwen2.5-1.5b-instruct'
DEFAULT_BASE_SHA256 = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
DEFAULT_CHECKPOINT = ROOT / 'runs/research/spora-qwen2.5-1.5b-spora-memory-v1/integrated.pt'
DEFAULT_PROFILE = ROOT / 'runs/spora-qwen-profile'
SYSTEM_PROMPT = (
    '你是孢子，一个持续学习的本地中文助手。回答要自然、准确、简洁，先直接解决问题。'
    '不确定或缺少可靠资料时明确说明，不编造书名、作者、日期、地名、数字、法规条款或来源。'
    '用户没有要求长文时，控制在少量段落或必要条目；不要声称拥有未提供的外部观察或实时信息。'
)


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


class QwenSPORAChat:
    def __init__(self, runtime, tokenizer, *, checkpoint, memory_mode='auto', max_new_tokens=192):
        if memory_mode not in {'auto', 'on', 'off'}:
            raise ValueError('memory_mode must be auto, on, or off')
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
            raise ValueError('max_new_tokens must be between 1 and 512')
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.checkpoint = Path(checkpoint)
        self.memory_mode = memory_mode
        self.max_new_tokens = max_new_tokens
        self.last_generation_eos = None
        self.staged = None
        self.revision = RevisionState()
        self.history = []

    def reset(self):
        self.revision.reset()
        self.history = []
        self.staged = None

    def _memory_read(self, question):
        if self.memory_mode == 'on':
            return True
        if self.memory_mode == 'off':
            return False
        return needs_persistent_memory(question)

    def _codec(self):
        structured = self.runtime.state.structured_text
        embedding = self.runtime.decoder.base.model.embed_tokens.weight.detach().cpu()
        if structured is None:
            return StructuredTextMemoryCodec(
                embedding,
                memory_width=self.runtime.organism.config.memory_width,
                identity_slots=5,
                fact_slots=5,
                identity_slot_width=9,
                fact_slot_width=9,
                seed=29071,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return StructuredTextMemoryCodec.from_config(
            embedding,
            structured.codec_config,
        )

    @torch.no_grad()
    def remember(self, fact):
        codec = self._codec()
        compact = compact_fact(fact)
        identity_ids = self.tokenizer.encode(
            compact['memory_key'].replace(':', ''),
            add_special_tokens=False,
        )
        fact_ids = self.tokenizer.encode(
            compact['value_text'],
            add_special_tokens=False,
        )
        packet, metadata = codec.encode(identity_ids, fact_ids)
        structured = self.runtime.state.structured_text
        if structured is None:
            structured = StructuredTextMemoryState(codec.config_dict())
        elif structured.codec_config != codec.config_dict():
            raise ValueError('Structured memory codec configuration changed')
        updated = structured.put_relation(
            0,
            fact_relation(compact['memory_key']),
            packet,
            metadata,
            self.runtime.organism.config.memory_width,
            self.runtime.organism.config.key_count,
            replace_existing=True,
            retain_previous=True,
        )
        self.runtime.state = replace(self.runtime.state, structured_text=updated)
        self.runtime.save(self.checkpoint)
        return updated.revision

    @torch.no_grad()
    def recall(self, question):
        structured = self.runtime.state.structured_text
        if structured is None:
            return None
        match = best_stored_fact(question, structured.relations)
        if match is None:
            return None
        codec = self._codec()
        record = structured.records[match['slot']]
        decoded = codec.decode(record.packet, record.metadata)
        fact = self.tokenizer.decode(
            decoded['fact']['token_ids'],
            skip_special_tokens=True,
        ).strip()
        memory_key = match['memory_key']
        if not fact:
            return None
        return {
            'fact': render_fact_answer(memory_key, fact),
            'score': match['score'],
            'revision': record.revision,
        }

    def _generate(
        self,
        question,
        memory_read,
        *,
        continuation=False,
        original_question=None,
    ):
        if continuation:
            messages = [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                *self.history,
                {'role': 'user', 'content': CONTINUATION_INSTRUCTION},
            ]
            limit = generation_budget(
                original_question or question,
                self.max_new_tokens,
            )
        else:
            messages = [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                *self.history,
                {'role': 'user', 'content': question},
            ]
            limit = generation_budget(question, self.max_new_tokens)
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors='pt').to('cuda')
        options = {
            'max_new_tokens': limit,
            'do_sample': False,
            'repetition_penalty': 1.05,
            'no_repeat_ngram_size': 4,
            'pad_token_id': self.tokenizer.eos_token_id,
            'eos_token_id': self.tokenizer.eos_token_id,
        }
        with torch.inference_mode():
            if memory_read:
                output = self.runtime.generate(
                    **inputs,
                    memory_read_mask=torch.tensor([True], device='cuda'),
                    **options,
                )
            else:
                output = self.runtime.decoder.generate(**inputs, **options)
        generated = output[0, inputs.input_ids.shape[1]:]
        self.last_generation_eos = bool(
            generated.numel()
            and int(generated[-1]) == self.tokenizer.eos_token_id
        )
        answer = self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()
        return {
            'answer': answer,
            'eos': self.last_generation_eos,
            'limit': limit,
        }

    @torch.inference_mode()
    def turn(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('消息不能为空')
        if len(question) > 512:
            raise ValueError('每条消息最多 512 个字符。')
        if self.staged is not None and CONTINUE_REQUEST.fullmatch(question):
            previous = self.staged
            generated = self._generate(
                question,
                False,
                continuation=True,
                original_question=previous['question'],
            )
            addition = generated['answer']
            clean = trim_incomplete(addition)
            merged = merge_continuation(previous['answer'], clean)
            segment = merged[len(previous['answer']):].strip() or addition
            if generated['eos']:
                self.staged = None
                staged = False
                history_answer = segment
                answer = segment
            else:
                self.staged = {
                    'question': previous['question'],
                    'answer': merged,
                }
                staged = True
                history_answer = segment
                answer = segment + STAGED_NOTICE
            self.history.extend([
                {'role': 'user', 'content': question},
                {'role': 'assistant', 'content': history_answer},
            ])
            self.history = self.history[-8:]
            return {
                'kind': 'chat',
                'answer': answer,
                'full_answer': merged,
                'source': 'qwen_continuation',
                'memory_read': False,
                'generation_eos': generated['eos'],
                'generation_limit': generated['limit'],
                'staged': staged,
            }
        remembered = remember_fact(question)
        if remembered is not None and self.memory_mode != 'off':
            revision = self.remember(remembered)
            return {
                'kind': 'memory',
                'answer': '记住了。',
                'source': 'structured_memory_write',
                'memory_read': False,
                'memory_revision': revision,
            }
        if (
            self.memory_mode != 'off'
            and is_personal_memory_query(question)
        ):
            recalled = self.recall(question)
            if recalled is not None:
                answer = recalled['fact']
                source = 'structured_memory'
            elif is_explicit_memory_query(question):
                answer = '没有可核对的个人记录，无法确认。'
                source = 'memory_boundary'
            else:
                recalled = None
            if recalled is not None or is_explicit_memory_query(question):
                self.history.extend([
                    {'role': 'user', 'content': question},
                    {'role': 'assistant', 'content': answer},
                ])
                self.history = self.history[-8:]
                return {
                    'kind': 'chat',
                    'answer': answer,
                    'source': source,
                    'memory_read': True,
                }
        self.revision.observe(question)
        controlled = self.revision.answer(question)
        if controlled is not None:
            answer = controlled
            source = 'revision_state'
            memory_read = False
            verified = None
        else:
            answer = conversation_control_answer(question, self.history)
            source = 'conversation_control'
            memory_read = False
            verified = None
            generation_eos = None
            generation_limit = None
            if answer is None:
                verified = execute_verified_task(question)
                if verified is not None:
                    answer = verified.answer
                    source = 'verified_task'
                else:
                    memory_read = self._memory_read(question)
                    if memory_read:
                        recalled = self.recall(question)
                        if recalled is not None:
                            answer = recalled['fact']
                            source = 'structured_memory'
                        elif is_explicit_memory_query(question):
                            answer = '没有可核对的个人记录，无法确认。'
                            source = 'memory_boundary'
                        else:
                            generated = self._generate(question, False)
                            answer = generated['answer']
                            generation_eos = generated['eos']
                            generation_limit = generated['limit']
                            source = 'qwen'
                    else:
                        generated = self._generate(question, memory_read)
                        answer = generated['answer']
                        generation_eos = generated['eos']
                        generation_limit = generated['limit']
                        source = 'qwen'
        staged = False
        history_answer = answer
        if source == 'qwen' and generation_eos is False:
            clean = trim_incomplete(answer)
            self.staged = {
                'question': question,
                'answer': clean,
            }
            answer = clean + STAGED_NOTICE
            history_answer = clean
            staged = True
        elif source == 'qwen':
            self.staged = None
        self.history.extend([
            {'role': 'user', 'content': question},
            {'role': 'assistant', 'content': history_answer},
        ])
        self.history = self.history[-8:]
        result = {
            'kind': 'chat',
            'answer': answer,
            'source': source,
            'memory_read': memory_read,
            'staged': staged,
        }
        if source == 'qwen':
            result['generation_eos'] = self.last_generation_eos
            result['generation_limit'] = generation_limit
        if verified is not None:
            result['verified_task'] = verified.as_dict()
        return result


def load_chat(args):
    if digest(args.base_dir / 'model.safetensors') != args.base_sha256:
        raise ValueError('Qwen base digest mismatch')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    base = load_qwen_streamed(
        args.base_dir,
        args.base_sha256,
        stage_output_projection=True,
    )
    runtime = load_integrated_runtime(
        args.profile / 'integrated.pt',
        base,
        args.base_dir,
        disposable_base=True,
    )
    runtime.decoder.eval().requires_grad_(False)
    base.lm_head.to(base.device)
    return QwenSPORAChat(
        runtime,
        tokenizer,
        checkpoint=args.profile / 'integrated.pt',
        memory_mode=args.memory_mode,
        max_new_tokens=args.max_new_tokens,
    )


def prepare_profile(source, profile):
    source = Path(source)
    profile = Path(profile)
    profile.mkdir(parents=True, exist_ok=True)
    destination = profile / 'integrated.pt'
    if not destination.exists():
        shutil.copy2(source, destination)
    manifest = {
        'format': 'spora-qwen-profile-v1',
        'source_checkpoint': str(source),
        'source_sha256': digest(source),
        'working_checkpoint': str(destination),
    }
    (profile / 'profile.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return destination


def lines(interactive):
    while True:
        try:
            yield input('你> ' if interactive else '')
        except (EOFError, KeyboardInterrupt):
            return


def main(args):
    interactive = sys.stdin.isatty() and not args.json
    if interactive:
        print('正在加载 Qwen2.5 与孢子记忆，首次打开约需一分钟。', flush=True)
    chat = load_chat(args)
    if interactive:
        print('孢子 Qwen 记忆版已就绪。输入 /清空对话 或 /退出。', flush=True)
    for raw in lines(interactive):
        line = raw.strip()
        if not line:
            continue
        if line == '/退出':
            break
        if line == '/清空对话':
            chat.reset()
            result = {'kind': 'reset', 'answer': '已清空本轮对话，持久记忆保留。'}
        else:
            try:
                result = chat.turn(line)
            except (OSError, RuntimeError, ValueError) as error:
                result = {'kind': 'error', 'answer': str(error)}
        if args.json:
            print(json.dumps(result, ensure_ascii=False), flush=True)
        else:
            print(f"孢子> {result['answer']}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--base-sha256', default=DEFAULT_BASE_SHA256)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--profile', type=Path, default=DEFAULT_PROFILE)
    parser.add_argument('--memory-mode', choices=('auto', 'on', 'off'), default='auto')
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument('--json', action='store_true')
    options = parser.parse_args()
    prepare_profile(options.checkpoint, options.profile)
    main(options)
