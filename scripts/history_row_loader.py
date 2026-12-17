"""Frozen history probe: fetch input rows and stream late MLP projections."""
import json
import math
import os

from scripts import deepseek_spora_full_stream_loader as loader

torch = loader.torch
SHAPE = (151936, 1536)
INPUT_BYTES = 2 * SHAPE[0] * SHAPE[1]
STREAM_LAYERS = tuple(i for i in range(9, 28) if i != 17)
PROJECTION_BYTES = 2 * 8960 * SHAPE[1]
STREAM_BYTES = 3 * len(STREAM_LAYERS) * PROJECTION_BYTES


class InputRows(torch.nn.Module):
    def __init__(self, path, offset, shape):
        super().__init__()
        self.path = path
        self.offset = offset
        self.num_embeddings, self.embedding_dim = shape
        self.stamp = self.identity(path.stat())
        if offset < 0 or offset + 2 * self.num_embeddings * self.embedding_dim > self.stamp[1]:
            raise ValueError('Invalid input tensor range')

    @staticmethod
    def identity(stat):
        return stat.st_ino, stat.st_size, stat.st_mtime_ns

    def forward(self, inputs):
        if inputs.dtype not in (torch.int32, torch.int64):
            raise TypeError('Expected integer indices')
        indices, inverse = inputs.cpu().unique(return_inverse=True)
        if indices.numel() and (indices[0] < 0 or indices[-1] >= self.num_embeddings):
            raise IndexError('Input index outside vocabulary')
        width = self.embedding_dim * 2
        data = bytearray(indices.numel() * width)
        with self.path.open('rb') as stream:
            if self.identity(os.fstat(stream.fileno())) != self.stamp:
                raise ValueError('Base file changed')
            for i, row in enumerate(indices.tolist()):
                stream.seek(self.offset + row * width)
                if stream.readinto(memoryview(data)[i*width:(i+1)*width]) != width:
                    raise ValueError('Truncated input row')
        if not data:
            return torch.empty((*inputs.shape, self.embedding_dim), dtype=torch.float16, device=inputs.device)
        rows = torch.frombuffer(data, dtype=torch.bfloat16).view(-1, self.embedding_dim)
        return rows.half()[inverse].to(inputs.device)


class StreamLinear(torch.nn.Module):
    """Single-stream inference only. Preserve the full CUDA linear operation."""

    def __init__(self, source, item, buffer):
        super().__init__()
        start, end = item['data_offsets']
        self.shape = tuple(item['shape'])
        if (item['dtype'] != 'BF16' or self.shape not in ((8960, 1536), (1536, 8960))
                or start < INPUT_BYTES or end - start != len(buffer) or len(buffer) != PROJECTION_BYTES
                or source.offset + end > source.stamp[1]):
            raise ValueError('Invalid projection range')
        self.path, self.stamp = source.path, source.stamp
        self.offset = source.offset + start
        self.buffer = buffer

    def materialize(self, device):
        with self.path.open('rb', buffering=0) as stream:
            if InputRows.identity(os.fstat(stream.fileno())) != self.stamp:
                raise ValueError('Base file changed')
            stream.seek(self.offset)
            if stream.readinto(self.buffer) != len(self.buffer):
                raise ValueError('Truncated projection')
        # Blocking transfer: the next projection may immediately reuse the buffer.
        raw = torch.frombuffer(self.buffer, dtype=torch.bfloat16).view(self.shape)
        return raw.to(device).half()

    def forward(self, x):
        return torch.nn.functional.linear(x, self.materialize(x.device))


def stream_mlps(base, tensors):
    buffer = bytearray(PROJECTION_BYTES)
    for index in STREAM_LAYERS:
        mlp = base.model.layers[index].mlp
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            key = f'model.layers.{index}.mlp.{name}.weight'
            if getattr(mlp, name).bias is not None:
                raise ValueError('Unexpected projection bias')
            setattr(mlp, name, StreamLinear(base.model.embed_tokens, tensors.pop(key), buffer))


def packed_weights(stream, tensors, data_start, file_size, device):
    """Pack resident blocks together; never stage the output vocabulary on the host."""
    head = 'lm_head.weight'
    sizes = {k: math.prod(t['shape']) for k, t in tensors.items() if k != head}
    if any(n * 2 > PROJECTION_BYTES for n in sizes.values()):
        raise ValueError('Unexpected resident block size')
    flat = torch.empty(sum(sizes.values()), dtype=torch.float16, device=device)
    weights = {}
    offset = 0
    for key, count in sizes.items():
        item = tensors[key]
        view = flat.narrow(0, offset, count).view(item['shape'])
        view.copy_(loader.stream_fp16_tensor(stream, item, data_start, file_size, 'cpu'))
        weights[key] = view
        offset += count
    weights[head] = loader.stream_fp16_tensor(stream, tensors[head], data_start, file_size, device)
    return weights


def load_history_base(*, device='cuda'):
    path = loader.MODEL / 'model.safetensors'
    stamp = InputRows.identity(path.stat())
    if loader.sha(path) != loader.WEIGHT_SHA:
        raise ValueError('Base weight digest mismatch')
    config = loader.AutoConfig.from_pretrained(loader.MODEL, local_files_only=True, trust_remote_code=False)
    if (config.model_type != 'qwen2' or config.tie_word_embeddings or config.num_hidden_layers != 28
            or (config.vocab_size, config.hidden_size) != SHAPE):
        raise ValueError('Unexpected history probe base')
    with torch.device('meta'):
        base = loader.AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16,
                                                      attn_implementation='sdpa')
    base.model.rotary_emb = loader.Qwen2RotaryEmbedding(config=config).to(device)
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        if not 0 < size <= min(100_000_000, stamp[1] - 8):
            raise ValueError('Invalid header size')
        tensors = json.loads(stream.read(size))
        tensors.pop('__metadata__', None)
        if tensors.pop('model.embed_tokens.weight') != dict(dtype='BF16', shape=list(SHAPE),
                                                           data_offsets=[0, INPUT_BYTES]):
            raise ValueError('Unexpected input tensor')
        base.model.embed_tokens = InputRows(path, 8 + size, SHAPE)
        expected = base.state_dict()
        if tensors.keys() != expected.keys() or any(
                t['shape'] != list(expected[k].shape) for k, t in tensors.items()):
            raise ValueError('Base tensor mismatch')
        stream_mlps(base, tensors)
        weights = packed_weights(stream, tensors, 8 + size, stamp[1], device)
        base.load_state_dict(weights, strict=True, assign=True)
    if (InputRows.identity(path.stat()) != stamp or base.model.embed_tokens.stamp != stamp
            or any(p.is_meta for p in base.parameters()) or any(b.is_meta for b in base.buffers())):
        raise ValueError('Changed or incomplete base')
    base.generation_config = loader.GenerationConfig.from_pretrained(loader.MODEL, local_files_only=True)
    return base.requires_grad_(False).eval()
