"""Train a temporal intent head whose provenance matches the current checkpoint."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
from deepseek_pooled_address import extract
from deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated
from spora.language_training import atomic_save
from spora.named_address import feature_files_sha256
from train_qwen_temporal_token_gate_20261122 import (
    CLASSES, INDICES, SEED, evaluate, fit, suites, threshold_for,
)
import torch
from transformers import AutoTokenizer


def main(checkpoint, output, architectures):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    data = suites()
    boxes = {}
    questions = []
    for name, rows in data.items():
        boxes[name] = slice(len(questions), len(questions) + len(rows))
        questions.extend(question for question, _ in rows)
    if len(set(questions)) != len(questions):
        raise ValueError('Repeated question across temporal splits')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    decoder, _, _ = load_integrated(checkpoint, load_full_streamed(), MODEL)
    decoder.eval().requires_grad_(False)
    features, masks = extract(decoder.base, tokenizer, questions, batch_size=2,
                              hidden_indices=INDICES, last_logit_only=True)
    del decoder
    targets = torch.tensor([label for rows in data.values() for _, label in rows])
    checkpoint_sha = sha(checkpoint)
    feature_sha = feature_files_sha256(MODEL)
    output.mkdir(parents=True, exist_ok=False)
    for architecture in architectures:
        training = boxes['train']
        payload = {
            'format': 'spora-bounded-temporal-gate-v2',
            'architecture': architecture,
            'base_sha256': WEIGHT_SHA,
            'checkpoint_sha256': checkpoint_sha,
            'feature_config_sha256': feature_sha,
            'hidden_indices': list(INDICES),
            'classes': list(CLASSES),
            'state': fit(architecture, features[training], masks[training], targets[training]),
        }
        with torch.inference_mode():
            probabilities = torch.cat([
                __import__('spora.research_temporal_intent', fromlist=['temporal_logits']).temporal_logits(
                    payload, x, mask).softmax(-1)
                for x, mask in zip(features.split(24), masks.split(24), strict=True)
            ])
        factorized = architecture == 'factorized'
        threshold = threshold_for(probabilities[boxes['calibration']],
                                  targets[boxes['calibration']], factorized=factorized)
        evaluated = {name: evaluate(rows, probabilities[boxes[name]], threshold,
                                     factorized=factorized)
                     for name, rows in data.items() if name != 'train'}
        folder = output / architecture
        folder.mkdir()
        weights = folder / 'temporal.pt'
        atomic_save({**payload, 'threshold': threshold}, weights)
        report = {
            'temporal_sha256': sha(weights),
            'checkpoint_sha256': checkpoint_sha,
            'base_sha256': WEIGHT_SHA,
            'feature_config_sha256': feature_sha,
            'threshold': threshold,
            'train_count': len(data['train']),
            'seconds': time.perf_counter() - started,
            'results': evaluated,
        }
        (folder / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                             encoding='utf-8')
        print(architecture, threshold,
              {name: rows['by_label'] for name, rows in evaluated.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--architectures', nargs='+', choices=('mean', 'token_attention', 'factorized'),
                        default=('factorized', 'token_attention'))
    args = parser.parse_args()
    main(args.checkpoint, args.output, args.architectures)
