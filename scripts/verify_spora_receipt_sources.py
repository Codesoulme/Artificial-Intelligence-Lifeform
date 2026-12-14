"""CPU preflight of receipt-bound inputs. No backbone inference or saved answers."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_receipt_sources as study


def verify_prefixes(histories, plans):
    checked = 0
    for arm in study.ARMS:
        for row in plans[arm]:
            case = study.CASES[row['stream']]
            events = histories[row['stream']]
            prefix = []
            for event in events:
                prefix.append(event)
                if event['event_hash'] == row['receipt']:
                    break
            else:
                raise ValueError('Receipt not in source stream')
            book = study.repair.RepairBook.replay(prefix, study.receipt.distinct, mode='full')
            actual = study.render(book, row['receipt'], *case[:3], row['task'], case[5][1], arm)
            if any(row[k] != v for k, v in actual.items()):
                raise ValueError('Receipt view differs from its isolated prefix')
            checked += 1
    return checked


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan', type=Path)
    cli.add_argument('sha256')
    args = cli.parse_args()
    audit, torch = study.audit, study.torch
    torch.set_num_threads(2)
    plan = audit.pinned_json(args.plan, args.sha256)
    audit.check_files()
    tr = audit.transformers
    tok = tr.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    bound, rows, inputs = study.prepare(tok, plan['histories'])
    if bound != plan['bindings'] or rows != plan['rows']:
        raise ValueError('Plan drift')
    print('Verified isolated prefix views:', verify_prefixes(plan['histories'], rows))

    # Exercise the actual generate() interface without spending GPU memory. Discard all outputs.
    torch.manual_seed(12)
    config = tr.Qwen2Config(vocab_size=len(tok), hidden_size=8, intermediate_size=16,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                            bos_token_id=tok.bos_token_id)
    model = tr.AutoModelForCausalLM.from_config(config).eval()
    observed = []
    with patch.object(study.worlds.prior, 'LAYER', 0), patch.object(study.context, 'LIMIT', 2):
        for arm, prompts in inputs.items():
            for i in range(0, len(prompts), bound['batch']):
                batch = prompts[i:i+bound['batch']]
                output = study.generate(model, tok, batch)
                study.verify_batch(tok, batch, output)
                observed.append((arm, i, output['prefill']))
    print('CPU prefill batches:', len(observed), 'digest:', study.sha(observed))
    print('Random network; no DeepSeek generation and no semantic score.')


if __name__ == '__main__':
    main()
