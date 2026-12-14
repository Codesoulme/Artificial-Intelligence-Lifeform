"""Learn when numeric evidence is relevant to an existing isolated transfer bank."""
import torch
from torch.nn import functional as F

from .research_relation_chain import encode_associations


FIELDS = ('code', 'count', 'undefined', 'both', 'other')
TASKS = ('total', 'gap', 'lookup', 'other')
# Row 1 of the existing bank is exactly zero. This is not an instruction to the decoder.
OFF = 1


def target(field, task):
    if field not in FIELDS or task not in TASKS:
        raise ValueError('Unknown evidence or task')
    if task in ('total','gap') and field in ('code','undefined'):
        return FIELDS.index(field)
    return OFF


def validate(x):
    if (x.ndim!=2 or not len(x) or x.dtype!=torch.float32
            or not torch.allclose(x.norm(dim=1),x.new_ones(len(x)),atol=1e-5)):
        raise ValueError('Expected normalized numeric features')


def fit(features, support):
    if not support:
        return None
    keys = torch.stack([features[text] for text in support])
    validate(keys)
    labels = [(FIELDS.index(field),TASKS.index(task),target(field,task)) for field,task in support.values()]
    outputs = torch.cat([F.one_hot(torch.tensor(column,device=keys.device),width)
                         for column,width in zip(zip(*labels),(len(FIELDS),len(TASKS),3),strict=True)],dim=1)
    return encode_associations(keys,outputs,ridge=.01)


def decide(field,task,direct):
    if type(direct) is not int or direct not in range(3):
        raise ValueError('Invalid transfer row')
    joint = target(field,task)
    return dict(field=field,task=task,direct=direct,factored=joint,
                consensus=joint if direct==joint else OFF)


def route(bank, x):
    validate(x)
    if bank is None:
        return [decide('other','other',OFF) for _ in x]
    values = bank.read(x)
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite readout')
    fields,tasks,actions = values.split((len(FIELDS),len(TASKS),3),dim=1)
    labels = torch.stack([head.argmax(-1) for head in (fields,tasks,actions)],dim=1)
    return [decide(FIELDS[f],TASKS[t],a) for f,t,a in labels.tolist()]
