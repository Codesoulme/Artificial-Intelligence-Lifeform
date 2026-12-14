"""Compare retrieval on the same historical role units without fitting on evaluation queries."""
import torch
from torch.nn.functional import normalize


def density(keys, reference, *, exclude_self=False):
    if reference.ndim != 2 or len(reference) < 11 or keys.ndim != 2 or keys.shape[1] != reference.shape[1]:
        raise ValueError('Need a fixed bank with at least eleven rows')
    if exclude_self and not torch.equal(keys, reference):
        raise ValueError('Self exclusion requires the reference rows in the original order')
    similarities = keys.double() @ reference.double().T
    if exclude_self:
        similarities.fill_diagonal_(-torch.inf)
    return similarities.topk(10, dim=1).values.mean(1)


class RoleRouting:
    """Read-only ablation at one refresh boundary. The 30 protected examples are the reference bank."""

    methods = ('raw', 'local', 'center', 'agree')

    def __init__(self, model):
        self.model = model
        self.snapshot = model.units
        self.frames = tuple(model.units)
        if not self.frames:
            return
        anchors, keys = model.anchors, model.keys
        self.radii = density(anchors, anchors, exclude_self=True), density(keys, anchors)
        self.mean = anchors.double().mean(0)
        self.centered = tuple(normalize(x.double()-self.mean, dim=1) for x in (anchors, keys))

    @staticmethod
    def _pick(protected, edited):
        best, i = edited.max(0)
        return int(i) if best > protected.max()+1e-6 else None

    def read(self, x):
        if self.model.units is not self.snapshot:
            raise ValueError('Rebuild router after source refresh')
        original = self.model.read(x)
        scores = x @ self.model.base
        parent = int(scores.argmax())
        picks = dict.fromkeys(self.methods)
        if self.frames:
            anchors, keys = self.model.anchors, self.model.keys
            picks['raw'] = self._pick(anchors @ x, keys @ x)
            # The query-side CSLS term cancels when comparing all keys for the same input.
            picks['local'] = self._pick(*[matrix.double() @ x.double() - radius/2
                                          for matrix, radius in zip((anchors, keys), self.radii, strict=True)])
            query = normalize(x.double()-self.mean, dim=0)
            picks['center'] = self._pick(*[matrix @ query for matrix in self.centered])
            if picks['raw'] == picks['local']:
                picks['agree'] = picks['raw']
        result = {}
        for method, index in picks.items():
            if index is None:
                result[method] = (parent, parent, None)
            else:
                frame = self.frames[index]
                (label, _), bank = self.snapshot[frame]
                result[method] = (int((scores + bank.read(x)).argmax()), label, frame)
        if (result['raw'][0] != original['single'] or result['raw'][2] != original['selected']
                or self.model.units is not self.snapshot):
            raise ValueError('Changed reference selection')
        return parent, result
