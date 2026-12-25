"""Candidate research-only occupancy readouts on top of the unmodified Person implementation."""

from person import Person, digest
import numpy as np

MODES = ("forced", "zero", "bitmap", "reserved", "table")


class Reader:
    """Keep the source of every known/unknown decision explicit. No access to the teaching log."""

    def __init__(self, mode, seed, backbone):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.person = Person(
            "gate_table" if mode == "table" else "core", seed, None if mode == "table" else backbone
        )
        self.bits = bytearray(12) if mode == "bitmap" else None

    def known(self, keys):
        if self.mode == "forced":
            return np.ones(len(keys), bool)
        if self.mode == "table":
            return self.person.places[keys] >= 0
        if self.mode == "bitmap":
            return np.array([bool(self.bits[k // 8] & (1 << (k % 8))) for k in keys], dtype=bool)
        return np.any(self.person.places[keys] != 0, axis=1)

    def read(self, keys):
        return np.where(self.known(keys), self.person.directions(keys), -1).tolist()

    def teach(self, keys, labels):
        if len(keys) != len(labels) or not keys or len(set(keys)) != len(keys):
            raise ValueError("expect unique nonempty keys and aligned labels")
        if any(k not in range(96) for k in keys) or any(y not in range(4) for y in labels):
            raise ValueError("bad address or direction")
        p = self.person
        old = p.places.copy()
        accepted = p.teach_places(keys, labels)
        if accepted and self.mode == "reserved":
            # A successful zero write is indistinguishable from no write. Reserve zero for unknown.
            # Pick a vector increasing all three target margins by an equal positive amount.
            b = p.backbone
            try:
                for k, y in zip(keys, labels):
                    if np.any(p.places[k]):
                        continue
                    a = np.stack([b.readout[:, y] - b.readout[:, j] for j in range(4) if j != y])
                    step = np.linalg.solve(a, np.ones(3))
                    p.places[k] = (1e-5 / np.linalg.norm(step)) * step
                    if not np.all(a @ p.places[k] > 0):
                        raise ArithmeticError("reserved vector does not preserve margins")
                if not np.isfinite(p.places).all() or np.linalg.norm(p.places.astype(float)) > 3.6:
                    accepted = False
                    p.places = old
            except BaseException:
                p.places = old
                raise
        if accepted and self.mode == "bitmap":
            for k in keys:
                self.bits[k // 8] |= 1 << (k % 8)
        if not accepted:
            assert np.array_equal(old, p.places)
        p.events.append(dict(action="learn_places", keys=list(keys), written=accepted))
        return accepted

    def snapshot(self):
        # The event ledger is recorded, never consulted to decide occupancy.
        body = dict(
            mode=self.mode,
            state=self.person.state(),
            occupancy=self.bits.hex() if self.bits is not None else None,
        )
        return dict(body=body, sha256=digest(body))

    @classmethod
    def restore(cls, saved, mode, seed, backbone):
        body = saved["body"]
        if digest(body) != saved["sha256"] or body["mode"] != mode:
            raise ValueError("bad snapshot")
        self = cls(mode, seed, backbone)
        state = body["state"]
        self.person = Person.restore(state, digest(state), self.person.arm, seed, self.person.backbone)
        if mode == "bitmap":
            self.bits = bytearray.fromhex(body["occupancy"])
            if len(self.bits) != 12:
                raise ValueError("wrong bitmap length")
        if self.snapshot() != saved:
            raise ValueError("snapshot round trip failed")
        return self
