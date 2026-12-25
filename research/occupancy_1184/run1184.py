"""T1184. Test unknown readouts and real parameter writes on fixed synthetic worlds."""

import argparse, gzip, hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ROOT / "core/journey"
if not CORE.is_dir():
    CORE = ROOT / "github_core/core/journey"
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(CORE))
import numpy as np
from journey import world, encode, digest, Backbone, public_seed
from reader import Reader, MODES

KEYS = list(range(96))
STEPS = (
    "birth",
    "rules",
    "eight",
    "repeat",
    "false_known",
    "false_unknown",
    "pending",
    "correct",
    "new",
    "continue",
)


def guard():
    for path in (HERE, ROOT, ROOT / "research"):
        if (path / "STOP").exists():
            raise RuntimeError("STOP")


def save(p, obj):
    val = encode(obj) + b"\n"
    if p.suffix == ".gz":
        val = gzip.compress(val, mtime=0)
    with p.open("xb") as f:
        f.write(val)


def load(p):
    val = p.read_bytes()
    return json.loads(gzip.decompress(val) if p.suffix == ".gz" else val)


def sources():
    files = [HERE / name for name in ("PLAN.md", "reader.py", "run1184.py", "audit.py")] + [
        CORE / name
        for name in (
            "person.py",
            "journey.py",
            "kernels.py",
            "spora189.py",
            "slow197.py",
            "fast190.py",
            "tape189.py",
        )
    ]
    return {
        ("core/journey/" + p.name if p.parent == CORE else p.name): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in files
    }


def boundary(mode, b, seed, rows):
    # Stress only. Place an unrelated preloaded row just below the existing cap.
    r = Reader(mode, seed, b)
    norms = np.linalg.norm(np.array(rows, dtype=float), axis=2)
    label, key = map(int, np.unravel_index(norms.argmax(), norms.shape))
    spare = (key + 1) % 96
    existing = (key + 2) % 96
    assert r.teach([existing], [0])
    r.person.places[existing] = [1e-5, 0, 0]
    r.person.places[spare, 0] = np.nextafter(np.float32(3.6), np.float32(0))
    if r.bits is not None:
        r.bits[spare // 8] |= 1 << (spare % 8)

    def state():
        return dict(rows=r.person.places.tolist(), bitmap=r.bits.hex() if r.bits is not None else None)

    assert r.known([existing])[0] and (mode == "forced" or not r.known([key])[0])
    before = state()
    norm = float(np.linalg.norm(r.person.places.astype(float)))
    assert norm < 3.6
    accepted = r.teach([existing, key], [1, label])
    after = state()
    return dict(
        existing=existing,
        spare=spare,
        key=key,
        label=label,
        load=norm,
        accepted=accepted,
        before=digest(before),
        after=digest(after),
        unchanged=before == after,
    )


def sweep(seed, b):
    raw_blank = b.read(np.zeros((96, 3), "f"), KEYS).tolist()
    results = {}
    memo = {}
    for mode in MODES:
        guard()
        r = Reader(mode, seed, b)
        table = mode == "table"
        blank = np.where(r.known(KEYS), raw_blank if not table else r.person.places, -1).tolist()
        runs = []
        planes = []
        for y in range(4):
            plane = np.zeros_like(r.person.places)
            known = []
            rounded = []
            written = []
            unchanged = []
            for k in KEYS:
                if k % 24 == 0:
                    guard()
                unit = Reader(mode, seed, b)
                accepted = unit.teach([k], [y])
                written.append(accepted)
                plane[k] = unit.person.places[k]
                known.append(bool(unit.known([k])[0]))
                other = np.arange(96) != k
                assert np.array_equal(unit.person.places[other], r.person.places[other])
                assert np.array_equal(unit.known(KEYS)[other], r.known(KEYS)[other])
                before = unit.person.places.copy()
                flags = unit.known(KEYS)
                again = unit.teach([k], [y])
                unchanged.append(
                    bool(
                        again == accepted
                        and np.array_equal(unit.person.places, before)
                        and np.array_equal(unit.known(KEYS), flags)
                    )
                )
                if not table:
                    unit.person.places[k] = np.round(plane[k].astype(float), 4)
                rounded.append(bool(unit.known([k])[0]))
            # Read each independent row once through the real four-layer path. No joint write.
            if table:
                raw = plane.tolist()
                margins = None
            else:
                signature = digest(plane.tolist())
                if signature not in memo:
                    memo[signature] = b.read(plane, KEYS).tolist()
                raw = memo[signature]
                scores = b.b + np.linalg.norm(b.x, axis=1)[:, None] * (plane.astype(float) @ b.readout)
                margins = (scores[:, y] - np.delete(scores, y, axis=1).max(1)).tolist()
            planes.append(plane.tolist())
            runs.append(
                dict(
                    label=y,
                    written=written,
                    known=known,
                    rounded=rounded,
                    stable=unchanged,
                    raw=raw,
                    rows=plane.tolist(),
                    margin=margins,
                )
            )
        results[mode] = dict(
            blank=blank, runs=runs, boundary=None if table else boundary(mode, b, seed, planes)
        )
    return dict(seed=seed, backbone=b.signature, default=raw_blank, results=results)


def curriculum(seed, b):
    env = world(seed)
    keys = env["keys"]
    base = b.read(np.zeros((96, 3), "f"), keys).tolist()
    labels = [(x + (i % 2)) % 4 for i, x in enumerate(base[:8])]
    prompts = [
        [keys[0], (labels[0] + 1) % 4, [1, 0, 0]],
        [keys[8], base[8], [0, 1, 0]],
        [keys[0], (labels[0] + 2) % 4, [1, 0, 1]],
        [keys[9], base[9], [0, 1, 1]],
    ]
    return dict(
        seed=seed, keys=keys, default=base, labels=labels, prompts=prompts, final=(base[8] + 1) % 4
    )


def record(r, scene, step, action=None):
    snap = r.snapshot()
    keys = scene["keys"]
    novel = scene["novel"]
    return dict(
        step=step,
        snapshot=snap,
        places=r.read(keys),
        rules=r.person.transitions([x[:3] for x in novel]).tolist(),
        action=action,
    )


def ask(r, key, candidate):
    answer = r.read([key])[0]
    return dict(
        key=key, candidate=candidate, prior=answer, ask=answer != candidate, votes=[], accepted=False
    )


def finish(r, proposal, remaining):
    result = dict(proposal)
    if result["ask"]:
        result["votes"] = proposal["votes"] + list(remaining)
        assert len(result["votes"]) == 3
        if sum(result["votes"]) >= 2:
            result["accepted"] = r.teach([result["key"]], [result["candidate"]])
    return result


def prefix(mode, b, c):
    guard()
    r = Reader(mode, c["seed"], b)
    s = world(c["seed"])
    keys = c["keys"]
    trace = [record(r, s, "birth")]
    r.person.teach_rules([x[:3] for x in s["train"]], [x[3] for x in s["train"]])
    trace.append(record(r, s, "rules"))
    for name, count in [("eight", 8), ("repeat", 1)]:
        ok = r.teach(keys[:count], c["labels"][:count])
        trace.append(record(r, s, name, dict(accepted=ok)))
    for i, name in enumerate(("false_known", "false_unknown", "pending")):
        key, claim, replies = c["prompts"][i]
        proposal = ask(r, key, claim)
        if name == "pending":
            if proposal["ask"]:
                proposal["votes"] = [replies[0]]
        else:
            proposal = finish(r, proposal, replies)
        trace.append(record(r, s, name, proposal))
    return r, trace


def tail(r, c, request):
    guard()
    s = world(c["seed"])
    trace = []
    result = finish(r, request, c["prompts"][2][2][1:])
    trace.append(record(r, s, "correct", result))
    key, claim, replies = c["prompts"][3]
    result = finish(r, ask(r, key, claim), replies)
    trace.append(record(r, s, "new", result))
    ok = r.teach([c["keys"][8]], [c["final"]])
    trace.append(record(r, s, "continue", dict(accepted=ok)))
    return trace


def life(seed, b):
    c = curriculum(seed, b)
    traces = {}
    for m in MODES:
        r, head = prefix(m, b, c)
        traces[m] = head + tail(r, c, head[-1]["action"])
    return dict(course=c, traces=traces, shared=b.size + b.index_size)


def resume(seed, b, ref):
    c = curriculum(seed, b)
    assert c == ref["course"]
    proof = {}
    for mode in MODES:
        guard()
        trace = ref["traces"][mode]
        pending = trace[6]
        assert pending["step"] == "pending"
        r = Reader.restore(pending["snapshot"], mode, seed, b)
        # Probe a log-free copy without changing the live continuation.
        clone = Reader.restore(pending["snapshot"], mode, seed, b)
        clone.person.events.clear()
        full = r.read(KEYS)
        no_log = clone.read(KEYS)
        actual = tail(r, c, pending["action"])
        proof[mode] = dict(
            restored=pending["snapshot"]["sha256"],
            full=full,
            log_free=no_log,
            identical=actual == trace[7:],
            resumed=[row["snapshot"]["sha256"] for row in actual],
        )
    return dict(seed=seed, proof=proof)


def run(dest, seed, stage):
    guard()
    dest.mkdir(parents=True, exist_ok=True)
    if stage == "audit":
        import audit

        return audit.check(dest, seed)
    b = Backbone(public_seed(seed))
    assert seed in (244999, *range(245000, 245004))
    if stage == "sweep":
        data = sweep(seed, b)
    elif stage == "life":
        data = life(seed, b)
    elif stage == "resume":
        data = resume(seed, b, load(dest / f"{seed}-life.json.gz"))
    else:
        raise ValueError(stage)
    save(dest / f"{seed}-{stage}.json.gz", data)
    print("complete", seed, stage, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--seed", type=int)
    cli.add_argument("--stage", choices=("sweep", "life", "resume", "audit"))
    args = cli.parse_args()
    if args.stage:
        assert args.seed is not None
        run(args.dest, args.seed, args.stage)
    else:
        import subprocess

        if args.dest.exists():
            raise FileExistsError(args.dest)
        for seed in ([244999] if args.pilot else range(245000, 245004)):
            for stage in ("sweep", "life", "resume", "audit"):
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        __file__,
                        str(args.dest),
                        "--stage",
                        stage,
                        "--seed",
                        str(seed),
                    ],
                    check=True,
                )
