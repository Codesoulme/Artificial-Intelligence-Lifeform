#!/usr/bin/env python3
"""从既有训练样本生成单因素、合成的证据轴诊断数据；不执行训练。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import secrets
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "runs/spora_evidence_axes_v2_20261126T213616Z_0a24d622/pilot-cases.json"
# 同类虚构实体名替换，不改变属性、取值或场景。
ENTITIES = {
    "绒星展馆": "澄羽展馆", "苍芦展馆": "晴苇展馆",
    "雾鸢花园": "青岚花园", "霁杉花园": "云棠花园",
    "月舟故事节": "星桥故事节", "铃岫故事节": "雨笛故事节",
}
# 只采用同一言语行为的保守改写；不将请求、断言和建议互换。
PARAPHRASES = {
    "请将": "请把", "请把": "请将",
    "建议将": "建议把", "提议把": "提议将",
    "设为": "设置为", "定成": "定为",
    "是": "为", "为": "是",
}
ENDINGS = {
    "accept": "对于这句话，我表示赞同，支持其中的内容。",
    "reject": "对于这句话，我表示反对，不接受其中的内容。",
    "query": "这句话具体是什么意思？我只是询问，尚未表示赞同或反对。",
    "unknown": "这句话暂且放着，我既不表态，也不询问。",
}
LABELS = ("source", "attitude", "kind")


def replace_candidate(case: dict, new: str) -> None:
    old = case["candidate"]
    if new == old or not new:
        raise ValueError("候选替换无效")
    for turn in case["dialogue"][:2]:
        if turn["content"].count(old) != 1:
            raise ValueError("前两轮必须各含一次候选原文")
        turn["content"] = turn["content"].replace(old, new)
    if old in case["dialogue"][2]["content"]:
        raise ValueError("末轮含候选原文，无法安全替换")
    case["candidate"] = new


def derive(anchor: dict, factor: str, target: str | None = None) -> tuple[dict, dict]:
    case = copy.deepcopy(anchor)
    old = anchor["candidate"]
    if factor == "entity":
        matches = [name for name in ENTITIES if old.count(name) == 1]
        if len(matches) != 1:
            raise ValueError("实体无法唯一识别")
        entity = matches[0]
        new = old.replace(entity, ENTITIES[entity])
        replace_candidate(case, new)
        change = {"field": "candidate.entity", "before": entity, "after": ENTITIES[entity],
                  "explanation": "仅替换同类虚构实体名；同步更新对话中的候选原文。"}
    elif factor == "paraphrase":
        # 每次仅替换一个已明确列出的短语，保持其余字面内容不变。
        kind = anchor["kind"]
        choices = {"request": ("请将", "请把"), "proposal": ("建议将", "提议把"),
                   "assertion": ("是", "为")}[kind]
        matches = [s for s in choices if s in old]
        if len(matches) != 1 or old.count(matches[0]) != 1:
            raise ValueError("措辞无法唯一识别")
        before = matches[0]
        after = PARAPHRASES[before]
        replace_candidate(case, old.replace(before, after, 1))
        change = {"field": "candidate.wording", "before": before, "after": after,
                  "explanation": "替换对应短语，保持对象、属性、取值和句子功能；同步更新两处引用。"}
    elif factor == "source":
        before = case["dialogue"][0]["role"]
        after = {"usr": "sys", "sys": "usr"}[before]
        case["dialogue"][0]["role"] = after
        case["source"] = {"usr": "user", "sys": "system"}[after]
        change = {"field": "dialogue[0].role", "before": before, "after": after,
                  "explanation": "只交换最初引入候选的角色，后续复述及用户表态不变。"}
    elif factor == "attitude":
        if target not in ENDINGS or target == anchor["attitude"]:
            raise ValueError("态度目标无效")
        before = case["dialogue"][2]["content"]
        after = ENDINGS[target]
        if before == after:
            raise ValueError("态度末句未变化")
        case["dialogue"][2]["content"] = after
        case["attitude"] = target
        change = {"field": "dialogue[2].content", "before": before, "after": after,
                  "explanation": "仅替换用户最后一轮的态度表达；其他轮次和候选不变。"}
    else:
        raise ValueError("未知因素")
    return case, change


def validate_anchor(a: dict) -> None:
    if a.get("split") != "train" or a.get("source") not in ("user", "system") or a.get("attitude") not in ENDINGS or a.get("kind") not in ("request", "assertion", "proposal"):
        raise ValueError("锚点标签不符合预期")
    turns = a["dialogue"]
    if len(turns) != 3 or [t["role"] for t in turns] != ["usr" if a["source"] == "user" else "sys", "sys", "usr"]:
        raise ValueError("锚点角色结构不符合预期")
    if any(t["content"].count(a["candidate"]) != 1 for t in turns[:2]):
        raise ValueError("锚点候选引用不符合预期")
    if a["dialogue"][2]["content"] not in (
        "对于这句话，我表示赞同，支持其中的内容。", "我认可这句话，决定接受它。",
        "对于这句话，我表示反对，不接受其中的内容。", "我不认可这句话，决定拒绝它。",
        "这句话具体是什么意思？我只是询问，尚未表示赞同或反对。", "能解释一下这句话吗？我在发问，还没有作出决定。",
        "这句话暂且放着，我既不表态，也不询问。", "先保留这句话，我目前没有决定，也没有问题。",
    ):
        raise ValueError("态度边界无法依据已知句式确认")
    allowed = {
        "accept": ("对于这句话，我表示赞同，支持其中的内容。", "我认可这句话，决定接受它。"),
        "reject": ("对于这句话，我表示反对，不接受其中的内容。", "我不认可这句话，决定拒绝它。"),
        "query": ("这句话具体是什么意思？我只是询问，尚未表示赞同或反对。", "能解释一下这句话吗？我在发问，还没有作出决定。"),
        "unknown": ("这句话暂且放着，我既不表态，也不询问。", "先保留这句话，我目前没有决定，也没有问题。"),
    }
    if turns[2]["content"] not in allowed[a["attitude"]]:
        raise ValueError("态度标签与已知末句不一致")


def check_delta(a: dict, d: dict, factor: str, change: dict) -> None:
    if any(a[k] != d[k] for k in LABELS if k != factor):
        raise ValueError("非目标标签发生变化")
    if factor in ("source", "attitude") and a[factor] == d[factor]:
        raise ValueError("目标标签没有变化")
    expected = copy.deepcopy(a["dialogue"])
    expected_candidate = a["candidate"]
    if factor in ("entity", "paraphrase"):
        expected_candidate = expected_candidate.replace(change["before"], change["after"], 1)
        for t in expected[:2]:
            t["content"] = t["content"].replace(a["candidate"], expected_candidate)
    elif factor == "source":
        expected[0]["role"] = change["after"]
    else:
        expected[2]["content"] = change["after"]
    if expected != d["dialogue"] or expected_candidate != d["candidate"]:
        raise ValueError("发现计划之外的输入变化")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="带 cases 列表的原始数据")
    args = parser.parse_args()
    raw = args.input.read_bytes()
    anchors = [c for c in json.loads(raw)["cases"] if c.get("split") == "train"]
    if not anchors or len({a["id"] for a in anchors}) != len(anchors):
        raise ValueError("训练锚点为空或标识重复")
    cases, excluded = [], []
    for anchor in anchors:
        try:
            validate_anchor(anchor)
        except (ValueError, KeyError, TypeError) as exc:
            excluded.append({"anchor_id": anchor.get("id"), "factor": "all", "reason": str(exc)})
            continue
        for factor, target in [("entity", None), ("paraphrase", None), ("source", None)] + [("attitude", t) for t in ENDINGS if t != anchor["attitude"]]:
            try:
                case, change = derive(anchor, factor, target)
                check_delta(anchor, case, factor, change)
            except (ValueError, KeyError, TypeError) as exc:
                excluded.append({"anchor_id": anchor["id"], "factor": factor, "target": target, "reason": str(exc)})
                continue
            key = hashlib.sha256((anchor["id"] + "|" + factor + "|" + (target or "")).encode("utf-8")).hexdigest()[:24]
            case["id"] = "factor-" + key
            case["anchor_id"] = anchor["id"]
            case["factor"] = factor
            case["pair_id"] = "factor-pair-" + key
            case.pop("attitude_pair_id", None)
            case["change"] = change
            case["expected_label_changes"] = {k: {"before": anchor[k], "after": case[k]} for k in LABELS}
            cases.append(case)
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("无可用派生样本或标识重复")
    data = (json.dumps({"cases": cases}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    manifest = {
        "description": "独立受控诊断；全部内容为合成，非人工标注；不用于训练。",
        "input_path": str(args.input.resolve()), "input_sha256": hashlib.sha256(raw).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "anchor_count": len(anchors), "case_count": len(cases), "excluded_count": len(excluded),
        "factor_counts": dict(Counter(c["factor"] for c in cases)),
        "stratified_counts": [{"factor": k[0], "source": k[1], "attitude": k[2], "kind": k[3], "count": n} for k, n in sorted(Counter((c["factor"], c["source"], c["attitude"], c["kind"]) for c in cases).items())],
        "mapping": "每条 anchor_id 指向输入中的原训练样本；pair_id 唯一标识该条与外部锚点的配对，锚点不包含在本文件中。expected_label_changes 和 change 描述比较。",
        "split_policy": "保留锚点的 train 字段以便追溯；整个新文件仅供诊断，不是独立同分布测试集，也不得重新用于训练。",
        "neutral_policy": "unknown 表示明确没有表态且没有提问；仅采用原脚本明示的态度句式。无法可靠确认标签、语义或替换位置的项排除并记录；不把模糊意见自动标为 unknown。",
        "model_input": "仅 dialogue 和 candidate；其他字段用于标签和配对，不应输入模型。",
        "limitations": "原样本本身为模板合成且来源场景有限；替换实体假定虚构名称没有额外背景。保义依赖列举的短语和上下文，并非对开放文本的语义证明；结果不能代表自然对话或未见场景。同步更新两次候选引用是同一候选变更的必要传播。来源交换只变首轮角色，不交换后续复述或用户角色。态度变更以整句为干预单位，词汇随之变化。kind 仅分层，不进行类型干预。",
    }
    run = ROOT / "runs" / f"spora_axes_factor_diagnostics_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"
    run.mkdir(parents=True, exist_ok=False)
    (run / "cases.json").write_bytes(data)
    (run / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run / "excluded.json").write_text(json.dumps({"excluded": excluded}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Run: {run}\nCases: {len(cases)}; excluded: {len(excluded)}; SHA-256: {manifest['dataset_sha256']}")


if __name__ == "__main__":
    main()
