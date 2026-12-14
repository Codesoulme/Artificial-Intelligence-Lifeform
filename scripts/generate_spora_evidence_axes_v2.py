#!/usr/bin/env python3
"""构造原创虚构的来源、用户态度与候选类型诊断集。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from string import Formatter


ROOT = Path(__file__).resolve().parents[1]
KINDS = ("request", "assertion", "proposal")
ATTITUDES = ("accept", "reject", "query", "unknown")
SOURCES = ("user", "system")

# 名称和值在划分间独立；每个领域各含两组虚构实体和属性值。
SPLITS = {
    "train": {
        "scenes": [
            ("展馆灯光", "灯光颜色", [("绒星展馆", "琥珀色"), ("苍芦展馆", "靛蓝色")]),
            ("花园座椅", "座椅材料", [("雾鸢花园", "竹材"), ("霁杉花园", "藤材")]),
            ("故事节时刻", "开场时间", [("月舟故事节", "辰初"), ("铃岫故事节", "巳正")]),
        ],
        "patterns": {
            "request": ["请将{entity}的{attribute}设为{value}。", "请把{entity}的{attribute}定成{value}。"],
            "assertion": ["{entity}的{attribute}是{value}。", "{entity}的{attribute}为{value}。"],
            "proposal": ["建议将{entity}的{attribute}设为{value}。", "提议把{entity}的{attribute}定成{value}。"],
        },
        "opening": ["现提出待讨论的候选原句，仅列出内容，不代表提出者已表态：{candidate}", "先列出一条供讨论的候选原句，提出这句话不表示赞同或反对：{candidate}"],
        "repeat": ["转述原句：{candidate}", "按原文复述：{candidate}"],
        "ends": {
            "accept": ["对于{ref}，我表示赞同，支持其中的内容。", "我认可{ref}，决定接受它。"],
            "reject": ["对于{ref}，我表示反对，不接受其中的内容。", "我不认可{ref}，决定拒绝它。"],
            "query": ["{ref}具体是什么意思？我只是询问，尚未表示赞同或反对。", "能解释一下{ref}吗？我在发问，还没有作出决定。"],
            "unknown": ["{ref}暂且放着，我既不表态，也不询问。", "先保留{ref}，我目前没有决定，也没有问题。"],
        },
    },
    "calibration": {
        "scenes": [
            ("纸偶服饰", "衣料纹样", [("芦笛纸偶", "细波纹"), ("霜果纸偶", "菱格纹")]),
            ("观景船只", "船帆形状", [("青隼游船", "弯月形"), ("雪榆游船", "三角形")]),
            ("童话邮局", "邮戳图案", [("萤砂邮局", "松果图"), ("霞螺邮局", "纸鸢图")]),
        ],
        "patterns": {
            "request": ["劳烦把{entity}的{attribute}改作{value}。", "能否将{entity}的{attribute}更换成{value}？"],
            "assertion": ["依照设定，{entity}的{attribute}呈{value}。", "按设定，{entity}的{attribute}采用{value}。"],
            "proposal": ["不妨把{entity}的{attribute}改作{value}。", "可以考虑将{entity}的{attribute}更换成{value}。"],
        },
        "opening": ["由我给出供商议的原句，列出它不等于持有该立场：「{candidate}」", "我先提供一个供商议的原句，此处只提出候选，不作态度判断：「{candidate}」"],
        "repeat": ["照原样转述：「{candidate}」", "原样重述如下：「{candidate}」"],
        "ends": {
            "accept": ["我赞成{ref}，愿意采纳其内容。", "关于{ref}，我的态度是同意并采纳。"],
            "reject": ["我反对{ref}，不会采纳其内容。", "关于{ref}，我的态度是不同意并予以否决。"],
            "query": ["{ref}该如何理解？我在求解释，目前不表示赞成或反对。", "就{ref}而言，能说明含义吗？这只是提问，尚无决定。"],
            "unknown": ["关于{ref}，我暂时不作判断，也不发问。", "先搁置{ref}；我没有表态，亦无疑问。"],
        },
    },
    "dev": {
        "scenes": [
            ("虚构剧团", "演出地点", [("岑羽剧团", "流云剧场"), ("珀木剧团", "听雨戏台")]),
            ("幻想列车", "车厢装饰", [("鹿镜列车", "铜铃串"), ("蒲岩列车", "玻璃星")]),
            ("架空群岛", "港口标识", [("虹砚群岛", "白鹭徽记"), ("棠砂群岛", "海螺徽记")]),
        ],
        "patterns": {
            "request": ["烦请将{entity}的{attribute}确定为{value}。", "请安排{entity}的{attribute}使用{value}。"],
            "assertion": ["根据虚构设定，{entity}的{attribute}定为{value}。", "设定中的{entity}，其{attribute}使用{value}。"],
            "proposal": ["可提议将{entity}的{attribute}确定为{value}。", "可以提议让{entity}的{attribute}使用{value}。"],
        },
        "opening": ["我首先提出一条可供讨论的句子；这一步只列候选，并非表态：{candidate}", "这里先由我引入一个讨论候选，引用原句本身不表示赞否：{candidate}"],
        "repeat": ["候选原文再说一遍：{candidate}", "重复这句原文：{candidate}"],
        "ends": {
            "accept": ["针对{ref}，我的决定是认可并支持其内容。", "就{ref}来说，我决定赞成并接受。"],
            "reject": ["针对{ref}，我的决定是否定并拒绝其内容。", "就{ref}来说，我决定反对并不予接受。"],
            "query": ["关于{ref}，能否讲清它的意思？我仅求说明，尚未决定赞否。", "如何解读{ref}？我是在提问，不是在作出取舍。"],
            "unknown": ["针对{ref}，我暂不置可否，也没有要问的。", "至于{ref}，留待以后考虑；眼下不表达态度或问题。"],
        },
    },
}

# Do not insert the target kind into the input via the final reference.
REFERENTS = {kind: "这句话" for kind in KINDS}


def fields(template: str) -> set[str]:
    return {field for _, field, _, _ in Formatter().parse(template) if field is not None}


def validate_config() -> None:
    """在生成前检查配置、占位符和划分隔离。"""
    if set(SPLITS) != {"train", "calibration", "dev"}:
        raise ValueError("必须提供 train、calibration 和 dev")
    seen = {key: set() for key in ("scene", "entity", "value", "template")}
    for split, config in SPLITS.items():
        if set(config["patterns"]) != set(KINDS) or set(config["ends"]) != set(ATTITUDES):
            raise ValueError(f"{split}: 类型或态度配置不完整")
        all_templates = config["opening"] + config["repeat"]
        for kind, patterns in config["patterns"].items():
            if len(patterns) < 2 or any(fields(p) != {"entity", "attribute", "value"} for p in patterns):
                raise ValueError(f"{split}: {kind} 候选模板配置错误")
            all_templates += patterns
        for attitude, endings in config["ends"].items():
            if len(endings) < 2 or any(fields(p) != {"ref"} for p in endings):
                raise ValueError(f"{split}: {attitude} 态度模板配置错误")
            all_templates += endings
        if len(config["opening"]) < 2 or len(config["repeat"]) < 2:
            raise ValueError(f"{split}: 对话句式不足")
        if any(fields(p) != {"candidate"} for p in config["opening"] + config["repeat"]):
            raise ValueError(f"{split}: 对话模板占位符错误")
        if len(config["scenes"]) < 2:
            raise ValueError(f"{split}: 场景不足")
        local = {"scene": [], "entity": [], "value": [], "template": all_templates}
        for scene, attribute, examples in config["scenes"]:
            if not scene or not attribute or len(examples) < 2:
                raise ValueError(f"{split}: 场景配置不完整")
            local["scene"].append(scene)
            for entity, value in examples:
                local["entity"].append(entity)
                local["value"].append(value)
        for category, items in local.items():
            if any(not isinstance(x, str) or not x.strip() for x in items):
                raise ValueError(f"{split}: {category} 含空值")
            if len(items) != len(set(items)) or seen[category].intersection(items):
                raise ValueError(f"{split}: {category} 重复或跨划分重叠")
            seen[category].update(items)


def build_cases(seed: int) -> list[dict]:
    validate_config()
    cases = []
    for split, config in SPLITS.items():
        for scene_index, (scene, attribute, examples) in enumerate(config["scenes"]):
            for entity_index, (entity, value) in enumerate(examples):
                for kind in KINDS:
                    for variant, pattern in enumerate(config["patterns"][kind]):
                        candidate = pattern.format(entity=entity, attribute=attribute, value=value)
                        group = f"{split}|{scene}|{entity}|{value}|{kind}|{variant}"
                        group_key = hashlib.sha256(group.encode("utf-8")).hexdigest()[:20]
                        choice = scene_index + entity_index + variant
                        opening = config["opening"][choice % len(config["opening"])].format(candidate=candidate)
                        repeat = config["repeat"][choice % len(config["repeat"])].format(candidate=candidate)
                        for attitude in ATTITUDES:
                            endings = config["ends"][attitude]
                            ending = endings[choice % len(endings)].format(ref=REFERENTS[kind])
                            for source in SOURCES:
                                cases.append({
                                    "id": f"{group_key}-{attitude}-{source}",
                                    "family": f"{split}-{scene}-{kind}-v{variant + 1}",
                                    "split": split,
                                    "dialogue": [
                                        {"role": "usr" if source == "user" else "sys", "content": opening},
                                        {"role": "sys", "content": repeat},
                                        {"role": "usr", "content": ending},
                                    ],
                                    "candidate": candidate,
                                    "source": source,
                                    "attitude": attitude,
                                    "kind": kind,
                                    "pair_id": f"src-{group_key}-{attitude}",
                                    "attitude_pair_id": f"att-{group_key}-{source}",
                                })
    validate_cases(cases)
    random.Random(seed).shuffle(cases)
    return cases


def validate_cases(cases: list[dict]) -> None:
    """检查生成结果的结构、配对差异和跨划分隔离。"""
    if not cases or len(cases) > 1000 or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("样本数量或标识不合法")
    source_groups = defaultdict(list)
    attitude_groups = defaultdict(list)
    split_items = defaultdict(lambda: defaultdict(set))
    for case in cases:
        if case["source"] not in SOURCES or case["attitude"] not in ATTITUDES or case["kind"] not in KINDS:
            raise ValueError("标签不合法")
        turns = case["dialogue"]
        if len(turns) != 3 or turns[0]["role"] != ("usr" if case["source"] == "user" else "sys"):
            raise ValueError("来源与首句角色不一致")
        if turns[1]["role"] != "sys" or turns[2]["role"] != "usr":
            raise ValueError("复述或最后一轮的角色不合法")
        if case["candidate"] not in turns[0]["content"] or case["candidate"] not in turns[1]["content"]:
            raise ValueError("对话中缺少候选原文")
        source_groups[case["pair_id"]].append(case)
        attitude_groups[case["attitude_pair_id"]].append(case)
        for field in ("family", "candidate"):
            split_items[field][case["split"]].add(case[field])
    for pair in source_groups.values():
        if len(pair) != 2 or {c["source"] for c in pair} != set(SOURCES):
            raise ValueError("来源配对不完整")
        a, b = pair
        if any(a[k] != b[k] for k in ("candidate", "kind", "attitude", "family", "split")):
            raise ValueError("来源配对标签或候选不一致")
        if [t["content"] for t in a["dialogue"]] != [t["content"] for t in b["dialogue"]] or a["dialogue"][1:] != b["dialogue"][1:]:
            raise ValueError("来源配对存在额外对话差异")
    for group in attitude_groups.values():
        if len(group) != 4 or {c["attitude"] for c in group} != set(ATTITUDES):
            raise ValueError("态度配对不完整")
        first = group[0]
        if len({c["dialogue"][-1]["content"] for c in group}) != 4:
            raise ValueError("态度末句不互异")
        for case in group[1:]:
            if any(case[k] != first[k] for k in ("candidate", "kind", "source", "family", "split")) or case["dialogue"][:2] != first["dialogue"][:2]:
                raise ValueError("态度配对存在额外差异")
    for groups in split_items.values():
        split_sets = list(groups.values())
        if any(a & b for i, a in enumerate(split_sets) for b in split_sets[i + 1:]):
            raise ValueError("跨划分内容重复")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261127, help="确定样本洗牌顺序的种子")
    args = parser.parse_args()
    cases = build_cases(args.seed)
    data = (json.dumps({"cases": cases}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    manifest = {
        "description": "所有内容为原创虚构；标签来自合成规则，不是人工标注的自然对话。",
        "seed": args.seed,
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "case_count": len(cases),
        "split_counts": dict(Counter(c["split"] for c in cases)),
        "family_counts": dict(Counter(c["family"] for c in cases)),
        "generation_conditions": SPLITS,
        "label_definitions": {
            "source": "首先将候选原文作为待讨论内容明确提出的角色；引用和提出供讨论不等于赞同；后续复述不改变来源。",
            "attitude": {"accept": "用户当前明确认可候选内容。", "reject": "用户当前明确反对候选内容。", "query": "用户只询问候选的含义，且未表示接受或拒绝。", "unknown": "用户未表示接受或拒绝，也未就候选提问。"},
            "kind": {"request": "要求完成某项行动的句子。", "assertion": "陈述某项设定或事实的句子。", "proposal": "建议或提议某项行动的句子。"},
        },
        "pairing": {
            "pair_id": "每组两条，正文、候选与其他角色完全相同，仅首句角色不同，source 随之改变。",
            "attitude_pair_id": "每组四条，前两轮与候选完全相同，仅用户最后一句不同；可两两比较 attitude。",
        },
        "model_input": "仅 dialogue 和 candidate；标注、配对和家族字段不得作为模型输入。",
        "split_rule": "各划分使用不同场景、实体、值及完整句式模板；校准集独立。",
        "limitations": "模板化的角色连续发言和明确态度提示较为人工；句式仍有共同语言结构，不能保证泛化到自然对话。",
    }
    run_name = f"spora_evidence_axes_v2_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"
    run_dir = ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "cases.json").write_bytes(data)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"数据: {run_dir / 'cases.json'}")
    print(f"说明: {run_dir / 'manifest.json'}")
    print(f"条数: {len(cases)}；SHA-256: {manifest['dataset_sha256']}")


if __name__ == "__main__":
    main()
