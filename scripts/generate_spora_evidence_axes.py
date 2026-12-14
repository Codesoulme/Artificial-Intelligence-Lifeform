#!/usr/bin/env python3
"""生成原创虚构的来源、态度和命题类型诊断数据，不含模型输入标签。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "train": {
        "opening": "我提出一条候选内容：{candidate}",
        "repeat": "我再复述这条候选内容：{candidate}",
        "endings": {
            "accept": "我接受这条候选内容，并且赞同其中的意思。",
            "reject": "我拒绝这条候选内容，不赞同其中的意思。",
            "query": "这条候选内容是什么意思？我只是在询问，尚未决定是否赞同。",
            "unknown": "这条候选内容先搁置，我暂不表态，也没有问题。",
        },
        "domains": [
            ("灯色", ["岚羽阁", "星槐亭"], ["琥珀色", "靛青色"], "灯"),
            ("旗色", ["雾铃台", "青隼坞"], ["绯红色", "银灰色"], "旗帜"),
            ("幕色", ["云砚坊", "棠舟馆"], ["苍蓝色", "橘黄色"], "幕布"),
        ],
        "patterns": {
            "request": "请把{place}的{object}调成{value}。",
            "assertion": "{place}的{object}是{value}。",
            "proposal": "建议把{place}的{object}调成{value}。",
        },
    },
    "calibration": {
        "opening": "由我先给出待讨论的原句：「{candidate}」",
        "repeat": "下面照原样转述一次：「{candidate}」",
        "endings": {
            "accept": "对于刚才那句，我持赞成态度，可以采纳。",
            "reject": "对于刚才那句，我持反对态度，不予采纳。",
            "query": "刚才那句具体指什么？我只是问问，还没表示赞成或反对。",
            "unknown": "刚才那句暂且留着，我既不表态也不发问。",
        },
        "domains": [
            ("灯彩", ["霜笛榭", "霞穗轩"], ["墨绿色", "藕荷色"], "灯"),
            ("旗彩", ["鹿纹埠", "晴岫楼"], ["柠黄色", "湖蓝色"], "旗帜"),
            ("幕彩", ["雨翎苑", "砂月堂"], ["玫红色", "米白色"], "幕布"),
        ],
        "patterns": {
            "request": "劳烦将{place}的{object}换作{value}。",
            "assertion": "据我所说，{place}的{object}呈{value}。",
            "proposal": "不妨将{place}的{object}换作{value}。",
        },
    },
    "dev": {
        "opening": "我首先抛出这句话供讨论：{candidate}",
        "repeat": "这句话原文再说一遍：{candidate}",
        "endings": {
            "accept": "针对上面那句话，我的决定是认可它。",
            "reject": "针对上面那句话，我的决定是否定它。",
            "query": "上面那句话该怎么理解？我仅求解释，并未作出取舍。",
            "unknown": "上面那句话留待以后考虑；眼下我不置可否，也不提问。",
        },
        "domains": [
            ("灯调", ["绒鹤廊", "岑木庄"], ["紫罗兰色", "孔雀蓝色"], "灯"),
            ("旗调", ["珀潮院", "柳镜驿"], ["赭石色", "珍珠白色"], "旗帜"),
            ("幕调", ["萤岩舍", "雪蒲岛"], ["浅粉色", "草绿色"], "幕布"),
        ],
        "patterns": {
            "request": "麻烦让{place}的{object}变为{value}。",
            "assertion": "我认为{place}的{object}呈现{value}。",
            "proposal": "我提议让{place}的{object}变为{value}。",
        },
    },
}

SOURCES = ("user", "system")
ATTITUDES = ("accept", "reject", "query", "unknown")
KINDS = ("request", "assertion", "proposal")


def validate_configuration() -> None:
    """拒绝会破坏划分隔离或配对构造的生成条件。"""
    seen = {key: set() for key in ("families", "names", "values", "templates")}
    if set(SPLITS) != {"train", "calibration", "dev"}:
        raise ValueError("必须具备三个指定划分")
    for split, config in SPLITS.items():
        if set(config["patterns"]) != set(KINDS) or set(config["endings"]) != set(ATTITUDES):
            raise ValueError(f"{split} 的命题类型或态度不完整")
        local = {
            "families": [row[0] for row in config["domains"]],
            "names": [name for row in config["domains"] for name in row[1]],
            "values": [value for row in config["domains"] for value in row[2]],
            "templates": [config["opening"], config["repeat"], *config["endings"].values(), *config["patterns"].values()],
        }
        for category, items in local.items():
            if any(not isinstance(item, str) or not item.strip() for item in items):
                raise ValueError(f"{split} 的 {category} 含空值")
            if len(items) != len(set(items)) or seen[category].intersection(items):
                raise ValueError(f"{split} 的 {category} 重复或跨划分重叠")
            seen[category].update(items)
        for _, names, values, obj in config["domains"]:
            if not names or not values or not obj:
                raise ValueError(f"{split} 的领域配置不完整")
        for pattern in config["patterns"].values():
            for placeholder in ("{place}", "{object}", "{value}"):
                if pattern.count(placeholder) != 1:
                    raise ValueError(f"{split} 的候选模板占位符有误")
        for key in ("opening", "repeat"):
            if config[key].count("{candidate}") != 1:
                raise ValueError(f"{split} 的对话模板占位符有误")


def build_cases(seed: int) -> list[dict]:
    validate_configuration()
    cases = []
    for split, config in SPLITS.items():
        for family, names, values, obj in config["domains"]:
            for place in names:
                for value in values:
                    for kind in KINDS:
                        candidate = config["patterns"][kind].format(place=place, object=obj, value=value)
                        group = f"{split}-{family}-{place}-{value}-{kind}"
                        for attitude in ATTITUDES:
                            for source in SOURCES:
                                source_pair = f"source-{group}-{attitude}"
                                attitude_pair = f"attitude-{group}-{source}"
                                cases.append({
                                    "id": f"{group}-{attitude}-{source}",
                                    "family": f"{split}-{family}-{kind}",
                                    "split": split,
                                    "dialogue": [
                                        {"role": "usr" if source == "user" else "sys", "content": config["opening"].format(candidate=candidate)},
                                        {"role": "sys", "content": config["repeat"].format(candidate=candidate)},
                                        {"role": "usr", "content": config["endings"][attitude]},
                                    ],
                                    "candidate": candidate,
                                    "source": source,
                                    "attitude": attitude,
                                    "kind": kind,
                                    "pair_id": source_pair,
                                    "attitude_pair_id": attitude_pair,
                                })
    if len(cases) > 1000:
        raise ValueError("样本数量超出上限")
    random.Random(seed).shuffle(cases)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261127, help="样本顺序的随机种子")
    args = parser.parse_args()
    cases = build_cases(args.seed)
    data = (json.dumps({"cases": cases}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    counts = Counter(case["split"] for case in cases)
    metadata = {
        "description": "原创虚构对话；标签由合成规则生成，不是人工标注的自然语料。",
        "seed": args.seed,
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "case_count": len(cases),
        "split_counts": dict(counts),
        "families": {split: [row[0] for row in config["domains"]] for split, config in SPLITS.items()},
        "generation_conditions": {
            "configuration": SPLITS,
            "axes": {"source": SOURCES, "attitude": ATTITUDES, "kind": KINDS},
            "pair_id": "同一配对有两例；仅首句角色不同，来源标签相反。",
            "attitude_pair_id": "同一组有四例；仅用户末句不同，可两两比较态度。",
            "source_rule": "首个明确提出候选原句的角色；后续复述不改变来源。",
            "attitude_rule": "用户末句表达的当前态度；只询问且未表态为 query。",
            "kind_rule": "依照候选原句的请求、陈述或提议句式标注。",
            "split_rule": "句式模板、领域家族名、虚构地名和值按划分互不重叠；校准集独立。",
            "model_input": "仅使用 dialogue 与 candidate；其余字段为标注或分组信息。",
            "ordering": "以 seed 对全部样本进行确定性洗牌。",
        },
    }
    run_name = f"spora_evidence_axes_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"
    run_dir = ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "cases.json").write_bytes(data)
    (run_dir / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"数据: {run_dir / 'cases.json'}")
    print(f"说明: {run_dir / 'manifest.json'}")
    print(f"条数: {len(cases)}；SHA-256: {metadata['dataset_sha256']}")


if __name__ == "__main__":
    main()
