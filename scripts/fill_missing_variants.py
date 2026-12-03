"""把事件库里弹药不足 10 条的事件补全到 10 条（仅增补，不改其它字段、不删事件）。"""

from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 20261103
random.seed(SEED)

OUT = Path(__file__).resolve().parent.parent / "eval" / "hot_event_opinion_variants_500.json"

TEMPLATES = [
    "{k}近期引发关注，讨论集中在真实体验与落地效果。",
    "围绕{k}，公众更关心它带来的实际影响，而非单纯的营销热度。",
    "{k}的热度背后，是用户需求与供给升级的共同作用。",
    "不少人关注{k}，其实更该看它是否真的解决了使用痛点。",
    "{k}正在从话题走向日常，适用边界值得想清楚。",
    "关于{k}，不同群体的看法差异明显，理性看待更重要。",
    "{k}走红后，常被拿来和同类产品、同类活动反复比较。",
    "{k}能否留住用户，关键看核心体验是否过硬。",
    "讨论{k}时，结合自身需求判断比盲目跟风更靠谱。",
    "{k}的变化，正在悄悄改变一部分人的选择与习惯。",
    "对于{k}，专业视角和大众感受之间往往存在落差。",
    "{k}的热度若能转化为长期价值，才算真正立住。",
    "与其追逐{k}的流量，不如看清它到底解决了什么问题。",
    "{k}引发讨论，也提醒我们关注背后的产业与服务逻辑。",
]


def fill(topic: str, n: int = 10) -> list[str]:
    pool = [t.format(k=topic) for t in TEMPLATES]
    if len(pool) <= n:
        return pool
    return random.sample(pool, n)


def main() -> None:
    data = json.loads(OUT.read_text(encoding="utf-8"))
    fixed = 0
    for e in data:
        variants = e.get("opinion_variants") or []
        if len(variants) < 10:
            base = list(variants)
            topic = e.get("event_title") or e.get("event_summary", "")
            extra = fill(topic, 10)
            for x in extra:
                if x not in base:
                    base.append(x)
                if len(base) >= 10:
                    break
            e["opinion_variants"] = base[:10]
            fixed += 1
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"补全弹药事件数={fixed}  现总数={len(data)}")


if __name__ == "__main__":
    main()
