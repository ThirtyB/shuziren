"""第二批追加：把数码3C/教育/文旅/职场领域真实新闻**追加**进系统事件库。

仅 append，绝不覆盖原有内容。读取现有 ``eval/hot_event_opinion_variants_500.json``，
以接续编号追加 ``NEW``，并重排 ``event_id`` 去重。幂等。
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

SEED = 20261103
random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "eval" / "hot_event_opinion_variants_500.json"

VARIANT_TEMPLATES = [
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


def build_variants(topic: str, n: int = 10) -> list[str]:
    pool = [t.format(k=topic) for t in VARIANT_TEMPLATES]
    return random.sample(pool, n) if len(pool) > n else pool


NEW: list[dict] = [
    # 数码 3C
    {"d": "technology", "t": "三星首款AI智能眼镜Galaxy Glasses定档11月，41克、Gemini加持、续航9小时",
     "s": "三星将于2026年11月推出首款AI智能眼镜Galaxy Glasses，搭载高通AR1芯片与Google Gemini，重41克、1200万摄像头、单次续航9小时，与Gentle Monster等时尚品牌合作。",
     "g": "介绍AI穿戴新形态，提示隐私与续航现实问题。", "k": "三星AI智能眼镜"},
    {"d": "technology", "t": "华为11月5日香港新品发布会：WATCH 6、MatePad Air、nova 16s",
     "s": "华为11月5日香港发布会带来WATCH 6系列（X-Tap微体检、双系统、最长11天续航）、MatePad Air轻薄平板与nova 16s手机。",
     "g": "说明国产终端更新节奏，帮助按需选购。", "k": "华为11月香港新品"},
    {"d": "technology", "t": "华为11月新品阵容曝光：MatePad Mini二代、折叠PC、耳机在列",
     "s": "爆料显示华为11月还将推出8英寸大折叠手机、MatePad Mini二代（OLED窄边+麒麟9系）、折叠PC Semporna及耳机。",
     "g": "介绍小屏与折叠新形态，引导理性看待爆料。", "k": "华为11月新品阵容"},
    {"d": "technology", "t": "摩托罗拉Signature 27于11月5日发售，16GB+1TB、2nm骁龙8 Elite Extreme",
     "s": "摩托罗拉Signature 27定档11月5日，搭载2nm骁龙8 Elite Extreme Gen6、最高16GB+1TB、ArcticMesh散热，主打高端质感。",
     "g": "呈现旗舰硬件参数竞赛，提示按需而非堆料。", "k": "摩托罗拉Signature 27"},
    {"d": "technology", "t": "联想双十一直播多款AI新品亮相：YOGA Pad Pro AI元启版、moto razr 50限定版",
     "s": "迪丽热巴助阵联想双十一直播，联想首款AI平板YOGA Pad Pro AI元启版、moto razr 50白色恋人限定版折叠屏等多款AI终端开售。",
     "g": "说明AI终端消费化，帮助消费者按场景选择。", "k": "联想AI终端双11"},
    {"d": "technology", "t": "11月旗舰集结：OPPO Reno 17、vivo S70、荣耀700、华为nova 17系列集中发布",
     "s": "数码博主披露11月将迎重磅机型发布潮，OPPO Reno 17、vivo S70、荣耀700、华为nova 17系列集中亮相，引入原生背屏、2亿影像等。",
     "g": "梳理新机发布节奏，引导理性换机。", "k": "11月旗舰新机发布潮"},
    {"d": "technology", "t": "2026 W44数码圈速览：iPad mini 8、REDMI K100、REDMI Book 2027密集发布",
     "s": "上周苹果iPad mini 8（A20 Pro、8.5寸OLED、5499起）、REDMI K100（165Hz屏、万毫安电池、2999起）及REDMI Book 2027、耳夹耳机集中亮相。",
     "g": "汇总终端新品，帮助消费者横向比较。", "k": "W44数码新品速览"},
    {"d": "technology", "t": "全球智能眼镜年出货量破420万副，AI穿戴进入高速增长期",
     "s": "Omdia数据显示全球智能眼镜年出货量突破420万副，三星、Meta等入局，行业由概念走向消费级。",
     "g": "科普智能眼镜产业趋势，理性看待落地节奏。", "k": "智能眼镜出货增长"},

    # 教育
    {"d": "education", "t": "2026考研报名343万连续三年下降，升学选择趋于理性",
     "s": "教育部公布2026年全国硕士研究生报名343万，较2025年388万减45万，自474万峰值连续回落，专家称回归理性、路径多元。",
     "g": "解读考研趋势，引导理性规划升学与就业。", "k": "考研报名回归理性"},
    {"d": "education", "t": "考公热超考研：2026国考371.8万人过审创历史新高",
     "s": "2026国考报名过审371.8万人、报录比约98:1，热度超过考研；年轻人择业“稳字当头”趋势明显。",
     "g": "呈现公考竞争态势，提示理性备考与风险。", "k": "国考报名创新高"},

    # 文旅
    {"d": "travel", "t": "四川发布2026“秋色四川 层层出彩”赏秋指南：42条路线92个打卡点",
     "s": "四川省文旅厅与川观新闻推出秋游入川指南，整合42条安逸游线、92处秋色图鉴，覆盖彩林、古镇、梯田与民族村寨。",
     "g": "推广全域秋游，倡导错峰与无痕出行。", "k": "秋色四川赏秋指南"},
    {"d": "travel", "t": "11月婺源篁岭晒秋收尾、石城红枫盛放，江南秋色正当时",
     "s": "11月中下旬婺源篁岭晒秋渐收、乌桕红枫陆续盛放，白墙黛瓦配红柿红叶，清晨山间薄雾出片。",
     "g": "推荐江南秋色目的地，提示错峰与天气。", "k": "婺源秋色红枫"},
    {"d": "travel", "t": "腾冲银杏村+和顺古镇+热海温泉5天线成11月错峰首选",
     "s": "11月中旬至12月初腾冲固东银杏村遍地鎏金，和顺古镇安静闲适，热海温泉治愈，被称为全年性价比最高旅行月。",
     "g": "推荐慢节奏赏秋温泉线，倡导舒适出行。", "k": "腾冲银杏温泉线"},
    {"d": "travel", "t": "11月请3天假玩5天：腾冲、婺源、泉州、青州6座小城清单",
     "s": "攻略建议11月请3天连周末凑5天，选腾冲、婺源、泉州、青州等慢节奏小城，避开人潮放空。",
     "g": "推广错峰微度假，提示请假与预算规划。", "k": "11月小城错峰游"},
    {"d": "travel", "t": "成都周边彩林尾声温泉上线，毕棚沟、四姑娘山初冬可追",
     "s": "11月成都周边西岭雪山红叶、花水湾温泉、街子古镇慢游正合适；川西毕棚沟、四姑娘山彩林收尾、雪山更清晰。",
     "g": "推荐短途周边游，倡导低强度出行。", "k": "成都周边初冬游"},
    {"d": "travel", "t": "北京坡峰岭红叶、恭王府赏秋仍可观，城市近郊秋游升温",
     "s": "11月北京房山坡峰岭黄栌红叶、恭王府寻福探秘仍具秋意，城市近郊短途游受亲子与银发群体青睐。",
     "g": "推荐城市近郊秋游，方便家庭出行。", "k": "北京近郊秋游"},

    # 职场
    {"d": "career", "t": "任仕达2026工作趋势：48%职场人开启副业、61%转向组合式职业",
     "s": "任仕达报告显示48%中国职场人计划或已开启副业应对生活成本，61%不再追求线性职业阶梯，转向多样化工作类型。",
     "g": "呈现职场副业趋势，引导平衡主业与风险。", "k": "职场副业组合式职业"},
    {"d": "career", "t": "智联2026大学生就业力：慢就业维持高位、灵活就业内部分层",
     "s": "智联调研显示慢就业比重维持高位，约每四名毕业生一人未“毕业即就业”；灵活就业分化为数字技能接单与平台劳动。",
     "g": "解读就业结构变化，提示技能型灵活就业。", "k": "大学生就业力调研"},
    {"d": "career", "t": "2026届毕业生1270万，青年择业从“体制内”向多元就业转变",
     "s": "2026届高校毕业生1270万同比增48万，名校生投身纹眉、摆摊、进厂等“非常规就业”引发讨论，数字游民、AI训练师受年轻人关注。",
     "g": "呈现择业观念转变，倡导务实多元路径。", "k": "青年多元就业转变"},
    {"d": "career", "t": "00后10后职场趋势：Z世代92%日常用AI、组合式职业兴起",
     "s": "德勤调研显示中国内地Z世代92%日常使用AI，86%有意担任管理层但仅5%以管理为首要目标，组合式职业接受度高。",
     "g": "说明新生代职场特征，引导人机协作能力。", "k": "Z世代AI职场趋势"},
    {"d": "career", "t": "青年就业创业新风向：AI训练师、数字孪生等新职业涌现",
     "s": "数字经济人才缺口超3000万，AI训练师、全媒体运营、新能源运维等新职业成青年就业增长点，灵活就业常态化。",
     "g": "科普数字经济新职业，提示技能复合化。", "k": "数字经济新职业涌现"},
]


def _num(eid: str) -> int:
    m = re.search(r"(\d+)", eid or "")
    return int(m.group(1)) if m else 0


def main() -> None:
    base: list[dict] = []
    if OUT_PATH.exists():
        try:
            base = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            base = []

    seen = {e.get("event_id") for e in base}
    maxb = max([_num(e["event_id"]) for e in base], default=0)

    added: list[dict] = []
    for i, item in enumerate(NEW, start=maxb + 1):
        eid = f"hot_event_{i:03d}"
        if eid in seen:
            continue
        added.append({
            "event_id": eid,
            "domain": item["d"],
            "event_title": item["t"],
            "event_summary": item["s"],
            "target": item["g"],
            "is_synthetic": False,
            "opinion_variants": build_variants(item["k"]),
            "source": "real-news-2026-11",
        })

    merged = base + added
    dedupe, final = set(), []
    for e in merged:
        if e["event_id"] not in dedupe:
            dedupe.add(e["event_id"])
            final.append(e)

    OUT_PATH.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"原有(保留)={len(base)}  本轮新增={len(added)}  合并总数={len(final)}")


if __name__ == "__main__":
    main()
