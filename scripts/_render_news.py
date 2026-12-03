"""程序化渲染新闻播报风格信息图（模仿 eval/image/1.png、2.png 版式）。"""
from PIL import Image, ImageDraw, ImageFont
import os, json

W, H = 1672, 941
FB = "C:/Windows/Fonts/msyhbd.ttc"   # 微软雅黑粗体
FR = "C:/Windows/Fonts/msyh.ttc"     # 微软雅黑
FH = "C:/Windows/Fonts/simhei.ttf"   # 黑体

def f(path, size): return ImageFont.truetype(path, size)

def shadow_text(d, xy, text, font, fill, shadow=(0,0,0), off=3):
    x, y = xy
    d.text((x+off, y+off), text, font=font, fill=shadow)
    d.text((x, y), text, font=font, fill=fill)

def wrap(d, text, font, maxw):
    """按像素宽度换行。"""
    lines, cur = [], ""
    for ch in text:
        t = cur + ch
        if d.textlength(t, font=font) > maxw and cur:
            lines.append(cur); cur = ch
        else:
            cur = t
    if cur: lines.append(cur)
    return lines

def render(cfg, out):
    col, en, title, points, lead, ticker, time_s, accent = (
        cfg["column"], cfg["en"], cfg["title"], cfg["points"], cfg["lead"], cfg["ticker"], cfg["time"], cfg["accent"]
    )
    img = Image.new("RGB", (W, H), (6, 18, 44))

    # 主视觉区：优先用 AI 生成的无文字场景照片，裁剪铺满左侧区域
    bg_path = cfg.get("bg")
    if bg_path and os.path.exists(bg_path):
        bg = Image.open(bg_path).convert("RGB")
        # 裁剪到左侧区域比例
        target_ratio = 1080 / (H - 120)
        bw, bh = bg.size
        if bw / bh > target_ratio:
            nw = int(bh * target_ratio); left = (bw - nw) // 2
            bg = bg.crop((left, 0, left + nw, bh))
        else:
            nh = int(bw / target_ratio); top = (bh - nh) // 2
            bg = bg.crop((0, top, bw, top + nh))
        bg = bg.resize((1080, H - 120), Image.LANCZOS)
        img.paste(bg, (0, 0))
        # 深色蒙版，保证叠加的小标签可读
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0,0,1080,H-120], fill=(6,18,44,70))
    else:
        d = ImageDraw.Draw(img, "RGBA")
        for y in range(H):
            t = y / H
            d.line([(0,y),(W,y)], fill=(int(10+8*t), int(28+18*t), int(62+28*t), 255))
        for x in range(0, W, 60):
            d.line([(x,0),(x,H-120)], fill=(120,170,230,18), width=1)
        for y in range(0, H-120, 60):
            d.line([(0,y),(W,y)], fill=(120,170,230,18), width=1)
        cx, cy = 470, 400
        for r in (260, 210, 160):
            d.ellipse([cx-r,cy-r,cx+r,cy+r], outline=(*accent, 70), width=3)
        d.ellipse([cx-130,cy-130,cx+130,cy+130], fill=(*accent, 40), outline=(*accent, 120), width=2)
        mark = cfg["mark"]
        fm = f(FH, 150)
        bb = d.textbbox((0,0), mark, font=fm)
        d.text((cx-(bb[2]-bb[0])/2, cy-(bb[3]-bb[1])/2-20), mark, font=fm, fill=(235,245,255,230))
    # 主题小标签
    for i, lab in enumerate(cfg["tags"]):
        x = 60 + (i%2)*430; y = 150 + (i//2)*70
        d.rounded_rectangle([x,y,x+300,y+52], radius=8, fill=(12,40,80,220), outline=(*accent,180), width=2)
        d.text((x+16,y+11), lab, font=f(FR,26), fill=(220,235,255,255))

    # 右上角栏目印章
    bx, by = W-330, 24
    d.rounded_rectangle([bx,by,W-24,by+96], radius=10, fill=(10,32,72,245), outline=(*accent,220), width=2)
    d.text((bx+22,by+10), col, font=f(FH,44), fill=(255,255,255,255))
    d.rectangle([bx+18,by+64,bx+250,by+86], fill=(*accent,255))
    d.text((bx+26,by+64), en, font=f(FB,20), fill=(255,255,255,255))

    # 右侧 4 个编号要点卡片
    card_colors = [(36,90,170),(26,120,96),(96,58,150),(176,106,30)]
    for i, pt in enumerate(points[:4]):
        y = 150 + i*112
        d.rounded_rectangle([1080,y,W-24,y+100], radius=10, fill=(*card_colors[i],235))
        d.ellipse([1094,y+22,1142,y+70], fill=(255,255,255,235))
        d.text((1108,y+27), str(i+1), font=f(FB,30), fill=card_colors[i])
        for j, line in enumerate(wrap(d, pt, f(FR,24), W-24-1160)):
            d.text((1160,y+18+j*30), line, font=f(FR,24), fill=(255,255,255,255))

    # 底部导语条
    ly = 690
    d.rectangle([0,ly,1180,ly+60], fill=(14,40,86,255))
    d.rectangle([0,ly,12,ly+60], fill=(*accent,255))
    d.text((34,ly+12), lead, font=f(FR,30), fill=(225,238,255,255))

    # 大标题
    ty = 758
    d.rectangle([0,ty,W,ty+110], fill=(248,250,255,252))
    ftitle = f(FH, 62)
    shadow_text(d, (30,ty+16), title, ftitle, (12,30,70,255), shadow=(180,190,210,120), off=2)

    # 底部滚动条
    by2 = 872
    d.rectangle([0,by2,W,H], fill=(8,20,48,255))
    d.rectangle([0,by2,150,H], fill=(*accent,255))
    d.text((30,by2+18), time_s, font=f(FB,30), fill=(255,255,255,255))
    d.text((180,by2+20), ticker, font=f(FR,28), fill=(210,226,246,255))

    img.save(out, "PNG")
    print("saved", out)


TOPICS = [
 dict(column="科技前沿", en="TECH NEWS", title="智能终端新品发布会集中亮相",
      points=["新品聚焦：折叠屏与AI功能成为关注重点。","体验升级：端侧模型带来更快的响应速度。",
              "价格区间：多档位产品覆盖不同用户需求。","行业观察：厂商加速生态与应用场景布局。"],
      lead="多家厂商在同一天发布新一代智能终端产品", ticker="本台综合报道  |  新品覆盖手机与平板等多个品类",
      time="20:30", accent=(30,150,220), mark="AI", tags=["端侧模型 本地推理", "折叠屏 形态创新", "生态互联 场景覆盖", "快充续航 体验升级"]),
 dict(column="财经观察", en="BUSINESS", title="消费市场回暖带动服务行业增长",
      points=["数据向好：节假日消费规模稳步提升。","服务活跃：餐饮旅游订单数量明显增加。",
              "结构变化：体验型消费占比持续提高。","趋势判断：内需潜力有望进一步释放。"],
      lead="最新统计显示服务消费成为增长主要动力", ticker="本台综合报道  |  文旅与餐饮订单同步增长",
      time="19:45", accent=(210,150,30), mark="消", tags=["消费规模 稳步提升", "服务订单 明显增加", "体验消费 占比提高", "内需潜力 持续释放"]),
 dict(column="体育现场", en="SPORTS LIVE", title="城市马拉松赛事吸引万名跑者参与",
      points=["规模扩大：参赛人数较往年明显增长。","路线优化：赛道串联城市地标景观。",
              "保障完善：医疗与补给站点加密布置。","氛围热烈：沿途观众为跑者加油助威。"],
      lead="清晨的城市街道迎来一年一度的马拉松赛事", ticker="本台综合报道  |  赛事串联多个城市地标",
      time="08:15", accent=(40,170,120), mark="跑", tags=["参赛人数 再创新高", "赛道设计 串联地标", "医疗保障 全面升级", "沿途观众 热情助威"]),
 dict(column="文旅视窗", en="TRAVEL", title="暑期文旅市场持续升温",
      points=["客流增长：热门景区接待量稳步上升。","产品丰富：研学与夜游项目受到欢迎。",
              "服务提升：景区预约与导览更加便利。","消费带动：周边业态同步受益。"],
      lead="暑期出游需求释放 热门景区推出多样活动", ticker="本台综合报道  |  研学与夜游项目人气高涨",
      time="18:20", accent=(30,140,190), mark="旅", tags=["景区客流 稳步上升", "研学项目 受到欢迎", "预约导览 更加便利", "周边业态 同步受益"]),
 dict(column="汽车频道", en="AUTO NEWS", title="新能源汽车产品线加速更新",
      points=["新车密集：多款车型集中上市交付。","续航提升：电池技术实现阶段进步。",
              "智驾普及：辅助驾驶功能覆盖更广。","竞争加剧：厂商聚焦用户体验与服务。"],
      lead="多家车企在本季度集中推出新一代车型", ticker="本台综合报道  |  智能驾驶功能覆盖更多车型",
      time="21:10", accent=(200,70,60), mark="车", tags=["新车上市 集中交付", "电池技术 阶段进步", "辅助驾驶 覆盖更广", "用户体验 成为焦点"]),
 dict(column="健康生活", en="HEALTH", title="全民健身活动多点开花",
      points=["参与广泛：社区运动站点覆盖更多人群。","设施完善：公共健身空间持续增加。",
              "科学指导：专业教练提供公益课程。","理念普及：健康生活方式逐步深入。"],
      lead="社区健身站点 Extension 到更多居民身边", ticker="本台综合报道  |  公益健身课程受到欢迎",
      time="07:30", accent=(40,160,110), mark="健", tags=["社区站点 覆盖更广", "公共空间 持续增加", "公益课程 专业指导", "健康理念 逐步深入"]),
 dict(column="教育观察", en="EDUCATION", title="校园科普活动激发学生探索热情",
      points=["活动丰富：实验与互动项目集中开展。","视野拓展：前沿科技走进课堂。",
              "参与积极：学生动手实践热情高涨。","育人导向：培养创新思维与实践能力。"],
      lead="多所学校集中开展科技节与科普实践活动", ticker="本台综合报道  |  前沿科技走进校园课堂",
      time="16:40", accent=(90,90,200), mark="学", tags=["科普活动 集中开展", "前沿科技 走进课堂", "动手实践 热情高涨", "创新思维 重点培养"]),
 dict(column="影视文娱", en="CULTURE", title="暑期档影片类型更加多元",
      points=["题材丰富：动画与现实题材同步上映。","口碑向好：多部影片获得观众好评。",
              "观影升温：院线排片与上座率提升。","市场活跃：内容创新带动观影热情。"],
      lead="暑期档影片供给丰富 观众观影选择增多", ticker="本台综合报道  |  多部影片获得良好口碑",
      time="22:05", accent=(190,80,150), mark="影", tags=["题材丰富 同步上映", "口碑向好 观众认可", "排片增加 观影升温", "内容创新 带动市场"]),
]

if __name__ == "__main__":
    import sys
    only = set(int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else None
    for i, cfg in enumerate(TOPICS):
        num = i + 3
        if only and num not in only:
            continue
        bg = f"scripts/bg/{i+1}.png"
        cfg = {**cfg, "bg": bg if os.path.exists(bg) else None}
        render(cfg, f"eval/image/{num}.png")
