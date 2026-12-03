"""生成 8 张无文字场景照片作为新闻信息图主视觉背景。"""
import sys, io, json, subprocess, time, os
import requests
from PIL import Image

SKILL = r"c:\Users\16389\.vscode\extensions\tencent-cloud.coding-copilot-4.12.39997873\out\extension\builtin\buddy-multimodal-generation\scripts\buddy-cloud.py"
TOKEN = sys.argv[1] if len(sys.argv) > 1 else ""
BGDIR = "scripts/bg"
os.makedirs(BGDIR, exist_ok=True)

# 纯场景 prompt：强调无任何文字/标识，留出左侧主视觉空间
PROMPTS = [
 "真实新闻摄影，科技产品发布会现场，舞台上展示智能手机，观众席人群，蓝紫色舞台灯光，景深自然，无任何文字无任何标识，16:9横幅摄影",
 "真实新闻摄影，繁华商业步行街，购物中心橱窗与人流，温暖的傍晚光线，城市生活氛围，画面清晰，无任何文字无任何招牌文字，16:9横幅摄影",
 "真实新闻摄影，城市马拉松赛事，大量跑者在街道上奔跑，拱门与观众，清晨阳光，动感瞬间，无任何文字无任何标语，16:9横幅摄影",
 "真实新闻摄影，著名旅游景区山水风光，游客在栈道上游览拍照，蓝天白云，自然光线，无任何文字无任何招牌，16:9横幅摄影",
 "真实新闻摄影，现代化汽车展厅，多台新能源汽车陈列，流线型展台，参观者围观，明亮灯光，无任何文字无任何车标文字，16:9横幅摄影",
 "真实新闻摄影，城市公园内市民晨练，跑步与健身器材区，绿树与阳光，健康生活氛围，无任何文字无任何标识，16:9横幅摄影",
 "真实新闻摄影，现代化校园科学实验室，学生围坐实验台操作仪器，明亮教室，求知氛围，无任何文字无任何标牌，16:9横幅摄影",
 "真实新闻摄影，电影院大厅与海报展示墙，观众排队入场，暖色灯光，现代娱乐氛围，无任何文字无任何海报文字，16:9横幅摄影",
]

def make(i):
    out = f"{BGDIR}/{i+1}.png"
    if os.path.exists(out):
        print(f"[bg{i+1}] 已存在跳过", flush=True); return True
    prompt = PROMPTS[i]
    for attempt in range(15):
        try:
            cp = subprocess.run([sys.executable, SKILL, "image", prompt, "--token", TOKEN],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            s = cp.stdout or ""; a,b = s.find("{"), s.rfind("}")
            if a<0 or b<0: raise RuntimeError("no json")
            data = json.loads(s[a:b+1]); urls = data.get("result_url") or []
            if not urls:
                raw = data.get("raw_result", {}); msg = raw.get("error","") if isinstance(raw,dict) else str(raw)
                if "concurrent" in msg.lower() or "slot" in msg.lower():
                    print(f"[bg{i+1}] 并发满，退避 35s", flush=True); time.sleep(35); continue
                raise RuntimeError(msg[:120])
            r = requests.get(urls[0], timeout=60); r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            img.save(out, "PNG")
            print(f"[bg{i+1}] OK {out} {img.size}", flush=True)
            return True
        except Exception as ex:
            print(f"[bg{i+1}] 失败({attempt+1}): {ex}", flush=True); time.sleep(25)
    return False

ok = 0
for i in range(len(PROMPTS)):
    if make(i): ok += 1
    time.sleep(18)
print(f"\n背景图完成 {ok}/{len(PROMPTS)}")
