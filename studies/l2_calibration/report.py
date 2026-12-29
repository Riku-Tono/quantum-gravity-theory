"""Render the fixed reference study on Windows using ReportLab and Meiryo."""
import csv
import json
import os
from math import exp
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
OUT = HERE.parent.parent / "docs" / "pdf" / "l2_calibration_ja.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
s = json.loads((DATA/"summary.json").read_text(encoding="utf-8"))
def records(name):
    with (DATA/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
for font,name in [("R","meiryo.ttc"),("B","meiryob.ttc")]:
    pdfmetrics.registerFont(TTFont(font,str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/name)))
W,H = A4
c = canvas.Canvas(str(OUT),pagesize=A4,invariant=True)
c.setTitle("経路間隔の二乗に比例する環境相関の独立校正")
c.setAuthor("Quantum gravity theory | YY analysis")
ink="#102C40"
gray="#455F70"
teal="#006D68"
orange="#AF4A1C"
pale="#ECF6F4"
rule="#C6D9DD"
soft="#F1F5F8"
left,right=39,W-39
span=right-left
def txt(x,y,msg,sz=10,col=ink,bold=False,align="left",maxw=None):
    font = "B" if bold else "R"
    msg = str(msg)
    w = pdfmetrics.stringWidth(msg,font,sz)
    if maxw and w>maxw:
        sz *= maxw/w
        w = maxw
    missing = [v for v in msg if ord(v) not in pdfmetrics.getFont(font).face.charWidths]
    if missing:
        raise ValueError(missing)
    x -= w*{"left":0,"right":1,"center":.5}[align]
    if x+w>W-26 or x<26:
        raise ValueError((x,w,msg))
    c.setFillColor(HexColor(col))
    c.setFont(font,sz)
    c.drawString(x,H-y,msg)
def line(x,y,xx,yy,col=rule,width=.65,dash=()):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(width)
    c.setDash(dash)
    c.line(x,H-y,xx,H-yy)
    c.setDash()
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def lines(y,seq,x=left,sz=10.35,step=17,col=ink,maxw=span):
    for i,msg in enumerate(seq):
        txt(x,y+step*i,msg,sz,col,maxw=maxw)
def head(n,title,sub):
    rect(left,28,5,14,teal)
    txt(left+13,39,"重力と経路相関   /   L² 型の環境相関の独立校正",9.1,teal,True)
    txt(right,39,f"数値シミュレーション     {n:02}  /  03",8.65,gray,True,"right")
    line(left,53,right,53)
    txt(left,89,title,20.2,ink,True,maxw=span)
    txt(left,114,sub,10.4,gray,maxw=span)
    line(left,799,right,799)
    txt(left,818,"解析条件    質量 10⁻¹⁴ kg   /   保持時間 5 秒   /   基準の σ は 10 μm",8.3,gray)
    txt(right,818,"実機データは未使用",8.3,teal,True,"right")
def section(y,name):
    txt(left,y,name,13,ink,True)
def box(y,h,title,body):
    rect(left,y,span,h,pale)
    rect(left,y,3,h,teal)
    txt(left+13,y+21,title,11.15,teal,True,maxw=span-24)
    lines(y+41,body,left+13,10,16,ink,span-25)
def table(y,widths,labels,data,highlight=None,dy=24):
    widths = [span*i/sum(widths) for i in widths]
    for i,row in enumerate([labels]+data):
        top = y+dy*i
        if not i or i==highlight:
            rect(left,top,span,dy,soft if not i else pale)
        line(left,top+dy,right,top+dy)
        x=left
        for j,(msg,w) in enumerate(zip(row,widths)):
            txt(x+7 if j==0 else x+w-7,top+dy*.67,msg,9.25 if not i else 10.05,
                teal if i==highlight else gray if not i else ink,
                not i or i==highlight,"left" if j==0 else "right",w-13)
            x+=w


fixed=s["fixed"]
random=s["random"]
std=records("stationary.csv")
profile=records("profile.csv")
edges=records("edges.csv")
schedule={int(r["m"]):r for r in records("schedule.csv")}
cov=records("coverage.csv")
def fmt(x,n=2):
    return f"{100*float(x):.{n}f}%"
def tag(b):
    return "達成" if b else "保留"
def vals(row):
    return [fmt(row[k],3) for k in ("fp_upper","power_lower","accuracy_lower")]+[tag(row["passed"])]
def micro(x):
    return f"{float(x)*1e6:+.0f}".replace("-","−")
def window(r):
    return f'{int(r["additional_windows"]):,}'
def cover(m,neg,k="lower"):
    return min(float(r[k]) for r in cov if int(r["m"])==m and float(r["neg"])==neg)
def nominal(neg,bias):
    return max(int(r["extra_windows"]) for r in std if float(r["neg_A"])==neg and float(r["reserve"])==bias)
def riskplot(center,title,field,level,lo,hi,marks,xlo,xhi):
    xl=center-88
    xr=center+108
    yt,yb=420,551
    xx=lambda v:xl+(v-xlo)/(xhi-xlo)*(xr-xl)
    yy=lambda v:yb-(v-lo)/(hi-lo)*(yb-yt)
    txt(center+5,403,title,10.35,ink,True,"center")
    rect(xl,yt,xr-xl,yy(level)-yt,pale)
    for label in marks:
        y=yy(label)
        line(xl,y,xr,y,teal if label==level else rule,.7,(3,2) if label==level else ())
        txt(xl-4,y+3,f"{label:g}%",8.1,gray,align="right")
    for a in np_lin(xlo,xhi):
        x=xx(a)
        txt(x,567,f"{a:+.0f}".replace("-","−") if a else "0",8.4,gray,align="center")
    for sigma,col in [(10.0,"#658DA6"),(10.1,teal),(9.9,orange)]:
        points=[]
        grid=sorted(set(float(r["residual"]) for r in profile if float(r["sigma"])==sigma))
        for t in grid:
            v=100*min(float(r[field]) for r in profile if float(r["sigma"])==sigma and float(r["residual"])==t)
            if xlo-.001<=t*1.e6<=xhi+.001:
                points.append((xx(t*1e6),yy(v)))
        c.saveState()
        area=c.beginPath()
        area.rect(xl,H-yb,xr-xl,yb-yt)
        c.clipPath(area,stroke=0)
        for a,b in zip(points,points[1:]):
            line(*a,*b,col,1.75)
        c.restoreState()
    line(xl,yb,xr,yb,gray)
def np_lin(a,b):
    return [a+(b-a)*i/4 for i in range(5)]

head(1,"L² 型の残留相関をどこまで抑えるか","本測定 700 万回、通常校正 30 万窓、100 周期。A は経路間隔 5.5 μm、B は 7.75 μm。")
box(135,83,"推奨する残差の目標は A 換算で −0.00015 ～ +0.00053 s⁻¹",[
    "3 条件の判定には追加 1,800 窓で届いた。残差そのものを上の範囲に 95% 以上収めるには、",
    "補助測定と対照を各周期 150 窓ずつ追加する。合計 30,000 窓で、切り替えを含めて 45 時間増える。"])
section(253,"固定した残差での判定")
table(267,[126,92,93,102,68],["残差 A / 10⁻⁶ s⁻¹","誤検出上限","検出力下限","σ 精度下限","判定"],
      [[micro(r["value"]) if r["value"] else "0",*vals(r)] for r in fixed],2,23)
lines(431,["目標は左から 5% 以下、90% 以上、95% 以上。σ 精度は推定値が真値の ±1% 以内に入った割合。",
           "各列は σ と補正前の相関率の組み合わせ 9 通りで最も厳しい片側限界。保留は達成の確認に至らず。"],sz=9.7,step=16)
section(488,"独立校正の回数まで含めた判定")
table(502,[118,81,82,83,87,50],["追加校正窓","総日数","誤検出上限","検出力下限","σ 精度下限","判定"],
      [[window(schedule[r["value"]]),f'{float(schedule[r["value"]]["days"]):.2f}',*vals(r)] for r in random],2,23)
lines(666,["毎回、補助測定の推定値を用いて相関を補正。全 90 ケースの 3 指標をまとめて同時信頼水準 95% で判定。",
           "σ は 9.9、10.0、10.1 μm。A の補正前の相関率は −0.00075、0、+0.00075 s⁻¹ の 3 点。",
           "各相関率で順に 32 万、21 万、21 万反復。3 種の σ は装置履歴を共有。連続域の保証はない。"],sz=9.65,step=16)
line(left,725,right,725)
txt(left,748,"適用条件",10.4,teal,True)
lines(769,["信号から独立に対象成分を測れると仮定した。実機での分離能力とセンサーの固定ずれは未確認。"],sz=9.7)
c.showPage()

head(2,"正負で異なる許容限界","残差 r = 真の相関率 − 独立校正の推定値。数値はすべて A 換算、単位は 10⁻⁶ s⁻¹。")
section(150,"点推定が最初に目標を外れる位置")
def pair_label(r):
    return f"{micro(r[0])} ～ {micro(r[1])}"
def lookup(v,w):
    return sorted(float(r["estimate_A"]) for r in edges if float(r["raw"])==v and float(r["sigma"])==w)
table(167,[100,129,129,129],["補正前の相関率","σ = 9.9 μm","σ = 10.0 μm","σ = 10.1 μm"],
      [[micro(v) if v else "0"]+[pair_label(lookup(v,w)) for w in s["sigma"]] for v in s["raw"]],dy=25)
lines(292,["各行の値は同一の模擬観測にさまざまな補正量を与え、境界を線形補間した探索値。負側は検出力の",
           "変化が緩く推定がぶれやすい。表の境界そのものには同時信頼限界での合格を適用していない。"],sz=9.85,step=16)
section(350,"負側は移動検出力、正側は σ 精度が制約になる")
for i,(v,col) in enumerate([(9.9,orange),(10.0,"#658DA6"),(10.1,teal)]):
    x=left+26+i*165
    line(x,372,x+18,372,col,2)
    txt(x+23,376,f"σ = {v:.1f} μm",9.25,col,True)
riskplot(left+115,"負の残差と移動検出力","power",90,88.7,93,[89,90,91,92,93],-600,0)
riskplot(right-119,"正の残差と σ 精度達成率","accuracy",95,89,100.5,[90,95,100],425,625)
lines(597,["横軸は A 換算の残差 r（10⁻⁶ s⁻¹）。線は各 σ に対して補正前の相関率 3 点のうち最も低い値。",
           "薄緑が目標を満たす領域。補正前の相関率によって、本測定での二項計数の分散も変化する。"],sz=9.8,step=16)
box(642,114,"全 75 点を追加で同時評価し、−150 ～ +545 の 31 点で 3 条件を確認",[
    "75 点 × 9 条件 × 3 指標をまとめて 95% 同時補正。隣の −175 と +550 では達成を確認できなかった。",
    "追加窓数の設計では、先に決めた −150 ～ +530 を採用。この範囲の B 換算は約 −298 ～ +1,052。",
    "これらは離散点の結果。検証した点の間にあるすべての値での保証はない。"])
c.showPage()

head(3,"残差を 95% 以上の確率で目標内にするには","100 周期の各回に、対象成分を拾う測定と、対象成分を遮った対照を同数ずつ追加した。")
section(152,"補助測定だけで残差を抑えられる確率")
def covrow(m):
    r=schedule[m]
    return [str(m),window(r),f'{float(r["extra_h"]):.2f} h',fmt(cover(m,-.00015,"coverage")),fmt(cover(m,-.00015))]
table(170,[110,89,82,95,106],["各群の窓数 / 周期","合計追加窓","追加時間","範囲内の率","同時下限"],
      [covrow(m) for m in (8,9,10,150,320)],4,24)
lines(339,["範囲は A 換算で −0.00015 ～ +0.00053 s⁻¹。補正前の相関率 3 点で最も低い値を示す。",
           "同時下限は目標範囲 3 通り、補正前の 3 点、回数 6 通りの計 54 比較で片側 95% に補正した。"],sz=9.75,step=16)
box(380,97,"校正だけの追加試験では、27,000 窓で範囲内の割合の下限が 95.21%",[
    "背景一定での計算では、最も厳しい条件で 26,000 窓が目安。ドリフト込みの追加試験では、",
    "26,000 窓の下限は 94.86%、27,000 窓で 95.21%。10 条件を各 18 万反復し、両側限界を同時補正。",
    "3 指標と残差の両方をシミュレーションで確認した 30,000 窓案は、通常校正込みで計 330,000 窓。"])
section(510,"独立校正を成立させるための仮定")
lines(534,["A 右に DP 信号を拾わない補助センサーを置く。対照では対象成分だけを除き、他の成分は維持する。",
           "各周期の B 右の後に両群を直列で測る。測る順序は毎周期入れ替え、次の周期の前に再安定化する。",
           "両群の位相共分散の差を 2T で割って補正量を推定する。B には同じ値の (7.75 / 5.5)² 倍を適用。",
           "保持時間 T は 5 秒。各ブロックの切り替えは 60 秒。冷却や再準備に要する追加時間は未算入。",
           "装置の 4 種のドリフトは各 3% / √日。対象の L² 係数は左右で同一、かつ全期間一定と仮定した。"],sz=9.7,step=17)
section(646,"回数を増やしても残る課題")
lines(669,["補助センサーに一定の偏りがあると、精度を保つための窓数が増える。背景一定の同じ計算では、",
           "±0.00005 s⁻¹ の偏りを見込むと必要数は 26,000 窓から 58,200 窓になる。",
           "対象成分を遮った対照が作れない場合、補助測定だけでは未知成分と背景を分離できない。",
           "実機では選択的な遮断、配置間の倍率、長期間の固定ずれを信号と独立に検証する必要がある。"],sz=9.7,step=17)
line(left,746,right,746)
txt(left,769,"数値は仮定したセンサーと環境での計画値。実測による環境相関の上限は未確定。",10.0,teal,True,maxw=span)
c.showPage()
c.save()
print(OUT)
