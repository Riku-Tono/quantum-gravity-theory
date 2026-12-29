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
OUT = HERE.parent.parent / "docs" / "pdf" / "sigma_zero_ja.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
s = json.loads((DATA/"summary.json").read_text(encoding="utf-8"))
def records(name):
    with (DATA/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
for font,name in [("R","meiryo.ttc"),("B","meiryob.ttc")]:
    pdfmetrics.registerFont(TTFont(font,str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/name)))
W,H = A4
c = canvas.Canvas(str(OUT),pagesize=A4,invariant=True)
c.setTitle("相関の符号反転から DP 正則化幅を推定する")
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
    txt(left+13,39,"重力と経路相関   /   正則化幅の推定",9.1,teal,True)
    txt(right,39,f"数値シミュレーション     {n:02}  /  03",8.65,gray,True,"right")
    line(left,53,right,53)
    txt(left,89,title,20.2,ink,True,maxw=span)
    txt(left,114,sub,10.4,gray,maxw=span)
    line(left,799,right,799)
    txt(left,818,"解析条件    質量 10⁻¹⁴ kg   /   保持時間 5 秒   /   真の σ は 10 μm",8.3,gray)
    txt(right,818,"仮定した雑音下の予測",8.3,teal,True,"right")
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

plans=s["plans"]
curves=records("curves.csv")
geometry=records("geometry.csv")
if abs(plans[0]["p_abs_050"]-.96232)>.003:
    raise ValueError("Numerical results changed. Review fixed design and narrative.")
def dot(x,y,r,col):
    c.setFillColor(HexColor(col))
    c.setStrokeColor(HexColor("#FFFFFF"))
    c.setLineWidth(.9)
    c.circle(x,H-y,r,stroke=1,fill=1)
def segment(x1,x2,y,label,col):
    line(x1,y,x2,y,col,.9)
    for x in (x1,x2):
        line(x,y-3,x,y+3,col,.9)
    txt((x1+x2)/2,y-6,label,9.5,col,True,"center")
def layout():
    rect(left,135,span,98,soft)
    y=190
    for mid,colour,particle in [(156,teal,"A"),(432,orange,"B")]:
        line(mid-45,y,mid+45,y,colour,1.5)
        for x in (mid-39,mid+39):
            dot(x,y,7.2,colour)
        line(mid,169,mid,y+7,gray,.6,(2,2))
        segment(mid-39,mid+39,218,"L",colour)
        txt(mid+(-61 if particle=="A" else 61),y+4,particle,11,colour,True,"center")
    segment(156,432,165,"経路の中点間距離  D",ink)
    segment(204,384,191,"最も近い枝の球中心間  D − L",gray)
def chart():
    x0,x1,yt,yb=78,right-8,326,508
    X=lambda d:x0+(d-16)/7*(x1-x0)
    Y=lambda y:yb-(y+.070)/.15*(yb-yt)
    for yy in [-.06,-.04,-.02,0,.02,.04,.06,.08]:
        line(x0,Y(yy),x1,Y(yy),gray if not yy else rule,.95 if not yy else .45)
        txt(x0-8,Y(yy)+3,f"{yy:.2f}" if yy else "0",8.4,gray,align="right")
    for i in range(16,24):
        txt(X(i),yb+12,i,8.65,gray,align="center")
    for x,col,label,dash in [(73,teal,"校正した相関 Z（期待値）",()),(289,orange,"雑音込みの YY（平均位相は補正済み）",(4,2))]:
        line(x,299,x+21,299,col,1.8,dash)
        txt(x+27,302,label,9.25,col,True)
    txt((x0+x1)/2,yb+33,"経路の中点間距離 D（μm）",9.3,gray,align="center")
    for key,col,dash in [("YY",orange,(4,2)),("corrected",teal,())]:
        p=c.beginPath()
        pts=[(float(r["D_um"]),float(r[key])) for r in curves if float(r["L_um"])==5.5 and 16<=float(r["D_um"])<=23]
        for i,(d,v) in enumerate(pts):
            (p.lineTo if i else p.moveTo)(X(d),H-Y(v))
        c.setDash(dash)
        c.setLineWidth(1.85)
        c.setStrokeColor(HexColor(col))
        c.drawPath(p)
        c.setDash()
    for d,label,xt,ytxt,col in [(16.67756,"16.68",16.98,462,orange),
                                (19.8494,"19.85",20.61,390,orange),
                                (19.57773,"19.578",18.91,462,teal)]:
        x,y=X(d),Y(0)
        line(x,y,X(xt),ytxt+4 if y>ytxt else ytxt-11,col,.7)
        dot(x,y,3.45,col)
        txt(X(xt),ytxt,label,9.3,col,True,"center")
    for d,v in [(18.5,.0215261644),(21,-.0256511255)]:
        dot(X(d),Y(v),3.7,teal)

head(1,"相関の符号反転から DP 正則化幅を推定する","経路を粒子間の軸に沿って並べ、独立校正で環境成分を除く。基準の σ = 10 μm を模擬測定で復元した。")
layout()
section(270,"経路間隔 L = 5.5 μm で現れる 2 種類の零点")
chart()
lines(566,["橙の曲線は 16.68 μm と 19.85 μm でゼロを通る。どちらも環境雑音の影響を受ける。大きい方の",
           "距離から直接逆算すると σ は 10.142 μm となる。緑の曲線は環境を補正した後の相関で、反転距離は",
           "19.5777 μm。緑の 2 点（D = 18.5、21.0 μm）の測定から、有限球のモデルでこの零点を推定する。"])
box(632,82,"横向きの配置では、同じ距離走査をしても反転しない。",[
    "これまでの配置では、反対の枝どうしの距離は常に同じ側の枝より大きい。直列配置では反対の枝が",
    "D − L と D + L に分かれる。この違いにより、DP の相関率 u が正から負に変わる。"])
lines(741,["球は質量 10⁻¹⁴ kg、密度 3,500 kg/m³、半径 0.88027 μm の一様球。図の距離は球の表面間隔と異なる。",
           "同時経路交換 64 回、1 回あたり 1 ms の余弦軌道を使用。観測量は YY と XX で、YZ の位相反転は扱わない。"],sz=9.25,col=gray)
c.showPage()

head(2,"σ の推定と符号の検定に必要な回数","各条件で 10 万回の模擬実験。2 地点に本測定を半数ずつ割り振り、校正データも毎回生成し直した。")
section(151,"目標別の測定計画")
data=[]
for j,row in enumerate(plans):
    data.append([["粗い推定","符号の検定","精密推定","分離条件付き"][j],f"{row['L_um']:g}",
                 f"{row['cal_per_D']:,}",f"{row['total_trials']:,}",
                 f"{100*row['p_abs_050']:.2f}",f"{100*row['p_abs_010']:.2f}",f"{100*row['sign_power']:.2f}"])
table(168,[90,45,78,86,77,77,76],["目的","L","校正 / 地点","本測定合計","±0.5 以内","±0.1 以内","符号検出"],data,3,27)
lines(324,["長さの単位は μm、右 3 列は成功率（%）。100.00 は模擬実験での丸め値。すべて計画例で、最小回数の保証はない。",
           "± の列は真値との誤差で判定し、符号を挟めなかった場合も失敗に含めた。個々の実験の信頼区間とは異なる。"],sz=9.1,step=15,col=gray)
section(380,"推定値が真値に近くても、反転を確認できるとは限らない")
lines(406,["経路間隔 5.5 μm、本測定 25,000 回で、σ の誤差が ±0.5 μm に収まる割合は 96.23%。一方、両地点の",
           "符号をそれぞれ統計的に確認できる割合は 11.89%。符号の確認が目的なら 10 万回の案が適している。",
           "独立校正の不確かさを含めて片側検定を行い、両地点とも通ったときにだけ符号反転を採用した。",
           "この設計では、仮定した雑音モデルのもとで誤って反転を主張する確率を 5% 以下に抑える。"])
box(481,89,"精密推定の例    σ 推定値の中央値 9.9998 μm、標準偏差 0.0464 μm",[
    "45 万回の本測定で中央 95% の推定値は 9.908～10.090 μm。各地点の校正 5,000 区間を含めると、",
    "5 秒ずつ直列で約 26.6 日を要する。準備、冷却、読み出し、校正装置の検証に必要な時間は別。"])
section(608,"もつれが残らない条件を課す場合")
lines(633,["5.5 μm の案では、任意の対称 ZZ 位相に対して 5 秒で分離可能になる保証はない。この条件も求める",
           "場合は L = 7.75 μm、D = 18.75、21.0 μm を使う。分離の十分条件の左辺は 1.460 と 1.122 で、",
           "いずれも 1 を上回る。真値 σ = 10 μm と想定した雑音に対する判定である。"])
lines(708,["この配置では、生の YY は 2 地点とも負になる。校正後の値は +0.01739 と −0.01882 に分かれた。",
           "本測定 120 万回・校正各 2 万区間で、符号の検出と誤差 ±0.1 μm 以内を同時に満たす割合は 96.85%。",
           "分離条件は測定時点に対するもので、それ以前にもつれが発生したことまでは示さない。"],col=teal,sz=10)
c.showPage()

head(3,"有限サイズと環境校正が結果をどう変えるか","経路交換中も枝の間隔を時間積分する。仮定した重力モデル以外の効果で符号が変わる場合を調べた。")
section(149,"1    球の質量分布と経路の長さ")
sel=[q for q in geometry if float(q["L_um"]) in (5.5,7.75,10)]
table(163,[68,120,120,112,117],["L（μm）","点・交換なし","球・交換なし","球・64 回交換","最接近 D − L"],
      [[q['L_um']]+[f"{float(q[k]):.5f}" for k in ("point_static","sphere_static","sphere_udd","closest")] for q in sel],1,22)
lines(272,["表は DP 相関率 u の零点（μm）。最後の列は球・交換ありでの枝中心間距離。L = 10 μm の場合、",
           "微小経路近似 D = 1.935714 σ を使うと σ = 10.358 μm。球のみを点に置き換えた誤差は +0.00775 μm。",
           "球内の実空間積分とフーリエ積分で求めた零点は、経路間隔 11 条件で最大差 10⁻¹¹ μm 未満。"],sz=9.85)
section(345,"2    交換時刻の誤差とカシミール力")
lines(369,["経路交換は UDD-64。白色の相対位置雑音 0.10 pm/√Hz、交換時刻の標準偏差 10 ns を仮定。直列配置",
           "では、静止中にも近い枝と遠い枝でカシミール位相の差が生じる。交換の不完全さがこの位相を残す。",
           "L = 10 μm の零点で、位置と時刻の揺らぎが相関率に与える寄与は −0.02531 と −0.05393 s⁻¹。",
           "平均位相を補正しても、15～30 μm の数値走査で雑音込みの YY に零点は見つからなかった。"],sz=9.95)
section(453,"3    雑音込みの YY と XX を組み合わせる")
rect(left,468,span,58,soft)
txt(left+13,490,"Z = { exp(M) (XX + YY) − exp(P) (XX − YY) } / 2",11.45,ink,True)
txt(left+13,513,"P、M は補助センサーで得る環境位相の和・差の分散の半分。正確な校正なら Z = exp(−2ta) sinh(2tu)。",9.35,gray,maxw=span-25)
lines(548,["2 地点の Z の比を使うと、共通の局所緩和率 a が消える。校正後の相関率が両地点とも +0.001 s⁻¹ ずれると、",
           "σ の推定値は約 +0.117 μm ずれる。45 万回案で ±0.1 μm 以内に入る割合は 96.81% から 36.18% まで低下。"],sz=9.7)
box(586,86,"実験データと新規性について",[
    "雑音の周波数特性、平均位相の補正、環境位相を独立に再構成する能力は未実証。σ が 10 μm 付近と",
    "分かっている場合の局所推定であり、重力の検出を示す結果ではない。符号付き交差項には先行研究がある。"])
txt(left,699,"関連文献と再現方法",9.55,gray,True)
links=[("Trillo & Navascués   /   平行・垂直配置と DP の発展式 (10)–(14), (20), (23)","2411.02287",4),
       ("Angeli & Carlesso   /   距離に依存する交差拡散","2501.16253",5),
       ("Layton & Panella   /   正則化を省いた一様球の交差項、付録 E（プレプリント）","2612.39828",17)]
for j,(label,ar,page) in enumerate(links):
    y=717+j*15
    txt(left,y,label,8.65,teal)
    txt(right,y,"arXiv:"+ar,8.65,teal,align="right")
    c.linkURL(f"https://arxiv.org/pdf/{ar}#page={page}",(left,H-y-3,right,H-y+8),relative=0)
txt(left,776,"モデルの詳細、校正誤差の扱い、乱数シード、計算手順は同梱の README と CSV に記載。",8.65,gray)
c.showPage()
c.save()
print(OUT)
