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
OUT = HERE.parent.parent / "docs" / "pdf" / "path_prediction_ja.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
s = json.loads((DATA/"validation.json").read_text(encoding="utf-8"))
def records(name):
    with (DATA/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
for font,name in [("R","meiryo.ttc"),("B","meiryob.ttc")]:
    pdfmetrics.registerFont(TTFont(font,str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/name)))
W,H = A4
c = canvas.Canvas(str(OUT),pagesize=A4,invariant=True)
c.setTitle("異なる経路間隔で DP 相関の反転距離を予測する")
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
    txt(left+13,39,"重力と経路相関   /   別の経路間隔で予測を検証",9.1,teal,True)
    txt(right,39,f"数値シミュレーション     {n:02}  /  03",8.65,gray,True,"right")
    line(left,53,right,53)
    txt(left,89,title,20.2,ink,True,maxw=span)
    txt(left,114,sub,10.4,gray,maxw=span)
    line(left,799,right,799)
    txt(left,818,"解析条件    質量 10⁻¹⁴ kg   /   保持時間 5 秒   /   真の σ は 10 μm",8.3,gray)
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

old,p=s['examples']
curves=records('curves.csv')
plans=records('power.csv')
null=records('null_check.csv')
stress=records('drift.csv')
if not (p['total_main']==6000000 and abs(p['D_pred']-19.7802935)<.00001 and
        abs(float(plans[12]['move_power'])-.9118)<.004):
    raise ValueError("Fixed plan changed. Review text before generating.")
navy="#1D446F"
def dot(x,y,r,color):
    c.setFillColor(HexColor(color))
    c.setStrokeColor(HexColor("#FFFFFF"))
    c.setLineWidth(.9)
    c.circle(x,H-y,r,stroke=1,fill=1)
def graph():
    x0,x1,y0,y1=81,right-6,265,460
    X=lambda d:x0+(d-18.4)/(21.35-18.4)*(x1-x0)
    Y=lambda z:y0+(.026-z)/.056*(y1-y0)
    for x,title,col,style in [(51,"事前予測",teal,()),(178,"反転点が動かない場合",orange,(4,2))]:
        line(x,238,x+22,238,col,1.8,style)
        txt(x+28,241,title,9.35,col,True)
    dot(390,238,4,navy)
    txt(401,241,"独立な模擬測定と誤差幅",9.35,navy,True)
    for z in [-.02,-.01,0,.01,.02]:
        line(x0,Y(z),x1,Y(z),gray if not z else rule,.9 if not z else .55)
        txt(x0-8,Y(z)+3,"0" if not z else f"{z:+.2f}",8.65,gray,align="right")
    for v in [18.5,19,19.5,20,20.5,21]:
        txt(X(v),y1+13,f"{v:g}",9,gray,align="center")
    for key,col,style in [("B_stationary",orange,(5,2)),("B_forecast",teal,())]:
        path=c.beginPath()
        for i,row in enumerate(curves):
            (path.lineTo if i else path.moveTo)(X(float(row['D'])),H-Y(float(row[key])))
        c.setDash(style)
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(1.7)
        c.drawPath(path)
        c.setDash()
    for d,z,se in zip(s['inputs']['DB'],p['Z_obs'],p['se_residual']):
        for v in (-1,1):
            y=Y(z+1.96*v*se)
            line(X(d)-4,y,X(d)+4,y,navy,1.3)
            line(X(d),y,X(d),Y(z),navy,1.3)
        dot(X(d),Y(z),4.3,navy)
        txt(X(d)+10 if d<20 else X(d)-10,Y(z)-4 if d<20 else Y(z)+24,
            f"{d:.2f} μm",9.25,navy,True,"left" if d<20 else "right")
    for d,offset,ty,col in [(p["D_A"],-37,Y(0)+49,orange),(p["D_pred"],41,Y(0)-23,teal)]:
        line(X(d),Y(0),X(d)+offset,ty-11 if offset<0 else ty+5,col,1)
        dot(X(d),Y(0),3.5,col)
        txt(X(d)+offset,ty,f"{d:.4f} μm",9.4,col,True,"center")
    txt((x0+x1)/2,y1+32,"2 粒子の経路の中点間距離 D（μm）",9.4,gray,align="center")

head(1,"5.5 μm の推定で、7.75 μm の反転点を予測","5.5 μm の模擬データだけで正則化幅 σ を求めた。7.75 μm の検証データは、予測値を保存した後に生成した。")
rect(left,132,span,70,pale)
for i,(label,num) in enumerate([("推定した σ",p["sigma_A"]),("7.75 μm での反転距離の予測",p['D_pred']),
                                ("2 地点の検証値から読んだ距離",p["distance_readout"])]):
    cx=left+span*(i+.5)/3
    if i:
        line(cx-span/6,145,cx-span/6,190)
    txt(cx,155,label,8.98,gray,True,"center")
    txt(cx,184,f"{num:.5f} μm",15.4,teal if i==1 else ink,True,"center")
graph()
lines(513,["縦軸は YY・XX から環境成分を補正した相関 Z。誤差棒は推定側と検証側を合わせた予測残差の標準誤差の",
           "約 1.96 倍。線はモデル曲線で、検証側の測定点は青い 2 点のみ。数値は事前に決めた乱数系列の一例。"],sz=9.15,step=15,col=gray)
table(547,[120,117,118,121],["検証地点 D","予測 Z","模擬測定 Z","測定 − 予測"],
      [[f"{d:.2f} μm",f"{v:+.6f}",f"{z:+.6f}",f"{z-v:+.6f}"]
      for d,v,z in zip(s["inputs"]["DB"],p["Z_pred"],p["Z_obs"])],None,23)
box(638,91,"予測との差は −0.00485 μm。符号は 2 地点とも予測どおり。",[
    "この例では、反転点を元の位置に固定した対照を棄却した（片側 p = 0.00293）。一方、2 点の値は",
    "事前予測の誤差範囲に収まった。反転距離の読み取りは 2 点の直線補間に事前の曲率補正を施した値。"])
lines(753,["推定 200 万回、検証 400 万回。検証値から σ、雑音モデルの係数、測定距離を変更していない。",
           "模擬実験の反転距離は真値 σ = 10 μm で 19.77994 μm。表示桁数は実機の分解能を表さない。"],sz=9.2,step=15,col=gray)
c.showPage()

head(2,"符号の確認と、反転点の移動の検出を分ける","想定した移動は 19.57773 μm から 19.77994 μm への約 0.20221 μm。両端の符号は移動前も移動後も同じ。")
section(148,"各計画を独立に 10 万回繰り返した結果")
selected=[3,4,7,8,9,10,11,12,13]
rows=[]
for idx in selected:
    row=plans[idx]
    rows.append([f"{int(row['NA'])/10000:g} 万",f"{int(row['NB'])/10000:g} 万",
                 f"{int(row['mA']):,} / {int(row['mB']):,}"]+[f"{float(row[k])*100:.2f}" for k in
                 ('sign_power','move_power','all_three')]+[f"{float(row['serial_days']):.1f}"])
table(165,[65,65,114,61,65,68,60],["推定","検証","校正（推定 / 検証）","両符号","移動検出","3 条件","日数"],rows,8,23.7)
lines(423,["推定・検証はそれぞれ 2 地点合計の本測定数。校正は 1 地点あたりの独立区間数。日数は各 5 秒で校正を含め",
           "直列実行した値で、準備や読み出しの時間は含まない。成功率は %。100.00 は有限の模擬実験での丸め値。"],sz=9.0,step=15,col=gray)
section(477,"目的ごとの選び方")
lines(502,["両符号    左の Z が正、右の Z が負であるとそれぞれ判定。推定 45 万回、検証 70 万回で 91.72%。",
           "移動検出    反転点が元の位置から右へ動いたと判定。推定 200 万回、検証 400 万回で 91.18%。",
           "3 条件    両符号と移動検出に加えて、2 点の相関が予測と整合。推定 250 万回、検証 450 万回で 91.16%。"],sz=10.1,step=22)
box(571,89,"検証側だけを増やすと、推定側の不確かさが残る。",[
    "推定を 45 万回に固定したまま検証を 400 万回にしても、移動検出は 59.01%。推定側の試行数と",
    "校正区間数も増やすと、反転距離の予測の標準偏差は約 0.088 μm から 0.041 μm まで下がる。"])
lines(691,["200 万回 ＋ 400 万回の計画で、検証から読んだ距離と予測との差の中央 95% は −0.124～+0.121 μm。",
           "1 ページ目の例はこの範囲内でも差が小さい回だった。推定された σ の全域に対する保証はない。",
           "達成率は事前に指定した試行数で比較した。列挙した候補の間や別の地点配分に、より効率的な案があり得る。"],sz=9.8,step=18)
txt(left,771,"成功率のモンテカルロ標準誤差は最大約 0.16 ポイント。計算の詳細は付属の README と power.csv に収録。",8.9,gray,maxw=span)
c.showPage()

head(3,"予測を固定する手順と、校正ずれの影響","検証側の情報は推定側に戻さない。カシミール位相の平均を補正し、各地点で独立に環境を校正する。")
section(150,"1    経路間隔 5.5 μm だけから予測を作る")
lines(175,["D = 18.5、21.0 μm で測った補正相関 Z の比から σ を推定。有限球のモデルで経路間隔を 7.75 μm に",
           "変え、零点と D = 18.75、21.0 μm の Z を予測する。検証データ生成前に、予測と乱数系列を保存した。",
           "対照は 7.75 μm の曲線を水平に移し、零点だけを 5.5 μm の位置に戻した仮説。装置雑音は測定地点に固定。"],sz=9.95)
section(252,"2    予測の一致と、対照モデルの棄却を別々に判定")
rect(left,265,span,59,soft)
txt(left+13,288,"C₀ = (1 − r₀) Z左 + r₀ Z右       r₀ = Z左,対照 / (Z左,対照 − Z右,対照)",11,ink,True)
txt(left+13,311,"対照モデルでは C₀ の期待値が推定誤差のない極限で 0 になる。予測どおり右へ動くと正になる。",9.55,gray)
lines(348,["対照を使った模擬実験で、σ = 9.9、10.0、10.1 μm の 3 点のうち最も厳しい片側 5% の境界を採用。",
           "別の乱数で 5 点を点検したところ、主案の誤検出率は 3.62～4.79%。この範囲外の σ には適用していない。",
           "整合の判定には 2 点の予測残差と共分散を使った。想定誤差内にあることだけでは、モデルを特定できない。"],sz=9.9)
section(425,"3    校正と本測定の相関率がずれると何が起こるか")
txt(left,448,"推定 200 万回、検証 400 万回の判定基準を固定し、条件ごとに 8 万回の追加模擬実験を行った。",10,gray)
sel=[row for row in stress if row['NA']=='2000000']
table(463,[124,117,118,118],["推定側のずれ","検証側のずれ","移動の誤検出率","移動の検出力"],
      [[("0" if float(r[k])==0 else f"{float(r[k]):+.5f}") for k in ('dc_A','dc_B')]+
      [f"{float(r[k])*100:.2f}%" for k in ('false_positive','move_power')] for r in [sel[i] for i in (0,1,5,6)]],3,22.5)
lines(597,["ずれの単位は s⁻¹。各配置の 2 地点に同じずれを加えた。移動の誤検出率は、実際には動いていない場合に",
           "動いたと判定する割合。配置間で逆向きのずれを許すと、試行数だけでは誤検出を抑えられない。"],sz=9.55,step=16,col=gray)
box(642,81,"現時点で確かめられたのは、指定した模擬実験での予測性能。",[
    "同じ DP 生成モデルから独立な標本を作った。対照は 1 種類で、任意の未知環境は排除していない。",
    "実機では、両配置の校正の対応と長期安定性を先に確かめる必要がある。"])
lines(749,["一様球の半径 0.88027 μm、直列配置、同時経路交換 UDD-64（各 1 ms）、時刻ずれ 10 ns、位置雑音 0.10 pm/√Hz。",
           "平均ゼロのガウス環境、無偏の読み出し、試行間の独立性を仮定。再計算用データと判定コードを付属。"],sz=9.0,step=15,col=gray)
c.showPage()
c.save()
print(OUT)
