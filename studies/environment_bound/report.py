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
OUT = HERE.parent.parent / "docs" / "pdf" / "environment_bound_ja.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
s = json.loads((DATA/"summary.json").read_text(encoding="utf-8"))
r = s["reference"]
if abs(r["gap"]-.068362659065)>1e-9 or s["signal_after_calibration"]["cutoff"] != 1394:
    raise ValueError("Report prose describes the original design only")
def records(name):
    with (DATA/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
times, distances, rates = (records(n+".csv") for n in ("time","distance","rate"))
for font,name in [("R","meiryo.ttc"),("B","meiryob.ttc")]:
    pdfmetrics.registerFont(TTFont(font,str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/name)))
W,H = A4
c = canvas.Canvas(str(OUT),pagesize=A4,invariant=True)
c.setTitle("環境雑音だけで説明できる経路相関の上限")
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
    txt(left+13,39,"重力と経路相関   /   独立校正の設計",9.1,teal,True)
    txt(right,39,f"数値シミュレーション     {n:02}  /  03",8.65,gray,True,"right")
    line(left,53,right,53)
    txt(left,89,title,20.2,ink,True,maxw=span)
    txt(left,114,sub,10.4,gray,maxw=span)
    line(left,799,right,799)
    txt(left,818,"解析条件    質量 10⁻¹⁴ kg   /   経路間隔 10 μm   /   正則化幅 10 μm",8.3,gray)
    txt(right,818,"実機での超過判定は未実施",8.3,teal,True,"right")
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
def chart():
    x0,x1,top,base=77,right-7,284,477
    X=lambda t:x0+(x1-x0)*t/12
    Y=lambda z:base-(base-top)*z/.4
    for val in (0.,.1,.2,.3,.4):
        line(x0,Y(val),x1,Y(val),rule,.5)
        txt(x0-9,Y(val)+3,f"{val:.1f}",8.7,gray,align="right")
    for i in range(0,13,2):
        txt(X(i),base+16,str(i),8.6,gray,align="center")
    txt((x0+x1)/2,base+35,"相互作用を始めてからの時間（秒）",9.3,gray,align="center")
    txt(left,266,"YY",9.3,gray,True)
    for x,col,label,dash in [(96,teal,"DP 予測",()),(211,orange,"環境だけの上限",(5,2)),(375,gray,"基準の環境だけ",(1.5,2.2))]:
        line(x,262,x+24,262,col,1.9,dash)
        txt(x+30,265,label,9.15,col,True)
    for key,col,dash in [("yy_reference_env",gray,(1.5,2.2)),("yy_env_max",orange,(5,2)),("yy_DP",teal,())]:
        p=c.beginPath()
        for i,row in enumerate(times[:1201:2]):
            (p.lineTo if i else p.moveTo)(X(float(row["t_s"])),H-Y(float(row[key])))
        c.setDash(dash)
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(1.9)
        c.drawPath(p)
        c.setDash()
    top_y,low_y=Y(r["yy_DP"]),Y(r["yy_env_max"])
    line(X(5),top_y,X(5),base,gray,.6,(2,2))
    line(X(5),top_y,X(5),low_y,ink,1.25)
    for t,z,col in [(5,r["yy_DP"],teal),(5,r["yy_env_max"],orange),
                   (s["cross_s"],.5*(1-exp(-.12*s["cross_s"])),ink)]:
        c.setFillColor(HexColor(col))
        c.setStrokeColor(HexColor("#FFFFFF"))
        c.setLineWidth(.8)
        c.circle(X(t),H-Y(z),3.3,stroke=1,fill=1)
    txt(X(5),top_y-12,"5 秒",9,ink,True,"center")
    txt(X(5)-7,(low_y+top_y)/2+3,"+0.0684",9.4,ink,True,"right")
    line(X(6.16)+3,Y(.26)-3,X(6.8),Y(.35),gray)
    txt(X(6.8)+3,Y(.35)-1,"6.16 秒で交差",9,ink,True)

head(1,"環境雑音だけで説明できる相関の上限","粒子間距離 10 μm、測定時刻 5 秒。YY は 2 粒子の測定結果が一致する確率の 2 倍から 1 を引いた値。")
rect(left,135,span,68,pale)
for i,(label,number,col) in enumerate([("DP モデルの予測",r["yy_DP"],teal),("環境だけの上限",r["yy_env_max"],orange),("予測と上限の差",r["gap"],ink)]):
    x=left+span*(i+.5)/3
    if i:
        line(left+span*i/3,146,left+span*i/3,192)
    txt(x,157,label,9.7,col,True,"center")
    txt(x,187,("+" if i==2 else "")+f"{number:.4f}",20,col,True,"center")
txt(left,225,"環境の相関率 c が 0.030 s⁻¹ 以下と独立に保証できた場合の比較。添付資料に実測校正はない。",10,ink,True,maxw=span)
chart()
section(547,"5 秒でどこまで見分けられるか")
lines(571,["基準の環境だけなら YY は 0.1115。この値は特定の雑音条件での予測で、環境が作れる最大値ではない。",
           "局所緩和率が未知でも、c の上限を固定すれば環境に最も有利な条件を計算できる。基準の DP 予測は",
           "約 6.16 秒までその上限を超える。元の資料の 10.31 秒は、基準の環境だけの曲線と交わる時刻である。"])
lines(640,["基準の DP 予測では、カシミール項を除いたもつれが約 3.13 秒で消える。5 秒ではもつれが消えた後も",
           "相関が残る。YY の差 0.0684 を測定結果の一致率に直すと、64.70% と 61.28% の差、約 3.42 ポイント。"])
box(689,88,"境界は 0.044326 s⁻¹。この値未満の上限が必要。",[
    "5 秒の平均だけなら、この境界で環境のみのモデルも同じ値を作れる。独立校正を通過しても、",
    "実測で超過を主張するには本測定の統計検定が必要。超過だけで相関の起源を重力と特定できない。"])
c.showPage()

head(2,"上限を導く条件と、予測が逆転する範囲","対称な 2 経路、初期状態 |++〉、平均位相を補正したガウス位相雑音を仮定。以下の率の単位は s⁻¹。")
section(149,"環境に最も有利な条件を採用する")
lines(173,["同じ局所緩和率 γ と相関率 c を持つ環境では、雑音の共分散行列が半正定値なので γ ≥ |c| となる。",
           "正の相関を調べるため、外部校正で c ≤ B と保証する。負の c は正の YY の上限を押し上げない。"])
rect(left,204,span,61,soft)
txt(left+14,227,"YY（環境）= exp(−2γt) sinh(2ct)  ≤  [1 − exp(−4Bt)] / 2  =  U(t, B)",11.7,ink,True)
txt(left+14,250,"c ≥ 0 では γ を c まで下げると YY が最大になる。さらに c を B まで上げると等号が成立する。",9.45,gray,maxw=span-28)
lines(287,["DP では γ に a = 0.276509、c に u = 0.239015 が加わる。基準の γ = 0.030、c = 0.015 を使うと、",
           "合計は Γ = 0.306509、v = 0.254015。環境にこの 2 値を許すと、全時刻の YY と XX を再現できる。",
           "5 秒の YY のみを再現する最小の B は −ln(1 − 2 YY) / (4t)。この値と合計の v は意味が異なる。"])
section(356,"相関率の上限を変えた場合")
sel = [q for q in rates if float(q["B_per_s"]) in (.02,.03,.035,.04,.045)]
table(371,[94,96,100,114,111],["上限 B（s⁻¹）","環境の最大 YY","DP 予測との差","本測定の試行数","必要な一致数"],
      [[f"{float(q['B_per_s']):.3f}",f"{float(q['env_max']):.4f}",f"{float(q['gap']):+.4f}",
        f"{int(q['n']):,}" if q["n"] else "平均が重なる",f"{int(q['cutoff']):,}" if q["cutoff"] else "対象外"] for q in sel],2,22)
lines(522,["上限が既知の場合のみ。片側偽陽性率 5% 以下、基準予測での検出力 90% 以上を満たす最小の二項試行数。",
           "校正の不確かさを含む実際の計画例では、次ページの 2,200 回を用いる。"],sz=9.05,step=15,col=gray)
section(575,"距離と雑音の向きにも限界がある")
sel = [q for q in distances if float(q["d_um"]) in (7.5,10,12.5,15,20)]
table(591,[120]+[78]*5,["距離（μm）"]+[f"{float(q['d_um']):g}" for q in sel],
      [["DP の YY"]+[f"{float(q['yy_DP']):.4f}" for q in sel],["上限との差"]+[f"{float(q['gap']):+.4f}" for q in sel]],2,22)
lines(679,["DP 側に c(d) = 0.030 × 2^(−d / 10 μm) を仮定し、環境上限 B = 0.030 は一定。差が消える距離は",
           "約 13.10 μm。これは仮定した距離則に依存し、装置の到達距離を示す値ではない。"])
lines(734,["10 μm でも、DP 側の c が −0.030 なら 5 秒の YY は 0.1857 に下がり、0.2256 を超えない。",
           "γ = 0.030 で −0.030 ≤ c ≤ 0.030 の全域に対する保証はない。超過条件は c > 約 −0.01104。"],col=teal)
c.showPage()

head(3,"本測定とは別に環境を校正する","以下は事前に固定する計画例。補助センサーの測定値や装置固有の誤差上限はまだ得られていない。")
section(150,"1    環境だけを測る補助センサーを 2 か所に置く")
lines(174,["本測定と同じ位置・帯域・感度で、振動、電磁場などによる位相を 5 秒ずつ記録する。既知の外乱を",
           "加えてセンサー出力から経路位相への換算を確かめ、各区間の和 S = φA + φB を求める。重力候補の",
           "信号を含む粒子の YY や単粒子の緩和から、環境だけの上限を逆算しない。"])
section(250,"2    独立な 1,000 区間で上限を決める")
lines(274,["平均位相を補正し、折り返しを解いた位相が独立な区間ごとに同じ正規分布に従うと仮定。環境の",
           "位相和の分散は V = 4t(γ + c) ≥ 8tc。標本分散を s² と書き、分散の片側 97.5% 上限を使う。"])
rect(left,306,span,64,soft)
txt(left+13,330,"B校正 = 999 s² / [ 8t × χ²(0.025, 999) ] + δ     ≤    0.030 s⁻¹",12,ink,True)
txt(left+13,354,"δ = 0.0025 s⁻¹ を確保する例では、s² ≤ 1.0056367 rad² なら合格。χ² は下側 2.5% 点。",10,teal,True,maxw=span-26)
lines(389,["δ は未観測の雑音やドリフトに見込む余裕。上の例なら、位相和の復元誤差と変動を合わせた標準偏差を",
           "0.0466 rad 以下と別途保証できれば足りる。これは √1.2 − √1.1 から求めた十分条件。平均のずれは",
           "別途補正する。誤差を保証できない場合や、校正が基準を超える場合は判定を保留する。"],sz=9.65,step=15.5)
section(448,"3    校正に合格したら、別の 2,200 試行で検定する")
lines(472,["距離 10 μm、時刻 5 秒を固定し、毎回状態を作り直す。環境のみなら一致率は最大 61.28%。",
           "2,200 回中 1,394 回以上の一致で、校正した環境のみの仮説を棄却する。読み出しは無偏と仮定。"])
box(509,90,"基準条件での総合検出力は 90.33%。校正の不合格も含む。",[
    "真の位相和分散を 0.90 rad² と仮定すると、校正の通過率は 99.45%、通過後の検出力は 90.83%。",
    "校正で上限を過小評価する確率は 2.5%、本検定の偽陽性率は最大約 2.33%。合計は 4.84% 以下。"])
section(634,"正規分布を仮定できない場合")
lines(657,["代替案は Q = (1 − cos S) / 2 を 10,000 区間で測る方法。位相だけが揺らぐモデルで YY ≤ 平均 Q。",
           "未把握の上振れを YY で 0.010 と保証できるなら、標本平均 0.202013 以下が合格の目安。方法は",
           "事前に一つ選ぶ。時刻や校正法を変えて合格するまで繰り返すと、上記の偽陽性率は保証できない。"],sz=9.8,step=16)
line(left,707,right,707)
txt(left,724,"計算の根拠と照合先",8.9,gray,True)
refs=[("Trillo & Navascués   /   DP の発展式 (10)–(14)、垂直配置 (23)   ·   arXiv:2411.02287","https://arxiv.org/pdf/2411.02287"),
      ("NIST   /   正規分散の片側信頼上限","https://www.itl.nist.gov/div898/handbook/prc/section2/prc231.htm"),
      ("NIST   /   二項分布の片側検定","https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm"),
      ("CMU   /   Hoeffding の不等式","https://www.stat.cmu.edu/~larry/%3Dstat700/Lecture6.pdf")]
for (msg,url),x,y in zip(refs,[left,left,left+189,left+360],[741,758,758,758]):
    txt(x,y,msg,8.1,teal)
    c.linkURL(url,(x,H-y-2,x+pdfmetrics.stringWidth(msg,"R",8.1),H-y+9),relative=0)
txt(left,779,"添付 yy_simulation.zip の 3 表で YY・XX を再計算。86,444 値の最大絶対差は 1.04 × 10⁻¹⁴ 未満。",8.25,gray)
c.showPage()
c.save()
print(OUT)
