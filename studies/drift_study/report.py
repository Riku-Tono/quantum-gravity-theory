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
OUT = HERE.parent.parent / "docs" / "pdf" / "drift_study_ja.pdf"
OUT.parent.mkdir(parents=True,exist_ok=True)
s = json.loads((DATA/"summary.json").read_text(encoding="utf-8"))
def records(name):
    with (DATA/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
for font,name in [("R","meiryo.ttc"),("B","meiryob.ttc")]:
    pdfmetrics.registerFont(TTFont(font,str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/name)))
W,H = A4
c = canvas.Canvas(str(OUT),pagesize=A4,invariant=True)
c.setTitle("交互測定と装置ドリフトの統合シミュレーション")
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
    txt(left+13,39,"重力と経路相関   /   交互測定と装置ドリフト",9.1,teal,True)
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


check=s["results"]
scan={r["label"]:r for r in records("scan.csv")}
extra={r["label"]:r for r in records("challenge.csv")}
def pct(r,k,d=2):
    return f"{float(r[k])*100:.{d}f}%"
def row(label,r):
    return [label,pct(r,"fp"),pct(r,"power"),pct(r,"accuracy",4),pct(r,"both")]
def edge(label,r):
    return [label,pct(r,"fp_bound",3),pct(r,"power_bound",3),pct(r,"accuracy_bound",4),
            "達成" if r["passed"] else "保留"]
cases=[("600 万・100 周期   /   10.0",check["base100"]),
       ("600 万・  40 周期   /   10.0",check["base40"]),
       ("700 万・100 周期   /     9.9",check["large99"]),
       ("700 万・100 周期   /   10.0",check["large100"]),
       ("700 万・100 周期   /   10.1",check["large101"]),
       ("700 万・共有低下   /   10.0",check["reduced_sharing"])]
head(1,"前後に校正を入れ、3 条件を同時に検証","経路間隔 5.5 μm の推定を固定し、7.75 μm で反転点の移動を検出できるか調べた。")
box(137,79,"本測定 700 万回、校正 30 万窓で、真の σ を変えた 3 点すべてで達成",[
    "最も厳しかった σ = 9.9 μm でも、誤検出率の上限は 4.53%、移動検出力の下限は 90.59%。",
    "σ を ±1% 以内に推定できる割合の下限は 99.99%。3 点の間のすべての値は未検証。"])
section(249,"同じ測定計画で得た 3 指標と同時成功率")
table(262,[173,70,74,94,82],["本測定・周期数  /  σ (μm)","誤検出","検出力","σ が ±1% 内","同時成功"],
      [row(*p) for p in cases],4,23)
lines(443,["同時成功は、移動がある試行群で移動を検出し、同じ反復で σ も ±1% 内だった割合。",
           "誤検出率は、移動がない対照で検出を宣言した割合。100% 表示は有限の反復での結果。"],sz=9.7,col=gray,step=15)
section(497,"同時信頼水準 95% の片側限界で判定")
table(510,[174,79,81,91,54],["本測定・周期数  /  σ (μm)","誤検出上限","検出力下限","σ 成功下限","判定"],
      [edge(*p) for p in cases],4,23)
lines(695,["合格条件は左から 5% 以下、90% 以上、95% 以上。40 周期では誤検出率の上限が 5% を超えた。",
           "600 万回案は 100 周期で 24 万反復、40 周期で 18 万反復。700 万回案は各 12 万反復。",
           "共有低下は 100 周期で校正誤差の相関を 0.5、前周期のずれの持ち越しを 80% とした場合。",
           "計 90 万反復。6 設定 × 3 指標を Bonferroni 補正した二項の片側 Clopper-Pearson 限界。"],sz=9.85,step=18)
c.showPage()

head(2,"交互測定の時刻と校正の置き方","700 万回案は 1 周期 101.59 時間を 100 周期。切り替え込みの直列時間は 423.29 日。")
section(152,"同じ場所で校正を前後に分ける")
seq=[r for r in records("schedule.csv") if r["label"]=="large100"]
q=span/float(seq[-1]["end_s"])
for r in seq:
    start,end=float(r["start_s"]),float(r["end_s"])
    i=int(r["i"])
    main=r["role"]=="main"
    rect(left+start*q,174,(end-start)*q,35,(teal if i<2 else ink) if main else "#DE873B")
    if main:
        txt(left+(start+end)*q/2,196,["A 左","A 右","B 左","B 右"][i],10.2,"#FFFFFF",True,"center")
for j,t in enumerate([0]+[float(seq[k]["end_s"]) for k in (2,5,8,11)]):
    x=left+t*q
    line(x,211,x,216,gray)
    txt(x,229,f"{t/3600:.2f} h" if j else "0 h",8.5,gray,False,["left","center","center","center","right"][j])
lines(255,["橙が校正。1 地点あたり A は校正 250 窓、本測定 12,500 回、校正 250 窓。B は 500、22,500、500。",
           "本測定の中心時刻で A 左から B 左まで 43.50 時間、B 左から次の A 左まで 58.09 時間。",
           "前後の校正を平均すると本測定と中心時刻がそろう。片側の校正は最大 15.99 時間離れている。"],sz=9.8,step=16)
section(331,"校正の位置による違いを 600 万回案で比較")
lines(354,["同じ試行数を 10、20、40、100 周期に分割。左図は低いほど、右図は高いほど良い。"],sz=9.9,col=gray)
series=[("front","冒頭に全校正",orange),("local","地点ごとに直前","#527797"),("bracket","地点ごとに前後",teal)]
for j,(_,name,col) in enumerate(series):
    x=left+14+j*168
    line(x,378,x+18,378,col,2)
    txt(x+24,382,name,9.1,col,True)
for g,(label,k,ymin,ymax,marks,target) in enumerate([
        ("誤検出率","fp",3,15,[5,8,11,14],5),("移動検出力","power",72,93,[75,80,85,90],90)]):
    bx=left+g*266
    xl,xr=bx+32,bx+235
    top,bot=423,558
    ypos=lambda v:bot-(v-ymin)/(ymax-ymin)*(bot-top)
    xpos=lambda i:xl+i*(xr-xl)/3
    txt(bx,410,label,10.6,ink,True)
    rect(xl,ypos(target) if not g else top,xr-xl,bot-ypos(target) if not g else ypos(target)-top,pale)
    for mark in marks:
        yy=ypos(mark)
        line(xl,yy,xr,yy,teal if mark==target else rule,.85 if mark==target else .55,(3,2) if mark==target else ())
        txt(xl-5,yy+3,str(mark)+"%",8.4,gray,align="right")
    for i,K in enumerate((10,20,40,100)):
        txt(xpos(i),574,str(K),8.7,gray,align="center")
    line(xl,bot,xr,bot,gray)
    for order,_,col in series:
        points=[]
        for i,K in enumerate((10,20,40,100)):
            r=check["base"+str(K)] if order=="bracket" and K in (40,100) else scan[order+str(K)]
            points.append((xpos(i),ypos(float(r[k])*100)))
        for a,b in zip(points,points[1:]):
            line(*a,*b,col,1.65)
        for x,y in points:
            c.setFillColor(HexColor(col))
            c.circle(x,H-y,2.25,stroke=0,fill=1)
    txt((xl+xr)/2,592,"周期数（等間隔の分類軸）",8.6,gray,align="center")
lines(620,["薄緑の領域が目標。点は各 2.4 万～24 万反復の推定値。近い点の差には乱数による変動を含む。",
           "100 周期での B 右の校正ずれは、全校正 0.495%、直前校正 0.190%、前後校正 0.095%。",
           "この値はドリフト単独に由来する全期間平均差の標準偏差。固定の校正偏りは別に加える。"],sz=9.65,step=16)
box(690,85,"時間と試行数の読み方",[
    "600 万回案も 100 周期なら、A 左から B 左まで 36.21 時間、同じ地点に戻るまで 86.87 時間。",
    "各窓 5 秒、各ブロック前に 60 秒を仮定。追加の冷却、再準備、長期停止などは日数に含まない。"])
c.showPage()

head(3,"ドリフトを抑えても残る推定の偏り","時間変化に強い測定順と、固定された相関を見分ける独立校正の両方が必要になる。")
section(150,"ジッターの変化方向と校正の位置")
lines(174,["600 万回・100 周期で、交換時刻ジッターの振幅に周期ごとに一定の傾きを加えた。各 24,000 反復。"],sz=9.85,col=gray)
def diag(label,r):
    return [label,pct(r,"fp"),pct(r,"power"),pct(r,"accuracy",3)]
labels=["条件","誤検出","検出力","σ が ±1% 内"]
table(187,[238,78,79,100],labels,[
    diag("冒頭に全校正、1 日あたり −1%",scan["front_slope-1"]),
    diag("地点ごとに前後、1 日あたり −1%",scan["bracket_slope-1"]),
    diag("冒頭に全校正、1 日あたり +1%",scan["front_slope1"]),
    diag("地点ごとに前後、1 日あたり +1%",scan["bracket_slope1"])],dy=23)
lines(326,["冒頭にまとめると、傾きの向きで誤検出が増えるか検出力が落ちる。前後校正は直線的な変化の",
           "一次の影響を打ち消す。表は感度試験の点推定で、境界付近の合格を確定するものではない。"],sz=9.95,step=16)
section(382,"700 万回案に残留相関を加えた場合")
table(397,[238,78,79,100],labels,[
    diag("基準、未校正の追加相関なし",check["large100"]),
    diag("A で +0.00030 毎秒、B は L² 比",scan["L2_1"]),
    diag("A で +0.00075 毎秒、B は L² 比",extra["plus_L2"]),
    diag("A で −0.00075 毎秒、B は L² 比",extra["minus_L2"])],1,22)
lines(530,["L は経路間隔。B に加えた相関率は A の (7.75 / 5.5)² 倍。順に 12 万、2.4 万、3.6 万、3.6 万反復。",
           "正の 0.00075 毎秒では σ の平均誤差は +0.0865 μm。移動検出と σ 精度の同時成功率は 72.01%。",
           "この大きさは弱点を調べるために設定した値。実機でこの相関が存在するかは未確認。"],sz=9.75,step=16)
section(602,"仮定と検証範囲")
lines(626,["振動、時刻ジッター、位置雑音、白色フロア率に、各 3% / √日 の独立なランダムウォークを設定。",
           "各過程は全地点で共有し、周期開始時に基準へ戻す。区間平均の共分散から全ブロックを生成した。",
           "固定誤差の標準偏差は順に 2%、0.4%、1%、5%。基準では A と B で同一の相対誤差とした。",
           "距離校正と残留位相は地点ごとに独立。装置設定を各ブロックの平均値で近似した。",
           "反転位置の予測は 19.577728 → 19.779943 μm。対照は B の固有曲線をずらして零点を A に合わせた。",
           "反転移動の判定境界は全計画で 0.001860438。環境の別の距離依存性や重力起源の識別は未検証。"],sz=9.65,step=17)
line(left,735,right,735)
txt(left,755,"実機で先に確かめる量",10.4,teal,True)
txt(left,774,"4 種の時系列、再安定化後の残り、校正ずれの配置間相関、L² に比例して残る未知の相関の上限。",9.8,maxw=span)
c.showPage()
c.save()
print(OUT)
