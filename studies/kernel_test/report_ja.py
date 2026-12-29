"""Optional vector report. Uses ReportLab and Windows Yu Gothic. No data generation."""
import csv
import json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
FILE=HERE.parents[1]/'output/pdf/kernel_test_ja.pdf'
FILE.parent.mkdir(parents=True,exist_ok=True)
for name,suffix in [('jp','M'),('bd','B')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/YuGoth'+suffix+'.ttc',subfontIndex=0))
W,H=A4
c=Canvas(str(FILE),pagesize=A4,invariant=1)
c.setTitle('DPと3成分ガウス雑音をどう見分けるか')
c.setAuthor('Quantum gravity theory / simulation study')
ink='#162F43'; soft='#486173'; green='#00776E'; orange='#B64B25'
light='#EDF5F4'; grey='#E1E8EB'; white='#FFFFFF'; muted='#F3F6F8'
def load(file):
    return json.loads((RESULTS/file).read_text(encoding='utf8'))
def read(file):
    with (RESULTS/file).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def label(x,y,s,size=10,color=ink,f='jp',align='l',maxw=None):
    if f in ('jp','bd'):
        face=pdfmetrics.getFont(f).face
        if any(ord(z) not in face.charWidths for z in s):
            raise ValueError([z for z in s if ord(z) not in face.charWidths])
    wid=pdfmetrics.stringWidth(s,f,size)
    if maxw and wid>maxw:
        size=size*maxw/wid
        if size<7.8:
            raise ValueError((s,size))
    c.setFont(f,size);c.setFillColor(HexColor(color))
    {'l':c.drawString,'c':c.drawCentredString,'r':c.drawRightString}[align](x,H-y,s)
def line(x,y,x2,y2,col=grey,w=.7,dash=None):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w)
    c.setDash(dash or [])
    c.line(x,H-y,x2,H-y2)
    c.setDash([])
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def circle(x,y,r,col):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,fill=1,stroke=0)
def block(y,lines,size=10.7,leading=17,x=40):
    for i,s in enumerate(lines):
        label(x,y+i*leading,s,size,maxw=W-40-x)
def section(y,s):
    rect(40,y-11,3,13,green);label(51,y,s,13.2,ink,'bd')
def start(i,tag,title,desc):
    rect(0,0,W,5,green)
    label(40,34,'QUANTUM GRAVITY    /    SIMULATION  '+str(i).zfill(2),9,green,'Helvetica-Bold')
    label(W-40,34,tag,9.4,soft,'bd','r')
    line(40,45,W-40,45)
    label(40,83,title,21.2,ink,'bd',maxw=W-80)
    block(108,desc,11.2,18)
    line(40,792,W-40,792)
    label(40,813,'量子重力のモデル比較    /    数値シミュレーション・実測データなし',8.7,soft)
    label(W-40,813,f'{i:02d}   /   04',9,soft,'Helvetica-Bold','r')
def table(y,widths,heads,body,h=25):
    for i,row in enumerate([heads]+body):
        a=y+h*i
        rect(40,a,sum(widths),h,ink if not i else (muted if i%2 else white))
        x=40
        for j,(s,w) in enumerate(zip(row,widths,strict=True)):
            x0=x+w-9 if j else x+9
            label(x0,a+h*.66,s,9.7 if i else 9.4,ink if i else white,
                  'bd' if j==0 or not i else 'jp','r' if j else 'l',w-17)
            x+=w
    line(40,y+h*(1+len(body)),555,y+h*(1+len(body)))
def callout(y,head,lines):
    rect(40,y,515,39+len(lines)*16,light)
    label(53,y+20,head,11.6,green,'bd')
    for i,s in enumerate(lines):
        label(53,y+40+16*i,s,10,ink,maxw=489)
def source(s):
    label(40,777,'数値資料   '+s,8.1,soft,maxw=515)
def path(points,col,thick=1.65,dash=None):
    c.setLineWidth(thick);c.setStrokeColor(HexColor(col));c.setDash(dash or [])
    p=c.beginPath();p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:p.lineTo(x,H-y)
    c.drawPath(p);c.setDash([])

start(1,'実験設計  /  結論','DPと3成分ガウス雑音をどう見分けるか',[
    '球の間隔 D を広げると、零点の近くでは重なっていた YY の曲線に差が出る。',
    '3成分の幅と強度をどこまで自由にするかで、有効な配置と必要な回数が変わる。'])
section(162,'経路間隔 L = 7.75 μm、保持 2.5 秒での予測差')
data=[r for r in read('distance.csv') if r['plan']=='short' and 18<=float(r['D'])<=135]
def xx(d):return 88+(d-18)*450/117
def yy(v):return 286-v*10300
for k in [-.006,-.003,0,.003,.006,.009]:
    y=yy(k)
    line(88,y,538,y,soft if k==0 else grey,1 if k==0 else .7)
    label(81,y+3,f'{k:+.3f}' if k else '0',8.7,soft,'Helvetica','r')
label(40,182,'YY の差（DP から前回の3成分を引いた値）',8.5,soft)
for k in [20,40,60,80,100,120]:
    label(xx(k),375,str(k),9,soft,'Helvetica','c')
for k in [22,62,102]:
    val=float(next(r['diff'] for r in data if float(r['D'])==k))
    x,y=xx(k),yy(val)
    line(x,194,x,358,soft,.6,[2,3])
    circle(x,y,4,green if val>0 else orange)
    label(x+6,y-{22:18,62:12,102:12}[k],f'{k} μm',9.3,green if val>0 else orange,'bd')
path([(xx(float(r['D'])),yy(float(r['diff']))) for r in data],green,1.8)
label(313,392,'2つの球の経路中点間の距離 D（μm）',9,soft,'jp','c')
section(426,'どの3成分を相手にするか')
table(443,[184,100,94,137],['比較条件','観測','本測定','DP での成績'],[
    ['前回の固定候補・元の4地点','XX と YY','600万回','検出 37.922%'],
    ['各幅・強度を独立に ±10%','3距離の YY','600万回','正答 99.690% ＊'],
    ['幅と強度が自由・環境既知','6距離と XX','3,200万回','検出 95.802%'],
    ['自由3成分・共通残差あり','8距離と XX','7,500万回','検出 97.870%以上']],26)
block(593,['＊ 3距離は基準値での正答率。範囲全体を見込む計算値は次ページ。1行目は別枠の校正24万窓を使用。',
           '   6・8距離では σ = 10 μm と信号強度を固定。検出は DP が真のとき3成分を棄却した割合。'],9.5,16)
callout(640,'前回の通過率と今回の検出率は、別の問いに答える',[
    '零点移動など3条件を通ったのは DP 87.966%、3成分 87.713%。両方が通りやすかった。',
    '今回は3成分を直接検定した。棄却しても、ほかの環境場や8成分まで排除できるとはいえない。'])
block(737,['各球の質量は 10 pg、半径は約 0.880 μm。縦配置で各 1 ms の同期交換を64回行う。'],9.6)
source('comparison.json   /   near.json   /   distance.csv   /   independent_mc.csv   /   width_bound.json   /   common.json')
c.showPage()

start(2,'前回の候補  /  3距離','3つの距離で YY の形を読む',[
    '各ショットで距離を無作為に選ぶ。102 μm のときだけ、測定した積の符号を反転する。',
    'その結果が +1 だった合計回数で判定できる。'])
ind=load('independent.json')
section(161,'測定計画   /   L = 7.75 μm、2.5 秒、合計600万回')
table(177,[86,100,77,122,130],['D（μm）','選択確率','符号','DP の YY','3成分の YY'],[
    [str(int(d)),f'{abs(w)*100:.1f}%','そのまま' if w>0 else '反転',f'{a:+.7f}',f'{b:+.7f}']
    for d,w,a,b in zip(ind['D'],ind['w'],ind['DP']['YY'],ind['G3']['YY'])],25)
block(301,['平均の予測値は  S = 0.084 YY(22) + 0.416 YY(62) − 0.500 YY(102)。',
           'DP は −0.012726、前回の3成分は −0.018962。判定の基準は −0.014640。'],10.7,17)
callout(342,'判定の順序',[
    'まず 62 μm の標本平均が −0.010 以上、または同地点の測定がゼロなら保留する。',
    '次に符号反転後の +1 が 2,958,481 回以上なら DP 側、2,953,679 回以下なら3成分側。',
    'その間は保留する。両端の境界は基準値での二項分布の各側 2.5% から決めた。'])
section(465,'条件ごとに10万回の模擬実験')
mc=read('independent_mc.csv')
def ic(model,case):
    r=next(v for v in mc if v['model']==model and v['case']==case)
    return [f"{int(r[k]):,}" for k in ['DP','G3','undecided']]
table(481,[211,104,100,100],['模擬した真のモデル','DP 側','3成分側','保留'],[
    [title]+ic(m,f) for title,m,f in [('DP・基準値','DP','nominal'),('3成分・基準値','G3','nominal'),
    ('DP・不利な条件の一例','DP','edge'),('3成分・不利な条件の一例','G3','edge')]],24)
block(624,['3成分は幅と強度の6値を各 ±10% まで独立に動かした。DP は σ = 9.5〜10.5 μm、',
           '強度倍率 0.9〜1.1。両者に全距離共通の残差を許した（L = 5.5 μm 換算で毎秒 ±0.00075）。',
           '数値的な分離幅 0.00170 と二項分布から求めた範囲内の正答率下限は 98.62%。',
           '各 YY に最大 0.0002 の追加偏りを見込むと 95.67%。保留も正答から除いた。'],10.2,17)
block(715,['注意　距離別に不利な符号の残差を入れると結果が変わる。上と同じ換算で毎秒 ±0.00075 を',
           '地点ごとに変えた基準 DP の例では、77,675 回を3成分側に誤判定した。'],10.1,17)
source('independent.json   /   independent_mc.csv   /   independent_budget.csv')
c.showPage()
start(3,'自由な3成分  /  6距離','再適合を許すなら、最遠点で XX も測る',[
    '3本の幅と強度が自由なら、3距離で DP の XX と YY をほぼ完全に再現できる。',
    'そこで YY を6距離に広げ、XX から局所減衰を拘束する。'])
section(160,'6距離の測定計画   /   L = 5.5 μm、5 秒、基準環境が既知')
six=load('mimic.json')['six']
table(177,[89,78,113,115,120],['軸・D（μm）','配分','DP の予測','再適合3成分','差 × 1,000'],[
    [key,f'{p*100:.0f}%',f'{x:+.6f}',f'{y:+.6f}',f'{(x-y)*1000:+.3f}'] for key,p,x,y in
    zip(['XX   127']+['YY   '+str(int(d)) for d in six['D']],six['weights'],six['DP'],six['G3'])],22)
block(375,['再適合は24通りの初期値から得た例。全地点で同じ3本を使う。各観測の配分で重み付けした',
           'DP との二乗平均平方根は 0.001157。幅の全域を分割した数値検査では下限 0.00110 を得た。'],10.1,16)
section(427,'本測定を増やすと、どこまで検出できるか')
for i,r in enumerate(load('width_bound.json')['trials'][:6]):
    a=449+i*20
    label(118,a+6,f"{r['N']//10000:,} 万回",9.1,soft,'bd','r')
    rect(131,a-3,345,10,muted)
    rect(131,a-3,345*r['rejects']/100000,10,green if r['N']==32000000 else '#7798A6')
    label(543,a+6,f"{r['rejects']/1000:.3f}%",9.5,ink,'bd','r')
line(131+345*.95,442,131+345*.95,560,orange,1,[3,2])
label(131+345*.95,575,'95%',8.7,orange,'Helvetica-Bold','c')
block(597,['各10万反復。3,200万回で、7つの標本平均と DP の重み付き距離が 0.0006672954 未満なら',
           '3成分を棄却する。DP の検出率は 95.802%（18条件の同時95%区間 95.61〜95.99%）。',
           '独立の再検証では DP は 95.712%、表の再適合3成分は 0.042%（42 / 100,000）を棄却。'],10.2,16)
callout(659,'5% は何を意味するか',[
    '数値的な分離下限を仮定すると、独立ショットの片側不等式で誤棄却を 5% 以下に抑えられる。',
    '幅の両端と格子間を評価し、求積の次数も変えて検算した。浮動小数点の丸めを含む厳密証明は',
    '行っていない。棄却できないときは結論を保留する。'])
source('mimic.json   /   refitted_mc.csv   /   width_bound.json   /   width_bound.md')
c.showPage()

start(4,'実験条件  /  誤判定の原因','どの条件を独立に確かめるか',[
    '6距離の本測定だけでは、σ と環境を正確に知っていることが重要になる。',
    '同じ3成分を相手に、未知量に応じた追加測定を比較した。'])
section(159,'固定した中心に対する感度   /   3,200万回、各10万反復')
table(176,[252,113,150],['真の DP に加えた変化','値','3成分の棄却率'],[
    ['基準','変化なし','95.802%'],
    ['共通の未補正交差率（毎秒）','+0.00010','72.577%'],
    ['共通の未補正交差率（毎秒）','±0.00075','両方 0%'],
    ['真の σ（基準 10 μm）','10.01 μm','87.455%'],
    ['全地点で読み出しの振幅が低下','1% 低下','0.754%']],24)
section(354,'未知量ごとの選択肢')
table(371,[160,152,95,108],['未知量と対策','測定と校正の合計','延べ保持日数','検出率の最小値'],[
    ['σ を予備測定で選ぶ','4,400万回','2,546 日','98.316%'],
    ['σ と共通残差を別々に測る','5,800万回 + 1 窓','3,356 日','96.912%'],
    ['共通残差を8距離で扱う','7,500万回','4,340 日','97.870%']],25)
block(495,['上2行では、127 μm の XX を先に400万回測り、σ を 9.90〜10.10 μm の21候補から選ぶ。',
           '1行目は環境既知の9条件、2行目はさらに共通残差を3通りに変えた27条件。各5万反復。',
           '2行目は候補場を拾わない独立センサーを仮定した。毎秒 +0.0001 のセンサー偏差があると、',
           'σ = 10 μm・真の残差ゼロで検出率は 71.976% に低下した。'],10.1,16)
block(575,['3行目は σ = 10 μm を固定し、共通残差を毎秒 −0.00075、0、+0.00075 とした各10万反復。',
           'D = 18、27、48、60、100、126、166、245 μm で YY、245 μm で XX を測る。',
           'この残差用のセンサーは不要だが、他の環境項は既知で、全期間で一定と仮定する。'],10.1,16)
callout(635,'3成分を退けても、重力起源の判定は残る',[
    'DP の空間核は正のガウス核の連続的な重ね合わせで書ける。8成分を入れた6距離検定でも',
    '95.533% の頻度で3成分を棄却した。雑音の成分数や空間依存を別の測定で制約する必要がある。'])
block(733,['日数は直列に保持した場合の合計。準備、切替、読出し、停止時間は含まない。最少回数は未確定。'],9.6)
source('adaptive.csv   /   common.json   /   refitted_mc.csv   /   width_bound.json')
c.showPage()
c.save()
print(FILE)
