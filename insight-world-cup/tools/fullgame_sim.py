# 한 판 전체 시뮬레이션: [SIZE=16] REFUND=1 CAP=3 python3 tools/fullgame_sim.py <판 수> <예측 변경 비용> tier
# REFUND=1 은 점수에 카드값을 포함(025 규칙). 성향별 1등 확률·칩·카드 판매량을 출력한다.
# 서버 규칙을 흉내 낸 한 판 전체 시뮬레이션 (6명, 성향별 플레이어)
import random, math, sys, statistics as st
from collections import Counter, defaultdict
ORDER="BRA KOR JPN NED ARG AUS FRA POL ENG SEN POR URU CRO USA MAR BEL GER DEN ESP SUI MEX IRN ITA SRB COL KSA SWE UKR CAN GHA TUN QAT".split()
P=dict(BRA=95,ARG=94,FRA=94,ENG=92,ESP=92,GER=91,POR=91,URU=91,NED=90,MAR=90,BEL=89,CRO=89,ITA=89,COL=88,SEN=87,JPN=86,MEX=86,USA=85,SUI=85,DEN=85,SWE=85,KOR=84,POL=83,SRB=83,UKR=82,AUS=81,IRN=81,CAN=80,TUN=79,KSA=78,GHA=78,QAT=77)
NV=dict(P); NV['ENG']+=2; NV['GER']+=2; NV['ITA']+=3
PRICE=dict(S=12,A=6,B=3)
import os
CAP=int(os.environ.get('CAP','3')); PS=float(os.environ.get('PS','1')); REFUND=float(os.environ.get('REFUND','0'))
MP=float(os.environ.get('MP','2')); SIZE=int(os.environ.get('SIZE','32')); CH=float(os.environ.get('CH','50')); TH=float(os.environ.get('TH','25'))
PRICE={k:max(1,round(v*PS)) for k,v in PRICE.items()}
PRICE.update({k:int(os.environ[k+'P']) for k in 'SAB' if k+'P' in os.environ})  # SP=15 AP=5 BP=3 처럼 카드값 직접 지정
POOL=os.environ.get('POOL')=='1'  # 1: 우승·3위 상금을 맞힌 사람끼리 나눠 갖기
def pois(l):
    L=math.exp(-l);k=0;p=1
    while True:
        p*=random.random()
        if p<=L: return k
        k+=1
K=float(os.environ.get('K_','5.7')); LG=float(os.environ.get('LG','8')); CAPG=float(os.environ.get('CAPG','1.5'))  # 경기 결과의 전력 반영 (033: 4 / 5 / 2)
lam=lambda d:min(CAPG,0.6*math.exp(d/K))
def odds(pool,team):
    tot=sum(pool.values()); return min(10,max(1.1,round((tot+10)/(pool.get(team,0)+5),1)))
pwin=lambda d:1/(1+10**(-d/5))  # 플레이어가 느끼는 승리 확률 (전력 차이 d)
TYPES={'정보파':dict(cards=9,reserve=15,bet=CAP),'균형파':dict(cards=1,reserve=25,bet=max(2,CAP-2)),'재투자파':dict(cards=9,reserve=45,bet=CAP),'배팅파':dict(cards=0,reserve=0,bet=CAP),'소극파':dict(cards=0,reserve=0,bet=1)}
LINEUP=['정보파','정보파','균형파','재투자파','배팅파','소극파']
def play(npl=6):
    S={c:p+random.randint(-3,3)+random.randint(-5,5) for c,p in P.items()}
    for c,d in zip(random.sample(ORDER,8),[-3,-3,-3,3,3,3,-2,-2]): S[c]+=d
    pl=[dict(t=LINEUP[i%len(LINEUP)],chips=50.0,know={},cards=Counter(),pred=None,early=[True,True],minc=50,pen=0,spentc=0,betin=0,betout=0) for i in range(npl)]
    def learn(p,teams,noise):
        for c in teams: p['know'][c]=S[c]+random.uniform(-noise,noise)
    for p in pl: learn(p,[random.choice(ORDER)],2)  # 시작 B카드 1장 (16강이면 대회에 없는 팀일 수도 있지만 영향 작음)
    E=lambda p,c:p['know'].get(c,NV[c])
    total=dict(S=5,A=2*npl,B=3*npl); sold=Counter(); soldout=Counter()
    def released(g,r):
        if g=='S': return 5 if r>=5 else 3
        t=total[g]; return t if r>=7 else math.ceil(t*.75) if r>=5 else math.ceil(t*.5)
    alive=set(ORDER); bracket=ORDER[:]; rounds=[]
    # 라운드 구성: 1-4 32강(4경기씩), 5-6 16강, 7 8강, 8 4강, 9 3위전, 10 결승
    r16=[];qf=[];sf=[];sfl=[];champ=third=None
    rnd=0
    def strongest_known(p,teams,k):
        return sorted(teams,key=lambda c:-E(p,c))[:k]
    def buy(p,r):
        cfg=TYPES[p['t']]
        if cfg['cards']==0: return
        bought=0
        for g in ['S','A','B']:
            if g=='S' and p['cards']['S']: continue
            while bought<cfg['cards'] and p['chips']-PRICE[g]>=cfg['reserve'] and sold[g]<released(g,r):
                if p['t']=='균형파' and g=='S' and p['chips']<30: break
                sold[g]+=1; p['cards'][g]+=1; p['chips']-=PRICE[g]; p['spentc']+=PRICE[g]; bought+=1
                al=list(alive)
                if g=='S': learn(p,sorted(al,key=lambda c:-S[c])[:4],0)
                elif g=='A': learn(p,random.sample(al,min(2,len(al))),1)
                else: learn(p,[random.choice(al)],2)
                if sold[g]>=released(g,r): soldout[(g,r)]=1
                if p['t']=='균형파': break
            if p['t']=='균형파' and bought: break
    def window(matches,r,win,pools,bets,h1=None,ev=None):
        order=pl[:]; random.shuffle(order)
        for p in order: buy(p,r)
        for p in order:
            amt=min(TYPES[p['t']]['bet'],int(p['chips']))
            if amt<1: p['pen']+=1; p['chips']=max(0,p['chips']-1); continue
            # 가장 확신하는 경기부터 1칩씩
            scored=[]
            for i,(a,b) in enumerate(matches):
                d=E(p,a)-E(p,b)
                if h1: d+=2.5*(h1[i][0]-h1[i][1])  # 하프타임: 스코어 반영
                if ev and ev[i]: d+= -3 if ev[i]==a else 3
                pk=a if d>=0 else b; pr=pwin(abs(d))
                if win=='half':  # 하프타임엔 배당이 보이므로 기대값으로 고르기
                    oa,ob=odds(pools[i],a),odds(pools[i],b)
                    pa=pwin(d); pk,val=(a,pa*oa) if pa*oa>=(1-pa)*ob else (b,(1-pa)*ob)
                    scored.append((val,i,pk))
                else: scored.append((pr,i,pk))
            scored.sort(reverse=True)
            for k in range(amt):
                _,i,pk=scored[k%len(scored)]
                pools[i][pk]=pools[i].get(pk,0)+1; bets.append((p,i,pk,1)); p['chips']-=1; p['betin']+=1
    def play_round(matches,r):
        pools=[{} for _ in matches]; bets=[]
        window(matches,r,'pre',pools,bets)
        guess={id(p):[a if E(p,a)>=E(p,b) else b for a,b in matches] for p in pl}  # 경기마다 무료 승패 예측
        res=[]; h1=[]; evs=[]
        for a,b in matches:
            ga,gb=pois(lam(S[a]-S[b])),pois(lam(S[b]-S[a])); h1.append((ga,gb))
            ev=None
            if random.random()<.3: ev=random.choice([a,b]); 
            evs.append(ev)
        if r<10: window(matches,r,'half',pools,bets,h1,evs)
        winners=[]
        for i,(a,b) in enumerate(matches):
            A,B=S[a],S[b]
            if evs[i]==a: A-=random.choice([2,4])
            elif evs[i]==b: B-=random.choice([2,4])
            ga=h1[i][0]+pois(lam(A-B)); gb=h1[i][1]+pois(lam(B-A))
            w=(a if ga>gb else b) if ga!=gb else (a if random.random()<1/(1+10**((B-A)/LG)) else b)
            winners.append(w)
        for p,i,pk,c in bets:
            if pk==winners[i]: pay=c*odds(pools[i],pk); p['chips']+=pay; p['betout']+=pay
        for p in pl:
            p['minc']=min(p['minc'],p['chips'])
            p['picks']=p.get('picks',0)+sum(g==w for g,w in zip(guess[id(p)],winners))
        return winners
    def predict(p,cost=0):
        # 대진을 '더 강하다고 아는 팀이 이긴다'로 따라가서 우승국·3위 고르기
        t=[c for c in bracket if c in alive] if False else None
        cur=[x for x in cur_bracket]; L=[]
        while len(cur)>1:
            n=[]
            for i in range(0,len(cur),2):
                a,b=cur[i],cur[i+1]; w=a if E(p,a)>=E(p,b) else b; n.append(w)
                if len(cur)==4: L.append(b if w==a else a)
            cur=n
        return cur[0], max(L,key=lambda c:E(p,c))
    cur_bracket=ORDER[:]
    # 32강 (SIZE=16 이면 건너뛰고 무작위 16팀으로 16강부터, 예측은 16강 첫 라운드 전에)
    w32=[]
    if SIZE==16:
        w32=random.sample(ORDER,16); alive.intersection_update(w32); cur_bracket=w32[:]
        for p in pl:
            if p['t']!='소극파' or random.random()<.7: p['pred']=list(predict(p)); p['first']=list(p['pred'])
    for r in (range(1,5) if SIZE==32 else []):
        ms=[(ORDER[2*k],ORDER[2*k+1]) for k in range((r-1)*4,r*4)]
        w=play_round(ms,r); w32+=w
        for (a,b),x in zip(ms,w): alive.discard(b if x==a else a)
        if r==4:
            for p in pl:
                if p['t']!='소극파' or random.random()<.7: p['pred']=list(predict(p)); p['first']=list(p['pred'])
                else: p['pen']+=0
    cur_bracket=w32
    for p in pl:
        if p['pred'] is None: p['chips']=max(0,p['chips']-10); p['pen']+=10
    w16=[]
    for r in (5,6):
        ms=[(w32[2*k],w32[2*k+1]) for k in range((r-5)*4,(r-4)*4)]
        w=play_round(ms,r); w16+=w
        for (a,b),x in zip(ms,w): alive.discard(b if x==a else a)
    cur_bracket=w16
    ms=[(w16[2*k],w16[2*k+1]) for k in range(4)]; w8=play_round(ms,7)
    for (a,b),x in zip(ms,w8): alive.discard(b if x==a else a)
    cur_bracket=w8
    # 4강 전 예측 변경 (탈락한 예측만, 항목당 5칩)
    for p in pl:
        nc,nt=predict(p)
        if p['pred'] is None: p['pred']=[nc,nt]; p['early']=[False,False]; p['chips']-=10; continue
        for k,new in ((0,nc),(1,nt)):
            if p['pred'][k] not in alive and p['chips']>=CC: p['pred'][k]=new; p['early'][k]=False; p['chips']-=CC
    ms=[(w8[0],w8[1]),(w8[2],w8[3])]; w4=play_round(ms,8)
    losers=[b if x==a else a for (a,b),x in zip(ms,w4)]
    third=play_round([(losers[0],losers[1])],9)[0]
    champ=play_round([(w4[0],w4[1])],10)[0]
    for p in pl:  # 3위 예측 분석: 16강 전 예측 기준
        f=p.get('first')
        if not f: continue
        T3['n']+=1; T3['champ']+=f[0]==champ; T3['third']+=f[1]==third; T3['third_sf']+=f[1] in w8
        T3['third_final2']+=f[1] in w4+losers and f[1]!=champ; T3['top4']+=f[1] in w8
        T3['final_third']+=p['pred'][1]==third; T3['final_champ']+=p['pred'][0]==champ
    rows=[]
    for p in pl:
        ch=p['pred'][0]==champ; th=p['pred'][1]==third
        tier=1 if ch and th else 2 if ch else 3 if th else 4
        early=(ch and p['early'][0])+(th and p['early'][1])
        bonus=(20 if p['early'][0] else 10)*ch+(10 if p['early'][1] else 5)*th
        pts=(4 if p['early'][0] else 1)*ch+(2 if p['early'][1] else 0.5)*th
        p['early_hits']=early; p['late']=(ch and not p['early'][0])+(th and not p['early'][1])
        if MODE=='pick':  # 승패 예측 MP점씩 + 우승 CH점 + 3위 TH점 + 남은 칩 (POOL 이면 맞힌 사람 수로 나눔)
            nch=sum(q['pred'][0]==champ for q in pl) if POOL else 1; nth=sum(q['pred'][1]==third for q in pl) if POOL else 1
            rows.append((0,0,-(p['chips']+MP*p['picks']+CH*ch/max(1,nch)+TH*th/max(1,nth)),p)); continue
        rows.append((0,0,-(p['chips']+bonus*float(os.environ.get('K','1'))),p) if MODE=='score' else (tier,-early,-(p['chips']+bonus),p) if MODE=='tier' else (-early,tier,-(p['chips']+bonus),p) if MODE=='early' else (-pts,0,-(p['chips']+bonus),p))
    for r_ in rows: r_[3]['score']=-r_[2]+REFUND*r_[3]['spentc']
    rows=[(a,b,-p['score'],p) for a,b,c,p in rows]
    rows.sort(key=lambda x:x[:3])
    global tiebreak
    tiebreak+= rows[0][:2]==rows[1][:2]
    return pl,rows,champ==max(S,key=S.get),sold,soldout,tier_counts(rows)
def tier_counts(rows): return Counter(r[0] for r in rows)
tiebreak=0
T3=Counter()
random.seed(11); N=int(sys.argv[1]); CC=int(sys.argv[2]); MODE=sys.argv[3]
win=Counter(); stat=defaultdict(lambda:defaultdict(list)); top=0; soldsum=Counter(); so=Counter(); tiers=Counter()
for _ in range(N):
    pl,rows,t1,sold,soldout,tc=play()
    top+=t1; soldsum.update(sold); so.update(soldout); tiers.update(tc)
    win[rows[0][3]['t']]+=1
    for rank,(tier,e,sc,p) in enumerate(rows):
        s=stat[p['t']]; s['final'].append(p['chips']); s['min'].append(p['minc']); s['tier'].append(tier)
        s['cards'].append(sum(p['cards'].values())); s['spent'].append(p['spentc']); s['net'].append(p['betout']-p['betin']); s['pen'].append(p['pen']); s['rank'].append(rank+1); s['eh'].append(p['early_hits']); s['lh'].append(p['late']); s['picks'].append(p.get('picks',0))
cnt=Counter(LINEUP)
import statistics as st2
for t in TYPES:
    f=sorted(stat[t]['final']); print(f'  {t} 최종칩 분포: 하위10% {f[len(f)//10]:.0f} / 중간 {f[len(f)//2]:.0f} / 상위10% {f[len(f)*9//10]:.0f} / 최고 {f[-1]:.0f}')
print(f'  1등이 칩 수로 갈린 판: {tiebreak/N:.0%}')
print(f"[{N}판, 변경비용 {CC}, 순위방식 {MODE}] 전력 1위 팀 우승 {top/N:.0%}")
for t in TYPES: print(f'  {t} 일찍 맞힌 개수 평균 {st.mean(stat[t]["eh"]):.2f}, 늦게(4강 전 변경) 맞힌 개수 {st.mean(stat[t]["lh"]):.2f}')
print(f"{'성향':<5}{'인원':>3}{'1등 확률(1인)':>12}{'평균순위':>8}{'둘다적중':>8}{'우승만':>7}{'최종칩':>7}{'최저칩<5':>8}{'칩0':>6}{'카드':>6}{'카드지출':>8}{'배팅손익':>8}{'벌칙칩':>6}")
for t in TYPES:
    s=stat[t]; n=len(s['final'])
    print(f"{t:<5}{cnt[t]:>3}{win[t]/N/cnt[t]:>12.0%}{st.mean(s['rank']):>8.1f}{sum(x==1 for x in s['tier'])/n:>8.0%}{sum(x==2 for x in s['tier'])/n:>7.0%}{st.mean(s['final']):>7.1f}{sum(x<5 for x in s['min'])/n:>8.0%}{sum(x<1 for x in s['min'])/n:>6.0%}{st.mean(s['cards']):>6.1f}{st.mean(s['spent']):>8.1f}{st.mean(s['net']):>+8.1f}{st.mean(s['pen']):>6.1f}")
print('  승패 예측 적중(32경기 중):',{t:round(st.mean(stat[t]['picks']),1) for t in TYPES})
print('판당 평균 판매:',{g:round(soldsum[g]/N,1) for g in 'SAB'},'(6명 최대 S5 A12 B18)')
print('입고분 매진 비율:',{f"{g}-R{r}":f"{so[(g,r)]/N:.0%}" for g in 'SAB' for r in (1,2,3,4,5,6,7,8) if so[(g,r)]})
n=T3['n']
print(f"[3위 분석] 16강 전 예측: 우승 적중 {T3['champ']/n:.0%}, 3위 적중 {T3['third']/n:.0%}, 3위로 찍은 팀이 4강 진출 {T3['third_sf']/n:.0%} / 최종(4강 전 변경 포함): 우승 {T3['final_champ']/n:.0%}, 3위 {T3['final_third']/n:.0%}")
