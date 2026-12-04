# 밸런스 시뮬레이션: python3 tools/balance_sim.py <골 공식 scale(5.7)> <기본 전력 흔들기(3)> <판 수(15000)>
# 서버 경기 공식(supabase/020·022 play_half)을 그대로 흉내 내서, 정보량에 따른 적중률을 잰다.
import random, math, sys
ORDER="BRA KOR JPN NED ARG AUS FRA POL ENG SEN POR URU CRO USA MAR BEL GER DEN ESP SUI MEX IRN ITA SRB COL KSA SWE UKR CAN GHA TUN QAT".split()
P=dict(BRA=95,ARG=94,FRA=94,ENG=92,ESP=92,GER=91,POR=91,URU=91,NED=90,MAR=90,BEL=89,CRO=89,ITA=89,COL=88,SEN=87,JPN=86,MEX=86,USA=85,SUI=85,DEN=85,SWE=85,KOR=84,POL=83,SRB=83,UKR=82,AUS=81,IRN=81,CAN=80,TUN=79,KSA=78,GHA=78,QAT=77)
NV=dict(P); NV['ENG']+=2; NV['GER']+=2; NV['ITA']+=3  # 명성 (공개)
def pois(l):
    L=math.exp(-l);k=0;p=1
    while True:
        p*=random.random()
        if p<=L: return k
        k+=1
SC=float(sys.argv[1]); SH=int(sys.argv[2]); N=int(sys.argv[3])
def match(A,B):
    l=lambda d:min(1.5,0.6*math.exp(d/SC))
    ga=pois(l(A-B)); gb=pois(l(B-A)); ev=None
    if random.random()<.3: ev=(random.random()<.5, 4 if random.random()<.5 else 2)
    A2,B2=A,B
    if ev: 
        if ev[0]: A2-=ev[1]
        else: B2-=ev[1]
    ga+=pois(l(A2-B2)); gb+=pois(l(B2-A2))
    return (ga>gb) if ga!=gb else random.random()<1/(1+10**((B2-A2)/8))
def tourney(S):
    t=ORDER[:]; sf_losers=[]
    while len(t)>1:
        n=[]
        for i in range(0,len(t),2):
            a,b=t[i],t[i+1]; w=a if match(S[a],S[b]) else b; n.append(w)
            if len(t)==4: sf_losers.append(b if w==a else a)
        t=n
    a,b=sf_losers; third=a if match(S[a],S[b]) else b
    return t[0],third
def pick(E):
    # 예측: 추정 전력 E로 대진을 '강팀이 이긴다'고 따라가서 우승국·3위 고르기
    t=ORDER[:]; L=[]
    while len(t)>1:
        n=[]
        for i in range(0,len(t),2):
            a,b=t[i],t[i+1]; w=a if E[a]>=E[b] else b; n.append(w)
            if len(t)==4: L.append(b if w==a else a)
        t=n
    return t[0], max(L,key=lambda c:E[c])
levels=['명성만 (카드 0장)','절반 정보 (16팀만 앎)','완전 정보 (전부 앎)']
res={k:[0,0,0,0,0] for k in levels}; top1=0
for _ in range(N):
    S={c:p+random.randint(-SH,SH)+random.randint(-5,5) for c,p in P.items()}
    for c,d in zip(random.sample(ORDER,8),[-3,-3,-3,3,3,3,-2,-2]): S[c]+=d
    champ,third=tourney(S); top1+=champ==max(S,key=S.get)
    known=set(random.sample(ORDER,16))
    ests=[NV,{c:(S[c] if c in known else NV[c]) for c in P},S]
    # 경기 단위 정확도: 32강 16경기 승자 맞히기 (실제 경기 따로 굴림)
    for k,E in zip(levels,ests):
        c,t3=pick(E); r=res[k]; r[0]+=c==champ; r[1]+=t3==third; r[2]+=(c==champ and t3==third)
        for i in range(0,32,2):
            a,b=ORDER[i],ORDER[i+1]; w=match(S[a],S[b]); r[3]+=((E[a]>=E[b])==w); r[4]+=1
print(f"scale={SC} 흔들기±{SH}: 전력 1위 팀 우승 {top1/N:.0%}")
for k,r in res.items(): print(f"  {k:<16} 우승국 적중 {r[0]/N:.0%} | 3위 적중 {r[1]/N:.0%} | 둘 다 {r[2]/N:.1%} | 경기 승자 적중 {r[3]/r[4]:.0%}")
