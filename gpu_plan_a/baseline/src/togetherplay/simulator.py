"""Explicit synthetic world. Hidden state is never returned by feature_matrix().

This is a new, documented implementation, not the unavailable historical simulator.
"""
from __future__ import annotations
import numpy as np
from .common import ROOT,dump_json,sigmoid

ACTIONS=['none','personal','invite_u','invite_v','independent','linked']
EXPOSURES=np.array([0,1,1,1,2,2],dtype=np.int32)

class World:
    def __init__(self,d,config):
        self.d=d;self.config=config;self.s=config['simulation'];self.seed=config['seed']
        f=np.load(ROOT/'data'/'train_features.npz');b=np.load(ROOT/'checkpoints'/'backbone'/'embeddings.npz')
        self.user_embedding=b['users'];self.game_embedding=b['games'];us=f['user_stats'];gs=f['game_stats'];pr=f['profile'];ct=f['content']
        rng=np.random.default_rng(self.seed+101)
        self.taste=np.maximum(pr+rng.normal(0,.09,pr.shape),.005);self.taste/=np.linalg.norm(self.taste,axis=1,keepdims=True)
        self.content=ct/np.maximum(np.linalg.norm(ct,axis=1,keepdims=True),1e-6)
        self.role=np.clip(np.column_stack([pr[:,0]+pr[:,4],pr[:,1]+pr[:,3],pr[:,2]+pr[:,5]])*1.5+rng.normal(.22,.18,(d.n_users,3)),.03,.97)
        self.skill=np.clip(.20+us[:,1]*.75+rng.normal(0,.14,d.n_users),.05,.95)
        self.pace=np.clip(.25+.45*us[:,4]+rng.normal(0,.20,d.n_users),.05,.95)
        self.social=np.clip(.35+.5*us[:,3]+rng.normal(0,.17,d.n_users),.05,.95)
        self.need=np.clip(np.column_stack([ct[:,0]+ct[:,4],ct[:,1]+ct[:,3],ct[:,2]+ct[:,5]])*.65+.12+rng.normal(0,.07,(d.n_games,3)),.05,.9)
        self.difficulty=np.clip(.3+.4*gs[:,8]+rng.normal(0,.1,d.n_games),.1,.9)
        self.sync=np.clip(.4+.3*gs[:,2]+rng.normal(0,.1,d.n_games),.1,.9)
        self.requires_two=(rng.random(d.n_games)<self.s['two_person_fraction'])&(gs[:,0]>0)
        self.trust=np.clip(.35+.2*np.log1p(d.friends.shared_multiplayer_tag_games.to_numpy())/5+rng.normal(0,.12,len(d.friends)),.1,.95)
        self.competitive=gs[:,2];self.quality=gs[:,5]
        noise=self.s['measurement_noise'];obs=np.random.default_rng(self.seed+102)
        utraits=np.column_stack([self.role,self.skill,self.pace,self.social]);gtraits=np.column_stack([self.need,self.difficulty,self.sync])
        self.users=np.column_stack([b['users'],us,pr,np.clip(utraits+obs.normal(0,noise,utraits.shape),0,1)]).astype(np.float32)
        self.games=np.column_stack([b['games'],gs,ct,np.clip(gtraits+obs.normal(0,noise,gtraits.shape),0,1),self.requires_two.astype(float)]).astype(np.float32)
        self.user_norm=b['users']/np.maximum(np.linalg.norm(b['users'],axis=1,keepdims=True),1e-7)
        self.game_norm=b['games']/np.maximum(np.linalg.norm(b['games'],axis=1,keepdims=True),1e-7)

    def save_features(self):
        np.savez_compressed(ROOT/'data'/'observable_features.npz',users=self.users,games=self.games)
        dump_json(ROOT/'audit'/'simulation_visibility.json',dict(
            real=['ownership','friendship','training playtime-derived statistics','public tags','LightGCN embeddings'],
            synthetic_observed=['noisy role/skill/pace/social measurements','noisy game requirements','availability','session context','two-person eligibility flag'],
            synthetic_hidden=['unperturbed taste','unperturbed role/skill/pace/social','unperturbed difficulty/synchronization','pair trust'],
            exclusions='No hidden trait, expected utility, response probability or outcome appears in feature_matrix inputs.',
            caution='Noisy questionnaire attributes are synthetic, not observed Steam fields.',user_dim=self.users.shape[1],game_dim=self.games.shape[1],context_dim=9,
            action_names=ACTIONS,action_swap=[0,1,3,2,4,5],context_swap=[1,0,3,2,4,5,6,7,8]))

    def context(self,u,v,g,availability_u,availability_v,slot,duration,crowding):
        pu=np.sum(self.user_norm[u]*self.game_norm[g],axis=1);pv=np.sum(self.user_norm[v]*self.game_norm[g],axis=1)
        pair=np.sum(self.user_norm[u]*self.user_norm[v],axis=1)
        return np.column_stack([availability_u,availability_v,pu,pv,pair,np.sin(slot),np.cos(slot),duration,crowding]).astype(np.float32)

    def feature_matrix(self,c):
        return np.column_stack([self.users[c['u']],self.users[c['v']],self.games[c['g']],np.eye(6,dtype=np.float32)[c['a']],c['context']]).astype(np.float32)

    def truth(self,c,family):
        u,v,g,a,p=c['u'],c['v'],c['g'],c['a'],c['pair'];ctx=c['context'];n=len(a)
        affinity_u=np.sum(self.taste[u]*self.content[g],axis=1);affinity_v=np.sum(self.taste[v]*self.content[g],axis=1)
        solo_u=np.clip(.24+.42*affinity_u+.08*self.quality[g]-.07*ctx[:,8],.05,.92)
        solo_v=np.clip(.24+.42*affinity_v+.08*self.quality[g]-.07*ctx[:,8],.05,.92)
        trust=np.where(p>=0,self.trust[np.maximum(p,0)],0)
        pace_gap=np.abs(self.pace[u]-self.pace[v]);skill_gap=np.abs(self.skill[u]-self.skill[v])
        coverage=np.mean(np.maximum(self.role[u],self.role[v])-self.need[g],axis=1)
        social=(self.social[u]+self.social[v])/2
        bonus=np.zeros(n)
        if family=='fixed':bonus=.07+.10*trust+.04*social
        elif family=='similarity':bonus=.24*(1-pace_gap*2)*self.sync[g]+.03*trust
        elif family=='complement':bonus=.12+.36*coverage-.04*pace_gap
        elif family=='skill':bonus=.18-.28*np.abs((self.skill[u]+self.skill[v])/2-self.difficulty[g])-.12*skill_gap*self.competitive[g]
        elif family=='coordination':bonus=.12+.09*trust+.04*social
        elif family=='conflict':bonus=.10+.23*coverage-.24*pace_gap-.17*skill_gap*self.competitive[g]
        elif family=='threshold':bonus=np.where(np.all(np.maximum(self.role[u],self.role[v])>=self.need[g],axis=1),.20,-.14)
        elif family!='null':raise ValueError(family)
        asym=.08*(self.skill[v]-self.skill[u])*self.competitive[g] if family=='conflict' else np.zeros(n)
        joint_u=np.clip(solo_u+bonus+asym,.02,.98);joint_v=np.clip(solo_v+bonus-asym,.02,.98)
        au=sigmoid(-1.2+2.8*solo_u+.5*self.social[u]-.25*ctx[:,7]);av=sigmoid(-1.2+2.8*solo_v+.5*self.social[v]-.25*ctx[:,7])
        # Indirect exposure reduces the invited side's acceptance. Linked recommendations
        # have no blanket score bonus; their benefit operates through synchronization.
        av=np.where(a==2,av*(.42+.50*trust),av);au=np.where(a==3,au*(.42+.50*trust),au)
        au=np.where(a==0,0,au);av=np.where((a==0)|(a==1),0,av)
        availu=ctx[:,0];availv=ctx[:,1]
        rho=.25 if family=='coordination' else .15
        both_accept=(1-rho)*au*av+rho*np.minimum(au,av)
        both_accept=np.where(a<=1,0,both_accept)
        pu=au*availu;pv=av*availv;both=both_accept*availu*availv
        friction=1.1 if family=='coordination' else .45
        base_sync=np.clip(np.exp(-friction*(.6+self.sync[g]+pace_gap))*(.75+.25*trust),.03,.97)
        sync=np.where(a==5,np.clip(base_sync+.36*(1-base_sync),0,1),base_sync)
        sync=np.where(a==4,0,sync);sync=np.where(a<=1,0,sync)
        probs=np.column_stack([1-pu-pv+both,pu-both,pv-both,both*(1-sync),both*sync])
        requires=self.requires_two[g]
        # The synthetic two-person gate cancels unsuccessful group formation.
        probs[requires,0]+=probs[requires,1:4].sum(1);probs[requires,1:4]=0
        cost=EXPOSURES[a]*self.s['exposure_cost']+np.isin(a,[2,3])*self.s['invitation_cost']+(a==5)*self.s['linked_cost']
        outside=self.s['outside_option']
        values=np.column_stack([np.zeros(n),solo_u-outside,solo_v-outside,solo_u+solo_v-2*outside,joint_u+joint_v-2*outside])
        expected=(probs*values).sum(1)-cost
        assert np.all(probs>=-1e-8) and np.max(np.abs(probs.sum(1)-1))<1e-7
        return dict(expected=expected.astype(np.float32),probs=probs.astype(np.float32),solo_u=solo_u,solo_v=solo_v,joint_u=joint_u,joint_v=joint_v,
                    acceptance_u=au,acceptance_v=av,both_accept=both_accept,sync=sync,cost=cost,requires_two=requires)

    def execute(self,c,family,seed):
        t=self.truth(c,family);rng=np.random.default_rng(seed);n=len(c['a']);au=t['acceptance_u'];av=t['acceptance_v'];ba=t['both_accept']
        aprobs=np.column_stack([1-au-av+ba,au-ba,av-ba,ba]);r=rng.random(n);accept=(r[:,None]>np.cumsum(aprobs,axis=1)).sum(1)
        accepted_u=np.isin(accept,[1,3]);accepted_v=np.isin(accept,[2,3])
        partu=accepted_u&(rng.random(n)<c['context'][:,0]);partv=accepted_v&(rng.random(n)<c['context'][:,1])
        both=partu&partv;co=both&(rng.random(n)<t['sync'])
        state=partu.astype(int)+2*partv.astype(int);state[co]=4
        state[t['requires_two']&(state!=4)]=0;partu=np.isin(state,[1,3,4]);partv=np.isin(state,[2,3,4])
        muu=np.where(state==4,t['joint_u'],t['solo_u']);muv=np.where(state==4,t['joint_v'],t['solo_v']);k=self.s['beta_concentration']
        xu=rng.beta(muu*k,(1-muu)*k);xv=rng.beta(muv*k,(1-muv)*k)
        realized=partu*(xu-self.s['outside_option'])+partv*(xv-self.s['outside_option'])-t['cost']
        observed_u=partu&(rng.random(n)<self.s['feedback_rate']);observed_v=partv&(rng.random(n)<self.s['feedback_rate'])
        complete=((~partu)|observed_u)&((~partv)|observed_v)
        label=np.where(complete,realized,np.nan).astype(np.float32)
        observed_experience_u=np.where(observed_u,xu,np.nan).astype(np.float32);observed_experience_v=np.where(observed_v,xv,np.nan).astype(np.float32)
        ipw=(self.s['feedback_rate']**(-(partu.astype(int)+partv.astype(int)))).astype(np.float32)
        return dict(expected=t['expected'],realized=realized.astype(np.float32),state=state.astype(np.uint8),label=label,weight=ipw,
                    accepted_u=accepted_u,accepted_v=accepted_v,participated_u=partu,participated_v=partv,
                    experience_u=observed_experience_u,experience_v=observed_experience_v,feedback_complete=complete)

def subset(c,idx):return {k:v[idx] for k,v in c.items()}

def training_candidates(d,w,n,split,seed):
    rng=np.random.default_rng(seed);choices=np.flatnonzero(d.pair_split==split);pairs=rng.choice(choices,n,replace=True)
    games=np.array([rng.choice(d.shared_games(p)) for p in pairs],np.int32);uv=d.pairs[pairs]
    availability=rng.uniform(.35,1,(n,2));slots=rng.uniform(0,2*np.pi,n);dur=rng.uniform(.25,1.5,n);crowd=rng.uniform(0,1,n)
    # Four group actions and both corresponding personal alternatives share a context.
    out={k:[] for k in ['u','v','g','a','pair','context']}
    for action in range(1,6):
        copies=[0,1] if action==1 else [0]
        for side in copies:
            u=uv[:,side];v=u if action==1 else uv[:,1]
            pu=availability[:,side];pv=pu if action==1 else availability[:,1]
            keep=~w.requires_two[games] if action==1 else np.ones(n,bool)
            vals=dict(u=u,v=v,g=games,a=np.full(n,action,np.int32),pair=np.full(n,-1,np.int32) if action==1 else pairs,
                      context=w.context(u,v,games,pu,pv,slots,dur,crowd))
            for key in out:out[key].append(vals[key][keep])
    return {k:np.concatenate(v).astype(np.float32 if k=='context' else np.int32) for k,v in out.items()}

def market_candidates(d,w,split,seed,config,allowed_pair_ids=None):
    rng=np.random.default_rng(seed);mask=d.pair_split==split;edge_ids=np.flatnonzero(mask) if allowed_pair_ids is None else np.asarray(allowed_pair_ids,dtype=int)
    assert np.all(mask[edge_ids]), 'An explicitly allowed pair belongs to a different split'
    adj=[[] for _ in range(d.n_users)]
    for p in edge_ids:
        u,v=d.pairs[p];adj[u].append(v);adj[v].append(u)
    focal=int(rng.choice([i for i,a in enumerate(adj) if a]));roster=[focal];seen={focal};front=[focal]
    while front and len(roster)<config['users']:
        u=front.pop(int(rng.integers(len(front))));nb=np.array(adj[u],dtype=int);rng.shuffle(nb)
        for v in nb:
            v=int(v)
            if v not in seen:
                seen.add(v);roster.append(v);front.append(v)
                if len(roster)>=config['users']:break
    roster=np.array(sorted(roster),np.int32);included=np.zeros(d.n_users,bool);included[roster]=True
    active=edge_ids[included[d.pairs[edge_ids,0]]&included[d.pairs[edge_ids,1]]]
    us=[];vs=[];gs=[];acts=[];ps=[];personal=set()
    for u in roster:
        own=d.owned_games(u);legal=own[~w.requires_two[own]]
        for g in rng.choice(legal,min(len(legal),config['personal_games']),replace=False):personal.add((int(u),int(g)))
    for p in active:
        u,v=d.pairs[p];games=d.shared_games(p);games=rng.choice(games,min(len(games),config['games_per_edge']),replace=False)
        for g in games:
            if not w.requires_two[g]:personal.add((int(u),int(g)));personal.add((int(v),int(g)))
            for a in [2,3,4,5]:us.append(u);vs.append(v);gs.append(g);acts.append(a);ps.append(p)
    for u,g in sorted(personal):us.append(u);vs.append(u);gs.append(g);acts.append(1);ps.append(-1)
    # Explicit zero-value no recommendation options; allocator may equivalently leave users unmatched.
    for u in roster:us.append(u);vs.append(u);gs.append(d.owned_games(u)[0]);acts.append(0);ps.append(-1)
    u=np.asarray(us,np.int32);v=np.asarray(vs,np.int32);g=np.asarray(gs,np.int32)
    availability=np.zeros(d.n_users);availability[roster]=rng.uniform(.35,1,len(roster));slot=rng.uniform(0,2*np.pi);dur=rng.uniform(.25,1.5);crowding=rng.random()
    ctx=w.context(u,v,g,availability[u],availability[v],np.full(len(g),slot),np.full(len(g),dur),np.full(len(g),crowding))
    c=dict(u=u,v=v,g=g,a=np.asarray(acts,np.int32),pair=np.asarray(ps,np.int32),context=ctx)
    return c,roster
