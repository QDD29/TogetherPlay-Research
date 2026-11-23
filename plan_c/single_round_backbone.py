"""Compare empirical and learned per-game duration quantiles using training positives only."""
from single_round_model import ROOT,OUT,np,torch,nn,F,write_json

DATA=ROOT.parent/'.togetherplay_work/baseline/data'


def estimate():
    z=np.load(DATA/'dense_capped2000/interactions.npz')
    users=np.repeat(np.arange(len(z['indptr'])-1),np.diff(z['indptr']))
    games=z['game_index']
    minutes=np.log1p(z['playtime_forever'].astype(np.float64))
    split=z['positive_split']
    train=(split==1)&(minutes>0)
    val=(split==2)&(minutes>0)
    n_users,n_games=map(int,z['shape'])
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(1)
    def tensor(data,dtype):
        return torch.as_tensor(data,dtype=dtype,device=device)
    grid=np.array([.1,.25,.5,.75,.8,.9])
    q=tensor(grid,torch.float)
    support=np.bincount(games[train],minlength=n_games)
    empirical=np.tile(np.quantile(minutes[train],grid),(n_games,1))
    order=np.argsort(games[train])
    sorted_values=minutes[train][order]
    ends=np.cumsum(support)
    for game in np.flatnonzero(support):
        empirical[game]=np.quantile(sorted_values[ends[game]-support[game]:ends[game]],grid)
    g=tensor(games[train].astype('int64'),torch.long)
    u=tensor(users[train],torch.long)
    y=tensor(minutes[train],torch.float)
    torch.manual_seed(17)
    ft=np.load(DATA/'train_features.npz')
    meta=tensor(np.column_stack((ft['game_stats'],ft['content'])),torch.float)
    emb=nn.Embedding(n_games,12).to(device)
    net=nn.Sequential(nn.Linear(12+meta.shape[1],48),nn.ReLU(),nn.Linear(48,len(q))).to(device)
    opt=torch.optim.AdamW(list(emb.parameters())+list(net.parameters()),lr=.003)
    def thresholds(indices):
        inp=torch.cat((emb(indices),meta[indices]),1)
        return F.softplus(net(inp)).cumsum(1)
    for epoch in range(24):
        for batch in torch.randperm(len(y),device=device).split(8192):
            error=y[batch,None]-thresholds(g[batch])
            loss=torch.maximum(q*error,(q-1)*error).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        neural=thresholds(torch.arange(n_games,device=device)).cpu().numpy()
    path=OUT/'backbones'
    path.mkdir(parents=True,exist_ok=True)
    reports={}
    for name,threshold in [('empirical',empirical),('neural',neural)]:
        err=minutes[val,None]-threshold[games[val]]
        loss=np.maximum(grid*err,(grid-1)*err)
        covered=(err<=0)
        reports[name]={}
        for label,mask in [('all',np.ones(len(err),bool)),('support_lt100',support[games[val]]<100)]:
            if not mask.any():
                continue
            ids=games[val][mask]
            cover_by_game=[covered[mask][ids==i].mean(0) for i in np.unique(ids)]
            reports[name][label]=dict(n=int(mask.sum()),pinball=float(loss[mask].mean()),
                coverage=covered[mask].mean(0).tolist(),game_macro_coverage_mae=float(np.abs(cover_by_game-grid).mean()))
        labels=tensor((minutes[train,None]>=threshold[games[train]]).mean(1),torch.float)
        # Identical ID embedding towers and initialization, with supervision from quantile ranks.
        torch.manual_seed(17)
        ut=nn.Embedding(n_users,32).to(device)
        gt=nn.Embedding(n_games,32).to(device)
        opt=torch.optim.AdamW(list(ut.parameters())+list(gt.parameters()),lr=.015)
        for epoch in range(24):
            for batch in torch.randperm(len(y),device=device).split(8192):
                logits=(ut(u[batch])*gt(g[batch])).sum(1)/(32**.5)
                loss=F.binary_cross_entropy_with_logits(logits,labels[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
        np.savez_compressed(path/f'{name}.npz',users=ut.weight.detach().cpu().numpy(),
                            games=gt.weight.detach().cpu().numpy(),threshold=threshold,grid=grid)
    write_json(path/'validation.json',dict(grid=grid.tolist(),device=device,models=reports))
    print(path,flush=True)


if __name__=='__main__':
    estimate()
