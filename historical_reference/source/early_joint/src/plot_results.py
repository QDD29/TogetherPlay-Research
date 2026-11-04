from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];d=pd.read_csv(r/'results/all_results.csv');font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
worlds=['heterogeneous','coordination_high','no_social','organic_high','no_overlap','asymmetric','coordination_to_no_social','coordination_to_nonlinear_shift']
labels=['伙伴与游戏共同影响体验','协调障碍大','没有共同体验加成','本来就容易约局','时间不重合','双方收益相反','迁移到无加成环境','迁移到新体验机制']
def gain(w):
 t=d[d.world==w].pivot(index='seed',columns='policy',values='mean_net_gain_per_pair');return (t.proposed_safe-t.independent).to_numpy()
g=[gain(w) for w in worlds];y=np.arange(8);fig,ax=plt.subplots(figsize=(11.2,6.3))
ax.errorbar([a.mean() for a in g],y-.10,xerr=[a.std(ddof=1) for a in g],fmt='o',capsize=4,label='主实验：截断分数映射')
s=[gain('smooth_'+w) for w in worlds[:6]];ax.errorbar([a.mean() for a in s],y[:6]+.13,xerr=[a.std(ddof=1) for a in s],fmt='s',capsize=4,label='补充实验：平滑分数映射')
ax.axvline(0,linestyle=':',linewidth=1);ax.set_yticks(y,labels,fontproperties=font,fontsize=11);ax.invert_yaxis();ax.set_xlabel('相对独立个人推荐的模拟净收益差值／对',fontproperties=font);ax.set_title('共同推荐收益依赖环境；机制变化后可能不如个人推荐',fontproperties=font,fontsize=15,pad=16);ax.legend(prop=font,loc='lower right')
fig.text(.02,.02,'真实 Steam 表征和拥有集合＋人为设定的共同体验／响应机制；不是实际玩家收益。\n点为三个模拟种子的均值，横线为种子标准差；不代表真实人群的置信区间。',fontproperties=font,fontsize=9);fig.tight_layout(rect=(0,.09,1,1));fig.savefig(r/'figures/simulation_policy_gains.png',dpi=180,bbox_inches='tight');plt.close(fig)
