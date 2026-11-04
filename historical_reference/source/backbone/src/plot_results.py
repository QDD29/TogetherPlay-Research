"""Rebuild the static figure from reviewed result tables; no font is bundled."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parents[1]
results=pd.read_csv(root/'results/primary_cold_results.csv').set_index('kind')
all_results=pd.read_csv(root/'results/all_metrics.csv')
baseline=float(all_results.loc[all_results['split'].eq('test') & all_results['transfer'].eq('TFIDF_cosine'),'ndcg20'].iloc[0])
order=['dimcl','lightgcn','xsimgcl','mf'];labels=['LightGCN＋DimCL','LightGCN','XSimGCL','BPR 矩阵分解']
fontpath=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
font=FontProperties(fname=str(fontpath)) if fontpath.exists() else FontProperties()
means=results.loc[order,'ndcg20_mean'].to_numpy();std=results.loc[order,'ndcg20_std'].to_numpy();y=np.arange(len(order))
fig,ax=plt.subplots(figsize=(10.5,5.1))
ax.errorbar(means,y,xerr=std,fmt='o',capsize=5,markersize=7)
ax.axvline(baseline,linestyle='--',linewidth=1.4,label=f'TF-IDF 内容基线：{baseline:.4f}')
ax.set_yticks(y,labels,fontproperties=font,fontsize=12);ax.invert_yaxis();ax.set_xlim(.105,.178)
ax.set_xlabel('冷启动 NDCG@20（越高越好）',fontproperties=font,fontsize=11)
ax.set_title('固定“参照＋差异扩散”流程：四种底座的实测比较',fontproperties=font,fontsize=15,pad=18)
for pos,mean,spread in zip(y,means,std):ax.text(mean+spread+.0015,pos,f'{mean:.4f}',va='center',fontsize=11)
ax.legend(prop=font,loc='lower right')
fig.text(.02,.025,'9,063 名用户、873 款冷游戏；点为三个端到端种子的均值，横线为种子标准差，不是95%置信区间。\n比较限定于本轮数据划分、CPU适配与训练预算；新老游戏混合排序另行评价。',fontproperties=font,fontsize=9)
fig.tight_layout(rect=(0,.11,1,1));(root/'figures').mkdir(exist_ok=True)
fig.savefig(root/'figures/cold_backbone_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
