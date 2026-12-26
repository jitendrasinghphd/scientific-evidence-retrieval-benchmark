import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

d = pd.read_csv("review.csv").query("mode == 'word'")
ink = "#142f49"
fig, axes = plt.subplots(1,2,figsize=(12,5.5))
fig.subplots_adjust(top=.68,bottom=.24,left=.115,right=.96,wspace=.47)
fig.text(.045,.89,"A correct citation can still lead to a wrong answer",fontsize=21,weight="bold",color=ink)
fig.text(.045,.81,"FLAN-T5-small    /    Word retrieval found 22 of 24 target figures. Each row represents eight claims.",fontsize=12,color=ink)
labels = ["yes","no","unknown"]
colors = LinearSegmentedColormap.from_list("teal",["#f0f5f7","#00796e"])
for ax, col, title in zip(axes,["answer","constrained"],["Free generation","Restricted to three labels"]):
    output = labels+["invalid"]
    m = pd.crosstab(d.reference,d[col]).reindex(index=labels,columns=output,fill_value=0).to_numpy()
    ax.imshow(m,cmap=colors,vmin=0,vmax=8,aspect="auto")
    for (i,j),v in np.ndenumerate(m):
        ax.text(j,i,str(v),ha="center",va="center",color="white" if v>=5 else ink,weight="bold",size=15)
    ax.set(xticks=range(4),xticklabels=output,yticks=range(3),yticklabels=labels)
    ax.set_title(title+"  •  "+str(np.trace(m))+"/24 correct",loc="left",fontsize=13,color=ink,pad=13,weight="bold")
    ax.tick_params(length=0,pad=7,colors=ink,labelsize=11)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Model verdict",color=ink,labelpad=8)
axes[0].set_ylabel("Reference verdict",color=ink)
fig.text(.045,.045,"Restricted decoding removed format errors, yet the model accepted all eight contradicted claims.",fontsize=12,color=ink)
fig.savefig("verdicts.png",dpi=150)
