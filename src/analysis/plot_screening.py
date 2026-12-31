"""Plot the screening figures from aggregate tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.text import Text
from matplotlib.patches import Rectangle
typeface='Arial' if 'Arial' in {f.name for f in fm.fontManager.ttflist} else 'DejaVu Sans'
plt.rcParams.update({'font.family':typeface,'font.size':8.6,'text.color':'#1C3445',
    'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':True,
    'xtick.color':'#42586A','ytick.color':'#213747','savefig.facecolor':'white',
    'axes.facecolor':'white','axes.edgecolor':'#ADBBC4','axes.linewidth':.6,'figure.dpi':155})
W=6645910/12700
ink='#183346'; sub='#425D6C'; main='#20598C'; blue='#426F9B'; orange='#B15D27'
grid='#DCE5E8'; base='#AAB7C2'
def canvas(h):
    f=plt.figure(figsize=(W/72,h/72))
    def put(x,y,s,size=8.6,color=ink,bold=False,align='left',**props):
        return f.text(x/W,1-y/h,s,ha=align,va='center',fontsize=size,color=color,
                      fontweight=('bold' if bold else 'normal'),**props)
    return f,put
def require_matplotlib_panel_alignment(fig,labels,file):
    fig.canvas.draw()
    ren=fig.canvas.get_renderer()
    bb=np.array([np.array(a.get_window_extent(ren).bounds)*72/fig.dpi for a in fig.axes])
    ll=np.array([np.array(a.get_window_extent(ren).bounds)*72/fig.dpi for a in labels])
    errs=[]
    for arr in [bb,ll]:
        for q,t in [(0,1),(2,3)]:
            errs.append(abs(arr[q,1]-arr[t,1]))
        for q,t in [(0,2),(1,3)]:
            errs.append(abs(arr[q,0]-arr[t,0]))
    errs.extend([np.ptp(bb[:,2]),abs(bb[0,3]-bb[1,3]),abs(bb[2,3]-bb[3,3])])
    file.write_text(json.dumps(dict(axes_pt=bb.tolist(),titles_pt=ll.tolist(),errors_pt=errs),indent=2))
    assert max(errs)<1.5,errs
def finish(f,code,out):
    f.canvas.draw()
    ren=f.canvas.get_renderer()
    rects=[]
    for t in f.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():continue
        b=t.get_window_extent(ren)
        if b.width*b.height<.01:continue
        if not (b.x0>=0 and b.x1<=f.bbox.width and b.y0>=0 and b.y1<=f.bbox.height):
            raise ValueError(('outside',t.get_text(),b))
        rects.append((t.get_text(),b))
    overlap=[(s,t) for j,(s,b) in enumerate(rects) for t,c in rects[j+1:] if b.overlaps(c)]
    assert not overlap,overlap
    f.savefig(out/(code+'.pdf'),metadata={'Creator':'Matplotlib','Title':code})
    f.savefig(out/(code+'.png'),dpi=600)
    plt.close(f)


def fig15(out):
    data=pd.read_csv(out/'fig15.csv')
    h=1847850/12700
    f,txt=canvas(h)
    ax=f.add_axes([0,0,1,1]); ax.set(xlim=(0,W),ylim=(h,0));ax.axis('off')
    ax.add_patch(Rectangle((1.2,22.5),W-2.4,17.8,facecolor='#E6F0FA',ec='none'))
    ax.add_patch(Rectangle((1.2,22.5),2.3,17.8,fc=main,ec='none'))
    ax.add_patch(Rectangle((1.2,1.1),W-2.4,19.9,fc='#F0F3F6',ec='none'))
    ax.plot([1.2,W-1.2],[21.2]*2,color='#58758D',lw=.75)
    ax.plot([1.2,W-1.2],[94.5]*2,color='#B6C6CE',lw=.7)
    for x,label,ha in [(8,'Selection method','left'),(140,'Spearman ρ (95% CI)','center'),(219,'AUC','center'),(355,'Low-rated share among 216 selections','center'),(496,'Count','center')]:
        txt(x,11.2,label,8.65,ink,True,ha)
    start=251; end=413
    for v in [0,20,40,60]:
        x=start+v/60*(end-start)
        ax.plot([x,x],[23,132],lw=.65,color=('#AFC0C6' if not v else '#D7E1E4'),zorder=1)
        txt(x,139.1,f'{v}%',7.5,sub,False,'center')
    for j,(r,y) in enumerate(zip(data.itertuples(index=False),[31.4,49.2,67.0,84.8,105.7,123.5])):
        best=(j==0); random=(r.status=='expected')
        tcol=main if best else ink
        col=main if best else (base if random else '#7397B8')
        txt(8,y,r.method,9,tcol,best)
        rho='–' if random else f'{r.rho:.3f} ({r.lo:.3f}–{r.hi:.3f})'
        auc='–' if random else f'{r.auc:.3f}'
        txt(140,y,rho,8.6,tcol,best,'center')
        txt(219,y,auc,8.6,tcol,best,'center')
        length=r.proportion/.6*(end-start)
        ax.add_patch(Rectangle((start,y-4.2),length,8.4,fc=col,ec='none',zorder=3))
        txt(455,y,f'{100*r.proportion:.1f}%',9,tcol,best,'right')
        txt(496,y,('≈' if random else '')+f'{r.count:.0f}',9.3,tcol,best,'center')
    finish(f,'Figure_15',out)


def fig23(out):
    main='#00776E'
    h=4167165/12700
    f,txt=canvas(h)
    def panel(x,y,w,hh):
        return f.add_axes([x/W,(h-y-hh)/h,w/W,hh/h])
    a,b,c,d=[panel(x,top,186.5,ht) for top,ht in [(42,78),(178,118)] for x in (45,309)]
    labs=[]
    for j,(l,title) in enumerate(zip('abcd',['Feature and composite scores','Type and neighborhood scores','Low-rated share in the lowest-F 10%','Gain over matched random sampling'])):
        x=3.2+264*(j%2);y=29.3 if j<2 else 164.5
        labs.append(txt(x,y,l,11.1,ink,True))
        txt(x+14,y,title,9.5,ink,True)
    cols=['#326B9B','#BB632D','#378577'];shapes=['o','s','D'];levels=[.50,.65,.75]
    txt(132,9.1,'Denoising strength',8.5,sub,True)
    for j,(co,mark,lev) in enumerate(zip(cols,shapes,levels)):
        x=222+j*54
        f.add_artist(plt.Line2D([x/W],[1-9.1/h],marker=mark,ms=4.9,mec='none',mfc=co,linestyle='None',transform=f.transFigure))
        txt(x+8,9.1,f'{lev:.2f}',8.5,ink)
    def layout(ax,lims,xticks,labels,ref):
        ax.set_xlim(*lims);ax.set_xticks(xticks,labels=labels)
        ax.tick_params(axis='x',length=2.4,pad=3,labelsize=7.8,width=.6,color='#8396A0')
        ax.tick_params(axis='y',length=0,pad=5,labelsize=8.5)
        for sp in ['left','top','right']:ax.spines[sp].set_visible(False)
        for x in xticks:
            if x!=ref:ax.axvline(x,color=grid,lw=.55,zorder=0)
        ax.axvline(ref,color='#65838F',linestyle=(0,(3,2)),lw=.9,zorder=1)
    def error(ax,x,lo,hi,y,co,mark,ms=4.8):
        assert lo<=x<=hi
        ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=mark,lw=1.15,capsize=2.1,capthick=.85,ms=ms,mew=.75,mec=co,mfc=co,color=co,zorder=4)
    top=pd.read_csv(out/'fig23ab.csv').set_index(['metric','denoise'])
    for ax,metrics in [(a,['F','S']),(b,['C','N'])]:
        xs=[0,.025,.05,.075,.10]
        layout(ax,(-.005,.106),xs,[f'{x:.3f}' for x in xs],0)
        ax.set_ylim(5.9,-.9)
        ax.set_yticks([.75,4.25],labels=metrics)
        for t in ax.get_yticklabels():t.set_fontweight('bold');t.set_fontstyle('italic');t.set_fontsize(9.5)
        ax.axhline(2.5,lw=.7,color='#D7E1E5')
        for mi,met in enumerate(metrics):
            for j,(co,mark,lev) in enumerate(zip(cols,shapes,levels)):
                r=top.loc[(met,lev)]
                error(ax,r.paired_mean_difference,r.ci95_low,r.ci95_high,mi*3.5+.75+(j-1)*1,co,mark,4.15)
    txt(W/2,143.5,'Mean difference in regional score (optimized − baseline)',8.6,sub,False,'center')
    f.add_artist(plt.Line2D([3/W,1-3/W],[1-152/h]*2,lw=.65,color='#CCD9DD',transform=f.transFigure))
    df=pd.read_csv(out/'fig23cd.csv')
    pos=[0,1,2,3,4.3,5.3,6.3]
    layout(c,(0,100),[0,25,50,75,100],['0%','25%','50%','75%','100%'],25)
    layout(d,(-10,45),[-10,0,10,20,30,40],['−10','0','10','20','30','40'],0)
    for ax in [c,d]:
        ax.set_ylim(6.9,-.6)
        ax.set_yticks(pos,labels=[s.replace('Review','Round') for s in df.series])
        ax.axhline(3.65,lw=.7,color='#BECED4')
        for t in ax.get_yticklabels():t.set_fontsize(8.25)
    for j,(y,r) in enumerate(zip(pos,df.itertuples(index=False))):
        co=main if j<4 else orange; mark='o' if j<4 else 's'
        for ax,value,lo,hi,x,label in [
            (c,r.F_share,r.F_low,r.F_high,260,f'{r.F_share*100:.1f}%'),
            (d,r.gain,r.gain_low,r.gain_high,W-2.5,f'+{r.gain*100:.1f}')]:
            error(ax,100*value,100*lo,100*hi,y,co,mark,4.5)
            txt(x,178+(y+.6)/7.5*118,label,8.35,co,True,'right')
    txt(138.25,319.1,'Low-rated reconstructions in the review queue (%)',8.25,sub,False,'center')
    txt(402.25,319.1,'Difference in low-rated share (percentage points)',8.25,sub,False,'center')
    require_matplotlib_panel_alignment(f,labs,out/'panel_alignment.json')
    finish(f,'Figure_23',out)


def render(out):
    fig15(out)
    fig23(out)
