"""Publication composites from frozen-model diagnostics and saved metrics."""
from pathlib import Path
import hashlib,json,shutil,string
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages

OUT=Path(__file__).resolve().parent;PAPER=OUT.parent;FIG=OUT/'figures'
TARGETS=['COD','TN','TP','NH3-N'];LABEL={'COD':'COD','TN':'TN','TP':'TP','NH3-N':r'NH$_3$–N'}
MODELS=['LLF-former','w/o Lag','w/o FreDF','w/o Linear','PatchTST']
SEEDS=[2,12,22,32,42];METRICS=['R²','MAE','RMSE','nRMSE']
PALETTE=json.loads((PAPER/'Ablation_TableS3_Figx_20261021/ablation_palette.json').read_text(encoding='utf-8'))['Colors']
MARKERS={'LLF-former':'o','w/o Lag':'o','w/o FreDF':'D','w/o Linear':'^','PatchTST':'s'}
TARGET_COLORS={'COD':'#555555','TN':'#007F64','TP':'#A45C00','NH3-N':'#8342A4'}
VARIABLE_LABELS={'CODin':'In_COD','NH3in':r'In_NH$_3$-N','Qin':'In_Flow','CODout':'Out_COD','NH3out':r'Out_NH$_3$-N','TNout':'Out_TN','TPout':'Out_TP','pHavg':'Out_pH_Mean','pHmax':'Out_pH_Max','pHmin':'Out_pH_Min','Qout':'Out_Flow'}
CAPTIONS={};EXPORTS=[]
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,'axes.titleweight':'normal','font.weight':'normal','mathtext.default':'regular','mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})

def read(name):return pd.read_csv(OUT/name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def letter(ax,c):ax.text(-.18,1.05,c,transform=ax.transAxes,fontsize=9,fontweight='normal',va='bottom')
def metric_label(m):return r'R$^2$' if m=='R²' else r'%s (mg L$^{-1}$)'%m if m in ['MAE','RMSE'] else 'nRMSE'
def save(fig,name):
    FIG.mkdir(exist_ok=True)
    for ext in ['svg','pdf','png','tiff']:
        p=FIG/f'{name}.{ext}';extra={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
        fig.savefig(p,dpi=600 if ext=='tiff' else 220,facecolor='white',**extra)
        shutil.copy2(p,PAPER/'figures'/p.name)
        EXPORTS.append(dict(File=p.name,SHA256=sha(p)))
    plt.close(fig)
def style(ax):ax.tick_params(width=.6,length=2.5,pad=2);ax.yaxis.set_major_locator(MaxNLocator(4));ax.grid(axis='y',color='#e0e0e0',lw=.4,zorder=0)
def model_handle(m):return Line2D([],[],color=PALETTE[m],lw=2 if m=='LLF-former' else 1.5 if m=='PatchTST' else 1.05,ls=(0,(3,2.4)) if m=='PatchTST' else '-',marker=MARKERS[m],ms=3.2,mfc=PALETTE[m] if m=='LLF-former' else 'white',mew=.7,label=m)
def model_legend(fig,models=MODELS,y=.99):
    h=[model_handle(m) for m in models]
    fig.legend(h,models,loc='upper center',bbox_to_anchor=(.51,y),ncol=len(models),handlelength=3.3,columnspacing=.8,fontsize=7,labelcolor='black',handler_map={h[models.index('PatchTST')]:HandlerLine2D(numpoints=1)} if 'PatchTST' in models else {})


def plot_lag():
    w=read('lag_weights_per_seed.csv');e=read('lag_marginal_per_seed.csv');c=read('lag_weight_response_per_seed.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.8));fig.subplots_adjust(left=.10,right=.91,bottom=.12,top=.94,wspace=.48,hspace=.65)
    a=w.groupby(['Seed','Target','Lag_hours']).Weight.sum().groupby(['Target','Lag_hours']).mean().unstack().reindex(TARGETS)*100
    b=w.groupby(['Seed','Target','Variable']).Weight.sum().groupby(['Target','Variable']).mean().unstack().reindex(index=TARGETS,columns=['CODin','NH3in','Qin','CODout','NH3out','TNout','TPout','pHavg','pHmax','pHmin','Qout'])*100
    for ax,data,key in [(axes[0,0],a,'a'),(axes[0,1],b,'b')]:
        im=ax.imshow(data.to_numpy(),aspect='auto',cmap='cividis',vmin=0,vmax=np.nanmax(data.to_numpy()))
        tick_labels=[VARIABLE_LABELS[v] for v in data.columns] if key=='b' else data.columns
        ax.set_yticks(range(4),[LABEL[t] for t in TARGETS]);ax.set_xticks(range(len(data.columns)),tick_labels,rotation=60 if key=='b' else 0,ha='right' if key=='b' else 'center',fontsize=6.5)
        ax.set_xlabel('Nominal token lag (h)' if key=='a' else 'Auxiliary input variable');letter(ax,key)
        cb=fig.colorbar(im,ax=ax,fraction=.045,pad=.025);cb.set_label('Routing weight (%)',fontsize=7)
        if key=='a':
            for i in range(4):
                for j in range(4):ax.text(j,i,f'{data.iloc[i,j]:.1f}',ha='center',va='center',fontsize=6.8,color='white' if data.iloc[i,j]<np.nanmax(data.to_numpy())*.6 else 'black')
    data=e.groupby(['Target','Lag_hours']).Delta_nRMSE.mean().unstack().reindex(TARGETS)
    lim=max(float(abs(data).to_numpy().max()),1e-8);ax=axes[1,0]
    im=ax.imshow(data.to_numpy(),aspect='auto',cmap='coolwarm',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    ax.set_yticks(range(4),[LABEL[t] for t in TARGETS]);ax.set_xticks(range(4),[0,3,6,12]);ax.set_xlabel('Removed nominal token lag (h)');letter(ax,'c')
    cb=fig.colorbar(im,ax=ax,fraction=.045,pad=.025);cb.set_label(r'$\Delta$nRMSE after removal',fontsize=7)
    for i in range(4):
        for j in range(4):ax.text(j,i,f'{data.iloc[i,j]:.2g}',ha='center',va='center',fontsize=6.5)
    ax=axes[1,1];d=c.groupby('Target').Weight_response_Spearman.agg(['mean','std']).reindex(TARGETS)
    ax.bar(range(4),d['mean'],color=PALETTE['LLF-former'],width=.52,alpha=.85)
    ax.errorbar(range(4),d['mean'],yerr=d['std'],fmt='none',ecolor='black',lw=.7,capsize=2)
    for j,t in enumerate(TARGETS):ax.scatter(j+np.linspace(-.12,.12,5),c[c.Target==t].Weight_response_Spearman,s=7,color='black',zorder=4)
    ax.set_xticks(range(4),[LABEL[t] for t in TARGETS]);ax.set_ylim(-1,1);ax.set_ylabel(r'Weight–response Spearman $\rho$');ax.axhline(0,color='#777',lw=.6);style(ax);letter(ax,'d')
    save(fig,'Fig_Lag_relations')
    CAPTIONS['Fig_Lag_relations']='Static Lag routing and frozen-model response. (a) Routing weights summed over auxiliary variables, and (b) summed over nominal lags; blank cells indicate the excluded target-self route. (c) Change in horizon-averaged nRMSE after removing contributions from one nominal lag without renormalizing other weights or removing the projection bias; positive values denote degradation. (d) Within-target Spearman association between variable–lag weights and standardized absolute prediction displacement after individual route removal (40 routes per target); bars/error bars denote mean/sample SD across model seeds and points denote individual seeds. Encoded tokens incorporate global historical attention: nominal lags are feature positions, not isolated raw-hour effects, causal delays or hydraulic residence times.'


def plot_spectra():
    d=read('spectra_per_seed.csv');g=d.groupby(['Model','Target','Bin'])[['Amplitude','Observed_amplitude','Complex_error']].mean()
    fig,axes=plt.subplots(4,2,figsize=(7.2,8.3));fig.subplots_adjust(left=.11,right=.98,bottom=.07,top=.91,wspace=.35,hspace=.65)
    h=[model_handle(m) for m in ['LLF-former','w/o FreDF','PatchTST']]+[Line2D([],[],color='#151515',lw=1.1,label='Observed')]
    fig.legend(h,['LLF-former','w/o FreDF','PatchTST','Observed'],loc='upper center',bbox_to_anchor=(.51,.99),ncol=4,handlelength=3.2,fontsize=7.5,labelcolor='black',handler_map={h[2]:HandlerLine2D(numpoints=1)})
    for row,t in enumerate(TARGETS):
        for col,value in enumerate(['Amplitude','Complex_error']):
            ax=axes[row,col]
            for model in ['PatchTST','w/o FreDF','LLF-former']:
                x=g.loc[(model,t)].sort_index();x=x.loc[1:] if col==0 else x
                ax.plot(x.index,x[value],color=PALETTE[model],lw=2 if model=='LLF-former' else 1.5 if model=='PatchTST' else 1.05,ls=(0,(3,2.4)) if model=='PatchTST' else '-',marker=MARKERS[model],markevery=[0,2,5,8,11] if col==0 else [0,1,3,6,9,12],ms=2.6,mfc=PALETTE[model] if model=='LLF-former' else 'white',mew=.6)
            if col==0:
                x=g.loc[('LLF-former',t)].sort_index().loc[1:];ax.plot(x.index,x.Observed_amplitude,color='#151515',lw=1.1,zorder=4)
            ax.set_yscale('log');ax.set_xlim(.7 if col==0 else -.3,12.3);ax.set_xticks([1,3,6,9,12] if col==0 else [0,1,3,6,9,12]);ax.grid(axis='y',color='#e0e0e0',lw=.4);ax.tick_params(labelsize=7)
            ax.set_xlabel('Frequency (cycles per 24 h)');ax.set_ylabel('Normalized amplitude' if col==0 else 'Normalized complex error')
        letter(axes[row,0],string.ascii_lowercase[row]);axes[row,0].text(.02,1.06,LABEL[t],transform=axes[row,0].transAxes,fontweight='normal',fontsize=8)
    save(fig,'Fig_FreDF_spectral_comparison')
    CAPTIONS['Fig_FreDF_spectral_comparison']='Matched frequency-domain comparison for COD, TN, TP and NH₃–N (rows a–d). Left: mean orthonormal Fourier magnitudes of Train-standardized observations and forecasts at nonzero frequency bins. Right: mean magnitude of the complex forecast-minus-observation coefficient, including the zero-frequency mean-level component. Complete original real-label 24-h windows are selected separately for each pollutant and shared by all models; trajectories are never stitched across forecast origins. Bin k corresponds to k cycles per 24 h (period 24/k h), not evidence of a recurring process cycle. Curves show seed means; complete per-seed spectral errors, amplitude errors, frequency-band MSE contributions and sample SD are supplied in source tables. The isolated FreDF contrast is full LLF-former (λ=0.5) versus w/o FreDF (λ=0); PatchTST is an additional backbone reference. Logarithmic y-axes retain positive coefficient magnitudes without smoothing.'


def plot_randomness():
    d=read('paired_seed_gains.csv');fig,axes=plt.subplots(4,4,figsize=(7.2,7.5));fig.subplots_adjust(left=.09,right=.985,bottom=.08,top=.90,wspace=.65,hspace=.75)
    model_legend(fig)
    for i,t in enumerate(TARGETS):
        for j,m in enumerate(METRICS):
            ax=axes[i,j]
            ax.plot(range(5),np.zeros(5),color=PALETTE['LLF-former'],lw=1.5,marker='o',ms=2.6,zorder=2)
            for model in ['PatchTST','w/o Linear','w/o FreDF','w/o Lag']:
                x=d[(d.Target==t)&(d.Model==model)].set_index('Seed').loc[SEEDS]
                ax.plot(range(5),x['Gain_'+m],color=PALETTE[model],ls=(0,(3,2.4)) if model=='PatchTST' else '-',lw=1.25 if model=='PatchTST' else .9,marker=MARKERS[model],ms=2.8,mfc='white',mew=.6)
            ax.set_xlim(-.18,4.18);ax.set_xticks(range(5),SEEDS,fontsize=6.3);ax.set_xlabel('Seed');ax.set_ylabel(r'$\Delta$'+metric_label(m));style(ax)
            if j==0:letter(ax,string.ascii_lowercase[i]);ax.text(.02,1.08,LABEL[t],transform=ax.transAxes,fontsize=8,fontweight='normal')
    save(fig,'Fig_training_randomness_paired')
    CAPTIONS['Fig_training_randomness_paired']='Paired training-seed effects across all 24 forecast horizons. Rows show COD, TN, TP and NH₃–N; columns show R², MAE, RMSE and nRMSE. At each seed, R² gain is LLF-former minus the comparator, while error reduction is comparator minus LLF-former; positive values favor LLF-former. The red zero line is the LLF-former reference, not a zero prediction error. All five prespecified seeds are retained with identical evaluation masks and Validation-MSE checkpoint rules. Lines connect paired seed results for readability and do not imply a temporal trend. nRMSE uses frozen Train SD. No overlapping-window independence or statistical-significance claim is made.'


def plot_sensitivity(pdf=None):
    d=read('sensitivity_config_per_seed.csv');cols=['Config_id','Target','Linear_weight_decay','Frequency_lambda','Max_lag_hours'];g=d.groupby(cols)[METRICS].agg(['mean','std','count']);g.columns=['_'.join(c) for c in g.columns];g=g.reset_index();g.to_csv(OUT/'sensitivity_grid_mean_SD.csv',index=False,encoding='utf-8-sig')
    for t in TARGETS:
        fig,axes=plt.subplots(3,4,figsize=(7.2,6.3));fig.subplots_adjust(left=.11,right=.985,bottom=.16,top=.93,wspace=.40,hspace=.58)
        td=g[g.Target==t]
        for j,m in enumerate(METRICS):
            vmin=td[m+'_mean'].min();vmax=td[m+'_mean'].max()
            for i,lag in enumerate([6,12,18]):
                ax=axes[i,j];x=td[td.Max_lag_hours==lag].pivot(index='Linear_weight_decay',columns='Frequency_lambda',values=m+'_mean').reindex(index=[1e-5,1e-4,1e-3],columns=[.1,.3,.5])
                im=ax.imshow(x.to_numpy(),aspect='auto',cmap='cividis' if m=='R²' else 'cividis_r',vmin=vmin,vmax=vmax)
                for a in range(3):
                    for b in range(3):
                        u=(x.iloc[a,b]-vmin)/(vmax-vmin) if vmax>vmin else .5;brightness=u if m=='R²' else 1-u
                        ax.text(b,a,f'{x.iloc[a,b]:.4g}',ha='center',va='center',fontsize=5.8,color='white' if brightness<.55 else 'black')
                ax.set_xticks(range(3),['0.1','0.3','0.5'],fontsize=6.3);ax.set_yticks(range(3),[r'$10^{-5}$',r'$10^{-4}$',r'$10^{-3}$'] if j==0 else ['','',''],fontsize=6.3);ax.tick_params(length=0)
                if i==2:ax.set_xlabel('FreDF λ')
                if j==0:ax.set_ylabel(f'Lag ≤{lag} h\nLinear weight decay',fontsize=6.8)
                letter(ax,string.ascii_lowercase[i*4+j])
                if lag==12:ax.add_patch(Rectangle((1.5,-.5),1,1,fill=False,edgecolor=PALETTE['LLF-former'],lw=1.1))
            cax=fig.add_axes([axes[2,j].get_position().x0,.085,axes[2,j].get_position().width,.015]);cb=fig.colorbar(im,cax=cax,orientation='horizontal');cb.ax.tick_params(labelsize=6,length=2);cb.locator=MaxNLocator(3);cb.update_ticks();cb.set_label(metric_label(m),fontsize=7)
        fig.text(.11,.985,LABEL[t],fontsize=9,fontweight='normal',va='top')
        if pdf is not None:pdf.savefig(fig,facecolor='white')
        save(fig,'FigS_sensitivity_grid_'+t.replace('-',''))
        CAPTIONS['FigS_sensitivity_grid_'+t.replace('-','')]=f'Full-factorial parameter sensitivity for {t}. Rows show nominal lag sets [0,3,6], [0,3,6,12] and [0,3,6,12,18] h; columns show R², MAE, RMSE and nRMSE. Each cell is the mean of all five existing seeds after averaging the 24 horizon-specific metrics within seed; sample SD and seed identities are retained in the accompanying table. Color scales are shared across lag-set rows within each metric. Red outlines identify the previously frozen full-model configuration (linear weight decay 10⁻⁵, FreDF λ=0.5, lag set through12 h), not a new optimum selected from this analysis. Changing lag sets changes both their extent and route count. All checkpoints follow the existing max100/patience10/minimum-Validation-MSE rule; no fitting or reselection is performed.'


def plot_overview():
    seed=read('models_per_seed_24h.csv');marginal=read('sensitivity_marginal_per_seed.csv')
    fig=plt.figure(figsize=(7.2,5.8));top=fig.add_gridspec(1,4,left=.10,right=.985,bottom=.60,top=.87,wspace=.65);model_legend(fig)
    order=['PatchTST','w/o Linear','w/o FreDF','w/o Lag','LLF-former']
    for i,t in enumerate(TARGETS):
        ax=fig.add_subplot(top[0,i]);a=seed[seed.Target==t].groupby('Model').RMSE.agg(['mean','std']).reindex(order)
        for k,model in enumerate(order):ax.errorbar(k,a.loc[model,'mean'],yerr=a.loc[model,'std'],fmt=MARKERS[model],color=PALETTE[model],mfc=PALETTE[model] if model=='LLF-former' else 'white',ms=3.5,capsize=1.7,elinewidth=.7)
        ax.set_xlim(-.4,4.4);ax.set_xticks(range(5),order,rotation=65,ha='right',fontsize=6);ax.set_ylabel(r'RMSE (mg L$^{-1}$)',fontsize=7);style(ax);letter(ax,string.ascii_lowercase[i]);ax.text(.05,1.08,LABEL[t],transform=ax.transAxes,fontsize=8,fontweight='normal')
    bottom=fig.add_gridspec(1,3,left=.10,right=.985,bottom=.10,top=.34,wspace=.42)
    factors=[('Linear_weight_decay',[1e-5,1e-4,1e-3],[r'$10^{-5}$',r'$10^{-4}$',r'$10^{-3}$'],'Linear weight decay'),('Frequency_lambda',[.1,.3,.5],['0.1','0.3','0.5'],'FreDF λ'),('Max_lag_hours',[6,12,18],['6','12','18'],'Nominal maximum lag (h)')]
    for i,(factor,levels,labels,xlabel) in enumerate(factors):
        ax=fig.add_subplot(bottom[0,i]);subset=marginal[marginal.Factor==factor]
        for t in TARGETS:
            x=subset[subset.Target==t].pivot(index='Seed',columns='Level',values='nRMSE').reindex(index=SEEDS,columns=levels);x=x.sub(x.iloc[:,1],axis=0)
            ax.errorbar(range(3),x.mean(),yerr=x.std(ddof=1),color=TARGET_COLORS[t],lw=1,marker='o',ms=2.5,capsize=1.6,label=LABEL[t])
        ax.axhline(0,color='#777',lw=.5);ax.set_xlim(-.15,2.15);ax.set_xticks(range(3),labels);ax.set_xlabel(xlabel,fontsize=7);ax.set_ylabel(r'$\Delta$nRMSE',fontsize=7);style(ax);letter(ax,string.ascii_lowercase[i+4])
    h=[Line2D([],[],color=TARGET_COLORS[t],lw=1,marker='o',ms=2.5,label=LABEL[t]) for t in TARGETS]
    fig.legend(h,[LABEL[t] for t in TARGETS],loc='lower center',bbox_to_anchor=(.54,.405),ncol=4,fontsize=6.8,handlelength=2,labelcolor='black')
    save(fig,'Fig3_ablation_and_sensitivity')
    CAPTIONS['Fig3_ablation_and_sensitivity']='Matched ablations and parameter robustness of LLF-former. (a–d) Horizon-averaged RMSE for COD, TN, TP and NH₃–N using original PatchTST, the three separately trained single-component removals, and the frozen full model; points/error bars denote mean/sample SD across the same five seeds. Retained FreDF uses λ=0.5 and retained linear branches use weight decay10⁻⁵. (e–g) Marginal nRMSE changes relative to the central value of each parameter: other grid factors are averaged within seed before paired central-value subtraction and seed summarization. The lower legend denotes pollutants, not models. Full pollutant-specific R²/MAE/RMSE/nRMSE grids are supplied separately. The parameter grid is reused without retraining or selecting a new setting.'


def main():
    assert json.loads((OUT/'analysis_complete.json').read_text(encoding='utf-8'))['Complete']
    plot_lag();plot_spectra();plot_randomness()
    with PdfPages(FIG/'Sensitivity_all_pollutants.pdf') as pdf:plot_sensitivity(pdf)
    shutil.copy2(FIG/'Sensitivity_all_pollutants.pdf',PAPER/'figures/Sensitivity_all_pollutants.pdf')
    plot_overview()
    (OUT/'Figure_captions_EN.json').write_text(json.dumps(CAPTIONS,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'Figure_captions_EN.txt').write_text('\n\n'.join(CAPTIONS.values())+'\n',encoding='utf-8')
    (OUT/'figure_audit.json').write_text(json.dumps(dict(Exports=EXPORTS,Backend='Python',Visual_QA_pending=True,No_training=True),indent=2),encoding='utf-8')
    print('EXPORTED',len(EXPORTS)//4,'composite figures',flush=True)

if __name__=='__main__':main()
