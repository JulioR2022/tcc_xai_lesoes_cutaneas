"""Figuras h2_faixas_<modelo>.png do apêndice (H2.2): concentração normalizada de acertos x erros por faixa de
confiança da predição, com o teste de Mann-Whitney bilateral e o r de cada faixa.

Uso (a partir da raiz do repositório): python figuras/gerar_h2_faixas.py
"""
import os
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, norm
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # raiz do repositório
OUT = os.path.join(RAIZ, 'resultados', 'xai')
out = os.path.join(OUT, 'figuras', 'apendice_h2') + os.sep
os.makedirs(out, exist_ok=True)
mods=[('convnext','ConvNeXt (LayerCAM)','convnext/convnext_C27_layercam_ham_foco.csv'),
 ('xception','Xception (Grad-CAM++)','xception/xception_01_gradcampp_ham_foco.csv'),
 ('mobilenetv2','MobileNetV2 (LayerCAM)','mobilenetv2/mobilenetv2_16_layercam_ham_foco.csv'),
 ('googlenet','GoogLeNet (Grad-CAM++)','googlenet/googlenet_05_gradcampp_ham_foco.csv'),
 ('vgg19bn','VGG19-BN (LayerCAM)','vgg19bn/vgg19bn_B34_layercam_ham_foco.csv'),
 ('vit','ViT (LeGrad)','vit/vit_N42_legrad_ham_foco.csv')]
faixas=[('0,0–0,5',0,.5),('0,5–0,8',.5,.8),('0,8–1,0',.8,1.01)]
fmt=lambda x:f'{x:.3f}'.replace('.',',')
for k,tit,p in mods:
    d=pd.read_csv(os.path.join(OUT,p)); d=d[~d.mapa_vazio.astype(bool)].dropna(subset=['concentracao_norm'])
    fig,ax=plt.subplots(figsize=(8,4.9)); data=[];pos=[];cols=[];labs=[]
    for i,(nm,lo,hi) in enumerate(faixas):
        s=d[(d.confianca>=lo)&(d.confianca<hi)]
        a=s[s.acertou].concentracao_norm.values; e=s[~s.acertou].concentracao_norm.values
        U,pv=mannwhitneyu(e,a,alternative='two-sided')
        z=norm.isf(pv/2)*np.sign(np.median(e)-np.median(a)); r=z/np.sqrt(len(e)+len(a))
        print(k,nm,len(e),len(a),fmt(np.median(e)),fmt(np.median(a)),f'{pv:.3g}',f'{r:+.3f}')
        data+= [a,e]; pos+=[3*i+1,3*i+1.8]; cols+=['#4caf50','#ff6347']
        ptxt=f'p = {pv:.3f}'.replace('.',',') if pv>=0.001 else f'p = {pv:.1e}'.replace('.',',')
        ax.text(3*i+1.4,1.0,f'{ptxt}\nr = {r:+.3f}'.replace('.',','),ha='center',va='bottom',fontsize=9,
                transform=ax.get_xaxis_transform(),fontweight='bold' if pv<0.05 else 'normal')
        labs.append(nm)
        for x,v in [(3*i+1,a),(3*i+1.8,e)]:
            ax.text(x,0.01,f'n={len(v)}',ha='center',fontsize=8,transform=ax.get_xaxis_transform())
    bp=ax.boxplot(data,positions=pos,widths=0.65,patch_artist=True,showmeans=True,
        meanprops=dict(marker='^',markerfacecolor='white',markeredgecolor='k'),medianprops=dict(color='k'))
    for b,c in zip(bp['boxes'],cols): b.set_facecolor(c); b.set_alpha(.8)
    ax.axhline(0,ls='--',c='gray',lw=1)
    ax.set_xticks([3*i+1.4 for i in range(3)]); ax.set_xticklabels([f'confiança {l}' for l in labs])
    ax.set_ylabel('concentração normalizada')
    ax.set_title(tit,pad=34)
    ax.legend([bp['boxes'][0],bp['boxes'][1]],['acertos','erros'],loc='upper center',bbox_to_anchor=(0.5,-0.11),ncol=2,frameon=False,fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(); fig.savefig(out+f'h2_faixas_{k}.png',dpi=200); plt.close(fig)
