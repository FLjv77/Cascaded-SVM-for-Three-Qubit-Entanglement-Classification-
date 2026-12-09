"""Plot archived held-out confusion matrices, without retraining."""
import argparse
import csv
import json
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SPECS = {'GHZ': ('CM_ghz', ['W','GHZ']), 'W': ('CM_w',['B','W']), 'B': ('CM_s',['S','B']), 'cascade': ('CM_holeModel',['S','B','W','GHZ'])}

def run(source, out):
    if source.suffix == '.zip':
        with zipfile.ZipFile(source) as z:
            paths = [n for n in z.namelist() if Path(n).name == 'metrics.json']
            if len(paths) != 1: raise ValueError('Expected exactly one metrics.json')
            raw = json.loads(z.read(paths[0]))
    else:
        raw = json.loads(source.read_text())
    report = raw['mixed_b']['test']['mixed_b']
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'savefig.facecolor':'white'})
    for key,(name,labels) in SPECS.items():
        a = np.asarray(report[key]['confusion_matrix'])
        n = 30000 if key=='cascade' else 15000
        assert a.shape == (len(labels),len(labels)) and a.sum()==n and (a>=0).all()
        assert np.isclose(np.trace(a)/n,report[key]['accuracy'],rtol=0,atol=1e-12)
        fig,ax=plt.subplots(figsize=(7.2,6.1) if key!='cascade' else (9.2,7.7))
        im=ax.imshow(a,cmap='Blues',vmin=0,vmax=a.max(),interpolation='nearest',aspect='equal')
        fig.colorbar(im,ax=ax,fraction=.047,pad=.055)
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,str(a[i,j]),ha='center',va='center',color='white' if a[i,j]>a.max()*.5 else '#222222',fontsize=13)
        ax.set_xticks(range(len(labels)),labels); ax.set_yticks(range(len(labels)),labels,rotation=90,va='center')
        ax.set_xlabel('Predicted Labels',labelpad=9); ax.set_ylabel('True Labels',labelpad=9); ax.set_title('Confusion Matrix',fontsize=17,pad=10)
        for s in ax.spines.values(): s.set_visible(False)
        fig.tight_layout()
        for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.12)
        plt.close(fig)
        with (out/f'{name}.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['True / Predicted',*labels]); w.writerows([[label,*row] for label,row in zip(labels,a)])
        print(key,n,report[key]['accuracy'])
    (out/'metrics.json').write_text(json.dumps(raw,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.source,a.out)
