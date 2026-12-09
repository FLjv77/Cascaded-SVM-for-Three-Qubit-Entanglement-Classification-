"""Replot archived certified noise results in the manuscript's original style."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

CHANNELS = {
    "amplitude": ("Amplitude Damping", "#636EFA", "-", "s"),
    "phase": ("Phase Damping", "#EF553B", ":", "*"),
    "depolarizing": ("Depolarizing", "#00CC96", "-.", "^"),
}
PLOTS = [
    ("original_label_agreement", "accuracy_noisy", "Original-label agreement (%)"),
    ("certified_accuracy", "certified_noise_accuracy", "Accuracy on certified subset (%)"),
    ("coverage", "noise_certificate_coverage", "Certificate coverage (%)"),
]

def run(source, out):
    d = pd.read_csv(source)
    d = d.loc[d.initial_class.eq("all")].copy()
    assert len(d) == 153 and set(d.channel) == set(CHANNELS)
    assert d.n.eq(400).all()
    assert d.n_certified.between(0, d.n).all()
    np.testing.assert_allclose(d.coverage, d.n_certified/d.n)
    for field in ("original_label_agreement", "coverage", "accuracy_lower_bound", "accuracy_upper_bound"):
        assert d[field].between(0,1).all()
    assert d.loc[d.n_certified.gt(0),"certified_accuracy"].between(0,1).all()
    assert d.loc[d.n_certified.eq(0),"certified_accuracy"].isna().all()
    known_correct = d.certified_accuracy.fillna(0)*d.n_certified
    np.testing.assert_allclose(known_correct, np.round(known_correct), atol=1e-8)
    np.testing.assert_allclose(d.accuracy_lower_bound, known_correct/d.n)
    np.testing.assert_allclose(d.accuracy_upper_bound, (known_correct+d.n-d.n_certified)/d.n)
    for channel in CHANNELS:
        q=d[d.channel.eq(channel)].sort_values("strength")
        np.testing.assert_allclose(q.strength.to_numpy(), np.arange(51)/100)
        assert q.iloc[0].coverage==1
        np.testing.assert_allclose(q.iloc[0].original_label_agreement,q.iloc[0].certified_accuracy)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family":"DejaVu Sans","font.size":14,"axes.labelsize":17,
        "axes.labelcolor":"#2A3F5F","xtick.color":"#2A3F5F","ytick.color":"#2A3F5F",
        "text.color":"#2A3F5F","axes.edgecolor":"black","axes.linewidth":1.,
        "figure.facecolor":"white","axes.facecolor":"white","legend.frameon":False,
        "pdf.fonttype":42,"savefig.facecolor":"white",
    })
    for field, name, ylabel in PLOTS:
        fig, ax = plt.subplots(figsize=(12,6.6))
        for channel,(label,color,ls,marker) in CHANNELS.items():
            q=d[d.channel.eq(channel)].sort_values("strength")
            ax.plot(q.strength,100*q[field],color=color,linestyle=ls,marker=marker,
                    markevery=5,markersize=7 if marker!="*" else 10,
                    markeredgecolor="#444444",markeredgewidth=.8,linewidth=2,label=label)
        ax.set(xlabel="Noise Level",ylabel=ylabel,xlim=(-.023,.523),ylim=(0,101))
        ax.set_xticks(np.arange(6)/10)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.set_yticks(np.arange(0,101,10))
        ax.tick_params(direction="out",length=5)
        ax.xaxis.labelpad=12; ax.yaxis.labelpad=12
        ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),fontsize=14)
        fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(out/f"{name}.{ext}",dpi=300,bbox_inches="tight",pad_inches=.12)
        plt.close(fig)
    d.to_csv(out/"noise_plot_data.csv",index=False)
    (out/"README.md").write_text(
        "Source: fixed-noise-results, run 48014229857, seed 3027, 100 states per initial class.\n"
        "All 51 noise levels per channel are plotted; markers appear every 0.05 for readability.\n"
        "Original-label agreement compares predictions with pre-noise classes, not necessarily true noisy classes.\n"
        "Certified accuracy is conditional on successful independent label certification. "
        "Coverage reports the fraction certified; unknown labels are not treated as correct or incorrect.\n"
        "The CSV also contains lower/upper bounds for all-sample accuracy. "
        "No retraining or new noise simulations were performed.\n")
    print(d[d.strength.isin([0,.1,.3,.5])].to_string(index=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.source,a.out)
