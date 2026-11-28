"""Aggregate-only v13 reproduction; no licensed inputs or network access."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

def load_evidence(root):
    root = Path(root)
    hashes = json.loads((root / "SHA256.json").read_text())
    for name, expected in hashes.items():
        if Path(name).name != name or hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Evidence hash mismatch: {name}")
    def read(suffix):
        matches = list(root.glob("publication_fro_r1_" + suffix))
        if len(matches) != 1:
            raise ValueError(f"Expected one evidence file: {suffix}")
        return pd.read_csv(matches[0])
    return {
        "folds": read("trend_2x2_decomposition.csv"),
        "calendar": read("trend_2x2_calendar.csv"),
        "inference": read("trend_2x2_inference.csv"),
        "nav": pd.DataFrame(json.loads((root / "publication_fro_r1_nav_attribution_summary.json").read_text())["samples"]),
        "robustness": read("robustness_summary.csv"),
        "removal": read("robustness_removal.csv"),
        "inclusion": read("robustness_inclusion_summary.csv"),
        "cohort": read("robustness_cohort_summary.csv"),
    }

def samples(folds):
    original = folds.loc[folds.original_july_fold.notna()]
    full = folds.full_duration.astype(str).str.lower().eq("true")
    return {"original_seven": original,
            "july_full": folds.loc[full & folds.calendar.eq("july")],
            "march_full": folds.loc[full & folds.calendar.eq("march")]}

def verify(e):
    f = e["folds"]
    if f.fold_id.duplicated().any():
        raise ValueError("Duplicate fold IDs")
    a,b,c,d = (f[k].to_numpy() for k in "abcd")
    for actual, expected in [(f["T"], b-a),
                             (f["U"], ((c-a)+(b-d))/2),
                             (f["P"], ((d-a)+(b-c))/2),
                             (f["T"], f["U"]+f["P"])]:
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    groups = samples(f)
    for name,n in [("original_seven",7),("july_full",22),("march_full",23)]:
        g = groups[name]
        if len(g) != n:
            raise ValueError(f"{name}: expected {n} folds, got {len(g)}")
        for metric in ("T","U","P"):
            row = e["inference"].loc[e["inference"]["sample"].eq(name) & e["inference"]["effect"].eq(metric)]
            if len(row) != 1:
                raise ValueError(f"Missing inference: {name}/{metric}")
            np.testing.assert_allclose([g[metric].mean(),g[metric].std(ddof=1)],row[["mean","sd"]].iloc[0],atol=1e-10,rtol=0)
        for method in ("chronological","forward"):
            nav = e["nav"].loc[e["nav"]["sample"].eq(name) & e["nav"]["method"].eq(method)]
            if len(nav) != 1:
                raise ValueError(f"Missing NAV summary: {name}/{method}")
            np.testing.assert_allclose(nav["net"].iloc[0],g["U"].mean(),atol=1e-10,rtol=0)
    return pd.DataFrame([{"sample":k,"n":len(v),**{m:v[m].mean() for m in ("T","U","P")}} for k,v in groups.items()])

def original_table(e):
    f = samples(e["folds"])["original_seven"].copy()
    f = f.merge(e["calendar"][["fold_id","evaluation_start","evaluation_end"]],on="fold_id",validate="one_to_one")
    cols = ["a","b","c","d","T","U","P"]
    f[cols] *= 100
    out = pd.DataFrame({'Fold': f['original_july_fold'].astype(int),
                        'Evaluation dates': f['evaluation_start'].astype(str)+'–'+f['evaluation_end'].astype(str)})
    for col in cols: out[col.upper()] = f[col]
    return pd.concat([out,pd.DataFrame([{'Fold':'Mean','Evaluation dates':'',**out[[x.upper() for x in cols]].mean().to_dict()}])],ignore_index=True)

def inference_table(e):
    rows = []
    for sample in ("original_seven", "july_full", "march_full"):
        for effect in ("T", "U", "P"):
            r = e["inference"].loc[(e["inference"]["sample"] == sample) & (e["inference"]["effect"] == effect)]
            r = r.iloc[0]
            interval = lambda lo, hi: f"[{100*lo:.2f}, {100*hi:.2f}]"
            rows.append([sample.replace('_', ' '), effect, int(r['n']), 100*r['mean'], 100*r['sd'], f"{int(r['positive'])}/{int(r['negative'])}/{int(r['zero'])}", interval(r['iid_ci_low'],r['iid_ci_high']), '—' if sample == 'original_seven' else interval(r['hac_lag3_ci_low'],r['hac_lag3_ci_high'])])
    for calendar, label in [('july','Shortened July'),('march','Partial March')]:
        f=e['folds'].loc[(e['folds']['calendar']==calendar) & ~e['folds']['full_duration'].astype(bool)]
        if len(f)!=1: raise ValueError('Expected one incomplete fold per calendar')
        for effect in ('T','U','P'):
            rows.append([label,effect,1,100*f.iloc[0][effect],None,'—','—','—'])
    return pd.DataFrame(rows,columns=['Sample','Effect','n','Mean','SD','+/−/0','IID 95% interval','HAC lag 3 interval'])

def robustness_table(e):
    labels = {'R01':'Alternative roster','R02':'Expanded grid','R03':'Low costs','R04':'High costs','R05':'Common PIT map','R06':'Zero cost, fixed selection','R07':'Zero cost, reselected','R09':'Remove top five','R10':'Remove top ten'}
    rows=[]
    for variant,label in labels.items():
        f=e['robustness'].loc[(e['robustness']['variant']==variant) & e['robustness']['metric'].isin(['T','U','P'])].set_index('metric')
        u=f.loc['U']; rows.append([variant+' '+label,int(u['folds']),100*u['matched_base_mean'],*[100*f.loc[m,'mean'] for m in ('T','U','P')]])
    rows.insert(7,['R08 Extended calendars','22 / 23','—','See Table 3','See Table 3','See Table 3'])
    count=int(e['inclusion'].set_index('series').loc['event_pre','count'])
    rows.append(['R11 Inclusion diagnostic',f'{count} events','—','—','—','—'])
    return pd.DataFrame(rows,columns=['Variant','n','Matched base U','T','U','P'])

def calendar_figure(e):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(2,1,figsize=(12,7),layout="constrained", sharey=True)
    for ax, calendar in zip(axes,("july","march")):
        f = e["folds"].loc[e["folds"].calendar.eq(calendar)].reset_index(drop=True)
        x = np.arange(len(f))
        for i,row in f.iterrows():
            if pd.notna(row.original_july_fold): ax.axvspan(i-.5,i+.5,color='#e7e7e7',zorder=0)
        for offset, metric, color in [(-.2,'U','#23608b'),(.2,'P','#b06b20')]:
            bars=ax.bar(x+offset,100*f[metric],.4,color=color,label=metric)
            for bar, full in zip(bars,f.full_duration):
                if not full: bar.set_edgecolor('black'); bar.set_linestyle('--'); bar.set_linewidth(1.2)
        ax.axhline(0,color="black",linewidth=.7)
        ax.set_xticks(x,[str(i+1)+('' if full else '*') for i,full in enumerate(f.full_duration)])
        ax.set_ylabel("Initial NAV (pp)"); ax.set_title(calendar.title()+" calendar")
    axes[0].legend(handles=[Patch(color='#23608b',label='U: universe'),Patch(color='#b06b20',label='P: parameter'),Patch(color='#e7e7e7',label='Original seven')],loc='upper left',ncol=3)
    fig.suptitle('Fold-level components; * shortened / partial')
    return fig

def reproduce(root, output):
    e = load_evidence(root)
    output = Path(output)
    if output.resolve() == Path(root).resolve() or Path(root).resolve() in output.resolve().parents:
        raise ValueError("Output must be separate from frozen evidence")
    output.mkdir(parents=True,exist_ok=True)
    tables = {"verification":verify(e),"table_1":design_table(),"table_2":original_table(e),
              "table_3":inference_table(e),"table_4":robustness_table(e),
              "calendar":e["calendar"],"nav":e["nav"],"removal":e["removal"],
              "inclusion":e["inclusion"],"cohort":e["cohort"]}
    for name,table in tables.items():
        table.to_csv(output / (name+".csv"),index=False)
    figures = [figure_one(), calendar_figure(e), figure_three(e)]
    for i, fig in enumerate(figures, 1):
        fig.savefig(output / f"figure_{i}.png", dpi=200)
    return tables, figures

# Exhibit helpers use only the frozen aggregate rows; no security-level inputs.
def design_table():
    return pd.DataFrame([
        ('Panel', '31 Mar 2000–27 Aug 2026; 718 IDs'),
        ('Membership', 'Recorded daily PIT versus fixed 20 Jul 2026 roster'),
        ('Minimum history', '220 observed security rows'),
        ('Formation / evaluation / step', '3 / 1 / 1 calendar years'),
        ('Original July', '7 folds; evaluation 25 Jul 2019–20 Jul 2026; final fold shortened to 250 sessions'),
        ('Extended July', '22 full + 1 shortened; evaluation 25 Jul 2003–20 Jul 2026'),
        ('Extended March', '23 full + 1 partial; evaluation 31 Mar 2003–27 Aug 2026; final partial 105 sessions'),
        ('Signal', 'Fast simple moving average strictly above slow'),
        ('Grid', 'Fast 50 or 100; slow 150 or 200 observed rows'),
        ('Portfolio', 'Long-only, equal target weights, daily targets'),
        ('Base costs', '10 / 20 / 35 basis points by liquidity tier'),
        ('Selection and outcome', 'Net strategy terminal NAV minus benchmark terminal NAV')], columns=['Design element','Specification'])

def figure_one():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9,4), layout='constrained')
    ax.axis('off')
    ax.table(cellText=[['A: PIT, θP','D: PIT, θR'],['C: retrospective, θP','B: retrospective, θR']],
             rowLabels=['PIT universe','Retrospective universe'], colLabels=['PIT-selected','Retrospective-selected'], loc='center', cellLoc='center', bbox=[.2,.3,.75,.5])
    ax.set_title('Controlled two-factor design')
    ax.text(.5,.18,'Vertical: universe contrasts; horizontal: parameter contrasts',ha='center', transform=ax.transAxes)
    ax.text(.5,.09,'Three-year rolling formation → one-year evaluation; July and March schedules separate',ha='center', transform=ax.transAxes)
    ax.text(.5,.01,'T = B − A = U + P',ha='center', transform=ax.transAxes)
    return fig

def figure_three(e):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    names = ['original_seven','july_full','march_full']
    nav=e['nav'].set_index(['sample','method'])
    y=np.arange(3)
    for offset, method in [(-.18,'chronological'),(.18,'forward')]:
        axes[0].barh(y+offset,[100*nav.loc[(n,method),'top_10'] for n in names],.35,label=method)
    axes[0].set_yticks(y,['Original','July full','March full']); axes[0].invert_yaxis()
    axes[0].set_xlabel('Top-ten absolute share (%)'); axes[0].legend()
    rob=e['robustness'].set_index(['variant','metric','sample'])
    vals=[samples(e['folds'])['original_seven']['U'].mean(),rob.loc[('R09','U','original_seven'),'mean'],rob.loc[('R10','U','original_seven'),'mean']]
    axes[1].barh(y,100*np.array(vals)); axes[1].set_yticks(y,['Base','Remove top five','Remove top ten']); axes[1].invert_yaxis()
    axes[1].set_xlabel('Original-seven mean U (pp)'); axes[1].set_title('Ex post reweighted model stress')
    return fig

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    reproduce(args.evidence,args.output)

