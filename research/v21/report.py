"""Generate the manuscript comparison directly from the stored evidence."""
import csv
import json
from pathlib import Path
from statistics import mean
from ceiling import ceiling

def read(path):
    return json.loads(Path(path).read_text())

def summarize():
    oracle = read("diagnostic.json")
    refine = read("refined.json")
    results = []
    for name in ["Movies","Events","Activity","Digits","AReM_1","AReM_2","AReM_3",
                 "Occupancy_1","Occupancy_2","Occupancy_3","Occupancy_4"]:
        item=read(f"evidence/{name}.json")
        winner=item["methods"]["planned"]
        n=item["n"]
        k,w=ceiling(n,n//50)
        cap=100*float(k+w)/n
        assert abs(oracle[name]["ceiling"]-cap)<1e-10
        for r in item["methods"].values():
            assert len(r["draws"])==512 and r["risk"]<=.05 and r["budget"]<=n//5
            if r["reuse"]:
                assert r["saved"]<=cap+1e-7
                assert abs(r["saved"]-r["sim"])<=5*r["se"]+.1
        assert refine[name]["risk"]<=.05
        baseline=oracle[name]["control"]
        results.append(dict(batch=name,n=n,control=item["best"],baseline=baseline,
                            primary=winner["saved"],gain=item["gain"],risk=100*winner["risk"],
                            oracle=oracle[name]["oracle"],refined=refine[name]["saved"],
                            ceiling=cap,headroom=cap-baseline,pilot=oracle[name]["pilot"]))
    return results

if __name__=="__main__":
    rows=summarize()
    with open("results.csv","w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if Path("paper").is_dir():
        with open("paper/rows.tex","w") as f:
            for row in rows:
                name=row["batch"].replace("_"," ")
                values=" & ".join(f"{row[k]:.2f}" for k in
                                   ["baseline","primary","gain","oracle","refined","ceiling"])
                print(name,"&",row["n"],"&",values,r"\\",file=f)
            print(r"\bottomrule",file=f)
    for key in ("primary","refined","oracle","ceiling"):
        datasets={r["batch"].split("_")[0] for r in rows}
        gains={name:mean(r[key]-r["baseline"] for r in rows
                        if r["batch"].split("_")[0]==name) for name in sorted(datasets)}
        print(key,{k:round(v,3) for k,v in gains.items()})
