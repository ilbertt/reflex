"""Plot the three paired primary scores and task-level numerators using gnuplot."""
import json
from pathlib import Path
import subprocess
import tempfile

V3=Path(__file__).resolve().parents[1]
def main():
    m=json.loads((V3/"results/metrics.json").read_text())
    methods=("direct","progressive","assembly");seeds=(42,91,137)
    cohorts=("familiar","composition","unfamiliar","paraphrase","long","workbench")
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        for k,method in enumerate(methods):
            records=[m["final"][f"{method}-{s}"] for s in seeds]
            (base/("seed"+str(k))).write_text("\n".join(f"{i+1} {r['overall']['passed']}" for i,r in enumerate(records))+"\n")
            (base/("rates"+str(k))).write_text("\n".join(f"{i+1} {100*sum(r['cohorts'][c]['passed'] for r in records)/sum(r['cohorts'][c]['tasks'] for r in records):.6f}" for i,c in enumerate(cohorts))+"\n")
        colors=("#ad4826","#6a509d","#187695")
        def lines(prefix,style):
            return "plot "+", ".join(f"'{prefix}{i}' using ($1+{(i-1)*.16}):2 with {style} lc rgb '{colors[i]}' title '{name}'" for i,name in enumerate(methods))
        script=f"""
set terminal pngcairo size 1100,720 font 'Helvetica,13'
set output '{V3/"results/primary-comparison.png"}'
set multiplot layout 2,1 margins .1,.97,.11,.93 spacing .12,.17
set grid ytics lc rgb '#dddddd'
set key outside top center horizontal
set xrange [.5:3.5]
set yrange [0:28]
set ylabel 'Applications passed (of 28)'
set xtics ('Seed 42' 1,'Seed 91' 2,'Seed 137' 3)
{lines('seed','points pt 7 ps 1.65')}
unset key
set boxwidth .14 absolute
set style fill solid .85 border -1
set xrange [.5:6.5]
set yrange [0:100]
set ylabel 'Pass rate across seeds (%)'
set xtics ('Familiar' 1,'Composition' 2,'Unfamiliar' 3,'Paraphrase' 4,'Long' 5,'Workbench' 6)
{lines('rates','boxes')}
unset multiplot
"""
        subprocess.run(["gnuplot"],input=script,text=True,cwd=base,check=True)
if __name__=="__main__":main()
