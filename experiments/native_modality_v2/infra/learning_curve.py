"""Render held-back validation curves for the two long-budget methods using gnuplot."""
import json
from pathlib import Path
import subprocess
import tempfile

V2=Path(__file__).resolve().parents[1]


def main():
    result=V2/"results"
    selected=json.loads((result/"primary-selection.json").read_text())
    promoted=selected["promoted"]
    series=[]
    for arm in (promoted,"assembly"):
        for seed in (42,91):
            track=json.loads((result/"training"/f"{arm}-{seed}-1000/training.json").read_text())
            losses=track["validation_losses"].copy()
            points=[]
            for step in (100,300,600,1000):
                name=f"{arm}-{seed}-{step}"
                stats=selected["validation"].get(name)
                if seed==42 and step in (100,300):
                    pilot=f"{arm}-42-300"
                    tag="step-100" if step==100 else "final"
                    stats=json.loads((result/"validation-frozen"/f"{pilot}-{tag}.summary.json").read_text())["cohorts"]["validation"]
                    data=json.loads((result/"training"/pilot/"training.json").read_text())
                    losses.update(data["validation_losses"])
                if stats and str(step) in losses:
                    points.append((step,stats["greedy_passed"],losses[str(step)]))
            series.append((arm,seed,points))
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)
        for i,(_,_,points) in enumerate(series):
            (path/f"series{i}").write_text("".join(f"{step} {passed} {loss:.8g}\n" for step,passed,loss in points))
        def plot(col):
            lines=[]
            for i,(arm,seed,_) in enumerate(series):
                color="#a84922" if arm==promoted else "#176786"
                lines.append(f"'series{i}' using 1:{col} with linespoints lw 2 pt {7 if seed==42 else 5} "
                             f"dt {1 if seed==42 else 2} lc rgb '{color}' title '{arm}, seed {seed}'")
            return "plot "+", ".join(lines)
        program=f"""
set terminal pngcairo size 1100,680 font 'Helvetica,13'
set output '{result/"learning-curves.png"}'
set multiplot layout 2,1 margins 0.11,0.96,0.11,0.92 spacing 0.15,0.15
set xrange [70:1030]
set xtics (100,300,600,1000)
set xlabel 'Optimizer updates'
set grid ytics lc rgb '#dddddd'
set key outside top center horizontal font ',11'
set ylabel 'Programs passed (of 19)'
set yrange [0:19]
{plot(2)}
unset key
set autoscale y
set logscale y
set ylabel 'Validation loss per target'
{plot(3)}
unset multiplot
"""
        subprocess.run(["gnuplot"],input=program,text=True,cwd=path,check=True)


if __name__=="__main__":
    main()
