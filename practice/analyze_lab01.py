"""Парные различия полезности в первой лабораторной работе.

Повторно выбираются целые сценарии. Процентильный bootstrap-интервал
описывает неопределённость при выбранной модели повторений и не имеет
гарантированного точного покрытия для любой выборки.
"""
import argparse
import json
from pathlib import Path
import random
from statistics import mean


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered)-1)*fraction
    lower = int(position)
    upper = min(lower+1,len(ordered)-1)
    return ordered[lower] + (ordered[upper]-ordered[lower])*(position-lower)


def compare(report, repetitions=4000, seed=1730):
    runs = report["per_run"]
    if len(runs) < 2:
        raise ValueError("Для оценки изменчивости нужны хотя бы два сценария.")
    output = {"metric":"utility_per_step", "unit":"whole paired scenario",
              "runs":len(runs), "bootstrap_repetitions":repetitions, "comparisons":{}}
    for mode in ("no_world_memory","fixed_action_model","no_extra_query"):
        differences = [r["modes"]["full"]["overall"]["utility_per_step"]
                       - r["modes"][mode]["overall"]["utility_per_step"] for r in runs]
        rng = random.Random(str(seed)+":"+mode)
        distribution = [mean(rng.choices(differences,k=len(differences))) for _ in range(repetitions)]
        output["comparisons"][mode] = {
            "mean_full_minus_comparator":mean(differences),
            "percentile_interval_95":[percentile(distribution,0.025),percentile(distribution,0.975)],
            "per_scenario_differences":differences}
    output["interpretation"] = "Парные различия в сконструированной среде; основной критерий — полезность. Несколько интервалов не дают автоматической совместной гарантии 95 процентов."
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--json",type=Path,default=Path("paired_analysis.json"))
    args = parser.parse_args()
    output = compare(json.loads(args.input.read_text(encoding="utf-8")))
    args.json.parent.mkdir(parents=True,exist_ok=True)
    args.json.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for mode,result in output["comparisons"].items():
        lo,hi=result["percentile_interval_95"]
        print(mode, f"разность {result['mean_full_minus_comparator']:.5f}; интервал [{lo:.5f}, {hi:.5f}]")


if __name__ == "__main__":
    main()
