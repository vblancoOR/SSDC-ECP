#!/bin/zsh
# Reproduces the experiments of the paper.  Usage, from this folder:
#   ./run.sh check          checks packages, licenses and data, and solves 6 small instances (about one minute)
#   ./run.sh benchmark      compact formulation and reference values, 168 instances (about 1.5 days)
#   ./run.sh decomposition  decomposition (Gurobi masters, Mosek subproblems) and reference values, 168 instances (minutes)
#   ./run.sh case_study     full-year case study (results/case_study_year.csv, coverage_cost.csv, kappa_sensitivity.csv)
#   ./run.sh held_out       held-out test with the response time until arrival (results/held_out_test.csv, held_out_test_bounds.csv)
#   ./run.sh harder         different confidence levels and more conflicts: decomposition, 672 instances (minutes), and compact formulation, 144 instances (about 11 hours)
#   ./run.sh figures        figures, per-instance table and summary from results/, written to output/
# All runs are resumable or quick to repeat.  Results are written to results/.
cd "${0:A:h}"
set -e
STAY_AWAKE=(); command -v caffeinate >/dev/null && STAY_AWAKE=(caffeinate -i)
check() {
python3 - <<'PY'
import importlib.util, sys, os
print('Python',sys.version.split()[0])
miss=[m for m in ("numpy","pandas","scipy","networkx","matplotlib","mosek","gurobipy") if importlib.util.find_spec(m) is None]
if miss: sys.exit("Missing Python packages: "+" ".join(miss)+"\nInstall them with: python3 -m pip install -r requirements.txt")
if not os.path.exists("data/nyc_ems_incidents_2024_2025.csv.gz"): sys.exit("Missing data/nyc_ems_incidents_2024_2025.csv.gz")
import mosek, gurobipy as gp
try:
    with mosek.Env() as e, e.Task() as t: t.optimize()
except mosek.Error as e: sys.exit("Mosek license problem: "+str(e))
try:
    m=gp.Model(); x=m.addVars(3000,vtype="B"); m.addConstr(x.sum()<=5); m.Params.OutputFlag=0; m.optimize()
except gp.GurobiError as e: sys.exit("Gurobi license problem (the size-limited pip license is not enough): "+str(e))
print("Packages, data, Mosek and Gurobi licenses: ok")
PY
}
case "$1" in
  check)
    check; mkdir -p output/check
    (cd src && python3 -W ignore run_gurobi.py --windows wkday_night --boroughs QUEENS --out ../output/check/d.jsonl --merged ../output/check/m.jsonl)
    rm -rf output/check; echo "Check finished";;
  benchmark)
    check; (cd src && $STAY_AWAKE python3 -W ignore run_benchmark.py "${@:2}") 2>&1 | tee -a results/benchmark_first_run.log;;
  decomposition)
    check; (cd src && $STAY_AWAKE python3 -W ignore run_gurobi.py "${@:2}") 2>&1 | tee -a results/benchmark_decomposition.log;;
  case_study)
    (cd src && python3 -W ignore case_study_year.py && python3 -W ignore coverage_cost.py);;
  held_out)
    (cd src && python3 -W ignore held_out_test.py && python3 -W ignore held_out_test_bounds.py);;
  harder)
    check; set -o pipefail
    (cd src && $STAY_AWAKE python3 -W ignore harder_instances.py --methods G --minutes 1,5,15,60 --out ../results/harder_decomposition.jsonl) 2>&1 | tee -a results/harder.log
    (cd src && $STAY_AWAKE python3 -W ignore harder_instances.py --methods C --minutes 15 --windows wkday_night,wkday_peak,D1_full,D2_full,D3_full,3Days --out ../results/harder_compact.jsonl) 2>&1 | tee -a results/harder.log
    python3 src/harder_summary.py | tee results/harder_summary.txt;;
  figures)
    mkdir -p output
    (cd src && python3 make_boxplots_table.py ../results/benchmark.jsonl ../output && python3 make_figures.py new ../output ../results/benchmark.jsonl) | tee output/summary.txt
    (cd src && python3 make_paper_figures.py ../output)
    echo "Figures, table and summary written to output/";;
  *) sed -n 2,10p "$0";;
esac
