#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal, Optional, Tuple, Dict, Any

import mosek
import mosek.fusion as mf
import numpy as np
import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.stats import trim_mean

import traceback

import numpy as np

def mu_from_lower_quantile(x, q):
    cutoff = np.quantile(x, q)
    m = x[x <= cutoff].mean()
    return np.inf if (m <= 0 or not np.isfinite(m)) else 1.0 / m

def choose_q_for_stability(x, lam, eps=1e-3, q_min=0.10, q_max=0.90, step=0.02):
    x = x[np.isfinite(x)]
    x = x[x > 0]
    if x.size < 5:
        return np.nan, np.nan  # not enough data

    target = lam + eps

    # search from largest q (least trimming) downwards until stable
    qs = np.arange(q_max, q_min - 1e-12, -step)
    for q in qs:
        mu = mu_from_lower_quantile(x, q)
        if mu >= target:
            return q, mu

    # if even very aggressive trimming can't fix it, return best effort at q_min
    return q_min, mu_from_lower_quantile(x, q_min)

def mean_up_to_quantile(x, q):
    cutoff = np.quantile(x, q)
    return x[x <= cutoff].mean()

def quantile_matching_target_mean(x, target_mean, grid=None):
    x = np.sort(x)
    if x.size == 0:
        return np.nan, np.nan

    if grid is None:
        grid = np.linspace(0.2, 0.95, 76)  # avoid extreme tails

    best_q, best_err = None, np.inf
    for q in grid:
        m = mean_up_to_quantile(x, q)
        err = abs(m - target_mean)
        if err < best_err:
            best_q, best_err = q, err

    return best_q, mean_up_to_quantile(x, best_q)

def safe_log_callback(msg):
    try:
        # ---- your original code here ----
        print(msg, end="")   # Mosek log callback usually gets newline already
        # any other stuff you were doing
    except Exception as e:
        print("ERROR in Mosek callback:", e)
        traceback.print_exc()
        # Optionally: re-raise to see it clearly, or just swallow to not kill the solve
        # raise
# ---------------------------------------------------------------------------
# Data & solution containers
# ---------------------------------------------------------------------------
from collections import deque
from itertools import combinations
import pandas as pd
import numpy as np

def build_conflict_edges_burst(
    df_b: pd.DataFrame,
    time_col: str = "INCIDENT_DATETIME",
    area_col: str = "INCIDENT_DISPATCH_AREA",
    window_minutes: int = 5,
    severity_col: Optional[str] = "INITIAL_SEVERITY_LEVEL_CODE",
    restrict_same_severity: bool = False,
    max_edges_per_node: Optional[int] = None,  # optional cap for sparsity
) -> List[tuple[int, int]]:
    """
    Build an undirected conflict graph on incident indices (row order in df_b after reset_index(drop=True)).
    Edge (i,j) if incidents occur within window_minutes in same area (and optionally same severity).
    Complexity ~ O(n log n + |E|) via sliding window per group.
    """
    d = df_b.copy()
    d[time_col] = pd.to_datetime(d[time_col], errors="coerce")
    d = d.dropna(subset=[time_col, area_col]).copy()

    # We will use the current row index as node id; ensure 0..I-1
    if d.index.min() != 0 or d.index.max() != len(d) - 1:
        # caller should pass df already reset_index(drop=True), but be safe
        d = d.reset_index(drop=True)

    d = d.sort_values([area_col, time_col], kind="mergesort")

    W = pd.Timedelta(minutes=window_minutes)
    edges = set()

    group_cols = [area_col]
    if restrict_same_severity and severity_col and severity_col in d.columns:
        group_cols.append(severity_col)

    # Optional adjacency caps: track degree as we add edges
    deg = None
    if max_edges_per_node is not None:
        deg = np.zeros(len(d), dtype=int)

    for _, g in d.groupby(group_cols, sort=False):
        q = deque()  # stores (time, node_id)
        times = g[time_col].to_numpy()
        nodes = g.index.to_numpy()  # node ids aligned with d index (0..I-1)

        for t, node in zip(times, nodes):
            # drop out-of-window
            while q and (t - q[0][0]) > W:
                q.popleft()

            # connect to all active nodes in window
            for t_prev, node_prev in q:
                i, j = int(node_prev), int(node)
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)

                if max_edges_per_node is not None:
                    if deg[a] >= max_edges_per_node or deg[b] >= max_edges_per_node:
                        continue

                if (a, b) not in edges:
                    edges.add((a, b))
                    if deg is not None:
                        deg[a] += 1
                        deg[b] += 1

            q.append((t, node))

    return sorted(edges)

from dataclasses import dataclass
from typing import Optional, Literal, Tuple, Dict, List
import numpy as np

RoutingMode = Literal["uniform", "flow_partitioning", "class_driven"]

@dataclass
class SLAData:
    cust_xy: np.ndarray
    fac_xy: np.ndarray
    t: np.ndarray
    lam: np.ndarray
    mode: RoutingMode
    gamma: Optional[np.ndarray]
    omega: Optional[np.ndarray]
    Lambda: np.ndarray
    pi: np.ndarray
    mu_cost: np.ndarray
    t_ub: Optional[np.ndarray] = None
    mu_hat: Optional[np.ndarray] = None
    q: Optional[np.ndarray] = None

    # NEW: conflict graph on incident indices a=0..I-1
    conflicts: Optional[List[Tuple[int, int]]] = None
    conflict_kind: Optional[str] = None
    smin: Optional[List[float]] = None

@dataclass
class SLASolution:
    """
    Structured solution for the SLA model.
    """
    z: Optional[np.ndarray]          # (I, R) exp-cone factors
    u: Optional[np.ndarray]          # (I, R) exp-cone arguments
    mu: Optional[np.ndarray]          # (I, R) exp-cone arguments
    nu: Optional[float] = None      # norm 
    Lambda: Optional[np.ndarray]=None
    s: Optional[np.ndarray] = None   # (I,) selection vars (selective / cvar)
    eta: Optional[float] = None      # CVaR center (cvar)
    U: Optional[np.ndarray] = None  # (I,) CVaR slacks (cvar)
    r: Optional[np.ndarray] = None  # (I,) Expected response times
    cvar_value: Optional[float] = None
    objective: float = np.inf
    problem_status: str = ""
    solution_status: str = ""
    TotalTime: Optional[float] = None
    MIPTime: Optional[float] = None
    Nodes: Optional[int] = None
    MIPGap: Optional[float] = None
    Cost_mu: Optional[float] = None
    Cost_log: Optional[float] = None
    cuts_opt: Optional[float] = None
    cuts_feas: Optional[float] = None
    lb_benders: Optional[float] = None
    benders_cuts:  Optional[float] = None


def _compute_lam_per_incident(df):
    df = df.copy()

    s = df["INCIDENT_DATETIME"].astype(str).str.strip()

    dt = pd.to_datetime(
        s,
        format="%m/%d/%y %H:%M",
        errors="coerce"
    )
    if dt.notna().sum() == 0:
        dt = pd.to_datetime(s, errors="coerce")

    df["INCIDENT_DATETIME"] = dt
    df = df.dropna(subset=["INCIDENT_DATETIME"])

    t0 = df["INCIDENT_DATETIME"].min()
    t1 = df["INCIDENT_DATETIME"].max()

    T_obs_hours = (t1 - t0).total_seconds() / 60.0
    print("Total Time observed (in minutes): ", T_obs_hours)
    if T_obs_hours <= 0:
        raise ValueError(f"Bad observation window: {t0} – {t1}")

    lam_total_per_hour = len(df) / T_obs_hours   # arrivals per hour

    # per-incident weight so that sum_a lam[a] = lam_total_per_hour
    return lam_total_per_hour / len(df)

######## -END OF DATA CONTAINERS - ########

class SLAInstance:
    def __init__(self, data: SLAData, eps: float = 1e-6):
        self.data = data
        self.eps = eps
    
    @classmethod
    def from_ems_borough(
        cls,
        ems_csv: str,
        borough: str,
        seed: int = 42,
        eps: float = 1e-6,
        date_start="2025-03-03 00:00:00",
        date_end="2025-03-04 00:00:00",
        max_rows: Optional[int] = None,
    ) -> "SLAInstance":
        """
        Build an SLAInstance from EMS incidents restricted to one borough.

        Mapping:
        - regimes r are INITIAL_CALL_TYPE categories (info available at creation)
        - pi (and gamma) come from the borough's INITIAL_CALL_TYPE composition
        - travel time uses ONLY dispatch->scene travel:
            INCIDENT_TRAVEL_TM_SECONDS_QY
        Define a borough-level travel time t_a as the median of that variable,
        and assign that same value to every incident in the borough.
        """
        df = pd.read_csv(ems_csv, low_memory=False)

        # --- parse datetimes ---
        
        df["INCIDENT_DATETIME"] = pd.to_datetime(df["INCIDENT_DATETIME"], errors="coerce")
        df = df.dropna(subset=["INCIDENT_DATETIME"])

        # --- time window filters ---
        cutoff_lb = pd.Timestamp(date_start)
        cutoff_ub = pd.Timestamp(date_end)
        df = df[(df["INCIDENT_DATETIME"] >= cutoff_lb) & (df["INCIDENT_DATETIME"] < cutoff_ub)]
        
        # df = df[
        #     (df["INCIDENT_DATETIME"].dt.hour >= 0) &
        #     (df["INCIDENT_DATETIME"].dt.hour < 24)
        # ]

        # --- required columns ---
        needed = ["INCIDENT_DATETIME", "BOROUGH", "INITIAL_CALL_TYPE", "INCIDENT_TRAVEL_TM_SECONDS_QY"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"{ems_csv} missing required columns: {missing}")

        df = df.copy()
        
        # Optional outlier filter (kept as-is)
        if "TOTAL_INCIDENT_TIME_SECONDS" in df.columns:
            col = pd.to_numeric(df["TOTAL_INCIDENT_TIME_SECONDS"], errors="coerce")
            if col.notna().any():
                q95 = col.quantile(0.95)
                df = df[col <= q95]
        
        # --- filter borough ---
        if max_rows is None:
            df_b = df[df["BOROUGH"].astype(str).str.upper() == str(borough).upper()].copy()
        else:
            df_b = (
                df[df["BOROUGH"].astype(str).str.upper() == str(borough).upper()]
                .head(max_rows)
                .copy()
            )
        if df_b.empty:
            raise ValueError(f"No incidents found for BOROUGH='{borough}'")

        # --- dispatch->scene travel (seconds) ---
        df_b["INCIDENT_TRAVEL_TM_SECONDS_QY"] = pd.to_numeric(
            df_b["INCIDENT_TRAVEL_TM_SECONDS_QY"], errors="coerce"
        )
        df_b = df_b.dropna(subset=["INCIDENT_TRAVEL_TM_SECONDS_QY"])
        df_b = df_b[df_b["INCIDENT_TRAVEL_TM_SECONDS_QY"] >= 0.01]

        # --- keep only desired regimes (your filter) ---
        df_b = df_b[df_b["INITIAL_CALL_TYPE"].isin(["CARDBR", "INJURY", "SICK", "UNC"])].copy()
        if df_b.empty:
            raise ValueError("No incidents left after filtering INITIAL_CALL_TYPE to the chosen set.")

        # --- regimes from INITIAL_CALL_TYPE ---
        call_types = sorted(df_b["INITIAL_CALL_TYPE"].dropna().unique().tolist())
        R = len(call_types)
        if R == 0:
            raise ValueError("No INITIAL_CALL_TYPE values found after filtering.")
        if R != 4:
            print(f"[warning] Borough '{borough}' has R={R} INITIAL_CALL_TYPE categories (expected 4).")

        # --- borough-level travel time t_a from dispatch->scene only ---
        t = df_b["INCIDENT_TRAVEL_TM_SECONDS_QY"].to_numpy(dtype=float) / 60.0

        # --- lam[a]: constant so that sum lam equals empirical arrival rate ---
        # lam_per = _compute_lam_per_incident(df_b)
        # lam = np.full(shape=(len(df_b),), fill_value=lam_per, dtype=float)

        # --- flow partitioning: gamma from INITIAL_CALL_TYPE composition ---
        counts = df_b["INITIAL_CALL_TYPE"].value_counts().reindex(call_types, fill_value=0).to_numpy(dtype=float)
        gamma = counts / max(counts.sum(), 1.0)

        tmin = df_b["INCIDENT_DATETIME"].min()
        tmax = df_b["INCIDENT_DATETIME"].max()
        T_min = max((tmax - tmin).total_seconds() / 60.0, 1.0)

        lambda_total = len(df_b) / T_min          # incidents per minute
        lam = np.full(len(df_b), lambda_total / len(df_b))  # so sum(lam) = lambda_total
        Lambda = gamma * lambda_total             # regime arrival rates (per minute)
        pi = gamma                                # same thing, explicitly




        #Lambda = gamma * lam.sum()
        # total_Lambda = float(Lambda.sum())
        # if total_Lambda <= 0:
        #     raise ValueError("Total arrival rate is nonpositive after construction.")
        # pi = Lambda / total_Lambda

        print("Lambda: ", Lambda)

        # --- mu_cost ---
        rng = np.random.default_rng(seed)
        mu_cost = np.ones(R)

        # --- SLA upper bound ---
        if "TOTAL_INCIDENT_TIME_SECONDS" in df_b.columns:
            t_ub = df_b["TOTAL_INCIDENT_TIME_SECONDS"].to_numpy(dtype=float) / 60.0
            t_ub = np.maximum(t_ub, t)
        else:
            t_ub = np.maximum(2.0 * t, t)

        print(f"[{borough}] number of instances: {t.shape[0]}")
        print(f"[{borough}] total arrival rate: {lam.sum():.2f}  (units depend on _compute_lam_per_incident)")
        print(f"[{borough}] mean t (minutes): {t.mean():.2f}")
        print(f"[{borough}] mean SLA upper bound (minutes): {t_ub.mean():.2f}")
        print(f"[{borough}] pi sum: {pi.sum():.6f}")

        # placeholders
        cust_xy = np.zeros((len(df_b), 2), dtype=float)
        fac_xy = np.zeros((2,), dtype=float)

        # --- estimate service rates per regime using TOTAL_INCIDENT_TIME_SECONDS ---
        # --- estimate service rates per regime: travel-to-scene time ---
        mu_hat = None

        # if "INCIDENT_TRAVEL_TM_SECONDS_QY" in df_b.columns:
        #     trv = pd.to_numeric(
        #         df_b["INCIDENT_TRAVEL_TM_SECONDS_QY"], errors="coerce"
        #     )


        # --- Estimate mu_hat from busy time: CLOSE - FIRST_ASSIGNMENT ---
        req_cols = ["FIRST_ASSIGNMENT_DATETIME", "INCIDENT_CLOSE_DATETIME", "INITIAL_CALL_TYPE"]
        if all(c in df_b.columns for c in req_cols):

            # parse datetimes robustly
            col = "FIRST_ASSIGNMENT_DATETIME"
            s = df_b[col].astype(str).str.strip()

            t_assign = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
            mask = t_assign.isna()
            t_assign.loc[mask] = pd.to_datetime(
                s.loc[mask],
                format="%m/%d/%Y %I:%M:%S %p",
                errors="coerce"
            )
            col2 = "INCIDENT_CLOSE_DATETIME"
            s2 = df_b[col2].astype(str).str.strip()
            t_close = pd.to_datetime(s2, format="%Y-%m-%d %H:%M:%S", errors="coerce")
            mask2 = t_close.isna()
            t_close.loc[mask2] = pd.to_datetime(
                s2.loc[mask2],
                format="%m/%d/%Y %I:%M:%S %p",
                errors="coerce"
            )
            ok = t_assign.notna() & t_close.notna()
            df_b = df_b.loc[ok].copy()
            t_assign = t_assign.loc[ok]
            t_close  = t_close.loc[ok]
            s_min = (t_close - t_assign).dt.total_seconds() / 60.0
            print("len s_min:", len(s_min), "mean s_min (minutes):", s_min.mean())
            # keep only valid, strictly positive service times
            ok = s_min.notna() & np.isfinite(s_min) & (s_min > 0.0)

            # s_min already computed (minutes): s_min = (t_close - t_assign).dt.total_seconds()/60.0
            ok = s_min.notna() & np.isfinite(s_min) & (s_min > 0.0)

            if not ok.any():
                mu_hat = None
                print(f"[warning] No valid (positive) busy-time observations to estimate mu_hat.")
            else:
                df_mu = df_b.loc[ok, ["INITIAL_CALL_TYPE"]].copy()
                df_mu["S_MIN"] = s_min.loc[ok].to_numpy(dtype=float)

                EPS = 1e-3  # 1/min (same spirit as before)

                # --- choose ONE robust estimator of service time per regime ---
                # Option A (very robust, simplest): median
                s_est = (
                    df_mu.groupby("INITIAL_CALL_TYPE")["S_MIN"]
                        .mean()
                        .reindex(call_types)
                        .to_numpy(dtype=float)
                )

                # If you prefer a little less conservative than median, use trimmed mean:
                # def trimmed_mean(x, trim=0.10):
                #     x = np.asarray(x, dtype=float)
                #     x = x[np.isfinite(x) & (x > 0)]
                #     if x.size == 0:
                #         return np.nan
                #     lo, hi = np.quantile(x, [trim, 1-trim])
                #     xt = x[(x >= lo) & (x <= hi)]
                #     return np.nan if xt.size == 0 else float(np.mean(xt))
                #
                # s_est = np.array([
                #     trimmed_mean(df_mu.loc[df_mu["INITIAL_CALL_TYPE"] == ct, "S_MIN"].to_numpy(), trim=0.10)
                #     for ct in call_types
                # ], dtype=float)

                # convert to rates (1/min)
                mu_hat = np.where(np.isfinite(s_est) & (s_est > 0.0), 1.0 / s_est + Lambda, np.nan)

                # --- stability guardrail: enforce mu_hat >= Lambda + EPS componentwise ---
                #mu_hat = np.maximum(mu_hat, np.asarray(Lambda, dtype=float) + EPS)
                # optional: report implied service times after guardrail
                s_hat = np.where(np.isfinite(mu_hat) & (mu_hat > 0.0), 1.0 / mu_hat, np.nan)

                print(f"[{borough}] mu_hat (1/min) from busy-time s_min with stability guardrail:")
                for ct, mu, sh, lam in zip(call_types, mu_hat, s_hat, Lambda):
                    print(f"  - {ct}: mu={mu:.4f}, S≈{sh:.2f} min, Lambda={lam:.4f}")

                # --- IMPORTANT: reset index so incident index a matches 0..I-1 ---
        df_b = df_b.reset_index(drop=True)

        # --- build conflict graph on incidents (nodes = rows) ---
        # You can tune these parameters
        CONFLICT_WINDOW_MIN = 1
        RESTRICT_SAME_SEVERITY = False  # set True if desired
        MAX_EDGES_PER_NODE = None       # e.g., 30 if the graph becomes too dense

        conflicts = build_conflict_edges_burst(
            df_b,
            time_col="INCIDENT_DATETIME",
            area_col="INCIDENT_DISPATCH_AREA",
            window_minutes=CONFLICT_WINDOW_MIN,
            severity_col="INITIAL_SEVERITY_LEVEL_CODE",
            restrict_same_severity=RESTRICT_SAME_SEVERITY,
            max_edges_per_node=MAX_EDGES_PER_NODE,
        )

        print(f"[{borough}] conflict graph: |V|={len(df_b)}, |E|={len(conflicts)} "
              f"(window={CONFLICT_WINDOW_MIN} min, area=INCIDENT_DISPATCH_AREA)")

        data = SLAData(
            cust_xy=cust_xy,
            fac_xy=fac_xy,
            t=t,
            lam=lam,
            mode=None,
            gamma=gamma,
            omega=None,
            Lambda=Lambda,
            pi=pi,
            mu_cost=mu_cost,
            t_ub=t_ub,
            mu_hat=mu_hat,
            q=0,
            conflicts=conflicts,
            conflict_kind=f"burst: area=INCIDENT_DISPATCH_AREA, window={CONFLICT_WINDOW_MIN}min",
            smin=s_min
        )

        inst = cls(data=data, eps=eps)
        inst.call_types = call_types  # type: ignore[attr-defined]
        inst.borough = borough        # type: ignore[attr-defined]
        return inst

    @staticmethod
    def borough_counts_from_ems(ems_csv: str) -> pd.Series:
        """
        Convenience summary: number of incidents per borough in ems2024_cleaned.csv.
        """
        df = pd.read_csv(ems_csv, usecols=["BOROUGH"], low_memory=False)
        return df["BOROUGH"].value_counts(dropna=False)

    @staticmethod
    def call_type_counts_for_borough(ems_csv: str, borough: str) -> pd.Series:
        """
        Convenience summary: number of incidents per FINAL_CALL_TYPE within a borough.
        """
        df = pd.read_csv(ems_csv, usecols=["BOROUGH", "FINAL_CALL_TYPE"], low_memory=False)
        df_b = df[df["BOROUGH"].astype(str).str.upper() == str(borough).upper()]
        return df_b["FINAL_CALL_TYPE"].value_counts(dropna=False)

    
    
    def model_SLA(
        self,
        beta: float = 0.0,
        kappa: float = 1.0,
        Gamma: float = 100.0,
        alpha: float = 0.05,
        slack_t: float = 0.1,
        fix_s: str=False,
        t_star=None,
        mio_gap: float = 0.01,
        mio_time: float = 300.0,
        export_task: Optional[str] = None,
        export_ptf: Optional[str] = None
    ) -> Tuple[mf.Model, dict]:
        """
        Build the Fusion model for the SLA formulation.

        model ∈ {"sla", "selective", "cvar"}
        policy ∈ {"unified", "flow", "routing", "driven"}

        This version assumes the simplified SLAData:
        - d.t is shape (I,) (distance to the single facility)
        - d.t_star is shape (I,)
        - routing is described by d.mode plus (d.gamma or d.omega)
        - d.Lambda and d.pi are available (computed from routing)
        - optional: d.mu_cost is available
        """
        d = self.data

        I = int(d.t.shape[0])
        R = int(d.pi.shape[0])

        t_star = np.asarray(t_star, dtype=float).reshape(-1)

        M = mf.Model("SLA_model")
        M.setLogHandler(sys.stdout)
        M.setSolverParam("log", 0)


        # ------------------ Arrival totals Lambda ------------------
        # We keep Lambda as a variable (useful for driven policy), but for
        # unified/flow/routing we pin it with equalities.
        Lambda = d.Lambda
        
        # ------------------ Decision variables ------------------
        mu = M.variable("mu", R, mf.Domain.greaterThan(0.0))
        s = M.variable("s", I, mf.Domain.binary())
        # Optional: warm start for binary variable s
        s0 = np.ones(I)
        s.setLevel(s0)

        # ------------------ Auxiliary variables ------------------
        u = M.variable("u", [I, R], mf.Domain.lessThan(0.0))
        z = M.variable("z", [I, R], mf.Domain.greaterThan(0.0))
        diff = M.variable("diff", R, mf.Domain.greaterThan(0.0))
        nu = M.variable("nu", R, mf.Domain.unbounded())
        l = M.variable("l", R, mf.Domain.greaterThan(0.0))
        eta = M.variable("eta", 1, mf.Domain.greaterThan(0.0))
        U = M.variable("U", I, mf.Domain.greaterThan(0.0))
        rr = M.variable("r", I, mf.Domain.greaterThan(0.0))
        tau = M.variable("tau", R, mf.Domain.greaterThan(0.0))

        if fix_s:
            for a in range(I):
                M.constraint(
                    f"fix_s_{a}",
                    s.index(a),
                    mf.Domain.equalsTo(1.0)
                )

        conflicts = self.data.conflicts or []
        for (i, j) in conflicts:
            M.constraint(f"conf_{i}_{j}", mf.Expr.add(s.index(i), s.index(j)), mf.Domain.lessThan(1.0))

        ### Definition of diff = mu-Lambda
        for r in range(R):
            M.constraint(
                f"diff_{r}",
                mf.Expr.add(mf.Expr.sub(diff.index(r), mu.index(r)), Lambda[r]),
                mf.Domain.equalsTo(0.0)
            )
        

        # mu_r >= Lambda_r + eps
        for r in range(R):
            M.constraint(
                f"C1_{r}",
                diff.index(r),
                mf.Domain.greaterThan(float(self.eps))
                
            )
            #Lambda_r >= 0.5 \mu_r: \mu_r <= 2 \Lambda_r
            # M.constraint(
            #     f"Utilization_{r}",
            #     mu.index(r),
            #     mf.Domain.lessThan(float(2*d.Lambda[r]))
            #)
       # sum_r pi_r z_r <= 1 + (alpha-1)*s_a for each a 
        for a in range(I):
            z_a = z.slice([a, 0], [a + 1, R]).reshape(R)
            lhs = mf.Expr.dot(np.asarray(d.pi, dtype=float), z_a)
            rhs = mf.Expr.add(1.0, mf.Expr.mul(float(alpha) - 1.0, s.index(a)))
            M.constraint(f"C2_{a}", mf.Expr.sub(lhs, rhs), mf.Domain.lessThan(0.0))
        # sum_a s_a >= ceil(beta*I)
        if not fix_s:
            M.constraint("C3", mf.Expr.sum(s), mf.Domain.greaterThan(math.ceil(beta * I)))

        # 
        Delta = np.asarray(t_star, dtype=float).reshape(I) - np.asarray(d.t, dtype=float).reshape(I)

        for a in range(I):
            for r in range(R):
                base_expr = mf.Expr.mul(float(Delta[a]), diff.index(r))

                # u = -Delta*(mu-Lambda)
                M.constraint(
                    f"C4_{a}_{r}",
                    mf.Expr.add(u.index(a, r), base_expr),
                    mf.Domain.equalsTo(0.0)
                )

                # (z_{a,r}, s_a, u_{a,r}) in exponential cone
                M.constraint(
                    f"C5_{a}_{r}",
                    mf.Expr.hstack(z.index(a, r), s.index(a), u.index(a, r)),
                    mf.Domain.inPExpCone()
                )

        # ------------------ Exp-cone constraints for log terms ------------------
        for r in range(R):
            M.constraint(
                f"C6_{r}",
                mf.Expr.hstack(diff.index(r), 1.0, nu.index(r)),
                mf.Domain.inPExpCone()
            )
        # (diff_r, 1, nu_r) in exponential cone
        

        # \nu_r + l_r >= 0
        for r in range(R):
            M.constraint(f"C7_{r}", mf.Expr.add(nu.index(r), l.index(r)), mf.Domain.greaterThan(0.0))
        # (tau_r, 1, l_r) in exponential cone
        for r in range(R):
            M.constraint(f"C8_{r}", mf.Expr.hstack(tau.index(r), 1.0, l.index(r)), mf.Domain.inPExpCone())
        sum_pi_v = mf.Expr.dot(np.asarray(d.pi, dtype=float), tau)

        # --- Define r_a and U_a for all a ---
        for a in range(I):
            # r_a = t[a] + sum_r pi_r * tau_r
            M.constraint(
                f"C9_{a}",
                mf.Expr.sub(rr.index(a), sum_pi_v),
                mf.Domain.equalsTo(float(d.t[a]))
            )

            # U_a >= r_a - eta
            M.constraint(
                f"C10_{a}",
                mf.Expr.sub(U.index(a), mf.Expr.sub(rr.index(a), eta.index(0))),
                mf.Domain.greaterThan(0.0)
            )

        # --- Risk constraint: CVaR for beta<1, worst-case for beta~1 ---
        if beta >= 0.999:
            # Worst-case: max_a r_a <= Gamma  <=>  r_a <= Gamma for all a
            for a in range(I):
                M.constraint(
                    f"WC_{a}",
                    rr.index(a),
                    mf.Domain.lessThan(float(Gamma))
                )
        else:
            # CVaR tail size K = ceil((1-beta)*I), at least 1
            K = int(np.ceil((1.0 - beta) * I))
            K = max(1, K)
            coef = 1.0 / float(K)

            cvar_expr = mf.Expr.add(eta.index(0), mf.Expr.mul(coef, mf.Expr.sum(U)))
            M.constraint("C11", cvar_expr, mf.Domain.lessThan(float(Gamma)))
        #print("Gamma constraint RHS:", Gamma)



        # ------------------ Objective ------------------
        cost_mu = np.asarray(d.mu_cost, dtype=float).reshape(R)
        self.cost_mu = cost_mu
        self.kappa = float(kappa)

        obj = mf.Expr.add(
            mf.Expr.dot(cost_mu, mu),
            mf.Expr.mul(float(-kappa), mf.Expr.sum(nu))
        )
        M.objective(mf.ObjectiveSense.Minimize, obj)


        
        # ------------------ Vars dict ------------------
        vars_dict = {
            "alpha": float(alpha),
            "kappa": float(kappa),
            "lam": np.asarray(d.lam, dtype=float),
            "gamma": None if d.gamma is None else np.asarray(d.gamma, dtype=float),
            "omega": None if d.omega is None else np.asarray(d.omega, dtype=float),
            "slack_t": float(slack_t),
            "t_star": np.asarray(t_star, dtype=float),
            "Lambda": Lambda,
            "mu": mu,
            "s": s,
            "u": u,
            "z": z,
            "diff": diff,
            "nu": nu,
            "l": l,
            "tau": tau,
            "eta": eta,
            "U": U,
            "r": rr
        }

        # Solver parameters
        M.setSolverParam("mioTolRelGap", mio_gap)
        M.setSolverParam("mioMaxTime", mio_time)
        M.setSolverParam("mioConstructSol", "on")

        # Optional exports again (kept)
        if export_task is not None:
            M.writeTask(export_task)
            if export_ptf is not None:
                try:
                    with mosek.Task() as T:
                        T.readdata(export_task)
                        T.writedata(export_ptf)
                    #print(f"✓ Wrote PTF to {export_ptf}")
                except Exception as e:
                    print(f"PTF export failed: {e}", file=sys.stderr)

        return M, vars_dict
    
    def model_SLA_sort(
        self,
        beta: float = 0.0,
        kappa: float = 1.0,
        Gamma: float = 100.0,
        alpha: float = 0.05,
        slack_t: float = 0.1,
        fix_s: str=False,
        t_star=None,
        mio_gap: float = 0.01,
        mio_time: float = 300.0,
        export_task: Optional[str] = None,
        export_ptf: Optional[str] = None
    ) -> Tuple[mf.Model, dict]:
        """
        Build the Fusion model for the SLA formulation.

        model ∈ {"sla", "selective", "cvar"}
        policy ∈ {"unified", "flow", "routing", "driven"}

        This version assumes the simplified SLAData:
        - d.t is shape (I,) (distance to the single facility)
        - d.t_star is shape (I,)
        - routing is described by d.mode plus (d.gamma or d.omega)
        - d.Lambda and d.pi are available (computed from routing)
        - optional: d.mu_cost is available
        """
        d = self.data

        I = int(d.t.shape[0])
        R = int(d.pi.shape[0])

        t_star = np.asarray(t_star, dtype=float).reshape(-1)

        M = mf.Model("SLA_model")
        M.setLogHandler(sys.stdout)
        M.setSolverParam("log", 0)


        # ------------------ Arrival totals Lambda ------------------
        # We keep Lambda as a variable (useful for driven policy), but for
        # unified/flow/routing we pin it with equalities.
        Lambda = d.Lambda
        
        # ------------------ Decision variables ------------------
        mu = M.variable("mu", R, mf.Domain.greaterThan(0.0))
        s = M.variable("s", I, mf.Domain.binary())
        # Optional: warm start for binary variable s
        Delta = np.asarray(t_star, dtype=float).reshape(I) - np.asarray(d.t, dtype=float).reshape(I)
        K = int(math.ceil(beta * I))
        # indices of K largest Delta (descending)
        topK = np.argsort(Delta)[-K:]   # unsorted top-K indices
        topK_set = set(topK.tolist())

        # fix s values
        for i in range(I):
            val = 1.0 if i in topK_set else 0.0
            M.constraint(f"fix_s[{i}]", s.index(i), mf.Domain.equalsTo(val))

        # ------------------ Auxiliary variables ------------------
        u = M.variable("u", [I, R], mf.Domain.lessThan(0.0))
        z = M.variable("z", [I, R], mf.Domain.greaterThan(0.0))
        diff = M.variable("diff", R, mf.Domain.greaterThan(0.0))
        nu = M.variable("nu", R, mf.Domain.unbounded())
        l = M.variable("l", R, mf.Domain.greaterThan(0.0))
        eta = M.variable("eta", 1, mf.Domain.greaterThan(0.0))
        U = M.variable("U", I, mf.Domain.greaterThan(0.0))
        rr = M.variable("r", I, mf.Domain.greaterThan(0.0))
        tau = M.variable("tau", R, mf.Domain.greaterThan(0.0))

        if fix_s:
            for a in range(I):
                M.constraint(
                    f"fix_s_{a}",
                    s.index(a),
                    mf.Domain.equalsTo(1.0)
                )

        ### Definition of diff = mu-Lambda
        for r in range(R):
            M.constraint(
                f"diff_{r}",
                mf.Expr.add(mf.Expr.sub(diff.index(r), mu.index(r)), Lambda[r]),
                mf.Domain.equalsTo(0.0)
            )
        

        # mu_r >= Lambda_r + eps
        for r in range(R):
            M.constraint(
                f"C1_{r}",
                diff.index(r),
                mf.Domain.greaterThan(float(self.eps))
                
            )
            #Lambda_r >= 0.5 \mu_r: \mu_r <= 2 \Lambda_r
            # M.constraint(
            #     f"Utilization_{r}",
            #     mu.index(r),
            #     mf.Domain.lessThan(float(2*d.Lambda[r]))
            #)
       # sum_r pi_r z_r <= 1 + (alpha-1)*s_a for each a 
        for a in range(I):
            z_a = z.slice([a, 0], [a + 1, R]).reshape(R)
            lhs = mf.Expr.dot(np.asarray(d.pi, dtype=float), z_a)
            rhs = mf.Expr.add(1.0, mf.Expr.mul(float(alpha) - 1.0, s.index(a)))
            M.constraint(f"C2_{a}", mf.Expr.sub(lhs, rhs), mf.Domain.lessThan(0.0))
        # sum_a s_a >= ceil(beta*I)
        if not fix_s:
            M.constraint("C3", mf.Expr.sum(s), mf.Domain.greaterThan(math.ceil(beta * I)))

        # 
        
        for a in range(I):
            for r in range(R):
                base_expr = mf.Expr.mul(float(Delta[a]), diff.index(r))

                # u = -Delta*(mu-Lambda)
                M.constraint(
                    f"C4_{a}_{r}",
                    mf.Expr.add(u.index(a, r), base_expr),
                    mf.Domain.equalsTo(0.0)
                )

                # (z_{a,r}, s_a, u_{a,r}) in exponential cone
                M.constraint(
                    f"C5_{a}_{r}",
                    mf.Expr.hstack(z.index(a, r), s.index(a), u.index(a, r)),
                    mf.Domain.inPExpCone()
                )

        # ------------------ Exp-cone constraints for log terms ------------------
        for r in range(R):
            M.constraint(
                f"C6_{r}",
                mf.Expr.hstack(diff.index(r), 1.0, nu.index(r)),
                mf.Domain.inPExpCone()
            )
        # (diff_r, 1, nu_r) in exponential cone
        

        # \nu_r + l_r >= 0
        for r in range(R):
            M.constraint(f"C7_{r}", mf.Expr.add(nu.index(r), l.index(r)), mf.Domain.greaterThan(0.0))
        # (tau_r, 1, l_r) in exponential cone
        for r in range(R):
            M.constraint(f"C8_{r}", mf.Expr.hstack(tau.index(r), 1.0, l.index(r)), mf.Domain.inPExpCone())
        sum_pi_v = mf.Expr.dot(np.asarray(d.pi, dtype=float), tau)

        # --- Define r_a and U_a for all a ---
        for a in range(I):
            # r_a = t[a] + sum_r pi_r * tau_r
            M.constraint(
                f"C9_{a}",
                mf.Expr.sub(rr.index(a), sum_pi_v),
                mf.Domain.equalsTo(float(d.t[a]))
            )

            # U_a >= r_a - eta
            M.constraint(
                f"C10_{a}",
                mf.Expr.sub(U.index(a), mf.Expr.sub(rr.index(a), eta.index(0))),
                mf.Domain.greaterThan(0.0)
            )

        # --- Risk constraint: CVaR for beta<1, worst-case for beta~1 ---
        if beta >= 0.999:
            # Worst-case: max_a r_a <= Gamma  <=>  r_a <= Gamma for all a
            for a in range(I):
                M.constraint(
                    f"WC_{a}",
                    rr.index(a),
                    mf.Domain.lessThan(float(Gamma))
                )
        else:
            # CVaR tail size K = ceil((1-beta)*I), at least 1
            K = int(np.ceil((1.0 - beta) * I))
            K = max(1, K)
            coef = 1.0 / float(K)

            cvar_expr = mf.Expr.add(eta.index(0), mf.Expr.mul(coef, mf.Expr.sum(U)))
            M.constraint("C11", cvar_expr, mf.Domain.lessThan(float(Gamma)))
        #print("Gamma constraint RHS:", Gamma)



        # ------------------ Objective ------------------
        cost_mu = np.asarray(d.mu_cost, dtype=float).reshape(R)
        self.cost_mu = cost_mu
        self.kappa = float(kappa)

        obj = mf.Expr.add(
            mf.Expr.dot(cost_mu, mu),
            mf.Expr.mul(float(-kappa), mf.Expr.sum(nu))
        )
        M.objective(mf.ObjectiveSense.Minimize, obj)


        
        # ------------------ Vars dict ------------------
        vars_dict = {
            "alpha": float(alpha),
            "kappa": float(kappa),
            "lam": np.asarray(d.lam, dtype=float),
            "gamma": None if d.gamma is None else np.asarray(d.gamma, dtype=float),
            "omega": None if d.omega is None else np.asarray(d.omega, dtype=float),
            "slack_t": float(slack_t),
            "t_star": np.asarray(t_star, dtype=float),
            "Lambda": Lambda,
            "mu": mu,
            "s": s,
            "u": u,
            "z": z,
            "diff": diff,
            "nu": nu,
            "l": l,
            "tau": tau,
            "eta": eta,
            "U": U,
            "r": rr
        }

        # Solver parameters
        M.setSolverParam("mioTolRelGap", mio_gap)
        M.setSolverParam("mioMaxTime", mio_time)
        M.setSolverParam("mioConstructSol", "on")

        # Optional exports again (kept)
        if export_task is not None:
            M.writeTask(export_task)
            if export_ptf is not None:
                try:
                    with mosek.Task() as T:
                        T.readdata(export_task)
                        T.writedata(export_ptf)
                    #print(f"✓ Wrote PTF to {export_ptf}")
                except Exception as e:
                    print(f"PTF export failed: {e}", file=sys.stderr)

        return M, vars_dict

    def build_master(self, beta):

        d = self.data

        I = int(d.t.shape[0])
        R = int(d.pi.shape[0])

        M = mf.Model("master")
        s = M.variable("s", I, mf.Domain.binary())
        theta = M.variable("theta", 1, mf.Domain.greaterThan(0.0))

        # cardinality: sum s >= ceil(beta*|A|)
        M.constraint(mf.Expr.sum(s), mf.Domain.greaterThan(math.ceil(beta*I)))
        conflicts = self.data.conflicts or []
        for (i, j) in conflicts:
            M.constraint(f"conf_{i}_{j}", mf.Expr.add(s.index(i), s.index(j)), mf.Domain.lessThan(1.0))


        # objective: min theta
        M.objective(mf.ObjectiveSense.Minimize, theta)

        # store list of cuts to keep references if you want
        cut_cons = []

        return M, s, theta, cut_cons
    
    def benders(self, 
                beta: float = 0.0,
                kappa: float = 1.0,
                Gamma: float = 100.0,
                alpha: float = 0.05,
                slack_t: float = 0.1,
                t_star=None,
                maxit: int=5000,
                tol: float = 0.01):

        
        master, s_var, theta_var, cuts = self.build_master(beta)

        best_ub = float("inf")

        cum_time = 0.0

        time_sp=0.0
        it_feas=0
        it_opt=0
        feasible_statuses = {
            mf.SolutionStatus.Optimal,
            mf.SolutionStatus.Feasible
            }
        for it in range(maxit):
            t_it0 = time.perf_counter()

            # --- master solve ---
            t0 = time.perf_counter()
            # master.writeTask(f"sla_{it}.task")
            # with mosek.Task() as T:
            #     T.readdata(f"sla_{it}.task")
            #     T.writedata(f"sla_{it}.ptf")
            master.solve()

            if master.getPrimalSolutionStatus() in feasible_statuses:
                t_master = time.perf_counter() - t0

                sbar = np.array(s_var.level()).round().astype(int)
                theta_lb = float(theta_var.level()[0])

                # --- subproblem solve ---
                t0 = time.perf_counter()
                
                t0_sp = time.perf_counter()
                phi, lam, y2, g, coef, sol0  = self.subproblem(sbar, beta, kappa, Gamma, alpha, slack_t, t_star, best_ub)
                if phi<best_ub:
                    sol=sol0
                
                if coef==0.0:
                    it_feas+=1
                    cut_type="F"
                else:
                    it_opt+=1
                    cut_type="O"
                time_sp += time.perf_counter() - t0_sp

                t_sub = time.perf_counter() - t0

                best_ub = min(best_ub, phi)

                # --- add cut ---
                if coef==0.0:
                    b=len([a for a in range(len(sbar)) if sbar[a]>0.5])-1
                else:
                    b = phi - float(np.dot(g, sbar))
                cuts.append(self.add_benders_cut(master, s_var, theta_var, g, b, coef))

                gap = best_ub - theta_lb
                rel_gap=gap/best_ub

                t_it = time.perf_counter() - t_it0
                cum_time += t_it

                print(
                    f"{cut_type}) it={it:02d}  theta(LB)={theta_lb:.6f}  phi(UB)={phi:.6f}  rel_gap={100*rel_gap:.2f}%  "
                    f"t_master={t_master:.3f}s  t_sub={t_sub:.3f}s  t_it={t_it:.3f}s  t_cum={cum_time:.3f}s"
                )

                sol.cuts_opt=it_opt
                sol.cuts_feas=it_feas
                sol.benders_cuts=it
                sol.lb_benders=theta_lb
                sol.TotalTime=cum_time
                sol.ub_benders=best_ub

                if rel_gap <= tol or it_feas>=50:
                    break
            else:
                sol = SLASolution(
                z=None,
                u=None,
                mu=None,
                nu=None,
                Lambda=self.data.Lambda,
                s=None,
                eta=None,
                U=None,
                r=None,
                cvar_value=None,
                objective=None,
                problem_status=master.getPrimalSolutionStatus(),
                solution_status=master.getPrimalSolutionStatus(),
                TotalTime=None,
                MIPTime=None,
                MIPGap=None,
                Nodes=None,
                Cost_mu=None,
                Cost_log=None
                )
                print("Infeasible")

        return sol

    def add_benders_cut(self, M, s_var, theta_var, g, b, coef):

        # theta >= b + sum_a g_a s_a
        if coef==0.0:
            expr = mf.Expr.dot(g, s_var)
            con = M.constraint(expr, mf.Domain.lessThan(float(b)))
        else:
            expr = mf.Expr.dot(g, s_var)
            con = M.constraint(mf.Expr.sub(theta_var, expr), mf.Domain.greaterThan(float(b)))

    
        return con  
    
    def subproblem(
        self,
        bar_s: np.ndarray,
        beta: float = 0.0,
        kappa: float = 1.0,
        Gamma: float = 100.0,
        alpha: float = 0.05,
        slack_t: float = 0.1,
        t_star: float=None,
        best_ub: float=None,
    ):
        """
        Build the Fusion model for the SLA formulation.

        model ∈ {"sla", "selective", "cvar"}
        policy ∈ {"unified", "flow", "routing", "driven"}

        This version assumes the simplified SLAData:
        - d.t is shape (I,) (distance to the single facility)
        - d.t_star is shape (I,)
        - routing is described by d.mode plus (d.gamma or d.omega)
        - d.Lambda and d.pi are available (computed from routing)
        - optional: d.mu_cost is available
        """
        d = self.data

        I = int(d.t.shape[0])
        R = int(d.pi.shape[0])

        t_star = np.asarray(t_star, dtype=float).reshape(-1)

        S = mf.Model("SP")
        S.setLogHandler(sys.stdout)
        S.setSolverParam("log", 0)


        # ------------------ Arrival totals Lambda ------------------
        # We keep Lambda as a variable (useful for driven policy), but for
        # unified/flow/routing we pin it with equalities.
        Lambda = d.Lambda
        
        # ------------------ Decision variables ------------------
        mu = S.variable("mu", R, mf.Domain.greaterThan(0.0))

        # ------------------ Auxiliary variables ------------------
        u = S.variable("u", [I, R], mf.Domain.lessThan(0.0))
        z = S.variable("z", [I, R], mf.Domain.greaterThan(0.0))
        diff = S.variable("diff", R, mf.Domain.greaterThan(0.0))
        nu = S.variable("nu", R, mf.Domain.unbounded())
        l = S.variable("l", R, mf.Domain.greaterThan(0.0))
        eta = S.variable("eta", 1, mf.Domain.greaterThan(0.0))
        U = S.variable("U", I, mf.Domain.greaterThan(0.0))
        rr = S.variable("r", I, mf.Domain.greaterThan(0.0))
        tau = S.variable("tau", R, mf.Domain.greaterThan(0.0))


        ### Definition of diff = mu-Lambda
        for r in range(R):
            S.constraint(
                f"diff_{r}",
                mf.Expr.add(mf.Expr.sub(diff.index(r), mu.index(r)), Lambda[r]),
                mf.Domain.equalsTo(0.0)
            )
        

        # mu_r >= Lambda_r + eps
        for r in range(R):
            S.constraint(
                f"C1_{r}",
                diff.index(r),
                mf.Domain.greaterThan(float(self.eps))
                
            )

       # sum_r pi_r z_r <= 1 + (alpha-1)*s_a for each a 
        c1={}
        for a in range(I):
            z_a = z.slice([a, 0], [a + 1, R]).reshape(R)
            lhs = mf.Expr.dot(np.asarray(d.pi, dtype=float), z_a)
            rhs = float(1 + (alpha-1)*bar_s[a])
            c1[a] = S.constraint(f"C2_{a}", lhs, mf.Domain.lessThan(rhs))
        # sum_a s_a >= ceil(beta*I)
        # 
        Delta = np.asarray(t_star, dtype=float).reshape(I) - np.asarray(d.t, dtype=float).reshape(I)

        c2={}
        for a in range(I):
            for r in range(R):
                base_expr = mf.Expr.mul(float(Delta[a]), diff.index(r))

                # u = -Delta*(mu-Lambda)
                S.constraint(
                    f"C4_{a}_{r}",
                    mf.Expr.add(u.index(a, r), base_expr),
                    mf.Domain.equalsTo(0.0)
                )

                # (z_{a,r}, s_a, u_{a,r}) in exponential cone
                c2[a,r]=S.constraint(
                    f"C5_{a}_{r}",
                    mf.Expr.hstack(z.index(a, r), float(bar_s[a]), u.index(a, r)),
                    mf.Domain.inPExpCone()
                )

        # ------------------ Exp-cone constraints for log terms ------------------
        for r in range(R):
            S.constraint(
                f"C6_{r}",
                mf.Expr.hstack(diff.index(r), 1.0, nu.index(r)),
                mf.Domain.inPExpCone()
            )
        # (diff_r, 1, nu_r) in exponential cone
        

        # \nu_r + l_r >= 0
        for r in range(R):
            S.constraint(f"C7_{r}", mf.Expr.add(nu.index(r), l.index(r)), mf.Domain.greaterThan(0.0))
        # (tau_r, 1, l_r) in exponential cone
        for r in range(R):
            S.constraint(f"C8_{r}", mf.Expr.hstack(tau.index(r), 1.0, l.index(r)), mf.Domain.inPExpCone())
        sum_pi_v = mf.Expr.dot(np.asarray(d.pi, dtype=float), tau)

        # --- Define r_a and U_a for all a ---
        for a in range(I):
            # r_a = t[a] + sum_r pi_r * tau_r
            S.constraint(
                f"C9_{a}",
                mf.Expr.sub(rr.index(a), sum_pi_v),
                mf.Domain.equalsTo(float(d.t[a]))
            )

            # U_a >= r_a - eta
            S.constraint(
                f"C10_{a}",
                mf.Expr.sub(U.index(a), mf.Expr.sub(rr.index(a), eta.index(0))),
                mf.Domain.greaterThan(0.0)
            )

        # --- Risk constraint: CVaR for beta<1, worst-case for beta~1 ---
        if beta >= 0.999:
            # Worst-case: max_a r_a <= Gamma  <=>  r_a <= Gamma for all a
            for a in range(I):
                S.constraint(
                    f"WC_{a}",
                    rr.index(a),
                    mf.Domain.lessThan(float(Gamma))
                )
        else:
            # CVaR tail size K = ceil((1-beta)*I), at least 1
            K = int(np.ceil((1.0 - beta) * I))
            K = max(1, K)
            coef = 1.0 / float(K)

            cvar_expr = mf.Expr.add(eta.index(0), mf.Expr.mul(coef, mf.Expr.sum(U)))
            S.constraint("C11", cvar_expr, mf.Domain.lessThan(float(Gamma)))
        #print("Gamma constraint RHS:", Gamma)



        # ------------------ Objective ------------------
        cost_mu = np.asarray(d.mu_cost, dtype=float).reshape(R)
        self.cost_mu = cost_mu
        self.kappa = float(kappa)

        obj = mf.Expr.add(
            mf.Expr.dot(cost_mu, mu),
            mf.Expr.mul(float(-kappa), mf.Expr.sum(nu))
        )
        S.objective(mf.ObjectiveSense.Minimize, obj)

        S.solve()


        var = {
            "alpha": float(alpha),
            "kappa": float(kappa),
            "lam": np.asarray(d.lam, dtype=float),
            "gamma": None if d.gamma is None else np.asarray(d.gamma, dtype=float),
            "omega": None if d.omega is None else np.asarray(d.omega, dtype=float),
            "slack_t": float(slack_t),
            "t_star": np.asarray(t_star, dtype=float),
            "Lambda": Lambda,
            "mu": mu,
            "u": u,
            "z": z,
            "diff": diff,
            "nu": nu,
            "l": l,
            "tau": tau,
            "eta": eta,
            "U": U,
            "r": rr
        }

        sol_status = str(S.getPrimalSolutionStatus())

        feasible_statuses = {
            mf.SolutionStatus.Optimal,
            mf.SolutionStatus.Feasible
            }
        
        lam=np.zeros(I)
        y_s=np.zeros((I,R))
        phi=float("inf")
        b=0.0
        if S.getPrimalSolutionStatus() in feasible_statuses:
            phi = S.primalObjValue()
            # ---DUALS
            lam = np.array([c1[a].dual()[0] for a in range(I)], dtype=float)
            # --- duals for exp cone C5_{a,r} ---
            y = np.zeros((I, R, 3), dtype=float)
            for a in range(I):
                for r in range(R):
                    y[a, r, :] = np.array(c2[a, r].dual(), dtype=float)
            # component associated with s in hstack(z, s, u)
            y_s = y[:, :, 1]
            # Benders slope on s_a
            g = (alpha - 1.0) * lam + y_s.sum(axis=1)
            phi = S.primalObjValue()
            coef=1.0
            eta_val=float(var["eta"].level()[0])
            U_val=np.array(var["U"].level())
            mu_val=np.array(var["mu"].level())
            nu_val=np.array(var["nu"].level())
            if beta>0.99:
                cvar_val=eta_val
            else:
                cvar_val = eta_val + (1.0 / ((1.0 - beta) * I)) * U_val.sum()
            sol = SLASolution(
                z=np.array(var["z"].level()).reshape(I, R),
                u=np.array(var["u"].level()).reshape(I, R),
                mu=mu_val,
                nu=nu_val,
                Lambda=np.array(var["Lambda"]),
                s=bar_s,
                eta=float(var["eta"].level()[0]),
                U=U_val,
                r=np.array(var["r"].level()),
                cvar_value=cvar_val,
                objective=phi,
                problem_status=None,
                solution_status=None,
                TotalTime=None,
                MIPTime=None,
                MIPGap=None,
                Nodes=None,
                Cost_mu=float(np.dot(d.mu_cost, mu_val)),
                Cost_log=sum(nu_val)
            )
            
        else:
            g=np.empty(I)
            for a in range(I):
                g[a]=1.0 if bar_s[a]>0.5 else 0
            coef=0.0
            sol = SLASolution(
                z=None,
                u=None,
                mu=[None for r1 in range(R)],
                nu=[None for r1 in range(R)],
                Lambda=[None for r1 in range(R)],
                s=bar_s,
                eta=None,
                U=None,
                r=None,
                cvar_value=None,
                objective=phi,
                problem_status=None,
                solution_status=None,
                TotalTime=None,
                MIPTime=None,
                MIPGap=None,
                Nodes=None,
                Cost_mu=None,
                Cost_log=None
            )
        S.dispose()
        return phi, lam, y_s, g, coef, sol


    def solve(self,
                beta: float = 0.0,
                Gamma: float = 100.0,
                kappa: float = 1.0,
                alpha: float = 0.05,
                slack_t: float = 0.1,
                fix_s: bool = False,
                t_star: Optional[np.ndarray] = None,   # <-- ADD
                **build_kwargs) -> SLASolution:


        
            if t_star is None:
                t_star = np.asarray(d.t, dtype=float) * (1.0 + float(slack_t))
            else:
                t_star = np.asarray(t_star, dtype=float).reshape(-1)
            # 1. Build model
            M, var = self.model_SLA(
                beta=beta,
                kappa=kappa,
                Gamma=Gamma,
                alpha=alpha,
                slack_t=slack_t,
                fix_s=fix_s,
                t_star=t_star,
                **build_kwargs
            )
            print("Model built. Starting solve...")
            #M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
            # 2. Solve
            # General solver logging
            M.setSolverParam("log", 1)
            # M.setSolverParam("logMio", 1)
            # M.setSolverParam("logIntpnt", 1)
            # M.setSolverParam("logPresolve", 1)
            M.setSolverParam("presolveUse", "off")

            # M.writeTask("sla.task")
            # with mosek.Task() as T:
            #     T.readdata("sla.task")
            #     T.writedata("sla.ptf")
            M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
            M.solve()
            pr_status = M.getProblemStatus(mf.SolutionType.Integer)
            sol_status = M.getPrimalSolutionStatus(mf.SolutionType.Integer)
            print("Problem status :", pr_status)
            print("Solution status:", sol_status)
            # 3. Extract solver info
            try:
                total_time = M.getSolverDoubleInfo("optimizerTime")
            except Exception:
                total_time = None

            try:
                mip_time = M.getSolverDoubleInfo("mioTime")
            except Exception:
                mip_time = None

            try:
                mip_gap = M.getSolverDoubleInfo("mioObjRelGap")
            except Exception:
                mip_gap = None

            try:
                node_count = M.getSolverIntInfo("mioNodes")
            except Exception:
                node_count = None

            problem_status = str(M.getProblemStatus())
            solution_status = str(M.getPrimalSolutionStatus())

            feasible_statuses = {
                mf.SolutionStatus.Optimal,
                mf.SolutionStatus.Feasible
            }

            if M.getPrimalSolutionStatus() not in feasible_statuses:
                print("⚠️ Problem is infeasible or no primal solution available.")
                M.dispose()
                return SLASolution(
                    z=None,
                    u=None,
                    mu=None,
                    objective=np.inf,
                    problem_status=problem_status,
                    solution_status=solution_status,
                    TotalTime=total_time,
                    MIPTime=mip_time,
                    MIPGap=mip_gap,
                    Nodes=node_count,
                )


            # 4. Extract solution
            d = self.data
            I = d.t.shape[0]
            R = d.pi.shape[0]

            
            nu_val = np.array(var["nu"].level())
            mu_val = np.array(var["mu"].level())
            z_val = np.array(var["z"].level()).reshape(I, R)
            u_val = np.array(var["u"].level()).reshape(I, R)
            Lambda_val = np.array(var["Lambda"])
            s_val  = np.array(var["s"].level())
            eta_val = float(var["eta"].level()[0])
            U_val = np.array(var["U"].level())
            r_val = np.array(var["r"].level())
            if beta>0.99:
                cvar_val=eta_val
            else:
                cvar_val = eta_val + (1.0 / ((1.0 - beta) * I)) * U_val.sum()


            obj_val = float(M.primalObjValue())
            M.dispose()
    
            return SLASolution(
                z=z_val,
                u=u_val,
                mu=mu_val,
                nu=nu_val,
                Lambda=Lambda_val,
                s=s_val,
                eta=eta_val,
                U=U_val,
                r=r_val,
                cvar_value=cvar_val,
                objective=obj_val,
                problem_status=problem_status,
                solution_status=solution_status,
                TotalTime=total_time,
                MIPTime=mip_time,
                MIPGap=mip_gap,
                Nodes=node_count,
                Cost_mu=float(np.dot(d.mu_cost, mu_val)),
                Cost_log=sum(nu_val)
            )

    def solve_sort(self,
                beta: float = 0.0,
                Gamma: float = 100.0,
                kappa: float = 1.0,
                alpha: float = 0.05,
                slack_t: float = 0.1,
                fix_s: bool = False,
                t_star: Optional[np.ndarray] = None,   # <-- ADD
                **build_kwargs) -> SLASolution:


        
            if t_star is None:
                t_star = np.asarray(d.t, dtype=float) * (1.0 + float(slack_t))
            else:
                t_star = np.asarray(t_star, dtype=float).reshape(-1)
            # 1. Build model
            M, var = self.model_SLA_sort(
                beta=beta,
                kappa=kappa,
                Gamma=Gamma,
                alpha=alpha,
                slack_t=slack_t,
                fix_s=fix_s,
                t_star=t_star,
                **build_kwargs
            )
            print("Model sort built. Starting solve...")
            #M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
            # 2. Solve
            # General solver logging
            M.setSolverParam("log", 0)
            # M.setSolverParam("logMio", 1)
            # M.setSolverParam("logIntpnt", 1)
            # M.setSolverParam("logPresolve", 1)
            M.setSolverParam("presolveUse", "off")

            # M.writeTask("sla.task")
            # with mosek.Task() as T:
            #     T.readdata("sla.task")
            #     T.writedata("sla.ptf")
            M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
            M.solve()
            pr_status = M.getProblemStatus(mf.SolutionType.Integer)
            sol_status = M.getPrimalSolutionStatus(mf.SolutionType.Integer)
            print("Problem status :", pr_status)
            print("Solution status:", sol_status)
            # 3. Extract solver info
            try:
                total_time = M.getSolverDoubleInfo("optimizerTime")
            except Exception:
                total_time = None

            try:
                mip_time = M.getSolverDoubleInfo("mioTime")
            except Exception:
                mip_time = None

            try:
                mip_gap = M.getSolverDoubleInfo("mioObjRelGap")
            except Exception:
                mip_gap = None

            try:
                node_count = M.getSolverIntInfo("mioNodes")
            except Exception:
                node_count = None

            problem_status = str(M.getProblemStatus())
            solution_status = str(M.getPrimalSolutionStatus())

            feasible_statuses = {
                mf.SolutionStatus.Optimal,
                mf.SolutionStatus.Feasible
            }

            if M.getPrimalSolutionStatus() not in feasible_statuses:
                print("⚠️ Problem is infeasible or no primal solution available.")
                M.dispose()
                return SLASolution(
                    z=None,
                    u=None,
                    mu=None,
                    objective=np.inf,
                    problem_status=problem_status,
                    solution_status=solution_status,
                    TotalTime=total_time,
                    MIPTime=mip_time,
                    MIPGap=mip_gap,
                    Nodes=node_count,
                )


            # 4. Extract solution
            d = self.data
            I = d.t.shape[0]
            R = d.pi.shape[0]

            
            nu_val = np.array(var["nu"].level())
            mu_val = np.array(var["mu"].level())
            z_val = np.array(var["z"].level()).reshape(I, R)
            u_val = np.array(var["u"].level()).reshape(I, R)
            Lambda_val = np.array(var["Lambda"])
            s_val  = np.array(var["s"].level())
            eta_val = float(var["eta"].level()[0])
            U_val = np.array(var["U"].level())
            r_val = np.array(var["r"].level())
            if beta>0.99:
                cvar_val=eta_val
            else:
                cvar_val = eta_val + (1.0 / ((1.0 - beta) * I)) * U_val.sum()


            obj_val = float(M.primalObjValue())
            M.dispose()
    
            return SLASolution(
                z=z_val,
                u=u_val,
                mu=mu_val,
                nu=nu_val,
                Lambda=Lambda_val,
                s=s_val,
                eta=eta_val,
                U=U_val,
                r=r_val,
                cvar_value=cvar_val,
                objective=obj_val,
                problem_status=problem_status,
                solution_status=solution_status,
                TotalTime=total_time,
                MIPTime=mip_time,
                MIPGap=mip_gap,
                Nodes=node_count,
                Cost_mu=float(np.dot(d.mu_cost, mu_val)),
                Cost_log=sum(nu_val)
            )
    
    def ModelAfterSolve(self,
                beta,
                Gamma,
                kappa,
                alpha,
                slack_t,
                fix_s,
                t_star,   # <-- ADD
                **build_kwargs) -> SLASolution:
        
            sol = self.solve(
                beta,
                Gamma,
                kappa,
                alpha,
                slack_t,
                fix_s,
                t_star, 
                **build_kwargs)
            
            print("Previous MU: ", sol.mu)
            d = self.data

            objective = sol.objective

            I = int(d.t.shape[0])
            R = int(d.pi.shape[0])

            if t_star is None:
                t_star = np.asarray(d.t, dtype=float) * (1.0 + float(slack_t))
            else:
                t_star = np.asarray(t_star, dtype=float).reshape(-1)
                if t_star.shape[0] != I:
                    raise ValueError(f"t_star must have length I={I}, got {t_star.shape[0]}.")

            print("Now, solve after...")
            
            Lambda = d.Lambda
            
        

            nu_val = None if sol.mu is None else [np.log(sol.mu[r]-Lambda[r]) for r in range(R)]
            r_val =  None if sol.mu is None else  [d.t[a] + sum(d.pi[r]/(sol.mu[r]-Lambda[r]) for r in range(R)) for a in range(I)]
            if sol.mu is None:
                eta_val=None
                cval_val=None
                U_val=None
                return SLASolution(
                    z=None,
                    u=None,
                    mu=None,
                    nu=None,
                    Lambda=Lambda,
                    s=None,
                    eta=None,
                    U=None,
                    r=None,
                    cvar_value=None,
                    objective=None,
                    problem_status=sol.problem_status,
                    solution_status=sol.solution_status,
                    TotalTime=sol.TotalTime,
                    MIPTime=sol.MIPTime,
                    MIPGap=None,
                    Nodes=sol.Nodes,
                    Cost_mu=None,
                    Cost_log=None
            )
            
            else:
                eta_val, cvar_val = cvar(r_val, beta=beta)
                U_val = [np.max(r_val[a]-eta_val, 0) for a in range(I)]
                return SLASolution(
                    z=sol.z,
                    u=sol.u,
                    mu=sol.mu,
                    nu=nu_val,
                    Lambda=Lambda,
                    s=sol.s,
                    eta=eta_val,
                    U=U_val,
                    r=r_val,
                    cvar_value=cvar_val,
                    objective=sol.objective,
                    problem_status=sol.problem_status,
                    solution_status=sol.solution_status,
                    TotalTime=sol.TotalTime,
                    MIPTime=sol.MIPTime,
                    MIPGap=sol.MIPGap,
                    Nodes=sol.Nodes,
                    Cost_mu=float(np.dot(d.mu_cost, sol.mu)),
                    Cost_log=sum(nu_val)
            )

    def ModelAfterSolve_sort(self,
                beta,
                Gamma,
                kappa,
                alpha,
                slack_t,
                fix_s,
                t_star,   # <-- ADD
                **build_kwargs) -> SLASolution:
        
            sol = self.solve_sort(
                beta,
                Gamma,
                kappa,
                alpha,
                slack_t,
                fix_s,
                t_star, 
                **build_kwargs)
            
            print("Previous MU: ", sol.mu)
            d = self.data

            objective = sol.objective

            I = int(d.t.shape[0])
            R = int(d.pi.shape[0])

            if t_star is None:
                t_star = np.asarray(d.t, dtype=float) * (1.0 + float(slack_t))
            else:
                t_star = np.asarray(t_star, dtype=float).reshape(-1)
                if t_star.shape[0] != I:
                    raise ValueError(f"t_star must have length I={I}, got {t_star.shape[0]}.")

            print("Now, solve after...")
            
            Lambda = d.Lambda
            
        

            nu_val = [np.log(sol.mu[r]-Lambda[r]) for r in range(R)]
            r_val = [d.t[a] + sum(d.pi[r]/(sol.mu[r]-Lambda[r]) for r in range(R)) for a in range(I)]
            eta_val, cvar_val = cvar(r_val, beta=beta)
            U_val = [np.max(r_val[a]-eta_val, 0) for a in range(I)]
            return SLASolution(
                z=sol.z,
                u=sol.u,
                mu=sol.mu,
                nu=nu_val,
                Lambda=Lambda,
                s=sol.s,
                eta=eta_val,
                U=U_val,
                r=r_val,
                cvar_value=cvar_val,
                objective=sol.objective,
                problem_status=sol.problem_status,
                solution_status=sol.solution_status,
                TotalTime=sol.TotalTime,
                MIPTime=sol.MIPTime,
                MIPGap=sol.MIPGap,
                Nodes=sol.Nodes,
                Cost_mu=float(np.dot(d.mu_cost, sol.mu)),
                Cost_log=sum(nu_val)
            )        

                
def cvar(values, beta=0.75):
    values = np.asarray(values)
    var = np.quantile(values, beta)

    tail_losses = values[values >= var]
    return var, tail_losses.mean()

def sol_to_row(sol, meta):
    """
    sol  : output of inst.ModelAfterSolve (dict-like or object)
    meta : dict with experiment parameters
    """
    row = dict(meta)

    # --- Solver-level info ---
    row["status"]   = getattr(sol, "status", None)
    row["objective"] = getattr(sol, "objective", None)
    row["runtime"]  = getattr(sol, "runtime", None)

    # --- Service rates ---
    mu = getattr(sol, "mu", None)
    if mu is not None:
        for r, val in enumerate(mu):
            row[f"mu_{r}"] = float(val)

        row["sum_mu"] = float(np.sum(mu))

    # --- Arrival rates / slack ---
    Lambda = getattr(sol, "Lambda", None)
    if mu is not None and Lambda is not None:
        slack = np.array(mu) - np.array(Lambda)
        row["min_slack"] = float(slack.min())
        row["max_rho"]   = float(np.max(np.array(Lambda) / np.array(mu)))

    # --- SLA / risk metrics ---
    row["sla_pass_rate"] = getattr(sol, "sla_pass_rate", None)
    row["mean_shortfall"] = getattr(sol, "sla_mean_shortfall", None)
    row["cvar"] = getattr(sol, "cvar", None)

    return row


def compute_lambda_total(df):
    df = df.copy()
    s = df["INCIDENT_DATETIME"].astype(str).str.strip()

    dt = pd.to_datetime(s, format="%m/%d/%y %H:%M", errors="coerce")
    if dt.notna().sum() == 0:
        dt = pd.to_datetime(s, errors="coerce")

    df["INCIDENT_DATETIME"] = dt
    df = df.dropna(subset=["INCIDENT_DATETIME"])

    t0 = df["INCIDENT_DATETIME"].min()
    t1 = df["INCIDENT_DATETIME"].max()
    T_obs_seconds = (t1 - t0).total_seconds()

    if T_obs_seconds <= 0:
        raise ValueError(f"Bad window: t0={t0}, t1={t1}")

    lam_total = len(df) / T_obs_seconds   # arrivals per second
    return lam_total

import numpy as np
import pandas as pd

def estimate_mu_from_mixture(df, pi, max_iter=200, tol=1e-8):
    pi = np.asarray(pi, dtype=float)
    pi = pi / pi.sum()
    R = len(pi)

    # Build X = (waiting + service)
    X = np.maximum(
        0.0,
        df["TOTAL_INCIDENT_TIME_SECONDS"].to_numpy(dtype=float)
        - df["INCIDENT_TRAVEL_TM_SECONDS_QY"].to_numpy(dtype=float)
    )

    # Drop zeros to avoid degeneracy (optional, but usually helps)
    X = X[np.isfinite(X)]
    X = X[X > 0]
    if len(X) == 0:
        raise ValueError("No positive X = T_obs - t samples available.")

    # Total arrival rate
    lam_total = compute_lambda_total(df)
    lam_r = pi * lam_total

    # Init theta (mu-lambda) using quantiles of X
    qs = np.quantile(X, np.linspace(0.2, 0.8, R))
    theta = 1.0 / np.maximum(qs, 1.0)  # avoid extreme starts

    ll_prev = -np.inf
    for _ in range(max_iter):
        # E-step: responsibilities
        # shape: (n, R)
        log_num = np.log(pi)[None, :] + np.log(theta)[None, :] - (X[:, None] * theta[None, :])
        # stabilize
        m = log_num.max(axis=1, keepdims=True)
        num = np.exp(log_num - m)
        w = num / num.sum(axis=1, keepdims=True)

        # M-step: update theta
        theta_new = w.sum(axis=0) / (w * X[:, None]).sum(axis=0)

        # Log-likelihood (for convergence)
        ll = np.sum(m[:, 0] + np.log(num.sum(axis=1)))
        if np.abs(ll - ll_prev) < tol:
            theta = theta_new
            break
        theta = theta_new
        ll_prev = ll

    mu_r = lam_r + theta
    return {
        "lambda_total_per_sec": lam_total,
        "pi": pi,
        "lambda_r_per_sec": lam_r,
        "theta_r_mu_minus_lambda_per_sec": theta,
        "mu_r_per_sec": mu_r
    }