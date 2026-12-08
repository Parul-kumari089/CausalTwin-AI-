"""Step 3: causal graph, data-based edge checks and effect estimation."""
import logging
import warnings

import networkx as nx
import numpy as np
import pandas as pd

# Domain knowledge: which variable can influence which.
EDGES = [("type_code", "failure"), ("air_temp", "process_temp"), ("air_temp", "temp_diff"),
         ("process_temp", "temp_diff"), ("torque", "rpm"), ("torque", "power"),
         ("rpm", "power"), ("torque", "strain"), ("tool_wear", "strain"),
         ("temp_diff", "failure"), ("rpm", "failure"), ("power", "failure"),
         ("strain", "failure"), ("tool_wear", "failure"), ("torque", "failure")]


def graph():
    g = nx.DiGraph(EDGES)
    assert nx.is_directed_acyclic_graph(g)
    return g


def edge_strengths(df):
    """Strength of each edge: link between cause and effect after removing the
    effect's other parents. Recomputed on each data window, so the graph updates."""
    g, rows = graph(), []
    for a, b in EDGES:
        others = [p for p in g.predecessors(b) if p != a]
        x = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in others])
        res = []
        for col in (a, b):
            v = df[col].to_numpy(float)
            e = v - x @ np.linalg.lstsq(x, v, rcond=None)[0]
            res.append(e if e.std() > 1e-8 * (v.std() + 1e-12) else None)
        if res[0] is None or res[1] is None:
            s = np.nan  # fully determined by a formula
        else:
            s = float(np.corrcoef(res[0], res[1])[0, 1])
        rows.append({"cause": a, "effect": b, "strength": s})
    return pd.DataFrame(rows)


def estimate_effect(df, treatment):
    """DoWhy backdoor estimate of +1 standard deviation of treatment on failure rate,
    with a placebo test (a fake cause should show an effect near zero)."""
    from dowhy import CausalModel
    logging.getLogger("dowhy").setLevel(logging.ERROR)
    g = graph()
    d = df[list(g.nodes)].astype(float).copy()
    d[treatment] = (d[treatment] - d[treatment].mean()) / d[treatment].std()
    confounders = list(g.predecessors(treatment))
    # Only the confounders, treatment and outcome, so mediators are not controlled for.
    dag = nx.DiGraph([(treatment, "failure")] +
                     [e for c in confounders for e in ((c, treatment), (c, "failure"))])
    gml = "\n".join(nx.generate_gml(dag))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CausalModel(data=d[list(dag.nodes)], treatment=treatment, outcome="failure", graph=gml)
        estimand = m.identify_effect(proceed_when_unidentifiable=True)
        est = m.estimate_effect(estimand, method_name="backdoor.linear_regression")
        placebo = m.refute_estimate(estimand, est, method_name="placebo_treatment_refuter",
                                    placebo_type="permute", num_simulations=20)
    return {"effect": float(est.value), "placebo": float(placebo.new_effect),
            "adjusted_for": confounders,
            "correlation": float(df[treatment].corr(df["failure"]))}
