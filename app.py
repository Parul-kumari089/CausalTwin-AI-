"""Step 5: Streamlit dashboard."""
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from src.causal import edge_strengths, estimate_effect, graph
from src.data import load_data
from src.model import risk, train
from src.simulator import (CONTROLS, confidence, describe, explain, fit_rpm_slope,
                           intervene, recommend)

st.set_page_config(page_title="CausalTwin AI", layout="wide")


@st.cache_resource
def setup():
    df, real = load_data()
    model, metrics = train(df)
    return df, real, model, metrics, fit_rpm_slope(df)


df, real, model, metrics, slope = setup()
st.title("CausalTwin AI: why is the machine failing?")
if real:
    st.success(f"Using AI4I 2020 dataset (synthetic benchmark data), {len(df):,} rows")
else:
    st.warning("DEMO MODE: using self-generated simulated data. "
               "Put ai4i2020.csv in data/raw/ and restart.")

st.sidebar.header("Select machine reading")
risky = st.sidebar.checkbox("Show only failed records", True)
pool = df[df["failure"] == 1] if risky else df
i = st.sidebar.selectbox("Record number", pool.index)
row = df.loc[[i]]
target = st.sidebar.slider("Target failure risk", 0.05, 0.5, 0.2, 0.05)

t1, t2, t3, t4, t5 = st.tabs(["Health", "Causal graph", "What-if",
                              "Recommendation", "Model and evidence"])
now = float(risk(model, row)[0])

with t1:
    st.metric("Predicted failure risk", f"{now:.1%}")
    cols = st.columns(4)
    for c, (v, name) in zip(cols, CONTROLS.items()):
        c.metric(name, f"{row[v].iloc[0]:.1f}")
    st.subheader("Possible reasons")
    for line in explain(row, df):
        st.write("- " + line)
    st.subheader("Replay of readings (record order stands in for time)")
    win = df.loc[max(0, i - 100): i]
    st.line_chart(risk(model, win))

with t2:
    n = st.slider("Records used (move to see the graph update)", 1000, len(df), len(df), 500)
    es = edge_strengths(df.iloc[:n])
    g = graph()
    for layer, nodes in enumerate(nx.topological_generations(g)):
        for node in nodes:
            g.nodes[node]["layer"] = layer
    pos = nx.multipartite_layout(g, subset_key="layer")
    fig = go.Figure()
    for r in es.itertuples():
        formula = r.strength != r.strength
        width = 2 if formula else 1 + 8 * abs(r.strength)
        colour = "gray" if formula else ("crimson" if r.strength > 0 else "royalblue")
        (x0, y0), (x1, y1) = pos[r.cause], pos[r.effect]
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x",
                           ayref="y", showarrow=True, arrowhead=2, arrowwidth=width,
                           arrowcolor=colour, standoff=22, startstandoff=22, text="")
    fig.add_trace(go.Scatter(x=[pos[k][0] for k in g], y=[pos[k][1] for k in g],
                             mode="markers+text", text=list(g), textposition="top center",
                             marker=dict(size=24, color="teal")))
    fig.update_layout(height=560, showlegend=False, xaxis_visible=False, yaxis_visible=False)
    st.plotly_chart(fig)
    st.caption("Red: positive link. Blue: negative. Gray: formula. Arrow directions come "
               "from domain knowledge; strengths come from the data (linear estimate).")
    st.dataframe(es)

with t3:
    changes = {}
    for v, name in CONTROLS.items():
        lo, hi, cur = float(df[v].min()), float(df[v].max()), float(row[v].iloc[0])
        val = st.slider(name, lo, hi, cur, key=f"{v}_{i}")
        if abs(val - cur) > 1e-6:
            changes[v] = val
    sim = intervene(row, changes, slope, df) if changes else row
    after = float(risk(model, sim)[0])
    a, b = st.columns(2)
    a.metric("Risk before", f"{now:.1%}")
    b.metric("Risk after", f"{after:.1%}", f"{(after - now) * 100:+.1f} points",
             delta_color="inverse")
    st.dataframe(sim[["torque", "rpm", "tool_wear", "temp_diff", "power", "strain"]])

with t4:
    if now <= target:
        st.success(f"Risk {now:.1%} is already within target. No action needed.")
    else:
        before, options, met = recommend(model, row, slope, df, target)
        best = options[0]
        if not met:
            st.error("No tested change reaches the target. Showing the best found; "
                     "inspect the machine.")
        st.subheader(describe(best["actions"]))
        st.write(f"Predicted risk: **{before:.1%} to {best['after']:.1%}**")
        label, spread, support = confidence(model, best["row"], df)
        st.write(f"Confidence: **{label}** (tree disagreement {spread:.2f}, "
                 f"{support} similar records)")
        st.caption("Model-based simulation. Confirm with an engineer before acting.")
        st.table([{"Action": describe(o["actions"]), "Risk after": f"{o['after']:.1%}",
                   "Change cost score": o["cost"]} for o in options])

with t5:
    st.subheader("Test set performance")
    for c, (k, v) in zip(st.columns(len(metrics)), metrics.items()):
        c.metric(k, f"{v:.3f}")
    st.subheader("Correlation vs causal effect estimate (DoWhy)")
    var = st.selectbox("Variable", ["torque", "tool_wear", "rpm", "process_temp"])
    if st.button("Estimate effect"):
        with st.spinner("Estimating..."):
            e = estimate_effect(df, var)
        st.write(f"Correlation with failure: **{e['correlation']:.3f}**")
        st.write(f"Estimated change in failure rate for +1 std: **{e['effect']:+.4f}**")
        st.write(f"Placebo test (should be near 0): **{e['placebo']:+.4f}**")
        st.write(f"Adjusted for: {e['adjusted_for'] or 'nothing (no parents in graph)'}")
        st.caption("Linear estimate; valid only if the causal graph is correct.")
