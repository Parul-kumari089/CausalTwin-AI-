"""Runs the whole pipeline and prints measured results."""
from src.causal import estimate_effect
from src.data import ROOT, load_data
from src.model import risk, train
from src.simulator import describe, fit_rpm_slope, recommend

df, real = load_data()
df.to_csv(ROOT / "data" / "processed" / "clean.csv", index=False)
print("Data:", "AI4I 2020 file" if real else "SIMULATED demo data", df.shape,
      f"failure rate {df.failure.mean():.2%}")
model, metrics = train(df)
print({k: round(v, 3) for k, v in metrics.items()})
for v in ("torque", "tool_wear", "rpm", "process_temp"):
    e = estimate_effect(df, v)
    print(v, {k: round(x, 4) for k, x in e.items() if k != "adjusted_for"})
slope = fit_rpm_slope(df)
bad = df[(df.failure == 1) & (risk(model, df) > 0.5)].head(50)
solved = 0
for i in bad.index:
    before, options, met = recommend(model, df.loc[[i]], slope, df)
    solved += met
print(f"Target risk reached (in simulation) for {solved}/{len(bad)} high-risk records")
print("Example:", describe(options[0]["actions"]), f"{before:.2f} -> {options[0]['after']:.2f}")
