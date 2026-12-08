# CausalTwin AI (SNH-AI-01)
**Problem:** ML predicts machine failure but not why, or what change would prevent it.
**Users:** maintenance and plant engineers.

## Run
1. Open this folder in VS Code and open a terminal.
2. `pip install -r requirements.txt`
3. Dataset: AI4I 2020 (https://archive.ics.uci.edu/dataset/601) is in `data/raw/ai4i2020.csv`.
4. `python evaluate.py`
5. `streamlit run app.py`

The CSV is included. Without it the app runs in clearly labelled DEMO MODE on self-generated data.

## Workflow
Data -> physics features -> Random Forest risk model -> causal graph -> DoWhy effect estimate
and placebo test -> what-if simulator -> smallest intervention -> confidence and explanation.

## Features
Failure risk, possible reasons, causal graph that updates with the data window, what-if sliders,
ranked interventions, confidence label, DoWhy correlation vs effect comparison.

## Results
Output of `python evaluate.py` on AI4I 2020:
```
Data: AI4I 2020 file (10000, 11) failure rate 3.39%
{'Precision': 0.946, 'Recall': 0.824, 'F1': 0.881, 'ROC AUC': 0.983, 'PR AUC': 0.896}
torque {'effect': 0.0346, 'placebo': -0.0004, 'correlation': 0.1913}
tool_wear {'effect': 0.0191, 'placebo': -0.0, 'correlation': 0.1054}
rpm {'effect': 0.0952, 'placebo': 0.0001, 'correlation': -0.0442}
process_temp {'effect': -0.0283, 'placebo': -0.0007, 'correlation': 0.0359}
Target risk reached (in simulation) for 44/50 high-risk records
Example: Reduce Rotational speed (rpm) by 7% (to 1344.8) 0.97 -> 0.04
```

## Limitations
- AI4I 2020 is a synthetic benchmark, not data from a real factory.
- Causal directions are assumed from domain knowledge; only edge strengths are computed from data.
- What-if results come from the model and a simple torque-to-rpm relation; not verified on a machine.
- The dataset has no true timestamps or event logs; record order is replayed as a stand-in.
- Confidence is a heuristic, not a calibrated probability.
- Change cost score is a simple assumption (percent change; tool replacement = 12).

## Stack and disclosure
Python, Pandas, NumPy, scikit-learn, DoWhy, NetworkX, Plotly, Streamlit.
Dataset: AI4I 2020 Predictive Maintenance, UCI (CC BY 4.0). Code written with AI assistance (Claude).

## Demo video script (about 3 minutes)
1. State the problem (20s).
2. Health tab: pick a failed record, show risk and reasons.
3. Causal graph tab: move the window slider.
4. What-if tab: change torque and tool wear.
5. Recommendation tab: show the smallest action and confidence.
6. Evidence tab: metrics, DoWhy estimate, placebo. End with limitations.
