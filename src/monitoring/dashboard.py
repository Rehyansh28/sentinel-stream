import json
import os

import plotly.graph_objects as go
import redis
from dash import Dash, Input, Output, dash_table, dcc, html

client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", "6379")),
    decode_responses=True,
)

app = Dash(__name__)
app.title = "Sentinel Stream Ops"

CARD_STYLE = {
    "backgroundColor": "#161b22",
    "border": "1px solid #30363d",
    "borderRadius": "8px",
    "padding": "16px",
    "flex": "1",
    "minWidth": "180px",
}

app.layout = html.Div(
    style={
        "backgroundColor": "#0d1117",
        "color": "#c9d1d9",
        "fontFamily": "Segoe UI, sans-serif",
        "minHeight": "100vh",
        "padding": "24px",
    },
    children=[
        html.H2("Sentinel Stream — Live Fraud & Drift Monitor", style={"marginBottom": "16px"}),
        dcc.Interval(id="refresh", interval=2000, n_intervals=0),
        html.Div(
            id="kpi-row",
            style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginBottom": "24px"},
        ),
        html.Div(
            style={"display": "flex", "gap": "20px", "flexWrap": "wrap"},
            children=[
                html.Div(
                    style={**CARD_STYLE, "flex": "2", "minWidth": "460px"},
                    children=[
                        html.H4("Recent Explained Alerts", style={"marginTop": "0"}),
                        dash_table.DataTable(
                            id="alerts-table",
                            columns=[
                                {"name": "Card", "id": "card"},
                                {"name": "Amount ($)", "id": "amt"},
                                {"name": "Risk Prob", "id": "prob"},
                                {"name": "Top-3 TreeSHAP Drivers", "id": "reasons"},
                            ],
                            style_table={"overflowX": "auto"},
                            style_header={
                                "backgroundColor": "#21262d",
                                "color": "#f0f6fc",
                                "fontWeight": "bold",
                                "border": "1px solid #30363d",
                            },
                            style_cell={
                                "backgroundColor": "#0d1117",
                                "color": "#c9d1d9",
                                "border": "1px solid #30363d",
                                "textAlign": "left",
                                "padding": "8px",
                                "fontSize": "13px",
                                "whiteSpace": "normal",
                            },
                            page_size=10,
                        ),
                    ],
                ),
                html.Div(
                    style={**CARD_STYLE, "flex": "1", "minWidth": "340px"},
                    children=[
                        html.H4("Covariate Drift (Top PSI Features)", style={"marginTop": "0"}),
                        dcc.Graph(id="drift-chart", config={"displayModeBar": False}),
                    ],
                ),
            ],
        ),
    ],
)


@app.callback(
    Output("kpi-row", "children"),
    Output("alerts-table", "data"),
    Output("drift-chart", "figure"),
    Input("refresh", "n_intervals"),
)
def update_dashboard(_):
    scored_len = client.xlen("scored_events")
    alerts_len = client.xlen("fraud_alerts")
    explained_len = client.xlen("explained_alerts")

    drift_raw = client.get("monitoring:latest_drift")
    drift = json.loads(drift_raw) if drift_raw else None
    drift_active = bool(drift and drift.get("drift_detected"))

    kpis = [
        html.Div(style=CARD_STYLE, children=[html.Div("Scored Events"), html.H3(f"{scored_len:,}")]),
        html.Div(style=CARD_STYLE, children=[html.Div("Flagged Alerts"), html.H3(f"{alerts_len:,}")]),
        html.Div(style=CARD_STYLE, children=[html.Div("SHAP Explained"), html.H3(f"{explained_len:,}")]),
        html.Div(
            style={
                **CARD_STYLE,
                "borderColor": "#f85149" if drift_active else "#2ea043",
            },
            children=[
                html.Div("Drift Status"),
                html.H3(
                    "DRIFT DETECTED" if drift_active else "NOMINAL",
                    style={"color": "#f85149" if drift_active else "#3fb950"},
                ),
            ],
        ),
    ]

    entries = client.xrevrange("explained_alerts", count=15)
    table_rows = []
    for _, fields in entries:
        reasons = json.loads(fields["reasons_json"])
        reason_str = " | ".join(f"{r['feature']} ({r['shap']:+.2f})" for r in reasons)
        table_rows.append(
            {
                "card": f"****{fields['cc_num'][-4:]}",
                "amt": f"{float(fields['amt']):.2f}",
                "prob": f"{float(fields['prob']):.4f}",
                "reasons": reason_str,
            }
        )

    top_psi = drift.get("top_psi_features", {}) if drift else {}
    features = list(top_psi.keys())
    scores = list(top_psi.values())
    colors = ["#f85149" if s >= 0.2 else "#58a6ff" for s in scores]

    fig = go.Figure(
        go.Bar(x=scores, y=features, orientation="h", marker_color=colors)
    )
    fig.add_vline(x=0.2, line_dash="dash", line_color="#d29922", annotation_text="PSI 0.2")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#161b22",
        plot_bgcolor="#161b22",
        margin=dict(l=10, r=10, t=20, b=10),
        height=340,
        yaxis=dict(autorange="reversed"),
        xaxis_title="PSI Score",
    )

    return kpis, table_rows, fig


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=False)
