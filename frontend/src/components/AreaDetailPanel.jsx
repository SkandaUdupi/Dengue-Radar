import React from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";

const BAR_COLORS = {
  Low: "#10b981",
  Medium: "#f59e0b",
  High: "#ef4444",
};

export default function AreaDetailPanel({ areaPrediction, historyData, loadingHistory }) {
  if (!areaPrediction) {
    return (
      <div className="card">
        <h3 style={{ marginTop: 0 }}>Area Details</h3>
        <p style={{ color: "var(--muted)", fontSize: "0.88rem" }}>
          Select a planning area on the map or table to inspect its 2-week risk forecast, driving factors, and recent
          weather/case history.
        </p>
      </div>
    );
  }

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "1.05rem" }}>
            {areaPrediction.area_name} ({areaPrediction.area_id})
          </h3>
          <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
            {areaPrediction.region} · {areaPrediction.area_km2} km²
          </div>
        </div>
        <span className={`badge badge-${areaPrediction.predicted_risk}`}>
          Predicted: {areaPrediction.predicted_risk}
        </span>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8, margin: "14px 0" }}>
        <div style={{ background: "var(--surface-2)", padding: "8px 10px", borderRadius: 8 }}>
          <div style={{ fontSize: "0.72rem", color: "var(--muted)" }}>Current Cases</div>
          <div style={{ fontWeight: 700, fontSize: "1.05rem" }}>{areaPrediction.cases ?? "—"}</div>
        </div>
        <div style={{ background: "var(--surface-2)", padding: "8px 10px", borderRadius: 8 }}>
          <div style={{ fontSize: "0.72rem", color: "var(--muted)" }}>Active Clusters</div>
          <div style={{ fontWeight: 700, fontSize: "1.05rem" }}>{areaPrediction.active_clusters ?? "—"}</div>
        </div>
        <div style={{ background: "var(--surface-2)", padding: "8px 10px", borderRadius: 8 }}>
          <div style={{ fontSize: "0.72rem", color: "var(--muted)" }}>Actual (+2w)</div>
          <div style={{ fontWeight: 700, fontSize: "1.05rem" }}>
            {areaPrediction.actual_risk ? `${areaPrediction.actual_risk} (${areaPrediction.cases_next2w})` : "Live / N/A"}
          </div>
        </div>
      </div>

      <div style={{ marginBottom: 14 }}>
        <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: 6 }}>Risk Probabilities</div>
        {["High", "Medium", "Low"].map((lvl) => {
          const pct = Math.round((areaPrediction.probabilities[lvl] || 0) * 100);
          return (
            <div className="prob-bar-row" key={lvl}>
              <div className="prob-bar-header">
                <span>{lvl}</span>
                <span>{pct}%</span>
              </div>
              <div className="prob-track">
                <div className="prob-fill" style={{ width: `${pct}%`, background: BAR_COLORS[lvl] }} />
              </div>
            </div>
          );
        })}
      </div>

      <div style={{ marginBottom: 14 }}>
        <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: 6 }}>Top Driving Factors</div>
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.82rem", color: "#cbd5e1" }}>
          {areaPrediction.top_factors.map((f) => (
            <li key={f.feature} style={{ marginBottom: 4 }}>
              {f.explanation}
            </li>
          ))}
        </ul>
      </div>

      <div>
        <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: 6 }}>
          Recent Cases & Rainfall Trend (16 Weeks)
        </div>
        {loadingHistory ? (
          <div style={{ color: "var(--muted)", fontSize: "0.82rem", padding: 16 }}>Loading trend…</div>
        ) : (
          <div style={{ width: "100%", height: 190 }}>
            <ResponsiveContainer>
              <ComposedChart data={historyData?.history || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="week_start" tick={{ fill: "#94a3b8", fontSize: 10 }} tickFormatter={(v) => v.slice(5)} />
                <YAxis yAxisId="left" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <YAxis yAxisId="right" orientation="right" tick={{ fill: "#38bdf8", fontSize: 10 }} />
                <Tooltip
                  contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 12 }}
                />
                <Bar yAxisId="left" dataKey="cases" name="Cases" fill="#ef4444" radius={[3, 3, 0, 0]} />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="rain_mm_lag1_2"
                  name="Rain lag1-2 (mm)"
                  stroke="#38bdf8"
                  strokeWidth={2}
                  dot={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
}
