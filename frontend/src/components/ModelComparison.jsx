import React, { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
} from "recharts";

const CLASS_NAMES = ["Low", "Medium", "High"];

export default function ModelComparison({ models, activeModelId, onActivateModel }) {
  const [inspectId, setInspectId] = useState(activeModelId || models[0]?.model_id || "");

  useEffect(() => {
    if (activeModelId) {
      setInspectId(activeModelId);
    }
  }, [activeModelId]);

  const inspected = models.find((m) => m.model_id === inspectId) || models[0];

  const chartData = models.map((m) => ({
    name: m.display_name.replace(" (Balanced)", ""),
    "Macro-F1": m.test?.macro_f1 ?? 0,
    "High Recall": m.test?.high_recall ?? 0,
    Accuracy: m.test?.accuracy ?? 0,
  }));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div className="card">
        <h3 style={{ marginTop: 0 }}>Registered Models — Test Set Evaluation (2020)</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Family</th>
                <th>CV Macro-F1</th>
                <th>Val Macro-F1</th>
                <th>Test Macro-F1</th>
                <th>Test High Recall</th>
                <th>Test Accuracy</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const isActive = m.model_id === activeModelId;
                return (
                  <tr key={m.model_id} onClick={() => setInspectId(m.model_id)} style={{ cursor: "pointer" }}>
                    <td>
                      <strong>{m.display_name}</strong>{" "}
                      {isActive && <span className="badge badge-Low">Active</span>}
                    </td>
                    <td>{m.family}</td>
                    <td>{m.cv_macro_f1_mean ?? "—"}</td>
                    <td>{m.validation?.macro_f1 ?? "—"}</td>
                    <td>
                      <strong>{m.test?.macro_f1 ?? "—"}</strong>
                    </td>
                    <td>
                      <strong>{m.test?.high_recall ?? "—"}</strong>
                    </td>
                    <td>{m.test?.accuracy ?? "—"}</td>
                    <td>
                      <button
                        className={`btn ${isActive ? "" : "btn-primary"}`}
                        disabled={isActive}
                        onClick={(e) => {
                          e.stopPropagation();
                          onActivateModel(m.model_id);
                        }}
                      >
                        {isActive ? "Active" : "Set Active"}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Test Metrics Comparison</h3>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155" }} />
                <Legend />
                <Bar dataKey="Macro-F1" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="High Recall" fill="#ef4444" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Accuracy" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {inspected && (
          <div className="card">
            <h3 style={{ marginTop: 0 }}>Confusion Matrix — {inspected.display_name}</h3>
            <p style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: 0 }}>{inspected.description}</p>
            {inspected.test?.confusion_matrix ? (
              <table>
                <thead>
                  <tr>
                    <th>Actual \ Pred</th>
                    {CLASS_NAMES.map((c) => (
                      <th key={c}>{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {inspected.test.confusion_matrix.map((row, idx) => (
                    <tr key={CLASS_NAMES[idx]}>
                      <td>
                        <strong>{CLASS_NAMES[idx]}</strong>
                      </td>
                      {row.map((val, cIdx) => (
                        <td
                          key={cIdx}
                          style={{
                            fontWeight: idx === cIdx ? 700 : 400,
                            background: idx === cIdx ? "rgba(16, 185, 129, 0.14)" : "transparent",
                          }}
                        >
                          {val}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div style={{ color: "var(--muted)" }}>No confusion matrix available.</div>
            )}

            {inspected.feature_importances?.length > 0 && (
              <div style={{ marginTop: 16 }}>
                <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: 8 }}>Top 6 Features</div>
                {inspected.feature_importances.slice(0, 6).map((fi) => (
                  <div className="prob-bar-row" key={fi.feature}>
                    <div className="prob-bar-header">
                      <span>{fi.feature}</span>
                      <span>{(fi.importance * 100).toFixed(1)}%</span>
                    </div>
                    <div className="prob-track">
                      <div
                        className="prob-fill"
                        style={{ width: `${Math.min(100, fi.importance * 280)}%`, background: "#38bdf8" }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
