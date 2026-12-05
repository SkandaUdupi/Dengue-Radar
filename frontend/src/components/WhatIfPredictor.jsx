import React, { useEffect, useState } from "react";
import { api } from "../api";

const DEFAULT_FEATURES = {
  cases: 4,
  cases_lag1: 3,
  cases_lag2: 2,
  cases_lag4: 1,
  cases_trend_2w: 2,
  active_clusters: 1,
  largest_cluster_cases: 4,
  neighbour_cases: 12,
  island_cases: 180,
  rain_mm_lag1_2: 45,
  rain_mm_lag3_4: 55,
  rain_mm_lag5_8: 50,
  rain_days_lag1_2: 3,
  rain_days_lag3_4: 4,
  rain_days_lag5_8: 3.5,
  temp_mean_lag1_2: 28.2,
  temp_mean_lag3_4: 28.0,
  temp_mean_lag5_8: 27.8,
  week_sin: 0.5,
  week_cos: 0.86,
  area_km2: 12.0,
};

export default function WhatIfPredictor({ models, selectedModelId, areasList, selectedWeek }) {
  const [modelId, setModelId] = useState(selectedModelId || "");
  const [features, setFeatures] = useState(DEFAULT_FEATURES);
  const [prefillArea, setPrefillArea] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (selectedModelId) setModelId(selectedModelId);
  }, [selectedModelId]);

  async function handlePrefill(areaId) {
    setPrefillArea(areaId);
    if (!areaId) return;
    try {
      const data = await api.getAreaHistory(areaId, selectedWeek, 4);
      if (data.latest_features) {
        setFeatures((prev) => ({ ...prev, ...data.latest_features }));
      }
    } catch (err) {
      setError(err.message);
    }
  }

  async function handlePredict(e) {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const res = await api.predictSingle(features, modelId || null);
      setResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid-2" style={{ gridTemplateColumns: "1.6fr 1fr" }}>
      <form className="card" onSubmit={handlePredict}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 14 }}>
          <div>
            <h3 style={{ margin: 0 }}>What-If Scenario Predictor</h3>
            <div style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
              Pre-fill from any planning area or adjust dengue & weather features to test any model live.
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <select value={prefillArea} onChange={(e) => handlePrefill(e.target.value)}>
              <option value="">Pre-fill from area…</option>
              {areasList.map((a) => (
                <option key={a.area_id} value={a.area_id}>
                  {a.area_name} ({a.area_id})
                </option>
              ))}
            </select>
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.display_name}
                </option>
              ))}
            </select>
          </div>
        </div>

        {error && <div className="alert alert-error">{error}</div>}

        <div className="form-grid">
          {Object.keys(DEFAULT_FEATURES).map((key) => (
            <div className="field" key={key}>
              <label>{key}</label>
              <input
                type="number"
                step="any"
                value={features[key] ?? ""}
                onChange={(e) =>
                  setFeatures((prev) => ({
                    ...prev,
                    [key]: e.target.value === "" ? null : Number(e.target.value),
                  }))
                }
              />
            </div>
          ))}
        </div>

        <div style={{ marginTop: 16 }}>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Running Inference…" : "Run 2-Week Risk Prediction"}
          </button>
        </div>
      </form>

      <div className="card">
        <h3 style={{ marginTop: 0 }}>Prediction Output</h3>
        {!result ? (
          <p style={{ color: "var(--muted)", fontSize: "0.88rem" }}>
            Submit feature values to view predicted 2-week risk, class probabilities, and top contributing factors.
          </p>
        ) : (
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
              <div>
                <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Model</div>
                <strong>{result.model_name}</strong>
              </div>
              <span className={`badge badge-${result.predicted_risk}`} style={{ fontSize: "0.9rem", padding: "5px 12px" }}>
                {result.predicted_risk} Risk
              </span>
            </div>

            {["High", "Medium", "Low"].map((lvl) => {
              const pct = Math.round((result.probabilities[lvl] || 0) * 100);
              const color = lvl === "High" ? "#ef4444" : lvl === "Medium" ? "#f59e0b" : "#10b981";
              return (
                <div className="prob-bar-row" key={lvl}>
                  <div className="prob-bar-header">
                    <span>{lvl}</span>
                    <span>{pct}%</span>
                  </div>
                  <div className="prob-track">
                    <div className="prob-fill" style={{ width: `${pct}%`, background: color }} />
                  </div>
                </div>
              );
            })}

            <div style={{ marginTop: 16 }}>
              <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: 6 }}>Top Factors</div>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.84rem", color: "#cbd5e1" }}>
                {result.top_factors.map((f) => (
                  <li key={f.feature} style={{ marginBottom: 4 }}>
                    {f.explanation}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
