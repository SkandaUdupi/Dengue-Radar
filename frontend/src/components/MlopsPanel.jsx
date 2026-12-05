import React, { useState } from "react";
import { api } from "../api";

export default function MlopsPanel({ datasetInfo, models, onRefreshAll }) {
  const [file, setFile] = useState(null);
  const [retrainOnUpload, setRetrainOnUpload] = useState(true);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  async function handleUpload(e) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const res = await api.uploadDataset(file, retrainOnUpload);
      setMessage(
        `Dataset updated (${res.dataset.rows} rows, fingerprint ${res.dataset.fingerprint}). ` +
          (res.retrained ? `All models retrained; active model: ${res.active_model}.` : "Ready for retraining.")
      );
      setFile(null);
      await onRefreshAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleRetrain(modelIds = null) {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      await api.trainModels(modelIds);
      setMessage(
        modelIds ? `Retrained ${modelIds.join(", ")} successfully.` : "Retrained all catalog models successfully."
      );
      await onRefreshAll();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {error && <div className="alert alert-error">{error}</div>}
      {message && <div className="alert alert-ok">{message}</div>}

      <div className="grid-2">
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Active Dataset & Hot-Reload</h3>
          {datasetInfo && (
            <div style={{ fontSize: "0.85rem", marginBottom: 14, color: "#cbd5e1" }}>
              <div>
                <strong>File:</strong> {datasetInfo.path} (SHA: <code>{datasetInfo.fingerprint}</code>)
              </div>
              <div>
                <strong>Coverage:</strong> {datasetInfo.date_min} to {datasetInfo.date_max} ({datasetInfo.weeks} weeks,{" "}
                {datasetInfo.areas} areas, {datasetInfo.rows.toLocaleString()} rows)
              </div>
              <div>
                <strong>Splits:</strong>{" "}
                {Object.entries(datasetInfo.splits || {})
                  .map(([k, v]) => `${k}: ${v}`)
                  .join(" · ")}
              </div>
            </div>
          )}

          <form onSubmit={handleUpload} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <label style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
              Upload updated <code>panel.parquet</code>, <code>area_week.parquet</code>, or <code>.csv</code>:
            </label>
            <input
              type="file"
              accept=".parquet,.pq,.csv"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.84rem" }}>
              <input
                type="checkbox"
                checked={retrainOnUpload}
                onChange={(e) => setRetrainOnUpload(e.target.checked)}
              />
              Automatically retrain all registered models after upload
            </label>
            <div>
              <button type="submit" className="btn btn-primary" disabled={!file || busy}>
                {busy ? "Updating Dataset…" : "Upload & Update Dataset"}
              </button>
            </div>
          </form>
        </div>

        <div className="card">
          <h3 style={{ marginTop: 0 }}>Model Training & Extensibility</h3>
          <p style={{ fontSize: "0.84rem", color: "var(--muted)", marginTop: 0 }}>
            Trigger reproducible TimeSeriesSplit CV + validation/test evaluation on the current dataset. To add a new
            model, register one entry in <code>src/dengueradar/registry.py</code> and click Retrain.
          </p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 14 }}>
            <button className="btn btn-primary" disabled={busy} onClick={() => handleRetrain(null)}>
              {busy ? "Training…" : "Retrain All Models"}
            </button>
            {models.map((m) => (
              <button key={m.model_id} className="btn" disabled={busy} onClick={() => handleRetrain([m.model_id])}>
                Retrain {m.model_id}
              </button>
            ))}
          </div>
          <div style={{ fontSize: "0.82rem", color: "#cbd5e1", background: "var(--surface-2)", padding: 12, borderRadius: 8 }}>
            <strong>MLOps Pipeline Coverage:</strong>
            <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
              <li>(a) Problem Definition: 2-week ahead dengue risk (Low/Medium/High) for 55 Singapore planning areas</li>
              <li>(b) Feature Engineering: Leak-free lags & weather windows (verified by pytest)</li>
              <li>(c) Reproducible Training: TimeSeriesSplit CV + multi-model registry</li>
              <li>(d) Packaging: FastAPI wrapper + Dockerfiles + docker-compose</li>
              <li>(e) Deployment: Kubernetes manifests (Deployment, Service, PVC, ConfigMap, Ingress)</li>
              <li>(f) CI/CD: GitHub Actions (tests, ML quality gates, GHCR image builds)</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
