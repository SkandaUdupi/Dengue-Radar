import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Map, Sliders, BarChart3, Settings2 } from "lucide-react";
import { api } from "./api";
import RiskMap from "./components/RiskMap";
import AreaDetailPanel from "./components/AreaDetailPanel";
import WhatIfPredictor from "./components/WhatIfPredictor";
import ModelComparison from "./components/ModelComparison";
import MlopsPanel from "./components/MlopsPanel";

const TABS = [
  { id: "map", label: "Risk Map", icon: Map },
  // { id: "predict", label: "What-If Predictor", icon: Sliders },
  { id: "models", label: "Model Comparison", icon: BarChart3 },
  { id: "mlops", label: "MLOps & Data Updates", icon: Settings2 },
];

export default function App() {
  const [tab, setTab] = useState("map");
  const [geojson, setGeojson] = useState(null);
  const [weeks, setWeeks] = useState([]);
  const [selectedWeek, setSelectedWeek] = useState("");
  const [modelsResp, setModelsResp] = useState({ active_model: "", models: [] });
  const [selectedModel, setSelectedModel] = useState("");
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [mapData, setMapData] = useState(null);
  const [displayMode, setDisplayMode] = useState("predicted");
  const [selectedAreaId, setSelectedAreaId] = useState("");
  const [areaHistory, setAreaHistory] = useState(null);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [error, setError] = useState("");

  const loadBootstrap = useCallback(async () => {
    setError("");
    try {
      const [geo, wks, mods, ds] = await Promise.all([
        api.getAreas(),
        api.getWeeks(),
        api.getModels(),
        api.getDatasetInfo(),
      ]);
      setGeojson(geo);
      setWeeks(wks);
      setModelsResp(mods);
      setDatasetInfo(ds);
      setSelectedWeek((prev) => prev || wks[0]?.week_start || "");
      setSelectedModel((prev) => prev || mods.active_model || mods.models[0]?.model_id || "");
    } catch (err) {
      setError(`Could not reach DengueRadar API: ${err.message}`);
    }
  }, []);

  useEffect(() => {
    loadBootstrap();
  }, [loadBootstrap]);

  useEffect(() => {
    if (!selectedWeek || !selectedModel) return;
    let cancelled = false;
    api
      .getMapPredictions(selectedWeek, selectedModel)
      .then((res) => {
        if (cancelled) return;
        setMapData(res);
        setSelectedAreaId((prev) => prev || res.areas[0]?.area_id || "");
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedWeek, selectedModel]);

  useEffect(() => {
    if (!selectedAreaId) return;
    let cancelled = false;
    setLoadingHistory(true);
    api
      .getAreaHistory(selectedAreaId, selectedWeek, 16)
      .then((res) => {
        if (!cancelled) setAreaHistory(res);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLoadingHistory(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedAreaId, selectedWeek]);

  const predictionsByArea = useMemo(() => {
    const out = {};
    for (const a of mapData?.areas || []) {
      out[a.area_id] = a;
    }
    return out;
  }, [mapData]);

  const selectedAreaPrediction = predictionsByArea[selectedAreaId] || null;

  async function handleActivateModel(modelId) {
    try {
      await api.setActiveModel(modelId);
      setSelectedModel(modelId);
      await loadBootstrap();
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <h1>DengueRadar</h1>
            <span>Singapore 2-Week Dengue Risk Forecast & MLOps Platform</span>
          </div>
        </div>
        <nav className="nav-tabs">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-tab ${tab === id ? "active" : ""}`}
              onClick={() => setTab(id)}
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </nav>
      </header>

      <main className="main-content">
        {error && <div className="alert alert-error">{error}</div>}

        {tab === "map" && (
          <>
            <div className="controls-bar">
              <div className="control-group">
                <label>Week</label>
                <select value={selectedWeek} onChange={(e) => setSelectedWeek(e.target.value)}>
                  {weeks.map((w) => (
                    <option key={w.week_start} value={w.week_start}>
                      {w.week_start} ({w.split})
                    </option>
                  ))}
                </select>
              </div>
              <div className="control-group">
                <label>Model</label>
                <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
                  {modelsResp.models.map((m) => (
                    <option key={m.model_id} value={m.model_id}>
                      {m.display_name}
                      {m.model_id === modelsResp.active_model ? " ★" : ""}
                    </option>
                  ))}
                </select>
              </div>
              <div className="control-group">
                <label>Layer</label>
                <select value={displayMode} onChange={(e) => setDisplayMode(e.target.value)}>
                  <option value="predicted">Predicted Risk (+2w)</option>
                  <option value="actual">Actual Risk (+2w)</option>
                </select>
              </div>
            </div>

            {mapData && (
              <div className="kpi-row">
                <div className="card kpi-card">
                  <div className="kpi-label">High Risk Areas</div>
                  <div className="kpi-value" style={{ color: "var(--high)" }}>
                    {mapData.summary.High}
                  </div>
                </div>
                <div className="card kpi-card">
                  <div className="kpi-label">Medium Risk Areas</div>
                  <div className="kpi-value" style={{ color: "var(--med)" }}>
                    {mapData.summary.Medium}
                  </div>
                </div>
                <div className="card kpi-card">
                  <div className="kpi-label">Low Risk Areas</div>
                  <div className="kpi-value" style={{ color: "var(--low)" }}>
                    {mapData.summary.Low}
                  </div>
                </div>
                <div className="card kpi-card">
                  <div className="kpi-label">Active Model</div>
                  <div className="kpi-value" style={{ fontSize: "1.05rem", paddingTop: 6 }}>
                    {mapData.model_name}
                  </div>
                </div>
              </div>
            )}

            <div className="map-layout">
              <RiskMap
                geojson={geojson}
                predictionsByArea={predictionsByArea}
                selectedAreaId={selectedAreaId}
                onSelectArea={setSelectedAreaId}
                displayMode={displayMode}
              />
              <AreaDetailPanel
                areaPrediction={selectedAreaPrediction}
                historyData={areaHistory}
                loadingHistory={loadingHistory}
              />
            </div>

            {mapData && (
              <div className="card" style={{ marginTop: 16 }}>
                <h3 style={{ marginTop: 0 }}>Planning Area Risk Rankings ({mapData.week_start})</h3>
                <div className="table-wrap" style={{ maxHeight: 340, overflowY: "auto" }}>
                  <table>
                    <thead>
                      <tr>
                        <th>Planning Area</th>
                        <th>Region</th>
                        <th>Current Cases</th>
                        <th>Predicted (+2w)</th>
                        <th>P(High)</th>
                        <th>Actual (+2w)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {mapData.areas.map((a) => (
                        <tr
                          key={a.area_id}
                          onClick={() => setSelectedAreaId(a.area_id)}
                          style={{
                            cursor: "pointer",
                            background: a.area_id === selectedAreaId ? "rgba(56, 189, 248, 0.1)" : undefined,
                          }}
                        >
                          <td>
                            <strong>{a.area_name}</strong> ({a.area_id})
                          </td>
                          <td>{a.region}</td>
                          <td>{a.cases ?? "—"}</td>
                          <td>
                            <span className={`badge badge-${a.predicted_risk}`}>{a.predicted_risk}</span>
                          </td>
                          <td>{Math.round(a.probabilities.High * 100)}%</td>
                          <td>{a.actual_risk ? `${a.actual_risk} (${a.cases_next2w})` : "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        )}

        {tab === "predict" && (
          <WhatIfPredictor
            models={modelsResp.models}
            selectedModelId={selectedModel}
            areasList={mapData?.areas || []}
            selectedWeek={selectedWeek}
          />
        )}

        {tab === "models" && (
          <ModelComparison
            models={modelsResp.models}
            activeModelId={modelsResp.active_model}
            onActivateModel={handleActivateModel}
          />
        )}

        {tab === "mlops" && (
          <MlopsPanel
            datasetInfo={datasetInfo}
            models={modelsResp.models}
            onRefreshAll={loadBootstrap}
          />
        )}

        <div className="disclaimer">
          DengueRadar risk levels are ML model estimates for 2-week forecasting and are not official NEA warnings.
        </div>
      </main>
    </div>
  );
}
