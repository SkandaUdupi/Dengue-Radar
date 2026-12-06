const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {
      // keep default
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  getHealth: () => request("/api/health"),
  getAreas: () => request("/api/areas"),
  getWeeks: () => request("/api/weeks"),
  getModels: () => request("/api/models"),
  getDatasetInfo: () => request("/api/datasets/info"),
  getMapPredictions: (weekStart, modelId) => {
    const params = new URLSearchParams();
    if (weekStart) params.set("week_start", weekStart);
    if (modelId) params.set("model_id", modelId);
    const qs = params.toString();
    return request(`/api/predictions/map${qs ? `?${qs}` : ""}`);
  },
  getAreaHistory: (areaId, upToWeek, limit = 16) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (upToWeek) params.set("up_to_week", upToWeek);
    return request(`/api/areas/${encodeURIComponent(areaId)}/history?${params}`);
  },
  predictSingle: (features, modelId) =>
    request("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId || null, features }),
    }),
  setActiveModel: (modelId) =>
    request("/api/models/active", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    }),
  trainModels: (modelIds = null) =>
    request("/api/models/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_ids: modelIds }),
    }),
  uploadDataset: (file, retrain = false) => {
    const form = new FormData();
    form.append("file", file);
    return request(`/api/datasets/upload?retrain=${retrain ? "true" : "false"}`, {
      method: "POST",
      body: form,
    });
  },
};
