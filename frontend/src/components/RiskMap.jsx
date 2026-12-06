import React, { useEffect, useRef } from "react";
import L from "leaflet";

const RISK_COLORS = {
  Low: "#10b981",
  Medium: "#f59e0b",
  High: "#ef4444",
  Unknown: "#334155",
};

export default function RiskMap({
  geojson,
  predictionsByArea,
  selectedAreaId,
  onSelectArea,
  displayMode = "predicted",
}) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);
  const layerRef = useRef(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      center: [1.3521, 103.8198],
      zoom: 11,
      minZoom: 10,
      maxZoom: 15,
    });
    L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
    }).addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !geojson) return;

    if (layerRef.current) {
      map.removeLayer(layerRef.current);
      layerRef.current = null;
    }

    const layer = L.geoJSON(geojson, {
      style: (feature) => {
        const areaId = feature.properties.area_id;
        const pred = predictionsByArea[areaId];
        const risk =
          displayMode === "actual"
            ? pred?.actual_risk || "Unknown"
            : pred?.predicted_risk || "Unknown";
        const isSelected = areaId === selectedAreaId;
        return {
          fillColor: RISK_COLORS[risk] || RISK_COLORS.Unknown,
          weight: isSelected ? 3 : 1,
          opacity: 1,
          color: isSelected ? "#38bdf8" : "#0f172a",
          fillOpacity: isSelected ? 0.85 : 0.65,
        };
      },
      onEachFeature: (feature, leafletLayer) => {
        const areaId = feature.properties.area_id;
        const name = feature.properties.area_name || areaId;
        const pred = predictionsByArea[areaId];
        const riskLabel =
          displayMode === "actual"
            ? pred?.actual_risk || "N/A"
            : pred?.predicted_risk || "N/A";
        const highPct = pred ? `${Math.round(pred.probabilities.High * 100)}%` : "—";
        const cases = pred?.cases ?? "—";

        leafletLayer.bindTooltip(
          `<strong>${name} (${areaId})</strong><br/>` +
            `${displayMode === "actual" ? "Actual" : "Predicted"} Risk: <b>${riskLabel}</b><br/>` +
            `High Risk Prob: ${highPct} · Current Cases: ${cases}`,
          { sticky: true }
        );

        leafletLayer.on({
          click: () => onSelectArea(areaId),
          mouseover: (e) => {
            e.target.setStyle({ weight: 2.5, color: "#f8fafc" });
          },
          mouseout: (e) => {
            layer.resetStyle(e.target);
          },
        });
      },
    }).addTo(map);

    layerRef.current = layer;
  }, [geojson, predictionsByArea, selectedAreaId, displayMode, onSelectArea]);

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
        <div>
          <strong style={{ fontSize: "0.95rem" }}>Singapore Planning Areas — 2-Week Risk Map</strong>
          <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
            Click any planning area to inspect probabilities, top factors, and 16-week trends.
          </div>
        </div>
        <div style={{ display: "flex", gap: 10, fontSize: "0.78rem" }}>
          {["Low", "Medium", "High"].map((lvl) => (
            <span key={lvl} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <span
                style={{
                  width: 10,
                  height: 10,
                  borderRadius: 3,
                  background: RISK_COLORS[lvl],
                  display: "inline-block",
                }}
              />
              {lvl}
            </span>
          ))}
        </div>
      </div>
      <div ref={containerRef} className="map-container" />
    </div>
  );
}
