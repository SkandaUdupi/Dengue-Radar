import cors from "cors";
import express from "express";
import morgan from "morgan";
import multer from "multer";

const ML_SERVICE_URL = (process.env.ML_SERVICE_URL || "http://localhost:8000").replace(/\/$/, "");
const PORT = Number(process.env.PORT || 5050);
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 50 * 1024 * 1024 },
});

export function createApp(mlServiceUrl = ML_SERVICE_URL) {
  const app = express();
  app.use(cors());
  if (process.env.NODE_ENV !== "test") {
    app.use(morgan("dev"));
  }
  app.use(express.json({ limit: "5mb" }));

  async function forwardJson(req, res, targetPath, method = "GET", body = undefined) {
    try {
      const query = req.url.includes("?") ? req.url.slice(req.url.indexOf("?")) : "";
      const url = `${mlServiceUrl}${targetPath}${query}`;
      const options = {
        method,
        headers: { "Content-Type": "application/json" },
      };
      if (body !== undefined) {
        options.body = JSON.stringify(body);
      }
      const upstream = await fetch(url, options);
      const text = await upstream.text();
      res.status(upstream.status);
      try {
        return res.json(JSON.parse(text));
      } catch {
        return res.send(text);
      }
    } catch (err) {
      return res.status(502).json({
        detail: `ML service unreachable at ${mlServiceUrl}: ${err.message}`,
      });
    }
  }

  app.get("/api/health", async (_req, res) => {
    try {
      const upstream = await fetch(`${mlServiceUrl}/api/health`);
      const mlHealth = await upstream.json();
      return res.status(upstream.status).json({
        gateway: "express",
        ml_service_url: mlServiceUrl,
        ...mlHealth,
      });
    } catch (err) {
      return res.status(503).json({
        status: "degraded",
        gateway: "express",
        ml_service_url: mlServiceUrl,
        detail: err.message,
      });
    }
  });

  app.get("/api/areas", (req, res) => forwardJson(req, res, "/api/areas"));
  app.get("/api/weeks", (req, res) => forwardJson(req, res, "/api/weeks"));
  app.get("/api/datasets/info", (req, res) => forwardJson(req, res, "/api/datasets/info"));
  app.get("/api/models", (req, res) => forwardJson(req, res, "/api/models"));
  app.get("/api/predictions/map", (req, res) => forwardJson(req, res, "/api/predictions/map"));
  app.get("/api/areas/:areaId/history", (req, res) =>
    forwardJson(req, res, `/api/areas/${encodeURIComponent(req.params.areaId)}/history`)
  );

  app.post("/api/predict", (req, res) => forwardJson(req, res, "/api/predict", "POST", req.body));
  app.post("/api/models/active", (req, res) => forwardJson(req, res, "/api/models/active", "POST", req.body));
  app.post("/api/models/train", (req, res) => forwardJson(req, res, "/api/models/train", "POST", req.body));

  app.post("/api/datasets/upload", upload.single("file"), async (req, res) => {
    if (!req.file) {
      return res.status(400).json({ detail: "No dataset file uploaded." });
    }
    try {
      const retrain = req.query.retrain === "true" ? "true" : "false";
      const form = new FormData();
      const blob = new Blob([req.file.buffer], { type: req.file.mimetype || "application/octet-stream" });
      form.append("file", blob, req.file.originalname);

      const upstream = await fetch(`${mlServiceUrl}/api/datasets/upload?retrain=${retrain}`, {
        method: "POST",
        body: form,
      });
      const data = await upstream.json();
      return res.status(upstream.status).json(data);
    } catch (err) {
      return res.status(502).json({ detail: `Dataset upload forward failed: ${err.message}` });
    }
  });

  return app;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const app = createApp();
  app.listen(PORT, () => {
    console.log(`DengueRadar Express server listening on http://localhost:${PORT} -> ML service ${ML_SERVICE_URL}`);
  });
}
