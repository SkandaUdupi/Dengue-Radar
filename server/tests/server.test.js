import assert from "node:assert/strict";
import http from "node:http";
import test from "node:test";
import { createApp } from "../src/index.js";

test("Express gateway proxies /api/health to ML service", async () => {
  const mockMl = http.createServer((req, res) => {
    if (req.url === "/api/health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: "ok", active_model: "random_forest" }));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => mockMl.listen(0, resolve));
  const mlPort = mockMl.address().port;

  const app = createApp(`http://localhost:${mlPort}`);
  const gw = app.listen(0);
  const gwPort = gw.address().port;

  try {
    const res = await fetch(`http://localhost:${gwPort}/api/health`);
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.gateway, "express");
    assert.equal(body.active_model, "random_forest");
  } finally {
    gw.close();
    mockMl.close();
  }
});
