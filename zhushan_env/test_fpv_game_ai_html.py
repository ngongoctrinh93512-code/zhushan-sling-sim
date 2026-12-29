#!/usr/bin/env python3
"""
Automated verification tests for zhushan_env/static/fpv_game_ai.html.
Runs locally on Python 3 + Node.js without external network or GPU dependencies:
  1) Parses inline JavaScript blocks and validates zero syntax errors via `node --check`.
  2) Verifies zero external CDN URLs, PATH_PREFIX path adaptation, and contract endpoints/fields.
  3) Extracts pure JS helpers (`AI_PAD_PURE_HELPERS_START..END`) and runs Node unit tests:
     - 50 random points round-trip `worldToMapPx` <-> `mapPxToWorld` error < 1e-6
     - Exact 4-corner bounds-to-texture mapping matching fpv_game.html Three.js PlaneGeometry UV
     - Heatmap `j*nx+i` indexing and top-down canvas row/col consistency across all 64x64 cells
     - Score color ramp, candidate sorting, PATH_PREFIX normalization, and API/WS payload builders
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

HTML_PATH = Path(__file__).resolve().parent / "static" / "fpv_game_ai.html"


class _ScriptExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_script = False
        self._cur_is_js = False
        self._cur_buf: list[str] = []
        self.inline_js_blocks: list[str] = []
        self.external_srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        src = attr_map.get("src", "").strip()
        if src:
            self.external_srcs.append(src)
            return
        stype = attr_map.get("type", "").strip().lower()
        is_js = stype in ("", "text/javascript", "application/javascript", "module")
        self._in_script = True
        self._cur_is_js = is_js
        self._cur_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_script and self._cur_is_js:
            self._cur_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            if self._cur_is_js:
                code = "".join(self._cur_buf).strip()
                if code:
                    self.inline_js_blocks.append(code)
            self._in_script = False
            self._cur_is_js = False
            self._cur_buf = []


def _extract_pure_helpers(html_text: str) -> str:
    m = re.search(
        r"/\*\s*AI_PAD_PURE_HELPERS_START\s*\*/(.*?)/\*\s*AI_PAD_PURE_HELPERS_END\s*\*/",
        html_text,
        flags=re.DOTALL,
    )
    if not m:
        raise AssertionError("Missing AI_PAD_PURE_HELPERS_START..END markers in fpv_game_ai.html")
    return m.group(1)


class TestFpvGameAiHtml(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert HTML_PATH.exists(), f"Missing file: {HTML_PATH}"
        cls.html_text = HTML_PATH.read_text(encoding="utf-8")
        cls.parser = _ScriptExtractor()
        cls.parser.feed(cls.html_text)

    def test_inline_js_node_syntax_check(self) -> None:
        """All inline JS script blocks concatenated must pass `node --check` with zero syntax errors."""
        self.assertGreaterEqual(len(self.parser.inline_js_blocks), 2, "Expected helper + main inline scripts")
        combined_js = "\n;\n".join(self.parser.inline_js_blocks) + "\n"
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(combined_js)
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                ["node", "--check", tmp_path],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"node --check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def test_zero_external_cdn_and_local_three(self) -> None:
        """Must not reference any external CDN URLs; three.min.js must load via PATH_PREFIX."""
        forbidden_patterns = [
            r"https?://cdn\.",
            r"unpkg\.com",
            r"jsdelivr\.net",
            r"cdnjs\.cloudflare\.com",
            r"fonts\.googleapis\.com",
            r"fonts\.gstatic\.com",
            r"ajax\.googleapis\.com",
        ]
        for pat in forbidden_patterns:
            self.assertIsNone(
                re.search(pat, self.html_text, flags=re.IGNORECASE),
                f"Found forbidden external CDN pattern: {pat}",
            )
        # Ensure no static unprefixed <script src="/static/three.min.js"> tag
        for src in self.parser.external_srcs:
            self.assertNotIn("http://", src.lower())
            self.assertNotIn("https://", src.lower())
            self.assertNotEqual(src, "/static/three.min.js", "three.min.js must be injected using PATH_PREFIX")
        self.assertIn('/static/three.min.js', self.html_text)
        self.assertIn("loadThreeScript", self.html_text)

    def test_contract_endpoints_fields_and_path_prefix(self) -> None:
        """HTML must contain all contract endpoints, payload fields, PATH_PREFIX handling, and classic controls."""
        required_tokens = [
            "PATH_PREFIX",
            "apiUrl(",
            "computePathPrefix",
            "/api/sites",
            "/api/assets/bamboo_meshes.json",
            "/api/ai/recommend_pads",
            "/api/ai/prepare_scene",
            "/ws/sim",
            "pad_a_xy",
            "pad_b_xy",
            "scene3d",
            "texture_url",
            "subscores",
            "reason_zh",
            "warnings",
            "compute_ms",
            "pad_a_slope_ok",
            "pad_clearance_ok",
            "in_bounds",
            "heatmap",
            "URLSearchParams",
            "toggle_hook",
            "jettison",
            "reset_sortie",
            "manual_input",
            "anti_swing",
            "pause",
            "resume",
            "worldToMapPx",
            "mapPxToWorld",
        ]
        for tok in required_tokens:
            self.assertIn(tok, self.html_text, f"Missing required contract token: {tok}")

        # Ensure no unprefixed fetch("/api/...") or WebSocket(.../ws/sim) without PATH_PREFIX
        self.assertIsNone(
            re.search(r"""fetch\(\s*["'`]/api/""", self.html_text),
            "Found hardcoded fetch('/api/...') not using apiUrl()",
        )
        self.assertIsNone(
            re.search(r"""TextureLoader\(\)\.load\(\s*["'`]/api/""", self.html_text),
            "Found hardcoded TextureLoader().load('/api/...') not using apiUrl()",
        )

    def test_pure_helpers_in_node(self) -> None:
        """Run comprehensive Node.js unit tests against the extracted pure JS helpers."""
        helper_src = _extract_pure_helpers(self.html_text)

        node_test_script = helper_src + r"""
const assert = require("assert");

// 1) PATH_PREFIX & buildApiUrl tests
assert.strictEqual(computePathPrefix("/ai"), "");
assert.strictEqual(computePathPrefix("/ai/"), "");
assert.strictEqual(computePathPrefix("/ai-pads"), "");
assert.strictEqual(computePathPrefix("/ai-pads/"), "");
assert.strictEqual(computePathPrefix("/zhushan/ai"), "/zhushan");
assert.strictEqual(computePathPrefix("/zhushan/ai/"), "/zhushan");
assert.strictEqual(computePathPrefix("/zhushan/ai-pads"), "/zhushan");
assert.strictEqual(computePathPrefix("/proxy/v2/ai-pads/"), "/proxy/v2");

assert.strictEqual(buildApiUrl("", "/api/sites"), "/api/sites");
assert.strictEqual(buildApiUrl("/zhushan", "/api/sites"), "/zhushan/api/sites");
assert.strictEqual(buildApiUrl("/zhushan", "/zhushan/api/site/A/texture.jpg"), "/zhushan/api/site/A/texture.jpg");
assert.strictEqual(buildApiUrl("/zhushan/", "api/ai/recommend_pads"), "/zhushan/api/ai/recommend_pads");

// 2) Bounds 4-corner mapping (must match fpv_game.html PlaneGeometry UV & drawMiniMap):
//    North (y_max) -> top (py=0), South (y_min) -> bottom (py=imgH)
//    West  (x_min) -> left (px=0), East (x_max) -> right  (px=imgW)
const bounds = { x_min: -220.0, x_max: 410.0, y_min: -220.0, y_max: 220.0 };
const imgW = 1260, imgH = 880;

const corners = [
  { name: "NW (x_min, y_max) -> top-left",     w: [bounds.x_min, bounds.y_max], p: [0, 0] },
  { name: "NE (x_max, y_max) -> top-right",    w: [bounds.x_max, bounds.y_max], p: [imgW, 0] },
  { name: "SW (x_min, y_min) -> bottom-left",  w: [bounds.x_min, bounds.y_min], p: [0, imgH] },
  { name: "SE (x_max, y_min) -> bottom-right", w: [bounds.x_max, bounds.y_min], p: [imgW, imgH] },
];
for (const c of corners) {
  const [px, py] = worldToMapPx(c.w[0], c.w[1], bounds, imgW, imgH);
  assert.ok(Math.abs(px - c.p[0]) < 1e-9, `${c.name} px mismatch: ${px} vs ${c.p[0]}`);
  assert.ok(Math.abs(py - c.p[1]) < 1e-9, `${c.name} py mismatch: ${py} vs ${c.p[1]}`);
  const [wx, wy] = mapPxToWorld(c.p[0], c.p[1], bounds, imgW, imgH);
  assert.ok(Math.abs(wx - c.w[0]) < 1e-9, `${c.name} inverse wx mismatch: ${wx} vs ${c.w[0]}`);
  assert.ok(Math.abs(wy - c.w[1]) < 1e-9, `${c.name} inverse wy mismatch: ${wy} vs ${c.w[1]}`);
}

// 3) 50 deterministic random points roundtrip worldToMapPx -> mapPxToWorld error < 1e-6
let seed = 20261226;
function nextRand() {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
}
let maxErr = 0;
for (let k = 0; k < 50; k++) {
  const x = bounds.x_min + nextRand() * (bounds.x_max - bounds.x_min);
  const y = bounds.y_min + nextRand() * (bounds.y_max - bounds.y_min);
  const [px, py] = worldToMapPx(x, y, bounds, imgW, imgH);
  assert.ok(px >= -1e-9 && px <= imgW + 1e-9, `px out of range: ${px}`);
  assert.ok(py >= -1e-9 && py <= imgH + 1e-9, `py out of range: ${py}`);
  const [rx, ry] = mapPxToWorld(px, py, bounds, imgW, imgH);
  const err = Math.hypot(rx - x, ry - y);
  if (err > maxErr) maxErr = err;
  assert.ok(err < 1e-6, `Roundtrip error ${err} >= 1e-6 at point ${k}`);
}

// 4) Heatmap indexing contract: values[j*nx + i] where y increases with j (South->North),
//    while top-down canvas row 0 is North (y_max) and row ny-1 is South (y_min).
const nx = 64, ny = 64;
const hm = { nx, ny, x_min: bounds.x_min, x_max: bounds.x_max, y_min: bounds.y_min, y_max: bounds.y_max };
for (let j = 0; j < ny; j++) {
  for (let i = 0; i < nx; i++) {
    const idx = heatmapIndex(i, j, nx);
    assert.strictEqual(idx, j * nx + i);
    const rc = heatmapIndexToCanvasRowCol(idx, nx, ny);
    assert.strictEqual(rc.i, i);
    assert.strictEqual(rc.j, j);
    assert.strictEqual(rc.col, i);
    assert.strictEqual(rc.row, (ny - 1) - j);
    // Verify cell world center maps directly to offscreen pixel center (col + 0.5, row + 0.5)
    const [wx, wy] = heatmapCellToWorld(i, j, hm);
    const [px, py] = worldToMapPx(wx, wy, hm, nx, ny);
    assert.ok(Math.abs(px - (rc.col + 0.5)) < 1e-9, `Heatmap px mismatch at (${i},${j})`);
    assert.ok(Math.abs(py - (rc.row + 0.5)) < 1e-9, `Heatmap py mismatch at (${i},${j})`);
  }
}

// 5) Score color ramp & transparent invalid values (-1)
assert.deepStrictEqual(scoreToColorRgba(-1, 115), [0, 0, 0, 0]);
assert.deepStrictEqual(scoreToColorRgba(NaN, 115), [0, 0, 0, 0]);
const c0 = scoreToColorRgba(0, 120);
const c40 = scoreToColorRgba(40, 120);
const c72 = scoreToColorRgba(72, 120);
const c100 = scoreToColorRgba(100, 120);
assert.strictEqual(c0[3], 120);
assert.ok(c0[2] > c0[0], "score 0 should be blue-dominant");
assert.ok(c40[1] > c40[0] && c40[1] > c40[2], "score 40 should be green-dominant");
assert.ok(c72[0] > 200 && c72[1] > 150, "score 72 should be yellow");
assert.ok(c100[0] > 200 && c100[1] < 100, "score 100 should be red");

// 6) Candidate sorting, badge classes, and payload builders
const sorted = sortCandidates([
  { rank: 3, score: 78 },
  { rank: 1, score: 91 },
  { rank: 2, score: 84 },
]);
assert.deepStrictEqual(sorted.map(c => c.rank), [1, 2, 3]);
assert.strictEqual(scoreToBadgeClass(88), "excellent");
assert.strictEqual(scoreToBadgeClass(75), "good");
assert.strictEqual(scoreToBadgeClass(60), "fair");
assert.strictEqual(scoreToBadgeClass(42), "poor");

const recAutoDefault = buildRecommendPayload({
  site_id: "A0009_S0026", mode: "auto", customPinA: [1, 2], customPinB: null,
  max_slope_deg: 18, min_dist_m: 80, payload_kg: 85, prefer: "balanced", top_k: 5,
});
assert.strictEqual(recAutoDefault.pad_a_xy, null);
assert.strictEqual(recAutoDefault.pad_b_xy, null);

const recFixB = buildRecommendPayload({
  site_id: "A0009_S0026", mode: "fix_b", customPinA: [1, 2], customPinB: [150, 20],
  max_slope_deg: 15, min_dist_m: 100, payload_kg: 72, prefer: "flat", top_k: 5,
});
assert.strictEqual(recFixB.pad_a_xy, null);
assert.deepStrictEqual(recFixB.pad_b_xy, [150, 20]);

const recFixA = buildRecommendPayload({
  site_id: "A0009_S0026", mode: "fix_a", customPinA: null, customPinB: [150, 20],
  max_slope_deg: 18, min_dist_m: 80, payload_kg: 85, prefer: "signal", top_k: 5,
});
assert.strictEqual(recFixA.pad_a_xy, null);
assert.strictEqual(recFixA.pad_b_xy, null);

const wsCustom = buildWsStartPayload({
  site_id: "A0009_S0026", airframe: "T100S", control_mode: "manual",
  wind_ms: 3.5, payload_kg: 85, anti_swing: true,
  pad_a_xy: [10.5, -5.2], pad_b_xy: [185.0, 12.3],
});
assert.strictEqual(wsCustom.cmd, "start");
assert.deepStrictEqual(wsCustom.pad_a_xy, [10.5, -5.2]);
assert.deepStrictEqual(wsCustom.pad_b_xy, [185.0, 12.3]);

const wsDefault = buildWsStartPayload({
  site_id: "A0009_S0026", airframe: "T100S", control_mode: "manual",
  wind_ms: 3.0, payload_kg: 85, anti_swing: true,
});
assert.strictEqual("pad_a_xy" in wsDefault, false);
assert.strictEqual("pad_b_xy" in wsDefault, false);

// 7) v2.1 prefer modes in buildRecommendPayload ("road" and "history")
const recRoadPref = buildRecommendPayload({
  site_id: "A0009_S0026", mode: "auto", customPinA: null, customPinB: null,
  max_slope_deg: 18, min_dist_m: 80, payload_kg: 85, prefer: "road", top_k: 5,
});
assert.strictEqual(recRoadPref.constraints.prefer, "road");

const recHistPref = buildRecommendPayload({
  site_id: "A0009_S0026", mode: "joint", customPinA: null, customPinB: null,
  max_slope_deg: 18, min_dist_m: 80, payload_kg: 85, prefer: "history", top_k: 5,
});
assert.strictEqual(recHistPref.constraints.prefer, "history");

// 8) v2.1 formatRoadBadge tests: sweet spot, far distance, moderate warning, null/missing
const rbSweet = formatRoadBadge({ road_dist_m: 12, near_road_ok: true, hard_road_dist_m: 24.5 });
assert.strictEqual(rbSweet.ok, true);
assert.strictEqual(rbSweet.cls, "ok");
assert.strictEqual(rbSweet.text, "距路 12.0m");
assert.ok(rbSweet.subText.includes("硬化路") && rbSweet.subText.includes("24.5m"), `Unexpected subText: ${rbSweet.subText}`);

const rbFar = formatRoadBadge({ road_dist_m: 120, near_road_ok: false, hard_road_dist_m: null });
assert.strictEqual(rbFar.ok, false);
assert.strictEqual(rbFar.cls, "bad");
assert.strictEqual(rbFar.text, "距路 120.0m");
assert.strictEqual(rbFar.subText, "");

const rbWarn = formatRoadBadge({ road_dist_m: 45, near_road_ok: false });
assert.strictEqual(rbWarn.ok, false);
assert.strictEqual(rbWarn.cls, "warn");
assert.strictEqual(rbWarn.text, "距路 45.0m");

for (const emptyCand of [{ road_dist_m: null }, {}, null, undefined]) {
  const rbNull = formatRoadBadge(emptyCand);
  assert.strictEqual(rbNull.ok, false);
  assert.strictEqual(rbNull.cls, "muted");
  assert.strictEqual(rbNull.text, "道路数据暂缺");
  assert.strictEqual(rbNull.subText, "");
}

// 9) v2.1 formatYardBadge tests: near yard with sorties, zero sorties, far, null/missing
const ybNear = formatYardBadge({ yard_dist_m: 18.2, nearest_yard_sorties: 35, near_yard_ok: true });
assert.strictEqual(ybNear.ok, true);
assert.strictEqual(ybNear.cls, "ok");
assert.strictEqual(ybNear.text, "距历史堆放坪 18m·35点");

const ybZeroSorties = formatYardBadge({ yard_dist_m: 85.4, nearest_yard_sorties: 0, near_yard_ok: false });
assert.strictEqual(ybZeroSorties.ok, false);
assert.strictEqual(ybZeroSorties.cls, "warn");
assert.strictEqual(ybZeroSorties.text, "距历史堆放坪 85m");
assert.strictEqual(ybZeroSorties.text.includes("0点"), false);

const ybFar = formatYardBadge({ yard_dist_m: 180, nearest_yard_sorties: 4, near_yard_ok: false });
assert.strictEqual(ybFar.ok, false);
assert.strictEqual(ybFar.cls, "muted");
assert.strictEqual(ybFar.text, "距历史堆放坪 180m·4点");

for (const emptyCand of [{ yard_dist_m: null, nearest_yard_sorties: 0 }, {}, null, undefined]) {
  const ybNull = formatYardBadge(emptyCand);
  assert.strictEqual(ybNull.ok, false);
  assert.strictEqual(ybNull.cls, "muted");
  assert.strictEqual(ybNull.text, "本框无实测堆放样本");
}

console.log(JSON.stringify({ ok: true, max_roundtrip_err: maxErr, checked_heatmap_cells: nx * ny }));
"""
        proc = subprocess.run(
            ["node", "-e", node_test_script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Node helper unit tests failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(res["ok"])
        self.assertLess(res["max_roundtrip_err"], 1e-6)
        self.assertEqual(res["checked_heatmap_cells"], 4096)

    def test_v21_road_and_historical_yard_ui_contract(self) -> None:
        """Verify v2.1 road/yard layers, checkboxes, 6 prefer modes, 7 subscores, and 3D truck vector."""
        # Required data field references
        for tok in [
            "roads_local",
            "hist_yards",
            "hist_loading_spots",
            "road_vec_xy",
            "near_road_ok",
            "hard_road_dist_m",
            "yard_dist_m",
            "nearest_yard_sorties",
            "formatRoadBadge",
            "formatYardBadge",
        ]:
            self.assertIn(tok, self.html_text, f"Missing v2.1 field/helper reference: {tok}")

        # Required map layer toggle checkbox IDs (embedded + modal)
        for cid in ["chkShowRoads", "chkShowYards", "chkModalShowRoads", "chkModalShowYards"]:
            self.assertIn(f'id="{cid}"', self.html_text, f"Missing checkbox element id={cid}")
            self.assertIn(f'getElementById("{cid}")', self.html_text, f"Checkbox id={cid} not wired in JS")

        # All 6 prefer buttons inside #aiPreferGroup and supported by PREFER_META / binding logic
        m_pref_group = re.search(
            r'id="aiPreferGroup"[^>]*>(.*?)</div>',
            self.html_text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m_pref_group, "Missing #aiPreferGroup container")
        pref_group_html = m_pref_group.group(1)
        found_prefers = set(re.findall(r'data-prefer="([^"]+)"', pref_group_html))
        expected_prefers = {"balanced", "flat", "economy", "signal", "road", "history"}
        self.assertEqual(
            found_prefers,
            expected_prefers,
            f"#aiPreferGroup data-prefer mismatch: got {sorted(found_prefers)}",
        )
        m_pref_meta = re.search(
            r"const\s+PREFER_META\s*=\s*\{(.*?)\};",
            self.html_text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m_pref_meta, "Missing PREFER_META mapping in JS")
        for pref in expected_prefers:
            self.assertRegex(
                m_pref_meta.group(1),
                rf"\b{re.escape(pref)}\s*:",
                f"PREFER_META missing binding entry for prefer='{pref}'",
            )

        # All 7 subscore keys in exact fixed order with Chinese labels
        m_sub = re.search(
            r"const\s+SUBSCORE_LABELS\s*=\s*\[(.*?)\];",
            self.html_text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m_sub, "Missing SUBSCORE_LABELS array in JS")
        sub_block = m_sub.group(1)
        sub_keys = re.findall(r'key:\s*"([^"]+)"', sub_block)
        expected_sub_keys = ["slope", "flatness", "canopy", "economy", "signal", "road", "history"]
        self.assertEqual(
            sub_keys,
            expected_sub_keys,
            f"SUBSCORE_LABELS keys/order mismatch: got {sub_keys}",
        )
        for lbl in ["坡度", "平整", "冠层", "航距经济", "信号", "道路通达", "历史堆放坪"]:
            self.assertIn(f'label: "{lbl}"', sub_block, f"Missing subscore label: {lbl}")

    def test_dom_ids_integrity(self) -> None:
        """Every document.getElementById(...) reference in JS must match an existing id in HTML."""
        html_ids = set(re.findall(r'id="([^"]+)"', self.html_text))
        js_ids = set(re.findall(r'getElementById\(["\']([^"\']+)["\']\)', self.html_text))
        missing = sorted(js_ids - html_ids)
        self.assertEqual(missing, [], f"Missing DOM element IDs referenced by JS: {missing}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
