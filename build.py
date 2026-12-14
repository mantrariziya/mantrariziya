#!/usr/bin/env python3
"""Signature RAM HUD + MantOS Architecture Responsive GitHub Profile Generator."""

import base64
from collections import deque
from datetime import datetime, timedelta, timezone
import html
import json
import math
import os
import re
import subprocess
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageFilter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
FONTS_DIR = os.path.join(ASSETS_DIR, "fonts")
CONFIG_PATH = os.path.join(BASE_DIR, "profile_config.json")

_FONT_SPEC = {
    "display-700": ("SF Pro Display", 700, "SFProDisplay-Bold.woff2"),
    "display-800": ("SF Pro Display", 800, "SFProDisplay-Heavy.woff2"),
    "text-400": ("SF Pro Text", 400, "SFProText-Regular.woff2"),
    "text-600": ("SF Pro Text", 600, "SFProText-Semibold.woff2"),
    "text-700": ("SF Pro Text", 700, "SFProText-Bold.woff2"),
    "text-800": ("SF Pro Text", 800, "SFProText-Heavy.woff2"),
    "mono-400": ("SF Mono", 400, "SFMono-Regular.woff2"),
    "mono-600": ("SF Mono", 600, "SFMono-Semibold.woff2"),
    "mono-700": ("SF Mono", 700, "SFMono-Bold.woff2"),
    "mono-800": ("SF Mono", 800, "SFMono-Heavy.woff2"),
}

_FONT_CACHE: dict[str, str] = {}
SANS_STACK = "'SF Pro Text', -apple-system, BlinkMacSystemFont, sans-serif"
DISP_STACK = "'SF Pro Display', 'SF Pro Text', -apple-system, BlinkMacSystemFont, sans-serif"
MONO_STACK = "'SF Mono', ui-monospace, Menlo, monospace"


def _font_faces_css(keys: tuple[str, ...]) -> str:
    rules = []
    for k in keys:
        family, weight, fname = _FONT_SPEC[k]
        if k not in _FONT_CACHE:
            fpath = os.path.join(FONTS_DIR, fname)
            if os.path.isfile(fpath):
                with open(fpath, "rb") as fh:
                    _FONT_CACHE[k] = base64.b64encode(fh.read()).decode("ascii")
            else:
                _FONT_CACHE[k] = ""
        b64 = _FONT_CACHE[k]
        if b64:
            rules.append(
                f"  @font-face {{ font-family: '{family}'; font-weight: {weight}; font-style: normal; "
                f"src: url('data:font/woff2;base64,{b64}') format('woff2'); }}"
            )
    return "\n".join(rules)

HUD = {
    "bg_0": "#040812",
    "bg_1": "#081020",
    "surface": "#0B1528",
    "card": "#0E1A30",
    "border": "#1B2E4B",
    "border_hi": "#284B78",
    "cyan": "#22D3EE",
    "cyan_dim": "#0E4B68",
    "blue": "#3B82F6",
    "emerald": "#10B981",
    "amber": "#FBBF24",
    "purple": "#A78BFA",
    "text": "#F8FAFC",
    "sub": "#CBD5E1",
    "muted": "#94A3B8",
    "dim": "#64748B",
}


def esc(text: str) -> str:
    return html.escape(str(text or ""), quote=True)


def wrap_text(text: str, max_chars: int, max_lines: int = 2) -> list[str]:
    words = str(text or "").split()
    if not words:
        return []
    lines = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= max_chars:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
            if len(lines) == max_lines - 1:
                break
    rest_idx = sum(len(l.split()) for l in lines) + len(cur.split())
    tail = [cur] + words[rest_idx:]
    last = " ".join(tail)
    if len(last) > max_chars:
        last = last[: max(1, max_chars - 1)].rstrip() + "…"
    lines.append(last)
    return lines[:max_lines]


def fit_font_size(text: str, max_width_px: float, base_size: float, min_size: float = 11.0, char_factor: float = 0.56) -> float:
    n = max(1, len(str(text or "")))
    needed = max_width_px / (n * char_factor)
    return round(max(min_size, min(base_size, needed)), 1)


def _cutout_subject(img_rgb: Image.Image) -> Image.Image:
    W, H = img_rgb.size
    arr = np.array(img_rgb, dtype=np.float32)
    is_white_ring = (arr[:, :, 0] > 234) & (arr[:, :, 1] > 234) & (arr[:, :, 2] > 234)
    ring_frac = float(np.mean(is_white_ring))

    if 0.01 < ring_frac < 0.25:
        visited = np.zeros((H, W), dtype=bool)
        q = deque()
        for x in range(W):
            if not is_white_ring[0, x]:
                visited[0, x] = True
                q.append((0, x))
        for y in range(max(1, H - 60)):
            for x in (0, W - 1):
                if not is_white_ring[y, x] and not visited[y, x]:
                    visited[y, x] = True
                    q.append((y, x))
        while q:
            cy, cx = q.popleft()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W and not visited[ny, nx] and not is_white_ring[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        fg = (~visited) & (~is_white_ring)
        fg_img = Image.fromarray((fg * 255).astype(np.uint8), mode="L").filter(ImageFilter.MinFilter(9))
    else:
        border_px = np.vstack([arr[0, :, :], arr[:H // 2, 0, :], arr[:H // 2, -1, :]])
        bg_med = np.median(border_px, axis=0)
        dist = np.linalg.norm(arr - bg_med, axis=2)
        bg_cand = dist < 34.0
        visited = np.zeros((H, W), dtype=bool)
        q = deque()
        for x in range(W):
            if bg_cand[0, x]:
                visited[0, x] = True
                q.append((0, x))
        for y in range(H):
            for x in (0, W - 1):
                if bg_cand[y, x] and not visited[y, x]:
                    visited[y, x] = True
                    q.append((y, x))
        while q:
            cy, cx = q.popleft()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W and not visited[ny, nx] and bg_cand[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        fg_img = Image.fromarray(((~visited) * 255).astype(np.uint8), mode="L").filter(ImageFilter.MinFilter(3))

    inv = np.array(fg_img) < 128
    hole_vis = np.zeros((H, W), dtype=bool)
    hq = deque([(0, 0), (0, W - 1)])
    hole_vis[0, 0] = True
    hole_vis[0, W - 1] = True
    while hq:
        cy, cx = hq.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < H and 0 <= nx < W and not hole_vis[ny, nx] and inv[ny, nx]:
                hole_vis[ny, nx] = True
                hq.append((ny, nx))
    fg_filled = (~hole_vis).astype(np.uint8) * 255

    lbl = np.zeros((H, W), dtype=np.int32)
    best_pts = []
    for y in range(H):
        for x in range(W):
            if fg_filled[y, x] > 0 and lbl[y, x] == 0:
                cq = deque([(y, x)])
                lbl[y, x] = 1
                pts = []
                while cq:
                    cy, cx = cq.popleft()
                    pts.append((cy, cx))
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W and fg_filled[ny, nx] > 0 and lbl[ny, nx] == 0:
                            lbl[ny, nx] = 1
                            cq.append((ny, nx))
                if len(pts) > len(best_pts):
                    best_pts = pts

    clean = np.zeros((H, W), dtype=np.uint8)
    for py, px in best_pts:
        clean[py, px] = 255
    return Image.fromarray(clean, mode="L").filter(ImageFilter.GaussianBlur(1.2))


def ensure_hd_portrait() -> str:
    os.makedirs(ASSETS_DIR, exist_ok=True)
    hd_path = os.path.join(ASSETS_DIR, "portrait_hd.webp")
    me_path = os.path.join(BASE_DIR, "me.jpg")
    if (not os.path.isfile(hd_path)) or (os.path.isfile(me_path) and os.path.getmtime(me_path) > os.path.getmtime(hd_path)):
        img = Image.open(me_path).convert("RGB").resize((600, 620), Image.LANCZOS)
        alpha_smooth = _cutout_subject(img)
        rgba = img.convert("RGBA")
        rgba.putalpha(alpha_smooth)
        rgba.resize((420, 434), Image.LANCZOS).save(hd_path, "WEBP", quality=94, method=6)
    with open(hd_path, "rb") as f:
        return "data:image/webp;base64," + base64.b64encode(f.read()).decode("ascii")


def _get_logo_b64() -> str:
    lp = os.path.join(ASSETS_DIR, "mantos_logo.webp")
    if os.path.isfile(lp):
        with open(lp, "rb") as f:
            return "data:image/webp;base64," + base64.b64encode(f.read()).decode("ascii")
    return ""


def _get_github_token() -> str:
    if os.environ.get("GITHUB_TOKEN"):
        return os.environ["GITHUB_TOKEN"].strip()
    try:
        out = subprocess.check_output(["gh", "auth", "token"], stderr=subprocess.DEVNULL, text=True).strip()
        if out:
            return out
    except Exception:
        pass
    cred = os.path.expanduser("~/.git-credentials")
    if os.path.isfile(cred):
        try:
            with open(cred, "r", encoding="utf-8") as fh:
                for line in fh:
                    if "github.com" in line and "@" in line:
                        parsed = urllib.parse.urlparse(line.strip())
                        if parsed.password:
                            return parsed.password
        except Exception:
            pass
    return ""


def _http_json(url: str, headers: dict, data: bytes | None = None):
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_github_data(username: str) -> dict:
    token = _get_github_token()
    headers = {"User-Agent": "MantOS-HUD-Profile"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    user_info = _http_json(f"https://api.github.com/users/{username}", headers)
    repos = []
    page = 1
    while True:
        batch = _http_json(f"https://api.github.com/users/{username}/repos?per_page=100&type=owner&page={page}", headers)
        if not batch:
            break
        repos.extend(batch)
        if len(batch) < 100:
            break
        page += 1

    own_repos = [r for r in repos if not r.get("fork") and not r.get("private")]
    active_repos = [r for r in own_repos if r["name"].lower() != username.lower()]
    total_stars = sum(int(r.get("stargazers_count", 0)) for r in own_repos)
    total_forks = sum(int(r.get("forks_count", 0)) for r in own_repos)
    followers = int(user_info.get("followers", 0))
    public_repos_count = len(own_repos)

    top_repos = sorted(
        active_repos,
        key=lambda r: (int(r.get("stargazers_count", 0)), str(r.get("pushed_at", ""))),
        reverse=True,
    )[:4]

    for r in top_repos:
        if not (r.get("description") or "").strip():
            try:
                readme_meta = _http_json(f"https://api.github.com/repos/{username}/{r['name']}/readme", headers)
                raw_txt = base64.b64decode(readme_meta.get("content", "")).decode("utf-8", errors="ignore")
                clean_lines = [
                    re.sub(r"[#>*`\[\]]", "", ln).strip()
                    for ln in raw_txt.splitlines()
                    if ln.strip() and not ln.strip().startswith(("![", "<", "---"))
                ]
                r["description"] = clean_lines[0][:120] if clean_lines else f"{r['name']} repository"
            except Exception:
                r["description"] = f"{r['name']} ({r.get('language') or 'Code'}) project"

    all_langs: dict[str, int] = {}
    for r in active_repos:
        lg = r.get("language") or "Other"
        all_langs[lg] = all_langs.get(lg, 0) + 1

    daily_contrib: list[tuple[str, int]] = []
    yearly_contrib = 0

    if token:
        try:
            gql = """
            query($login: String!) {
              user(login: $login) {
                contributionsCollection {
                  contributionCalendar {
                    totalContributions
                    weeks { contributionDays { date contributionCount } }
                  }
                }
              }
            }
            """
            gdata = _http_json(
                "https://api.github.com/graphql",
                {**headers, "Content-Type": "application/json"},
                data=json.dumps({"query": gql, "variables": {"login": username}}).encode("utf-8"),
            )
            cal = gdata["data"]["user"]["contributionsCollection"]["contributionCalendar"]
            yearly_contrib = int(cal["totalContributions"])
            days = [d for w in cal["weeks"] for d in w["contributionDays"]]
            daily_contrib = [(d["date"], int(d["contributionCount"])) for d in days[-30:]]
        except Exception:
            pass

    if not daily_contrib:
        today = datetime.now(timezone.utc).date()
        counts_by_day = {(today - timedelta(days=i)).isoformat(): 0 for i in range(29, -1, -1)}
        try:
            events = _http_json(f"https://api.github.com/users/{username}/events/public?per_page=100", headers)
            for ev in events:
                day_str = str(ev.get("created_at", ""))[:10]
                if day_str in counts_by_day:
                    counts_by_day[day_str] += 1
        except Exception:
            pass
        daily_contrib = sorted(counts_by_day.items())
        yearly_contrib = sum(c for _, c in daily_contrib)

    return {
        "total_stars": total_stars,
        "total_forks": total_forks,
        "followers": followers,
        "yearly_contrib": yearly_contrib,
        "public_repos": public_repos_count,
        "top_repos": top_repos,
        "daily_contrib": daily_contrib,
        "recent_langs": sorted(all_langs.items(), key=lambda x: x[1], reverse=True),
        "recent_total": len(active_repos),
    }


def _hud_frame(w: int, h: int, title: str, right_tag: str, logo_b64: str) -> str:
    """Crisp tactical HUD container with technical blueprint grid & L-shaped corner brackets."""
    logo_el = f'<image href="{logo_b64}" x="16" y="10" width="20" height="20"/>' if logo_b64 else ""
    L = 12
    brackets = (
        f'<path d="M1 {L+4} V1 H{L+4}" fill="none" stroke="{HUD["cyan"]}" stroke-width="1.6"/>'
        f'<path d="M{w-L-4} 1 H{w-1} V{L+4}" fill="none" stroke="{HUD["cyan"]}" stroke-width="1.6"/>'
        f'<path d="M1 {h-L-4} V{h-1} H{L+4}" fill="none" stroke="{HUD["cyan"]}" stroke-width="1.6"/>'
        f'<path d="M{w-L-4} {h-1} H{w-1} V{h-L-4}" fill="none" stroke="{HUD["cyan"]}" stroke-width="1.6"/>'
    )
    return f"""
  <rect width="{w}" height="{h}" rx="4" fill="url(#hudBg)"/>
  <rect width="{w}" height="{h}" rx="4" fill="url(#techGrid)"/>
  <rect x="0.6" y="0.6" width="{w-1.2}" height="{h-1.2}" rx="3.6" fill="none" stroke="{HUD['border']}" stroke-width="1"/>
  {brackets}
  <rect x="1" y="1" width="{w-2}" height="38" fill="{HUD['surface']}" fill-opacity="0.94"/>
  <line x1="1" y1="39" x2="{w-1}" y2="39" stroke="{HUD['border_hi']}" stroke-width="1"/>
  {logo_el}
  <text x="44" y="25" class="hdrTitle">{esc(title)}</text>
  <rect x="{w-166}" y="9" width="150" height="22" rx="3" fill="{HUD['bg_0']}" stroke="{HUD['cyan_dim']}" stroke-width="1"/>
  <rect x="{w-158}" y="16" width="6" height="6" rx="1" fill="{HUD['emerald']}"/>
  <text x="{w-146}" y="24" class="hdrBadge">{esc(right_tag)}</text>"""


def _typing_tspans(text: str, x: float, y: float, start_delay: float, step: float, cls: str, style_attr: str = "") -> tuple[str, float]:
    spans = []
    t = start_delay
    for ch in text:
        spans.append(f'<tspan class="ch" style="animation-delay:{t:.2f}s">{esc(ch)}</tspan>')
        t += step
    return f'<text x="{x}" y="{y}" class="{cls}" {style_attr}>{"".join(spans)}</text>', t


def build_hero_svg(cfg: dict, hd_b64: str, logo_b64: str) -> str:
    W, H = 760, 412
    frame = _hud_frame(W, H, "MANTOS // CORE ARCHITECTURE", "SYS: ACTIVE", logo_b64)

    name_txt = cfg["name"]
    role_txt = cfg["role"]
    sub1 = cfg["subtitle_line1"]
    sub2 = cfg["subtitle_line2"]
    q1 = cfg["quote_line1"]
    q2 = cfg["quote_line2"]
    phrases = cfg["phrases"][:3]

    name_sz = fit_font_size(name_txt, 386.0, 38.0, min_size=22.0, char_factor=0.58)
    role_sz = fit_font_size(role_txt, 386.0, 14.0, min_size=11.0, char_factor=0.53)

    t0 = 0.12
    name_el, t1 = _typing_tspans(name_txt, 26, 92, t0, 0.032, "heroName", f'font-size="{name_sz}px"')
    role_el, _ = _typing_tspans(role_txt, 26, 118, t1 + 0.04, 0.014, "heroRole", f'font-size="{role_sz}px"')

    phrase_els = []
    for idx, ph in enumerate(phrases):
        psz = fit_font_size("> " + ph + " _", 364.0, 12.5, min_size=10.0, char_factor=0.56)
        phrase_els.append(
            f'<text x="40" y="308" class="phrase p{idx+1}" font-size="{psz}px">&gt; {esc(ph)} <tspan class="cur">_</tspan></text>'
        )

    # Sharp 3 HUD capability cards (rx=3, bracketed left stripe, zero capsule pills)
    caps = [
        ("PY", "Python Suite", HUD["cyan"], 124),
        ("TS", "React / WebOS", HUD["blue"], 124),
        ("AI", "Local Neural AI", HUD["emerald"], 126),
    ]
    cap_els = []
    cx_pos = 26
    for code, lbl, col, cw in caps:
        cap_els.append(
            f'<rect x="{cx_pos}" y="344" width="{cw}" height="30" rx="3" fill="{HUD["card"]}" stroke="{HUD["border_hi"]}" stroke-width="1"/>'
            f'<rect x="{cx_pos}" y="344" width="24" height="30" rx="2" fill="{HUD["bg_0"]}"/>'
            f'<line x1="{cx_pos+24}" y1="344" x2="{cx_pos+24}" y2="374" stroke="{HUD["border"]}" stroke-width="1"/>'
            f'<text x="{cx_pos+12}" y="363" text-anchor="middle" class="capCode" fill="{col}">{code}</text>'
            f'<text x="{cx_pos+32}" y="363" class="capLbl">{esc(lbl)}</text>'
        )
        cx_pos += cw + 8

    # Signature RAM Iron-Man Style Orbital Radar Rings + Nodes around HD Portrait (center at 584, 212)
    ocx, ocy = 584, 212
    orbit_nodes = [
        (-112, -96, "PY", HUD["cyan"]),
        (114, -92, "JS", HUD["amber"]),
        (134, 6, "WIN", HUD["blue"]),
        (106, 108, "GIT", HUD["purple"]),
        (-110, 102, "LX", HUD["emerald"]),
        (-132, 4, "SQL", HUD["cyan"]),
    ]
    node_els = []
    for dx, dy, label, ncol in orbit_nodes:
        nx, ny = ocx + dx, ocy + dy
        # Subtle dashed connector from outer orbit ring to node
        node_els.append(
            f'<line x1="{ocx}" y1="{ocy}" x2="{nx}" y2="{ny}" stroke="{HUD["cyan_dim"]}" stroke-width="0.7" stroke-dasharray="2 4" opacity="0.55"/>'
            f'<rect x="{nx-16}" y="{ny-11}" width="32" height="22" rx="3" fill="{HUD["bg_0"]}" stroke="{ncol}" stroke-width="1.1"/>'
            f'<text x="{nx}" y="{ny+4}" text-anchor="middle" class="nodeTxt" fill="{ncol}">{label}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(name_txt)} MantOS HUD Portfolio">
<title>{esc(name_txt)} — MantOS Core Portfolio</title>
<defs>
  <linearGradient id="hudBg" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="{HUD['bg_0']}"/>
    <stop offset="100%" stop-color="{HUD['bg_1']}"/>
  </linearGradient>
  <pattern id="techGrid" width="24" height="24" patternUnits="userSpaceOnUse">
    <path d="M24 0 H0 V24" fill="none" stroke="{HUD['border']}" stroke-width="0.45" stroke-opacity="0.45"/>
  </pattern>
  <radialGradient id="coreBack" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{HUD['cyan']}" stop-opacity="0.16"/>
    <stop offset="70%" stop-color="{HUD['blue']}" stop-opacity="0.06"/>
    <stop offset="100%" stop-color="{HUD['bg_0']}" stop-opacity="0"/>
  </radialGradient>
  <clipPath id="hdClip">
    <circle cx="{ocx}" cy="{ocy}" r="118"/>
  </clipPath>
</defs>
<style>
{_font_faces_css(("display-800", "text-600", "mono-600", "mono-700", "mono-800"))}
  text {{ font-family: {SANS_STACK}; }}
  .hdrTitle {{ font-family: {MONO_STACK}; font-size: 12.5px; font-weight: 700; fill: {HUD['text']}; letter-spacing: 0.5px; }}
  .hdrBadge {{ font-family: {MONO_STACK}; font-size: 10.5px; font-weight: 700; fill: {HUD['cyan']}; letter-spacing: 0.7px; }}
  .ch {{ fill-opacity: 0; animation: typeChar 0.045s linear forwards; }}
  .heroName {{ font-family: {DISP_STACK}; font-weight: 800; fill: {HUD['text']}; letter-spacing: -0.6px; }}
  .heroRole {{ font-family: {MONO_STACK}; font-weight: 600; fill: {HUD['cyan']}; }}
  .mottoTxt {{ font-family: {MONO_STACK}; font-size: 12px; font-weight: 600; fill: {HUD['sub']}; }}
  .quoteTxt {{ font-family: {SANS_STACK}; font-size: 13px; font-weight: 600; fill: {HUD['text']}; }}
  .phrase {{ font-family: {MONO_STACK}; font-weight: 600; fill: {HUD['cyan']}; opacity: 0; }}
  .p1 {{ animation: cyclePhrase 12s linear infinite 1.5s; }}
  .p2 {{ animation: cyclePhrase 12s linear infinite 5.5s; }}
  .p3 {{ animation: cyclePhrase 12s linear infinite 9.5s; }}
  .cur {{ fill: {HUD['amber']}; animation: blink 0.8s steps(2, start) infinite; }}
  .capCode {{ font-family: {MONO_STACK}; font-size: 10px; font-weight: 800; }}
  .capLbl {{ font-family: {SANS_STACK}; font-size: 11px; font-weight: 600; fill: {HUD['sub']}; }}
  .nodeTxt {{ font-family: {MONO_STACK}; font-size: 9.5px; font-weight: 800; }}
  .hudCap {{ font-family: {MONO_STACK}; font-size: 10.5px; font-weight: 700; fill: {HUD['muted']}; letter-spacing: 0.6px; }}
  .ringCW {{ transform-origin: {ocx}px {ocy}px; animation: spinCW 38s linear infinite; }}
  .ringCCW {{ transform-origin: {ocx}px {ocy}px; animation: spinCCW 28s linear infinite; }}
  @keyframes spinCW {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
  @keyframes spinCCW {{ from {{ transform: rotate(360deg); }} to {{ transform: rotate(0deg); }} }}
  @keyframes typeChar {{ from {{ fill-opacity: 0; }} to {{ fill-opacity: 1; }} }}
  @keyframes cyclePhrase {{ 0%, 2% {{ opacity: 0; }} 5%, 29% {{ opacity: 1; }} 33%, 100% {{ opacity: 0; }} }}
  @keyframes blink {{ 0%, 49% {{ opacity: 1; }} 50%, 100% {{ opacity: 0; }} }}
</style>
{frame}

  {name_el}
  {role_el}

  <!-- Clean comma line break -->
  <text x="26" y="150" class="mottoTxt">{esc(sub1)}</text>
  <text x="26" y="168" class="mottoTxt">{esc(sub2)}</text>

  <!-- Tactical Quote Module -->
  <rect x="26" y="186" width="388" height="72" rx="3" fill="{HUD['card']}" stroke="{HUD['border']}" stroke-width="1"/>
  <rect x="26" y="186" width="3.5" height="72" fill="{HUD['cyan']}"/>
  <text x="42" y="214" class="quoteTxt">{esc(q1)}</text>
  <text x="42" y="238" class="quoteTxt">{esc(q2)}</text>

  <!-- MantraCLI Bar -->
  <rect x="26" y="276" width="388" height="44" rx="3" fill="{HUD['bg_0']}" stroke="{HUD['border_hi']}" stroke-width="1"/>
  {"".join(phrase_els)}

  {"".join(cap_els)}

  <!-- RAM / Jarvis Signature Orbital Reticle + Crisp HD Cutout Photo -->
  <circle cx="{ocx}" cy="{ocy}" r="144" fill="url(#coreBack)"/>
  <circle class="ringCW" cx="{ocx}" cy="{ocy}" r="140" fill="none" stroke="{HUD['cyan_dim']}" stroke-width="1.2" stroke-dasharray="10 6 3 6"/>
  <circle class="ringCCW" cx="{ocx}" cy="{ocy}" r="126" fill="none" stroke="{HUD['cyan']}" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="4 5"/>
  {"".join(node_els)}
  <circle cx="{ocx}" cy="{ocy}" r="118" fill="{HUD['surface']}" stroke="{HUD['cyan']}" stroke-width="1.4"/>
  <image href="{hd_b64}" x="{ocx-116}" y="{ocy-116}" width="232" height="240" clip-path="url(#hdClip)" preserveAspectRatio="xMidYMin slice"/>
  <rect x="{ocx-106}" y="352" width="212" height="22" rx="3" fill="{HUD['bg_0']}" stroke="{HUD['border_hi']}" stroke-width="1"/>
  <text x="{ocx}" y="367" text-anchor="middle" class="hudCap">@{esc(cfg['username'].upper())} · SURAT, IN</text>
</svg>
"""


def build_projects_svg(cfg: dict, data: dict, logo_b64: str) -> str:
    W, H = 760, 390
    frame = _hud_frame(W, H, "DEPLOYED MODULES // FEATURED BUILDS", f"{data['public_repos']} REPOS", logo_b64)

    lang_colors = {
        "Python": HUD["cyan"],
        "JavaScript": HUD["amber"],
        "TypeScript": HUD["blue"],
        "HTML": "#F472B6",
        "CSS": HUD["purple"],
    }

    cards = []
    positions = [(24, 58), (390, 58), (24, 214), (390, 214)]
    for idx, repo in enumerate(data["top_repos"][:4]):
        rx, ry = positions[idx]
        rname = repo["name"]
        rname_sz = fit_font_size(rname, 195.0, 16.0, min_size=12.5, char_factor=0.58)
        desc_lines = wrap_text(repo.get("description") or f"{rname} project", max_chars=44, max_lines=2)
        lang = repo.get("language") or "Code"
        lcol = lang_colors.get(lang, HUD["cyan"])
        stars = repo.get("stargazers_count", 0)
        forks = repo.get("forks_count", 0)
        updated = str(repo.get("pushed_at", ""))[:10]

        desc_svg = "".join(
            f'<text x="{rx+18}" y="{ry+66+li*18}" class="repoDesc">{esc(ln)}</text>'
            for li, ln in enumerate(desc_lines)
        )
        cards.append(f"""
  <g>
    <rect x="{rx}" y="{ry}" width="346" height="142" rx="3" fill="{HUD['card']}" stroke="{HUD['border']}" stroke-width="1"/>
    <path d="M{rx} {ry+10} V{ry} H{rx+10}" fill="none" stroke="{lcol}" stroke-width="1.8"/>
    <rect x="{rx+16}" y="{ry+14}" width="48" height="18" rx="2" fill="{HUD['bg_0']}" stroke="{HUD['border_hi']}" stroke-width="0.8"/>
    <text x="{rx+40}" y="{ry+26.5}" text-anchor="middle" class="modTag">MOD-0{idx+1}</text>
    <text x="{rx+72}" y="{ry+29}" class="repoTitle" font-size="{rname_sz}px">{esc(rname)}</text>
    <rect x="{rx+278}" y="{ry+14}" width="52" height="18" rx="2" fill="{HUD['bg_0']}" stroke="{lcol}" stroke-opacity="0.6" stroke-width="0.8"/>
    <text x="{rx+304}" y="{ry+26.5}" text-anchor="middle" class="langBadge" fill="{lcol}">{esc(lang[:8])}</text>
    {desc_svg}
    <line x1="{rx+16}" y1="{ry+106}" x2="{rx+330}" y2="{ry+106}" stroke="{HUD['border']}" stroke-width="1"/>
    <path d="M{rx+22} {ry+119} L{rx+24} {ry+123} L{rx+28} {ry+124} L{rx+25} {ry+126.5} L{rx+26} {ry+130.5} L{rx+22} {ry+128.5} L{rx+18} {ry+130.5} L{rx+19} {ry+126.5} L{rx+16} {ry+124} L{rx+20} {ry+123} Z" fill="{HUD['amber']}"/>
    <text x="{rx+34}" y="{ry+129}" class="repoMeta">{stars}</text>
    <text x="{rx+64}" y="{ry+129}" class="repoMeta">FORKS: {forks}</text>
    <text x="{rx+330}" y="{ry+129}" text-anchor="end" class="repoDate">{esc(updated)}</text>
  </g>""")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Deployed Software Modules">
<title>{esc(cfg['name'])} — Featured Software</title>
<defs>
  <linearGradient id="hudBg" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="{HUD['bg_0']}"/>
    <stop offset="100%" stop-color="{HUD['bg_1']}"/>
  </linearGradient>
  <pattern id="techGrid" width="24" height="24" patternUnits="userSpaceOnUse">
    <path d="M24 0 H0 V24" fill="none" stroke="{HUD['border']}" stroke-width="0.45" stroke-opacity="0.45"/>
  </pattern>
</defs>
<style>
{_font_faces_css(("text-400", "text-700", "mono-400", "mono-600", "mono-700"))}
  text {{ font-family: {SANS_STACK}; }}
  .hdrTitle {{ font-family: {MONO_STACK}; font-size: 12.5px; font-weight: 700; fill: {HUD['text']}; letter-spacing: 0.5px; }}
  .hdrBadge {{ font-family: {MONO_STACK}; font-size: 10.5px; font-weight: 700; fill: {HUD['cyan']}; }}
  .modTag {{ font-family: {MONO_STACK}; font-size: 9.5px; font-weight: 700; fill: {HUD['muted']}; }}
  .repoTitle {{ font-family: {SANS_STACK}; font-weight: 700; fill: {HUD['text']}; }}
  .langBadge {{ font-family: {MONO_STACK}; font-size: 9.5px; font-weight: 700; }}
  .repoDesc {{ font-family: {SANS_STACK}; font-size: 12px; fill: {HUD['sub']}; }}
  .repoMeta {{ font-family: {MONO_STACK}; font-size: 10.5px; font-weight: 600; fill: {HUD['muted']}; }}
  .repoDate {{ font-family: {MONO_STACK}; font-size: 10.5px; fill: {HUD['dim']}; }}
</style>
{frame}
{"".join(cards)}
</svg>
"""


def build_stats_svg(cfg: dict, data: dict, logo_b64: str) -> str:
    W, H = 760, 360
    frame = _hud_frame(W, H, "TELEMETRY // ACTIVITY & CODE MATRIX", "LIVE API SYNC", logo_b64)

    contrib_30 = sum(v for _, v in data["daily_contrib"])
    kpis = [
        ("PUBLIC REPOS", data["public_repos"], HUD["cyan"]),
        ("1Y CONTRIBUTIONS", data["yearly_contrib"], HUD["emerald"]),
        ("30D EVENTS", contrib_30, HUD["blue"]),
        ("FOLLOWERS", data["followers"], HUD["purple"]),
    ]
    kpi_els = []
    for i, (lbl, val, col) in enumerate(kpis):
        kx = 24 + i * 181
        kpi_els.append(f"""
  <g>
    <rect x="{kx}" y="58" width="169" height="66" rx="3" fill="{HUD['card']}" stroke="{HUD['border']}" stroke-width="1"/>
    <rect x="{kx}" y="58" width="3.5" height="66" fill="{col}"/>
    <text x="{kx+16}" y="80" class="kpiLbl">{lbl}</text>
    <text x="{kx+16}" y="110" class="kpiVal">{val}</text>
  </g>""")

    cx, cy, cw, ch = 24, 140, 396, 198
    pad_l, pad_r, pad_t, pad_b = 40, 18, 44, 28
    pw, ph = cw - pad_l - pad_r, ch - pad_t - pad_b
    series = data["daily_contrib"]
    vmax = max(1, max(v for _, v in series))
    n = max(2, len(series))
    pts = [
        (round(cx + pad_l + (i / (n - 1)) * pw, 1), round(cy + pad_t + ph - (v / vmax) * ph, 1))
        for i, (_, v) in enumerate(series)
    ]
    path_d = "M " + " L ".join(f"{px} {py}" for px, py in pts)
    area_d = path_d + f" L {pts[-1][0]} {cy + pad_t + ph} L {pts[0][0]} {cy + pad_t + ph} Z"
    grid_els = []
    for frac in ((0.0, 1.0) if vmax < 2 else (0.0, 0.5, 1.0)):
        gy = round(cy + pad_t + ph * (1.0 - frac), 1)
        gval = int(round(vmax * frac))
        grid_els.append(f'<line x1="{cx+pad_l}" y1="{gy}" x2="{cx+cw-pad_r}" y2="{gy}" stroke="{HUD["border"]}" stroke-dasharray="2 4"/>')
        grid_els.append(f'<text x="{cx+pad_l-7}" y="{gy+4}" text-anchor="end" class="axisTxt">{gval}</text>')

    # Segmented HUD meter blocks (12 crisp cells per language — unique tactical aesthetic!)
    rx, ry, rw, rh = 436, 140, 300, 198
    langs = data["recent_langs"][:4]
    total_r = max(1, data["recent_total"])
    bar_colors = [HUD["cyan"], HUD["blue"], HUD["emerald"], HUD["amber"]]
    lang_bars = []
    for idx, (lg, cnt) in enumerate(langs):
        by = ry + 54 + idx * 34
        pct = round((cnt / total_r) * 100)
        filled_cells = max(1, round((cnt / total_r) * 16))
        col = bar_colors[idx % len(bar_colors)]
        segs = []
        for s in range(16):
            sx = rx + 18 + s * 16.5
            fill_c = col if s < filled_cells else HUD["bg_0"]
            stroke_c = col if s < filled_cells else HUD["border"]
            segs.append(f'<rect x="{sx:.1f}" y="{by+6}" width="13" height="7" rx="1" fill="{fill_c}" stroke="{stroke_c}" stroke-width="0.6"/>')
        lang_bars.append(
            f'<text x="{rx+18}" y="{by}" class="langName">{esc(lg)}</text>'
            f'<text x="{rx+rw-18}" y="{by}" text-anchor="end" class="langPct">{cnt} ({pct}%)</text>'
            f'{"".join(segs)}'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Telemetry and Skills Matrix">
<title>{esc(cfg['name'])} — Engineering Telemetry</title>
<defs>
  <linearGradient id="hudBg" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="{HUD['bg_0']}"/>
    <stop offset="100%" stop-color="{HUD['bg_1']}"/>
  </linearGradient>
  <pattern id="techGrid" width="24" height="24" patternUnits="userSpaceOnUse">
    <path d="M24 0 H0 V24" fill="none" stroke="{HUD['border']}" stroke-width="0.45" stroke-opacity="0.45"/>
  </pattern>
  <linearGradient id="areaFill" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" stop-color="{HUD['cyan']}" stop-opacity="0.32"/>
    <stop offset="100%" stop-color="{HUD['cyan']}" stop-opacity="0"/>
  </linearGradient>
</defs>
<style>
{_font_faces_css(("display-800", "text-600", "text-700", "mono-400", "mono-600", "mono-700"))}
  text {{ font-family: {SANS_STACK}; }}
  .hdrTitle {{ font-family: {MONO_STACK}; font-size: 12.5px; font-weight: 700; fill: {HUD['text']}; letter-spacing: 0.5px; }}
  .hdrBadge {{ font-family: {MONO_STACK}; font-size: 10.5px; font-weight: 700; fill: {HUD['cyan']}; }}
  .kpiLbl {{ font-family: {MONO_STACK}; font-size: 10px; font-weight: 700; fill: {HUD['muted']}; letter-spacing: 0.6px; }}
  .kpiVal {{ font-family: {DISP_STACK}; font-size: 25px; font-weight: 800; fill: {HUD['text']}; }}
  .panelTitle {{ font-family: {SANS_STACK}; font-size: 13.5px; font-weight: 700; fill: {HUD['text']}; }}
  .panelSub {{ font-family: {MONO_STACK}; font-size: 11px; font-weight: 600; fill: {HUD['cyan']}; }}
  .axisTxt {{ font-family: {MONO_STACK}; font-size: 10px; fill: {HUD['dim']}; }}
  .langName {{ font-family: {SANS_STACK}; font-size: 12px; font-weight: 600; fill: {HUD['sub']}; }}
  .langPct {{ font-family: {MONO_STACK}; font-size: 11px; fill: {HUD['muted']}; }}
  .drawLine {{ stroke-dasharray: 1200; stroke-dashoffset: 1200; animation: draw 1.8s ease-out 0.2s forwards; }}
  @keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
</style>
{frame}
{"".join(kpi_els)}

  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="3" fill="{HUD['card']}" stroke="{HUD['border']}"/>
  <text x="{cx+16}" y="{cy+25}" class="panelTitle">30-Day Activity Pulse</text>
  <text x="{cx+cw-16}" y="{cy+25}" text-anchor="end" class="panelSub">{contrib_30} events</text>
  {"".join(grid_els)}
  <path d="{area_d}" fill="url(#areaFill)"/>
  <path class="drawLine" d="{path_d}" fill="none" stroke="{HUD['cyan']}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
  <rect x="{pts[-1][0]-3.5}" y="{pts[-1][1]-3.5}" width="7" height="7" rx="1" fill="{HUD['cyan']}"/>
  <text x="{cx+pad_l}" y="{cy+ch-9}" class="axisTxt">{esc(series[0][0][5:] if series else '')}</text>
  <text x="{cx+pad_l+pw/2}" y="{cy+ch-9}" text-anchor="middle" class="axisTxt">{esc(series[len(series)//2][0][5:] if series else '')}</text>
  <text x="{cx+cw-pad_r}" y="{cy+ch-9}" text-anchor="end" class="axisTxt">{esc(series[-1][0][5:] if series else '')}</text>

  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="3" fill="{HUD['card']}" stroke="{HUD['border']}"/>
  <text x="{rx+18}" y="{ry+25}" class="panelTitle">Code Matrix ({total_r} Repos)</text>
  {"".join(lang_bars)}
</svg>
"""


def build_footer_svg(cfg: dict, logo_b64: str) -> str:
    W, H = 760, 56
    logo_el = f'<image href="{logo_b64}" x="18" y="17" width="22" height="22"/>' if logo_b64 else ""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="MantOS Footer">
<title>{esc(cfg['name'])} — MantOS Portfolio</title>
<style>
{_font_faces_css(("text-800", "mono-400"))}
  text {{ font-family: {SANS_STACK}; }}
  .ftName {{ font-family: {SANS_STACK}; font-size: 13px; font-weight: 800; fill: {HUD['text']}; letter-spacing: 0.3px; }}
  .ftMid {{ font-family: {MONO_STACK}; font-size: 11px; fill: {HUD['cyan']}; }}
  .ftRight {{ font-family: {MONO_STACK}; font-size: 10.5px; fill: {HUD['muted']}; }}
</style>
  <rect width="{W}" height="{H}" rx="4" fill="{HUD['surface']}"/>
  <rect x="0.6" y="0.6" width="{W-1.2}" height="{H-1.2}" rx="3.6" fill="none" stroke="{HUD['border']}" stroke-width="1"/>
  <path d="M1 12 V1 H12 M{W-12} 1 H{W-1} V12 M1 {H-12} V{H-1} H12 M{W-12} {H-1} H{W-1} V{H-12}" fill="none" stroke="{HUD['cyan']}" stroke-width="1.4"/>
  {logo_el}
  <text x="48" y="33" class="ftName">{esc(cfg['name'].upper())}</text>
  <text x="174" y="33" class="ftMid">//  MANTOS.IN  ·  @{esc(cfg['username'].upper())}</text>
  <text x="{W-20}" y="33" text-anchor="end" class="ftRight">SURAT, IN  ·  DAILY SYNC</text>
</svg>
"""


def write_readme(cfg: dict):
    links = cfg["links"]
    badges = [
        f'<a href="{esc(links["mantos"])}"><img src="https://img.shields.io/badge/MantOS-mantos.in-0E4B68?style=flat-square&labelColor=040812&logo=windows&logoColor=22D3EE" alt="MantOS"/></a>',
        f'<a href="{esc(links["linkedin"])}"><img src="https://img.shields.io/badge/LinkedIn-mantrariziya-0E4B68?style=flat-square&labelColor=040812&logo=linkedin&logoColor=22D3EE" alt="LinkedIn"/></a>',
        f'<a href="{esc(links["instagram"])}"><img src="https://img.shields.io/badge/Instagram-%40rmantra.pvt-0E4B68?style=flat-square&labelColor=040812&logo=instagram&logoColor=22D3EE" alt="Instagram"/></a>',
        f'<a href="{esc(links["email"])}"><img src="https://img.shields.io/badge/Email-riziyamantra%40gmail.com-0E4B68?style=flat-square&labelColor=040812&logo=gmail&logoColor=22D3EE" alt="Email"/></a>',
        f'<a href="{esc(links["github"])}"><img src="https://img.shields.io/badge/GitHub-%40{esc(cfg["username"])}-0E4B68?style=flat-square&labelColor=040812&logo=github&logoColor=22D3EE" alt="GitHub"/></a>',
    ]
    md = f"""<div align="center">
  <img src="assets/hero.svg" width="100%" alt="{esc(cfg['name'])} MantOS HUD Portfolio" />
  <br/><br/>
  <img src="assets/projects.svg" width="100%" alt="Deployed Software Modules" />
  <br/><br/>
  <img src="assets/stats.svg" width="100%" alt="Engineering Telemetry and Code Matrix" />
  <br/><br/>
  <p align="center">
    {" ".join(badges)}
  </p>
  <img src="assets/footer.svg" width="100%" alt="MantOS Footer" />
</div>
"""
    with open(os.path.join(BASE_DIR, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(md)


def validate_outputs(cfg: dict):
    svg_files = ["hero.svg", "projects.svg", "stats.svg", "footer.svg"]
    for name in svg_files:
        p = os.path.join(ASSETS_DIR, name)
        assert os.path.isfile(p), f"Missing SVG: {p}"
        sz = os.path.getsize(p)
        assert sz < 2_500_000, f"SVG too large ({sz} bytes): {name}"
        raw = open(p, "r", encoding="utf-8").read()
        ET.fromstring(raw)
        low = raw.lower()
        assert "<animate" not in low, f"SMIL <animate> found in {name}"
        assert "<script" not in low, f"<script> found in {name}"
        assert "fegaussianblur" not in low, f"Blur filter found in {name}"
        assert "premium it park" not in low and "premiumitpark" not in low, f"Unwanted company text in {name}"
        non_ns = re.sub(r'xmlns="http://www\.w3\.org/2000/svg"', "", raw)
        assert "http://" not in non_ns and "https://" not in non_ns, f"External URL found in {name}"

    readme_raw = open(os.path.join(BASE_DIR, "README.md"), "r", encoding="utf-8").read()
    for img_src in re.findall(r'src="(assets/[^"]+)"', readme_raw):
        assert os.path.isfile(os.path.join(BASE_DIR, img_src)), f"README image missing: {img_src}"

    print(f"[OK] Validated all {len(svg_files)} Signature RAM HUD SVGs")


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    hd_b64 = ensure_hd_portrait()
    logo_b64 = _get_logo_b64()
    data = fetch_github_data(cfg["username"])

    outputs = {
        "hero.svg": build_hero_svg(cfg, hd_b64, logo_b64),
        "projects.svg": build_projects_svg(cfg, data, logo_b64),
        "stats.svg": build_stats_svg(cfg, data, logo_b64),
        "footer.svg": build_footer_svg(cfg, logo_b64),
    }
    for fname, content in outputs.items():
        fpath = os.path.join(ASSETS_DIR, fname)
        with open(fpath, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"Wrote {fname}: {os.path.getsize(fpath)/1024:.1f} KB")

    write_readme(cfg)
    validate_outputs(cfg)


if __name__ == "__main__":
    main()
