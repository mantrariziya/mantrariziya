#!/usr/bin/env python3
"""Sharp Fluent Dark Studio (RAM / MantOS) Responsive GitHub Profile Generator."""

import base64
from collections import deque
from datetime import datetime, timedelta, timezone
import html
import json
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
CONFIG_PATH = os.path.join(BASE_DIR, "profile_config.json")

# Exact RAM / MantOS_Voice_Studio.py Fluent Dark Studio Palette
STUDIO = {
    "bg_app": "#070D19",
    "bg_surface": "#0F172A",
    "bg_card": "#111C33",
    "bg_input": "#0B1222",
    "border": "#1E293B",
    "border_accent": "#334155",
    "text_main": "#F8FAFC",
    "text_sub": "#CBD5E1",
    "text_muted": "#94A3B8",
    "text_dim": "#64748B",
    "blue": "#2563EB",
    "cyan": "#38BDF8",
    "green": "#10B981",
    "amber": "#FBBF24",
    "purple": "#A78BFA",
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
    headers = {"User-Agent": "MantOS-Profile-Studio"}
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

    # Active Stack breakdown across all own non-fork public repos by primary language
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


def _studio_header(w: int, title: str, right_badge: str, logo_b64: str) -> str:
    logo_el = f'<image href="{logo_b64}" x="16" y="10" width="20" height="20"/>' if logo_b64 else ""
    return f"""
  <path d="M8 0 H{w-8} A8 8 0 0 1 {w} 8 V40 H0 V8 A8 8 0 0 1 8 0 Z" fill="{STUDIO['bg_surface']}"/>
  <line x1="0" y1="40" x2="{w}" y2="40" stroke="{STUDIO['border']}" stroke-width="1"/>
  {logo_el}
  <text x="44" y="25" class="hdrTitle">{esc(title)}</text>
  <rect x="{w - 178}" y="9" width="162" height="22" rx="4" fill="{STUDIO['bg_input']}" stroke="{STUDIO['border_accent']}" stroke-width="1"/>
  <circle cx="{w - 165}" cy="20" r="3" fill="{STUDIO['green']}"/>
  <text x="{w - 155}" y="24" class="hdrBadge">{esc(right_badge)}</text>"""


def _typing_tspans(text: str, x: float, y: float, start_delay: float, step: float, cls: str, style_attr: str = "") -> tuple[str, float]:
    spans = []
    t = start_delay
    for ch in text:
        spans.append(f'<tspan class="ch" style="animation-delay:{t:.2f}s">{esc(ch)}</tspan>')
        t += step
    return f'<text x="{x}" y="{y}" class="{cls}" {style_attr}>{"".join(spans)}</text>', t


def build_hero_svg(cfg: dict, hd_b64: str, logo_b64: str) -> str:
    W, H = 760, 408
    hdr = _studio_header(W, "MantOS Studio  //  Portfolio", "SYSTEM ONLINE", logo_b64)

    name_txt = cfg["name"]
    role_txt = cfg["role"]
    sub1 = cfg["subtitle_line1"]
    sub2 = cfg["subtitle_line2"]
    q1 = cfg["quote_line1"]
    q2 = cfg["quote_line2"]
    phrases = cfg["phrases"][:3]

    name_sz = fit_font_size(name_txt, 412.0, 38.0, min_size=22.0, char_factor=0.58)
    role_sz = fit_font_size(role_txt, 412.0, 14.5, min_size=11.0, char_factor=0.53)

    t0 = 0.15
    name_el, t1 = _typing_tspans(name_txt, 26, 94, t0, 0.036, "heroName", f'font-size="{name_sz}px"')
    role_el, _ = _typing_tspans(role_txt, 26, 122, t1 + 0.05, 0.015, "heroRole", f'font-size="{role_sz}px"')

    phrase_els = []
    for idx, ph in enumerate(phrases):
        psz = fit_font_size("> " + ph + " |", 392.0, 13.0, min_size=10.0, char_factor=0.56)
        phrase_els.append(
            f'<text x="40" y="313" class="phrase p{idx+1}" font-size="{psz}px">&gt; {esc(ph)} <tspan class="cur">|</tspan></text>'
        )

    # Exact 3 capability tiles fitting 418px width (x=26..444) before photo frame (x=464)
    tags = [
        ("Python & Desktop", STUDIO["cyan"], 134),
        ("React & WebOS", STUDIO["blue"], 134),
        ("Local-First AI", STUDIO["green"], 134),
    ]
    tag_els = []
    tx = 26
    for lbl, col, tw in tags:
        tag_els.append(
            f'<rect x="{tx}" y="346" width="{tw}" height="28" rx="5" fill="{STUDIO["bg_card"]}" stroke="{STUDIO["border_accent"]}" stroke-width="1"/>'
            f'<rect x="{tx}" y="346" width="3" height="28" rx="1.5" fill="{col}"/>'
            f'<text x="{tx + 12}" y="364" class="tagTxt">{esc(lbl)}</text>'
        )
        tx += tw + 8

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(name_txt)} Developer Portfolio">
<title>{esc(name_txt)} — MantOS Developer Portfolio</title>
<defs>
  <linearGradient id="studioBg" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="{STUDIO['bg_app']}"/>
    <stop offset="100%" stop-color="{STUDIO['bg_surface']}"/>
  </linearGradient>
  <clipPath id="photoFrame">
    <rect x="464" y="60" width="270" height="320" rx="8"/>
  </clipPath>
</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .hdrTitle {{ font-size: 13px; font-weight: 700; fill: {STUDIO['text_main']}; letter-spacing: 0.3px; }}
  .hdrBadge {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; fill: {STUDIO['cyan']}; letter-spacing: 0.6px; }}
  .ch {{ fill-opacity: 0; animation: typeChar 0.05s linear forwards; }}
  .heroName {{ font-weight: 800; fill: {STUDIO['text_main']}; letter-spacing: -0.4px; }}
  .heroRole {{ font-weight: 600; fill: {STUDIO['cyan']}; }}
  .mottoTxt {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 13px; font-weight: 600; fill: {STUDIO['text_sub']}; }}
  .quoteTxt {{ font-size: 13.5px; font-weight: 600; fill: {STUDIO['text_main']}; }}
  .phrase {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-weight: 600; fill: {STUDIO['cyan']}; opacity: 0; }}
  .p1 {{ animation: cyclePhrase 12s linear infinite 1.8s; }}
  .p2 {{ animation: cyclePhrase 12s linear infinite 5.8s; }}
  .p3 {{ animation: cyclePhrase 12s linear infinite 9.8s; }}
  .cur {{ fill: {STUDIO['cyan']}; animation: blink 0.85s steps(2, start) infinite; }}
  .tagTxt {{ font-size: 11px; font-weight: 600; fill: {STUDIO['text_sub']}; }}
  .photoCap {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; font-weight: 600; fill: {STUDIO['text_muted']}; }}
  @keyframes typeChar {{ from {{ fill-opacity: 0; }} to {{ fill-opacity: 1; }} }}
  @keyframes cyclePhrase {{
    0%, 2% {{ opacity: 0; }}
    5%, 29% {{ opacity: 1; }}
    33%, 100% {{ opacity: 0; }}
  }}
  @keyframes blink {{ 0%, 49% {{ opacity: 1; }} 50%, 100% {{ opacity: 0; }} }}
</style>
  <rect width="{W}" height="{H}" rx="8" fill="url(#studioBg)"/>
  <rect x="0.6" y="0.6" width="{W-1.2}" height="{H-1.2}" rx="7.6" fill="none" stroke="{STUDIO['border']}" stroke-width="1.2"/>
  {hdr}

  {name_el}
  {role_el}

  <!-- Line break after "," cleanly respected -->
  <text x="26" y="154" class="mottoTxt">{esc(sub1)}</text>
  <text x="26" y="173" class="mottoTxt">{esc(sub2)}</text>

  <!-- Crisp Studio Quote Card (rx=6, no glow, no pill) -->
  <rect x="26" y="192" width="418" height="72" rx="6" fill="{STUDIO['bg_card']}" stroke="{STUDIO['border']}" stroke-width="1"/>
  <rect x="26" y="192" width="4" height="72" rx="2" fill="{STUDIO['blue']}"/>
  <text x="42" y="220" class="quoteTxt">{esc(q1)}</text>
  <text x="42" y="244" class="quoteTxt">{esc(q2)}</text>

  <!-- Terminal Rotating Focus Bar -->
  <rect x="26" y="282" width="418" height="44" rx="6" fill="{STUDIO['bg_input']}" stroke="{STUDIO['border_accent']}" stroke-width="1"/>
  {"".join(phrase_els)}

  <!-- Sharp Capability Tags -->
  {"".join(tag_els)}

  <!-- Crisp HD Real Photo Frame on RIGHT (No dot filter!) -->
  <rect x="464" y="60" width="270" height="320" rx="8" fill="{STUDIO['bg_card']}" stroke="{STUDIO['border_accent']}" stroke-width="1.1"/>
  <rect x="464" y="60" width="270" height="3.5" rx="1.8" fill="{STUDIO['cyan']}"/>
  <image href="{hd_b64}" x="466" y="68" width="266" height="275" clip-path="url(#photoFrame)" preserveAspectRatio="xMidYMin slice"/>
  <line x1="464" y1="346" x2="734" y2="346" stroke="{STUDIO['border']}" stroke-width="1"/>
  <text x="599" y="367" text-anchor="middle" class="photoCap">@{esc(cfg['username'])}  ·  Surat, India</text>
</svg>
"""


def build_projects_svg(cfg: dict, data: dict, logo_b64: str) -> str:
    """Featured MantOS & Open-Source Software in crisp 2x2 sharp studio cards."""
    W, H = 760, 386
    hdr = _studio_header(W, "Featured Software & Repositories", f"{data['public_repos']} PUBLIC REPOS", logo_b64)

    lang_colors = {
        "Python": STUDIO["cyan"],
        "JavaScript": STUDIO["amber"],
        "TypeScript": STUDIO["blue"],
        "HTML": "#F472B6",
        "CSS": STUDIO["purple"],
    }

    cards = []
    positions = [(24, 58), (390, 58), (24, 214), (390, 214)]
    for idx, repo in enumerate(data["top_repos"][:4]):
        rx, ry = positions[idx]
        rname = repo["name"]
        rname_sz = fit_font_size(rname, 220.0, 16.5, min_size=13.0, char_factor=0.58)
        desc_lines = wrap_text(repo.get("description") or f"{rname} project", max_chars=44, max_lines=2)
        lang = repo.get("language") or "Code"
        lcol = lang_colors.get(lang, STUDIO["cyan"])
        stars = repo.get("stargazers_count", 0)
        forks = repo.get("forks_count", 0)
        updated = str(repo.get("pushed_at", ""))[:10]

        desc_svg = "".join(
            f'<text x="{rx+18}" y="{ry+62+li*18}" class="repoDesc">{esc(ln)}</text>'
            for li, ln in enumerate(desc_lines)
        )
        cards.append(f"""
  <g>
    <rect x="{rx}" y="{ry}" width="346" height="142" rx="6" fill="{STUDIO['bg_card']}" stroke="{STUDIO['border']}" stroke-width="1"/>
    <rect x="{rx}" y="{ry}" width="346" height="3" rx="1.5" fill="{lcol}"/>
    <text x="{rx+18}" y="{ry+32}" class="repoTitle" font-size="{rname_sz}px">{esc(rname)}</text>
    <rect x="{rx+278}" y="{ry+16}" width="52" height="20" rx="4" fill="{STUDIO['bg_input']}" stroke="{STUDIO['border']}" stroke-width="0.9"/>
    <text x="{rx+304}" y="{ry+30}" text-anchor="middle" class="langBadge">{esc(lang[:8])}</text>
    {desc_svg}
    <line x1="{rx+18}" y1="{ry+104}" x2="{rx+328}" y2="{ry+104}" stroke="{STUDIO['border']}" stroke-width="1"/>
    <path d="M{rx+22} {ry+117} L{rx+24} {ry+121} L{rx+28} {ry+122} L{rx+25} {ry+124.5} L{rx+26} {ry+128.5} L{rx+22} {ry+126.5} L{rx+18} {ry+128.5} L{rx+19} {ry+124.5} L{rx+16} {ry+122} L{rx+20} {ry+121} Z" fill="{STUDIO['amber']}"/>
    <text x="{rx+34}" y="{ry+127}" class="repoMeta">{stars}</text>
    <text x="{rx+66}" y="{ry+127}" class="repoMeta">Forks: {forks}</text>
    <text x="{rx+328}" y="{ry+127}" text-anchor="end" class="repoDate">Updated {esc(updated)}</text>
  </g>""")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Featured Software Repositories">
<title>{esc(cfg['name'])} — Featured Software</title>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .hdrTitle {{ font-size: 13px; font-weight: 700; fill: {STUDIO['text_main']}; }}
  .hdrBadge {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; fill: {STUDIO['cyan']}; }}
  .repoTitle {{ font-weight: 700; fill: {STUDIO['text_main']}; }}
  .langBadge {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10px; font-weight: 700; fill: {STUDIO['cyan']}; }}
  .repoDesc {{ font-size: 12.2px; fill: {STUDIO['text_sub']}; }}
  .repoMeta {{ font-size: 11.5px; font-weight: 600; fill: {STUDIO['text_muted']}; }}
  .repoDate {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; fill: {STUDIO['text_dim']}; }}
</style>
  <rect width="{W}" height="{H}" rx="8" fill="{STUDIO['bg_app']}"/>
  <rect x="0.6" y="0.6" width="{W-1.2}" height="{H-1.2}" rx="7.6" fill="none" stroke="{STUDIO['border']}" stroke-width="1.2"/>
  {hdr}
  {"".join(cards)}
</svg>
"""


def build_stats_svg(cfg: dict, data: dict, logo_b64: str) -> str:
    """Clean Telemetry & Active Engineering Stack panel (Zero glow, zero pills)."""
    W, H = 760, 356
    hdr = _studio_header(W, "Engineering Telemetry & Active Stack", "DAILY SYNC", logo_b64)

    contrib_30 = sum(v for _, v in data["daily_contrib"])
    kpis = [
        ("PUBLIC REPOS", data["public_repos"], STUDIO["cyan"]),
        ("1Y CONTRIBUTIONS", data["yearly_contrib"], STUDIO["green"]),
        ("30D ACTIVITY", contrib_30, STUDIO["blue"]),
        ("FOLLOWERS", data["followers"], STUDIO["purple"]),
    ]
    kpi_els = []
    for i, (lbl, val, col) in enumerate(kpis):
        kx = 24 + i * 181
        kpi_els.append(f"""
  <g>
    <rect x="{kx}" y="58" width="169" height="68" rx="6" fill="{STUDIO['bg_card']}" stroke="{STUDIO['border']}" stroke-width="1"/>
    <rect x="{kx}" y="58" width="169" height="3" rx="1.5" fill="{col}"/>
    <text x="{kx+14}" y="82" class="kpiLbl">{lbl}</text>
    <text x="{kx+14}" y="112" class="kpiVal">{val}</text>
  </g>""")

    # Left Chart: 30-Day Contributions Line Chart
    cx, cy, cw, ch = 24, 142, 396, 192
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
        grid_els.append(f'<line x1="{cx+pad_l}" y1="{gy}" x2="{cx+cw-pad_r}" y2="{gy}" stroke="{STUDIO["border"]}" stroke-dasharray="3 4"/>')
        grid_els.append(f'<text x="{cx+pad_l-7}" y="{gy+4}" text-anchor="end" class="axisTxt">{gval}</text>')

    # Right Panel: Active Languages Breakdown (Top 15 recently pushed repos)
    rx, ry, rw, rh = 436, 142, 300, 192
    langs = data["recent_langs"][:4]
    total_r = max(1, data["recent_total"])
    bar_colors = [STUDIO["cyan"], STUDIO["blue"], STUDIO["green"], STUDIO["amber"]]
    lang_bars = []
    for idx, (lg, cnt) in enumerate(langs):
        by = ry + 54 + idx * 32
        pct = round((cnt / total_r) * 100)
        bw = max(8, round((cnt / total_r) * 264))
        col = bar_colors[idx % len(bar_colors)]
        lang_bars.append(
            f'<text x="{rx+18}" y="{by}" class="langName">{esc(lg)}</text>'
            f'<text x="{rx+rw-18}" y="{by}" text-anchor="end" class="langPct">{cnt} repos ({pct}%)</text>'
            f'<rect x="{rx+18}" y="{by+6}" width="264" height="7" rx="3" fill="{STUDIO["bg_input"]}"/>'
            f'<rect x="{rx+18}" y="{by+6}" width="{bw}" height="7" rx="3" fill="{col}"/>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="GitHub Telemetry and Active Stack">
<title>{esc(cfg['name'])} — Engineering Telemetry</title>
<defs>
  <linearGradient id="areaFill" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" stop-color="{STUDIO['cyan']}" stop-opacity="0.32"/>
    <stop offset="100%" stop-color="{STUDIO['cyan']}" stop-opacity="0"/>
  </linearGradient>
</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .hdrTitle {{ font-size: 13px; font-weight: 700; fill: {STUDIO['text_main']}; }}
  .hdrBadge {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; fill: {STUDIO['cyan']}; }}
  .kpiLbl {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10px; font-weight: 700; fill: {STUDIO['text_muted']}; letter-spacing: 0.6px; }}
  .kpiVal {{ font-size: 25px; font-weight: 800; fill: {STUDIO['text_main']}; }}
  .panelTitle {{ font-size: 13.5px; font-weight: 700; fill: {STUDIO['text_main']}; }}
  .panelSub {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; font-weight: 600; fill: {STUDIO['cyan']}; }}
  .axisTxt {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10px; fill: {STUDIO['text_dim']}; }}
  .langName {{ font-size: 12px; font-weight: 600; fill: {STUDIO['text_sub']}; }}
  .langPct {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; fill: {STUDIO['text_muted']}; }}
  .drawLine {{ stroke-dasharray: 1200; stroke-dashoffset: 1200; animation: draw 1.8s ease-out 0.2s forwards; }}
  @keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
</style>
  <rect width="{W}" height="{H}" rx="8" fill="{STUDIO['bg_app']}"/>
  <rect x="0.6" y="0.6" width="{W-1.2}" height="{H-1.2}" rx="7.6" fill="none" stroke="{STUDIO['border']}" stroke-width="1.2"/>
  {hdr}
  {"".join(kpi_els)}

  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="6" fill="{STUDIO['bg_card']}" stroke="{STUDIO['border']}"/>
  <text x="{cx+16}" y="{cy+25}" class="panelTitle">30-Day Contributions</text>
  <text x="{cx+cw-16}" y="{cy+25}" text-anchor="end" class="panelSub">{contrib_30} total</text>
  {"".join(grid_els)}
  <path d="{area_d}" fill="url(#areaFill)"/>
  <path class="drawLine" d="{path_d}" fill="none" stroke="{STUDIO['cyan']}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="{pts[-1][0]}" cy="{pts[-1][1]}" r="3.8" fill="{STUDIO['cyan']}"/>
  <text x="{cx+pad_l}" y="{cy+ch-9}" class="axisTxt">{esc(series[0][0][5:] if series else '')}</text>
  <text x="{cx+pad_l+pw/2}" y="{cy+ch-9}" text-anchor="middle" class="axisTxt">{esc(series[len(series)//2][0][5:] if series else '')}</text>
  <text x="{cx+cw-pad_r}" y="{cy+ch-9}" text-anchor="end" class="axisTxt">{esc(series[-1][0][5:] if series else '')}</text>

  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="6" fill="{STUDIO['bg_card']}" stroke="{STUDIO['border']}"/>
  <text x="{rx+18}" y="{ry+25}" class="panelTitle">Repos by Language ({total_r})</text>
  {"".join(lang_bars)}
</svg>
"""


def build_footer_svg(cfg: dict, logo_b64: str) -> str:
    """Crisp non-blurred Studio Footer Bar matching RAM / MantOS_Voice_Studio."""
    W, H = 760, 58
    logo_el = f'<image href="{logo_b64}" x="18" y="18" width="22" height="22"/>' if logo_b64 else ""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Footer">
<title>{esc(cfg['name'])} — MantOS Portfolio Footer</title>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .ftLeft {{ font-size: 13px; font-weight: 700; fill: {STUDIO['text_main']}; }}
  .ftMid {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; fill: {STUDIO['cyan']}; }}
  .ftRight {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; fill: {STUDIO['text_muted']}; }}
</style>
  <rect width="{W}" height="{H}" rx="8" fill="{STUDIO['bg_surface']}"/>
  <rect x="0.6" y="0.6" width="{W-1.2}" height="{H-1.2}" rx="7.6" fill="none" stroke="{STUDIO['border']}" stroke-width="1.2"/>
  <rect x="0" y="12" width="3.5" height="34" rx="1.5" fill="{STUDIO['blue']}"/>
  {logo_el}
  <text x="50" y="34" class="ftLeft">{esc(cfg['name'])}</text>
  <text x="166" y="34" class="ftMid">mantos.in  ·  @{esc(cfg['username'])}</text>
  <text x="{W-20}" y="34" text-anchor="end" class="ftRight">Surat, India  ·  Auto-updated daily</text>
</svg>
"""


def write_readme(cfg: dict):
    links = cfg["links"]
    badges = [
        f'<a href="{esc(links["mantos"])}"><img src="https://img.shields.io/badge/MantOS-mantos.in-2563EB?style=flat-square&labelColor=0F172A&logo=windows&logoColor=38BDF8" alt="MantOS"/></a>',
        f'<a href="{esc(links["linkedin"])}"><img src="https://img.shields.io/badge/LinkedIn-mantrariziya-2563EB?style=flat-square&labelColor=0F172A&logo=linkedin&logoColor=38BDF8" alt="LinkedIn"/></a>',
        f'<a href="{esc(links["instagram"])}"><img src="https://img.shields.io/badge/Instagram-%40rmantra.pvt-2563EB?style=flat-square&labelColor=0F172A&logo=instagram&logoColor=38BDF8" alt="Instagram"/></a>',
        f'<a href="{esc(links["email"])}"><img src="https://img.shields.io/badge/Email-riziyamantra%40gmail.com-2563EB?style=flat-square&labelColor=0F172A&logo=gmail&logoColor=38BDF8" alt="Email"/></a>',
        f'<a href="{esc(links["github"])}"><img src="https://img.shields.io/badge/GitHub-%40{esc(cfg["username"])}-2563EB?style=flat-square&labelColor=0F172A&logo=github&logoColor=38BDF8" alt="GitHub"/></a>',
    ]
    md = f"""<div align="center">
  <img src="assets/hero.svg" width="100%" alt="{esc(cfg['name'])} MantOS Developer Portfolio" />
  <br/><br/>
  <img src="assets/projects.svg" width="100%" alt="Featured Software Repositories" />
  <br/><br/>
  <img src="assets/stats.svg" width="100%" alt="Engineering Telemetry and Stack" />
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

    print(f"[OK] Validated all {len(svg_files)} sharp MantOS Studio SVGs (zero blur, zero dots, zero Premium IT Park)")


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    hd_b64 = ensure_hd_portrait()
    logo_b64 = _get_logo_b64()
    data = fetch_github_data(cfg["username"])

    for legacy in ("about.svg", "section_about.svg", "section_stats.svg", "divider.svg",
                   "portrait_rgba.webp", "portrait_face.webp", "portrait_dots.json"):
        lp = os.path.join(ASSETS_DIR, legacy)
        if os.path.isfile(lp):
            os.remove(lp)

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
