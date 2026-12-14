#!/usr/bin/env python3
"""Animated GitHub Profile README & SVG Generator (Pure CSS @keyframes, Zero SMIL/JS)."""

import base64
from collections import deque
from datetime import datetime, timedelta, timezone
import html
import json
import math
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CONFIG_PATH = os.path.join(BASE_DIR, "profile_config.json")

THEMES = {
    "mantos": {
        "bg0": "#030912",
        "bg1": "#041624",
        "bg2": "#062A3E",
        "blob1": "#06B6D4",
        "blob2": "#10B981",
        "blob3": "#A855F7",
        "accent": "#22D3EE",
        "accent_bright": "#ECFEFF",
        "accent_soft": "#0891B2",
        "card_bg": "rgba(2, 6, 23, 0.84)",
        "card_border": "rgba(30, 41, 59, 0.95)",
        "glow_border": "rgba(6, 182, 212, 0.34)",
        "win_bar": "#0F172A",
        "text_main": "#F8FAFC",
        "text_sub": "#CBD5E1",
        "text_muted": "#94A3B8",
        "tint_rgb": [62.0, 205.0, 235.0],
        "badge_hex": "0891B2",
        # 3 color-blind-safe chart colours harmonizing with mantos.in RoleBadges (Cyan, Purple, Amber)
        "chart": ["#22D3EE", "#C084FC", "#FBBF24", "#64748B"],
    },
    "lavender": {
        "bg0": "#090613",
        "bg1": "#130D28",
        "bg2": "#1D133E",
        "blob1": "#7C3AED",
        "blob2": "#A78BFA",
        "blob3": "#6366F1",
        "accent": "#C4B5FD",
        "accent_bright": "#EDE9FE",
        "accent_soft": "#8B5CF6",
        "card_bg": "rgba(22, 16, 46, 0.72)",
        "card_border": "rgba(196, 181, 253, 0.24)",
        "text_main": "#F5F3FF",
        "text_sub": "#DDD6FE",
        "text_muted": "#A78BFA",
        "tint_rgb": [196.0, 174.0, 255.0],
        "badge_hex": "8B5CF6",
        # 3 color-blind-safe chart colours (Violet, Sky Cyan, Warm Amber)
        "chart": ["#A78BFA", "#38BDF8", "#FBBF24", "#64748B"],
    },
    "teal": {
        "bg0": "#041014",
        "bg1": "#082026",
        "bg2": "#0D333B",
        "blob1": "#0D9488",
        "blob2": "#2DD4BF",
        "blob3": "#0284C7",
        "accent": "#5EEAD4",
        "accent_bright": "#CCFBF1",
        "accent_soft": "#14B8A6",
        "card_bg": "rgba(10, 32, 38, 0.72)",
        "card_border": "rgba(94, 234, 212, 0.24)",
        "text_main": "#F0FDFA",
        "text_sub": "#CCFBF1",
        "text_muted": "#5EEAD4",
        "tint_rgb": [130.0, 238.0, 224.0],
        "badge_hex": "14B8A6",
        "chart": ["#2DD4BF", "#60A5FA", "#FBBF24", "#64748B"],
    },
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
    # Append remaining words cleanly and truncate if needed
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
    """Cut subject out cleanly from plain OR sticker-outlined backdrop."""
    W, H = img_rgb.size
    arr = np.array(img_rgb, dtype=np.float32)

    # Detect if image has white sticker outline separating subject from border background
    is_white_ring = (arr[:, :, 0] > 232) & (arr[:, :, 1] > 232) & (arr[:, :, 2] > 232)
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
        fg_img = Image.fromarray((fg * 255).astype(np.uint8), mode="L").filter(ImageFilter.MinFilter(7))
    else:
        # Plain backdrop thresholding from top/side border color median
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

    # Fill interior holes via exterior flood fill on inverted mask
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

    # Keep largest connected component to drop detached specks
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
    return Image.fromarray(clean, mode="L").filter(ImageFilter.GaussianBlur(1.5))


def ensure_portrait_assets(theme: dict) -> tuple[str, str, list]:
    """Ensure portrait_rgba.webp, portrait_face.webp, and portrait_dots.json exist."""
    os.makedirs(ASSETS_DIR, exist_ok=True)
    rgba_path = os.path.join(ASSETS_DIR, "portrait_rgba.webp")
    face_path = os.path.join(ASSETS_DIR, "portrait_face.webp")
    dots_path = os.path.join(ASSETS_DIR, "portrait_dots.json")
    me_path = os.path.join(BASE_DIR, "me.jpg")

    need_regen = not (os.path.isfile(rgba_path) and os.path.isfile(face_path) and os.path.isfile(dots_path))
    if os.path.isfile(me_path) and (need_regen or os.path.getmtime(me_path) > os.path.getmtime(rgba_path)):
        img = Image.open(me_path).convert("RGB").resize((512, 512), Image.LANCZOS)
        alpha_img = _cutout_subject(img)
        out_size = 420
        rgba_src = img.resize((out_size, out_size), Image.LANCZOS).convert("RGBA")
        a_small = alpha_img.resize((out_size, out_size), Image.LANCZOS)
        src_arr = np.array(rgba_src, dtype=np.float32)
        a_arr = np.array(a_small, dtype=np.float32) / 255.0

        tint_rgb = np.array(theme["tint_rgb"], dtype=np.float32)
        rim_blur = np.array(a_small.filter(ImageFilter.GaussianBlur(10)), dtype=np.float32) / 255.0
        rim_band = np.clip(rim_blur - a_arr * 0.7, 0.0, 1.0)

        canvas = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
        glow_arr = np.zeros((out_size, out_size, 4), dtype=np.uint8)
        glow_arr[:, :, 0] = int(tint_rgb[0])
        glow_arr[:, :, 1] = int(tint_rgb[1])
        glow_arr[:, :, 2] = int(tint_rgb[2])
        glow_arr[:, :, 3] = np.clip(rim_band * 150.0, 0, 255).astype(np.uint8)
        canvas = Image.alpha_composite(canvas, Image.fromarray(glow_arr, "RGBA"))

        dot_layer = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(dot_layer)
        spacing = 4.6
        dy_step = spacing * math.sqrt(3) / 2.0
        row, y = 0, 2.0
        while y < out_size - 2:
            x = 2.0 + ((spacing / 2.0) if (row % 2 == 1) else 0.0)
            while x < out_size - 2:
                ix, iy = int(round(x)), int(round(y))
                af = float(a_arr[iy, ix])
                if af > 0.15:
                    rgb = src_arr[iy, ix, :3]
                    lum = float((0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0)
                    blended = rgb * 0.72 + tint_rgb * (0.28 * (0.4 + 0.6 * lum))
                    rad = spacing * (0.34 + 0.22 * (0.35 + 0.65 * lum))
                    draw.ellipse(
                        (x - rad, y - rad, x + rad, y + rad),
                        fill=(int(np.clip(blended[0], 0, 255)), int(np.clip(blended[1], 0, 255)),
                              int(np.clip(blended[2], 0, 255)), int(np.clip(af * 255, 0, 255))),
                    )
                x += spacing
            y += dy_step
            row += 1

        bloom = dot_layer.filter(ImageFilter.GaussianBlur(4.5))
        bloom_arr = np.array(bloom, dtype=np.float32)
        bloom_arr[:, :, 3] *= 0.42
        canvas = Image.alpha_composite(canvas, Image.fromarray(bloom_arr.astype(np.uint8), "RGBA"))
        canvas = Image.alpha_composite(canvas, dot_layer)
        c_arr = np.array(canvas, dtype=np.float32)
        fade_start = int(out_size * 0.84)
        for yy in range(fade_start, out_size):
            t = 1.0 - (yy - fade_start) / max(1, out_size - fade_start)
            c_arr[yy, :, 3] *= (t ** 1.35)
        Image.fromarray(c_arr.astype(np.uint8), "RGBA").save(rgba_path, "WEBP", quality=92, method=6)

        face_rgba = np.dstack([src_arr[:, :, :3], (a_arr * 255)]).astype(np.uint8)
        Image.fromarray(face_rgba, "RGBA").crop((92, 12, 328, 260)).resize((180, 190), Image.LANCZOS).save(
            face_path, "WEBP", quality=92, method=6
        )

        # Generate 6,000-9,000 coarser hero intro dots
        dots = []
        c_spacing = 3.55
        c_dy = c_spacing * math.sqrt(3) / 2.0
        row, y = 0, 3.0
        while y < out_size - 3:
            x = 3.0 + ((c_spacing / 2.0) if (row % 2 == 1) else 0.0)
            while x < out_size - 3:
                ix, iy = int(round(x)), int(round(y))
                af = float(a_arr[iy, ix])
                if af > 0.25 and iy < out_size - 10:
                    rgb = src_arr[iy, ix, :3]
                    lum = float((0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0)
                    blended = rgb * 0.65 + tint_rgb * 0.35
                    col = f"#{int(np.clip(blended[0],0,255)):02x}{int(np.clip(blended[1],0,255)):02x}{int(np.clip(blended[2],0,255)):02x}"
                    rad = round(1.15 + 0.95 * lum, 2)
                    dots.append([round(float(x), 1), round(float(y), 1), rad, col])
                x += c_spacing
            y += c_dy
            row += 1
        with open(dots_path, "w", encoding="utf-8") as fh:
            json.dump(dots, fh, separators=(",", ":"))

    with open(rgba_path, "rb") as f:
        rgba_b64 = "data:image/webp;base64," + base64.b64encode(f.read()).decode("ascii")
    with open(face_path, "rb") as f:
        face_b64 = "data:image/webp;base64," + base64.b64encode(f.read()).decode("ascii")
    with open(dots_path, "r", encoding="utf-8") as f:
        dots = json.load(f)
    return rgba_b64, face_b64, dots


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
    headers = {"User-Agent": "MantOS-Profile-Makeover"}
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
    total_stars = sum(int(r.get("stargazers_count", 0)) for r in own_repos)
    total_forks = sum(int(r.get("forks_count", 0)) for r in own_repos)
    followers = int(user_info.get("followers", 0))
    public_repos_count = len(own_repos)

    # Top 4 repos: most-starred first, tie-broken by most recently pushed
    top_repos = sorted(
        own_repos,
        key=lambda r: (int(r.get("stargazers_count", 0)), str(r.get("pushed_at", ""))),
        reverse=True,
    )[:4]

    # Fill missing repo descriptions from README if any lack description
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

    # Contributions + language bytes via GraphQL if token present, else REST
    lang_bytes: dict[str, int] = {}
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
                repositories(first: 100, ownerAffiliations: OWNER, isFork: false, privacy: PUBLIC) {
                  nodes {
                    name
                    languages(first: 10, orderBy: {field: SIZE, direction: DESC}) {
                      edges { size node { name } }
                    }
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
            u_node = gdata["data"]["user"]
            cal = u_node["contributionsCollection"]["contributionCalendar"]
            yearly_contrib = int(cal["totalContributions"])
            days = [d for w in cal["weeks"] for d in w["contributionDays"]]
            daily_contrib = [(d["date"], int(d["contributionCount"])) for d in days[-30:]]
            for repo_node in u_node["repositories"]["nodes"]:
                for edge in repo_node["languages"]["edges"]:
                    lname = edge["node"]["name"]
                    lang_bytes[lname] = lang_bytes.get(lname, 0) + int(edge["size"])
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

    if not lang_bytes:
        for r in own_repos[:30]:
            try:
                lb = _http_json(f"https://api.github.com/repos/{username}/{r['name']}/languages", headers)
                for k, v in lb.items():
                    lang_bytes[k] = lang_bytes.get(k, 0) + int(v)
            except Exception:
                if r.get("language"):
                    lang_bytes[r["language"]] = lang_bytes.get(r["language"], 0) + max(1, int(r.get("size", 1))) * 1024

    # Cumulative forks over last 30 days
    today_dt = datetime.now(timezone.utc).date()
    day_keys = [d for d, _ in daily_contrib] if daily_contrib else [(today_dt - timedelta(days=i)).isoformat() for i in range(29, -1, -1)]
    cum_forks = [(d, total_forks) for d in day_keys]

    star_slices = sorted(
        [(r["name"], int(r.get("stargazers_count", 0))) for r in own_repos if int(r.get("stargazers_count", 0)) > 0],
        key=lambda x: x[1],
        reverse=True,
    )

    return {
        "total_stars": total_stars,
        "total_forks": total_forks,
        "followers": followers,
        "yearly_contrib": yearly_contrib,
        "public_repos": public_repos_count,
        "top_repos": top_repos,
        "daily_contrib": daily_contrib,
        "cum_forks": cum_forks,
        "lang_bytes": sorted(lang_bytes.items(), key=lambda x: x[1], reverse=True),
        "star_slices": star_slices,
    }


def _backdrop_layer(w: int, h: int, theme: dict, seed: int = 42) -> tuple[str, str]:
    """Return (<defs>, <g class='backdrop'>) with aurora blobs, faint dot grid, bokeh, twinkling stars."""
    rng = np.random.default_rng(seed)
    defs = f"""
  <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="{theme['bg0']}"/>
    <stop offset="55%" stop-color="{theme['bg1']}"/>
    <stop offset="100%" stop-color="{theme['bg2']}"/>
  </linearGradient>
  <radialGradient id="blobA" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{theme['blob1']}" stop-opacity="0.34"/>
    <stop offset="100%" stop-color="{theme['blob1']}" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="blobB" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{theme['blob2']}" stop-opacity="0.24"/>
    <stop offset="100%" stop-color="{theme['blob2']}" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="blobC" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{theme['blob3']}" stop-opacity="0.22"/>
    <stop offset="100%" stop-color="{theme['blob3']}" stop-opacity="0"/>
  </radialGradient>
  <pattern id="dotGrid" width="24" height="24" patternUnits="userSpaceOnUse">
    <circle cx="12" cy="12" r="0.9" fill="{theme['accent']}" fill-opacity="0.14"/>
  </pattern>
  <filter id="softGlow" x="-20%" y="-20%" width="140%" height="140%">
    <feGaussianBlur stdDeviation="2.4" result="blur"/>
    <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>"""

    bokeh = []
    for _ in range(14):
        bx = round(float(rng.uniform(30, w - 30)), 1)
        by = round(float(rng.uniform(25, h - 25)), 1)
        br = round(float(rng.uniform(10, 34)), 1)
        op = round(float(rng.uniform(0.04, 0.11)), 3)
        bokeh.append(f'<circle cx="{bx}" cy="{by}" r="{br}" fill="{theme["accent"]}" fill-opacity="{op}"/>')

    stars = []
    for i in range(28):
        sx = round(float(rng.uniform(18, w - 18)), 1)
        sy = round(float(rng.uniform(18, h - 18)), 1)
        sr = round(float(rng.uniform(0.9, 2.0)), 2)
        dur = round(float(rng.uniform(2.6, 5.4)), 2)
        del_s = round(float(rng.uniform(0.0, 3.2)), 2)
        stars.append(
            f'<circle class="star" cx="{sx}" cy="{sy}" r="{sr}" fill="{theme["accent_bright"]}" '
            f'style="animation-duration:{dur}s;animation-delay:{del_s}s"/>'
        )

    body = f"""
  <rect width="{w}" height="{h}" rx="18" fill="url(#bgGrad)"/>
  <rect width="{w}" height="{h}" rx="18" fill="url(#dotGrid)"/>
  <ellipse class="aurora1" cx="{int(w*0.22)}" cy="{int(h*0.28)}" rx="{int(w*0.36)}" ry="{int(h*0.42)}" fill="url(#blobA)"/>
  <ellipse class="aurora2" cx="{int(w*0.78)}" cy="{int(h*0.64)}" rx="{int(w*0.34)}" ry="{int(h*0.46)}" fill="url(#blobB)"/>
  <ellipse class="aurora1" cx="{int(w*0.52)}" cy="{int(h*0.18)}" rx="{int(w*0.28)}" ry="{int(h*0.32)}" fill="url(#blobC)"/>
  <g>{"".join(bokeh)}</g>
  <g>{"".join(stars)}</g>
  <rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="17.5" fill="none" stroke="{theme['card_border']}" stroke-width="1.2"/>"""
    return defs, body


def _typing_tspans(text: str, x: float, y: float, start_delay: float, step: float, cls: str, style_attr: str = "") -> tuple[str, float]:
    spans = []
    t = start_delay
    for ch in text:
        spans.append(f'<tspan class="ch" style="animation-delay:{t:.2f}s">{esc(ch)}</tspan>')
        t += step
    el = f'<text x="{x}" y="{y}" class="{cls}" {style_attr}>{"".join(spans)}</text>'
    return el, t


def _get_logo_b64() -> str:
    lp = os.path.join(ASSETS_DIR, "mantos_logo.webp")
    if os.path.isfile(lp):
        with open(lp, "rb") as f:
            return "data:image/webp;base64," + base64.b64encode(f.read()).decode("ascii")
    return ""


def _mac_window_chrome(x: int, y: int, w: int, h: int, title: str, theme: dict, clip_id: str) -> str:
    """Render an authentic MantOS WebOS MacWindow frame with traffic lights."""
    win_bar = theme.get("win_bar", "#0F172A")
    gborder = theme.get("glow_border", theme["card_border"])
    return f"""
  <clipPath id="{clip_id}">
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16"/>
  </clipPath>
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{theme['card_bg']}" stroke="{gborder}" stroke-width="1.2"/>
    <g clip-path="url(#{clip_id})">
      <rect x="{x}" y="{y}" width="{w}" height="32" fill="{win_bar}" fill-opacity="0.96"/>
      <line x1="{x}" y1="{y+32}" x2="{x+w}" y2="{y+32}" stroke="{theme['card_border']}" stroke-width="1"/>
    </g>
    <circle cx="{x+18}" cy="{y+16}" r="5.5" fill="#FF5F56"/>
    <circle cx="{x+36}" cy="{y+16}" r="5.5" fill="#FFBD2E"/>
    <circle cx="{x+54}" cy="{y+16}" r="5.5" fill="#27C93F"/>
    <text x="{x + w/2}" y="{y+20}" text-anchor="middle" class="winTitle">{esc(title)}</text>
  </g>"""


def build_hero_svg(cfg: dict, theme: dict, rgba_b64: str, dots: list, logo_b64: str = "") -> str:
    W, H = 1000, 480
    defs, bg = _backdrop_layer(W, H, theme, seed=101)

    # Portrait slot on the RIGHT inside MacWindow (x=578..958, y=82..462 -> 380x380, source 420x420)
    px_off, py_off = 578.0, 82.0
    scale = 380.0 / 420.0
    rng = np.random.default_rng(7)
    dot_els = []
    for dx_raw, dy_raw, r_raw, col in dots:
        cx = round(px_off + dx_raw * scale, 1)
        cy = round(py_off + dy_raw * scale, 1)
        rad = round(max(1.0, r_raw * scale), 2)
        ox = round(float(rng.uniform(-760, 180)), 1)
        oy = round(float(rng.uniform(-220, 220)), 1)
        delay = round(float(rng.uniform(0.05, 1.35)), 2)
        dot_els.append(
            f'<circle class="hd" cx="{cx}" cy="{cy}" r="{rad}" fill="{col}" '
            f'style="--ox:{ox}px;--oy:{oy}px;animation-delay:{delay}s"/>'
        )

    # Left column typography inside MacWindow (x = 42 .. 554, max width = 512px)
    max_text_w = 512.0
    name_txt = cfg["name"]
    role_txt = cfg["role"]
    extra_txt = cfg["extra"]
    tag_txt = cfg["tagline"]
    phil_txt = cfg.get("philosophy", "Concept → Experiment → Prototype → Custom Architecture")
    phrases = cfg["phrases"][:3]

    name_sz = fit_font_size(name_txt, max_text_w, 42.0, min_size=22.0, char_factor=0.60)
    role_sz = fit_font_size(role_txt, max_text_w, 16.5, min_size=12.0, char_factor=0.54)
    extra_sz = fit_font_size(extra_txt, max_text_w, 13.5, min_size=11.0, char_factor=0.53)
    tag_sz = fit_font_size(f'"{tag_txt}"', max_text_w - 44, 12.8, min_size=10.5, char_factor=0.52)
    phil_sz = fit_font_size(f"— {phil_txt}", max_text_w - 44, 11.2, min_size=9.5, char_factor=0.52)

    t0 = 0.45
    hi_el, t1 = _typing_tspans("HI, I'M", 44, 112, t0, 0.045, "hi")
    name_el, t2 = _typing_tspans(name_txt, 44, 158, t1 + 0.10, 0.052, "heroName", f'font-size="{name_sz}px"')
    role_el, t3 = _typing_tspans(role_txt, 44, 190, t2 + 0.08, 0.022, "heroRole", f'font-size="{role_sz}px"')
    extra_el, t4 = _typing_tspans(extra_txt, 44, 216, t3 + 0.08, 0.020, "heroExtra", f'font-size="{extra_sz}px"')
    tag_el, t5 = _typing_tspans(f'"{tag_txt}"', 76, 256, t4 + 0.08, 0.018, "heroTag", f'font-size="{tag_sz}px"')

    phrase_els = []
    for idx, ph in enumerate(phrases):
        psz = fit_font_size("> " + ph + " |", max_text_w - 36, 14.5, min_size=10.5, char_factor=0.56)
        phrase_els.append(
            f'<text x="58" y="340" class="phrase p{idx+1}" font-size="{psz}px">&gt; {esc(ph)} <tspan class="cur">|</tspan></text>'
        )

    topbar_logo = f'<image href="{logo_b64}" x="18" y="6" width="18" height="18"/>' if logo_b64 else ""
    win_chrome = _mac_window_chrome(18, 42, 964, 424, "MantOS WebOS — Profile.app", theme, "heroWinClip")

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(name_txt)} GitHub Hero">
<title>{esc(name_txt)} — MantOS WebOS Animated Hero</title>
<defs>{defs}
  <radialGradient id="portraitHalo" cx="50%" cy="50%" r="50%">
    <stop offset="0%" stop-color="{theme['accent']}" stop-opacity="0.34"/>
    <stop offset="68%" stop-color="{theme['blob2']}" stop-opacity="0.14"/>
    <stop offset="100%" stop-color="{theme['blob1']}" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="sweepGrad" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0"/>
    <stop offset="50%" stop-color="#FFFFFF" stop-opacity="0.28"/>
    <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>
  </linearGradient>
  <clipPath id="portraitClip">
    <rect x="578" y="82" width="380" height="380" rx="22"/>
  </clipPath>
</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  .winTitle {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; font-weight: 600; fill: {theme['text_muted']}; letter-spacing: 0.4px; }}
  .topBrand {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 800; fill: {theme['text_main']}; letter-spacing: 0.5px; }}
  .topMenu {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; font-weight: 500; fill: {theme['text_muted']}; }}
  .sysOnline {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; fill: #67E8F9; letter-spacing: 0.8px; }}
  .aurora1 {{ animation: driftA 18s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .aurora2 {{ animation: driftB 22s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .star {{ animation: twinkle 4s ease-in-out infinite; }}
  .pulseDot {{ animation: pulseSlow 2s ease-in-out infinite; }}
  .hd {{
    opacity: 0;
    animation: flyIn 2.2s cubic-bezier(0.22, 1, 0.36, 1) forwards, dotRest 0.8s ease-out 3.2s forwards;
  }}
  .portraitImg {{ opacity: 0; animation: fadePortrait 1.2s ease-out 2.5s forwards; }}
  .sweep {{ opacity: 0; animation: lightSweep 1.3s ease-in-out 2.9s forwards; }}
  .ch {{ fill-opacity: 0; animation: typeChar 0.08s linear forwards; }}
  .hi {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 700; letter-spacing: 3px; fill: {theme['accent']}; }}
  .heroName {{ font-weight: 800; fill: {theme['text_main']}; filter: url(#softGlow); letter-spacing: -0.5px; }}
  .heroRole {{ font-weight: 600; fill: {theme['text_sub']}; }}
  .heroExtra {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-weight: 600; fill: {theme['accent']}; }}
  .heroTag {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-style: italic; font-weight: 600; fill: #E2E8F0; }}
  .quoteSub {{ font-family: ui-monospace, Menlo, Consolas, monospace; fill: {theme['text_muted']}; }}
  .phrase {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 600; fill: #67E8F9; opacity: 0; }}
  .p1 {{ animation: cyclePhrase 12s linear infinite 3.6s; }}
  .p2 {{ animation: cyclePhrase 12s linear infinite 7.6s; }}
  .p3 {{ animation: cyclePhrase 12s linear infinite 11.6s; }}
  .cur {{ fill: {theme['accent']}; animation: blink 0.85s steps(2, start) infinite; }}
  .chipLabel {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; font-weight: 700; letter-spacing: 0.4px; }}
  @keyframes pulseSlow {{ 0%, 100% {{ opacity: 0.55; }} 50% {{ opacity: 1; }} }}
  @keyframes driftA {{ from {{ transform: translate(0px, 0px) scale(1); }} to {{ transform: translate(28px, 18px) scale(1.08); }} }}
  @keyframes driftB {{ from {{ transform: translate(0px, 0px) scale(1); }} to {{ transform: translate(-26px, -16px) scale(1.06); }} }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.95; }} }}
  @keyframes flyIn {{
    0% {{ opacity: 0; transform: translate(var(--ox), var(--oy)) scale(0.35); }}
    40% {{ opacity: 0.95; }}
    100% {{ opacity: 1; transform: translate(0px, 0px) scale(1); }}
  }}
  @keyframes dotRest {{ from {{ opacity: 1; }} to {{ opacity: 0.35; }} }}
  @keyframes fadePortrait {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
  @keyframes lightSweep {{
    0% {{ opacity: 0; transform: translateX(-180px); }}
    35% {{ opacity: 0.9; }}
    100% {{ opacity: 0; transform: translateX(420px); }}
  }}
  @keyframes typeChar {{ from {{ fill-opacity: 0; }} to {{ fill-opacity: 1; }} }}
  @keyframes cyclePhrase {{
    0%, 2% {{ opacity: 0; transform: translateY(4px); }}
    6%, 28% {{ opacity: 1; transform: translateY(0px); }}
    33%, 100% {{ opacity: 0; transform: translateY(-4px); }}
  }}
  @keyframes blink {{ 0%, 49% {{ opacity: 1; }} 50%, 100% {{ opacity: 0; }} }}
</style>
{bg}
  <!-- MantOS MacTopBar -->
  <path d="M18 0 H982 A18 18 0 0 1 1000 18 V30 H0 V18 A18 18 0 0 1 18 0 Z" fill="#020617" fill-opacity="0.94"/>
  <line x1="0" y1="30" x2="1000" y2="30" stroke="#1E293B" stroke-width="1"/>
  {topbar_logo}
  <text x="42" y="19" class="topBrand">MantOS</text>
  <text x="108" y="19" class="topMenu">Finder    Terminal    Projects    Telemetry</text>
  <circle class="pulseDot" cx="718" cy="15" r="3.6" fill="#22D3EE"/>
  <text x="982" y="19" text-anchor="end" class="sysOnline">SYSTEM ONLINE // ARCHITECTURE ACTIVE</text>

  {win_chrome}
  <circle cx="768" cy="272" r="185" fill="url(#portraitHalo)"/>
  <circle cx="768" cy="272" r="172" fill="none" stroke="#06B6D4" stroke-opacity="0.24" stroke-width="1"/>
  <g clip-path="url(#portraitClip)">
    <g>{"".join(dot_els)}</g>
    <image class="portraitImg" href="{rgba_b64}" x="578" y="82" width="380" height="380" preserveAspectRatio="xMidYMid meet"/>
    <rect class="sweep" x="578" y="82" width="140" height="380" fill="url(#sweepGrad)"/>
  </g>

  <!-- Mindset Quote Glass Card -->
  <rect x="44" y="232" width="510" height="62" rx="12" fill="#0B1624" fill-opacity="0.88" stroke="#1E293B" stroke-width="1.1"/>
  <path d="M62 246 L55 256 H61 L59 266 L67 254 H61 Z" fill="#FBBF24"/>
  {tag_el}
  <text x="76" y="279" class="quoteSub" font-size="{phil_sz}px">— {esc(phil_txt)}</text>

  <!-- MantraCLI Looping Terminal Bar -->
  <rect x="44" y="310" width="510" height="48" rx="12" fill="#020617" fill-opacity="0.92" stroke="#06B6D4" stroke-opacity="0.35" stroke-width="1"/>
  {hi_el}
  {name_el}
  {role_el}
  {extra_el}
  {"".join(phrase_els)}

  <!-- 3 Official RoleBadge Pills -->
  <g transform="translate(44, 382)">
    <rect width="176" height="30" rx="15" fill="#083344" fill-opacity="0.85" stroke="#06B6D4" stroke-opacity="0.55"/>
    <circle cx="16" cy="15" r="3.5" fill="#67E8F9"/>
    <text x="27" y="19" class="chipLabel" fill="#67E8F9">Full Stack Developer</text>

    <rect x="186" width="142" height="30" rx="15" fill="#022C22" fill-opacity="0.85" stroke="#10B981" stroke-opacity="0.55"/>
    <circle cx="202" cy="15" r="3.5" fill="#6EE7B7"/>
    <text x="213" y="19" class="chipLabel" fill="#6EE7B7">System Builder</text>

    <rect x="338" width="136" height="30" rx="15" fill="#3B0764" fill-opacity="0.85" stroke="#A855F7" stroke-opacity="0.55"/>
    <circle cx="354" cy="15" r="3.5" fill="#D8B4FE"/>
    <text x="365" y="19" class="chipLabel" fill="#D8B4FE">Vibe Engineer</text>
  </g>
</svg>
"""
    return svg


def build_about_svg(cfg: dict, theme: dict, face_b64: str, data: dict, logo_b64: str = "") -> str:
    W, H = 1000, 540
    defs, bg = _backdrop_layer(W, H, theme, seed=202)
    win_chrome = _mac_window_chrome(18, 14, 964, 512, "Finder — MantOS Creator Pass & Featured Repositories", theme, "aboutWinClip")

    # Swinging ID card on left inside window: x=38..324 (w=286), y=62..504 (h=442)
    id_name = cfg["name"]
    id_name_sz = fit_font_size(id_name, 240.0, 20.5, min_size=13.5, char_factor=0.58)
    id_role = cfg.get("short_role", cfg["role"])
    id_role_sz = fit_font_size(id_role, 240.0, 13.0, min_size=10.5, char_factor=0.54)
    id_extra = cfg.get("short_extra", cfg["extra"])
    id_extra_sz = fit_font_size(id_extra, 240.0, 11.8, min_size=10.0, char_factor=0.52)

    bars = []
    bx = 68
    rng = np.random.default_rng(19)
    while bx < 292:
        bw = int(rng.choice([2, 3, 4, 6]))
        bars.append(f'<rect x="{bx}" y="450" width="{bw}" height="26" rx="1" fill="#67E8F9" fill-opacity="0.72"/>')
        bx += bw + int(rng.choice([2, 3, 4]))

    lang_colors = {
        "Python": theme["chart"][0],
        "JavaScript": theme["chart"][2],
        "TypeScript": theme["chart"][1],
        "HTML": "#F472B6",
        "CSS": theme["chart"][0],
        "SCSS": "#FB7185",
    }

    cards = []
    positions = [(352, 64), (664, 64), (352, 290), (664, 290)]
    for idx, repo in enumerate(data["top_repos"][:4]):
        rx, ry = positions[idx]
        rname = repo["name"]
        rname_sz = fit_font_size(rname, 224.0, 17.5, min_size=13.0, char_factor=0.58)
        desc_lines = wrap_text(repo.get("description") or f"{rname} project", max_chars=37, max_lines=3)
        lang = repo.get("language") or "Code"
        lcol = lang_colors.get(lang, theme["accent"])
        stars = repo.get("stargazers_count", 0)
        forks = repo.get("forks_count", 0)
        updated = str(repo.get("pushed_at", ""))[:10]

        desc_svg = "".join(
            f'<text x="{rx + 22}" y="{ry + 76 + li * 20}" class="repoDesc">{esc(ln)}</text>'
            for li, ln in enumerate(desc_lines)
        )
        delay_s = round(0.15 * idx, 2)
        cards.append(f"""
  <g class="repoCard" style="animation-delay:{delay_s}s">
    <rect x="{rx}" y="{ry}" width="298" height="210" rx="14" fill="#0B1324" fill-opacity="0.90" stroke="#1E293B" stroke-width="1.1"/>
    <rect x="{rx + 20}" y="{ry + 20}" width="32" height="32" rx="9" fill="#083344" stroke="#06B6D4" stroke-opacity="0.45"/>
    <path d="M{rx+30} {ry+30} h12 v12 h-12 z M{rx+33} {ry+34} h6 M{rx+33} {ry+38} h4" stroke="#67E8F9" stroke-width="1.5" fill="none" stroke-linecap="round"/>
    <text x="{rx + 62}" y="{ry + 42}" class="repoTitle" font-size="{rname_sz}px">{esc(rname)}</text>
    {desc_svg}
    <line x1="{rx + 20}" y1="{ry + 158}" x2="{rx + 278}" y2="{ry + 158}" stroke="#1E293B" stroke-width="0.9"/>
    <circle cx="{rx + 26}" cy="{ry + 182}" r="4.5" fill="{lcol}"/>
    <text x="{rx + 36}" y="{ry + 186}" class="repoMeta">{esc(lang)}</text>
    <g transform="translate({rx + 124}, {ry + 175})">
      <path d="M6 0.8 L7.5 4.0 L11 4.5 L8.5 6.9 L9.1 10.4 L6 8.7 L2.9 10.4 L3.5 6.9 L1 4.5 L4.5 4.0 Z" fill="{theme['chart'][2]}" fill-opacity="0.9"/>
      <text x="16" y="11" class="repoMeta">{stars}</text>
    </g>
    <g transform="translate({rx + 170}, {ry + 175})">
      <circle cx="3" cy="2.5" r="1.6" fill="none" stroke="{theme['chart'][0]}" stroke-width="1.3"/>
      <circle cx="9" cy="2.5" r="1.6" fill="none" stroke="{theme['chart'][0]}" stroke-width="1.3"/>
      <circle cx="6" cy="10" r="1.6" fill="none" stroke="{theme['chart'][0]}" stroke-width="1.3"/>
      <path d="M3 4.1 V5.5 C3 6.5 6 6.5 6 7.5 V8.4 M9 4.1 V5.5 C9 6.5 6 6.5 6 7.5" fill="none" stroke="{theme['chart'][0]}" stroke-width="1.3"/>
      <text x="15" y="11" class="repoMeta">{forks}</text>
    </g>
    <text x="{rx + 278}" y="{ry + 186}" text-anchor="end" class="repoDate">{esc(updated)}</text>
  </g>""")

    id_logo_svg = f'<image href="{logo_b64}" x="62" y="84" width="20" height="20"/>' if logo_b64 else ""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="About and Featured Repositories">
<title>{esc(id_name)} — MantOS Creator Pass &amp; Top Repositories</title>
<defs>{defs}
  <clipPath id="faceClip">
    <rect x="96" y="110" width="170" height="172" rx="16"/>
  </clipPath>
</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
  .winTitle {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; font-weight: 600; fill: {theme['text_muted']}; letter-spacing: 0.4px; }}
  .aurora1 {{ animation: driftA 20s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .aurora2 {{ animation: driftB 24s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .star {{ animation: twinkle 4.2s ease-in-out infinite; }}
  .lanyardSwing {{ transform-origin: 181px 46px; animation: swing 6s ease-in-out infinite; }}
  .idHeader {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 2px; fill: {theme['accent']}; }}
  .idName {{ font-weight: 800; fill: {theme['text_main']}; }}
  .idRole {{ font-weight: 600; fill: {theme['text_sub']}; }}
  .idExtra {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-weight: 600; fill: #6EE7B7; }}
  .idCode {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; fill: {theme['accent']}; letter-spacing: 1px; }}
  .repoCard {{ opacity: 0; animation: popIn 0.7s ease-out forwards; }}
  .repoTitle {{ font-weight: 700; fill: {theme['text_main']}; }}
  .repoDesc {{ font-size: 12.6px; fill: {theme['text_sub']}; opacity: 0.92; }}
  .repoMeta {{ font-size: 11.8px; font-weight: 600; fill: {theme['text_sub']}; }}
  .repoDate {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; fill: {theme['text_muted']}; }}
  @keyframes swing {{ 0%, 100% {{ transform: rotate(-1.4deg); }} 50% {{ transform: rotate(1.4deg); }} }}
  @keyframes popIn {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: translateY(0px); }} }}
  @keyframes driftA {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(20px, 14px); }} }}
  @keyframes driftB {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(-20px, -14px); }} }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.95; }} }}
</style>
{bg}
  {win_chrome}
  <g class="lanyardSwing">
    <path d="M170 46 L176 62 L186 62 L192 46" fill="#0891B2" fill-opacity="0.65" stroke="#22D3EE" stroke-opacity="0.4"/>
    <rect x="166" y="54" width="30" height="14" rx="5" fill="#0891B2" stroke="#67E8F9" stroke-width="1"/>
    <rect x="38" y="64" width="286" height="440" rx="18" fill="#0B1324" fill-opacity="0.94" stroke="#06B6D4" stroke-opacity="0.32" stroke-width="1.2"/>
    <rect x="146" y="74" width="70" height="6" rx="3" fill="#020617" stroke="#1E293B"/>
    {id_logo_svg}
    <text x="186" y="98" text-anchor="middle" class="idHeader">MANTOS CREATOR PASS</text>
    <rect x="96" y="110" width="170" height="172" rx="16" fill="#020617" stroke="#1E293B" stroke-width="1.2"/>
    <image href="{face_b64}" x="96" y="110" width="170" height="172" clip-path="url(#faceClip)" preserveAspectRatio="xMidYMid slice"/>
    <text x="181" y="314" text-anchor="middle" class="idName" font-size="{id_name_sz}px">{esc(id_name)}</text>
    <text x="181" y="338" text-anchor="middle" class="idRole" font-size="{id_role_sz}px">{esc(id_role)}</text>
    <text x="181" y="362" text-anchor="middle" class="idExtra" font-size="{id_extra_sz}px">{esc(id_extra)}</text>
    <line x1="62" y1="386" x2="300" y2="386" stroke="#1E293B" stroke-width="0.9"/>
    <text x="181" y="412" text-anchor="middle" class="idCode">@{esc(cfg['username'])}  ·  {data['public_repos']} REPOS</text>
    <rect x="56" y="438" width="250" height="48" rx="10" fill="#020617" fill-opacity="0.8" stroke="#1E293B" stroke-width="0.8"/>
    {"".join(bars)}
  </g>
  {"".join(cards)}
</svg>
"""
    return svg


def _line_chart_svg(x: int, y: int, w: int, h: int, title: str, subtitle: str, series: list[tuple[str, int]], color: str, grad_id: str, theme: dict) -> str:
    pad_l, pad_r, pad_t, pad_b = 46, 22, 54, 34
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    vals = [v for _, v in series] or [0]
    vmax = max(1, max(vals))
    n = max(2, len(series))
    pts = []
    for i, (_, v) in enumerate(series):
        px = x + pad_l + (i / (n - 1)) * pw
        py = y + pad_t + ph - (v / vmax) * ph
        pts.append((round(px, 1), round(py, 1)))
    path_d = "M " + " L ".join(f"{px} {py}" for px, py in pts)
    area_d = path_d + f" L {pts[-1][0]} {y + pad_t + ph} L {pts[0][0]} {y + pad_t + ph} Z"

    start_d = series[0][0][5:] if series else ""
    mid_d = series[len(series) // 2][0][5:] if series else ""
    end_d = series[-1][0][5:] if series else ""

    grid_lines = []
    tick_fracs = (0.0, 1.0) if vmax < 2 else (0.0, 0.5, 1.0)
    for frac in tick_fracs:
        gy = round(y + pad_t + ph * (1.0 - frac), 1)
        gval = int(round(vmax * frac))
        grid_lines.append(f'<line x1="{x+pad_l}" y1="{gy}" x2="{x+w-pad_r}" y2="{gy}" stroke="{theme["card_border"]}" stroke-dasharray="3 4"/>')
        grid_lines.append(f'<text x="{x+pad_l-8}" y="{gy+4}" text-anchor="end" class="axisTxt">{gval}</text>')

    return f"""
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{theme['card_bg']}" stroke="{theme['card_border']}"/>
    <text x="{x+20}" y="{y+26}" class="panelTitle">{esc(title)}</text>
    <text x="{x+w-20}" y="{y+26}" text-anchor="end" class="panelSub">{esc(subtitle)}</text>
    {"".join(grid_lines)}
    <path d="{area_d}" fill="url(#{grad_id})" opacity="0.35"/>
    <path class="drawLine" d="{path_d}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="{pts[-1][0]}" cy="{pts[-1][1]}" r="4.2" fill="{color}" stroke="{theme['bg0']}" stroke-width="1.5"/>
    <text x="{x+pad_l}" y="{y+h-12}" class="axisTxt">{esc(start_d)}</text>
    <text x="{x+pad_l+pw/2}" y="{y+h-12}" text-anchor="middle" class="axisTxt">{esc(mid_d)}</text>
    <text x="{x+w-pad_r}" y="{y+h-12}" text-anchor="end" class="axisTxt">{esc(end_d)}</text>
  </g>"""


def _donut_chart_svg(x: int, y: int, w: int, h: int, title: str, items: list[tuple[str, int]], empty_label: str, theme: dict, is_bytes: bool = False) -> str:
    colors = theme["chart"]
    # Combine top 3 slices + Other (strictly 3 chart colors + muted gray Other)
    cleaned = [(k, v) for k, v in items if v > 0]
    if len(cleaned) > 3:
        top3 = cleaned[:3]
        other_sum = sum(v for _, v in cleaned[3:])
        slices = top3 + [("Other", other_sum)]
    else:
        slices = cleaned

    total = sum(v for _, v in slices)
    cx, cy, r = x + 108, y + 132, 62
    circ = 2 * math.pi * r

    rings = []
    legend = []
    if total <= 0:
        rings.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{theme["card_border"]}" stroke-width="18"/>')
        rings.append(f'<text x="{cx}" y="{cy+4}" text-anchor="middle" class="donutCenter">0</text>')
        legend.append(f'<text x="{x+208}" y="{y+128}" class="legendName">{esc(empty_label)}</text>')
    else:
        offset = 0.0
        for idx, (label, val) in enumerate(slices):
            frac = val / total
            seg = frac * circ
            col = colors[min(idx, len(colors) - 1)]
            rings.append(
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{col}" stroke-width="18" '
                f'stroke-dasharray="{seg:.2f} {circ - seg:.2f}" stroke-dashoffset="{-offset:.2f}" '
                f'transform="rotate(-90 {cx} {cy})"/>'
            )
            offset += seg
            ly = y + 86 + idx * 34
            pct = round(frac * 100, 1)
            val_txt = f"{pct}%" if is_bytes else f"{val}"
            legend.append(f'<circle cx="{x+212}" cy="{ly-4}" r="5.5" fill="{col}"/>')
            legend.append(f'<text x="{x+226}" y="{ly}" class="legendName">{esc(label[:16])}</text>')
            legend.append(f'<text x="{x+w-22}" y="{ly}" text-anchor="end" class="legendVal">{esc(val_txt)}</text>')
        center_lbl = f"{len(cleaned)} langs" if is_bytes else f"{total} ★"
        rings.append(f'<text x="{cx}" y="{cy+5}" text-anchor="middle" class="donutCenter">{esc(center_lbl)}</text>')

    return f"""
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{theme['card_bg']}" stroke="{theme['card_border']}"/>
    <text x="{x+20}" y="{y+28}" class="panelTitle">{esc(title)}</text>
    {"".join(rings)}
    {"".join(legend)}
  </g>"""


def build_stats_svg(cfg: dict, theme: dict, data: dict) -> str:
    W, H = 1000, 680
    defs, bg = _backdrop_layer(W, H, theme, seed=303)
    win_chrome = _mac_window_chrome(18, 14, 964, 652, f"Activity Monitor — @{cfg['username']} Live Telemetry", theme, "statsWinClip")

    tiles_meta = [
        ("TOTAL STARS", data["total_stars"], theme["chart"][2]),
        ("TOTAL FORKS", data["total_forks"], theme["chart"][0]),
        ("FOLLOWERS", data["followers"], theme["chart"][1]),
        ("CONTRIB (1Y)", data["yearly_contrib"], "#10B981"),
        ("PUBLIC REPOS", data["public_repos"], theme["chart"][0]),
    ]
    tiles_svg = []
    for idx, (label, val, accent_col) in enumerate(tiles_meta):
        tx = 38 + idx * 186
        tiles_svg.append(f"""
  <g>
    <rect x="{tx}" y="60" width="174" height="86" rx="14" fill="#0B1324" fill-opacity="0.92" stroke="#1E293B"/>
    <rect x="{tx}" y="60" width="174" height="3.5" rx="1.8" fill="{accent_col}" fill-opacity="0.9"/>
    <text x="{tx+16}" y="88" class="tileLbl">{label}</text>
    <text x="{tx+16}" y="126" class="tileVal">{val}</text>
  </g>""")

    contrib_sum_30 = sum(v for _, v in data["daily_contrib"])
    forks_now = data["cum_forks"][-1][1] if data["cum_forks"] else 0

    chart1 = _line_chart_svg(
        38, 162, 454, 236,
        "Daily Contributions (30d)", f"{contrib_sum_30} total",
        data["daily_contrib"], theme["chart"][0], "areaGradA", theme,
    )
    chart2 = _line_chart_svg(
        508, 162, 454, 236,
        "Cumulative Forks (30d)", f"{forks_now} total",
        data["cum_forks"], theme["chart"][1], "areaGradB", theme,
    )
    donut1 = _donut_chart_svg(
        38, 416, 454, 230,
        "Languages by Bytes", data["lang_bytes"], "No language data", theme, is_bytes=True,
    )
    donut2 = _donut_chart_svg(
        508, 416, 454, 230,
        "Stars by Repo", data["star_slices"], f"0 ★ across {data['public_repos']} repos", theme, is_bytes=False,
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="GitHub Stats Dashboard">
<title>{esc(cfg['name'])} — MantOS Activity Monitor</title>
<defs>{defs}
  <linearGradient id="areaGradA" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" stop-color="{theme['chart'][0]}" stop-opacity="0.7"/>
    <stop offset="100%" stop-color="{theme['chart'][0]}" stop-opacity="0"/>
  </linearGradient>
  <linearGradient id="areaGradB" x1="0%" y1="0%" x2="0%" y2="100%">
    <stop offset="0%" stop-color="{theme['chart'][1]}" stop-opacity="0.7"/>
    <stop offset="100%" stop-color="{theme['chart'][1]}" stop-opacity="0"/>
  </linearGradient>
</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
  .winTitle {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; font-weight: 600; fill: {theme['text_muted']}; letter-spacing: 0.4px; }}
  .aurora1 {{ animation: driftA 21s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .aurora2 {{ animation: driftB 25s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .star {{ animation: twinkle 4.5s ease-in-out infinite; }}
  .tileLbl {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 1.2px; fill: {theme['text_muted']}; }}
  .tileVal {{ font-size: 30px; font-weight: 800; fill: {theme['text_main']}; }}
  .panelTitle {{ font-size: 15px; font-weight: 700; fill: {theme['text_main']}; }}
  .panelSub {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 600; fill: {theme['accent']}; }}
  .axisTxt {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; fill: {theme['text_muted']}; }}
  .donutCenter {{ font-size: 15px; font-weight: 700; fill: {theme['text_main']}; }}
  .legendName {{ font-size: 12.5px; font-weight: 600; fill: {theme['text_sub']}; }}
  .legendVal {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 700; fill: {theme['accent_bright']}; }}
  .drawLine {{ stroke-dasharray: 1200; stroke-dashoffset: 1200; animation: draw 2.2s ease-out 0.3s forwards; }}
  @keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
  @keyframes driftA {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(18px, 14px); }} }}
  @keyframes driftB {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(-18px, -14px); }} }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.9; }} }}
</style>
{bg}
  {win_chrome}
  {"".join(tiles_svg)}
  {chart1}
  {chart2}
  {donut1}
  {donut2}
</svg>
"""
    return svg


def build_section_svg(title: str, subtitle: str, theme: dict, seed: int) -> str:
    W, H = 1000, 68
    defs, bg = _backdrop_layer(W, H, theme, seed=seed)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(title)}">
<title>{esc(title)}</title>
<defs>{defs}</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .star {{ animation: twinkle 4s ease-in-out infinite; }}
  .secT {{ font-size: 20px; font-weight: 800; fill: {theme['text_main']}; letter-spacing: 0.8px; filter: url(#softGlow); }}
  .secS {{ font-size: 12px; font-weight: 600; fill: {theme['accent']}; letter-spacing: 1.5px; }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.9; }} }}
</style>
{bg}
  <circle cx="34" cy="34" r="5" fill="{theme['accent']}"/>
  <text x="52" y="40" class="secT">{esc(title)}</text>
  <text x="966" y="39" text-anchor="end" class="secS">{esc(subtitle)}</text>
</svg>
"""


def build_divider_svg(theme: dict) -> str:
    W, H = 1000, 32
    dots = "".join(
        f'<circle cx="{80 + i*28}" cy="16" r="{round(1.0 + 0.9 * math.sin(i*0.4)**2, 2)}" fill="{theme["accent"]}" fill-opacity="{round(0.2 + 0.55 * math.sin(i*math.pi/30), 2)}"/>'
        for i in range(31)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Divider">
<title>Section Divider</title>
<defs>
  <linearGradient id="divG" x1="0%" y1="0%" x2="100%" y2="0%">
    <stop offset="0%" stop-color="{theme['accent']}" stop-opacity="0"/>
    <stop offset="50%" stop-color="{theme['accent']}" stop-opacity="0.65"/>
    <stop offset="100%" stop-color="{theme['accent']}" stop-opacity="0"/>
  </linearGradient>
</defs>
<line x1="40" y1="16" x2="960" y2="16" stroke="url(#divG)" stroke-width="1.2"/>
{dots}
</svg>
"""


def build_footer_svg(cfg: dict, theme: dict, logo_b64: str = "") -> str:
    W, H = 1000, 108
    defs, bg = _backdrop_layer(W, H, theme, seed=404)
    ft_line = f'"{cfg["tagline"]}"  —  {cfg["name"]}'
    ft_sz = fit_font_size(ft_line, 820.0, 15.0, min_size=11.0, char_factor=0.52)
    est_half_w = (len(ft_line) * ft_sz * 0.50) / 2.0
    logo_x = max(36, round(514 - est_half_w - 34))
    ft_logo_svg = f'<image href="{logo_b64}" x="{logo_x}" y="29" width="24" height="24"/>' if logo_b64 else ""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Profile Footer">
<title>{esc(cfg['name'])} — Footer</title>
<defs>{defs}</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
  .star {{ animation: twinkle 4s ease-in-out infinite; }}
  .ftMain {{ font-size: {ft_sz}px; font-weight: 700; fill: {theme['text_main']}; filter: url(#softGlow); }}
  .ftSub {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; fill: {theme['text_muted']}; }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.9; }} }}
</style>
{bg}
  {ft_logo_svg}
  <text x="514" y="47" text-anchor="middle" class="ftMain">{esc(ft_line)}</text>
  <text x="500" y="74" text-anchor="middle" class="ftSub">MantOS WebOS · mantos.in · @PremiumITPark · Surat, Gujarat · Auto-refreshed daily</text>
</svg>
"""


def write_readme(cfg: dict, theme: dict):
    bcol = theme["badge_hex"]
    links = cfg["links"]
    badges = []
    if links.get("mantos"):
        badges.append(
            f'<a href="{esc(links["mantos"])}"><img src="https://img.shields.io/badge/MantOS_WebOS-mantos.in-{bcol}?style=for-the-badge&labelColor=020617&logo=windows&logoColor=22D3EE" alt="MantOS"/></a>'
        )
    badges.extend([
        f'<a href="{esc(links["website"])}"><img src="https://img.shields.io/badge/Website-pscsrt.in-{bcol}?style=for-the-badge&labelColor=020617&logo=googlechrome&logoColor=22D3EE" alt="Website"/></a>',
        f'<a href="{esc(links["instagram"])}"><img src="https://img.shields.io/badge/Instagram-%40mantra__r__2008-{bcol}?style=for-the-badge&labelColor=020617&logo=instagram&logoColor=22D3EE" alt="Instagram"/></a>',
        f'<a href="{esc(links["email"])}"><img src="https://img.shields.io/badge/Email-riziyamantra%40gmail.com-{bcol}?style=for-the-badge&labelColor=020617&logo=gmail&logoColor=22D3EE" alt="Email"/></a>',
        f'<a href="{esc(links["github"])}"><img src="https://img.shields.io/badge/GitHub-%40{esc(cfg["username"])}-{bcol}?style=for-the-badge&labelColor=020617&logo=github&logoColor=22D3EE" alt="GitHub"/></a>',
    ])
    md = f"""<div align="center">
  <img src="assets/hero.svg" width="100%" alt="{esc(cfg['name'])} animated hero" />
  <br/><br/>
  <img src="assets/divider.svg" width="100%" alt="divider" />
  <img src="assets/section_about.svg" width="100%" alt="About and Repositories" />
  <br/>
  <img src="assets/about.svg" width="100%" alt="{esc(cfg['name'])} ID card and featured repositories" />
  <br/><br/>
  <img src="assets/divider.svg" width="100%" alt="divider" />
  <img src="assets/section_stats.svg" width="100%" alt="GitHub Stats" />
  <br/>
  <img src="assets/stats.svg" width="100%" alt="{esc(cfg['name'])} GitHub statistics" />
  <br/><br/>
  {" ".join(badges)}
  <br/><br/>
  <img src="assets/footer.svg" width="100%" alt="{esc(cfg['name'])} footer" />
</div>
"""
    with open(os.path.join(BASE_DIR, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(md)


def validate_outputs(cfg: dict):
    svg_files = ["hero.svg", "section_about.svg", "about.svg", "section_stats.svg", "stats.svg", "divider.svg", "footer.svg"]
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
        # Allow standard W3 SVG xmlns URL only; reject any other http/https URL
        non_ns = re.sub(r'xmlns="http://www\.w3\.org/2000/svg"', "", raw)
        assert "http://" not in non_ns and "https://" not in non_ns, f"External URL found in {name}"

    hero_raw = open(os.path.join(ASSETS_DIR, "hero.svg"), "r", encoding="utf-8").read()
    hero_circles = len(re.findall(r'<circle class="hd"', hero_raw))
    assert hero_circles >= 3000, f"Hero intro dots < 3000 ({hero_circles})"
    # Verify one character <tspan> per letter of name inside heroName text
    m = re.search(r'class="heroName"[^>]*>(.*?)</text>', hero_raw, re.S)
    assert m, "heroName element missing"
    tspans = re.findall(r'<tspan class="ch"[^>]*>(.*?)</tspan>', m.group(1))
    assert len(tspans) == len(cfg["name"]), f"Expected {len(cfg['name'])} name tspans, got {len(tspans)}"

    readme_raw = open(os.path.join(BASE_DIR, "README.md"), "r", encoding="utf-8").read()
    for img_src in re.findall(r'src="(assets/[^"]+)"', readme_raw):
        assert os.path.isfile(os.path.join(BASE_DIR, img_src)), f"README image missing: {img_src}"

    print(f"[OK] Validated all {len(svg_files)} SVGs | hero intro dots={hero_circles} | name tspans={len(tspans)}")


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    theme = THEMES.get(cfg.get("theme", "mantos"), THEMES["mantos"])
    rgba_b64, face_b64, dots = ensure_portrait_assets(theme)
    logo_b64 = _get_logo_b64()
    data = fetch_github_data(cfg["username"])

    outputs = {
        "hero.svg": build_hero_svg(cfg, theme, rgba_b64, dots, logo_b64),
        "section_about.svg": build_section_svg("ABOUT & FEATURED REPOS", "MANTOS PASS + TOP 4 PROJECTS", theme, 211),
        "about.svg": build_about_svg(cfg, theme, face_b64, data, logo_b64),
        "section_stats.svg": build_section_svg("GITHUB ANALYTICS", "30-DAY TELEMETRY & BREAKDOWN", theme, 311),
        "stats.svg": build_stats_svg(cfg, theme, data),
        "divider.svg": build_divider_svg(theme),
        "footer.svg": build_footer_svg(cfg, theme, logo_b64),
    }
    for fname, content in outputs.items():
        fpath = os.path.join(ASSETS_DIR, fname)
        with open(fpath, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"Wrote {fname}: {os.path.getsize(fpath)/1024:.1f} KB")

    write_readme(cfg, theme)
    validate_outputs(cfg)


if __name__ == "__main__":
    main()
