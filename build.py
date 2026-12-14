#!/usr/bin/env python3
"""All-Device Responsive MantOS WebOS GitHub Profile Generator (Pure CSS @keyframes, Zero SMIL/JS)."""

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
        "card_bg": "rgba(2, 6, 23, 0.88)",
        "card_border": "rgba(30, 41, 59, 0.96)",
        "glow_border": "rgba(6, 182, 212, 0.36)",
        "win_bar": "#0F172A",
        "text_main": "#F8FAFC",
        "text_sub": "#CBD5E1",
        "text_muted": "#94A3B8",
        "tint_rgb": [62.0, 205.0, 235.0],
        "badge_hex": "0891B2",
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
        "card_bg": "rgba(22, 16, 46, 0.78)",
        "card_border": "rgba(196, 181, 253, 0.26)",
        "glow_border": "rgba(196, 181, 253, 0.32)",
        "win_bar": "#1A1236",
        "text_main": "#F5F3FF",
        "text_sub": "#DDD6FE",
        "text_muted": "#A78BFA",
        "tint_rgb": [196.0, 174.0, 255.0],
        "badge_hex": "8B5CF6",
        "chart": ["#A78BFA", "#38BDF8", "#FBBF24", "#64748B"],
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
    return Image.fromarray(clean, mode="L").filter(ImageFilter.GaussianBlur(1.5))


def ensure_portrait_assets(theme: dict) -> tuple[str, str, list]:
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

        # Crisp HD cutout RGBA WebP (sharp portrait with soft MantOS rim glow, zero dot-pixelation)
        out_hd = 460
        rgb_hd = img.resize((out_hd, out_hd), Image.LANCZOS)
        a_hd = alpha_img.resize((out_hd, out_hd), Image.LANCZOS)
        a_hd_arr = np.array(a_hd, dtype=np.float32) / 255.0

        rim_hd_blur = np.array(a_hd.filter(ImageFilter.GaussianBlur(12)), dtype=np.float32) / 255.0
        rim_hd_band = np.clip(rim_hd_blur - a_hd_arr * 0.85, 0.0, 1.0)
        glow_hd = np.zeros((out_hd, out_hd, 4), dtype=np.uint8)
        glow_hd[:, :, 0] = int(tint_rgb[0])
        glow_hd[:, :, 1] = int(tint_rgb[1])
        glow_hd[:, :, 2] = int(tint_rgb[2])
        glow_hd[:, :, 3] = np.clip(rim_hd_band * 160.0, 0, 255).astype(np.uint8)

        subj_hd = np.dstack([np.array(rgb_hd, dtype=np.float32), a_hd_arr * 255.0]).astype(np.uint8)
        hd_canvas = Image.alpha_composite(Image.fromarray(glow_hd, "RGBA"), Image.fromarray(subj_hd, "RGBA"))
        f_arr = np.array(hd_canvas, dtype=np.float32)
        fade_start = int(out_hd * 0.86)
        for yy in range(fade_start, out_hd):
            t = 1.0 - (yy - fade_start) / max(1, out_hd - fade_start)
            f_arr[yy, :, 3] *= (t ** 1.4)
        Image.fromarray(f_arr.astype(np.uint8), "RGBA").save(rgba_path, "WEBP", quality=96, method=6)

        face_rgba = np.dstack([src_arr[:, :, :3], (a_arr * 255)]).astype(np.uint8)
        Image.fromarray(face_rgba, "RGBA").crop((92, 12, 328, 260)).resize((180, 190), Image.LANCZOS).save(
            face_path, "WEBP", quality=92, method=6
        )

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

    top_repos = sorted(
        [r for r in own_repos if r["name"].lower() != username.lower()],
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
  <pattern id="dotGrid" width="22" height="22" patternUnits="userSpaceOnUse">
    <circle cx="11" cy="11" r="0.95" fill="{theme['accent']}" fill-opacity="0.15"/>
  </pattern>
  <filter id="softGlow" x="-20%" y="-20%" width="140%" height="140%">
    <feGaussianBlur stdDeviation="2.2" result="blur"/>
    <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>"""

    bokeh = [
        f'<circle cx="{round(float(rng.uniform(24, w-24)), 1)}" cy="{round(float(rng.uniform(24, h-24)), 1)}" '
        f'r="{round(float(rng.uniform(9, 28)), 1)}" fill="{theme["accent"]}" fill-opacity="{round(float(rng.uniform(0.03, 0.07)), 3)}"/>'
        for _ in range(8)
    ]
    stars = []
    if h >= 180:
        for _ in range(18):
            sx = round(float(rng.uniform(16, w - 16)), 1)
            sy = round(float(rng.uniform(16, h - 16)), 1)
            # Keep background stars out of left text / quote column on Hero
            if h == 430 and sx < 448 and 70 < sy < 375:
                continue
            sr = round(float(rng.uniform(0.7, 1.3)), 2)
            dur = round(float(rng.uniform(2.8, 5.4)), 2)
            del_s = round(float(rng.uniform(0, 3)), 2)
            stars.append(
                f'<circle class="star" cx="{sx}" cy="{sy}" r="{sr}" fill="{theme["accent_bright"]}" '
                f'style="animation-duration:{dur}s;animation-delay:{del_s}s"/>'
            )

    body = f"""
  <rect width="{w}" height="{h}" rx="18" fill="url(#bgGrad)"/>
  <rect width="{w}" height="{h}" rx="18" fill="url(#dotGrid)"/>
  <ellipse class="aurora1" cx="{int(w*0.24)}" cy="{int(h*0.30)}" rx="{int(w*0.40)}" ry="{int(h*0.44)}" fill="url(#blobA)"/>
  <ellipse class="aurora2" cx="{int(w*0.76)}" cy="{int(h*0.66)}" rx="{int(w*0.38)}" ry="{int(h*0.46)}" fill="url(#blobB)"/>
  <ellipse class="aurora1" cx="{int(w*0.54)}" cy="{int(h*0.18)}" rx="{int(w*0.32)}" ry="{int(h*0.34)}" fill="url(#blobC)"/>
  <g>{"".join(bokeh)}</g>
  <g>{"".join(stars)}</g>
  <rect x="0.8" y="0.8" width="{w-1.6}" height="{h-1.6}" rx="17.4" fill="none" stroke="{theme.get('glow_border', theme['card_border'])}" stroke-width="1.2"/>"""
    return defs, body


def _mac_window_bar(w: int, title: str, theme: dict, logo_b64: str = "") -> str:
    win_bar = theme.get("win_bar", "#0F172A")
    logo_el = f'<image href="{logo_b64}" x="{w - 34}" y="7" width="18" height="18"/>' if logo_b64 else ""
    return f"""
  <path d="M18 0 H{w-18} A18 18 0 0 1 {w} 18 V34 H0 V18 A18 18 0 0 1 18 0 Z" fill="{win_bar}" fill-opacity="0.95"/>
  <line x1="0" y1="34" x2="{w}" y2="34" stroke="{theme['card_border']}" stroke-width="1"/>
  <circle cx="20" cy="17" r="5.5" fill="#FF5F56"/>
  <circle cx="38" cy="17" r="5.5" fill="#FFBD2E"/>
  <circle cx="56" cy="17" r="5.5" fill="#27C93F"/>
  <text x="{w/2}" y="21" text-anchor="middle" class="winTitle">{esc(title)}</text>
  {logo_el}"""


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


def build_hero_svg(cfg: dict, theme: dict, rgba_b64: str, dots: list, logo_b64: str) -> str:
    """Single crisp 760x430 Hero so left typography + right dot portrait align cleanly at 100% width on ALL devices."""
    W, H = 760, 430
    defs, bg = _backdrop_layer(W, H, theme, seed=101)
    bar = _mac_window_bar(W, "MantOS WebOS — Profile.app", theme, logo_b64)

    # Portrait on RIGHT: x=450..736, y=68..354 (286x286, source 420x420)
    px_off, py_off = 450.0, 68.0
    scale = 286.0 / 420.0
    rng = np.random.default_rng(7)
    dot_els = []
    for dx_raw, dy_raw, r_raw, col in dots:
        cx = round(px_off + dx_raw * scale, 1)
        cy = round(py_off + dy_raw * scale, 1)
        rad = round(max(1.0, r_raw * scale), 2)
        ox = round(float(rng.uniform(-540, 140)), 1)
        oy = round(float(rng.uniform(-190, 190)), 1)
        delay = round(float(rng.uniform(0.05, 1.30)), 2)
        dot_els.append(
            f'<circle class="hd" cx="{cx}" cy="{cy}" r="{rad}" fill="{col}" '
            f'style="--ox:{ox}px;--oy:{oy}px;animation-delay:{delay}s"/>'
        )

    max_w = 410.0
    name_txt = cfg["name"]
    role_txt = cfg["role"]
    extra_txt = cfg["extra"]
    tag_txt = cfg["tagline"]
    phil_txt = cfg.get("philosophy", "Concept → Experiment → Prototype → Custom Architecture")
    phrases = cfg["phrases"][:3]

    name_sz = fit_font_size(name_txt, max_w, 40.0, min_size=22.0, char_factor=0.60)
    role_sz = fit_font_size(role_txt, max_w, 15.0, min_size=11.0, char_factor=0.54)
    extra_sz = fit_font_size(extra_txt, max_w, 13.0, min_size=10.5, char_factor=0.53)
    tag_lines = wrap_text(tag_txt, max_chars=43, max_lines=2)
    phil_sz = fit_font_size(f"— {phil_txt}", 368.0, 10.2, min_size=8.5, char_factor=0.56)

    t0 = 0.25
    hi_el, t1 = _typing_tspans("HI, I'M", 28, 96, t0, 0.035, "hi")
    name_el, t2 = _typing_tspans(name_txt, 28, 138, t1 + 0.05, 0.040, "heroName", f'font-size="{name_sz}px"')
    role_el, t3 = _typing_tspans(role_txt, 28, 168, t2 + 0.05, 0.015, "heroRole", f'font-size="{role_sz}px"')
    extra_el, t4 = _typing_tspans(extra_txt, 28, 194, t3 + 0.04, 0.014, "heroExtra", f'font-size="{extra_sz}px"')

    tag_svg = "".join(
        f'<text x="52" y="{234 + i * 18}" class="heroTag">{esc(ln)}</text>'
        for i, ln in enumerate(tag_lines)
    )
    phrase_els = []
    for idx, ph in enumerate(phrases):
        psz = fit_font_size("> " + ph + " |", max_w - 24, 14.0, min_size=10.5, char_factor=0.56)
        phrase_els.append(
            f'<text x="42" y="340" class="phrase p{idx+1}" font-size="{psz}px">&gt; {esc(ph)} <tspan class="cur">|</tspan></text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(name_txt)} Animated Hero">
<title>{esc(name_txt)} — MantOS WebOS Hero</title>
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
    <rect x="450" y="68" width="286" height="286" rx="22"/>
  </clipPath>
</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
  .winTitle {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 600; fill: {theme['text_muted']}; }}
  .sysOnline {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; fill: #67E8F9; letter-spacing: 0.7px; }}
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
  .ch {{ fill-opacity: 0; animation: typeChar 0.06s linear forwards; }}
  .hi {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 700; letter-spacing: 2.8px; fill: {theme['accent']}; }}
  .heroName {{ font-weight: 800; fill: {theme['text_main']}; letter-spacing: -0.4px; }}
  .heroRole {{ font-weight: 600; fill: {theme['text_sub']}; }}
  .heroExtra {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-weight: 600; fill: {theme['accent']}; }}
  .heroTag {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 13px; font-style: italic; font-weight: 600; fill: #E2E8F0; }}
  .quoteSub {{ font-family: ui-monospace, Menlo, Consolas, monospace; fill: {theme['text_muted']}; }}
  .phrase {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 600; fill: #67E8F9; opacity: 0; }}
  .p1 {{ animation: cyclePhrase 12s linear infinite 2.4s; }}
  .p2 {{ animation: cyclePhrase 12s linear infinite 6.4s; }}
  .p3 {{ animation: cyclePhrase 12s linear infinite 10.4s; }}
  .cur {{ fill: {theme['accent']}; animation: blink 0.85s steps(2, start) infinite; }}
  .chipLabel {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; font-weight: 700; }}
  @keyframes pulseSlow {{ 0%, 100% {{ opacity: 0.55; }} 50% {{ opacity: 1; }} }}
  @keyframes driftA {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(20px, 14px); }} }}
  @keyframes driftB {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(-20px, -14px); }} }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.15; }} 50% {{ opacity: 0.45; }} }}
  @keyframes flyIn {{
    0% {{ opacity: 0; transform: translate(var(--ox), var(--oy)) scale(0.35); }}
    40% {{ opacity: 0.95; }}
    100% {{ opacity: 1; transform: translate(0px, 0px) scale(1); }}
  }}
  @keyframes dotRest {{ from {{ opacity: 1; }} to {{ opacity: 0; }} }}
  @keyframes fadePortrait {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
  @keyframes lightSweep {{
    0% {{ opacity: 0; transform: translateX(-160px); }}
    35% {{ opacity: 0.9; }}
    100% {{ opacity: 0; transform: translateX(340px); }}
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
{bar}
  <rect x="28" y="48" width="270" height="25" rx="12.5" fill="#020617" fill-opacity="0.9" stroke="#06B6D4" stroke-opacity="0.4"/>
  <circle class="pulseDot" cx="42" cy="60.5" r="3.5" fill="#22D3EE"/>
  <text x="53" y="64.5" class="sysOnline">SYSTEM ONLINE // ACTIVE</text>

  {hi_el}
  {name_el}
  {role_el}
  {extra_el}

  <rect x="28" y="210" width="408" height="84" rx="12" fill="#0B1624" fill-opacity="0.90" stroke="#1E293B" stroke-width="1.1"/>
  <path d="M40 225 L34 234 H39 L37 243 L45 232 H39 Z" fill="#FBBF24"/>
  {tag_svg}
  <text x="52" y="279" class="quoteSub" font-size="{phil_sz}px">— {esc(phil_txt)}</text>

  <rect x="28" y="308" width="408" height="48" rx="12" fill="#020617" fill-opacity="0.92" stroke="#06B6D4" stroke-opacity="0.38"/>
  {"".join(phrase_els)}

  <g transform="translate(28, 376)">
    <rect width="144" height="30" rx="15" fill="#083344" fill-opacity="0.88" stroke="#06B6D4" stroke-opacity="0.55"/>
    <circle cx="15" cy="15" r="3.5" fill="#67E8F9"/>
    <text x="25" y="19" class="chipLabel" fill="#67E8F9">Full Stack Dev</text>

    <rect x="151" width="130" height="30" rx="15" fill="#022C22" fill-opacity="0.88" stroke="#10B981" stroke-opacity="0.55"/>
    <circle cx="166" cy="15" r="3.5" fill="#6EE7B7"/>
    <text x="176" y="19" class="chipLabel" fill="#6EE7B7">System Builder</text>

    <rect x="288" width="120" height="30" rx="15" fill="#3B0764" fill-opacity="0.88" stroke="#A855F7" stroke-opacity="0.55"/>
    <circle cx="303" cy="15" r="3.5" fill="#D8B4FE"/>
    <text x="313" y="19" class="chipLabel" fill="#D8B4FE">Entrepreneur</text>
  </g>

  <circle cx="593" cy="211" r="154" fill="url(#portraitHalo)"/>
  <circle cx="593" cy="211" r="144" fill="none" stroke="#06B6D4" stroke-opacity="0.28" stroke-width="1.1"/>
  <g clip-path="url(#portraitClip)">
    <g>{"".join(dot_els)}</g>
    <image class="portraitImg" href="{rgba_b64}" x="450" y="68" width="286" height="286" preserveAspectRatio="xMidYMid meet"/>
    <rect class="sweep" x="450" y="68" width="110" height="286" fill="url(#sweepGrad)"/>
  </g>
  <rect x="466" y="376" width="254" height="30" rx="15" fill="#020617" fill-opacity="0.90" stroke="#06B6D4" stroke-opacity="0.35"/>
  <text x="593" y="395" text-anchor="middle" class="chipLabel" fill="#ECFEFF">@{esc(cfg['username'])}  ·  SURAT, GJ</text>
</svg>
"""


def build_about_svg(cfg: dict, theme: dict, face_b64: str, data: dict, logo_b64: str) -> str:
    """Crisp 760x500 About window: Swinging ID card on left + stacked 4 large Repo rows on right."""
    W, H = 760, 500
    defs, bg = _backdrop_layer(W, H, theme, seed=202)
    bar = _mac_window_bar(W, "Finder — MantOS Creator Pass & Featured Repositories", theme, logo_b64)

    id_name = cfg["name"]
    id_name_sz = fit_font_size(id_name, 224.0, 20.0, min_size=14.0, char_factor=0.58)
    id_role = cfg.get("short_role", cfg["role"])
    id_role_sz = fit_font_size(id_role, 224.0, 13.0, min_size=10.5, char_factor=0.54)
    id_extra = cfg.get("short_extra", cfg["extra"])
    id_extra_sz = fit_font_size(id_extra, 224.0, 12.0, min_size=10.0, char_factor=0.52)

    bars = []
    bx = 48
    rng = np.random.default_rng(19)
    while bx < 252:
        bw = int(rng.choice([2, 3, 4, 6]))
        bars.append(f'<rect x="{bx}" y="422" width="{bw}" height="28" rx="1" fill="#67E8F9" fill-opacity="0.74"/>')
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
    for idx, repo in enumerate(data["top_repos"][:4]):
        ry = 52 + idx * 108
        rname = repo["name"]
        rname_sz = fit_font_size(rname, 215.0, 16.5, min_size=13.0, char_factor=0.58)
        desc_lines = wrap_text(repo.get("description") or f"{rname} project", max_chars=52, max_lines=2)
        lang = repo.get("language") or "Code"
        lcol = lang_colors.get(lang, theme["accent"])
        stars = repo.get("stargazers_count", 0)
        forks = repo.get("forks_count", 0)
        updated = str(repo.get("pushed_at", ""))[:10]

        desc_svg = "".join(
            f'<text x="314" y="{ry + 54 + li * 17}" class="repoDesc">{esc(ln)}</text>'
            for li, ln in enumerate(desc_lines)
        )
        delay_s = round(0.15 * idx, 2)
        cards.append(f"""
  <g class="repoCard" style="animation-delay:{delay_s}s">
    <rect x="298" y="{ry}" width="438" height="96" rx="14" fill="#0B1324" fill-opacity="0.92" stroke="#1E293B" stroke-width="1.1"/>
    <rect x="314" y="{ry + 12}" width="26" height="26" rx="7" fill="#083344" stroke="#06B6D4" stroke-opacity="0.45"/>
    <path d="M322 {ry+20} h10 v10 h-10 z M324 {ry+23} h6 M324 {ry+27} h4" stroke="#67E8F9" stroke-width="1.4" fill="none" stroke-linecap="round"/>
    <text x="348" y="{ry + 31}" class="repoTitle" font-size="{rname_sz}px">{esc(rname)}</text>
    <circle cx="566" cy="{ry + 25}" r="4.2" fill="{lcol}"/>
    <text x="575" y="{ry + 29}" class="repoMeta">{esc(lang)}</text>
    <g transform="translate(636, {ry + 19})">
      <path d="M5 0.6 L6.3 3.4 L9.4 3.8 L7.1 5.9 L7.7 9 L5 7.5 L2.3 9 L2.9 5.9 L0.6 3.8 L3.7 3.4 Z" fill="{theme['chart'][2]}"/>
      <text x="14" y="9.5" class="repoMeta">{stars}</text>
    </g>
    <g transform="translate(678, {ry + 19})">
      <circle cx="2.5" cy="2" r="1.4" fill="none" stroke="{theme['chart'][0]}" stroke-width="1.2"/>
      <circle cx="7.5" cy="2" r="1.4" fill="none" stroke="{theme['chart'][0]}" stroke-width="1.2"/>
      <circle cx="5" cy="8.5" r="1.4" fill="none" stroke="{theme['chart'][0]}" stroke-width="1.2"/>
      <path d="M2.5 3.4 V4.8 C2.5 5.6 5 5.6 5 6.4 V7.1 M7.5 3.4 V4.8 C7.5 5.6 5 5.6 5 6.4" fill="none" stroke="{theme['chart'][0]}" stroke-width="1.2"/>
      <text x="13" y="9.5" class="repoMeta">{forks}</text>
    </g>
    <text x="720" y="{ry + 78}" text-anchor="end" class="repoDate">{esc(updated)}</text>
    {desc_svg}
  </g>""")

    id_logo = f'<image href="{logo_b64}" x="44" y="76" width="18" height="18"/>' if logo_b64 else ""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="About and Featured Repositories">
<title>{esc(id_name)} — MantOS Creator Pass &amp; Top Repositories</title>
<defs>{defs}
  <clipPath id="faceClip">
    <rect x="70" y="106" width="160" height="164" rx="16"/>
  </clipPath>
</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
  .winTitle {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 600; fill: {theme['text_muted']}; }}
  .aurora1 {{ animation: driftA 20s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .aurora2 {{ animation: driftB 24s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .star {{ animation: twinkle 4.2s ease-in-out infinite; }}
  .lanyardSwing {{ transform-origin: 150px 34px; animation: swing 6s ease-in-out infinite; }}
  .idHeader {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; font-weight: 700; letter-spacing: 1.8px; fill: {theme['accent']}; }}
  .idName {{ font-weight: 800; fill: {theme['text_main']}; }}
  .idRole {{ font-weight: 600; fill: {theme['text_sub']}; }}
  .idExtra {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-weight: 600; fill: #6EE7B7; }}
  .idCode {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; fill: {theme['accent']}; letter-spacing: 0.8px; }}
  .repoCard {{ opacity: 0; animation: popIn 0.7s ease-out forwards; }}
  .repoTitle {{ font-weight: 700; fill: {theme['text_main']}; }}
  .repoDesc {{ font-size: 12.2px; fill: {theme['text_sub']}; opacity: 0.92; }}
  .repoMeta {{ font-size: 11.5px; font-weight: 600; fill: {theme['text_sub']}; }}
  .repoDate {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; fill: {theme['text_muted']}; }}
  @keyframes swing {{ 0%, 100% {{ transform: rotate(-1.4deg); }} 50% {{ transform: rotate(1.4deg); }} }}
  @keyframes popIn {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: translateY(0px); }} }}
  @keyframes driftA {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(20px, 14px); }} }}
  @keyframes driftB {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(-20px, -14px); }} }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.95; }} }}
</style>
{bg}
{bar}
  <g class="lanyardSwing">
    <path d="M139 34 L145 54 L155 54 L161 34" fill="#0891B2" fill-opacity="0.65" stroke="#22D3EE" stroke-opacity="0.4"/>
    <rect x="135" y="46" width="30" height="14" rx="5" fill="#0891B2" stroke="#67E8F9" stroke-width="1"/>
    <rect x="24" y="56" width="252" height="418" rx="18" fill="#0B1324" fill-opacity="0.94" stroke="#06B6D4" stroke-opacity="0.34" stroke-width="1.2"/>
    <rect x="115" y="66" width="70" height="6" rx="3" fill="#020617" stroke="#1E293B"/>
    {id_logo}
    <text x="158" y="90" text-anchor="middle" class="idHeader">MANTOS CREATOR PASS</text>
    <rect x="70" y="106" width="160" height="164" rx="16" fill="#020617" stroke="#1E293B" stroke-width="1.2"/>
    <image href="{face_b64}" x="70" y="106" width="160" height="164" clip-path="url(#faceClip)" preserveAspectRatio="xMidYMid slice"/>
    <text x="150" y="300" text-anchor="middle" class="idName" font-size="{id_name_sz}px">{esc(id_name)}</text>
    <text x="150" y="324" text-anchor="middle" class="idRole" font-size="{id_role_sz}px">{esc(id_role)}</text>
    <text x="150" y="348" text-anchor="middle" class="idExtra" font-size="{id_extra_sz}px">{esc(id_extra)}</text>
    <line x1="46" y1="368" x2="254" y2="368" stroke="#1E293B" stroke-width="1"/>
    <text x="150" y="392" text-anchor="middle" class="idCode">@{esc(cfg['username'])}  ·  {data['public_repos']} REPOS</text>
    <rect x="38" y="410" width="224" height="50" rx="10" fill="#020617" fill-opacity="0.82" stroke="#1E293B"/>
    {"".join(bars)}
  </g>
  {"".join(cards)}
</svg>
"""


def _line_chart_svg(x: int, y: int, w: int, h: int, title: str, subtitle: str, series: list[tuple[str, int]], color: str, grad_id: str, theme: dict) -> str:
    pad_l, pad_r, pad_t, pad_b = 42, 18, 46, 30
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
        grid_lines.append(f'<text x="{x+pad_l-7}" y="{gy+4}" text-anchor="end" class="axisTxt">{gval}</text>')

    return f"""
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#0B1324" fill-opacity="0.92" stroke="#1E293B"/>
    <text x="{x+16}" y="{y+26}" class="panelTitle">{esc(title)}</text>
    <text x="{x+w-16}" y="{y+26}" text-anchor="end" class="panelSub">{esc(subtitle)}</text>
    {"".join(grid_lines)}
    <path d="{area_d}" fill="url(#{grad_id})" opacity="0.35"/>
    <path class="drawLine" d="{path_d}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="{pts[-1][0]}" cy="{pts[-1][1]}" r="4.2" fill="{color}" stroke="{theme['bg0']}" stroke-width="1.5"/>
    <text x="{x+pad_l}" y="{y+h-10}" class="axisTxt">{esc(start_d)}</text>
    <text x="{x+pad_l+pw/2}" y="{y+h-10}" text-anchor="middle" class="axisTxt">{esc(mid_d)}</text>
    <text x="{x+w-pad_r}" y="{y+h-10}" text-anchor="end" class="axisTxt">{esc(end_d)}</text>
  </g>"""


def _donut_chart_svg(x: int, y: int, w: int, h: int, title: str, items: list[tuple[str, int]], empty_label: str, theme: dict, is_bytes: bool = False) -> str:
    colors = theme["chart"]
    cleaned = [(k, v) for k, v in items if v > 0]
    if len(cleaned) > 3:
        slices = cleaned[:3] + [("Other", sum(v for _, v in cleaned[3:]))]
    else:
        slices = cleaned

    total = sum(v for _, v in slices)
    cx, cy, r = x + 84, y + 116, 48
    circ = 2 * math.pi * r

    rings, legend = [], []
    if total <= 0:
        rings.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{theme["card_border"]}" stroke-width="15"/>')
        rings.append(f'<text x="{cx}" y="{cy+5}" text-anchor="middle" class="donutCenter">0</text>')
        legend.append(f'<text x="{x+156}" y="{y+120}" class="legendName">{esc(empty_label)}</text>')
    else:
        offset = 0.0
        for idx, (label, val) in enumerate(slices):
            frac = val / total
            seg = frac * circ
            col = colors[min(idx, len(colors) - 1)]
            rings.append(
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{col}" stroke-width="15" '
                f'stroke-dasharray="{seg:.2f} {circ - seg:.2f}" stroke-dashoffset="{-offset:.2f}" '
                f'transform="rotate(-90 {cx} {cy})"/>'
            )
            offset += seg
            ly = y + 80 + idx * 29
            pct = round(frac * 100, 1)
            val_txt = f"{pct}%" if is_bytes else f"{val}"
            legend.append(f'<circle cx="{x+158}" cy="{ly-4}" r="4.8" fill="{col}"/>')
            legend.append(f'<text x="{x+170}" y="{ly}" class="legendName">{esc(label[:13])}</text>')
            legend.append(f'<text x="{x+w-16}" y="{ly}" text-anchor="end" class="legendVal">{esc(val_txt)}</text>')
        center_lbl = f"{len(cleaned)} langs" if is_bytes else f"{total} ★"
        rings.append(f'<text x="{cx}" y="{cy+5}" text-anchor="middle" class="donutCenter">{esc(center_lbl)}</text>')

    return f"""
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#0B1324" fill-opacity="0.92" stroke="#1E293B"/>
    <text x="{x+16}" y="{y+26}" class="panelTitle">{esc(title)}</text>
    {"".join(rings)}
    {"".join(legend)}
  </g>"""


def build_stats_svg(cfg: dict, theme: dict, data: dict, logo_b64: str) -> str:
    W, H = 760, 560
    defs, bg = _backdrop_layer(W, H, theme, seed=303)
    bar = _mac_window_bar(W, f"Activity Monitor — @{cfg['username']} Live Telemetry", theme, logo_b64)

    tiles = [
        ("TOTAL STARS", data["total_stars"], theme["chart"][2]),
        ("TOTAL FORKS", data["total_forks"], theme["chart"][0]),
        ("FOLLOWERS", data["followers"], theme["chart"][1]),
        ("CONTRIB (1Y)", data["yearly_contrib"], "#10B981"),
        ("PUBLIC REPOS", data["public_repos"], theme["chart"][0]),
    ]
    tiles_svg = []
    for idx, (lbl, val, col) in enumerate(tiles):
        tx = 24 + idx * 144
        tiles_svg.append(f"""
  <g>
    <rect x="{tx}" y="50" width="136" height="74" rx="12" fill="#0B1324" fill-opacity="0.92" stroke="#1E293B"/>
    <rect x="{tx}" y="50" width="136" height="3.5" rx="1.8" fill="{col}"/>
    <text x="{tx+14}" y="76" class="tileLbl">{lbl}</text>
    <text x="{tx+14}" y="109" class="tileVal">{val}</text>
  </g>""")

    contrib_sum_30 = sum(v for _, v in data["daily_contrib"])
    forks_now = data["cum_forks"][-1][1] if data["cum_forks"] else 0

    chart1 = _line_chart_svg(
        24, 140, 348, 194,
        "Daily Contributions (30d)", f"{contrib_sum_30} total",
        data["daily_contrib"], theme["chart"][0], "areaGradA", theme,
    )
    chart2 = _line_chart_svg(
        388, 140, 348, 194,
        "Cumulative Forks (30d)", f"{forks_now} total",
        data["cum_forks"], theme["chart"][1], "areaGradB", theme,
    )
    donut1 = _donut_chart_svg(
        24, 348, 348, 192,
        "Languages by Bytes", data["lang_bytes"], "No language data", theme, is_bytes=True,
    )
    donut2 = _donut_chart_svg(
        388, 348, 348, 192,
        "Stars by Repo", data["star_slices"], f"0 ★ across {data['public_repos']} repos", theme, is_bytes=False,
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="GitHub Stats Dashboard">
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
  .winTitle {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 600; fill: {theme['text_muted']}; }}
  .aurora1 {{ animation: driftA 21s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .aurora2 {{ animation: driftB 25s ease-in-out infinite alternate; transform-box: fill-box; transform-origin: center; }}
  .star {{ animation: twinkle 4.5s ease-in-out infinite; }}
  .tileLbl {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10px; font-weight: 700; letter-spacing: 0.8px; fill: {theme['text_muted']}; }}
  .tileVal {{ font-size: 26px; font-weight: 800; fill: {theme['text_main']}; }}
  .panelTitle {{ font-size: 14.5px; font-weight: 700; fill: {theme['text_main']}; }}
  .panelSub {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; font-weight: 600; fill: {theme['accent']}; }}
  .axisTxt {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 10.5px; fill: {theme['text_muted']}; }}
  .donutCenter {{ font-size: 14.5px; font-weight: 700; fill: {theme['text_main']}; }}
  .legendName {{ font-size: 12.5px; font-weight: 600; fill: {theme['text_sub']}; }}
  .legendVal {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; font-weight: 700; fill: {theme['accent_bright']}; }}
  .drawLine {{ stroke-dasharray: 1200; stroke-dashoffset: 1200; animation: draw 2.2s ease-out 0.3s forwards; }}
  @keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
  @keyframes driftA {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(18px, 14px); }} }}
  @keyframes driftB {{ from {{ transform: translate(0px, 0px); }} to {{ transform: translate(-18px, -14px); }} }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.9; }} }}
</style>
{bg}
{bar}
{"".join(tiles_svg)}
{chart1}
{chart2}
{donut1}
{donut2}
</svg>
"""


def build_section_svg(title: str, subtitle: str, theme: dict, seed: int) -> str:
    W, H = 760, 58
    defs, bg = _backdrop_layer(W, H, theme, seed=seed)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(title)}">
<title>{esc(title)}</title>
<defs>{defs}</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
  .star {{ animation: twinkle 4s ease-in-out infinite; }}
  .secT {{ font-size: 18px; font-weight: 800; fill: {theme['text_main']}; letter-spacing: 0.6px; }}
  .secS {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; font-weight: 600; fill: {theme['accent']}; letter-spacing: 1px; }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.9; }} }}
</style>
{bg}
  <circle cx="28" cy="29" r="4.5" fill="{theme['accent']}"/>
  <text x="44" y="35" class="secT">{esc(title)}</text>
  <text x="734" y="34" text-anchor="end" class="secS">{esc(subtitle)}</text>
</svg>
"""


def build_divider_svg(theme: dict) -> str:
    W, H = 760, 26
    dots = "".join(
        f'<circle cx="{52 + i*26}" cy="13" r="{round(1.0 + 0.9 * math.sin(i*0.4)**2, 2)}" fill="{theme["accent"]}" fill-opacity="{round(0.2 + 0.55 * math.sin(i*math.pi/25), 2)}"/>'
        for i in range(26)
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
<line x1="24" y1="13" x2="736" y2="13" stroke="url(#divG)" stroke-width="1.2"/>
{dots}
</svg>
"""


def build_footer_svg(cfg: dict, theme: dict, logo_b64: str = "") -> str:
    W, H = 760, 96
    defs, bg = _backdrop_layer(W, H, theme, seed=404)
    ft_line = f'"{cfg["tagline"]}"  —  {cfg["name"]}'
    ft_sz = fit_font_size(ft_line, 610.0, 14.5, min_size=10.5, char_factor=0.52)
    est_half_w = (len(ft_line) * ft_sz * 0.52) / 2.0
    logo_x = max(24, round(394 - est_half_w - 40))
    ft_logo_svg = f'<image href="{logo_b64}" x="{logo_x}" y="22" width="22" height="22"/>' if logo_b64 else ""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Profile Footer">
<title>{esc(cfg['name'])} — Footer</title>
<defs>{defs}</defs>
<style>
  text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif; }}
  .star {{ animation: twinkle 4s ease-in-out infinite; }}
  .ftMain {{ font-size: {ft_sz}px; font-weight: 700; fill: {theme['text_main']}; }}
  .ftSub {{ font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; fill: {theme['text_muted']}; }}
  @keyframes twinkle {{ 0%, 100% {{ opacity: 0.25; }} 50% {{ opacity: 0.9; }} }}
</style>
{bg}
  {ft_logo_svg}
  <text x="394" y="38" text-anchor="middle" class="ftMain">{esc(ft_line)}</text>
  <text x="380" y="64" text-anchor="middle" class="ftSub">MantOS WebOS · mantos.in · @PremiumITPark · Surat, Gujarat</text>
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
    if links.get("website"):
        badges.append(
            f'<a href="{esc(links["website"])}"><img src="https://img.shields.io/badge/Website-pscsrt.in-{bcol}?style=for-the-badge&labelColor=020617&logo=googlechrome&logoColor=22D3EE" alt="Website"/></a>'
        )
    if links.get("linkedin"):
        badges.append(
            f'<a href="{esc(links["linkedin"])}"><img src="https://img.shields.io/badge/LinkedIn-mantrariziya-{bcol}?style=for-the-badge&labelColor=020617&logo=linkedin&logoColor=22D3EE" alt="LinkedIn"/></a>'
        )
    if links.get("instagram"):
        badges.append(
            f'<a href="{esc(links["instagram"])}"><img src="https://img.shields.io/badge/Instagram-%40rmantra.pvt-{bcol}?style=for-the-badge&labelColor=020617&logo=instagram&logoColor=22D3EE" alt="Instagram"/></a>'
        )
    if links.get("telegram"):
        badges.append(
            f'<a href="{esc(links["telegram"])}"><img src="https://img.shields.io/badge/Telegram-PREMIUM__RAModes-{bcol}?style=for-the-badge&labelColor=020617&logo=telegram&logoColor=22D3EE" alt="Telegram"/></a>'
        )
    if links.get("facebook"):
        badges.append(
            f'<a href="{esc(links["facebook"])}"><img src="https://img.shields.io/badge/Facebook-riziyamantra-{bcol}?style=for-the-badge&labelColor=020617&logo=facebook&logoColor=22D3EE" alt="Facebook"/></a>'
        )
    if links.get("email"):
        badges.append(
            f'<a href="{esc(links["email"])}"><img src="https://img.shields.io/badge/Email-riziyamantra%40gmail.com-{bcol}?style=for-the-badge&labelColor=020617&logo=gmail&logoColor=22D3EE" alt="Email"/></a>'
        )
    md = f"""<div align="center">
  <img src="assets/hero.svg" width="100%" alt="{esc(cfg['name'])} MantOS WebOS hero" />
  <br/><br/>
  <img src="assets/divider.svg" width="100%" alt="divider" />
  <img src="assets/section_about.svg" width="100%" alt="About and Repositories" />
  <br/>
  <img src="assets/about.svg" width="100%" alt="{esc(cfg['name'])} Creator ID card and featured repositories" />
  <br/><br/>
  <img src="assets/divider.svg" width="100%" alt="divider" />
  <img src="assets/section_stats.svg" width="100%" alt="GitHub Analytics" />
  <br/>
  <img src="assets/stats.svg" width="100%" alt="{esc(cfg['name'])} GitHub telemetry and breakdown" />
  <br/><br/>
  <p align="center">
    {" ".join(badges)}
  </p>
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
        non_ns = re.sub(r'xmlns="http://www\.w3\.org/2000/svg"', "", raw)
        assert "http://" not in non_ns and "https://" not in non_ns, f"External URL found in {name}"

    hero_raw = open(os.path.join(ASSETS_DIR, "hero.svg"), "r", encoding="utf-8").read()
    hero_circles = len(re.findall(r'<circle class="hd"', hero_raw))
    assert hero_circles >= 3000, f"Hero intro dots < 3000 ({hero_circles})"
    m = re.search(r'class="heroName"[^>]*>(.*?)</text>', hero_raw, re.S)
    assert m, "heroName element missing"
    tspans = re.findall(r'<tspan class="ch"[^>]*>(.*?)</tspan>', m.group(1))
    assert len(tspans) == len(cfg["name"]), f"Expected {len(cfg['name'])} name tspans, got {len(tspans)}"

    readme_raw = open(os.path.join(BASE_DIR, "README.md"), "r", encoding="utf-8").read()
    for img_src in re.findall(r'src="(assets/[^"]+)"', readme_raw):
        assert os.path.isfile(os.path.join(BASE_DIR, img_src)), f"README image missing: {img_src}"

    print(f"[OK] Validated all {len(svg_files)} fluid 760px SVGs | hero dots={hero_circles} | name tspans={len(tspans)}")


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    theme = THEMES.get(cfg.get("theme", "mantos"), THEMES["mantos"])
    rgba_b64, face_b64, dots = ensure_portrait_assets(theme)
    logo_b64 = _get_logo_b64()
    data = fetch_github_data(cfg["username"])

    for legacy in ("hero_profile.svg", "hero_avatar.svg", "about_id.svg", "about_repos.svg", "stats_activity.svg", "stats_breakdown.svg"):
        lp = os.path.join(ASSETS_DIR, legacy)
        if os.path.isfile(lp):
            os.remove(lp)

    outputs = {
        "hero.svg": build_hero_svg(cfg, theme, rgba_b64, dots, logo_b64),
        "section_about.svg": build_section_svg("ABOUT & FEATURED REPOS", "CREATOR PASS + TOP 4", theme, 211),
        "about.svg": build_about_svg(cfg, theme, face_b64, data, logo_b64),
        "section_stats.svg": build_section_svg("GITHUB ANALYTICS", "30D TELEMETRY", theme, 311),
        "stats.svg": build_stats_svg(cfg, theme, data, logo_b64),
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
