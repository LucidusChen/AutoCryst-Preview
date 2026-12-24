#!/bin/sh
# Build the double-clickable macOS desktop app "CrystalX Workbench.app" at repository root.
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
APP="$REPO/CrystalX Workbench.app"
CONTENTS="$APP/Contents"
MACOS="$CONTENTS/MacOS"
RESOURCES="$CONTENTS/Resources"
SRC="$REPO/scripts/macos_app/CrystalXWorkbench.swift"

echo "Building CrystalX Workbench.app in $REPO ..."
rm -rf "$APP"
mkdir -p "$MACOS" "$RESOURCES"

# 1. Compile native Swift AppKit + WKWebView desktop executable
MODCACHE="$REPO/runs/workbench/.swift_module_cache"
mkdir -p "$MODCACHE"
CLANG_MODULE_CACHE_PATH="$MODCACHE" /usr/bin/swiftc \
    -O \
    -module-cache-path "$MODCACHE" \
    -Xcc -fmodules-cache-path="$MODCACHE" \
    -framework Cocoa \
    -framework WebKit \
    -framework Network \
    "$SRC" \
    -o "$MACOS/CrystalXWorkbench"
rm -rf "$MODCACHE"
chmod +x "$MACOS/CrystalXWorkbench"

# 2. Generate crisp crystal-lattice AppIcon.icns using Python + iconutil (zero external downloads)
ICONSET="$REPO/runs/workbench/.appicon.iconset"
rm -rf "$ICONSET"
mkdir -p "$ICONSET"
"$REPO/.venv/bin/python" - "$ICONSET" <<'PY'
import math, struct, sys, zlib
from pathlib import Path

iconset = Path(sys.argv[1])

def write_png(path: Path, size: int):
    # Render a sleek dark-indigo rounded-square icon with a glowing cyan/gold octahedral crystal motif
    w = h = size
    rows = []
    cx = cy = size * 0.5
    rad = size * 0.44
    corner = size * 0.21
    # 6 vertices of isometric hexagonal crystal + inner lattice
    outer = [
        (cx + size * 0.30 * math.cos(math.radians(a)), cy + size * 0.30 * math.sin(math.radians(a)))
        for a in (-90, -30, 30, 90, 150, 210)
    ]
    edges = [
        (outer[0], outer[1]), (outer[1], outer[2]), (outer[2], outer[3]),
        (outer[3], outer[4]), (outer[4], outer[5]), (outer[5], outer[0]),
        (outer[0], (cx, cy)), (outer[2], (cx, cy)), (outer[4], (cx, cy)),
        (outer[1], (cx, cy)), (outer[3], (cx, cy)), (outer[5], (cx, cy)),
    ]
    stroke_w = max(1.4, size * 0.022)
    node_r = max(2.0, size * 0.042)
    core_r = max(3.0, size * 0.068)

    def dist_seg(px, py, ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        l2 = vx * vx + vy * vy
        t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, (wx * vx + wy * vy) / l2))
        dx, dy = px - (ax + t * vx), py - (ay + t * vy)
        return math.hypot(dx, dy)

    for y in range(h):
        row = bytearray([0])
        dy_box = max(0.0, abs(y - cy) - (rad - corner))
        for x in range(w):
            dx_box = max(0.0, abs(x - cx) - (rad - corner))
            sdf = math.hypot(dx_box, dy_box) - corner
            if sdf > 1.0:
                row.extend((0, 0, 0, 0))
                continue
            alpha = 255 if sdf <= 0.0 else int(max(0.0, min(1.0, 1.0 - sdf)) * 255)
            # Background gradient (deep navy to midnight blue)
            t_y = y / max(1, h - 1)
            r = 11.0 + 10.0 * (1.0 - t_y)
            g = 18.0 + 18.0 * (1.0 - t_y)
            b = 34.0 + 30.0 * (1.0 - t_y)
            # Subtle radial glow behind center
            dc = math.hypot(x - cx, y - cy) / (size * 0.5)
            glow = max(0.0, 1.0 - dc * 1.45) ** 2
            r += 18.0 * glow
            g += 75.0 * glow
            b += 110.0 * glow
            # Crystal bonds
            min_e = 1e9
            for (ax, ay), (bx, by) in edges:
                d = dist_seg(x, y, ax, ay, bx, by)
                if d < min_e:
                    min_e = d
            if min_e < stroke_w + 1.0:
                k = max(0.0, min(1.0, (stroke_w + 0.8 - min_e) / 1.4))
                r = r * (1 - k) + 56.0 * k
                g = g * (1 - k) + 189.0 * k
                b = b * (1 - k) + 248.0 * k
            # Outer ligand nodes (cyan-white)
            for vx, vy in outer:
                dn = math.hypot(x - vx, y - vy)
                if dn < node_r + 1.0:
                    k = max(0.0, min(1.0, (node_r + 0.6 - dn) / 1.2))
                    r = r * (1 - k) + 224.0 * k
                    g = g * (1 - k) + 242.0 * k
                    b = b * (1 - k) + 254.0 * k
            # Heavy metal center nucleus (amber gold)
            dc_px = math.hypot(x - cx, y - cy)
            if dc_px < core_r + 1.0:
                k = max(0.0, min(1.0, (core_r + 0.6 - dc_px) / 1.2))
                r = r * (1 - k) + 251.0 * k
                g = g * (1 - k) + 191.0 * k
                b = b * (1 - k) + 36.0 * k
            row.extend((int(min(255, r)), int(min(255, g)), int(min(255, b)), alpha))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)

for s in (16, 32, 64, 128, 256, 512):
    write_png(iconset / f"icon_{s}x{s}.png", s)
    if s <= 256:
        write_png(iconset / f"icon_{s}x{s}@2x.png", s * 2)
PY

/usr/bin/iconutil -c icns "$ICONSET" -o "$RESOURCES/AppIcon.icns" || true
rm -rf "$ICONSET"

# 3. Write macOS Info.plist (allows 127.0.0.1 local HTTP + Retina display + embedded repo fallback path)
cat > "$CONTENTS/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>CrystalX Workbench</string>
    <key>CFBundleExecutable</key>
    <string>CrystalXWorkbench</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>org.crystalx.workbench.desktop</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>CrystalX Workbench</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>2.5.0</string>
    <key>CFBundleVersion</key>
    <string>250</string>
    <key>CrystalXRepoPath</key>
    <string>${REPO}</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
        <key>NSAllowsArbitraryLoads</key>
        <true/>
    </dict>
</dict>
</plist>
PLIST

# 4. Strip any quarantine/provenance xattrs FIRST, then ad-hoc sign & verify so Finder double-click opens cleanly
/usr/bin/xattr -cr "$APP"
/usr/bin/codesign --force --deep --sign - "$APP"
/usr/bin/codesign --verify --deep --strict "$APP"
echo "Built successfully: $APP"
