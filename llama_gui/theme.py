"""Detect the system's light/dark preference and accent color on Linux, Windows and macOS.

Returns {"dark": bool | None, "accent": "#rrggbb" | None}. None means "unknown":
the UI then falls back to CSS prefers-color-scheme and a default accent.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys

# GNOME 47+ accent names -> libadwaita colors
GNOME_ACCENTS = {
    "blue": "#3584e4", "teal": "#2190a4", "green": "#3a944a", "yellow": "#c88800",
    "orange": "#ed5b00", "red": "#e62d42", "pink": "#d56199", "purple": "#9141ac",
    "slate": "#6f8396",
}
# Ubuntu Yaru theme variants (older Ubuntu releases encode the accent in the theme name)
YARU_ACCENTS = {
    "bark": "#787859", "sage": "#657b69", "olive": "#4b8501", "viridian": "#03875b",
    "prussiangreen": "#308280", "blue": "#0073e5", "purple": "#7764d8",
    "magenta": "#b34cb3", "red": "#da3450", "orange": "#e95420",
}
# macOS AppleAccentColor values
MAC_ACCENTS = {
    "-1": "#8c8c8c", "0": "#ff5257", "1": "#f7821b", "2": "#ffc600", "3": "#62ba46",
    "4": "#007aff", "5": "#a550a7", "6": "#f74f9e",
}


def _run(cmd: list[str], timeout: float = 2.0) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _hex(r: float, g: float, b: float) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, round(c * 255))) for c in (r, g, b)))


# ---------------------------------------------------------------------- Linux

def _portal_read(key: str) -> str | None:
    return _run(["gdbus", "call", "--session", "--dest", "org.freedesktop.portal.Desktop",
                 "--object-path", "/org/freedesktop/portal/desktop",
                 "--method", "org.freedesktop.portal.Settings.ReadOne",
                 "org.freedesktop.appearance", key])


def _linux() -> dict:
    dark = accent = None

    # 1. XDG desktop portal: works on GNOME, KDE and others
    out = _portal_read("color-scheme")
    if out:
        m = re.search(r"uint32 (\d)", out)
        if m:
            dark = {"1": True, "2": False}.get(m.group(1))  # 0 = no preference
    out = _portal_read("accent-color")
    if out:
        nums = re.findall(r"[-\d.]+(?:e[-+]?\d+)?", out)
        if len(nums) >= 3:
            rgb = [float(n) for n in nums[:3]]
            if all(0 <= c <= 1 for c in rgb):  # out-of-range = "unset"
                accent = _hex(*rgb)

    # 2. GNOME gsettings
    if dark is None or accent is None:
        scheme = _run(["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"])
        theme = (_run(["gsettings", "get", "org.gnome.desktop.interface", "gtk-theme"]) or "").strip("'")
        if dark is None and scheme:
            if "dark" in scheme:
                dark = True
            elif "light" in scheme:
                dark = False
        if dark is None and theme:
            dark = theme.lower().endswith("-dark")
        if accent is None:
            name = (_run(["gsettings", "get", "org.gnome.desktop.interface", "accent-color"]) or "").strip("'")
            if name in GNOME_ACCENTS:
                accent = GNOME_ACCENTS[name]
            elif theme.lower().startswith("yaru"):
                parts = theme.lower().split("-")
                variant = parts[1] if len(parts) > 1 and parts[1] != "dark" else None
                accent = YARU_ACCENTS.get(variant, "#e95420")  # plain Yaru = Ubuntu orange
    return {"dark": dark, "accent": accent}


# -------------------------------------------------------------------- Windows

def _windows() -> dict:
    dark = accent = None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            dark = winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
    except OSError:
        pass
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\DWM") as k:
            v = winreg.QueryValueEx(k, "AccentColor")[0]  # 0xAABBGGRR
            accent = "#{:02x}{:02x}{:02x}".format(v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF)
    except OSError:
        pass
    return {"dark": dark, "accent": accent}


# ---------------------------------------------------------------------- macOS

def _mac() -> dict:
    style = _run(["defaults", "read", "-g", "AppleInterfaceStyle"])
    dark = style == "Dark"  # key is absent in light mode
    value = _run(["defaults", "read", "-g", "AppleAccentColor"])
    accent = MAC_ACCENTS.get(value or "", "#007aff")  # absent = default blue
    return {"dark": dark, "accent": accent}


def detect() -> dict:
    if sys.platform == "win32":
        return _windows()
    if sys.platform == "darwin":
        return _mac()
    return _linux()


if __name__ == "__main__":
    print(detect())
