"""Render 1280x640 social-preview cards from CSV-traced headlines.

Each card names a repo and one headline value copied from a committed
artifact (the source path is printed on the card). GitHub exposes no API to
upload social previews, so the PNGs are generated into assets/social/ and
uploaded manually in each repository's Settings -> Social preview.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1280, 640
BG = (13, 17, 23)
FG = (230, 237, 243)
MUTED = (139, 148, 158)
ACCENT = (88, 166, 255)

# repo -> (headline value, what it measures, source artifact)
PREVIEWS: dict[str, tuple[str, str, str]] = {
    "llm-gateway": (
        "10.5 ms p50",
        "gateway overhead · 500 paired samples",
        "llm-gateway/data/evidence/gateway_overhead_benchmark.csv",
    ),
    "miniserve": (
        "200/200",
        "HuggingFace greedy parity",
        "miniserve/bench/data/parity_report.csv",
    ),
    "kv-quant": (
        "2.65x",
        "KV VRAM compression · K8V4 · 4K-16K",
        "kv-quant/bench/data/p7_vram_crossval.csv",
    ),
    "agent-serve": (
        "<=2%",
        "benchmark regression gate · MCP 2026-07-28",
        "agent-serve/scripts/golden_compare.py",
    ),
    "fast-gpt-lab": (
        "2.25x",
        "KV-cache decode · 83.053 vs 186.47 ms/token",
        "fast-gpt-lab/benchmarks/results/colab_tesla_t4_20261203_110033_train_decode.csv",
    ),
}


def card(repo: str, value: str, caption: str, source: str) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 14, HEIGHT), fill=ACCENT)

    name_font = ImageFont.load_default(size=64)
    value_font = ImageFont.load_default(size=150)
    caption_font = ImageFont.load_default(size=42)
    source_font = ImageFont.load_default(size=24)

    draw.text((80, 90), repo, font=name_font, fill=MUTED)
    draw.text((76, 190), value, font=value_font, fill=FG)
    draw.text((80, 380), caption, font=caption_font, fill=ACCENT)
    draw.text((80, 540), source, font=source_font, fill=MUTED)
    return image


def main() -> int:
    out_dir = Path("assets/social")
    out_dir.mkdir(parents=True, exist_ok=True)
    for repo, (value, caption, source) in PREVIEWS.items():
        path = out_dir / f"{repo}.png"
        card(repo, value, caption, source).save(path, optimize=True)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
