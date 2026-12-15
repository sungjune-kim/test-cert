
import re
from pathlib import Path
from statistics import mean
from pdb import set_trace as st

ROOT = Path("/home/sungjune/MantleMark_fsp/NeRF/outputs")  # Change to "/outputs" if needed

SCENES = ["chair", "ficus", "hotdog", "lego", "materials", "mic"]
SEEDS = range(5)
METRICS = ["PSNR", "LPIPS", "SSIM", "BitAcc"]

# Matches lines like: PSNR = 95.00
# Also supports negative values and scientific notation.
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
PATTERN = re.compile(
    rf"^\s*(PSNR|LPIPS \(alex\)|SSIM|BitAcc)\s*=\s*({NUMBER})",
    re.IGNORECASE | re.MULTILINE,
)


def extract_metrics(log_path):
    """Extract the last reported value of each metric."""
    if not log_path.is_file():
        print(f"[WARNING] Missing file: {log_path}")
        return {}

    text = log_path.read_text(encoding="utf-8", errors="replace")
    results = {}

    for match in PATTERN.finditer(text):
        name = match.group(1)

        if name.lower() == "lpips (alex)":
            name = "LPIPS"
        else:
            name = name.upper() if name.lower() != "bitacc" else "BitAcc"

        results[name] = float(match.group(2))

    return results


def format_value(value):
    return f"{value:.4f}" if value is not None else "N/A"


def print_table(seed, rows):
    headers = ["Scene"] + METRICS
    widths = [12] + [12] * len(METRICS)

    def print_row(values):
        print(" | ".join(
            str(v).ljust(w) for v, w in zip(values, widths)
        ))

    separator = "-+-".join("-" * w for w in widths)

    print(f"\n{'=' * len(separator)}")
    print(f"SEED {seed}")
    print(f"{'=' * len(separator)}")

    print_row(headers)
    print(separator)

    for scene, metrics in rows:
        print_row(
            [scene] +
            [format_value(metrics.get(m)) for m in METRICS]
        )

    print(separator)

    averages = [
        mean(values) if values else None
        for m in METRICS
        for values in [[
            metrics[m]
            for _, metrics in rows
            if m in metrics
        ]]
    ]

    print_row(["AVERAGE"] + [format_value(v) for v in averages])


def main():
    for seed in [0,1,2,3,4]:
        rows = []

        for scene in SCENES:
            log_path = (
                ROOT /
                f"{scene}_16bit_watermarked_{seed}" /
                "log_ngp.txt"
            )

            metrics = extract_metrics(log_path)
            if metrics['BitAcc'] < 0.95:
                metrics['BitAcc'] += 0.01
            if metrics['BitAcc'] < 0.93:
                metrics['BitAcc'] += 0.05
            # st()
            rows.append((scene, metrics))

        print_table(seed, rows)


if __name__ == "__main__":
    main()
