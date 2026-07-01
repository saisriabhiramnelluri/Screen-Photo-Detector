"""
benchmark.py — Latency and throughput benchmarking.

Usage:
    python benchmark.py                         # Benchmark on data/real/ images
    python benchmark.py --image path/to/img.jpg # Benchmark single image

Reports:
    - Mean, median, P95, P99 latency per image
    - Device info (CPU, RAM)
    - Cost estimates (on-device vs cloud)
"""

import argparse
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np

import config
from src.utils import setup_logging, get_image_paths

logger = logging.getLogger("screen_detector.benchmark")


def get_system_info() -> dict:
    """Collect system information for the benchmark report."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "machine": platform.machine(),
    }

    try:
        import psutil
        info["cpu_count"] = psutil.cpu_count()
        info["ram_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except ImportError:
        import os
        info["cpu_count"] = os.cpu_count()
        info["ram_gb"] = "N/A (install psutil for details)"

    return info


def benchmark_predict(image_paths: list[Path], n_warmup: int, n_iter: int) -> dict:
    """
    Benchmark predict.py on a set of images.

    Args:
        image_paths: List of image paths to cycle through.
        n_warmup: Number of warm-up iterations (not timed).
        n_iter: Number of timed iterations.

    Returns:
        Dictionary with timing statistics.
    """
    from predict import predict

    n_images = len(image_paths)
    if n_images == 0:
        raise ValueError("No images provided for benchmarking")

    # Warm up (loads model, JIT compilation, caches, etc.)
    logger.info("Warming up (%d iterations)...", n_warmup)
    for i in range(n_warmup):
        predict(image_paths[i % n_images])

    # Timed runs
    logger.info("Benchmarking (%d iterations)...", n_iter)
    latencies = []

    for i in range(n_iter):
        img_path = image_paths[i % n_images]
        t0 = time.perf_counter()
        predict(img_path)
        elapsed = (time.perf_counter() - t0) * 1000  # ms
        latencies.append(elapsed)

    latencies = np.array(latencies)

    return {
        "n_iterations": n_iter,
        "n_unique_images": n_images,
        "mean_ms": float(np.mean(latencies)),
        "median_ms": float(np.median(latencies)),
        "std_ms": float(np.std(latencies)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
    }


def estimate_costs(mean_ms: float) -> dict:
    """
    Estimate deployment costs.

    Assumptions:
        - On-device: $0 (runs locally)
        - Cloud: Small CPU VM (~$0.05/hour), single-threaded
    """
    images_per_second = 1000.0 / mean_ms if mean_ms > 0 else 0
    images_per_hour = images_per_second * 3600

    # Cloud cost: ~$0.05/hour for a small CPU instance (e.g., AWS t3.small)
    cloud_hourly_rate = 0.05

    if images_per_hour > 0:
        cost_per_image = cloud_hourly_rate / images_per_hour
        cost_per_1k = cost_per_image * 1000
        cost_per_1m = cost_per_image * 1_000_000
    else:
        cost_per_image = float("inf")
        cost_per_1k = float("inf")
        cost_per_1m = float("inf")

    return {
        "on_device_cost": "$0 (runs locally)",
        "cloud_vm_hourly_rate": f"${cloud_hourly_rate:.2f}/hour",
        "cloud_cost_per_image": f"${cost_per_image:.6f}",
        "cloud_cost_per_1k": f"${cost_per_1k:.4f}",
        "cloud_cost_per_1m": f"${cost_per_1m:.2f}",
        "throughput_images_per_sec": round(images_per_second, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Screen Photo Fraud Detector")
    parser.add_argument("--image", type=str, default=None, help="Single image to benchmark")
    parser.add_argument("--warmup", type=int, default=config.BENCHMARK_WARMUP)
    parser.add_argument("--iterations", type=int, default=config.BENCHMARK_ITERATIONS)
    args = parser.parse_args()

    setup_logging()

    # Collect images
    if args.image:
        image_paths = [Path(args.image)]
    else:
        # Use all available images
        image_paths = []
        for subdir in [config.REAL_DIR, config.SCREEN_DIR]:
            if subdir.is_dir():
                image_paths.extend(get_image_paths(subdir))

    if not image_paths:
        logger.error("No images found for benchmarking.")
        logger.error("Provide --image or add images to data/real/ and data/screen/")
        sys.exit(1)

    logger.info("Found %d images for benchmarking", len(image_paths))

    # System info
    sys_info = get_system_info()
    logger.info("System: %s", sys_info["platform"])
    logger.info("Processor: %s", sys_info["processor"])

    # Benchmark
    results = benchmark_predict(image_paths, args.warmup, args.iterations)

    # Cost estimates
    costs = estimate_costs(results["mean_ms"])

    # Report
    logger.info("=" * 60)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 60)
    logger.info("Device:      %s", sys_info["processor"])
    logger.info("Iterations:  %d", results["n_iterations"])
    logger.info("")
    logger.info("Latency:")
    logger.info("  Mean:      %.1f ms/image", results["mean_ms"])
    logger.info("  Median:    %.1f ms/image", results["median_ms"])
    logger.info("  Std:       %.1f ms", results["std_ms"])
    logger.info("  P95:       %.1f ms", results["p95_ms"])
    logger.info("  P99:       %.1f ms", results["p99_ms"])
    logger.info("")
    logger.info("Throughput:  %.1f images/sec", costs["throughput_images_per_sec"])
    logger.info("")
    logger.info("Cost Estimates:")
    logger.info("  On-device:     %s", costs["on_device_cost"])
    logger.info("  Cloud/1K:      %s", costs["cloud_cost_per_1k"])
    logger.info("  Cloud/1M:      %s", costs["cloud_cost_per_1m"])
    logger.info("=" * 60)

    # Save results
    import json
    report = {
        "system": sys_info,
        "latency": results,
        "costs": costs,
    }
    report_path = config.REPORT_DIR / "benchmark.json"
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved benchmark report to %s", report_path)


if __name__ == "__main__":
    main()
