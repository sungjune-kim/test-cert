# -*- coding: utf-8 -*-
import argparse
import json
import os

import cv2
import numpy as np
from tqdm import tqdm
import torch
from nerf.utils import get_rays

def extract_dct_watermark_rgb(
    image_rgb: np.ndarray,
    num_bits: int,
    delta: float = 18.0,
    repetitions: int = 10,
    seed: int = 42,
) -> str:
    """
    Extract a watermark from an RGB uint8 image.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected image shape (H, W, 3).")

    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
    y_channel = ycrcb[:, :, 0]

    return extract_dct_watermark(
        y_channel,
        num_bits=num_bits,
        delta=delta,
        repetitions=repetitions,
        seed=seed,
    )

def extract_dct_watermark(
    image: np.ndarray,
    num_bits: int,
    delta: float = 18.0,
    repetitions: int = 5,
    seed: int = 42,
) -> str:
    """
    Extract a binary watermark embedded by embed_dct_watermark().
    """
    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image.")
    if image.dtype != np.uint8:
        raise ValueError("Expected image dtype uint8.")
    if num_bits <= 0:
        raise ValueError("num_bits must be positive.")

    height, width = image.shape
    block_size = 8

    usable_height = height - height % block_size
    usable_width = width - width % block_size

    block_coordinates = [
        (row, col)
        for row in range(0, usable_height, block_size)
        for col in range(0, usable_width, block_size)
    ]

    required_blocks = num_bits * repetitions
    if required_blocks > len(block_coordinates):
        raise ValueError("Image does not contain enough blocks.")

    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(
        len(block_coordinates),
        size=required_blocks,
        replace=False,
    )

    coefficient_position = (3, 4)
    votes = [[] for _ in range(num_bits)]

    float_image = image.astype(np.float32)

    for embedding_index, block_index in enumerate(selected_indices):
        bit_index = embedding_index % num_bits
        row, col = block_coordinates[block_index]

        block = float_image[row : row + 8, col : col + 8]
        dct_block = cv2.dct(block - 128.0)

        u, v = coefficient_position
        quantization_index = int(np.round(dct_block[u, v] / delta))
        extracted_bit = quantization_index % 2

        votes[bit_index].append(extracted_bit)

    # Majority voting over repeated copies.
    decoded_bits = [
        int(np.mean(bit_votes) >= 0.5)
        for bit_votes in votes
    ]

    return "".join(map(str, decoded_bits))














def parse_args():
    parser = argparse.ArgumentParser(description="Measure bit accuracy from rendered NeRF images.")
    parser.add_argument("--render_results", type=str, required=True,
                        help="Workspace path, e.g. outputs/chair_bit_watermarked, or a directory containing results/test.")
    parser.add_argument("--watermarked_dataset", type=str, required=True,
                        help="Watermarked dataset path containing setting.json and transforms_test_watermark.json.")
    parser.add_argument("--n_test", type=int, default=None,
                        help="Number of test renderings to evaluate. Defaults to all frames in transforms_test_watermark.json.")
    parser.add_argument("--image_dir", type=str, default=None,
                        help="Optional direct path to rendered RGB images. Defaults to <render_results>/results/test.")
    parser.add_argument("--image_prefix", type=str, default="ngp",
                        help="Rendered image prefix. Default expects ngp_000000_rgb.png.")
    parser.add_argument("--bit_threshold", type=float, default=None,
                        help="Optional fixed threshold. If omitted, each image uses median bit-band energy.")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional JSON output path. Defaults to <render_results>/bit_accuracy_results.json.")
    return parser.parse_args()









def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def get_image_dir(render_results, image_dir):
    if image_dir is not None:
        return image_dir
    return os.path.join(render_results, "results", "test")


def validate_settings(settings):
    if settings.get("watermark_type") != "bit_frequency_notch":
        raise ValueError("setting.json is not a bit watermark dataset. Expected watermark_type='bit_frequency_notch'.")

    required_keys = ["mean_dis", "watermark_bits", "bit_regions"]
    missing = [key for key in required_keys if key not in settings]
    if missing:
        raise ValueError(f"setting.json is missing required keys: {missing}")

    bits = settings["watermark_bits"]
    regions = settings["bit_regions"]
    if len(bits) != len(regions):
        raise ValueError("watermark_bits and bit_regions must have the same length.")
    if any(bit not in "01" for bit in bits):
        raise ValueError("watermark_bits must be a binary string.")


def scaled_region(region, pose, mean_dis):
    min_f, max_f = region
    translation = pose[:3, 3]
    camera_z = pose[:3, 2]
    distance = abs(float(np.dot(translation, camera_z)))
    return min_f / mean_dis * distance, max_f / mean_dis * distance


def create_ring_weights(distances, region, pose, mean_dis):
    min_f_scaled, max_f_scaled = scaled_region(region, pose, mean_dis)
    center = (min_f_scaled + max_f_scaled) / 2.0
    width = max(max_f_scaled - min_f_scaled, 1e-6)
    sigma = max(width / 4.0, 1e-6)
    weights = np.exp(-((distances - center) ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    return weights


def image_spectrum(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    spectra = []
    for channel in range(3):
        f_transform = np.fft.fft2(image_rgb[:, :, channel])
        f_transform_shifted = np.fft.fftshift(f_transform)
        spectra.append(np.log1p(np.abs(f_transform_shifted)))
    return np.stack(spectra, axis=-1)


def extract_bits(image_bgr, pose, settings, distances, bit_threshold=None):
    spectrum = image_spectrum(image_bgr)
    mean_dis = settings["mean_dis"]

    energies = []
    for region in settings["bit_regions"]:
        weights = create_ring_weights(distances, region, pose, mean_dis)
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-12:
            energies.append(0.0)
            continue

        channel_energies = []
        for channel in range(3):
            channel_energies.append(float(np.sum(weights * spectrum[:, :, channel]) / weight_sum))
        energies.append(float(np.mean(channel_energies)))

    threshold = float(bit_threshold) if bit_threshold is not None else float(np.median(energies))
    extracted_bits = "".join("1" if energy < threshold else "0" for energy in energies)
    return extracted_bits, energies, threshold


def bit_accuracy(target_bits, extracted_bits):
    correct = sum(target == extracted for target, extracted in zip(target_bits, extracted_bits))
    return correct / len(target_bits)


def rand_poses(size, device, radius=1, theta_range=[np.pi/3, 2*np.pi/3], phi_range=[0, 2*np.pi]):
    ''' generate random poses from an orbit camera
    Args:
        size: batch size of generated poses.
        device: where to allocate the output.
        radius: camera radius
        theta_range: [min, max], should be in [0, \\pi]
        phi_range: [min, max], should be in [0, 2\\pi]
    Return:
        poses: [size, 4, 4]
    '''
    
    def normalize(vectors):
        return vectors / (torch.norm(vectors, dim=-1, keepdim=True) + 1e-10)

    thetas = torch.rand(size, device=device) * (theta_range[1] - theta_range[0]) + theta_range[0]
    phis = torch.rand(size, device=device) * (phi_range[1] - phi_range[0]) + phi_range[0]

    centers = torch.stack([
        radius * torch.sin(thetas) * torch.sin(phis),
        radius * torch.cos(thetas),
        radius * torch.sin(thetas) * torch.cos(phis),
    ], dim=-1) # [B, 3]

    # lookat
    forward_vector = - normalize(centers)
    up_vector = torch.FloatTensor([0, -1, 0]).to(device).unsqueeze(0).repeat(size, 1) # confused at the coordinate system...
    right_vector = normalize(torch.cross(forward_vector, up_vector, dim=-1))
    up_vector = normalize(torch.cross(right_vector, forward_vector, dim=-1))

    poses = torch.eye(4, dtype=torch.float, device=device).unsqueeze(0).repeat(size, 1, 1)
    poses[:, :3, :3] = torch.stack((right_vector, up_vector, forward_vector), dim=-1)
    poses[:, :3, 3] = centers

    return poses




def main():
    args = parse_args()

    settings_path = os.path.join(args.watermarked_dataset, "setting.json")
    transforms_path = os.path.join(args.watermarked_dataset, "transforms_test_watermark.json")
    settings = read_json(settings_path)
    transforms = read_json(transforms_path)
    validate_settings(settings)

    image_dir = get_image_dir(args.render_results, args.image_dir)

    output_path = args.output or os.path.join(args.render_results, "bit_accuracy_results.json")
    n_test = args.n_test if args.n_test is not None else len(transforms["frames"])
    n_test = min(n_test, len(transforms["frames"]))

    target_bits = settings["watermark_bits"]
    per_image = []
    skipped = []
    distances_cache = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for i in tqdm(range(n_test), desc="Measuring bit accuracy"):
        image_path = os.path.join(image_dir, f"{args.image_prefix}_{i:06d}_rgb.png")
        if not os.path.exists(image_path):
            skipped.append({"index": i, "reason": "missing_image", "path": image_path})
            continue

        image = cv2.imread(image_path)
        from pdb import set_trace as st

        intrinsics = np.array([1111.11103119, 1111.11103119,  400.,  400.])
        poses = rand_poses(1, device, radius=3.22490286827087)
        s = np.sqrt(800 * 800 / 4096) 
        rH, rW = int(800 / s), int(800 / s)
        rays = get_rays(poses, intrinsics / s, rH, rW, 4096)
        
        image = torch.tensor(image).unsqueeze(0).to(device)
        
        ray_images = torch.gather(image.view(1, -1, 3), 1, torch.stack(3 * [rays['inds']], -1))
        st()
        # extracted_bits = extract_dct_watermark_rgb(
        #     image,
        #     num_bits=len(target_bits),
        #     delta=18.0,
        #     repetitions=10,
        #     seed=1234,
        # )
        

        acc = bit_accuracy(target_bits, extracted_bits)
        per_image.append({
            "index": i,
            "image_path": image_path,
            "target_bits": target_bits,
            "extracted_bits": extracted_bits,
            "bit_accuracy": acc,
            # "threshold": threshold,
            # "energies": energies,
        })

    bit_accs = [item["bit_accuracy"] for item in per_image]
    mean_bit_acc = float(np.mean(bit_accs)) if bit_accs else 0.0
    result = {
        "target_bits": target_bits,
        "num_bits": len(target_bits),
        "num_requested": n_test,
        "num_evaluated": len(per_image),
        "num_skipped": len(skipped),
        "mean_bit_accuracy": mean_bit_acc,
        "bit_error_rate": 1.0 - mean_bit_acc,
        "per_image": per_image,
        "skipped": skipped,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=4)

    print(f"Target bits: {target_bits}")
    print(f"Evaluated: {len(per_image)} / {n_test}")
    print(f"Mean Bit Accuracy: {mean_bit_acc:.6f}")
    print(f"Bit Error Rate: {1.0 - mean_bit_acc:.6f}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
