# -*- coding: utf-8 -*-
import configargparse
import os
import shutil
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import json
from nerf.utils import *
from tqdm import tqdm
from pdb import set_trace as st

def embed_dct_watermark_rgb(
    image_rgb: np.ndarray,
    bit_string: str,
    delta: float = 18.0,
    repetitions: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """
    Embed a watermark into an RGB uint8 image.

    Parameters
    ----------
    image_rgb:
        Array of shape (H, W, 3), dtype uint8, range 0-255.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected image shape (H, W, 3).")

    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    # OpenCV uses YCrCb ordering.
    ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)

    y_channel = ycrcb[:, :, 0]

    watermarked_y = embed_dct_watermark(
        y_channel,
        bit_string=bit_string,
        delta=delta,
        repetitions=repetitions,
        seed=seed,
    )

    watermarked_ycrcb = ycrcb.copy()
    watermarked_ycrcb[:, :, 0] = watermarked_y

    watermarked_rgb = cv2.cvtColor(
        watermarked_ycrcb,
        cv2.COLOR_YCrCb2RGB,
    )

    return watermarked_rgb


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

def _validate_bits(bit_string):
    # if not bit_string or any(bit not in "01" for bit in bit_string):
    #     raise ValueError("bit_string must contain only '0' and '1'.")
    return [int(bit) for bit in bit_string]


def _embed_coefficient(value: float, bit: int, delta: float) -> float:
    """
    QIM embedding:
      bit 0 -> even quantization index
      bit 1 -> odd quantization index
    """
    index = int(np.round(value / delta))

    if index % 2 != bit:
        lower = index - 1
        upper = index + 1

        # Choose the nearest index with the required parity.
        candidates = [i for i in (lower, upper) if i % 2 == bit]
        index = min(candidates, key=lambda i: abs(value - i * delta))

    return index * delta


def embed_dct_watermark(
    image: np.ndarray,
    bit_string: str,
    delta: float = 18.0,
    repetitions: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """
    Embed a binary watermark into a grayscale uint8 image.

    Parameters
    ----------
    image:
        2D uint8 grayscale image.
    bit_string:
        Binary message, e.g. "10101".
    delta:
        Quantization strength. Larger values improve robustness but may
        reduce visual quality.
    repetitions:
        Number of blocks used for each bit.
    seed:
        Seed controlling which blocks are selected.

    Returns
    -------
    watermarked:
        Watermarked uint8 image.
    """
    bits = _validate_bits(bit_string)

    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image.")
    if image.dtype != np.uint8:
        raise ValueError("Expected image dtype uint8.")
    if delta <= 0:
        raise ValueError("delta must be positive.")

    height, width = image.shape
    block_size = 8

    usable_height = height - height % block_size
    usable_width = width - width % block_size

    block_coordinates = [
        (row, col)
        for row in range(0, usable_height, block_size)
        for col in range(0, usable_width, block_size)
    ]

    required_blocks = len(bits) * repetitions
    if required_blocks > len(block_coordinates):
        raise ValueError(
            f"Not enough 8x8 blocks: need {required_blocks}, "
            f"but only {len(block_coordinates)} are available."
        )

    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(
        len(block_coordinates),
        size=required_blocks,
        replace=False,
    )

    watermarked = image.astype(np.float32).copy()

    # Mid-frequency coefficient. Avoid (0, 0), which is the DC coefficient.
    coefficient_position = (3, 4)

    for embedding_index, block_index in enumerate(selected_indices):
        bit = bits[embedding_index % len(bits)]
        row, col = block_coordinates[block_index]

        block = watermarked[row : row + 8, col : col + 8]

        # Center pixel values before DCT.
        dct_block = cv2.dct(block - 128.0)

        u, v = coefficient_position
        dct_block[u, v] = _embed_coefficient(
            dct_block[u, v],
            bit,
            delta,
        )

        reconstructed = cv2.idct(dct_block) + 128.0
        watermarked[row : row + 8, col : col + 8] = reconstructed

    return np.clip(np.rint(watermarked), 0, 255).astype(np.uint8)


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


















def config_parser():
    parser = configargparse.ArgumentParser(description='PyTorch CIFAR100 Training')
    parser.add_argument('--input_data_path', type=str, required=True, help='input data path')
    parser.add_argument('--output_data_path', type=str, required=True, help='output data path')
    parser.add_argument('--min_f', type=float, default=70, help='Minimum frequency')
    parser.add_argument('--max_f', type=float, default=100, help='Maximum frequency')
    parser.add_argument('--watermark_strength', type=float, default=1.0, help='watermark_strength')
    parser.add_argument('--watermark_bits', type=str, default=None, help='Optional binary payload, e.g. 10110010. If set, bit-wise frequency bands are used.')

    args = parser.parse_args()
    if args.watermark_bits is not None:
        args.watermark_bits = args.watermark_bits.strip()
        if len(args.watermark_bits) == 0 or any(bit not in '01' for bit in args.watermark_bits):
            raise ValueError('--watermark_bits must be a non-empty binary string.')
    return args

def plot_and_save_spectrum(image, save_path=None, image_file=None):
    _, _, c = image.shape
    for channel in range(c):

        single_channel = image[:, :, channel]

        f_transform = np.fft.fft2(single_channel)
        f_transform_shifted = np.fft.fftshift(f_transform)

        magnitude_spectrum = 20 * np.log(np.abs(f_transform_shifted) + 1)
        phase_spectrum = np.angle(f_transform_shifted)

        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        plt.imshow(magnitude_spectrum, cmap='viridis')
        plt.title('amplitude')
        plt.colorbar()

        plt.subplot(1, 2, 2)
        plt.imshow(phase_spectrum, cmap='viridis')
        plt.title('phase')
        plt.colorbar()

        plt.suptitle('Fourier Transform')
        
        if save_path:
            save_path_fft = os.path.join(save_path, f'{os.path.splitext(image_file)[0]}_channel_{channel}.png')
            plt.savefig(save_path_fft)
        plt.close()

def get_plane_coordinates(pose_matrix, size=800):

    pose = np.array(pose_matrix).reshape(4, 4)
    camera_position = pose[:3, 3]
    camera_direction = pose[:3, 2]

    view_direction = camera_direction
    view_direction /= np.linalg.norm(view_direction)

    up = np.array([0, 1, 0])
    if np.allclose(view_direction, up) or np.allclose(view_direction, -up):
        up = np.array([1, 0, 0])
    right = np.cross(view_direction, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, view_direction)
    up /= np.linalg.norm(up)

    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(x, y)

    points = np.zeros((size, size, 3))
    for i in range(size):
        for j in range(size):
            points[i, j] = xx[i, j] * right + yy[i, j] * up + camera_position

    return points

def is_point_in_ellipsoid(point, center, axes):
    x, y, z = point - center
    a, b, c = axes
    return (x/a)**2 + (y/b)**2 + (z/c)**2 <= 1

def generate_ellipsoid_mask(points, inner_axes, outer_axes, center):
    size = points.shape[0]
    mask = np.ones((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            point = points[i, j]
            if is_point_in_ellipsoid(point, center, outer_axes) and not is_point_in_ellipsoid(point, center, inner_axes):
                mask[i, j] = 0
    return mask

def create_ring_watermark(rows, cols, pose, mean_dis, min_f, max_f):
    mask = np.zeros((rows, cols), np.float32)
    crow, ccol = rows // 2, cols // 2
    

    T = pose[:3, 3]
    Rz = pose[:3, 2]
    z_projection_length = np.dot(T, Rz)
    dis = abs(z_projection_length)
    
    min_f_scaled = min_f / mean_dis * dis
    max_f_scaled = max_f / mean_dis * dis
    

    ring_center = (min_f_scaled + max_f_scaled) / 2
    ring_width = (max_f_scaled - min_f_scaled) / 2
    

    for i in range(rows):
        for j in range(cols):
            distance = np.sqrt((i - crow)**2 + (j - ccol)**2)

            mask[i, j] = np.exp(-(distance - ring_center)**2 / (2 * (ring_width/2)**2))
    
    return mask

def make_bit_regions(min_f, max_f, watermark_bits):
    num_bits = len(watermark_bits)
    edges = np.linspace(min_f, max_f, num_bits + 1)
    return [[float(edges[i]), float(edges[i + 1])] for i in range(num_bits)]

def create_bit_watermark(rows, cols, pose, mean_dis, bit_regions, watermark_bits):
    mask = np.zeros((rows, cols), np.float32)

    for bit, (region_min_f, region_max_f) in zip(watermark_bits, bit_regions):
        if bit == '0':
            continue

        bit_mask = create_ring_watermark(rows, cols, pose, mean_dis, region_min_f, region_max_f)
        mask = np.maximum(mask, bit_mask)

    return np.clip(mask, 0.0, 1.0)

def freq_modify(image):

    rows, cols, c = image.shape
    crow, ccol = rows // 2, cols // 2
    
    short_len = min(rows, cols)
    min_f = 70
    max_f = 100
    interval = int(float(max_f - min_f) / 3)

    mask = np.ones((rows, cols), np.uint8)
    
    for i in range(rows):
        for j in range(cols):
            distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
#             if (distance >= min_f and distance <= (min_f + interval)) or (distance >= (max_f - interval) and distance <= max_f) :
            if distance >= min_f and distance <= max_f :
                mask[i, j] = 0
    # save_path = os.path.join("./test.png")
    # cv2.imwrite(save_path, mask*255)         

    # for i in range(rows):
    #     for j in range(cols):
    #         distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
    #         if 70 <= distance <= 100:
    #             phase_spectrum[i, j] = 0
    modified_image = np.zeros_like(image)
    # mask = np.expand_dims(mask, axis=2)
    for channel in range(c):

        single_channel = image[:, :, channel]

        f_transform = np.fft.fft2(single_channel)
        f_transform_shifted = np.fft.fftshift(f_transform)

        magnitude_spectrum = np.abs(f_transform_shifted)
        phase_spectrum = np.angle(f_transform_shifted)
        magnitude_spectrum = magnitude_spectrum * mask
        # phase_spectrum = phase_spectrum * mask

        f_transform_modified = magnitude_spectrum*np.exp(1j*phase_spectrum)

        f_transform_shifted = np.fft.ifftshift(f_transform_modified)
        new_single_channel = np.fft.ifft2(f_transform_shifted)
        new_single_channel = np.abs(new_single_channel)
        new_single_channel = np.clip(new_single_channel, 0, 255)
        modified_image[:, :, channel] = new_single_channel

    return modified_image

def freq_modify_with_pose(image, pose, mean_dis, args):
    rows, cols, c = image.shape
    

    if args.watermark_bits is None:
        mask = create_ring_watermark(rows, cols, pose, mean_dis, args.min_f, args.max_f)
    else:
        
        bit_regions = make_bit_regions(args.min_f, args.max_f, args.watermark_bits)
        mask = create_bit_watermark(rows, cols, pose, mean_dis, bit_regions, args.watermark_bits)
        img = (mask * 255).clip(0, 255).astype(np.uint8)
        Image.fromarray(img).save("output.png")
        st()

    watermark_strength = args.watermark_strength
    
    modified_image = np.zeros_like(image)
    
    for channel in range(c):

        single_channel = image[:, :, channel]
        

        f_transform = np.fft.fft2(single_channel)
        f_transform_shifted = np.fft.fftshift(f_transform)
        

        magnitude_spectrum = np.abs(f_transform_shifted)
        phase_spectrum = np.angle(f_transform_shifted)
        

        magnitude_spectrum = magnitude_spectrum * (1 - watermark_strength * mask)
        

        f_transform_modified = magnitude_spectrum * np.exp(1j * phase_spectrum)
        

        f_transform_shifted = np.fft.ifftshift(f_transform_modified)
        new_single_channel = np.fft.ifft2(f_transform_shifted)
        new_single_channel = np.abs(new_single_channel)
        

        modified_image[:, :, channel] = np.clip(new_single_channel, 0, 255)
    
    return modified_image

def watermark(image):

    rows, cols, c = image.shape
    crow, ccol = rows // 2, cols // 2

    mask = np.zeros((rows, cols), np.float32)
    
    for i in range(rows):
        for j in range(cols):
            distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
            if distance >= 70 and distance <= 100:
                mask[i, j] = 1
    
    watermark_pattern = np.zeros_like(image)
#     mask = np.clip(mask*255, 0, 255)
    for channel in range(c):
        img_back = np.real(np.fft.ifft2(np.fft.ifftshift(mask)))
        watermark_pattern[:, :, channel] = np.fft.fftshift(np.uint8(255 * (img_back - np.min(img_back)) / (np.max(img_back) - np.min(img_back))))

    return watermark_pattern

def log(self, *args, **kwargs):
    if self.local_rank == 0:
        if not self.mute: 
            #print(*args)
            self.console.print(*args, **kwargs)
        if self.log_ptr: 
            print(*args, file=self.log_ptr)
            self.log_ptr.flush() # write immediately to file

def watermark_freq(image):

    rows, cols, c = image.shape
    crow, ccol = rows // 2, cols // 2

    mask = np.ones((rows, cols), np.float32)
    
    for i in range(rows):
        for j in range(cols):
            distance = np.sqrt((i - crow)**2 + (j - ccol)**2)
            if distance >= 70 and distance <= 100:
                mask[i, j] = 0
    
    watermark_pattern = np.zeros_like(image)
    mask = np.clip(mask*255, 0, 255)
    for channel in range(c):
        watermark_pattern[:, :, channel] = mask

    return watermark_pattern

def calculate_average_z_projection_length(data):
    z_projection_lengths = []
    
    for frame in data['frames']:
        pose = frame['transform_matrix']
        
        # Convert the transform matrix to a numpy array for easier manipulation
        pose_matrix = np.array(pose)
        
        # Extract the translation vector T
        T = pose_matrix[:3, 3]
        
        # Extract the third column of the rotation matrix (camera's z-axis direction)
        Rz = pose_matrix[:3, 2]
        
        # Calculate the projection length of T on Rz
        z_projection_length = np.dot(T, Rz)
        
        # Take the absolute value of the projection length
        z_projection_length = abs(z_projection_length)
        
        # Append the absolute projection length to the list
        z_projection_lengths.append(z_projection_length)
    
    # Calculate the mean absolute projection length
    mean_z_projection_length = np.mean(z_projection_lengths)
    
    return mean_z_projection_length

def w_generator(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    metrics = [PSNRMeter(), LPIPSMeter(device=device), SSIMMeter()]
    input_data_path = args.input_data_path
    output_data_path = args.output_data_path
    
    if os.path.exists(output_data_path):
        output_data_path_base = output_data_path
        counter = 1
        while os.path.exists(output_data_path):
            output_data_path = f"{output_data_path_base}_{counter}"
            counter += 1

    os.makedirs(output_data_path)

    shutil.copytree(input_data_path, output_data_path, dirs_exist_ok=True)

    # for name in ["train"]:
    for name in ["train", "val", "test"]:
        # rgb_path_original = os.path.join(output_data_path, f"{name}_original")
        # pose_path_original = os.path.join(output_data_path, f"transforms_{name}_original.json")

        # rgb_path = os.path.join(output_data_path, f"{name}")
        pose_path = os.path.join(output_data_path, f"transforms_{name}.json")
        
        # os.rename(rgb_path, rgb_path_original)
        # os.rename(pose_path, pose_path_original)
    
        # os.makedirs(rgb_path)
        # os.makedirs(pose_path)
    
        with open(pose_path, 'r') as f:
            data = json.load(f)
        if name == "train":
            mean_dis = calculate_average_z_projection_length(data)
        for frame in tqdm(data['frames'], desc="Processing frames"):
            file_path = frame['file_path']
            
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(output_data_path, file_path.lstrip('./'))
            else:
                image_path = os.path.join(output_data_path, file_path.lstrip('./') + '.png')
            
            pose = frame['transform_matrix']
            pose_matrix = np.array(pose)
            if os.path.isfile(image_path):

                image = Image.open(image_path)
                if image.mode == 'RGBA':
                    r, g, b, alpha = image.split()
                    alpha = np.array(alpha).astype(np.float32) / 255.0
                    b = b*alpha + (1 - alpha)*255
                    g = g*alpha + (1 - alpha)*255
                    r = r*alpha + (1 - alpha)*255
                    b = b.astype(np.uint8)
                    g = g.astype(np.uint8)
                    r = r.astype(np.uint8)
                    image = cv2.merge([b, g, r])
                else:
                    image = cv2.imread(image_path)
            else:
                raise Exception(f"{image_path} not exist")
            # image_w = freq_modify_with_pose(image, pose_matrix, mean_dis, args)
            
            image_w = embed_dct_watermark_rgb(
                image,
                bit_string=args.watermark_bits,
                delta=18.0,
                repetitions=10,
                seed=1234,
            )

            
            image_w_tensor = torch.tensor(image_w).unsqueeze(0)  / 255.0 # [H, W, C] -> [1, C, H, W]
            image_tensor = torch.tensor(image).unsqueeze(0)  / 255.0 # [H, W, C] -> [1, C, H, W]
            for metric in metrics:
                metric.update(image_w_tensor, image_tensor)
            # save_path = file_path + '.png'
            cv2.imwrite(image_path, image_w)
            plot_and_save_spectrum(image_w, output_data_path, file_path.lstrip('./') + '.png')

    file_path = os.path.join(output_data_path, f"results.json")
    for metric in metrics:
        metric.write_json(file_path)
        metric.clear()

    data = {"mean_dis": mean_dis,
            "min_f": args.min_f,
            "max_f": args.max_f,
            "watermark_strength": args.watermark_strength,
    }
    if args.watermark_bits is not None:
        data.update({
            "watermark_type": "bit_frequency_notch",
            "watermark_bits": args.watermark_bits,
            "num_bits": len(args.watermark_bits),
            "bit_regions": make_bit_regions(args.min_f, args.max_f, args.watermark_bits),
        })
    else:
        data["watermark_type"] = "ring_frequency_notch"
    with open(os.path.join(output_data_path, f"setting.json"), 'w') as file:
        json.dump(data, file, indent=4)
#     shutil.copyfile(os.path.join(output_data_path, f"setting.json"), os.path.join(input_data_path, f"setting.json"))

if __name__ == '__main__':
    args = config_parser()

    # points = get_plane_coordinates(pose_matrix)

    # mask = generate_ellipsoid_mask(points, inner_axes, outer_axes, center)
    
    # save_path = os.path.join('./', 'test_ell.png')
    # cv2.imwrite(save_path, mask * 255)
    w_generator(args)
