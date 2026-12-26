import argparse
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def patch_sqrtm_compat(fid_score):
    """Handle SciPy versions with and without the sqrtm disp parameter."""
    linalg = fid_score.linalg
    original_sqrtm = linalg.sqrtm

    if getattr(original_sqrtm, "_fid_disp_compat", False):
        return

    def sqrtm_compat(*args, **kwargs):
        disp_was_requested = "disp" in kwargs
        kwargs.pop("disp", None)

        result = original_sqrtm(*args, **kwargs)

        # Support the (matrix, error) format expected by older pytorch-fid versions.
        if isinstance(result, tuple):
            return result if disp_was_requested else result[0]

        if disp_was_requested:
            return result, 0.0

        return result

    sqrtm_compat._fid_disp_compat = True
    linalg.sqrtm = sqrtm_compat

def import_dependencies():
    import numpy as np
    import torch
    import torchvision  # noqa: F401
    from PIL import Image
    from pytorch_fid import fid_score
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    patch_sqrtm_compat(fid_score)

    return (
        np,
        torch,
        Image,
        fid_score,
        peak_signal_noise_ratio,
        structural_similarity,
    )

def get_dependencies():
    """Import the required metric dependencies."""
    try:
        import numpy as np
        import torch
        import torchvision  # noqa: F401
        from PIL import Image
        from pytorch_fid import fid_score
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    except ImportError as error:
        raise RuntimeError(
            "Install the packages listed in requirements.txt before running this script."
        ) from error

    patch_sqrtm_compat(fid_score)
    return (
        np,
        torch,
        Image,
        fid_score,
        peak_signal_noise_ratio,
        structural_similarity,
    )

def find_images(folder):
    """Find image files directly inside a folder."""
    folder = Path(folder)

    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    return sorted(
        [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda path: path.name.casefold(),
    )

def get_folder_path(path_argument, prompt):
    path_text = path_argument or input(prompt).strip()
    path_text = path_text.strip()

    # Accept quoted paths that contain spaces.
    if len(path_text) >= 2 and path_text[0] == path_text[-1]:
        if path_text[0] in ("'", '"'):
            path_text = path_text[1:-1]

    if not path_text:
        raise ValueError("Folder path cannot be empty.")

    folder = Path(path_text).expanduser().resolve()

    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found or not a directory: {folder}")

    return folder

def make_image_map(images, folder_name):
    """Index images by filename stem."""
    image_map = {}

    for path in images:
        key = path.stem.casefold()

        if key in image_map:
            raise ValueError(
                f"Multiple images in the {folder_name} use the filename stem {path.stem!r}. "
            )

        image_map[key] = path

    return image_map

def match_image_pairs(reference_images, generated_images):
    """Pair images by filename stem."""
    reference_map = make_image_map(reference_images, "reference folder")
    generated_map = make_image_map(generated_images, "generated folder")

    reference_names = set(reference_map)
    generated_names = set(generated_map)

    missing_generated = sorted(reference_names - generated_names)
    missing_reference = sorted(generated_names - reference_names)

    if missing_generated or missing_reference:
        details = []

        if missing_generated:
            details.append(
                "Images are missing from the generated folder: " + ", ".join(missing_generated[:10])
            )

        if missing_reference:
            details.append(
                "Images are missing from the reference folder: " + ", ".join(missing_reference[:10])
            )

        raise ValueError(
            "PSNR/SSIM require one-to-one filename matches."
            + "\n"
            + "\n".join(details)
            + "\\nEnsure corresponding images in both folders share the same filename stem."
        )

    return [
        (reference_map[name], generated_map[name])
        for name in sorted(reference_names)
    ]

def calculate_psnr_ssim(
    pairs,
    np,
    Image,
    peak_signal_noise_ratio,
    structural_similarity,
):
    """Compute mean PSNR and SSIM for all paired images."""
    psnr_values = []
    ssim_values = []

    for reference_path, generated_path in pairs:
        with Image.open(reference_path) as image:
            reference = np.asarray(image.convert("RGB"), dtype=np.uint8)

        with Image.open(generated_path) as image:
            generated = np.asarray(image.convert("RGB"), dtype=np.uint8)

        if reference.shape != generated.shape:
            raise ValueError(
                f"Image dimensions do not match for a pair:\\n"
                f"Reference: {reference_path}, size {reference.shape[1]}x{reference.shape[0]}\\n"
                f"Generated: {generated_path}, size {generated.shape[1]}x{generated.shape[0]}"
            )

        psnr_value = peak_signal_noise_ratio(
            reference,
            generated,
            data_range=255,
        )
        psnr_values.append(float(psnr_value))

        # SSIM uses a default window of 7; smaller images use the largest valid odd window.
        min_side = min(reference.shape[0], reference.shape[1])
        win_size = min(7, min_side if min_side % 2 == 1 else min_side - 1)

        if win_size < 3:
            raise ValueError(
                f"Image is too small to calculate SSIM: {reference_path}"
            )

        try:
            ssim_value = structural_similarity(
                reference,
                generated,
                data_range=255,
                win_size=win_size,
                channel_axis=-1,
            )
        except TypeError:
            # Support older scikit-image versions.
            ssim_value = structural_similarity(
                reference,
                generated,
                data_range=255,
                win_size=win_size,
                multichannel=True,
            )

        ssim_values.append(float(ssim_value))

    return sum(psnr_values) / len(psnr_values), sum(ssim_values) / len(ssim_values)

def calculate_fid(
    reference_dir,
    generated_dir,
    reference_images,
    generated_images,
    batch_size,
    num_workers,
    torch,
    fid_score,
):
    if len(reference_images) < 2 or len(generated_images) < 2:
        raise ValueError(
            "FID requires at least two images in each folder; "
            f"Found {len(reference_images)} reference images and "
            f"{len(generated_images)} generated images."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\\nCalculating FID on {device}.", flush=True)
    print(f"Reference images: {len(reference_images)}", flush=True)
    print(f"Generated images: {len(generated_images)}", flush=True)

    fid_value = fid_score.calculate_fid_given_paths(
        [str(reference_dir), str(generated_dir)],
        batch_size,
        device,
        2048,
        num_workers,
    )

    return float(fid_value)

def main():
    parser = argparse.ArgumentParser(
        description="Calculate FID, mean PSNR, and mean SSIM for two image sets."
    )
    parser.add_argument("--reference", help="Path to the reference image folder")
    parser.add_argument("--generated", help="Path to the generated image folder")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be greater than zero.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")

    reference_dir = get_folder_path(
        args.reference,
        "Enter the reference image folder path: ",
    )
    generated_dir = get_folder_path(
        args.generated,
        "Enter the generated image folder path: ",
    )

    reference_images = find_images(reference_dir)
    generated_images = find_images(generated_dir)

    if not reference_images:
        raise ValueError(f"No images found in the reference folder: {reference_dir}")
    if not generated_images:
        raise ValueError(f"No images found in the generated folder: {generated_dir}")

    # PSNR/SSIM use paired images; FID uses all images in each folder.
    pairs = match_image_pairs(reference_images, generated_images)

    (
        np,
        torch,
        Image,
        fid_score,
        peak_signal_noise_ratio,
        structural_similarity,
    ) = get_dependencies()

    print(f"\\nCalculating PSNR and SSIM for {len(pairs)} image pairs.", flush=True)
    average_psnr, average_ssim = calculate_psnr_ssim(
        pairs,
        np,
        Image,
        peak_signal_noise_ratio,
        structural_similarity,
    )

    fid_value = calculate_fid(
        reference_dir,
        generated_dir,
        reference_images,
        generated_images,
        args.batch_size,
        args.num_workers,
        torch,
        fid_score,
    )

    print("\\n========== Results ==========")
    print(f"FID: {fid_value:.6f}")
    print(f"Mean PSNR: {average_psnr:.6f} dB")
    print(f"Mean SSIM: {average_ssim:.6f}")
    print("==============================")

if __name__ == "__main__":
    print("Image-metrics script started.", flush=True)
    try:
        main()
    except Exception as error:
        print(f"\\nRun failed: {error}", file=sys.stderr, flush=True)
        try:
            input("\\nPress Enter to exit...")
        except EOFError:
            pass