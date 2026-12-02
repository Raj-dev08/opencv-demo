
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import json
import math


# ============================================================
# CONFIG
# ============================================================

INPUT_IMAGE = "img.jpeg"
OUTPUT_FILE = "particles.js"

MAX_PARTICLES = 4540

# Correct order: dark -> bright
ASCII_CHARS = " .:-=+*#%@"

# Image processing
CONTRAST = 1.7
SHARPNESS = 1.4
GAMMA = 0.85

# Minimum brightness to retain a pixel
MIN_BRIGHTNESS = 0.005


# ============================================================
# IMAGE PROCESSING
# ============================================================

def enhance_image(image):

    # Preserve transparency separately
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")

    # Convert image to grayscale
    grayscale = ImageOps.grayscale(rgba)

    # Stretch tonal range
    grayscale = ImageOps.autocontrast(
        grayscale,
        cutoff=(1, 1)
    )

    # Increase facial detail and contrast
    grayscale = ImageEnhance.Contrast(
        grayscale
    ).enhance(CONTRAST)

    # Sharpen edges such as eyes, nose and jawline
    grayscale = grayscale.filter(
        ImageFilter.UnsharpMask(
            radius=1.5,
            percent=120,
            threshold=3
        )
    )

    grayscale = ImageEnhance.Sharpness(
        grayscale
    ).enhance(SHARPNESS)

    return grayscale, alpha


# ============================================================
# IMAGE TO PARTICLES
# ============================================================

def image_to_particles():

    image = Image.open(INPUT_IMAGE)

    original_width, original_height = image.size

    aspect_ratio = original_height / original_width

    # Calculate sampling grid
    grid_width = round(
        math.sqrt(MAX_PARTICLES / aspect_ratio)
    )

    grid_height = round(
        grid_width * aspect_ratio
    )

    # Enhance before downsampling
    grayscale, alpha = enhance_image(image)

    # Resize both channels consistently
    grayscale = grayscale.resize(
        (grid_width, grid_height),
        Image.Resampling.LANCZOS
    )

    alpha = alpha.resize(
        (grid_width, grid_height),
        Image.Resampling.LANCZOS
    )

    # --------------------------------------------------------
    # Generate particles
    # --------------------------------------------------------

    pixels = grayscale.load()
    alpha_pixels = alpha.load()

    particles = []

    for y in range(grid_height):

        for x in range(grid_width):

            a = alpha_pixels[x, y]

            # Ignore transparent pixels
            if a < 10:
                continue

            # Normalize brightness
            brightness = pixels[x, y] / 255.0

            # Preserve even dark facial details
            if brightness < MIN_BRIGHTNESS:
                continue

            # Gamma correction
            brightness = brightness ** GAMMA

            # Normalize coordinates
            normalized_x = (
                x / (grid_width - 1)
                if grid_width > 1 else 0.5
            )

            normalized_y = (
                y / (grid_height - 1)
                if grid_height > 1 else 0.5
            )

            # Brightness -> ASCII character
            char_index = round(
                brightness * (len(ASCII_CHARS) - 1)
            )

            char_index = max(
                0,
                min(char_index, len(ASCII_CHARS) - 1)
            )

            char = ASCII_CHARS[char_index]

            # Keep dark areas visible without making
            # the entire portrait equally bright
            particle_alpha = (
                0.35 + brightness * 0.65
            ) * (a / 255.0)

            particles.append({
                "x": round(normalized_x, 5),
                "y": round(normalized_y, 5),
                "char": char,
                "alpha": round(particle_alpha, 3),
                "brightness": round(brightness, 3)
            })

    # --------------------------------------------------------
    # Write JavaScript file
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("export const particles = ")

        file.write(
            json.dumps(
                particles,
                indent=2
            )
        )

        file.write(";\n")

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print()
    print("Particle generation complete")
    print("--------------------------------")
    print(f"Original image : {original_width}x{original_height}")
    print(f"Sampling grid  : {grid_width}x{grid_height}")
    print(f"Particles      : {len(particles)}")
    print(f"Output         : {OUTPUT_FILE}")


if __name__ == "__main__":
    image_to_particles()
