import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


# ============================================================
# MODEL DEFINITION
# MUST MATCH THE TRAINED U-NET EXACTLY
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):

    def __init__(self):
        super().__init__()

        # ====================================================
        # Encoder
        # ====================================================

        self.enc1 = DoubleConv(1, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(2)

        # ====================================================
        # Bottleneck
        # ====================================================

        self.bottleneck = DoubleConv(512, 1024)

        # ====================================================
        # Decoder
        # ====================================================

        self.up4 = nn.ConvTranspose2d(
            1024,
            512,
            kernel_size=2,
            stride=2
        )

        self.dec4 = DoubleConv(
            1024,
            512
        )

        self.up3 = nn.ConvTranspose2d(
            512,
            256,
            kernel_size=2,
            stride=2
        )

        self.dec3 = DoubleConv(
            512,
            256
        )

        self.up2 = nn.ConvTranspose2d(
            256,
            128,
            kernel_size=2,
            stride=2
        )

        self.dec2 = DoubleConv(
            256,
            128
        )

        self.up1 = nn.ConvTranspose2d(
            128,
            64,
            kernel_size=2,
            stride=2
        )

        self.dec1 = DoubleConv(
            128,
            64
        )

        # ====================================================
        # Final output
        # ====================================================

        self.final = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )

    def forward(self, x):

        # ====================================================
        # 128 x 128 -> 256 x 256
        # This happens BEFORE the encoder in training.
        # ====================================================

        x = nn.functional.interpolate(
            x,
            size=(256, 256),
            mode="bilinear",
            align_corners=False
        )

        # ====================================================
        # Encoder
        # ====================================================

        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        e4 = self.enc4(
            self.pool(e3)
        )

        # ====================================================
        # Bottleneck
        # ====================================================

        b = self.bottleneck(
            self.pool(e4)
        )

        # ====================================================
        # Decoder
        # ====================================================

        d4 = self.up4(b)

        d4 = torch.cat(
            [d4, e4],
            dim=1
        )

        d4 = self.dec4(d4)

        d3 = self.up3(d4)

        d3 = torch.cat(
            [d3, e3],
            dim=1
        )

        d3 = self.dec3(d3)

        d2 = self.up2(d3)

        d2 = torch.cat(
            [d2, e2],
            dim=1
        )

        d2 = self.dec2(d2)

        d1 = self.up1(d2)

        d1 = torch.cat(
            [d1, e1],
            dim=1
        )

        d1 = self.dec1(d1)

        # ====================================================
        # Final output
        # ====================================================

        output = self.final(d1)

        # Keep output in [0,1]
        output = torch.sigmoid(output)

        return output


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="U-Net image restoration inference"
)

parser.add_argument(
    "--input_dir",
    required=True,
    help="Directory containing input .npy images"
)

parser.add_argument(
    "--output_dir",
    required=True,
    help="Directory where restored .npy images will be written"
)

parser.add_argument(
    "--model",
    default="model/U_Net_Image_Restoration_Best.pth",
    help="Path to trained model weights"
)

args = parser.parse_args()


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("U-NET IMAGE RESTORATION")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# CHECK PATHS
# ============================================================

if not os.path.isdir(args.input_dir):
    raise FileNotFoundError(
        f"Input directory not found:\n{args.input_dir}"
    )

if not os.path.isfile(args.model):
    raise FileNotFoundError(
        f"Model file not found:\n{args.model}"
    )

os.makedirs(
    args.output_dir,
    exist_ok=True
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading model...")

model = UNet()

checkpoint = torch.load(
    args.model,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint
)

model.to(device)
model.eval()

print("Model loaded successfully.")
print("Checkpoint:", args.model)


# ============================================================
# FIND INPUT FILES
# ============================================================

files = sorted([
    f
    for f in os.listdir(args.input_dir)
    if f.endswith(".npy")
])

if len(files) == 0:
    raise RuntimeError(
        "No .npy files found in input directory."
    )

print("\nInput images:", len(files))
print("Output directory:", args.output_dir)


# ============================================================
# INFERENCE
# ============================================================

print("\nStarting inference...")

with torch.no_grad():

    for filename in tqdm(
        files,
        desc="Restoring images"
    ):

        input_path = os.path.join(
            args.input_dir,
            filename
        )

        output_path = os.path.join(
            args.output_dir,
            filename
        )

        # ----------------------------------------------------
        # Load input
        # ----------------------------------------------------

        image = np.load(
            input_path
        ).astype(np.float32)

        # ----------------------------------------------------
        # Same preprocessing as training
        # ----------------------------------------------------

        image = np.clip(
            image,
            0.0,
            1.0
        )

        # ----------------------------------------------------
        # Convert to tensor
        # ----------------------------------------------------

        tensor = torch.from_numpy(
            image
        )

        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)

        tensor = tensor.unsqueeze(0)

        tensor = tensor.to(
            device,
            non_blocking=True
        )

        # ----------------------------------------------------
        # Model inference
        # ----------------------------------------------------

        restored = model(
            tensor
        )

        # ----------------------------------------------------
        # Convert back to NumPy
        # ----------------------------------------------------

        restored = (
            restored
            .squeeze()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        # ----------------------------------------------------
        # Ensure valid output range
        # ----------------------------------------------------

        restored = np.clip(
            restored,
            0.0,
            1.0
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        np.save(
            output_path,
            restored
        )


# ============================================================
# FINAL VERIFICATION
# ============================================================

output_files = sorted([
    f
    for f in os.listdir(args.output_dir)
    if f.endswith(".npy")
])

print("\n" + "=" * 60)
print("INFERENCE COMPLETE")
print("=" * 60)

print("Input files :", len(files))
print("Output files:", len(output_files))

if len(files) != len(output_files):
    raise RuntimeError(
        "Number of output files does not match "
        "number of input files."
    )

bad_shape = []
bad_dtype = []
bad_range = []

for filename in output_files:

    path = os.path.join(
        args.output_dir,
        filename
    )

    arr = np.load(path)

    if arr.shape != (256, 256):
        bad_shape.append(
            (filename, arr.shape)
        )

    if arr.dtype != np.float32:
        bad_dtype.append(
            (filename, arr.dtype)
        )

    if arr.min() < 0.0 or arr.max() > 1.0:
        bad_range.append(
            (
                filename,
                float(arr.min()),
                float(arr.max())
            )
        )

print("Bad shape   :", len(bad_shape))
print("Bad dtype   :", len(bad_dtype))
print("Bad range   :", len(bad_range))

if (
    len(output_files) == len(files)
    and len(bad_shape) == 0
    and len(bad_dtype) == 0
    and len(bad_range) == 0
):
    print("\nALL OUTPUTS ARE VALID.")
else:
    raise RuntimeError(
        "Output integrity check failed."
    )