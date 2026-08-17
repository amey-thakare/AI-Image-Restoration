import os
import sys
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# MODEL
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

        # Encoder
        self.enc1 = DoubleConv(1, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder
        self.up4 = nn.ConvTranspose2d(
            1024, 512,
            kernel_size=2,
            stride=2
        )

        self.dec4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(
            512, 256,
            kernel_size=2,
            stride=2
        )

        self.dec3 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(
            256, 128,
            kernel_size=2,
            stride=2
        )

        self.dec2 = DoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(
            128, 64,
            kernel_size=2,
            stride=2
        )

        self.dec1 = DoubleConv(128, 64)

        self.final = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )

    def forward(self, x):

        # 128x128 -> 256x256
        x = nn.functional.interpolate(
            x,
            size=(256, 256),
            mode="bilinear",
            align_corners=False
        )

        # Encoder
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

        # Bottleneck
        b = self.bottleneck(
            self.pool(e4)
        )

        # Decoder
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

        output = self.final(d1)

        output = torch.sigmoid(output)

        return output


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "U_Net_Image_Restoration_Best.pth"
)


# ============================================================
# MAIN
# ============================================================

def main():

    if len(sys.argv) != 3:
        print(
            "Usage: python run.py <input-dir> <output-dir>"
        )
        sys.exit(1)

    input_dir = sys.argv[1]
    output_dir = sys.argv[2]

    if not os.path.isdir(input_dir):
        print(
            f"ERROR: Input directory does not exist: {input_dir}"
        )
        sys.exit(1)

    if not os.path.isfile(MODEL_PATH):
        print(
            f"ERROR: Model not found: {MODEL_PATH}"
        )
        sys.exit(1)

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 60)
    print("U-NET IMAGE RESTORATION")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Model: {MODEL_PATH}")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nLoading model...")

    model = UNet().to(device)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    model.load_state_dict(
        checkpoint
    )

    model.eval()

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # INPUT FILES
    # --------------------------------------------------------

    input_files = sorted(
        f for f in os.listdir(input_dir)
        if f.lower().endswith(".npy")
    )

    print(
        f"\nInput files: {len(input_files)}"
    )

    if len(input_files) == 0:
        print("ERROR: No .npy files found.")
        sys.exit(1)

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    print("\nStarting inference...")

    with torch.no_grad():

        for index, filename in enumerate(input_files, 1):

            input_path = os.path.join(
                input_dir,
                filename
            )

            output_path = os.path.join(
                output_dir,
                filename
            )

            # Load input
            image = np.load(
                input_path
            ).astype(np.float32)

            # Validate input dimensionality
            if image.ndim == 2:

                tensor = torch.from_numpy(
                    image
                ).unsqueeze(0).unsqueeze(0)

            elif image.ndim == 3 and image.shape[-1] == 1:

                tensor = torch.from_numpy(
                    image
                ).permute(2, 0, 1).unsqueeze(0)

            else:

                print(
                    f"ERROR: Unsupported input shape "
                    f"{image.shape} for {filename}"
                )

                sys.exit(1)

            # Input preprocessing
            tensor = torch.clamp(
                tensor.float(),
                0.0,
                1.0
            )

            tensor = tensor.to(device)

            # Model inference
            restored = model(tensor)

            # Convert to numpy
            restored = (
                restored
                .squeeze()
                .detach()
                .float()
                .cpu()
                .numpy()
            )

            # Final validation / sanitization
            restored = np.nan_to_num(
                restored,
                nan=0.0,
                posinf=1.0,
                neginf=0.0
            )

            restored = np.clip(
                restored,
                0.0,
                1.0
            ).astype(np.float32)

            # Save using original filename
            np.save(
                output_path,
                restored
            )

            if index % 50 == 0 or index == len(input_files):
                print(
                    f"Processed {index}/{len(input_files)}"
                )

    # --------------------------------------------------------
    # OUTPUT VALIDATION
    # --------------------------------------------------------

    print("\nValidating outputs...")

    bad_shape = 0
    bad_dtype = 0
    bad_range = 0
    bad_values = 0

    output_files = sorted(
        f for f in os.listdir(output_dir)
        if f.lower().endswith(".npy")
    )

    for filename in input_files:

        output_path = os.path.join(
            output_dir,
            filename
        )

        if not os.path.isfile(output_path):
            bad_values += 1
            continue

        output = np.load(
            output_path
        )

        if output.shape != (256, 256):
            bad_shape += 1

        if output.dtype != np.float32:
            bad_dtype += 1

        if (
            np.any(np.isnan(output)) or
            np.any(np.isinf(output))
        ):
            bad_values += 1

        if (
            np.min(output) < 0.0 or
            np.max(output) > 1.0
        ):
            bad_range += 1

    print("\n" + "=" * 60)
    print("INFERENCE COMPLETE")
    print("=" * 60)

    print(
        f"Input files : {len(input_files)}"
    )

    print(
        f"Output files: {len(output_files)}"
    )

    print(
        f"Bad shape   : {bad_shape}"
    )

    print(
        f"Bad dtype   : {bad_dtype}"
    )

    print(
        f"Bad range   : {bad_range}"
    )

    print(
        f"Bad values  : {bad_values}"
    )

    if (
        len(output_files) != len(input_files)
        or bad_shape
        or bad_dtype
        or bad_range
        or bad_values
    ):
        print("\nOUTPUT VALIDATION FAILED.")
        sys.exit(1)

    print("\nALL OUTPUTS ARE VALID.")


if __name__ == "__main__":
    main()