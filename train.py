import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

NOISY_DIR = os.path.join(BASE_DIR, "train", "NoisyLR")
GT_DIR = os.path.join(BASE_DIR, "train", "GT")

MODEL_DIR = os.path.join(
    BASE_DIR,
    "model"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "U_Net_Image_Restoration_Best.pth"
)

# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("=" * 60)
print("DEVICE")
print("=" * 60)
print(device)


# ============================================================
# FIND COMMON FILES
# ============================================================

gt_files = {
    f for f in os.listdir(GT_DIR)
    if f.endswith(".npy")
}

noisy_files = {
    f for f in os.listdir(NOISY_DIR)
    if f.endswith(".npy")
}

common_files = sorted(gt_files & noisy_files)

print("\n" + "=" * 60)
print("DATASET")
print("=" * 60)

print("GT files:", len(gt_files))
print("Noisy files:", len(noisy_files))
print("Paired files:", len(common_files))


# ============================================================
# TRAIN / VALIDATION SPLIT
# Same as original notebook
# ============================================================

files = common_files.copy()
random.shuffle(files)

VAL_RATIO = 0.10

val_size = int(len(files) * VAL_RATIO)

val_files = files[:val_size]
train_files = files[val_size:]

print("\n" + "=" * 60)
print("DATA SPLIT")
print("=" * 60)

print("Total:", len(files))
print("Training:", len(train_files))
print("Validation:", len(val_files))


# ============================================================
# DATASET
# ============================================================

class ImageRestorationDataset(Dataset):

    def __init__(self, filenames, noisy_dir, gt_dir):
        self.filenames = filenames
        self.noisy_dir = noisy_dir
        self.gt_dir = gt_dir

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):

        filename = self.filenames[idx]

        noisy = np.load(
            os.path.join(self.noisy_dir, filename)
        ).astype(np.float32)

        gt = np.load(
            os.path.join(self.gt_dir, filename)
        ).astype(np.float32)

        noisy = torch.from_numpy(noisy)

        if noisy.ndim == 2:
            noisy = noisy.unsqueeze(0)

        gt = torch.from_numpy(gt)

        if gt.ndim == 2:
            gt = gt.unsqueeze(0)

        noisy = noisy.float()
        gt = gt.float()

        # Same preprocessing as notebook
        noisy = torch.clamp(noisy, 0.0, 1.0)
        gt = torch.clamp(gt, 0.0, 1.0)

        return noisy, gt, filename


# ============================================================
# DATALOADERS
# ============================================================

BATCH_SIZE = 8

train_dataset = ImageRestorationDataset(
    train_files,
    NOISY_DIR,
    GT_DIR
)

val_dataset = ImageRestorationDataset(
    val_files,
    NOISY_DIR,
    GT_DIR
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nTraining batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# ============================================================
# U-NET
# Same architecture as original notebook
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
# MODEL
# ============================================================

model = UNet().to(device)

print("\nModel created.")


# ============================================================
# LOSS / OPTIMIZER
# ============================================================

criterion = nn.L1Loss()

LEARNING_RATE = 1e-4

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)


# ============================================================
# TRAINING SETTINGS
# ============================================================

NUM_EPOCHS = 30

best_val_loss = float("inf")
best_psnr = 0.0

train_losses = []
val_losses = []
val_psnrs = []
val_ssims = []


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)


for epoch in range(NUM_EPOCHS):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    running_train_loss = 0.0

    train_progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [TRAIN]"
    )

    for noisy, gt, filenames in train_progress:

        noisy = noisy.to(device)
        gt = gt.to(device)

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model(noisy)

        loss = criterion(
            output,
            gt
        )

        loss.backward()

        optimizer.step()

        running_train_loss += loss.item()

        train_progress.set_postfix(
            loss=f"{loss.item():.5f}"
        )

    avg_train_loss = (
        running_train_loss /
        len(train_loader)
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    running_val_loss = 0.0

    psnr_values = []
    ssim_values = []

    with torch.no_grad():

        val_progress = tqdm(
            val_loader,
            desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [VAL]"
        )

        for noisy, gt, filenames in val_progress:

            noisy = noisy.to(device)
            gt = gt.to(device)

            output = model(noisy)

            loss = criterion(
                output,
                gt
            )

            running_val_loss += loss.item()

            output_np = (
                output
                .detach()
                .float()
                .cpu()
                .numpy()
            )

            gt_np = (
                gt
                .detach()
                .float()
                .cpu()
                .numpy()
            )

            for i in range(output_np.shape[0]):

                pred_img = np.squeeze(
                    output_np[i]
                )

                gt_img = np.squeeze(
                    gt_np[i]
                )

                pred_img = np.clip(
                    pred_img,
                    0.0,
                    1.0
                )

                gt_img = np.clip(
                    gt_img,
                    0.0,
                    1.0
                )

                current_psnr = psnr(
                    gt_img,
                    pred_img,
                    data_range=1.0
                )

                current_ssim = ssim(
                    gt_img,
                    pred_img,
                    data_range=1.0
                )

                psnr_values.append(
                    current_psnr
                )

                ssim_values.append(
                    current_ssim
                )


    avg_val_loss = (
        running_val_loss /
        len(val_loader)
    )

    avg_psnr = np.mean(psnr_values)
    avg_ssim = np.mean(ssim_values)


    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------

    scheduler.step(avg_val_loss)


    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    val_psnrs.append(avg_psnr)
    val_ssims.append(avg_ssim)


    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    current_lr = optimizer.param_groups[0]["lr"]

    print("\n" + "-" * 60)

    print(
        f"Epoch {epoch + 1}/{NUM_EPOCHS}"
    )

    print(
        f"Train Loss : {avg_train_loss:.6f}"
    )

    print(
        f"Val Loss   : {avg_val_loss:.6f}"
    )

    print(
        f"PSNR       : {avg_psnr:.4f} dB"
    )

    print(
        f"SSIM       : {avg_ssim:.4f}"
    )

    print(
        f"Learning Rate : {current_lr:.2e}"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss
        best_psnr = avg_psnr

        torch.save(
            model.state_dict(),
            BEST_MODEL_PATH
        )

        print(
            f"BEST MODEL SAVED → {BEST_MODEL_PATH}"
        )


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 60)
print("TRAINING FINISHED")
print("=" * 60)

print(
    f"Best validation loss: {best_val_loss:.6f}"
)

print(
    f"Best validation PSNR: {best_psnr:.4f} dB"
)

print(
    f"Model saved at:\n{BEST_MODEL_PATH}"
)