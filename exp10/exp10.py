
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image settings
IMAGE_SIZE = 32
LATENT_DIM = 2
EPOCHS = 30
BATCH_SIZE = 4

# Load local images
class ImageDataset(Dataset):
    def __init__(self, folder):
        self.files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        img = Image.open(self.files[index]).convert("RGB")
        return self.transform(img)


dataset = ImageDataset("images")

if len(dataset) < 2:
    raise ValueError("Please add at least 2 images to the images folder.")

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Define VAE model
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMAGE_SIZE * IMAGE_SIZE * 3, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(128, LATENT_DIM)
        self.fc_logvar = nn.Linear(128, LATENT_DIM)

        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, IMAGE_SIZE * IMAGE_SIZE * 3),
            nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.decoder(z)
        return x.view(-1, 3, IMAGE_SIZE, IMAGE_SIZE)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


# Initialize model
model = VAE().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Loss function
def loss_function(recon_x, x, mu, logvar):
    reconstruction_loss = nn.functional.binary_cross_entropy(
        recon_x, x, reduction="sum"
    )

    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return reconstruction_loss + kl_loss


# Train VAE
print("Training VAE...")

for epoch in range(EPOCHS):
    total_loss = 0

    for images in loader:
        images = images.to(device)

        optimizer.zero_grad()

        reconstructed, mu, logvar = model(images)

        loss = loss_function(
            reconstructed, images, mu, logvar
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}], "
        f"Loss: {total_loss:.2f}"
    )

print("Training completed!")

# Save trained model
torch.save(model.state_dict(), "vae_model.pth")

# Evaluate model
model.eval()

all_images = []
all_mu = []

with torch.no_grad():
    for images in loader:
        images = images.to(device)

        reconstructed, mu, logvar = model(images)

        all_images.append(images.cpu())
        all_mu.append(mu.cpu())

originals = torch.cat(all_images)
latent_points = torch.cat(all_mu)

# Display original and reconstructed images
with torch.no_grad():
    reconstructed, _, _ = model(originals.to(device))
    reconstructed = reconstructed.cpu()

plt.figure(figsize=(10, 4))

for i in range(min(5, len(originals))):
    plt.subplot(2, 5, i + 1)
    plt.imshow(originals[i].permute(1, 2, 0))
    plt.title("Original")
    plt.axis("off")

    plt.subplot(2, 5, i + 6)
    plt.imshow(reconstructed[i].permute(1, 2, 0))
    plt.title("Reconstructed")
    plt.axis("off")

plt.suptitle("Original vs Reconstructed Images")
plt.tight_layout()
plt.show()

# Visualize latent space
plt.figure(figsize=(6, 5))

plt.scatter(
    latent_points[:, 0],
    latent_points[:, 1],
    c=np.arange(len(latent_points)),
    cmap="viridis"
)

plt.title("VAE Latent Space Visualization")
plt.xlabel("Latent Dimension 1")
plt.ylabel("Latent Dimension 2")
plt.colorbar()
plt.show()

# Smooth interpolation between two images
if len(originals) >= 2:
    with torch.no_grad():
        mu1, logvar1 = model.encode(originals[0:1].to(device))
        mu2, logvar2 = model.encode(originals[1:2].to(device))

        z1 = mu1
        z2 = mu2

        interpolated_images = []

        for alpha in torch.linspace(0, 1, 10):
            z = (1 - alpha) * z1 + alpha * z2
            generated = model.decode(z)
            interpolated_images.append(generated.cpu())

    plt.figure(figsize=(15, 3))

    for i, img in enumerate(interpolated_images):
        plt.subplot(1, 10, i + 1)
        plt.imshow(img[0].permute(1, 2, 0))
        plt.title(f"{i}")
        plt.axis("off")

    plt.suptitle("Smooth Image Interpolation")
    plt.tight_layout()
    plt.show()

print("All visualizations completed!")
