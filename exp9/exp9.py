
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# 1. Encoder Network
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.fc1 = nn.Linear(784, 400)
        self.fc_mu = nn.Linear(400, 20)
        self.fc_logvar = nn.Linear(400, 20)

    def forward(self, x):
        x = torch.relu(self.fc1(x))

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu, logvar


# 2. Decoder Network
class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()

        self.fc1 = nn.Linear(20, 400)
        self.fc2 = nn.Linear(400, 784)

    def forward(self, z):
        z = torch.relu(self.fc1(z))
        z = torch.sigmoid(self.fc2(z))

        return z


# 3. Variational Autoencoder
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()

        self.encoder = Encoder()
        self.decoder = Decoder()

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        z = mu + eps * std

        return z

    def forward(self, x):
        mu, logvar = self.encoder(x)

        z = self.reparameterize(mu, logvar)

        reconstructed = self.decoder(z)

        return reconstructed, mu, logvar


# 4. Loss Function
def vae_loss(reconstructed, original, mu, logvar):

    reconstruction_loss = nn.functional.binary_cross_entropy(
        reconstructed, original, reduction='sum'
    )

    kl_divergence = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    total_loss = reconstruction_loss + kl_divergence

    return total_loss


# 5. Load MNIST Dataset
transform = transforms.ToTensor()

train_dataset = torchvision.datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)


# 6. Initialize Model
model = VAE()

optimizer = optim.Adam(model.parameters(), lr=0.001)

# 7. Train the Model
epochs = 5

for epoch in range(epochs):

    total_loss = 0

    for images, labels in train_loader:

        images = images.view(-1, 784)

        optimizer.zero_grad()

        reconstructed, mu, logvar = model(images)

        loss = vae_loss(reconstructed, images, mu, logvar)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {total_loss / len(train_dataset):.4f}"
    )


# 8. Reconstruct Images
with torch.no_grad():

    test_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    test_images, _ = next(iter(
        torch.utils.data.DataLoader(
            test_dataset,
            batch_size=8,
            shuffle=True
        )
    ))

    original = test_images.view(-1, 784)

    reconstructed, _, _ = model(original)


# 9. Display Original and Reconstructed Images
plt.figure(figsize=(12, 4))

for i in range(8):

    # Original Image
    plt.subplot(2, 8, i + 1)
    plt.imshow(test_images[i].squeeze(), cmap='gray')
    plt.axis('off')

    # Reconstructed Image
    plt.subplot(2, 8, i + 9)
    plt.imshow(
        reconstructed[i].view(28, 28),
        cmap='gray'
    )
    plt.axis('off')

plt.suptitle("Original Images vs Reconstructed Images")
plt.show()

print("VAE Training and Reconstruction Completed!")
