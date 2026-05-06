import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

model = models.resnet50(pretrained=True)
model.eval()
print(" Model loaded successfully")
with open("imagenet_classes.txt") as f:
    classes = [line.strip() for line in f.readlines()]
print("Labels loaded successfully")

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def load_image(img_path):
    img = Image.open(img_path).convert('RGB')
    return transform(img).unsqueeze(0)

def imshow(tensor, title=None):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().detach().numpy().squeeze().transpose(1, 2, 0)
    img = std * img + mean
    img = np.clip(img, 0, 1)
    plt.imshow(img)
    if title:
        plt.title(title)
    plt.axis('off')

def fgsm_attack(image, epsilon, data_grad):
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image

image_path = "sample.jpg"
image_tensor = load_image(image_path)
print(f"✓ Image loaded: {image_path}")

image_tensor.requires_grad = True
output = model(image_tensor)
pred_class = output.argmax().item()
print(f"\n Original prediction: {classes[pred_class]}")
loss = nn.CrossEntropyLoss()(output, torch.tensor([pred_class]))
model.zero_grad()
loss.backward()
data_grad = image_tensor.grad.data

epsilons = [0, 0.01, 0.03, 0.05]

plt.figure(figsize=(15, 4))

for i, eps in enumerate(epsilons):
    if eps == 0:
        perturbed = image_tensor
        pred = classes[pred_class]
    else:
        perturbed = fgsm_attack(image_tensor, eps, data_grad)
        output_adv = model(perturbed)
        pred_adv = output_adv.argmax().item()
        pred = classes[pred_adv]
    
    plt.subplot(1, 4, i+1)
    imshow(perturbed, title=f"ε={eps}\nPrediction: {pred}")

plt.tight_layout()
plt.savefig("fgsm_result.png", dpi=150)
print(f"\n✓ Result saved as 'fgsm_result.png'")
plt.show()

print("\n" + "="*50)
print("DEMO COMPLETE!")
print("="*50)
print("Notice: As epsilon increases, the model starts making wrong predictions")
print("But the images look nearly identical to human eyes!")