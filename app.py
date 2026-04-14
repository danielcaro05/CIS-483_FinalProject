import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
from flask import Flask, render_template, request
import cv2
import os
from model import get_model
import requests
from io import BytesIO
import random



app = Flask(__name__)

data_dir = r"Data/Images/Images"

def get_player_images(player_name, base_dir, num_images=3):
    player_folder = None

    for root, dirs, files in os.walk(base_dir):
        for d in dirs:
            # 🔥 match even if "(captain)" exists
            if player_name.lower() in d.lower():
                player_folder = os.path.join(root, d)
                break

    if not player_folder:
        return []

    images = [f for f in os.listdir(player_folder) if f.endswith((".jpg", ".png", ".jpeg"))]

    if len(images) == 0:
        return []

    selected = random.sample(images, min(num_images, len(images)))

    display_images = []

    for i, img in enumerate(selected):
        src_path = os.path.join(player_folder, img)
        dst_path = os.path.join("static", f"example_{i}.jpg")

        Image.open(src_path).save(dst_path)
        display_images.append(dst_path)

    return display_images

# Function to get all deepest-level folders and clean their names
def get_deepest_folders_clean(root_dir):
    deepest_folders = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if any(fname.lower().endswith((".jpg", ".jpeg", ".png")) for fname in filenames):
            folder_name = os.path.basename(dirpath)
            # Remove prefix 'Images_' if present
            if folder_name.startswith("Images_"):
                folder_name = folder_name[len("Images_"):]
                        # Remove suffix ' (captain)' if present
            if folder_name.endswith(" (captain)"):
                folder_name = folder_name[:-len(" (captain)")]
            deepest_folders.append(folder_name)
    return sorted(deepest_folders)

class_names = get_deepest_folders_clean(data_dir)

# ===== LOAD MODEL =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 831  # your number

model = get_model(num_classes)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.to(device)
model.eval() 

# ===== IMAGE TRANSFORM =====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ===== GRAD-CAM =====
def generate_heatmap(img_tensor):
    img_tensor = img_tensor.unsqueeze(0)

    img_tensor.requires_grad = True
    output = model(img_tensor)

    pred_class = output.argmax()
    model.zero_grad()
    output[0, pred_class].backward()

    gradients = img_tensor.grad.data.numpy()[0]
    heatmap = np.mean(gradients, axis=0)

    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)

    return heatmap


# ===== PREDICT =====
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image)

    output = model(img_tensor.unsqueeze(0))
    probs = F.softmax(output, dim=1)

    top5_prob, top5_pred = torch.topk(probs, 5)


    return top5_pred[0].tolist(), top5_prob[0].tolist(), image


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        # Case 1: file upload (drag/drop)
        if "file" in request.files and request.files["file"].filename != "":
            file = request.files["file"]
            filepath = os.path.join("static", file.filename)
            file.save(filepath)

        # Case 2: image URL
        elif "image_url" in request.form:
            url = request.form["image_url"]
            response = requests.get(url)
            image = Image.open(BytesIO(response.content)).convert("RGB")

            filepath = os.path.join("static", "temp.jpg")
            image.save(filepath)

        else:
            return render_template("index.html")

        top5_preds, top5_probs, image = predict(filepath)


        display_path = os.path.join("static", "result.jpg")
        image.save(display_path)

        results = []



        for i in range(5):
            name = str(top5_preds[i]) if not class_names else class_names[top5_preds[i]]
            confidence = round(top5_probs[i] * 100, 2)
            results.append((name, confidence))

        # 🔥 get top predicted player
        top_player = results[0][0]

        # get example images from dataset
        example_images = get_player_images(top_player, data_dir)

        return render_template(
            "index.html",
            filename=display_path,
            results=results,
            examples=example_images,
            top_player=top_player
        )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)