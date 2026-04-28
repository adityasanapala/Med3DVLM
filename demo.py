import torch
from model.vision_encoder import Simple3DEncoder
from model.projector import Projector
from model.vlm import MedVLM
from transformers import AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

vision = Simple3DEncoder().to(device)
projector = Projector().to(device)
model = MedVLM(vision, projector).to(device)

tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

# Fake image
img = torch.randn(1, 1, 64, 128, 128).to(device)

texts = [
    "Liver is normal",
    "Liver has a tumor"
]

tokens = tokenizer(texts, return_tensors="pt", padding=True).to(device)

img_feat, txt_feat = model(img, tokens["input_ids"], tokens["attention_mask"])

similarity = img_feat @ txt_feat.T

print("Similarity scores:\n", similarity)