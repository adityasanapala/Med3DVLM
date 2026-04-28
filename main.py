import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from model.vision_encoder import Simple3DEncoder
from model.projector import Projector
from model.vlm import MedVLM
from train.contrastive import siglip_loss
from data.dataset import CTDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

# Models
vision = Simple3DEncoder().to(device)
projector = Projector().to(device)
model = MedVLM(vision, projector).to(device)

tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

dataset = CTDataset("data")
loader = DataLoader(dataset, batch_size=2)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(3):
    for img, txt in loader:

        img = img.to(device)

        tokens = tokenizer(list(txt), return_tensors="pt", padding=True, truncation=True)
        input_ids = tokens["input_ids"].to(device)
        attn = tokens["attention_mask"].to(device)

        img_feat, txt_feat = model(img, input_ids, attn)

        loss = siglip_loss(img_feat, txt_feat)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch}, Loss: {loss.item()}")