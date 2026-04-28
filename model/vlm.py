# model/vlm.py
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class MedVLM(nn.Module):
    def __init__(self, vision_encoder, projector):
        super().__init__()
        
        self.vision = vision_encoder
        self.projector = projector
        
        self.text_encoder = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
        
    def forward(self, image, text_input_ids, attention_mask):
        
        img_feat = self.vision(image)
        img_feat = self.projector(img_feat)
        
        text_out = self.text_encoder(
            input_ids=text_input_ids,
            attention_mask=attention_mask
        )
        
        txt_feat = text_out.last_hidden_state[:, 0]
        
        return img_feat, txt_feat