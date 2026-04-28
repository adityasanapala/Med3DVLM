# train/contrastive.py
import torch
import torch.nn.functional as F

def siglip_loss(img, txt, temperature=1.0):
    
    sim = img @ txt.T  # similarity matrix
    
    labels = torch.eye(sim.size(0)).to(sim.device)
    labels = labels * 2 - 1  # +1 for match, -1 for mismatch
    
    loss = -torch.log(torch.sigmoid(labels * sim / temperature))
    
    return loss.mean()