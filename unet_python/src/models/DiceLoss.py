import torch
import torch.nn as nn

#TODO: Candidata a cpp o rust
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6): 
        super().__init__(); self.eps = eps

    def forward(self, logits, target):
        #TODO:chage to BCEWithLogitsLoss
        prob = torch.sigmoid(logits)
        numerator = 2 * (prob * target).sum(dim=(1,2,3)) + self.eps
        denominator = prob.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + self.eps
        return 1 - (numerator / denominator).mean()
