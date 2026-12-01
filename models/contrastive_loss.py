import torch
import torch.nn as nn
import torch.nn.functional as F

class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features: pooled fused features [batch_size, 256]
        labels: binary labels [batch_size]
        """
        device = features.device
        batch_size = features.shape[0]
        if batch_size <= 1:
            return torch.tensor(0.0).to(device)

        labels = labels.contiguous().view(-1, 1)

        mask = torch.eq(labels, labels.T).float().to(device)


        features = F.normalize(features, dim=1)


        logits = torch.matmul(features, features.T) / self.temperature


        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()


        logits_mask = torch.scatter(
            torch.ones_like(mask), 1,
            torch.arange(batch_size).view(-1, 1).to(device), 0
        )
        mask = mask * logits_mask


        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)


        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-9)

        return -mean_log_prob_pos.mean()

def contrastive_loss(features, labels, temp=0.1):
    """
    Compute supervised contrastive loss at the requested temperature.
    """
    criterion = SupervisedContrastiveLoss(temperature=temp)
    return criterion(features, labels)

def cross_modal_contrastive_loss(feat_a, feat_v, temp=0.1):
    """
    Bidirectional cross-modal InfoNCE alignment loss.
    feat_a: pooled audio features [batch_size, hidden_dim]
    feat_v: pooled visual features [batch_size, hidden_dim]
    """
    device = feat_a.device
    batch_size = feat_a.shape[0]
    if batch_size <= 1:
        return torch.tensor(0.0).to(device)


    feat_a = F.normalize(feat_a, dim=1)
    feat_v = F.normalize(feat_v, dim=1)


    logits_per_audio = torch.matmul(feat_a, feat_v.T) / temp
    logits_per_video = torch.matmul(feat_v, feat_a.T) / temp


    labels = torch.arange(batch_size, dtype=torch.long, device=device)


    loss_a2v = F.cross_entropy(logits_per_audio, labels)
    loss_v2a = F.cross_entropy(logits_per_video, labels)


    return (loss_a2v + loss_v2a) / 2
