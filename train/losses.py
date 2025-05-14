import torch
import torch.nn.functional as F

def loss_active_sites(pred_scores, true_labels):
    """ Binary Cross Entropy loss for residue-level active site prediction """
    return F.binary_cross_entropy(pred_scores, true_labels)

def loss_ec_numbers(pred_logits, true_labels):
    """ Binary Cross Entropy with logits for multi-label EC number classification """
    return F.binary_cross_entropy_with_logits(pred_logits, true_labels)

def loss_pH(pred_logits, true_class):
    """ Cross Entropy loss for 3-class optimum pH prediction """
    return F.cross_entropy(pred_logits, true_class)