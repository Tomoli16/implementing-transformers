import torch
import math
from torch.optim.lr_scheduler import LambdaLR
from torch.optim import Optimizer

class TransformerLRScheduler(LambdaLR):
    """
    Implements the learning rate scheduler from "Attention Is All You Need".
    rate = d_model^{-0.5} * min(step_num^{-0.5}, step_num * warmup_steps^{-1.5})
    
    We use LambdaLR to be compatible with PyTorch.
    The optimizer should be initialized with lr=1.0 for this lambda to work directly as the factor,
    or we can ignore the base lr.
    Actually, standard LambdaLR multiplies the initial lr by the factor.
    The paper formula defines the *absolute* LR, not a factor.
    So if we want to follow the paper exactly, we should ensure base LR is 1 / d_model**0.5 or similar,
    or just use the lambda to calculate the whole term and set optimizer initial LR to 1.
    """
    def __init__(self, optimizer: Optimizer, d_model: int, warmup_steps: int = 4000, last_epoch: int = -1):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        
        # Define the lambda function
        # step calculation: avoid 0 to prevent division by zero or errors, though step usually starts at 0 in list but 1 for math
        # PyTorch LambdaLR passes `epoch` (which is effectively step if called per batch) starting from 0.
        def lr_lambda(step: int):
            # step counts from 0, but formula generally implies 1-based step for "step_num"
            # If step is 0, we treat it as 1 to avoid inf or just return 0 if that's desired (linear warmup from 0).
            # If step=0, math: 0 * ... = 0.
            if step == 0:
                step = 1 # Avoid division by zero issues if using step^-0.5, but actually 0^-0.5 is inf. 
                         # However, min(inf, 0) is 0. So technically 0 is correct.
                         # But let's handle it safely.
            
            _step = float(step)
            
            # The formula: d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)
            # Since we assume optimizer.lr = 1, this lambda returns the exact LR.
            # If optimizer.lr is set to something else, this will scale it. 
            # We assume the user initializes optimizer with lr=1.
            
            return (self.d_model ** -0.5) * min(_step ** -0.5, _step * (self.warmup_steps ** -1.5))

        super().__init__(optimizer, lr_lambda, last_epoch=last_epoch)

def build_optimizer(model: torch.nn.Module, learning_rate: float = 0.0, weight_decay: float = 0.1, beta1: float = 0.9, beta2: float = 0.98, eps: float = 1e-9):
    """
    Builds an AdamW optimizer with weight decay handling.
    Bias and LayerNorm parameters are excluded from weight decay.
    
    Note: The paper uses Adam with beta1=0.9, beta2=0.98, eps=1e-9.
    The learning rate is usually controlled by the scheduler, so initial LR can be dummy (e.g. 1.0) 
    if the scheduler handles the full scaling.
    Here we allow setting it, but for TransformerLRScheduler it should likely be 1.0.
    """
    
    # Separate parameters into those with and without weight decay
    decay_params = []
    no_decay_params = []
    
    # Whitelist: parameters that should have weight decay (usually weights of Linear/Embedding)
    # Blacklist: parameters that should NOT (bias, LayerNorm)
    
    whitelist_weight_modules = (torch.nn.Linear, torch.nn.MultiheadAttention, torch.nn.Embedding) 
    # Note: We implemented custom MultiHeadAttention, custom Embeddings. 
    # Our custom Embeddings has .lut (Embedding).
    # Our Linear layers are nn.Linear.
    # Our LayerNorm contains weights/bias.
    
    # Simpler heuristic:
    # Iterate named parameters. 
    # If name contains 'bias', no decay.
    # If name contains 'layer_norm' or 'norm', no decay.
    # Otherwise decay.
    
    no_decay_names = ['bias', 'layer_norm', 'norm'] 
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        if any(nd in name for nd in no_decay_names):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
            
    optim_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ]
    
    # The paper uses Adam. PyTorch's AdamW fixes weight decay implementation.
    optimizer = torch.optim.AdamW(
        optim_groups, 
        lr=learning_rate, 
        betas=(beta1, beta2), 
        eps=eps
    )
    
    return optimizer
