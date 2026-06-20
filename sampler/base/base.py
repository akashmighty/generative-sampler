import warnings
import numpy as np
import torch
import math
from typing import Union, Tuple, Callable, Any, Optional, List
from .._common import _bpt_decorator, Func, Distribution, Condistribution, BiProbTrans
from torch.distributions import MultivariateNormal
from sampler.distribution import LinearEnvelop1D, UpdateLinearEnvelop1D
from sampler.distribution import TDWrapper

def rejection_sampling(num_samples: int, target: Union[Distribution, BiProbTrans, Func],
                        proposal: Union[Distribution, BiProbTrans],
                        k: float,
                        max_samples: Optional[int] = None,
                        squeezing: Optional[Union[Distribution, BiProbTrans, Func]] = None,
                        k_squeezing: Optional[float] = None) -> Tuple[torch.Tensor, Any]:
    r"""
    
    
    Rejection sampling to draw samples from a target distribution using a proposal distribution
    and a scaling factor : math: k>0 (Ref: Section 11.1.2 of [Bishop2006PRML]_)

    Args:
        num_samples(int): the number of samples to be drawn
        target(Distribution): the target distribution
        proposal(Distribution): the proposal distribution
        k(float): a positive constant such that : math 'k q(x) \geq \tilde{p}(x)' holds for all 'x'.
    """

    if k <= 0 or not math.isinfinite(k) or math.isnan(k):
        raise valueError(f"The scaling factor should be a positive finite scalar, but got k={k}")

    if squeezing is not None and k_squeezing is None:
        warnings.warn("Scaling factor k_squeezing undefined. Ignoring squeezing function")

    elif squeezing is None and k_squeezing is not None:
        warnings.warn("Squeezing function undefined. Ignoring k_squeezing.")

    elif squeezing is None and k_squeezing is None:
        flag_squeeze = False 

    else: 
        flag_squeeze = True


    total_num_sample, reject_num_sample, accept_sample = 0, 0, None
    
    while(total_num_sample - reject_num_sample) < num_samples and (max_samples is None or total_num_sample < max_samples):
        samples = proposal.sample((num_samples - accept_sample.shape[0]) if accept_sample is not None else num_samples)
        up_bound = k*torch.exp(proposal(samples))
        evals = torch.exp(target(samples))
        if torch.any(up_bound < evals):
            raise ValueError(f"The Scaling factor k={k} is not large enough")
        u = torch.rand_like(up_bound) * up_bound
        if flag_squeeze:
            low_bound = k_squeezing * torch.exp(squeezing(samples))
            if torch.any(evals < low_bound):
                raise ValueError(f"The scaling factor k_squeezing = {k_squeezing} is too large")
            current_accept_samples = samples[(u < low_bound) | (u < evals)]
        else:
            current_accept_samples = samples[u < evals]
        reject_num_sample += torch.sum(u >= evals).item()
        total_num_sample += samples.shape[0]

        if accept_sample is None:
            accept_sample = current_accept_samples
        else:
            accept_sample = torch.cat([accept_sample, current_accept_samples], dim=0)

    if max_samples is not None and total_num_sample >= max_samples:
        warnings.warn(f"Rejection Sampling reaches the maximum number of samples: {max_samples}.")
    return accept_sample[:num_samples], {'rejection_rate': reject_num_sample/total_num_sample}

@_bpt_decorator
def adaptive_rejection_sampling(num_samples:int, 
                                target: Union[Distribution,BiProbTrans, Func],
                                lower:float,
                                upper:float,) -> Tuple[torch.tensor, Any]:
    r"""
    Adaptive Rejection sampling to draw samples from a logconcave target distribution. 
    See section 11.1.3 of [Bishop2006PRML]

    Args:
        num_samples(int): the number of samples to be drawn
        target(union[Distribution,BiProbTrans,Func]): the target 1-dimension distribution
        lower(float): the lower point to start the grid, the derivative here should be positive
        upper(float): the upper point to end the grid, the derivative here should be negative                            
    """
    if lower > upper:
        raise ValueError(f"The Value of lower point should be smaller than the upper point")
    if np.isinf(lower) or np.isinf(upper):
        raise ValueError(f"The Value of lower point or upper point is invalid")

    eval_points = torch.Tensor([[lower],[upper]])

    eval_points.requires_grad = True

    eval_bound = target(eval_points)
                 
