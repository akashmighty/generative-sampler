import warnings
import numpy as np
import torch
import math
from typing import Union, Tuple, Callable, Any, Optional, List
from .._common import _bpt_decorator, Func, Distribution, Condistribution, BiProbTrans
from torch.distributions import MultivariateNormal
from sampler.distribution import LinearEnvelop1D, UpdateLinearEnvelop1D
from sampler.distribution import TDWrapper

