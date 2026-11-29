"""tinynn: a tiny neural network library written from scratch with NumPy, for learning."""
from .layers import Dense, Dropout, ReLU, Sequential, Sigmoid, Tanh, mlp
from .losses import MSE, SoftmaxCrossEntropy
from .optim import SGD, Adam
from .train import accuracy, fit
from .gradcheck import gradient_check

__version__ = "0.1.0"
__all__ = ["Dense", "Dropout", "ReLU", "Sequential", "Sigmoid", "Tanh", "mlp", "MSE", "SoftmaxCrossEntropy",
           "SGD", "Adam", "accuracy", "fit", "gradient_check"]
