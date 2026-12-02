import numpy as np


class SGD:
    def __init__(self, lr=0.1, momentum=0.0, weight_decay=0.0):
        self.lr, self.momentum, self.wd, self.v = lr, momentum, weight_decay, {}

    def step(self, model):
        for i, layer in enumerate(model.layers):
            for name, p in layer.params.items():
                g = layer.grads[name] + self.wd * p
                v = self.v.get((i, name), 0.0) * self.momentum - self.lr * g
                self.v[(i, name)] = v
                p += v


class Adam:
    def __init__(self, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr, (self.b1, self.b2), self.eps, self.wd = lr, betas, eps, weight_decay
        self.m, self.v, self.t = {}, {}, 0

    def step(self, model):
        self.t += 1
        for i, layer in enumerate(model.layers):
            for name, p in layer.params.items():
                g = layer.grads[name] + self.wd * p
                m = self.m[(i, name)] = self.b1 * self.m.get((i, name), 0.0) + (1 - self.b1) * g
                v = self.v[(i, name)] = self.b2 * self.v.get((i, name), 0.0) + (1 - self.b2) * g * g
                m_hat, v_hat = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)   # bias correction
                p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
