"""Valid polyhedral outer approximation to a vector group e-process."""

import numpy as np
from scipy.optimize import brentq

from stream_certificate import Region, certify_region, normalize_groups, panel_maps


class PanelWealth:
    def __init__(self, counts, alpha):
        observations = normalize_groups(counts)
        n, k = observations.shape
        history = np.vstack((np.zeros((1, k)), observations.cumsum(axis=0)[:-1]))
        forecast = (history + .5) / (np.arange(n)[:, None] + .5 * k)
        self.payoff = .5 * forecast * observations
        self.center = (observations.sum(axis=0) + .5) / (n + .5 * k)
        self.level = -np.log(alpha)

    def log_wealth(self, point):
        return np.log(.5 + (self.payoff / point).sum(axis=1)).sum()

    def tangent(self, point):
        factors = .5 + (self.payoff / point).sum(axis=1)
        gradient = -(self.payoff / factors[:, None]).sum(axis=0) / point**2
        scale = max(1., abs(gradient).max())
        boundary = self.level - np.log(factors).sum() + gradient @ point
        return gradient / scale, boundary / scale

    def rays(self):
        dimension = len(self.center)
        base = self.log_wealth(self.center) - self.level
        pieces = [self.tangent(self.center)]
        if dimension == 1:
            return pieces
        for i, vertex in enumerate(np.eye(dimension)):
            face = self.center.copy()
            face[i] = 0.
            face /= face.sum()
            for endpoint in (face, vertex):
                direction = (endpoint - self.center) * (1 - 1e-7)
                if self.log_wealth(self.center + direction) <= self.level:
                    continue
                if base <= 0:
                    root = brentq(lambda fraction: self.log_wealth(self.center + fraction * direction)
                                  - self.level, 0., 1.)
                    point = self.center + root * direction
                else:
                    point = self.center + direction
                pieces.append(self.tangent(point))
        return pieces


def vector_certificate(a, v, paired, utilities, reference, alpha=.05, rounds=2):
    """Return the current exact LP result and the enclosing halfspaces."""
    shape = utilities.shape[1:]
    if not np.isfinite(alpha) or not 0. < alpha < 1.:
        raise ValueError("Invalid confidence budget")
    if (a.shape[1:], v.shape[1:]) != (shape[:2], (shape[0], shape[2])):
        raise ValueError("Panel shapes must match the utility tensor")
    a_map, v_map = panel_maps(shape)
    data = [(a, a_map), (v, v_map)]
    if paired is not None:
        if paired.shape[1:] != shape:
            raise ValueError("Paired counts need the joint state shape")
        data.append((paired, np.eye(a_map.shape[1])))
    budget = alpha / len(data)
    streams = [(PanelWealth(counts, budget), mapping) for counts, mapping in data if len(counts)]
    rows, limits = [], []

    def append(mapping, tangent):
        slope, cap = tangent
        row = slope @ mapping
        rows.append(row)
        limits.append((min(row), cap + 1e-10))

    for process, mapping in streams:
        for tangent in process.rays():
            append(mapping, tangent)

    region = Region(np.asarray(rows), np.asarray(limits))
    cert = certify_region(region, utilities, reference)
    for _ in range(rounds):
        if cert is None:
            break
        count = len(rows)
        for witness in (cert.upper_witness, cert.lower_witness):
            for process, mapping in streams:
                point = np.maximum(mapping @ witness.ravel(), 1e-8)
                point /= point.sum()
                if process.log_wealth(point) > process.level + 1e-5:
                    append(mapping, process.tangent(point))
        if count == len(rows):
            break
        region = Region(np.asarray(rows), np.asarray(limits))
        cert = certify_region(region, utilities, reference)
    return cert, region
