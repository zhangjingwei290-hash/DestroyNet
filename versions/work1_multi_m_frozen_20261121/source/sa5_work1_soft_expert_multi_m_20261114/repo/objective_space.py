"""Projection shared by repair, selection, archive admission, and reporting."""
import copy
import numpy as np
from stage1_mechanisms import dynamic_score as frozen_score


def dynamic_coordinates(objectives, scales, reference, active):
    points = np.asarray(objectives, dtype=float)
    inside = points[np.all(points[:, active] <= reference[list(active)], axis=1)]
    points = inside if len(inside) >= 2 else points
    ideal = points.min(0)
    span = np.maximum(points.max(0) - ideal, .05 * scales)
    return ideal, span


def dynamic_score(values, weights, ideal, span, reference, scales, penalty, tie_eps, active):
    ids = list(active)
    return frozen_score(np.asarray(values)[..., ids], np.asarray(weights)[..., ids],
                        np.asarray(ideal)[ids], np.asarray(span)[ids],
                        np.asarray(reference)[ids], np.asarray(scales)[ids], penalty, tie_eps)


def union(archive, points, active):
    ids = list(active)
    result = list(archive)
    values = np.asarray([p['objectives'] for p in result], dtype=float).reshape(-1, 5)[:, ids]
    for point in points:
        value = np.asarray(point['objectives'])[ids]
        if np.any(np.all(values <= value, axis=1)):
            continue
        keep = ~np.all(value <= values, axis=1)
        result = [p for p, retained in zip(result, keep) if retained]
        result.append(copy.deepcopy(point))
        values = np.concatenate((values[keep], value[None]), axis=0)
    return result


class ProjectedScore:
    active_objectives = tuple(range(5))

    def scalar_context(self):
        return dict(mins=self.dynamic_ideal, ranges=self.dynamic_span,
                    physical_reference=self.offset + self.scales * np.asarray(self.box['reference']),
                    physical_scales=self.scales, penalty=1., tie_eps=1e-3,
                    active_objectives=self.active_objectives)

    def score(self, values):
        c = self.scalar_context()
        return float(dynamic_score(values, self.preference, c['mins'], c['ranges'],
                                   c['physical_reference'], c['physical_scales'],
                                   c['penalty'], c['tie_eps'], c['active_objectives']))
