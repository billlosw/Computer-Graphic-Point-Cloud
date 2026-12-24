from math import isclose, isfinite


def integrate(points, fields, distance, method, weights):
    """Advance [B,M,3] by distance [B,1,1], with equal time per field."""
    if not fields or not weights or len(weights) % len(fields):
        raise ValueError('Each field needs an equal number of steps')
    if any(not isfinite(w) or w <= 0 for w in weights):
        raise ValueError('Step weights must be positive and finite')
    count = len(weights) // len(fields)
    for i, field in enumerate(fields):
        segment = weights[i * count:(i + 1) * count]
        if not isclose(sum(segment), 1 / len(fields), abs_tol=1e-7):
            raise ValueError('Step weights must split unit time equally')
        for weight in segment:
            h = distance * weight
            velocity = field(points)
            if method == 'heun':
                velocity = (velocity + field(points + h * velocity)) * 0.5
            elif method == 'midpoint':
                velocity = field(points + (0.5 * h) * velocity)
            elif method != 'euler':
                raise ValueError(f'Unknown solver {method}')
            points = points + h * velocity
    return points
