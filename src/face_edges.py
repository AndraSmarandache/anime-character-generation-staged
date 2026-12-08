"""Match signed luminance differences in the centre of a face crop."""


def signed_luminance_edges(images):
    weights = images.new_tensor((.299, .587, .114))[None, :, None, None]
    luminance = (images * weights).sum(1)
    return luminance.diff(dim=-1), luminance.diff(dim=-2)


def signed_contour_loss(predicted, target, *, per_image=False):
    output, reference = (signed_luminance_edges(image[:, :, 8:-8, 8:-8]) for image in (predicted, target))
    dimensions = (1, 2) if per_image else None
    distances = []
    for observed, expected in zip(output, reference, strict=True):
        strength = expected.abs()
        weights = 1 + 3 * strength / (strength + .15)
        error = (observed - expected).abs() * weights
        distances.append(error.sum(dim=dimensions) / weights.sum(dim=dimensions))
    return (distances[0] + distances[1]) / 2
