"""Match signed luminance differences in the centre of a face crop."""

from torch.nn import functional as F

from anime_faces.models.stylegan import landmark_heatmaps


def face_structure_support(points):
    centres = landmark_heatmaps(points, 64).amax(1, keepdim=True)
    return F.max_pool2d(centres, 9, stride=1, padding=4)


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


def face_structure_error(predicted, target, support, *, standardize):
    """Compare fine and coarse face contours on the clean training geometry."""
    coefficients = predicted.new_tensor((.299, .587, .114))[None, :, None, None]
    mass = support.sum((-2, -1), keepdim=True).clamp_min(1e-6)
    luminance = [(image * coefficients).sum(1, keepdim=True) for image in (predicted, target)]
    centred = [image - (image * support).sum((-2, -1), keepdim=True) / mass for image in luminance]
    deviations = [((image.square() * support).sum((-2, -1), keepdim=True) / mass).clamp_min(.01 ** 2).sqrt()
                  for image in centred]
    output_scale = deviations[0] if standardize else deviations[1]
    luminance = (centred[0] / output_scale, centred[1] / deviations[1])

    distances = []
    for scale in (1, 2):
        predicted_level, target_level = (F.avg_pool2d(image.contiguous(), scale) for image in luminance)
        mask = F.avg_pool2d(support.contiguous(), scale)
        for dimension in (-1, -2):
            weight = (mask.narrow(dimension, 0, mask.size(dimension) - 1) +
                      mask.narrow(dimension, 1, mask.size(dimension) - 1)) * .5
            difference = predicted_level.diff(dim=dimension) - target_level.diff(dim=dimension)
            distances.append((difference.abs() * weight).sum((1, 2, 3)) / weight.sum((1, 2, 3)).clamp_min(1e-6))
    return sum(distances) / len(distances)
