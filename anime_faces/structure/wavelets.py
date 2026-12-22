"""Two levels of orthonormal Haar detail on an RGB residual."""
import torch


def haar_split(image):
    top_left = image[..., ::2, ::2]
    top_right = image[..., ::2, 1::2]
    bottom_left = image[..., 1::2, ::2]
    bottom_right = image[..., 1::2, 1::2]
    top_sum, bottom_sum = top_left + top_right, bottom_left + bottom_right
    top_diff, bottom_diff = top_left - top_right, bottom_left - bottom_right
    low = (top_sum + bottom_sum) * .5
    detail = torch.cat((top_diff + bottom_diff, top_sum - bottom_sum, top_diff - bottom_diff), dim=1) * .5
    return low, detail


def detail_bands(residual):
    low, fine = haar_split(residual)
    _, coarse = haar_split(low)
    return fine, coarse


def detail_energy(residual):
    """Sum of squared detail coefficients per input value, separately per portrait."""
    fine, coarse = detail_bands(residual)
    return .75 * fine.square().mean((1, 2, 3)) + .1875 * coarse.square().mean((1, 2, 3))
