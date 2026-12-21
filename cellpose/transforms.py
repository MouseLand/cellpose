"""
Copyright © 2025 Howard Hughes Medical Institute, Authored by Carsen Stringer , Michael Rariden and Marius Pachitariu.
"""
import logging

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch.fft import fft2, fftshift, ifft2
from torchvision.transforms import functional as F
from torchvision.transforms import _functional_tensor as F_t

transforms_logger = logging.getLogger(__name__)


def _taper_mask(ly=224, lx=224, sig=7.5):
    """
    Generate a taper mask.

    Args:
        ly (int): The height of the mask. Default is 224.
        lx (int): The width of the mask. Default is 224.
        sig (float): The sigma value for the tapering function. Default is 7.5.

    Returns:
        numpy.ndarray: The taper mask.

    """
    bsize = max(224, max(ly, lx))
    xm = np.arange(bsize)
    xm = np.abs(xm - xm.mean())
    mask = 1 / (1 + np.exp((xm - (bsize / 2 - 20)) / sig))
    mask = mask * mask[:, np.newaxis]
    mask = mask[bsize // 2 - ly // 2:bsize // 2 + ly // 2 + ly % 2,
                bsize // 2 - lx // 2:bsize // 2 + lx // 2 + lx % 2]
    return mask


def unaugment_tiles(y):
    """Reverse test-time augmentations for averaging (includes flipping of flowsY and flowsX).

    Args:
        y (float32): Array of shape (ntiles_y, ntiles_x, chan, Ly, Lx) where chan = (flowsY, flowsX, cell prob).

    Returns:
        float32: Array of shape (ntiles_y, ntiles_x, chan, Ly, Lx).

    """
    for j in range(y.shape[0]):
        for i in range(y.shape[1]):
            if j % 2 == 0 and i % 2 == 1:
                y[j, i] = y[j, i, :, ::-1, :]
                y[j, i, 0] *= -1
            elif j % 2 == 1 and i % 2 == 0:
                y[j, i] = y[j, i, :, :, ::-1]
                y[j, i, 1] *= -1
            elif j % 2 == 1 and i % 2 == 1:
                y[j, i] = y[j, i, :, ::-1, ::-1]
                y[j, i, 0] *= -1
                y[j, i, 1] *= -1
    return y


def average_tiles(y, ysub, xsub, Ly, Lx):
    """
    Average the results of the network over tiles.

    Args:
        y (float): Output of cellpose network for each tile. Shape: [ntiles x nclasses x bsize x bsize]
        ysub (list): List of arrays with start and end of tiles in Y of length ntiles
        xsub (list): List of arrays with start and end of tiles in X of length ntiles
        Ly (int): Size of pre-tiled image in Y (may be larger than original image if image size is less than bsize)
        Lx (int): Size of pre-tiled image in X (may be larger than original image if image size is less than bsize)

    Returns:
        yf (float32): Network output averaged over tiles. Shape: [nclasses x Ly x Lx]
    """
    Navg = np.zeros((Ly, Lx))
    yf = np.zeros((y.shape[1], Ly, Lx), np.float32)
    # taper edges of tiles
    mask = _taper_mask(ly=y.shape[-2], lx=y.shape[-1])
    for j in range(len(ysub)):
        yf[:, ysub[j][0]:ysub[j][1], xsub[j][0]:xsub[j][1]] += y[j] * mask
        Navg[ysub[j][0]:ysub[j][1], xsub[j][0]:xsub[j][1]] += mask
    yf /= Navg
    return yf


def make_tiles(imgi, bsize=224, augment=False, tile_overlap=0.1):
    """Make tiles of image to run at test-time.

    Args:
        imgi (np.ndarray): Array of shape (nchan, Ly, Lx) representing the input image.
        bsize (int, optional): Size of tiles. Defaults to 224.
        augment (bool, optional): Whether to flip tiles and set tile_overlap=2. Defaults to False.
        tile_overlap (float, optional): Fraction of overlap of tiles. Defaults to 0.1.

    Returns:
        A tuple containing (IMG, ysub, xsub, Ly, Lx):
        IMG (np.ndarray): Array of shape (ntiles, nchan, bsize, bsize) representing the tiles.
        ysub (list): List of arrays with start and end of tiles in Y of length ntiles.
        xsub (list): List of arrays with start and end of tiles in X of length ntiles.
        Ly (int): Height of the input image.
        Lx (int): Width of the input image.
    """
    nchan, Ly, Lx = imgi.shape
    if augment:
        bsize = np.int32(bsize)
        # pad if image smaller than bsize
        if Ly < bsize:
            imgi = np.concatenate((imgi, np.zeros((nchan, bsize - Ly, Lx))), axis=1)
            Ly = bsize
        if Lx < bsize:
            imgi = np.concatenate((imgi, np.zeros((nchan, Ly, bsize - Lx))), axis=2)
        Ly, Lx = imgi.shape[-2:]
        
        # tiles overlap by half of tile size
        ny = max(2, int(np.ceil(2. * Ly / bsize)))
        nx = max(2, int(np.ceil(2. * Lx / bsize)))
        ystart = np.linspace(0, Ly - bsize, ny).astype(int)
        xstart = np.linspace(0, Lx - bsize, nx).astype(int)

        ysub = []
        xsub = []

        # flip tiles so that overlapping segments are processed in rotation
        IMG = np.zeros((len(ystart), len(xstart), nchan, bsize, bsize), np.float32)
        for j in range(len(ystart)):
            for i in range(len(xstart)):
                ysub.append([ystart[j], ystart[j] + bsize])
                xsub.append([xstart[i], xstart[i] + bsize])
                IMG[j, i] = imgi[:, ysub[-1][0]:ysub[-1][1], xsub[-1][0]:xsub[-1][1]]
                # flip tiles to allow for augmentation of overlapping segments
                if j % 2 == 0 and i % 2 == 1:
                    IMG[j, i] = IMG[j, i, :, ::-1, :]
                elif j % 2 == 1 and i % 2 == 0:
                    IMG[j, i] = IMG[j, i, :, :, ::-1]
                elif j % 2 == 1 and i % 2 == 1:
                    IMG[j, i] = IMG[j, i, :, ::-1, ::-1]
    else:
        tile_overlap = min(0.5, max(0.05, tile_overlap))
        bsizeY, bsizeX = min(bsize, Ly), min(bsize, Lx)
        bsizeY = np.int32(bsizeY)
        bsizeX = np.int32(bsizeX)
        # tiles overlap by 10% tile size
        ny = 1 if Ly <= bsize else int(np.ceil((1. + 2 * tile_overlap) * Ly / bsize))
        nx = 1 if Lx <= bsize else int(np.ceil((1. + 2 * tile_overlap) * Lx / bsize))
        ystart = np.linspace(0, Ly - bsizeY, ny).astype(int)
        xstart = np.linspace(0, Lx - bsizeX, nx).astype(int)

        ysub = []
        xsub = []
        IMG = np.zeros((len(ystart), len(xstart), nchan, bsizeY, bsizeX), np.float32)
        for j in range(len(ystart)):
            for i in range(len(xstart)):
                ysub.append([ystart[j], ystart[j] + bsizeY])
                xsub.append([xstart[i], xstart[i] + bsizeX])
                IMG[j, i] = imgi[:, ysub[-1][0]:ysub[-1][1], xsub[-1][0]:xsub[-1][1]]

    return IMG, ysub, xsub, Ly, Lx


def normalize99(Y, lower=1, upper=99, copy=True, downsample=False):
    """
    Normalize the image so that 0.0 corresponds to the 1st percentile and 1.0 corresponds to the 99th percentile.

    Args:
        Y (ndarray): The input image (for downsample, use [Ly x Lx] or [Lz x Ly x Lx]).
        lower (int, optional): The lower percentile. Defaults to 1.
        upper (int, optional): The upper percentile. Defaults to 99.
        copy (bool, optional): Whether to create a copy of the input image. Defaults to True.
        downsample (bool, optional): Whether to downsample image to compute percentiles. Defaults to False.

    Returns:
        ndarray: The normalized image.
    """
    X = Y.copy() if copy else Y
    X = X.astype("float32") if X.dtype!="float64" and X.dtype!="float32" else X
    if downsample and X.size > 224**3:
        nskip = [max(1, X.shape[i] // 224) for i in range(X.ndim)]
        nskip[0] = max(1, X.shape[0] // 50) if X.ndim == 3 else nskip[0]
        slc = tuple([slice(0, X.shape[i], nskip[i]) for i in range(X.ndim)])
        x01 = np.percentile(X[slc], lower)
        x99 = np.percentile(X[slc], upper)
    else:
        x01 = np.percentile(X, lower)
        x99 = np.percentile(X, upper)
    if x99 - x01 > 1e-3:
        X -= x01 
        X /= (x99 - x01)
    else:
        X[:] = 0
    return X


def normalize99_tile(img, blocksize=100, lower=1., upper=99., tile_overlap=0.1,
                     norm3D=False, smooth3D=0):
    """Compute normalization like normalize99 function but in tiles, for a single channel.

    Args:
        img (numpy.ndarray): Single-channel array of shape Ly x Lx, or Lz x Ly x Lx for a z-stack.
        blocksize (float, optional): Size of tiles. Defaults to 100.
        lower (float, optional): Lower percentile for normalization. Defaults to 1.0.
        upper (float, optional): Upper percentile for normalization. Defaults to 99.0.
        tile_overlap (float, optional): Fraction of overlap of tiles. Defaults to 0.1.
        norm3D (bool, optional): Use same tiled normalization for each z-plane. Defaults to False.
        smooth3D (int, optional): Standard deviation (in planes) of gaussian smoothing of the tile normalization values across z, only used when norm3D is False; 0 turns it off. Defaults to 0.

    Returns:
        numpy.ndarray: Normalized float32 array of the same shape as img (the input is not modified).
    """
    if img.ndim not in (2, 3):
        raise ValueError(f"normalize99_tile expects a single-channel image of shape Ly x Lx or Lz x Ly x Lx, got shape {img.shape}")
    is2D = img.ndim == 2
    img = img[np.newaxis] if is2D else img
    Lz, Ly, Lx = img.shape

    tile_overlap = min(0.5, max(0.05, tile_overlap))
    blocksizeY, blocksizeX = min(blocksize, Ly), min(blocksize, Lx)
    blocksizeY = np.int32(blocksizeY)
    blocksizeX = np.int32(blocksizeX)
    # tiles overlap by 10% tile size
    ny = 1 if Ly <= blocksize else int(np.ceil(
        (1. + 2 * tile_overlap) * Ly / blocksize))
    nx = 1 if Lx <= blocksize else int(np.ceil(
        (1. + 2 * tile_overlap) * Lx / blocksize))
    ystart = np.linspace(0, Ly - blocksizeY, ny).astype(int)
    xstart = np.linspace(0, Lx - blocksizeX, nx).astype(int)

    x01_tiles_z = np.zeros((Lz, ny, nx), "float32")
    x99_tiles_z = np.zeros((Lz, ny, nx), "float32")
    for z in range(Lz):
        IMG = np.zeros((ny, nx, blocksizeY, blocksizeX), "float32")
        for j in range(ny):
            for i in range(nx):
                IMG[j, i] = img[z, ystart[j]:ystart[j] + blocksizeY,
                                xstart[i]:xstart[i] + blocksizeX]
        x01_tiles = np.percentile(IMG, lower, axis=(-2, -1))
        x99_tiles = np.percentile(IMG, upper, axis=(-2, -1))

        # fill areas with small differences with neighboring squares
        to_fill = x99_tiles - x01_tiles < 1e-3
        if to_fill.sum() > 0 and to_fill.sum() < to_fill.size:
            fill_vals = np.nonzero(to_fill)
            fill_neigh = np.nonzero(~to_fill)
            nearest_neigh = (
                (fill_vals[0] - fill_neigh[0][:, np.newaxis])**2 +
                (fill_vals[1] - fill_neigh[1][:, np.newaxis])**2).argmin(axis=0)
            x01_tiles[fill_vals] = x01_tiles[fill_neigh[0][nearest_neigh],
                                             fill_neigh[1][nearest_neigh]]
            x99_tiles[fill_vals] = x99_tiles[fill_neigh[0][nearest_neigh],
                                             fill_neigh[1][nearest_neigh]]
        elif to_fill.sum() == to_fill.size:
            x01_tiles[:] = 0
            x99_tiles[:] = 1
        x01_tiles_z[z] = x01_tiles
        x99_tiles_z[z] = x99_tiles

    # smooth tile values across neighboring tiles in y and x
    for a in range(1, 3):
        x01_tiles_z = gaussian_filter1d(x01_tiles_z, 1, axis=a)
        x99_tiles_z = gaussian_filter1d(x99_tiles_z, 1, axis=a)
    # smooth over z only when normalizing each plane separately
    if not norm3D and smooth3D > 0 and Lz > 1:
        x01_tiles_z = gaussian_filter1d(x01_tiles_z, smooth3D, axis=0)
        x99_tiles_z = gaussian_filter1d(x99_tiles_z, smooth3D, axis=0)

    if not norm3D and Lz > 1:
        x01 = np.zeros((Lz, Ly, Lx), "float32")
        x99 = np.zeros((Lz, Ly, Lx), "float32")
        for z in range(Lz):
            x01[z] = cv2.resize(x01_tiles_z[z], (Lx, Ly),
                                interpolation=cv2.INTER_LINEAR)
            x99[z] = cv2.resize(x99_tiles_z[z], (Lx, Ly),
                                interpolation=cv2.INTER_LINEAR)
        if (x99 - x01).min() < 1e-3:
            raise ZeroDivisionError(
                "cannot use norm3D=False with tile_norm, sample is too sparse; set norm3D=True or tile_norm=0"
            )
    else:
        # same normalization for every plane, broadcast over z
        x01 = cv2.resize(x01_tiles_z.mean(axis=0), (Lx, Ly),
                         interpolation=cv2.INTER_LINEAR)
        x99 = cv2.resize(x99_tiles_z.mean(axis=0), (Lx, Ly),
                         interpolation=cv2.INTER_LINEAR)

    # normalize
    img_norm = (img.astype("float32") - x01) / (x99 - x01)

    return img_norm[0] if is2D else img_norm


def gaussian_kernel(sigma, Ly, Lx, device=torch.device("cpu")):
    """
    Generates a 2D Gaussian kernel.

    Args:
        sigma (float): Standard deviation of the Gaussian distribution.
        Ly (int): Number of pixels in the y-axis.
        Lx (int): Number of pixels in the x-axis.
        device (torch.device, optional): Device to store the kernel tensor. Defaults to torch.device("cpu").

    Returns:
        torch.Tensor: 2D Gaussian kernel tensor.

    """
    y = torch.linspace(-Ly / 2, Ly / 2 + 1, Ly, device=device)
    x = torch.linspace(-Ly / 2, Ly / 2 + 1, Lx, device=device)
    y, x = torch.meshgrid(y, x, indexing="ij")
    kernel = torch.exp(-(y**2 + x**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel


def smooth_sharpen_img(img, smooth_radius=6, sharpen_radius=12,
                       device=torch.device("cpu")):
    """Sharpen blurry images with surround subtraction and/or smooth noisy images, for a single channel.

    Args:
        img (numpy.ndarray): Single-channel array of shape Ly x Lx, or Lz x Ly x Lx for a z-stack
            (each plane is filtered separately).
        smooth_radius (float, optional): Size of gaussian smoothing filter, recommended to be 1/10-1/4 of cell diameter
            (if also sharpening, should be 2-3x smaller than sharpen_radius). Defaults to 6.
        sharpen_radius (float, optional): Size of gaussian surround filter, recommended to be 1/8-1/2 of cell diameter
            (if also smoothing, should be 2-3x larger than smooth_radius). Defaults to 12.
        device (torch.device, optional): Device on which to perform sharpening.
            Will be faster on GPU but need to ensure GPU has RAM for image. Defaults to torch.device("cpu").

    Returns:
        img_sharpen (float32): Array of the same shape as img (the input is not modified).
    """
    if img.ndim not in (2, 3):
        raise ValueError(f"smooth_sharpen_img expects a single-channel image of shape Ly x Lx or Lz x Ly x Lx, got shape {img.shape}")
    if smooth_radius <= 0 and sharpen_radius <= 0:
        return img.astype("float32")

    is2D = img.ndim == 2
    img_sharpen = torch.from_numpy(img.astype("float32")).to(device)
    img_sharpen = img_sharpen.unsqueeze(0) if is2D else img_sharpen
    Lz, Ly, Lx = img_sharpen.shape

    if smooth_radius > 0:
        kernel = gaussian_kernel(smooth_radius, Ly, Lx, device=device)
        if sharpen_radius > 0:
            kernel += -1 * gaussian_kernel(sharpen_radius, Ly, Lx, device=device)
    else:
        kernel = -1 * gaussian_kernel(sharpen_radius, Ly, Lx, device=device)
        kernel[Ly // 2, Lx // 2] = 1

    fhp = torch.conj(fft2(kernel))
    for z in range(Lz):
        img_filt = torch.real(ifft2(fft2(img_sharpen[z]) * fhp))
        img_sharpen[z] = fftshift(img_filt)

    img_sharpen = img_sharpen[0] if is2D else img_sharpen
    return img_sharpen.cpu().numpy()


def _convert_image_3d(x, channel_axis=None, z_axis=None):
    """
    Convert a 3D or 4D image array to have dimensions ordered as (Z, X, Y, C).

    Arrays of ndim=3 are assumed to be grayscale and must be specified with z_axis. 
    Arrays of ndim=4 must have both `channel_axis` and `z_axis` specified.
    
    Args:
        x (numpy.ndarray): Input image array. Must be either 3D (assumed to be grayscale 3D) or 4D. 
        channel_axis (int): The axis index corresponding to the channel dimension in the input array. \
            Must be specified for 4D images.
        z_axis (int): The axis index corresponding to the depth (Z) dimension in the input array. \
            Must be specified for both 3D and 4D images.

    Returns:
        numpy.ndarray: A 4D image array with dimensions ordered as (Z, X, Y, C), where C is the channel 
        dimension. If the input has fewer than 3 channels, the output will be padded with zeros to \
            have 3 channels. If the input has more than 3 channels, only the first 3 channels will be retained.
    
    Raises:
        ValueError: If `z_axis` is not specified for 3D images. If either `channel_axis` or `z_axis` \
            is not specified for 4D images. If the input image does not have 3 or 4 dimensions.

    Notes:
        - For 3D images (ndim=3), the function assumes the input is grayscale and adds a singleton channel dimension.
        - The function reorders the dimensions of the input array to ensure the output has the desired (Z, X, Y, C) order.
        - If the number of channels is not equal to 3, the function either truncates or pads the \
            channels to ensure the output has exactly 3 channels.
    """

    if x.ndim < 3 or x.ndim > 4:
        raise ValueError(f"Input image must have 3 or 4 dimensions, input shape: {x.shape}, ndim={x.ndim}")
    
    if z_axis is None:
        raise ValueError("z_axis must be specified for 3D images of ndim=3 or 4D images of ndim=4")
    elif channel_axis is None and x.ndim == 4:
        raise ValueError("channel_axis must be specified for 4D images of ndim=4")
    else:
        if z_axis > x.ndim - 1 or z_axis < -x.ndim:
            raise IndexError(f"z_axis {z_axis} is out of bounds for input array with {x.ndim} dimensions")
        if channel_axis is not None:
            if channel_axis > x.ndim - 1 or channel_axis < -x.ndim:
                raise IndexError(f"channel_axis {channel_axis} is out of bounds for input array with {x.ndim} dimensions")

    z_axis += x.ndim if z_axis < 0 else 0

    # if image is ndim==3, assume it is greyscale 3D and use provided z_axis
    if x.ndim == 3:
        # add in channel axis
        x = x[..., None]
        channel_axis = 3

    channel_axis += x.ndim if channel_axis < 0 else 0

    if z_axis == channel_axis:
        raise ValueError(f"z_axis and channel_axis cannot be the same, got z_axis={z_axis}, channel_axis={channel_axis}")

    yx_axes = [i for i in range(x.ndim) if i not in (z_axis, channel_axis)]
    
    # make ZYXC order
    x = x.transpose(z_axis, yx_axes[0], yx_axes[1], channel_axis)

    # Handle cases with not 3 channels:
    nchan = x.shape[3]
    if nchan != 3:
        if nchan > 3:
            transforms_logger.warning("more than 3 channels provided, only segmenting on first 3 channels")
            x = x[..., :3]
        
    return x


def convert_image(x, channel_axis=None, z_axis=None, do_3D=False):
    """Converts the image to have the z-axis first, channels last. Image will be converted to 3 channels if it is not already.
    If more than 3 channels are provided, only the first 3 channels will be used. 

    Accepts: 
        - 2D images with no channel dimension: `z_axis` and `channel_axis` must be `None`
        - 2D images with channel dimension: `channel_axis` will be guessed between first or last axis, can also specify `channel_axis`. `z_axis` must be `None`
        - Batch of 2D images having shape: [N, H, W, C] with N images in the batch
        - 3D images with or without channels: 

    Args:
        x (numpy.ndarray or torch.Tensor): The input image.
        channel_axis (int or None): The axis of the channels in the input image. If None, the axis is determined automatically.
        z_axis (int or None): The axis of the z-dimension in the input image. If None, the axis is determined automatically.
        do_3D (bool): Whether to process the image in 3D mode. Defaults to False.

    Returns:
        numpy.ndarray: The converted image with channels last.

    Raises:
        ValueError: If the input image is 2D and do_3D is True.
    """

    ndim = x.ndim
    if ndim < 2 or ndim > 4:
        raise ValueError(f"Input image must have 2, 3, or 4 dimensions, input shape: {x.shape}, ndim={x.ndim}")

    # check if image is a torch array instead of numpy array, convert to numpy
    if torch.is_tensor(x):
        transforms_logger.warning("torch array used as input, converting to numpy")
        x = x.cpu().numpy()

    if z_axis is not None and not do_3D:
        raise ValueError("2D image processing selected, but z_axis is not None. Set z_axis=None to process 2D images.")

    if do_3D:
        return _convert_image_3d(x, channel_axis=channel_axis, z_axis=z_axis)
    
    z_axis = None
    if channel_axis is not None:
        if ndim == 2:
            raise ValueError("2D image provided, but channel_axis is not None. Set channel_axis=None to process 2D images of ndim=2.")
        elif ndim == 4 and (channel_axis == 0 or channel_axis == -4):
            raise ValueError(f"channel_axis cannot be 0 or -4 for 4D images, as this is reserved for batch dimension. Got channel_axis={channel_axis} for input with shape {x.shape}")
        elif ndim == 4:
            z_axis = 0
    elif ndim == 2:
        x = x[..., None] # add in channel axis
        channel_axis = 2
    elif ndim == 3:
        # guess channel axis between first and last, assuming channel axis is smaller
        channel_axis = 0 if x.shape[0] < x.shape[-1] else 2
    else: # 4D image
        channel_axis = 1 if x.shape[1] < x.shape[-1] else 3
        z_axis = 0
        
    channel_axis += x.ndim if channel_axis < 0 else 0
    
    yx_axes = [i for i in range(x.ndim) if i != channel_axis and i != z_axis]

    # make YXC order
    if z_axis is None: 
        x = x.transpose(yx_axes[0], yx_axes[1], channel_axis)
    else:
        x = x.transpose(z_axis, yx_axes[0], yx_axes[1], channel_axis)

    # Handle cases with not 3 channels:
    nchan = x.shape[-1]
    if nchan != 3:
        if nchan > 3:
            transforms_logger.warning("more than 3 channels provided, only segmenting on first 3 channels")
            x = x[..., :3]
        
    return x
    

def normalize_img(img, normalize=True, norm3D=True, invert=False, lowhigh=None,
                  percentile=(1., 99.), sharpen_radius=0, smooth_radius=0,
                  tile_norm_blocksize=0, tile_norm_smooth3D=0, axis=-1):
    """Normalize each channel of the image with optional inversion, smoothing, and sharpening.

    Args:
        img (ndarray): The input image with a channel axis, Ly x Lx x nchan or Lz x Ly x Lx x nchan
            (channel axis set by ``axis``). If it is 4-dimensional, it assumes the first non-channel
            axis is the Z dimension. The input is not modified.
        normalize (bool, optional): Whether to perform normalization. If False, the input image is
            returned as is and all other parameters are ignored (except ``invert``, which raises an error).
            Defaults to True.
        norm3D (bool, optional): Whether to normalize in 3D. If True, the entire 3D stack will
            be normalized per channel. If False, normalization is applied per Z-slice. Defaults to True.
        invert (bool, optional): Whether to invert the image. Useful if cells are dark instead of bright.
            Defaults to False.
        lowhigh (tuple or ndarray, optional): The lower and upper bounds for normalization.
            Can be a tuple of two values (applied to all channels) or an array of shape (nchan, 2)
            for per-channel normalization. If given, percentile, smoothing, sharpening and tile
            normalization are ignored. Defaults to None.
        percentile (tuple, optional): The lower and upper percentiles for normalization. If provided, it should be
            a tuple of two values. Each value should be between 0 and 100. Defaults to (1.0, 99.0).
        sharpen_radius (int, optional): The radius for sharpening the image, applied to each channel
            and z-plane separately (see smooth_sharpen_img). Defaults to 0.
        smooth_radius (int, optional): The radius for smoothing the image, applied to each channel
            and z-plane separately (see smooth_sharpen_img). Defaults to 0.
        tile_norm_blocksize (int, optional): The block size for tile-based normalization, applied to each
            channel separately (see normalize99_tile); 0 turns it off. Defaults to 0.
        tile_norm_smooth3D (int, optional): Standard deviation (in planes) of gaussian smoothing of the tile normalization values across z, only used when norm3D is False and tile_norm_blocksize > 0; 0 turns it off. Defaults to 0.
        axis (int, optional): The channel axis to loop over for normalization. Defaults to -1.

    Returns:
        ndarray: The normalized float32 image of the same size (a new array, unless normalize is False). Channels with no
            range of intensities are set to zero.

    Raises:
        ValueError: If the image has less than 3 dimensions.
        ValueError: If the provided lowhigh or percentile values are invalid.
        ValueError: If invert is True and normalize is False.

    """
    if not normalize:
        if invert:
            error_message = "Cannot invert image without normalization"
            transforms_logger.critical(error_message)
            raise ValueError(error_message)
        return img
    
    if img.ndim < 3:
        error_message = "Image needs to have at least 3 dimensions"
        transforms_logger.critical(error_message)
        raise ValueError(error_message)

    img_norm = img.astype(np.float32)
    if axis != -1 and axis != img_norm.ndim - 1:
        img_norm = np.moveaxis(img_norm, axis, -1)  # Move channel axis to last

    nchan = img_norm.shape[-1]

    # Validate and handle lowhigh bounds
    if lowhigh is not None:
        lowhigh = np.array(lowhigh)
        if lowhigh.shape == (2,):
            lowhigh = np.tile(lowhigh, (nchan, 1))  # Expand to per-channel bounds
        elif lowhigh.shape != (nchan, 2):
            error_message = "`lowhigh` must have shape (2,) or (nchan, 2)"
            transforms_logger.critical(error_message)
            raise ValueError(error_message)
        # check that lowhigh values are valid
        if np.any(lowhigh[:, 0] >= lowhigh[:, 1]):
            error_message = "`lowhigh` lower bound must be less than upper bound for all channels"
            transforms_logger.critical(error_message)
            raise ValueError(error_message)

    # Validate percentile
    if percentile is None:
        percentile = (1.0, 99.0)
    elif not (0 <= percentile[0] < percentile[1] <= 100):
        error_message = "Invalid percentile range, should be between 0 and 100"
        transforms_logger.critical(error_message)
        raise ValueError(error_message)

    # Apply normalization based on lowhigh or percentile
    cgood = np.zeros(nchan, "bool")
    if lowhigh is not None:
        for c in range(nchan):
            lower = lowhigh[c, 0]
            upper = lowhigh[c, 1]
            img_norm[..., c] -= lower 
            img_norm[..., c] /= (upper - lower)
            cgood[c] = True
    else:
        for c in range(nchan):
            if np.ptp(img_norm[..., c]) > 1e-6:
                cgood[c] = True

        # Apply sharpening and smoothing if specified
        if sharpen_radius > 0 or smooth_radius > 0:
            for c in range(nchan):
                if cgood[c]:
                    img_norm[..., c] = smooth_sharpen_img(
                        img_norm[..., c], sharpen_radius=sharpen_radius,
                        smooth_radius=smooth_radius
                    )

        # Apply tile-based normalization or standard normalization
        if tile_norm_blocksize > 0:
            for c in range(nchan):
                if cgood[c]:
                    img_norm[..., c] = normalize99_tile(
                        img_norm[..., c],
                        blocksize=tile_norm_blocksize,
                        lower=percentile[0],
                        upper=percentile[1],
                        smooth3D=tile_norm_smooth3D,
                        norm3D=norm3D,
                    )
        else:
            if img_norm.ndim == 3 or norm3D:  # i.e. if YXC, or ZYXC with norm3D=True
                for c in range(nchan):
                    if cgood[c]:
                        img_norm[..., c] = normalize99(
                            img_norm[..., c],
                            lower=percentile[0],
                            upper=percentile[1],
                            copy=False, downsample=True,
                        )
            else:  # i.e. if ZYXC with norm3D=False then per Z-slice
                for c in range(nchan):
                    if cgood[c]:
                        for z in range(img_norm.shape[0]):
                            img_norm[z, ..., c] = normalize99(
                                img_norm[z, ..., c],
                                lower=percentile[0],
                                upper=percentile[1],
                                copy=False, downsample=True,
                            )

    if invert:
        for c in range(nchan):
            if cgood[c]:
                img_norm[..., c] = 1 - img_norm[..., c]
    
    # The transformer can get confused if a channel is all 1's instead of all 0's:
    for i, chan_did_normalize in enumerate(cgood):
        if not chan_did_normalize:
            img_norm[..., i] = 0
            
    # Move channel axis back to the original position
    if axis != -1 and axis != img_norm.ndim - 1:
        img_norm = np.moveaxis(img_norm, -1, axis)

    return img_norm


def resize_safe(img, Ly, Lx, interpolation=cv2.INTER_LINEAR):
    """OpenCV resize function does not support uint32.

    This function converts the image to float32 before resizing and then converts it back to uint32. Not safe!
    References issue: https://github.com/MouseLand/cellpose/issues/937

    Implications:
    * Runtime: Runtime increases by 5x-50x due to type casting. However, with resizing being very efficient, this is not
    a big issue. A 10,000x10,000 image takes 0.47s instead of 0.016s to cast and resize on 32 cores on GPU.
    * Memory: However, memory usage increases. Not tested by how much.

    Args:
        img (ndarray): Image of size [Ly x Lx].
        Ly (int): Desired height of the resized image.
        Lx (int): Desired width of the resized image.
        interpolation (int, optional): OpenCV interpolation method. Defaults to cv2.INTER_LINEAR.

    Returns:
        ndarray: Resized image of size [Ly x Lx].

    """

    # cast image
    cast = img.dtype == np.uint32
    if cast:
        img = img.astype(np.float32)

    # resize
    ndim = img.ndim
    img = cv2.resize(img, (Lx, Ly), interpolation=interpolation)
    if img.ndim < ndim:
        img = img[..., None]

    # cast back
    if cast:
        img = img.round().astype(np.uint32)

    return img


def resize_image(img0, Ly=None, Lx=None, rsz=None, interpolation=cv2.INTER_LINEAR,
                 no_channels=False):
    """Resize image for computing flows / unresize for computing dynamics.

    Args:
        img0 (ndarray): Image of size [Y x X x nchan] or [Lz x Y x X x nchan] or [Lz x Y x X].
        Ly (int, optional): Desired height of the resized image. Defaults to None.
        Lx (int, optional): Desired width of the resized image. Defaults to None.
        rsz (float, optional): Resize coefficient(s) for the image. If Ly is None, rsz is used. Defaults to None.
        interpolation (int, optional): OpenCV interpolation method. Defaults to cv2.INTER_LINEAR.
        no_channels (bool, optional): Flag indicating whether to treat the third dimension as a channel.
            Defaults to False.

    Returns:
        ndarray: Resized image of size [Ly x Lx x nchan] or [Lz x Ly x Lx x nchan].

    Raises:
        ValueError: If Ly is None and rsz is None.

    """
    if Ly is None and rsz is None:
        error_message = "must give size to resize to or factor to use for resizing"
        transforms_logger.critical(error_message)
        raise ValueError(error_message)

    if Ly is None:
        # determine Ly and Lx using rsz
        if not isinstance(rsz, list) and not isinstance(rsz, np.ndarray):
            rsz = [rsz, rsz]
        if no_channels:
            Ly = int(img0.shape[-2] * rsz[-2])
            Lx = int(img0.shape[-1] * rsz[-1])
        else:
            Ly = int(img0.shape[-3] * rsz[-2])
            Lx = int(img0.shape[-2] * rsz[-1])

    # no_channels useful for z-stacks, so the third dimension is not treated as a channel
    # but if this is called for grayscale images, they first become [Ly,Lx,2] so ndim=3 but
    if (img0.ndim == 3 and no_channels) or (img0.ndim == 4 and not no_channels):
        if Ly == 0 or Lx == 0:
            raise ValueError(
                "diameter too high -- not enough pixels to resize to ratio")
        for i, img in enumerate(img0):
            imgi = resize_safe(img, Ly, Lx, interpolation=interpolation)
            if i==0:
                if no_channels:
                    imgs = np.zeros((img0.shape[0], Ly, Lx), imgi.dtype)
                else:
                    imgs = np.zeros((img0.shape[0], Ly, Lx, img0.shape[-1]), imgi.dtype)
            imgs[i] = imgi if imgi.ndim > 2 or no_channels else imgi[..., None]
    else:
        imgs = resize_safe(img0, Ly, Lx, interpolation=interpolation)
    return imgs


def resize_image_3d(img, shape, interpolation=cv2.INTER_LINEAR, no_channels=False):
    Lzr, Lyr, Lxr = shape
    Lz, Ly, Lx = img.shape[:3]
    if Lyr != Ly or Lxr != Lx:
        img_rsz = resize_image(img, Ly=Lyr, Lx=Lxr, interpolation=interpolation,
                                        no_channels=no_channels).astype(img.dtype)
    else:
        img_rsz = img
    if Lzr != Lz:
        tt = (1, 0, 2, 3) if not no_channels else (1, 0, 2)
        img_rsz = resize_image(img_rsz.transpose(tt), Ly=Lzr, Lx=Lxr,
                               interpolation=interpolation, 
                               no_channels=no_channels).astype(img.dtype).transpose(tt)
    return img_rsz

def get_pad_yx(Ly, Lx, div=16, extra=1, min_size=None):
    if min_size is None or Ly >= min_size[-2]:
        Lpad = int(div * np.ceil(Ly / div) - Ly)
    else:
        Lpad = max(0, min_size[-2] - Ly - (extra * div))
    ypad1 = extra * div // 2 + Lpad // 2
    ypad2 = extra * div // 2 + Lpad - Lpad // 2
    if min_size is None or Lx >= min_size[-1]:
        Lpad = int(div * np.ceil(Lx / div) - Lx)
    else:
        Lpad = max(0, min_size[-1] - Lx - (extra * div))
    xpad1 = extra * div // 2 + Lpad // 2
    xpad2 = extra * div // 2 + Lpad - Lpad // 2

    return ypad1, ypad2, xpad1, xpad2


def pad_image_ND(img0, div=16, extra=1, min_size=None, zpad=False):
    """Pad image for test-time so that its dimensions are a multiple of 16 (2D or 3D).

    Args:
        img0 (ndarray): Image of size [nchan (x Lz) x Ly x Lx].
        div (int, optional): Divisor for padding. Defaults to 16.
        extra (int, optional): Extra padding. Defaults to 1.
        min_size (tuple, optional): Minimum size of the image. Defaults to None.

    Returns:
        A tuple containing (I, ysub, xsub) or (I, ysub, xsub, zsub), I is padded image, -sub are ranges of pixels in the padded image corresponding to img0.
            
    """
    Ly, Lx = img0.shape[-2:]
    ypad1, ypad2, xpad1, xpad2 = get_pad_yx(Ly, Lx, div=div, extra=extra, min_size=min_size)

    if img0.ndim > 3:
        if zpad:
            Lpad = int(div * np.ceil(img0.shape[-3] / div) - img0.shape[-3])
            zpad1 = extra * div // 2 + Lpad // 2
            zpad2 = extra * div // 2 + Lpad - Lpad // 2
        else:
            zpad1, zpad2 = 0, 0
        pads = np.array([[0, 0], [zpad1, zpad2], [ypad1, ypad2], [xpad1, xpad2]])
    else:
        pads = np.array([[0, 0], [ypad1, ypad2], [xpad1, xpad2]])

    I = np.pad(img0, pads, mode="constant")

    ysub = np.arange(ypad1, ypad1 + Ly)
    xsub = np.arange(xpad1, xpad1 + Lx)
    if zpad:
        zsub = np.arange(zpad1, zpad1 + img0.shape[-3])
        return I, ysub, xsub, zsub
    else:
        return I, ysub, xsub


def random_rotate_and_resize(imgs, lbls=None, scale_range=1., bsize=256, rescale=None,
                             device=torch.device("cpu")):
    """ Augmentation by random rotation and resizing on torch device.

    Args:
        X (list of ND-arrays, float): List of image arrays of size [nchan x Ly x Lx] or [Ly x Lx].
        Y (list of ND-arrays, float, optional): List of image labels of size [nlabels x Ly x Lx] or [Ly x Lx].
            The 1st channel of Y is always nearest-neighbor interpolated (assumed to be masks or 0-1 representation).
            If Y.shape[0]==3 and not unet, then the labels are assumed to be [cell probability, Y flow, X flow].
            If unet, second channel is dist_to_bound. Defaults to None.
        scale_range (float, optional): Range of resizing of images for augmentation.
            Images are resized by (1-scale_range/2) + scale_range * np.random.rand(). Defaults to 1.0.
        bsize (tuple, int, optional): Size of transformed images to return. Defaults to 256.
        rescale (array, float, optional): How much to resize images by before performing augmentations. Defaults to None.
        
    Returns:
        A tuple containing (imgi, lbl, scale): imgi (torch.Tensor, float): Transformed images in array [nimg x nchan x xy[0] x xy[1]]; 
        lbl (torch.Tensor, float): Transformed labels in array [nimg x nchan x xy[0] x xy[1]];
        scale (array, float): Amount each image was resized by.
    """
    yx = bsize if isinstance(bsize, (list, tuple, np.ndarray)) else (bsize, bsize)
    
    scale_range = max(0, min(2, float(scale_range))) if scale_range is not None else scale_range
    nimg = len(imgs)
    scale_per_image = np.ones(nimg, np.float32)
    imgs_aug = torch.zeros((nimg, imgs[0].shape[0], yx[0], yx[1]), device=device)
    lbls_aug = torch.zeros((nimg, *lbls[0].shape[:-2], yx[0], yx[1]), device=device) if lbls is not None else None
    
    for n in range(nimg):
        # random rotate and resize and crop and flip params
        if scale_range is None:
            scale = 2 ** (4 * np.random.rand() - 2)
        else:
            scale = (1 - scale_range / 2) + scale_range * np.random.rand()
        if rescale is not None:
            scale *= 1. / rescale[n]
        scale_per_image[n] = scale
        angle = np.float32(360 * np.random.rand() - 180)
        Ly, Lx = imgs[n].shape[-2:]
        dyx = np.maximum(0, np.array([Ly * scale - yx[0], Lx * scale - yx[1]])).astype("float32")
        flip = np.random.rand() > 0.5
        translations = list(dyx * np.random.rand(2).astype("float32") * 1 - dyx * 0.5)
        matrix = F._get_inverse_affine_matrix(np.zeros(2, "float32"), angle, translations, 
                                              scale, np.zeros(2, "float32"))
        theta = torch.tensor(matrix, device=device).reshape(1, 2, 3)
        grid = F_t._gen_affine_grid(theta, w=Lx, h=Ly, ow=yx[1], oh=yx[0])

        # apply affine transform
        img = torch.from_numpy(imgs[n]).unsqueeze(0).to(device)
        img = F_t.hflip(img) if flip else img
        imga = F_t._apply_grid_transform(img, grid, "bilinear", fill=0)
        imgs_aug[n] = imga

        # apply to labels
        if lbls is not None:
            lbl = torch.from_numpy(lbls[n]).to(device)
            lbl = lbl.unsqueeze(0) if lbl.ndim==3 else lbl
            if flip:
                lbl = F_t.hflip(lbl)
                # flip X-flow if image is flipped
                lbl[:, -1] = -lbl[:, -1]
            # cellprobs are nearest neighbor interpolated, flows with bilinear
            #lbla_cp = F_t._apply_grid_transform(lbl[:, :-3], grid, "nearest", fill=0)
            lbla_flows = F_t._apply_grid_transform(lbl[:, -3:], grid, "bilinear", fill=0)
            # rotate flows 
            theta = angle * np.pi / 180 #+ np.pi
            v1 = lbla_flows[:, -1].clone()
            v2 = lbla_flows[:, -2].clone()
            lbla_flows[:, -2] = (-v1 * np.sin(-theta) + v2 * np.cos(-theta))
            lbla_flows[:, -1] = (v1 * np.cos(-theta) + v2 * np.sin(-theta))            
            
            lbls_aug[n] = lbla_flows # torch.cat((lbla_cp, lbla_flows), axis=1)
            
    return imgs_aug, lbls_aug, scale_per_image

