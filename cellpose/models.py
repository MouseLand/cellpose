"""
Copyright © 2025 Howard Hughes Medical Institute, Authored by Carsen Stringer, Michael Rariden and Marius Pachitariu.
"""

import os, time
from pathlib import Path
import numpy as np
from tqdm import trange
import torch
from scipy.ndimage import gaussian_filter
import gc
import cv2

import logging

models_logger = logging.getLogger(__name__)

from . import transforms, dynamics, utils, plot
from .vit import CPSAM
try:
    from .vit import CPDINO
except:
    models_logger.warning("Could not import CPDINO, run `pip install git+https://github.com/facebookresearch/dinov3` to use CPDINO model")
from .core import assign_device, run_net, run_3D

_MODEL_URL = "https://huggingface.co/mouseland/cellpose-sam/resolve/main/"
_MODEL_DIR_ENV = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH")
_MODEL_DIR_DEFAULT = Path.home().joinpath(".cellpose", "models")
MODEL_DIR = Path(_MODEL_DIR_ENV) if _MODEL_DIR_ENV else _MODEL_DIR_DEFAULT

MODEL_NAMES = ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]

MODEL_LIST_PATH = os.fspath(MODEL_DIR.joinpath("gui_models.txt"))

normalize_default = {
    "lowhigh": None,
    "percentile": None,
    "normalize": True,
    "norm3D": True,
    "sharpen_radius": 0,
    "smooth_radius": 0,
    "tile_norm_blocksize": 0,
    "tile_norm_smooth3D": 0,
    "invert": False # TODO remove invert 
}


def cache_model_path(backbone):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cached_file = os.fspath(MODEL_DIR.joinpath(backbone))
    if not os.path.exists(cached_file):
        models_logger.info('Downloading: "{}" to {}\n'.format(_MODEL_URL + backbone, cached_file))
        utils.download_url_to_file(_MODEL_URL + backbone, cached_file, progress=True)
    return cached_file


def get_user_models():
    model_strings = []
    if os.path.exists(MODEL_LIST_PATH):
        with open(MODEL_LIST_PATH, "r") as textfile:
            lines = [line.rstrip() for line in textfile]
            if len(lines) > 0:
                model_strings.extend(lines)
    return model_strings

def get_backbone(pretrained_model):
    dict = torch.load(pretrained_model, map_location=torch.device("cpu"), mmap=True)
    if "encoder.cls_token" in dict:
        backbone = "dino" 
        feat_dim = dict["encoder.patch_embed.proj.weight"].shape[0]
        if feat_dim == 1024:
            backbone += "_vitl"
        elif feat_dim == 768:
            backbone += "_vitb"
        else:
            raise ValueError("unknown model")
    else:
        backbone = "sam_vitl"
    return backbone

class CellposeModel():
    """
    Class representing a Cellpose model.

    Attributes:
        diam_mean (float): Mean "diameter" value for the model.
        builtin (bool): Whether the model is a built-in model or not.
        device (torch device): Device used for model running / training.
        nclasses (int): Number of classes in the model.
        nbase (list): List of base values for the model.
        net (CPnet): Cellpose network.
        pretrained_model (str): Name of pretrained model ("cpdino", "cpsam_v2", etc) or path to pretrained cellpose model. Default is "cpsam_v2".
        backbone (str): Type of network ("default" is the standard res-unet, "transformer" for the segformer).

    Methods:
        __init__(self, gpu=False, pretrained_model=False, model_type=None, diam_mean=30., device=None):
            Initialize the CellposeModel.
        
        eval(self, x, batch_size=8, resample=True, channels=None, channel_axis=None, z_axis=None, normalize=True, invert=False, rescale=None, diameter=None, flow_threshold=0.4, cellprob_threshold=0.0, do_3D=False, anisotropy=None, stitch_threshold=0.0, min_size=15, niter=None, augment=False, tile_overlap=0.1, bsize=256, interp=True, compute_masks=True, progress=None):
            Segment list of images x, or 4D array - Z x C x Y x X.

    """

    def __init__(self, gpu=False, pretrained_model="cpsam_v2", model_type=None,
                 diam_mean=None, device=None, nchan=None, use_bfloat16=True):
        """
        Initialize the CellposeModel.

        Parameters:
            gpu (bool, optional): Whether or not to save model to GPU, will check if GPU available.
            pretrained_model (str): Name of pretrained model ("cpdino", "cpsam_v2", etc) or path to pretrained cellpose model. Default is "cpsam_v2".
            model_type (str, optional): Any model that is available in the GUI, use name in GUI e.g. "livecell" (can be user-trained or model zoo).
            diam_mean (float, optional): Deprecated in v4.0.1+, not used.
            device (torch device, optional): Device used for model running / training (torch.device("cuda") or torch.device("cpu")), overrides gpu input, recommended if you want to use a specific GPU (e.g. torch.device("cuda:1")).
            use_bfloat16 (bool, optional): Use 16bit float precision instead of 32bit for model weights. Default to 16bit (True).
        """
        if diam_mean is not None:
            models_logger.warning(
                "diam_mean argument are not used in v4.0.1+. Ignoring this argument..."
            )
        if model_type is not None:
            models_logger.warning(
                "model_type argument is not used in v4.0.1+. Ignoring this argument..."
            )
        if nchan is not None:
            models_logger.warning("nchan argument is deprecated in v4.0.1+. Ignoring this argument")

        ### assign model device
        self.device = assign_device(gpu=gpu)[0] if device is None else device
        if torch.cuda.is_available():
            device_gpu = self.device.type == "cuda"
        elif torch.backends.mps.is_available():
            device_gpu = self.device.type == "mps"
        else:
            device_gpu = False
        self.gpu = device_gpu

        if pretrained_model is None or pretrained_model is False:
            raise ValueError("Must specify a pretrained model, training from scratch is not implemented")
        
        if not os.path.exists(pretrained_model):
            # check if pretrained model is in the models directory
            model_strings = get_user_models()
            all_models = MODEL_NAMES.copy()
            all_models.extend(model_strings)
            if pretrained_model in all_models:
                pretrained_model = cache_model_path(pretrained_model)
            else:
                models_logger.warning(
                    f"pretrained model {pretrained_model} not found, using default model"
                )
                pretrained_model = cache_model_path("cpsam_v2")

        self.pretrained_model = pretrained_model
        dtype = torch.bfloat16 if use_bfloat16 else torch.float32 

        ### create neural network
        backbone = get_backbone(self.pretrained_model)
        self.backbone = backbone
        self.net = (CPSAM(dtype=dtype).to(self.device) if backbone == "sam_vitl" else 
                        CPDINO(model_name=backbone[-4:], dtype=dtype).to(self.device))

        models_logger.info(f">>>> loading model {self.pretrained_model}")
        self.net.load_model(self.pretrained_model, device=self.device)
        
        
    def eval(self, x, batch_size=8, resample=True, channels=None, channel_axis=None,
             z_axis=None, normalize=True, rescale=None, diameter=None,
             flow_threshold=0.4, cellprob_threshold=0.0, do_3D=False, anisotropy=None,
             flow3D_smooth=0, stitch_threshold=0.0, min_size=15, max_size_fraction=0.4, 
             niter=None, augment=False, tile_overlap=0.1, bsize=None, 
             compute_masks=True, progress=None):
        """ segment list of images x, or 4D array - Z x 3 x Y x X

        Args:
            x (list, np.ndarry): can be list of 2D/3D/4D images, or array of 2D/3D/4D images. Images must have 3 channels.
            batch_size (int, optional): number of 256x256 patches to run simultaneously on the GPU
                (can make smaller or bigger depending on GPU memory usage). Defaults to 64.
            resample (bool, optional): run dynamics at original image size (will be slower but create more accurate boundaries). 
            channel_axis (int, optional): channel axis in element of list x, or of np.ndarray x. 
                if None, channels dimension is attempted to be automatically determined. Defaults to None.
            z_axis  (int, optional): z axis in element of list x, or of np.ndarray x. 
                if None, z dimension is attempted to be automatically determined. Defaults to None.
            normalize (bool, optional): if True, normalize data so 0.0=1st percentile and 1.0=99th percentile of image intensities in each channel; 
                can also pass dictionary of parameters (all keys are optional, default values shown): 
                    - "lowhigh"=None : pass in intensity values for 0.0 and 1.0 as list [low, high], or one pair per channel with shape (nchan, 2) (if not None, all other parameters except "normalize" and "invert" are ignored; ignored if "normalize"=False)
                    - "normalize"=True : run normalization (if False, all following parameters are ignored)
                    - "percentile"=None : percentiles to use for 0.0 and 1.0 as list [perc_low, perc_high]; None uses [1, 99]
                    - "sharpen_radius"=0 : sharpen image with high pass filter of this radius in pixels, recommended to be 1/4-1/8 diameter of cells in pixels (0 = off)
                    - "smooth_radius"=0 : smooth image with gaussian filter of this radius in pixels (0 = off)
                    - "tile_norm_blocksize"=0 : compute normalization in tiles across image to brighten dark areas, to turn on set to tile size in pixels (e.g. 100) (0 = off)
                    - "tile_norm_smooth3D"=0 : with tile normalization and "norm3D"=False in stitching mode, stddev in planes of gaussian smoothing of normalization values across z, e.g. 1-2 (0 = off)
                    - "norm3D"=True : compute normalization across entire z-stack rather than plane-by-plane in stitching mode; always True if do_3D, and set to False when running multiple 2D images
                    - "invert"=False : invert image after normalization (1 - x), for dark cells on a bright background
                Defaults to True.
            rescale (float, optional): resize factor for each image, if None, set to 1.0;
                (only used if diameter is None). Defaults to None.
            diameter (float or list of float, optional): diameters are used to rescale the image to 30 pix cell diameter.
            flow_threshold (float, optional): flow error threshold (all cells with errors below threshold are kept) (not used for 3D). Defaults to 0.4.
            cellprob_threshold (float, optional): all pixels with value above threshold kept for masks, decrease to find more and larger masks. Defaults to 0.0.
            do_3D (bool, optional): set to True to run 3D segmentation on 3D/4D image input. Defaults to False.
            flow3D_smooth (int or float or list of (int or float), optional): if do_3D and flow3D_smooth>0, smooth flows with gaussian filter of this stddev. If you are seeing increased fragmentation along the Z axis, or ring-artifacts, you can specify increased smoothing in the z-axis by providing a list, e.g. `flow3D_smooth = [2, 1, 1]`. List smooths the ZYX axes independently and must be length 3. Defaults to 0.
            anisotropy (float, optional): for 3D segmentation, optional rescaling factor (e.g. set to 2.0 if Z is sampled half as dense as X or Y). Defaults to None.
            stitch_threshold (float, optional): if stitch_threshold>0.0 and not do_3D, masks are stitched in 3D to return volume segmentation. Defaults to 0.0.
            min_size (int, optional): all ROIs below this size, in pixels, will be discarded. Defaults to 15.
            max_size_fraction (float, optional): max_size_fraction (float, optional): Masks larger than max_size_fraction of
                total image size are removed. Default is 0.4.
            niter (int, optional): number of iterations for dynamics computation. if None, it is set proportional to the diameter. Defaults to None.
            augment (bool, optional): tiles image with overlapping tiles and flips overlapped regions to augment. Defaults to False.
            tile_overlap (float, optional): fraction of overlap of tiles when computing flows. Defaults to 0.1.
            bsize (int, optional): block size for tiles, will use for cpdino is 384 (can be increased or decreased), and 256 for cpsam (cannot be changed). Defaults to None.
            interp (bool, optional): interpolate during 2D dynamics (not available in 3D) . Defaults to True.
            compute_masks (bool, optional): Whether or not to compute dynamics and return masks. Returns empty array if False. Defaults to True.
            progress (QProgressBar, optional): pyqt progress bar. Defaults to None.

        Returns:
            A tuple containing (masks, flows, styles): 
            masks (list of 2D arrays or single 3D array): Labelled image, where 0=no masks; 1,2,...=mask labels;
            flows (list of lists 2D arrays or list of 3D arrays): 
                flows[k][0] = XY flow in HSV 0-255; 
                flows[k][1] = XY flows at each pixel; 
                flows[k][2] = cell probability (if > cellprob_threshold, pixel used for dynamics); 
                flows[k][3] = final pixel locations after Euler integration; 
            styles (list of 1D arrays of length 256 or single 1D array): Style vector containing only zeros. Retained for compaibility with CP3. 
            
        """
        if channels is not None:
            models_logger.warning("channels argument is deprecated in v4.0.1+, Cellpose4 takes inputs with arbitrary channel orders. If the image has multiple channels, use channel_axis to specify the axis. Ignoring channels argument...")

        if bsize is not None and self.backbone == "sam_vitl" and bsize != 256:
            raise ValueError("bsize != 256 is not supported for cpsam, please set bsize to 256")

        # check if list of images
        if isinstance(x, list) or x.squeeze().ndim == 5:
            self.timing, masks, flows, styles = [], [], [], []
            tqdm_out = utils.TqdmToLogger(models_logger, level=logging.INFO)
            nimg = len(x)
            iterator = trange(nimg, file=tqdm_out,
                              mininterval=30) if nimg > 1 else range(nimg)
            diameter = diameter if isinstance(diameter, (list, np.ndarray)) else [diameter]*nimg
            for i in iterator:
                tic = time.time()
                out = self.eval(x[i], batch_size=batch_size, resample=resample,
                                channel_axis=channel_axis, z_axis=z_axis, 
                                normalize=normalize, diameter=diameter[i], 
                                flow_threshold=flow_threshold, 
                                cellprob_threshold=cellprob_threshold, 
                                do_3D=do_3D, anisotropy=anisotropy,
                                flow3D_smooth=flow3D_smooth, 
                                stitch_threshold=stitch_threshold, min_size=min_size, 
                                max_size_fraction=max_size_fraction, niter=niter, 
                                augment=augment, tile_overlap=tile_overlap, bsize=bsize, 
                                compute_masks=compute_masks, progress=progress)
                self.timing.append(time.time() - tic)
                masks.append(out[0])
                flows.append(out[1])
                styles.append(out[2])
            return masks, flows, styles

        ############# eval code ############
        # reshape image
        x = transforms.convert_image(x, channel_axis=channel_axis, z_axis=z_axis, 
                                     do_3D=(do_3D or stitch_threshold > 0))
        
        # Add batch dimension if not present
        if x.ndim < 4:
            x = x[np.newaxis, ...]
        nimg = x.shape[0]
        
        rescale = 1.0
        if diameter is not None and diameter > 0:
            rescale = 30. / diameter

        # normalize image
        if not isinstance(normalize, (bool, dict)):
            raise ValueError("normalize parameter must be a bool or a dict")
        normalize_params = {**normalize_default, **(normalize if isinstance(normalize, dict) else {"normalize": normalize})}
            
        # pre-normalize if 3D stack for stitching or do_3D
        do_normalization = True if normalize_params["normalize"] else False
        if nimg > 1 and do_normalization and (stitch_threshold or do_3D):
            if do_3D and not normalize_params["norm3D"]:
                models_logger.warning(
                    "do_3D is True but normalize_params['norm3D'] is False, setting norm3D to True"
                )
                normalize_params["norm3D"] = True
            x = transforms.normalize_img(x, **normalize_params)
            do_normalization = False # do not normalize again
        else:
            if normalize_params["norm3D"] and nimg > 1 and do_normalization:
                models_logger.warning(
                    "normalize_params['norm3D'] is True but do_3D is False and stitch_threshold=0, so setting to False"
                )
                normalize_params["norm3D"] = False
            if (normalize_params["tile_norm_smooth3D"] > 0 and normalize_params["tile_norm_blocksize"] > 0
                    and nimg > 1 and do_normalization):
                models_logger.warning(
                    "normalize_params['tile_norm_smooth3D'] > 0 but do_3D is False and stitch_threshold=0, so images are not a z-stack; setting tile_norm_smooth3D to 0"
                )
                normalize_params["tile_norm_smooth3D"] = 0
        if do_normalization:
            models_logger.info(f"normalize_params: {normalize_params}")
            x = transforms.normalize_img(x, **normalize_params)

        dP, cellprob, styles = self._run_net(x, resample=resample, rescale=rescale,
                                             augment=augment, batch_size=batch_size, 
                                             tile_overlap=tile_overlap, bsize=bsize,
                                             do_3D=do_3D, anisotropy=anisotropy)

        if do_3D and flow3D_smooth:
            if isinstance(flow3D_smooth, (int, float)):
                flow3D_smooth = [flow3D_smooth]*3 
            if isinstance(flow3D_smooth, list) and len(flow3D_smooth) == 1:
                flow3D_smooth = flow3D_smooth*3
            if len(flow3D_smooth) == 3 and any(v > 0 for v in flow3D_smooth):
                models_logger.info(f"smoothing flows with ZYX sigma={flow3D_smooth}")
                dP = gaussian_filter(dP, [0, *flow3D_smooth])
            else: 
                models_logger.warning(f"Could not do flow smoothing with {flow3D_smooth} either because its len was not 3 or no items were > 0, skipping flow3D_smoothing")
            torch.cuda.empty_cache()
            gc.collect()

        if compute_masks:
            # use user niter if specified, otherwise if resample, then scale niter (200) with diameter
            niter_scale = 1 if rescale is None or not resample else rescale
            niter = int(200/niter_scale) if niter is None or niter == 0 else niter
            masks = self._compute_masks(x.shape, dP, cellprob, 
                                        flow_threshold=flow_threshold,
                                        cellprob_threshold=cellprob_threshold, 
                                        min_size=min_size,
                                        max_size_fraction=max_size_fraction, 
                                        niter=niter, stitch_threshold=stitch_threshold, 
                                        do_3D=do_3D)
        else:
            masks = np.zeros(0) #pass back zeros if not compute_masks
        
        masks, dP, cellprob = masks.squeeze(), dP.squeeze(), cellprob.squeeze()

        return masks, [plot.dx_to_circ(dP), dP, cellprob], styles #plot.dx_to_circ(dP)
    

    def _run_net(self, x, rescale=1.0, resample=True, augment=False, batch_size=8,
                 tile_overlap=0.1, bsize=None, anisotropy=1.0, do_3D=False):
        """ run network on image x """
        tic = time.time()
        shape = x.shape
        nimg = shape[0]

        if bsize is None:
            bsize = 256 if self.backbone == "sam_vitl" else 384

        if do_3D:
            Lz, Ly, Lx = shape[:-1]
            if rescale != 1.0 or (anisotropy is not None and anisotropy != 1.0):
                models_logger.info(f"resizing 3D image with anisotropy={anisotropy}")
                anisotropy = 1.0 if anisotropy is None else anisotropy
                new_shape = (int(Lz*anisotropy*rescale), int(Ly*rescale), int(Lx*rescale))
                x = transforms.resize_image_3d(x, new_shape, no_channels=False)
                
            yf, styles = run_3D(self.net, x, batch_size=batch_size, augment=augment,  
                                tile_overlap=tile_overlap, bsize=bsize)
            
            if resample:
                if rescale != 1.0 or Lz != yf.shape[0]:
                    models_logger.info("resizing 3D flows and cellprob to original image size")
                    yf = transforms.resize_image_3d(yf, shape[:-1], no_channels=False)

            cellprob = yf[..., -1]
            dP = yf[..., :-1].transpose((3, 0, 1, 2))
        else:
            yf, styles = run_net(self.net, x, bsize=bsize, augment=augment,
                                 batch_size=batch_size, tile_overlap=tile_overlap, 
                                 rsz=rescale if rescale !=1.0 else None)
            if resample:
                if rescale != 1.0:
                    yf = transforms.resize_image(yf, shape[1], shape[2])
            cellprob = yf[..., -1]
            dP = yf[..., -3:-1].transpose((3, 0, 1, 2))
        
        styles = styles.squeeze()

        net_time = time.time() - tic
        if nimg > 1:
            models_logger.info("network run in %2.2fs" % (net_time))

        return dP, cellprob, styles
    
    def _compute_masks(self, shape, dP, cellprob, flow_threshold=0.4, cellprob_threshold=0.0,
                       min_size=15, max_size_fraction=0.4, niter=None,
                       do_3D=False, stitch_threshold=0.0):
        """ compute masks from flows and cell probability """
        if self.device.type == "mps" and do_3D:
            models_logger.warning("MPS does not support 3D post-processing, using CPU")
            device = torch.device("cpu")
        else:
            device = self.device
            
        Lz, Ly, Lx = shape[:3]
        tic = time.time()
        if do_3D:
            masks = dynamics.resize_and_compute_masks(
                dP, cellprob, niter=niter, cellprob_threshold=cellprob_threshold,
                flow_threshold=flow_threshold, do_3D=do_3D,
                min_size=min_size, max_size_fraction=max_size_fraction, 
                resize=shape[:3] if (np.array(dP.shape[-3:])!=np.array(shape[:3])).sum() 
                        else None,
                device=device)
        else:
            nimg = shape[0]
            Ly0, Lx0 = cellprob[0].shape 
            resize = None if Ly0==Ly and Lx0==Lx else [Ly, Lx]
            tqdm_out = utils.TqdmToLogger(models_logger, level=logging.INFO)
            iterator = trange(nimg, file=tqdm_out,
                            mininterval=30) if nimg > 1 else range(nimg)
            for i in iterator:
                # turn off min_size for 3D stitching
                min_size0 = min_size if stitch_threshold == 0 or nimg == 1 else -1
                outputs = dynamics.resize_and_compute_masks(
                    dP[:, i], cellprob[i],
                    niter=niter, cellprob_threshold=cellprob_threshold,
                    flow_threshold=flow_threshold, resize=resize,
                    min_size=min_size0, max_size_fraction=max_size_fraction,
                    device=device)
                if i==0 and nimg > 1:
                    masks = np.zeros((nimg, shape[1], shape[2]), outputs.dtype)
                if nimg > 1:
                    masks[i] = outputs
                else:
                    masks = outputs

            if stitch_threshold > 0 and nimg > 1:
                models_logger.info(
                    f"stitching {nimg} planes using stitch_threshold={stitch_threshold:0.3f} to make 3D masks"
                )
                masks = utils.stitch3D(masks, stitch_threshold=stitch_threshold)
                masks = utils.fill_holes_and_remove_small_masks(
                    masks, min_size=min_size)
            elif nimg > 1:
                models_logger.warning(
                    "3D stack used, but stitch_threshold=0 and do_3D=False, so masks are made per plane only"
                )

        flow_time = time.time() - tic
        if shape[0] > 1:
            models_logger.info("masks created in %2.2fs" % (flow_time))
        
        return masks
