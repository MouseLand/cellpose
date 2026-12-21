.. _normalization:

Normalization
--------------------------

Before an image goes into the network, Cellpose rescales the intensities of each channel
so that 0.0 is the 1st percentile of the image's values and 1.0 is the 99th percentile.
Values outside that range are not clipped, so they end up a little below 0 or above 1.
The network was trained on images normalized this way, so in most cases you should leave
normalization on.

Normalization is controlled by the ``normalize`` argument of ``model.eval``.
``normalize=True`` (the default) uses the default settings, and ``normalize=False``
turns normalization off. Turn it off only if you have already scaled your images the same
way yourself. You can also pass a dictionary to change individual settings. Any key you
leave out keeps its default:

::

    from cellpose import models

    model = models.CellposeModel(gpu=True)
    masks, flows, styles = model.eval(img, normalize={"percentile": [3, 98]})

``train.train_seg`` takes the same ``normalize`` argument, and applies it to both the
training and test images. If you change the normalization settings, use the same settings
for training and for evaluation, so the model sees images scaled the same way in both. See
:doc:`train` for more.

The defaults are in ``models.normalize_default``:

::

    normalize_default = {
        "lowhigh": None,
        "percentile": None,         # None means [1, 99]
        "normalize": True,
        "norm3D": True,
        "sharpen_radius": 0,
        "smooth_radius": 0,
        "tile_norm_blocksize": 0,
        "tile_norm_smooth3D": 0,
        "invert": False,
    }

The sections below describe each setting. Normalization is run by
:func:`cellpose.transforms.normalize_img`. You can call that function yourself to see what
the network will see, as shown in `Checking the normalization`_.

Percentiles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``percentile`` sets which percentiles map to 0.0 and 1.0, as a list ``[low, high]`` with
``0 <= low < high <= 100``. The default is ``[1, 99]``.

* If a few very bright objects take up the top of the intensity range and dim cells look
  too dark, try lowering the high percentile, e.g. ``[1, 98]``.
* If the background is noisy, try raising the low percentile.

For large images (more than 224\ :sup:`3` pixels in one channel), the percentiles are
estimated from a regularly subsampled copy of the image, which keeps this step fast.

Each channel is normalized separately. A channel with an intensity range of less than 1e-6 is 
considered to have no variation and is set to all zeros. 

Fixed intensity values (``lowhigh``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Normally the values for 0.0 and 1.0 are computed separately for every image. To use the
same values for every image instead (for example when you want intensities to be comparable
across a time series or a set of acquisitions), pass them directly with ``lowhigh``:

::

    # same range for all channels
    model.eval(img, normalize={"lowhigh": [100, 4000]})

    # one [low, high] pair per channel, shape (nchan, 2)
    model.eval(img, normalize={"lowhigh": [[100, 4000], [50, 1500], [0, 1]]})

When ``lowhigh`` is set, the image is rescaled with these values only. All the other
settings except ``invert`` (percentiles, sharpening, smoothing and tile normalization) are
ignored. ``lowhigh`` is itself ignored if ``"normalize": False`` is also set, because then
no normalization is run at all.

Tile normalization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the brightness changes a lot across a field of view (e.g. uneven illumination, or one
very bright region next to a dim one), a single pair of percentiles for the whole image
can leave some regions too dark. Tile normalization computes the percentiles in
overlapping square tiles instead. It then smooths these values across neighbouring tiles
and interpolates them back to every pixel, so each region is normalized by its local
range:

::

    model.eval(img, normalize={"tile_norm_blocksize": 128})

``tile_norm_blocksize`` is the tile size in pixels, and 0 (the default) turns tile
normalization off. Make the tiles several cells wide; a tile of only one or two cells
can stretch the background too much. Values of about 100-200 pixels are a good place
to start.

Tile normalization is also useful when you apply a model to full images after training
it on small crops. Each crop was normalized on its own during training, so tile
normalization makes the full image look more like those crops. See :doc:`train` for
more.

``tile_norm_smooth3D`` is only used for z-stacks that are normalized plane by plane
(``norm3D=False`` with ``stitch_threshold > 0``, see below). It is the standard deviation,
in planes, of a Gaussian that smooths the tile normalization values across z, so the
normalization doesn't jump between neighbouring planes. It is 0 (off) by default; try 1-2
if the normalization changes too much from plane to plane. When several 2D images are run
together, it is set to 0 and a warning is logged, because the images are not planes of
one stack.

3D stacks (``norm3D``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a z-stack, ``norm3D`` decides whether the percentiles are computed over the whole
stack (``True``) or separately for each plane (``False``):

* ``do_3D=True``: the whole stack is always normalized together, i.e. ``norm3D`` is set to
  ``True``. If you passed ``norm3D=False``, it is changed to ``True`` and a warning is logged.
* ``stitch_threshold > 0`` (segment each plane in 2D, then stitch across planes): the
  stack is normalized before segmentation, using the ``norm3D`` setting you pass. Set
  ``norm3D=False`` if brightness changes a lot with depth, e.g. because of light
  scattering deep in the tissue.
* Several 2D images run without ``do_3D`` or stitching: each image is normalized on its
  own. If ``norm3D=True`` was passed, it is changed to ``False`` and a warning is logged.

If you combine ``norm3D=False`` with tile normalization and get an error saying the sample
is too sparse, the per-plane tile values have (almost) no range somewhere in the stack. In
that case use ``norm3D=True`` or turn off tile normalization (``tile_norm_blocksize=0``).

Sharpening and smoothing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These filters are applied before the percentiles are computed. They are 2D filters, applied
to each channel and, for a z-stack, to each plane separately:

* ``sharpen_radius`` subtracts a blurred copy of the image with this radius in pixels
  (a high-pass filter). This can help with images that have a strong, smooth background.
  A radius of about 1/4 to 1/8 of the cell diameter is a reasonable start.
* ``smooth_radius`` applies a Gaussian blur with this radius in pixels, which can help
  with noisy images.

Both are 0 (off) by default.

Inverting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``invert=True`` flips the normalized image (``1 - x``), so dark objects on a bright
background become bright objects on a dark background. Empty channels stay at zero. It can
only be used together with normalization: ``invert=True`` with ``"normalize": False``
raises an error. Cellpose4 is trained with inverted image augmentations, so this usually
isn't necessary.

GUI and command line
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the GUI, the percentiles are set by the normalization percentile boxes in the
segmentation settings. Sharpening, smoothing, tile normalization (``tile_norm_blocksize``,
``tile_norm_smooth3D``) and ``norm3D`` are in the image filtering section. Moving the
saturation sliders only changes how the image is displayed, not how it is normalized for
segmentation.

On the command line, use ``--norm_percentile LOW HIGH`` to set the percentiles, or
``--no_norm`` to turn normalization off:

::

    python -m cellpose --dir /path/to/images --norm_percentile 3 98 --save_tif

Checking the normalization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To see what the network sees (recommended if you are having issues with segmentation), 
run the normalization yourself and display the result.
``normalize_img`` expects a channel axis (YXC or ZYXC by default, set another position
with ``axis``) and takes the same keys as the ``normalize`` dictionary. It returns a new
float32 array and does not change ``img``:

::

    import matplotlib.pyplot as plt
    from cellpose import transforms

    # img is Ly x Lx x nchan
    img_norm = transforms.normalize_img(img, percentile=[1, 99], tile_norm_blocksize=128)
    plt.imshow(img_norm[..., 0], vmin=0, vmax=1, cmap="gray")

If the cells look very dark or washed out in this view, change the settings above until
they look clear before you adjust other segmentation settings.
