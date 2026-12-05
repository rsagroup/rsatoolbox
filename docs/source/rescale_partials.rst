.. _rescale_partials:

How to get an average RDM from a stack of partial RDMs
======================================================

Here's an example on how to combine RDMs that do not cover all conditions.
One example of this is the trials of the Multiple Arrangements / inverse MDS task.
Another is where each participant only takes part in a subset of conditions.

.. code-block:: python

    from numpy import array
    from rsatoolbox.rdm.rdms import RDMs
    from rsatoolbox.rdm.combine import from_partials, rescale
    rdms1 = RDMs(
        array([1, 2, 3]),
        pattern_descriptors={'conds': ['a', 'b', 'c']}
    )
    rdms2 = RDMs(
        array([6, 7, 8]),
        pattern_descriptors={'conds': ['b', 'c', 'd']}
    )
    ## first, all rdms should have the same number of conditions, with NaNs for missing data
    partials = from_partials([rdms1, rdms2])
    ## then we rescale/align these based on pairs in common (put them in the same space)
    rescaledPartials = rescale(partials, method='evidence')
    ## then we can take a weighted average:
    meanRDM = rescaledPartials.mean(weights='rescalingWeights')


Which weighting method?
-----------------------

The default, ``method='evidence'``, is meant for the trials of a Multiple
Arrangements task. It follows Kriegeskorte & Mur (2012): with constant
placement noise, a larger distance on screen is more reliable, so each
dissimilarity is weighted by its square. Distances smaller than ``min_distance``
are weighted as if they were that large, as items placed that close are
within the placement noise. This assumes that all RDMs share a scale. Set
``min_distance`` to match the units of the distances:

- ``0.2`` (the default) for arena diameters, as in the 2017 MATLAB
  implementation,
- ``0.4`` for distances computed from Meadows positions, which are in arena
  radii (see the Meadows documentation on the
  `Multiple Arrangement task <https://docs.meadows-research.com/tasks/multiple-arrangement/>`__).

For other partial RDMs, such as participants who each saw a subset of the
conditions, use ``method='simple'`` (equal weights) or ``method='setsize'``
(each RDM weighted by one over its number of pairs). With ``'evidence'``, an
RDM in larger units would get more weight.

How many iterations?
--------------------

``rescale`` aligns the RDMs iteratively. By default it runs until the estimate
stops changing (up to ``max_iter=1000`` iterations; it warns if it gets there
without converging).

In one situation it is better to stop early, with ``max_iter=5``. All three
of these must apply:

- a large share of pairs is never observed together, in any of the RDMs
  (say, more than half; with a quarter or less it makes no difference),
- the RDMs are noisy,
- the RDMs already share a scale, for instance the trials of a Multiple
  Arrangements task, where participants use the whole arena each time.

The RDMs are then tied together only through a few shared pairs. Because they
are noisy, they never agree exactly, and iterating amplifies these
disagreements: the scales of the individual RDMs drift apart, and the average
gets worse. A few iterations stay close to the starting point, where each RDM
keeps its original scale.

If the RDMs come at arbitrary scales, do not stop early: a few
iterations leave them misaligned, and the average is clearly worse than with
the default.

Example settings for Multiple Arrangements task data:

.. code-block:: python

    from numpy import isnan
    unobserved = isnan(partials.dissimilarities).all(axis=0).any()
    rescaledPartials = rescale(
        partials,
        # 0.4 for Meadows (positions in arena radii),
        # 0.2 for the 2017 MATLAB implementation (arena diameters)
        min_distance=0.4,
        max_iter=5 if unobserved else 1000,
    )
