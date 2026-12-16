# Software dependencies and references

Reference versions and their uses are listed below. Dependencies are installed separately and retain their own licenses.

| Software | Observed version | Use | License / primary source | Formal citation |
|---|---|---|---|---|
| Python | 3.9.23 | Runtime | PSF, https://docs.python.org/3/license.html | Python Software Foundation, Python Language Reference, version 3.9, https://www.python.org/ |
| PyTorch | 2.8.0 (research build cu128) | CNN, automatic differentiation, optimizers | BSD-style; https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE | Paszke et al., PyTorch: An Imperative Style, High-Performance Deep Learning Library, NeurIPS 32, 2019, https://arxiv.org/abs/1912.01703 |
| PyTorch Geometric | 2.6.1 | TransformerConv and graph containers | MIT, https://github.com/pyg-team/pytorch_geometric/blob/2.6.1/LICENSE | Fey and Lenssen, Fast Graph Representation Learning with PyTorch Geometric, ICLR Workshop, 2019, https://arxiv.org/abs/1903.02428 |
| NumPy | 2.0.2 | Arrays, normalization, stored results | BSD-3-Clause, https://numpy.org/doc/stable/license.html | Harris et al., Array programming with NumPy, Nature 585, 357-362, 2020, https://doi.org/10.1038/s41586-020-2649-2 |
| SciPy | 1.13.1 | Spatial KD-tree and distance checks | BSD-3-Clause, https://github.com/scipy/scipy/blob/v1.13.1/LICENSE.txt | Virtanen et al., SciPy 1.0, Nature Methods 17, 261-272, 2020, https://doi.org/10.1038/s41592-019-0686-2 |
| scikit-learn | 1.6.1 | Regression metrics | BSD-3-Clause, https://github.com/scikit-learn/scikit-learn/blob/1.6.1/COPYING | Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 12, 2825-2830, 2011, https://jmlr.org/papers/v12/pedregosa11a.html |
| h5py | 3.14.0 | Read the external HDF5 dataset | BSD-3-Clause, https://github.com/h5py/h5py/blob/3.14.0/LICENSE | Collette, Python and HDF5, O'Reilly, 2013; h5py project https://www.h5py.org/ |




Architecture references: Shi et al., IJCAI 2021, DOI https://doi.org/10.24963/ijcai.2021/214 (TransformerConv/UniMP); He et al., CVPR 2016, DOI https://doi.org/10.1109/CVPR.2016.90 (residual learning).

Apache License 2.0 terms for the authors' original code are provided in LICENSE. The project copyright notice names Xinru Lin; see NOTICE.
