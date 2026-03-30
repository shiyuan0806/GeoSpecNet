# GeoSpecNet: Dual-Domain Geometry-Spectrum Learning for High-Fidelity Point Cloud Completion

This repository contains the PyTorch implementation of these papers:

> [**GeoSpecNet: Dual-Domain Geometry-Spectrum Learning for High-Fidelity Point Cloud Completion**]           
> [Yuan Shi](https://scholar.google.com/citations?user=-xk3kqsAAAAJ&hl=zh-CN)      

![example](5.png)

## Abstract

> High-fidelity point cloud completion serves as a foundational prerequisite for granular 3D geometric reasoning. However, extant spatial-domain architectures are inherently impeded by spectral bias---a phenomenon where neural aggregators systematically attenuate high-frequency structural nuances. To transcend this limitation, we introduce GeoSpecNet, a principled dual-domain framework engineered to execute rigorous spectral-spatial disentanglement. Our approach orchestrates a Multi-Modal Feature Fusion (MVFF) module to anchor the global topology via spatial-visual priors, synergized with a Geometry-Spectrum Encoding (GSE) module that leverages localized Graph Fourier Transform (GFT) to explicitly amplify geometric signals typically lost in spatial-only pipelines. Empirical evaluations on the PCN benchmark demonstrate that GeoSpecNet establishes a new performance frontier, attaining a state-of-the-art F1-score of 0.901 while maintaining a remarkably low inference latency of 16.38~ms. These results verify that our dual-domain synergy effectively circumvents the low-pass filtering constraints inherent in standard Transformer aggregators, thereby achieving an optimal equilibrium between reconstruction fidelity and real-time efficiency. This frequency-aware paradigm provides a mathematically grounded solution for 3D perception, offering profound implications for robust autonomous navigation and high-precision robotic manipulation.

## Pretrained Models
We provide pretrained GeoSpecNet models on PCN [here](https://pan.baidu.com/s/16zr73LtElhhVPsNJuFiI6A?pwd=k7gt).


## Get Started

### Requirement
- python >= 3.6
- PyTorch >= 1.8.0
- CUDA >= 11.1
- easydict
- opencv-python
- transform3d
- h5py
- timm
- open3d
- tensorboardX

Install PointNet++ and Density-aware Chamfer Distance.
```
cd pointnet2_ops_lib
python setup.py install

cd ../metrics/CD/chamfer3D/
python setup.py install

cd ../../EMD/
python setup.py install
```


### Dataset
Download the [PCN](https://gateway.infinitescript.com/s/ShapeNetCompletion) datasets, and specify the data path in config_pcn.py.
```
# PCN
__C.DATASETS.SHAPENET.PARTIAL_POINTS_PATH        = '/path/to/ShapeNet/%s/partial/%s/%s/%02d.pcd'
__C.DATASETS.SHAPENET.COMPLETE_POINTS_PATH       = '/path/to/ShapeNet/%s/complete/%s/%s.pcd'
```

### Evaluation
```
# Specify the checkpoint path in config_*.py
__C.CONST.WEIGHTS = "path to your checkpoint"
python eval_pcn.py  --config config_pcn.py --weights ckpt-best.pth  --save_metrics metrics.json
```






## Acknowledgement
The repository is based on [SnowflakeNet](https://github.com/AllenXiangX/SnowflakeNet), some of the code is borrowed from:
- [PytorchPointNet++](https://github.com/erikwijmans/Pointnet2_PyTorch)
- [Density-aware Chamfer Distance](https://github.com/wutong16/Density_aware_Chamfer_Distance)
- [PoinTr](https://github.com/yuxumin/PoinTr)
- [GRNet](https://github.com/hzxie/GRNet)
- [PointAttN](https://github.com/ohhhyeahhh/PointAttN)
- [PointSea](https://github.com/czvvd/SVDFormer_PointSea)
- [SimpleView](https://github.com/princeton-vl/SimpleView)


The point clouds are visualized with [Easy3D](https://github.com/LiangliangNan/Easy3D).

We thank the authors for their great work！

## License

This project is open sourced under MIT license.



