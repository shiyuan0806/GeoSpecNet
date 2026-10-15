# Geometry-Spectrum Harmonic Encoding and Multi-Modal Anchoring for High-Fidelity 3D Point Cloud Completion

This repository contains the PyTorch implementation of these papers:

> [**Geometry-Spectrum Harmonic Encoding and Multi-Modal Anchoring for High-Fidelity 3D Point Cloud Completion**]           
> [Yuan Shi](https://scholar.google.com/citations?user=-xk3kqsAAAAJ&hl=zh-CN)      

![example](5.png)

## Abstract

>Learning expressive geometric representations from sparse, discrete observations requires reconciling macroscopic topological continuity with localized high-frequency surface variations. In geometric deep learning, prevailing Euclidean spatial aggregators are fundamentally constrained by an intrinsic low-pass filtering effect, which systematically contracts geometric energy and attenuates high-frequency manifold transients. Rather than relying on purely spatial heuristics, this paper establishes a principled spatial-spectral disentangled representation learning paradigm that formulates geometric recovery as a dual-domain harmonic synthesis problem, validated on the canonical inverse task of 3D point cloud completion. We instantiate this paradigm through the Multi-modal Anchored Geometry-Spectrum Network (MAGSNet). Theoretically, MAGSNet decouples geometric representations into two orthogonal subspaces: (1) an extrinsic cross-modal structural manifold that leverages omnidirectional depth projections to establish deterministic low-frequency topological bounds under severe line-of-sight ambiguity, and (2) an intrinsic localized harmonic spectrum bank that executes compact, low-rank Graph Fourier Transforms over dynamic sub-graphs to explicitly amplify attenuated high-order Laplacian eigenvalues. A frequency-adaptive variational gating mechanism is derived to arbitrate between dual-domain trajectories across continuous coordinate evolution. Extensive experiments on synthetic benchmarks (ShapeNet-55/34, PCN) and real-world LiDAR/RGB-D scans (KITTI, ScanNet, Matterport3D) demonstrate that MAGSNet establishes an optimal Pareto frontier, achieving a state-of-the-art Chamfer Distance of 5.87 and an F1-score of 0.876 on PCN with real-time latency (16.38~ms). Under extreme 75\% occlusion on ShapeNet-55, our framework reduces completion error by 26.3\%, validating superior zero-shot boundary recovery on intricate non-convex primitives. The code is available at \url{https://github.com/shiyuan0806/MAGSNet.git}.

## Pretrained Models
We provide pretrained GeoSpecNet models on PCN [here].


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



