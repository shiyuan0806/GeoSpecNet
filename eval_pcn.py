#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 PCN 数据集指标：在配置指定的 test 集上跑模型，汇总 CD / DCD / F1。
基于 core/test_pcn.py 的指标计算，支持命令行配置与批大小（参考 batch_process_pcn_test.py）。

用法示例:
  python eval_pcn_metrics.py --config config_pcn.py --weights path/to/checkpoint.pth
  python eval_pcn_metrics.py --config config_pcn.py --weights path/to/checkpoint.pth --batch_size 8
  python eval_pcn_metrics.py --config config_pcn.py --weights path/to/checkpoint.pth --taxonomy_id 02691156 --save_metrics metrics.json
"""

import os
import sys
import json
import logging
import argparse
import importlib.util
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import utils.data_loaders
import utils.helpers
from utils.average_meter import AverageMeter
from utils.loss_utils import calc_cd, calc_dcd
from models.GeoSpecNet import Model
from models.model_utils import PCViews


def _pc_norm_batch(pc):
    """与 train_pcn 一致：中心化 + 单位尺度。pc: (B, N, 3)."""
    centroid = pc.mean(dim=1)
    pc_centered = pc - centroid.unsqueeze(1)
    m = torch.sqrt((pc_centered ** 2).sum(dim=2) + 1e-12).max(dim=1)[0]
    m = m.unsqueeze(1).unsqueeze(2).clamp(min=1e-8)
    return pc_centered / m, centroid, m.squeeze(2).squeeze(1)


def eval_pcn_metrics(cfg, test_data_loader=None, model=None, batch_size=1,
                     max_samples=None, taxonomy_id=None, save_metrics_path=None):
    """
    在 PCN test 集上评估模型，计算 CD、DCD、F1，按类别与整体汇总。

    Args:
        cfg: 配置对象
        test_data_loader: 若为 None 则根据 cfg 构建
        model: 若为 None 则从 cfg.CONST.WEIGHTS 加载
        batch_size: 批大小
        max_samples: 最多评估样本数，None 表示全部
        taxonomy_id: 仅评估该类别，None 表示全部
        save_metrics_path: 结果保存路径（如 metrics.json），None 不保存

    Returns:
        dict: 含 overall 与 per_category 的 CD/DCD/F1 及样本数
    """
    torch.backends.cudnn.benchmark = True

    if test_data_loader is None:
        dataset_loader = utils.data_loaders.DATASET_LOADER_MAPPING[cfg.DATASET.TEST_DATASET](cfg)
        test_dataset = dataset_loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
        test_data_loader = torch.utils.data.DataLoader(
            dataset=test_dataset,
            batch_size=batch_size,
            num_workers=cfg.CONST.NUM_WORKERS // 2,
            collate_fn=utils.data_loaders.collate_fn,
            pin_memory=True,
            shuffle=False,
        )

    if model is None:
        model = Model(cfg)
        if torch.cuda.is_available():
            model = torch.nn.DataParallel(model).cuda()
        if not getattr(cfg.CONST, 'WEIGHTS', None):
            raise ValueError('请指定 cfg.CONST.WEIGHTS（或 --weights）')
        logging.info('Recovering from %s ...', cfg.CONST.WEIGHTS)
        checkpoint = torch.load(cfg.CONST.WEIGHTS, map_location='cpu')
        state = checkpoint.get('model', checkpoint.get('G', checkpoint))
        if state and next(iter(state.keys()), '').startswith('module.'):
            state = {k.replace('module.', '', 1): v for k, v in state.items()}
        if isinstance(model, torch.nn.DataParallel):
            model.module.load_state_dict(state, strict=False)
        else:
            model.load_state_dict(state, strict=False)
    model.eval()

    render = PCViews(TRANS=-cfg.NETWORK.view_distance, RESOLUTION=224)
    test_losses = AverageMeter(['CD', 'DCD', 'F1'])
    test_metrics = AverageMeter(['CD', 'DCD', 'F1'])
    category_metrics = dict()
    n_evaluated = 0

    iterator = enumerate(test_data_loader)
    iterator = tqdm(iterator, total=len(test_data_loader), desc='Eval PCN metrics')

    for model_idx, (taxonomy_id_batch, model_id_batch, data) in iterator:
        if max_samples is not None and n_evaluated >= max_samples:
            break
        for k, v in data.items():
            data[k] = utils.helpers.var_or_cuda(v)
        partial = data['partial_cloud']
        gt = data['gtcloud']
        B = partial.shape[0]
        if getattr(getattr(cfg, 'TRAIN', None), 'NORMALIZE_POINTCLOUD', False):
            partial_norm, centroid, m = _pc_norm_batch(partial)
            gt_norm = (gt - centroid.unsqueeze(1)) / m.unsqueeze(1).unsqueeze(2)
            partial_in = partial_norm
            gt_in = gt_norm
        else:
            partial_in = partial
            gt_in = gt

        with torch.no_grad():
            partial_depth = torch.unsqueeze(render.get_img(partial_in), 1)
            pcds_pred = model(partial_in.contiguous(), partial_depth)
        pred = pcds_pred[-1]

        for i in range(B):
            if max_samples is not None and n_evaluated >= max_samples:
                break
            tid = taxonomy_id_batch[i] if isinstance(taxonomy_id_batch[i], str) else taxonomy_id_batch[i].item() if hasattr(taxonomy_id_batch[i], 'item') else taxonomy_id_batch[i]
            if taxonomy_id is not None and str(tid) != str(taxonomy_id):
                continue
            pred_i = pred[i:i+1]
            gt_i = gt_in[i:i+1]
            cdl1, cdl2, f1 = calc_cd(pred_i, gt_i, calc_f1=True)
            dcd, _, _ = calc_dcd(pred_i, gt_i)
            cd = cdl1.mean().item() * 1e3
            dcd_val = dcd.mean().item()
            f1_val = f1.mean().item()
            _metrics = [cd, dcd_val, f1_val]
            test_losses.update(_metrics)
            test_metrics.update(_metrics)
            if tid not in category_metrics:
                category_metrics[tid] = AverageMeter(['CD', 'DCD', 'F1'])
            category_metrics[tid].update(_metrics)
            n_evaluated += 1
        iterator.set_postfix(n=n_evaluated, CD=test_metrics.avg(0), DCD=test_metrics.avg(1), F1=test_metrics.avg(2))

    # 汇总结果
    results = {
        'overall': {
            'n_samples': n_evaluated,
            'CD': test_metrics.avg(0),
            'DCD': test_metrics.avg(1),
            'F1': test_metrics.avg(2),
        },
        'per_category': {},
    }
    for tid in sorted(category_metrics.keys()):
        m = category_metrics[tid]
        results['per_category'][str(tid)] = {
            'n_samples': m.count(0),
            'CD': m.avg(0),
            'DCD': m.avg(1),
            'F1': m.avg(2),
        }

    # 打印表格（与 test_pcn 一致）
    print('\n============================ TEST RESULTS (PCN Metrics) ============================')
    print('Taxonomy', end='\t')
    print('#Sample', end='\t')
    for name in ['CD', 'DCD', 'F1']:
        print(name, end='\t')
    print()
    for tid in sorted(category_metrics.keys()):
        m = category_metrics[tid]
        print(tid, end='\t')
        print(m.count(0), end='\t')
        for v in m.avg():
            print('%.4f' % v, end='\t')
        print()
    print('Overall', end='\t\t\t')
    print(n_evaluated, end='\t')
    for v in test_metrics.avg():
        print('%.4f' % v, end='\t')
    print('\n')

    if save_metrics_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_metrics_path)) or '.', exist_ok=True)
        with open(save_metrics_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logging.info('Metrics saved to %s', save_metrics_path)

    return results


def main():
    parser = argparse.ArgumentParser(
        description='评估 PCN 数据集指标（CD / DCD / F1）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--config', type=str, default='config_pcn.py', help='配置文件路径')
    parser.add_argument('--weights', type=str, required=True, help='模型权重路径')
    parser.add_argument('--batch_size', type=int, default=1, help='批大小，默认 1')
    parser.add_argument('--max_samples', type=int, default=None, help='最多评估样本数')
    parser.add_argument('--taxonomy_id', type=str, default=None, help='仅评估该类别 ID')
    parser.add_argument('--save_metrics', type=str, default=None, help='将结果保存为 JSON 文件')
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location('config', args.config)
    cfg_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg_module)
    cfg = cfg_module.cfg
    cfg.CONST.WEIGHTS = args.weights

    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    eval_pcn_metrics(
        cfg,
        test_data_loader=None,
        model=None,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        taxonomy_id=args.taxonomy_id,
        save_metrics_path=args.save_metrics,
    )


if __name__ == '__main__':
    main()
