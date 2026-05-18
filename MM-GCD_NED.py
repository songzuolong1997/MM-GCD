# train_mm_gcd.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import argparse
import copy
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
import logging
import os

from util.general_utils import AverageMeter, init_experiment
from util.cluster_and_log_utils import log_accs_from_preds

# 导入你自己的模块
from dataset.NED import get_multimodal_datasets
from models.model import compute_cross_modal_loss, CLIPBackbone, DINOHead, SupConLoss, DistillLoss, info_nce_logits, CLIPBackboneMLB, MemoryBank

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 确保文件夹存在
os.makedirs('./outputs', exist_ok=True)

# 配置：同时输出到控制台和文件
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler("./outputs/our_modify.log"), # 保存到这里
        logging.StreamHandler() # 同时打印到屏幕
    ]
)

def get_params_groups(model, lr, weight_decay):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # 不对 bias 和 一维参数（如 LayerNorm 的 weight/bias）进行正则化
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [
        {'params': regularized, 'weight_decay': weight_decay, 'lr': lr},
        {'params': not_regularized, 'weight_decay': 0., 'lr': lr}
    ]

def compute_uncertainty_weights(targets, scale=1.0):
    """
    计算基于熵的不确定性权重。
    targets: [Batch, Num_Classes] - 邻居的 Soft Labels (概率分布)
    scale: 控制衰减力度的超参数，建议 1.0 - 5.0
    """
    epsilon = 1e-6
    # 1. 计算熵: H(p) = - sum(p * log(p))
    # targets 已经是概率分布 (Softmax output or Average of Softmax)
    entropy = -torch.sum(targets * torch.log(targets + epsilon), dim=1)
    
    # 2. 归一化熵 (可选，使不同类别数的任务具有可比性)
    # max_entropy = math.log(targets.size(1))
    # normalized_entropy = entropy / max_entropy
    
    # 3. 计算权重: 熵越大(越混乱)，权重越小
    # 使用指数衰减
    weights = torch.exp(-scale * entropy)
    
    return weights

def compute_entropy_loss(logits):
    """
    计算熵的负值。我们希望最大化熵，即最小化 ( - Entropy )。
    Entropy = - sum(p * log(p))
    Loss = - Entropy = sum(p * log(p))
    """
    probs = F.softmax(logits, dim=1)
    # 加上 1e-6 防止 log(0)
    entropy = -torch.sum(probs * torch.log(probs + 1e-6), dim=1).mean()
    return -entropy  # 返回负熵，用于最小化

# -------------------------------------------------
# 1. Train function
# -------------------------------------------------
def train(backbone, teacher_backbone, projector, teacher_projector, fusion_head, teacher_fusion, projector_txt, teacher_projector_txt, train_loader, test_loader,memory_bank, args):

    # 组合模型以方便批量操作
    students = [backbone, projector, fusion_head, projector_txt]
    teachers = [teacher_backbone, teacher_projector, teacher_fusion, teacher_projector_txt]

    # --- 在 train 函数中使用 ---
    # 为 backbone 设置较小的学习率，为 heads 设置标准学习率
    param_groups = get_params_groups(backbone, lr= 1e-5, weight_decay=args.weight_decay)
    param_groups.extend(get_params_groups(projector, lr=args.lr, weight_decay=args.weight_decay))
    param_groups.extend(get_params_groups(fusion_head, lr=args.lr, weight_decay=args.weight_decay))
    param_groups.extend(get_params_groups(projector_txt, lr=args.lr, weight_decay=args.weight_decay))

    optimizer = torch.optim.AdamW(param_groups, eps=1e-8)

    # FP16支持
    fp16_scaler = None
    if args.fp16:
        fp16_scaler = torch.cuda.amp.GradScaler()

    # Cosine Annealing LR调度
    exp_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
    )

    # 损失函数
    cluster_criterion = DistillLoss(
        warmup_teacher_temp_epochs=10,
        nepochs=args.epochs,
        student_temp=0.07,
        teacher_temp=0.04
    )

    supcon_criterion = SupConLoss()
    ce_loss = nn.CrossEntropyLoss()

    # loss_record = AverageMeter()
    for epoch in range(args.epochs):
        total_loss = 0.0
        loss_record = AverageMeter()
        [s.train() for s in students] # 确保开启 Train 模式

        # images 是一个 list: [image_view1, image_view2]
        for batch_idx, (images, texts, class_labels, uq_idx, mask_lab, llm_text) in enumerate(train_loader):
            # 1. 数据准备
            # images[0] shape: [B, 3, 224, 224], images[1] shape: [B, 3, 224, 224]
            images = torch.cat(images, dim=0).to(device)  # 拼接两个视图，变成 [2B, 3, 224, 224]
            class_labels = class_labels.to(device)
            mask_lab = mask_lab.to(device).bool() # mask_lab 为 True 表示是有标签样本

            with torch.cuda.amp.autocast(fp16_scaler is not None):
                # --- 2. Student 前向传播 ---
                s_img_f, s_txt_f, s_fusion_f, ortho_loss_val = backbone(texts + llm_text, images)
                s_proj, s_logits = projector(s_img_f)
                s_txt_proj, s_txt_logits = projector_txt(s_txt_f)
                f_proj, f_logits = fusion_head(s_fusion_f)

                # --- 3. Teacher 前向传播 (No Grad) ---
                with torch.no_grad():
                    t_img_f, t_txt_f, t_fusion_f,_ = teacher_backbone(texts + llm_text, images)
                    _, t_logits = teacher_projector(t_img_f)
                    _, t_txt_logits = teacher_projector_txt(t_txt_f) # Text Teacher Output
                    _, t_fusion_logits = teacher_fusion(t_fusion_f)
                # ================= 检索增强逻辑 =================
                loss_consensus = torch.tensor(0.0).to(device)

                if epoch >= args.warmup_epochs:
                    # 1. 检索
                    b_size = uq_idx.shape[0]
                    feat_v1, feat_v2 = s_fusion_f.chunk(2)
                    logits_v1, logits_v2 = f_logits.chunk(2)

                    neighbor_indices = memory_bank.retrieve_neighbors(feat_v1.detach(), top_k=5)
                    # 2. 获取 Target
                    neighbor_targets = memory_bank.get_neighbor_soft_labels(neighbor_indices)

                    uncertainty_weights = compute_uncertainty_weights(neighbor_targets, scale=2.0)
                    
                    def weighted_kl_loss(student_logits, teacher_probs, weights):
                        log_student = F.log_softmax(student_logits / 0.1, dim=1)
                        # KL = T * (log(T) - log(S))，这里只优化 -T * log(S) 即可 (交叉熵形式)
                        # 或者完整 KL: F.kl_div(..., reduction='none').sum(dim=1)
                        kl_per_sample = F.kl_div(log_student, teacher_probs, reduction='none').sum(dim=1)
                        return (kl_per_sample * weights).mean()
                    
                    loss_con_v1 = weighted_kl_loss(logits_v1, neighbor_targets, uncertainty_weights)
                    loss_con_v2 = weighted_kl_loss(logits_v2, neighbor_targets, uncertainty_weights)
                    
                    loss_consensus = (loss_con_v1 + loss_con_v2) / 2

                    # 权重建议：随着训练进行，可以逐渐增大，或者固定
                    w_con = 0.5
                else:
                    w_con = 0.0 # Warmup 期间权重为 0

                # ================= 计算 Loss =================
                # -------------------------------------------------
                # 跨模态对比损失 (Cross-Modal Alignment)
                # -------------------------------------------------
                # 跨模态对齐 (取第一个视图即可)
                loss_cm = compute_cross_modal_loss(s_img_f, s_txt_f)

                # A. 聚类与蒸馏
                # L_cls_u = loss_cluster
                # clustering, unsupervised distillation

                loss_cluster_fusion = cluster_criterion(f_logits, t_fusion_logits, epoch)

                # ME-Max 正则化 (防止空聚类)
                # avg_probs = (s_logits / 0.1).softmax(dim=1).mean(dim=0)
                eps = 1e-6
                # # 最小化此项即等于最大化平均预测熵
                # loss_memax = torch.sum(avg_probs * torch.log(avg_probs + eps)) + math.log(float(len(avg_probs)))

                avg_probs_fus = (f_logits / 0.1).softmax(dim=1).mean(dim=0)
                # 最小化此项即等于最大化平均预测熵
                loss_memax_fus = torch.sum(avg_probs_fus * torch.log(avg_probs_fus + eps)) + math.log(float(len(avg_probs_fus)))

                # B. 对比学习损失 (InfoNCE / SimCLR)
                # L_rep_u = loss_contrast
                l_nce_fus, targets_nce = info_nce_logits(f_proj)
                loss_contrast_fusion = ce_loss(l_nce_fus, targets_nce)

                # C. 有监督分类损失 (仅用于 Labelled Data)
                # L_cls_s = loss_cls
                labels_lab = class_labels[mask_lab]
                
                if mask_lab.any():
                    # 提取有标签部分的 logits (View 1)

                    # 计算融合分支的监督损失 (类似处理)
                    sup_fusion_logits = torch.cat([f[mask_lab] for f in (f_logits / 0.1).chunk(2)], dim=0)
                    sup_fusion_labels = torch.cat([labels_lab for _ in range(2)], dim=0)
                    loss_cls_fusion = ce_loss(sup_fusion_logits, sup_fusion_labels)
                else:
                    loss_cls_fusion = torch.tensor(0.0).cuda()
                    print("No labelled data in this batch for supervised classification loss.")

                # D. 有监督对比损失 (SupCon, 仅用于 Labelled Data)
                #  L_rep_s = loss_supcon
                if mask_lab.any():
                    # 构造 [Batch_Lab, 2, Dim] 的特征
                    features_fusion_lab = torch.stack([p[mask_lab] for p in f_proj.chunk(2)], dim=1)
                    features_fusion_lab = torch.nn.functional.normalize(features_fusion_lab, dim=-1)
                    loss_supcon_fusion = supcon_criterion(features_fusion_lab, labels=labels_lab)
                else:
                    loss_supcon_fusion = torch.tensor(0.0).cuda()
                    print("No labelled data in this batch for supervised contrastive loss.")

                # 动态调整 ME-Max 权重
                memax_weight =1.0

                # 总 Loss 加权
                Loss_fusion = args.sup_weight * (loss_contrast_fusion + loss_cluster_fusion) + (1 - args.sup_weight)  * (loss_supcon_fusion + loss_cls_fusion) + (loss_memax_fus) * memax_weight

                # 加上 Ortho Loss (MLB 里的)
                Loss_ortho = ortho_loss_val.mean() # 确保是标量

                loss = Loss_fusion + 0.5* Loss_ortho + 0.01*loss_consensus

            loss_record.update(loss.item(), class_labels.size(0))
            # 4. 反向传播与优化
            optimizer.zero_grad()
            if fp16_scaler is None:
                loss.backward()
                optimizer.step()
            else:
                fp16_scaler.scale(loss).backward()
                fp16_scaler.step(optimizer)
                fp16_scaler.update()

            with torch.no_grad():
                for s, t in zip(students, teachers):
                    for p_s, p_t in zip(s.parameters(), t.parameters()):
                        p_t.data.mul_(args.momentum).add_((1 - args.momentum) * p_s.detach().data)

            total_loss += loss.item()

        args.logger.info(f"Epoch {epoch} finished. Avg Loss: {loss_record.avg:.4f}")

        if epoch % 5 == 0:
            # print(f"Testing dataset in the test data...")
            args.logger.info(f"Testing dataset in the test data...")
            all_acc, old_acc, new_acc = test(backbone, projector, fusion_head, test_loader, epoch=epoch, save_name='Test ACC Unlabelled', args=args)
            args.logger.info('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))

        # Step schedule
        exp_lr_scheduler.step()

        # E. 更新 Memory Bank (在 step 之后或之前均可，通常在 step 后)
        with torch.no_grad():
            # 使用当前 Batch 的特征和预测更新 Bank
            # 这里的特征可以取两个视图的平均，或者 Teacher 的输出（更稳定）
            # 假设使用 Teacher 的特征 t_fusion_f (需将其拆分并取平均)
            t_feat_v1, t_feat_v2 = t_fusion_f.chunk(2)
            avg_feat = (t_feat_v1 + t_feat_v2) / 2
            
            t_logits_v1, t_logits_v2 = t_fusion_logits.chunk(2)
            avg_logits = (t_logits_v1 + t_logits_v2) / 2
            
            memory_bank.update(uq_idx, avg_feat, avg_logits)


def test(backbone, projector, fusion_head, test_loader, epoch, save_name, args):
    backbone.eval()
    projector.eval()
    fusion_head.eval()

    preds, targets = [], []
    mask = np.array([], dtype=bool)
    
    print(f"Testing {save_name}...")
    for batch_idx, (images, texts, label, uq_idx, mask_lab, llm_text) in enumerate(test_loader):
        images = images.to(device)
        # 标签和掩码处理
        label = label.to(device)
        
        with torch.no_grad():
            # 获取图像特征 (测试时通常只看图像性能，或根据需要传入 texts)
            img_feat, _, fusion,_ = backbone(texts, images)

            _, logits = fusion_head(fusion)
            # print(logits.shape)
            
            preds.append(logits.argmax(1).cpu().numpy())
            targets.append(label.cpu().numpy())
            
            # 这里的 mask 用于区分已标记类(Old)和未标记类(New)
            # 假设 args.train_classes 存储了已知类的 ID 列表
            m = np.array([True if x.item() in args.train_classes else False for x in label])
            mask = np.append(mask, m)

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)

    unique_preds, counts = np.unique(preds, return_counts=True)
    args.logger.info(f"Used clusters: {len(unique_preds)} / 7")
    args.logger.info(f"Cluster sizes: {counts}")
    args.logger.info(f"Predicted class IDs: {sorted(unique_preds)}")
    args.logger.info(f"Old GT classes: {args.train_classes}  New GT classes: {args.unlabeled_classes}")
    
    # 调用导入的评估函数
    all_acc, old_acc, new_acc = log_accs_from_preds(
        y_true=targets, 
        y_pred=preds, 
        mask=mask,
        T=epoch, 
        eval_funcs=args.eval_funcs, 
        save_name=save_name,
        args=args
    )

    return all_acc, old_acc, new_acc

# -------------------------------------------------
# 2. Main
# -------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel_path", type=str, default="/home/szl/ned_dataset_qianwen_xiufu.xlsx", help="Path to excel file")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-4) # CLIP 微调通常 LR 较小
    parser.add_argument("--sup_weight", type=float, default=0.35)
    parser.add_argument("--memax_weight", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=0.07, help="InfoNCE temp")
    parser.add_argument("--momentum", type=float, default=0.998, help="EMA momentum")
    parser.add_argument("--print_freq", type=int, default=10)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v2'])
    parser.add_argument('--momentum_sgd', type=float, default=0.9)
    # 模型维度参数
    parser.add_argument("--feat_dim", type=int, default=512) # CLIP Base 输出通常是 512
    parser.add_argument("--num_mlp_layers", type=int, default=3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--warmup_epochs', type=int, default=20)
    parser.add_argument('--fp16', action='store_true', default=False)
    args = parser.parse_args()

    args.logger = logging.getLogger(__name__)

    torch.manual_seed(args.seed)

    # -------------------------------------------------
    # Dataset 获取数据集
    # -------------------------------------------------
    # print("Initializing datasets...")
    args.logger.info("Initializing datasets...")
    datasets, class_to_idx = get_multimodal_datasets(
        excel_path=args.excel_path,
        train_classes_ratio=0.5,
        prop_train_labels=0.5,
        split_train_val=False,
        seed=args.seed
    )

    train_labelled = datasets["train_labelled"]
    train_unlabelled = datasets["train_unlabelled"]

    args.num_labeled_classes = len(datasets["train_classes"])
    args.num_unlabeled_classes = len(datasets["unlabeled_classes"])

    # 应该改为存入对应的数字索引
    train_class_names = datasets["train_classes"]
    # 将这些字符串名称通过 class_to_idx 转换成数字
    args.train_classes = [class_to_idx[name] for name in train_class_names]
    args.unlabeled_classes = [class_to_idx[name] for name in datasets["unlabeled_classes"]]

    args.logger.info(f"Train class: {args.train_classes}")
    args.logger.info(f"Unlabeled_classes: {args.unlabeled_classes}")

    # 类别数量：Old + New
    num_classes = len(datasets["train_classes"]) + len(datasets["unlabeled_classes"])
    # print(f"Total Classes (K): {num_classes}")
    args.logger.info(f"Total Classes (K): {num_classes}")

    args.mlp_out_dim = args.num_labeled_classes + args.num_unlabeled_classes

    # -------------------------------------------------
    # 构建 DataLoader (SimGCD 采样策略)
    # -------------------------------------------------
    train_dataset = ConcatDataset([train_labelled, train_unlabelled])

    n_lab = len(train_labelled)
    n_unlab = len(train_unlabelled)

    # print(n_lab, n_unlab)
    unlab_boost = 1
    weights = [1.0] * n_lab + [(n_lab / n_unlab) * unlab_boost] * n_unlab
    sampler = WeightedRandomSampler(weights, num_samples=len(weights))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=8,
        pin_memory=True,
        shuffle=False,
        drop_last=True
    )

    test_loader = DataLoader(datasets["test"], num_workers=8,
                            batch_size=args.batch_size, shuffle=False, pin_memory=False)

    # 获取数据集总大小
    MAX_POSSIBLE_INDEX = 20000
    total_samples = len(train_dataset)
    args.logger.info(f"Memory Bank Size: {total_samples}")

    memory_bank = MemoryBank(
        n_samples=MAX_POSSIBLE_INDEX, 
        feat_dim=args.feat_dim,  # 注意：如果是融合特征，确认维度是否为 512
        num_classes=args.mlp_out_dim
    ).to(device)

    # ----------------------
    # PROJECTION HEAD初始化模型 
    # ----------------------
    # print("Initializing models...")
    args.logger.info("Initializing models...")
    # Student
    backbone = CLIPBackboneMLB(device).to(device)
    projector = DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers).to(device)
    projector_txt = DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers).to(device)
    fusion_head = DINOHead(in_dim=512, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers).to(device)

    # Teacher：新建相同结构 + 复制初始权重（避免 deepcopy 问题）
    teacher_backbone = CLIPBackboneMLB(device).to(device)
    teacher_backbone.load_state_dict(backbone.state_dict())

    teacher_projector = DINOHead(
        in_dim=args.feat_dim,
        out_dim=args.mlp_out_dim,
        nlayers=args.num_mlp_layers
    ).to(device)
    teacher_projector.load_state_dict(projector.state_dict())

    teacher_fusion = DINOHead(
        in_dim=512,
        out_dim=args.mlp_out_dim,
        nlayers=args.num_mlp_layers
    ).to(device)
    teacher_fusion.load_state_dict(fusion_head.state_dict())

    # [关键新增] Teacher Text Projector
    teacher_projector_txt = DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers).to(device)
    teacher_projector_txt.load_state_dict(projector_txt.state_dict())

    # 冻结 Teacher
    for p in teacher_backbone.parameters(): p.requires_grad = False
    for p in teacher_projector.parameters(): p.requires_grad = False
    for p in teacher_fusion.parameters(): p.requires_grad = False
    for p in teacher_projector_txt.parameters(): p.requires_grad = False

    # -------------------------------------------------
    # Train
    # -------------------------------------------------
    # print("Starting training...")
    args.logger.info("Starting training...")

    train(
        backbone, teacher_backbone,
        projector, teacher_projector,
        fusion_head, teacher_fusion,
        projector_txt, teacher_projector_txt,
        train_loader,
        test_loader,
        memory_bank,
        args
    )