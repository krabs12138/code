# -*- coding: utf-8 -*-
import pytorch_lightning as pl  # 用来封装训练流程，BrepSeg(pl.LightningModule)
import torch
from torch import nn
import torch.nn.functional as F
import pathlib
import os

from .modules.brep_encoder import BrepEncoder  # BrepEncoder 是核心 B-rep + Graphormer 编码器
from .modules.utils.macro import *  # macro 里多半定义了 np = numpy、一些全局宏


# 文件主要定义了三个部分：
# 一、定义一个多层MLP分类器
# 二、定义一个简单的注意力融合模块，用于融合node和graph特征
# 三、定义一个Lightning 模型类 BrepSeg：里面包含：BrepEncoder（复杂部分在别的文件）、  Attention、
#                                             NonLinearClassifier、训练 / 验证 / 测试 / 优化器 / 学习率策略


# 一、多层MLP分类头：多层全连接网络
# 输入：一条特征向量
# 输出：每个类别的概率
# 网络设计成4层线性：input_dim -> 512 -> 512 -> 256 -> num_classes
# 中间每一层都加了线性层，BatchNorm1d，ReLU，Dropout层。（很常见的MLP写法）
class NonLinearClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, dropout=0.3):
        super().__init__()
        # nn.Liner(a, b):线性层，做的是线性变换，输入形状 [N, a]，输出形状 [N, b]。
        self.linear1 = nn.Linear(input_dim, 512, bias=False)
        # 对每个 batch 的 512 维特征做归一化，有助于训练稳定。
        self.bn1 = nn.BatchNorm1d(512)
        # Dropout(p)：在训练时随机把部分神经元置零，防止过拟合。
        self.dp1 = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(512, 512, bias=False)
        self.bn2 = nn.BatchNorm1d(512)
        self.dp2 = nn.Dropout(p=dropout)
        self.linear3 = nn.Linear(512, 256, bias=False)
        self.bn3 = nn.BatchNorm1d(256)
        self.dp3 = nn.Dropout(p=dropout)
        self.linear4 = nn.Linear(256, num_classes)

        for m in self.modules():
            self.weights_init(m)

    # 对所有 Linear 层用 Kaiming 初始化，这对 ReLU 激活很合适。
    # 这能让训练更稳定、收敛更快一点。
    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.kaiming_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, inp):
        """
        前向传播函数，对输入进行多层非线性变换，最终输出各类别的概率分布
        参数:inp (Tensor): 输入特征向量，形状为 [N, input_dim]，其中 N 是节点数量
        返回: Tensor: 各类别的概率分布，形状为 [N, num_classes]
        """
        # 第一层：线性变换 -> 批归一化 -> ReLU激活 -> Dropout
        x = F.relu(self.bn1(self.linear1(inp)))
        x = self.dp1(x)
        # 第二层：线性变换 -> 批归一化 -> ReLU激活 -> Dropout
        x = F.relu(self.bn2(self.linear2(x)))
        x = self.dp2(x)
        # 第三层：线性变换 -> 批归一化 -> ReLU激活 -> Dropout
        x = F.relu(self.bn3(self.linear3(x)))
        x = self.dp3(x)
        # 第四层（输出层）：线性变换
        x = self.linear4(x)
        # 应用softmax函数将输出转换为概率分布
        x = F.softmax(x, dim=-1)
        return x


# label：形状 [N, C]，是 one-hot 标签（比如 24 类，每行一个 24 维 one-hot）。
# predict_prob：形状 [N, C]，是模型输出的概率（已经 softmax）。
# 然后是两种可选权重：
# class_level_weight：每个类别一个权重，形状 [C] 或 [1, C]，用来平衡类别不均衡。
# instance_level_weight：每个样本一个权重，形状 [N] 或 [N, 1]。
def CrossEntropyLoss(label, predict_prob, class_level_weight=None, instance_level_weight=None, epsilon=1e-12):
    """
    自定义交叉熵损失函数，支持类别级别和实例级别的权重
    参数:
        label (Tensor): 真实标签的one-hot编码，形状为[N, C]
        predict_prob (Tensor): 预测概率，形状为[N, C]
        class_level_weight (Tensor, optional): 类别级权重，形状为[C]或[1, C]
        instance_level_weight (Tensor, optional): 实例级权重，形状为[N]或[N, 1]
        epsilon (float): 防止log(0)的极小值
    返回:
        Tensor: 加权后的交叉熵损失均值
    """
    N, C = label.size()
    N_, C_ = predict_prob.size()
    assert N == N_ and C == C_, 'fatal error: dimension mismatch!'

    # 处理类别级权重
    if class_level_weight is None:
        class_level_weight = 1.0
    else:
        # 如果是一维张量，则调整为[1, C]形状
        if len(class_level_weight.size()) == 1:
            class_level_weight = class_level_weight.view(1, class_level_weight.size(0))
        assert class_level_weight.size(1) == C, 'fatal error: dimension mismatch!'

    # 处理实例级权重
    if instance_level_weight is None:
        instance_level_weight = 1.0
    else:
        # 如果是一维张量，则调整为[N, 1]形状
        if len(instance_level_weight.size()) == 1:
            instance_level_weight = instance_level_weight.view(instance_level_weight.size(0), 1)
        assert instance_level_weight.size(0) == N, 'fatal error: dimension mismatch!'

    # 计算交叉熵损失：-label * log(predict_prob + epsilon)
    ce = -label * torch.log(predict_prob + epsilon)

    # 应用实例级权重和类别级权重，计算加权平均损失
    return torch.sum(instance_level_weight * ce * class_level_weight) / float(N)


# 二、Attention —— 把“node 特征 + graph 特征”融合一下
"""
这就是一个极简版的“inter-graph attention”：
在每个 face 节点上，根据自己的特征和整件零件的全局特征，自适应地算权重，然后加权融合。
"""


class Attention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.dense_weight = nn.Linear(in_channels, 1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, inputs):
        stacked = torch.stack(inputs, dim=1)
        weights = self.dense_weight(stacked)
        weights = F.softmax(weights, dim=1)
        outputs = torch.sum(stacked * weights, dim=1)
        return outputs


# 三、BrepSeg主体： lightning模型
class BrepSeg(pl.LightningModule):
    def __init__(self, args):
        super().__init__()  # 继承 LightningModule，PyTorch Lightning 会管理训练循环。
        self.save_hyperparameters()  # self.save_hyperparameters() 会自动记录 args，方便保存/恢复模型。
        self.num_classes = args.num_classes

        # 初始化brepencoder
        self.brep_encoder = BrepEncoder(
            # < for graphormer
            num_degree=128,  # number of in degree types in the graph 度数类型数量（一个节点连接多少边，离散成 0~127 的类型）
            num_spatial=64,  # number of spatial types in the graph 空间关系类型数量
            num_edge_dis=64,  # number of edge dis types in the graph 边距离类型数量。
            edge_type="multi_hop",  # edge type in the graph "multi_hop" 考虑多跳边（不是只看一阶邻居）
            multi_hop_max_dist=16,  # max distance of multi-hop edges 最多考虑 16 跳内的关系。
            # >后面一堆就是标准 Transformer 的配置：
            num_encoder_layers=args.n_layers_encode,  # num encoder layers 堆多少层 Transformer。
            embedding_dim=args.dim_node,  # encoder embedding dimension 节点特征的维度（比如 256）。
            ffn_embedding_dim=args.d_model,  # encoder embedding dimension for FFN 前馈网络的隐层维度（比如 1024 或 2048）。
            num_attention_heads=args.n_heads,  # num encoder attention heads 多头注意力头数
            # 各种 dropout、layernorm 配置。
            dropout=args.dropout,  # dropout probability
            attention_dropout=args.attention_dropout,  # dropout probability for"attention weights"
            activation_dropout=args.act_dropout,  # dropout probability after"activation in FFN"
            layerdrop=0.1,
            encoder_normalize_before=True,  # apply layernorm before each encoder block
            pre_layernorm=True,
            # apply layernorm before self-attention and ffn. Without this, post layernorm will used
            apply_params_init=True,  # use custom param initialization for Graphormer
            activation_fn="gelu",  # activation function to use
        )
        # 初始化 attention 和 classifier
        self.attention = Attention(args.dim_node)  # 把节点特征和图特征合并。

        self.classifier = NonLinearClassifier(args.dim_node, args.num_classes, args.dropout)  # 多层 MLP 分类器。
        # 缓存所有样本的预测和标签，用来在 epoch 结束时统一算指标。
        self.pred = []
        self.label = []

    # 一次训练迭代的全过程
    def training_step(self, batch, batch_idx):  # 上面三行是手动设成 training 模式（Lightning 会自动做，这里有点重复），empty_cache 清一下显存碎片
        self.brep_encoder.train()
        self.attention.train()
        self.classifier.train()
        torch.cuda.empty_cache()

        # brep encoder----------------------------------------------------------------------------------
        # 调用 BrepEncoder：从 B-rep 得到 节点 + 图 embedding
        node_emb, graph_emb = self.brep_encoder(batch, last_state_only=True)
        """
        batch 里装了这次训练的若干个 CAD 模型的数据（例如 batch_size=4，每个模型有不同数量的 face）。
        BrepEncoder 内部会：
        把 B-rep 中的 face/edge + 拓扑关系 转成图结构
        用 UV-CNN + 属性 embedding 提取 face 特征
        喂进 Graphormer 风格的 Transformer
        输出两类东西：
        node_emb：所有 face 的高维特征
        graph_emb：每个图（CAD 模型）一个全局 embedding
        """
        # node classifier--------------------------------------------------------------------------------
        # 处理 node_emb 的形状
        node_emb = node_emb[0].permute(1, 0, 2)  # node_emb [batch_size, max_node_num+1, dim] with global node dim=0
        node_emb = node_emb[:, 1:, :]  # node_emb [batch_size, max_node_num, dim] without global node
        # 用 padding_mask 把 “真实节点” 拉成一维
        padding_mask = batch["padding_mask"]  # [batch_size, max_node_num]
        node_pos = torch.where(padding_mask == False)  # [(batch_size, node_index)]
        node_z = node_emb[node_pos]  # [total_nodes, dim_z]
        # 为每个节点配上它所在图的 embedding
        padding_mask_ = ~padding_mask
        num_nodes_per_graph = torch.sum(padding_mask_.long(), dim=-1)  # [batch_size]
        graph_z = graph_emb.repeat_interleave(num_nodes_per_graph, dim=0).to(graph_emb.device)
        # inter-graph attention 融合 + 分类
        z = self.attention([node_z, graph_z])
        node_seg = self.classifier(z)  # [total_nodes, num_classes]
        # 计算 loss
        # loss-------------------------------------------------------------------------------------------
        labels = batch["label_feature"].long()
        labels_onehot = F.one_hot(labels, self.num_classes)
        loss = CrossEntropyLoss(labels_onehot, node_seg)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def training_epoch_end(self, training_step_outputs):
        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log("current_lr", current_lr, on_step=False, on_epoch=True)

    def validation_step(self, batch, batch_idx):
        self.brep_encoder.eval()
        self.attention.eval()
        self.classifier.eval()
        torch.cuda.empty_cache()

        node_emb, graph_emb = self.brep_encoder(batch, last_state_only=True)  # logits [total_nodes, num_classes]

        node_emb = node_emb[0].permute(1, 0, 2)  # node_emb [batch_size, max_node_num+1, dim] with global node dim=0
        node_emb = node_emb[:, 1:, :]  # node_emb [batch_size, max_node_num, dim] without global node
        padding_mask = batch["padding_mask"]  # [batch_size, max_node_num]
        node_pos = torch.where(padding_mask == False)  # [(batch_size, node_index)]
        node_z = node_emb[node_pos]  # [total_nodes, dim]
        padding_mask_ = ~padding_mask
        num_nodes_per_graph = torch.sum(padding_mask_.long(), dim=-1)  # [batch_size]
        graph_z = graph_emb.repeat_interleave(num_nodes_per_graph, dim=0).to(graph_emb.device)
        z = self.attention([node_z, graph_z])
        node_seg = self.classifier(z)  # [total_nodes, num_classes]

        labels = batch["label_feature"].long()  # labels [total_nodes]
        labels_np = labels.long().detach().cpu().numpy()
        labels_onehot = F.one_hot(labels, self.num_classes)
        loss = CrossEntropyLoss(labels_onehot, node_seg)
        self.log("eval_loss", loss, on_step=False, on_epoch=True)

        preds = torch.argmax(node_seg, dim=-1)  # pres [total_nodes]
        preds_np = preds.long().detach().cpu().numpy()
        for i in range(len(preds_np)): self.pred.append(preds_np[i])
        for i in range(len(labels_np)): self.label.append(labels_np[i])

        return loss

    def validation_epoch_end(self, val_step_outputs):
        preds_np = np.array(self.pred)
        labels_np = np.array(self.label)
        self.pred = []
        self.label = []
        per_face_comp = (preds_np == labels_np).astype(np.int)
        self.log("per_face_accuracy", np.mean(per_face_comp))

    def test_step(self, batch, batch_idx):
        self.brep_encoder.eval()
        self.attention.eval()
        self.classifier.eval()

        # brep encoder----------------------------------------------------------------------------------
        node_emb, graph_emb = self.brep_encoder(batch, last_state_only=True)  # logits [total_nodes, num_classes]

        # node classifier-------------------------------------------------------------------------------
        node_emb = node_emb[0].permute(1, 0, 2)  # node_emb [batch_size, max_node_num+1, dim] with global node dim=0
        node_emb = node_emb[:, 1:, :]  # node_emb [batch_size, max_node_num, dim] without global node
        padding_mask = batch["padding_mask"]  # [batch_size, max_node_num]
        node_pos = torch.where(padding_mask == False)  # [(batch_size, node_index)]
        node_z = node_emb[node_pos]  # [total_nodes, dim]
        padding_mask_ = ~padding_mask
        num_nodes_per_graph = torch.sum(padding_mask_.long(), dim=-1)  # [batch_size]
        graph_z = graph_emb.repeat_interleave(num_nodes_per_graph, dim=0).to(graph_emb.device)
        z = self.attention([node_z, graph_z])
        node_seg = self.classifier(z)  # [total_nodes, num_classes]

        preds = torch.argmax(node_seg, dim=-1)  # pres [total_nodes]
        labels = batch["label_feature"].long()  # labels [total_nodes]
        known_pos = torch.where(labels < self.num_classes)
        labels_ = labels[known_pos]
        preds_ = preds[known_pos]
        labels_np = labels_.long().detach().cpu().numpy()
        preds_np = preds_.long().detach().cpu().numpy()

        for i in range(len(preds_np)): self.pred.append(preds_np[i])
        for i in range(len(labels_np)): self.label.append(labels_np[i])

        # 将结果转为txt文件----------------------------------------------------------------------------
        n_graph, max_n_node = batch["padding_mask"].size()[:2]
        node_pos = torch.where(batch["padding_mask"] == False)
        face_feature = -1 * torch.ones([n_graph, max_n_node], device=self.device, dtype=torch.long)
        face_feature[node_pos] = preds[:]
        out_face_feature = face_feature.long().detach().cpu().numpy()  # [n_graph, max_n_node]
        for i in range(n_graph):
            # 计算每个graph的实际n_node
            end_index = max_n_node - np.sum((out_face_feature[i][:] == -1).astype(np.int))
            # masked出实际face feature
            pred_feature = out_face_feature[i][:end_index + 1]  # (n_node)

            output_path = pathlib.Path("/home/zhang/datasets_segmentation/2_val")
            file_name = "feature_" + str(batch["id"][i].long().detach().cpu().numpy()) + ".txt"
            file_path = os.path.join(output_path, file_name)
            feature_file = open(file_path, mode="a")
            for j in range(end_index):
                feature_file.write(str(pred_feature[j]))
                feature_file.write("\n")
            feature_file.close()

    def test_epoch_end(self, outputs):
        print("num_classes: %s" % self.num_classes)
        preds_np = np.array(self.pred)
        labels_np = np.array(self.label)
        self.pred = []
        self.label = []
        # per-face accuracy = 所有 face 预测正确的比例。
        per_face_comp = (preds_np == labels_np).astype(np.int)
        self.log("per_face_accuracy", np.mean(per_face_comp))
        print("per_face_accuracy: %s" % np.mean(per_face_comp))

        # pre-class acc-----------------------------------------------------------------------------
        # 对每个类别，单独算 accuracy，然后取平均 = per-class accuracy。
        per_class_acc = []
        for i in range(0, self.num_classes):
            class_pos = np.where(labels_np == i)
            if len(class_pos[0]) > 0:
                class_i_preds = preds_np[class_pos]
                class_i_label = labels_np[class_pos]
                per_face_comp = (class_i_preds == class_i_label).astype(np.int)
                per_class_acc.append(np.mean(per_face_comp))
                print("class_%s_acc: %s" % (i + 1, np.mean(per_face_comp)))
        self.log("per_class_accuracy", np.mean(per_class_acc))
        print("per_class_accuracy: %s" % np.mean(per_class_acc))

        # IoU：每个类的 IoU 再平均---------------------------------------------------------------------------------------
        # 这里稍复杂，但思想是：
        # Intersection：真实为 i 且预测为 i 的数量。
        # Union：真实为 i 或预测为 i 的数量。
        # IoU_i = Intersection / Union
        # 再对各类求平均。
        per_class_iou = []
        for i in range(0, self.num_classes):
            label_pos = np.where(labels_np == i)
            pred_pos = np.where(preds_np == i)
            if len(pred_pos[0]) > 0 and len(label_pos[0]) > 0:
                class_i_preds = preds_np[label_pos]
                class_i_label = labels_np[label_pos]
                Intersection = (class_i_preds == class_i_label).astype(np.int)
                Union = (class_i_preds != class_i_label).astype(np.int)
                class_i_preds_ = preds_np[pred_pos]
                class_i_label_ = labels_np[pred_pos]
                Union_ = (class_i_preds_ != class_i_label_).astype(np.int)
                per_class_iou.append(np.sum(Intersection) / (np.sum(Union) + np.sum(Intersection) + np.sum(Union_)))
        self.log("IoU", np.mean(per_class_iou))
        print("IoU: %s" % np.mean(per_class_iou))

        # confusion_matrix---------------------------------------------------------------------------
        # output_path = pathlib.Path("/home/zhang/datasets_segmentation/confusion_matrix.txt")
        # result_file = open(output_path, mode="a")
        # for i in range(0, self.num_classes):
        #     class_pos = np.where(labels_np == i)
        #     if len(class_pos[0]) > 0:
        #         class_i_preds = preds_np[class_pos]
        #         for j in range(0, self.num_classes):
        #             per_face_comp = (class_i_preds == j).astype(np.int)
        #             acc_class_i = np.mean(per_face_comp)
        #             result_file.write(str(acc_class_i))
        #             if(j < self.num_classes-1):
        #                 result_file.write(" ")
        #         result_file.write("\n")
        # result_file.close()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.002, betas=(0.99, 0.999))

        # 学习策略
        """
        使用 AdamW，比 Adam 多了权重衰减。
        ReduceLROnPlateau：如果验证 loss (eval_loss) 在 5 个 epoch 内不下降，就把 lr 减半，一直减到 1e-6。
        """
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5,
                                                               threshold=0.0001, threshold_mode='rel',
                                                               min_lr=0.000001, cooldown=2, verbose=False)

        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1, "monitor": "eval_loss"}
                }

    # 逐渐增大学习率
    """
    前 5000 个 step，逐步把学习率从 0 → 0.002。
    这是典型 Transformer 的 warmup 策略：一开始不要上来就太大学习率
    """

    def optimizer_step(self,
                       epoch,
                       batch_idx,
                       optimizer,
                       optimizer_idx,
                       optimizer_closure,
                       on_tpu,
                       using_native_amp,
                       using_lbfgs,
                       ):
        # update params
        optimizer.step(closure=optimizer_closure)

        # manually warm up lr without a scheduler
        if self.trainer.global_step < 5000:
            lr_scale = min(1.0, float(self.trainer.global_step + 1) / 5000.0)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * 0.002
