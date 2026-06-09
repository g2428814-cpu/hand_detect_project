import torch.nn as nn
import torch
import math
import torch.nn.functional as F
import numpy as np

class PositionalEncoding(nn.Module):
    "实现位置编码"
    def __init__(self, ft_size, time_len, domain):
        super(PositionalEncoding, self).__init__()
        # 关节点数设置为21（根据数据集）
        self.joint_num = 21
        self.time_len = time_len
        self.domain = domain

        if domain == "temporal" or domain == "mask_t":
            pos_list = list(range(self.joint_num * self.time_len))
        elif domain == "spatial" or domain == "mask_s":
            pos_list = []
            for t in range(self.time_len):
                for j_id in range(self.joint_num):
                    pos_list.append(j_id)
        position = torch.from_numpy(np.array(pos_list)).unsqueeze(1).float()
        pe = torch.zeros(self.time_len * self.joint_num, ft_size)
        div_term = torch.exp(torch.arange(0, ft_size, 2).float() * -(math.log(10000.0) / ft_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).cuda()
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x

class LayerNorm(nn.Module):
    "实现LayerNorm"
    def __init__(self, ft_dim, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(ft_dim))
        self.b_2 = nn.Parameter(torch.zeros(ft_dim))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2

class MultiHeadedAttention(nn.Module):
    def __init__(self, h_num, h_dim, input_dim, dp_rate, domain, time_len):
        "多头注意力层"
        super(MultiHeadedAttention, self).__init__()
        self.h_dim = h_dim  # 每个头的维度
        self.h_num = h_num  # 注意力头数量
        self.domain = domain
        self.time_len = time_len  # 传入的时间帧数
        self.attn = None

        # 生成 mask 时使用 self.time_len 和 joint_num=21
        self.register_buffer('t_mask', self.get_domain_mask()[0])
        self.register_buffer('s_mask', self.get_domain_mask()[1])

        self.key_map = nn.Sequential(
            nn.Linear(input_dim, self.h_dim * self.h_num),
            nn.Dropout(dp_rate),
        )
        self.query_map = nn.Sequential(
            nn.Linear(input_dim, self.h_dim * self.h_num),
            nn.Dropout(dp_rate),
        )
        self.value_map = nn.Sequential(
            nn.Linear(input_dim, self.h_dim * self.h_num),
            nn.ReLU(),
            nn.Dropout(dp_rate),
        )

    def get_domain_mask(self):
        time_len = self.time_len   # 使用传入的时间帧数
        joint_num = 21             # 关节点数
        t_mask = torch.ones(time_len * joint_num, time_len * joint_num)
        filted_area = torch.zeros(joint_num, joint_num)
        for i in range(time_len):
            row_begin = i * joint_num
            column_begin = row_begin
            t_mask[row_begin: row_begin + joint_num, column_begin: column_begin + joint_num] *= filted_area
        I = torch.eye(time_len * joint_num)
        s_mask = (1 - t_mask).cuda()
        t_mask = (t_mask + I).cuda()
        return t_mask, s_mask

    def attention(self, query, key, value):
        "计算缩放点积注意力"
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if self.domain is not None:
            if self.domain == "temporal":
                scores *= self.t_mask
                scores += (1 - self.t_mask) * (-9e15)
            elif self.domain == "spatial":
                scores *= self.s_mask
                scores += (1 - self.s_mask) * (-9e15)
        p_attn = F.softmax(scores, dim=-1)
        return torch.matmul(p_attn, value), p_attn

    def forward(self, x):
        nbatches = x.size(0)
        # 1) 线性映射
        query = self.query_map(x).view(nbatches, -1, self.h_num, self.h_dim).transpose(1, 2)
        key = self.key_map(x).view(nbatches, -1, self.h_num, self.h_dim).transpose(1, 2)
        value = self.value_map(x).view(nbatches, -1, self.h_num, self.h_dim).transpose(1, 2)
        x, self.attn = self.attention(query, key, value)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h_dim * self.h_num)
        return x

class ST_ATT_Layer(nn.Module):
    "时空注意力层"
    def __init__(self, input_size, output_size, h_num, h_dim, dp_rate, time_len, domain):
        super(ST_ATT_Layer, self).__init__()
        self.pe = PositionalEncoding(input_size, time_len, domain)
        self.attn = MultiHeadedAttention(h_num, h_dim, input_size, dp_rate, domain, time_len)
        self.ft_map = nn.Sequential(
            nn.Linear(h_num * h_dim, output_size),
            nn.ReLU(),
            LayerNorm(output_size),
            nn.Dropout(dp_rate),
        )
        self.init_parameters()

    def forward(self, x):
        x = self.pe(x)
        x = self.attn(x)
        x = self.ft_map(x)
        return x

    def init_parameters(self):
        for model in [self.attn, self.ft_map]:
            for p in model.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
