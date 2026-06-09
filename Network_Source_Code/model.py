#////////////////////////////////////////////TRANSFOMER////////////////////////////////
#////////////////////////////////////////////TRANSFOMER////////////////////////////////
#////////////////////////////////////////////TRANSFOMER////////////////////////////////
#////////////////////////////////////////////TRANSFOMER////////////////////////////////
#////////////////////////////////////////////TRANSFOMER////////////////////////////////


from torch import nn

class TimeSeriesTransformer(nn.Module): # 定义一个名为 TimeSeriesTransformer 的类，它继承自 nn.Module。这个类用于实现一个时间序列的Transformer模型
    def __init__(self, input_dim, num_classes, dim_feedforward=2048, nhead=3, num_layers=1, dropout=0.1):
        # 类的初始化input_dim：输入数据的维度（210，21 x 10 21个关节点，每个关节点10个特征，分别是归一化后的X
        # ,Y,Z坐标及7个面积）、num_classes：分类的类别数量（4/6 左右手）、dim_feedforward=2048：Transformer中的前馈神经网络的维度，默认为2048
        # nhead: 多头注意力机制中的头数3，将注意力拆分成3个并行的头，每个头都有(Q,K,V)、num_layers: Transformer编码器层的数量，手势识别任务相对简单，1层足够，并且减少计算量和训练时间
        # dropout: dropout的概率，默认为0.1
        # input_dim必须被nhead整除
        super(TimeSeriesTransformer, self).__init__()
        # 调用父类 nn.Module 的初始化方法，初始化 PyTorch 内部的参数，不初始化不工作
        self.input_linear = nn.Linear(input_dim, input_dim)
        # 创建一个全连接层，对输入特征进行线性变换，输入维度和输出维度都是input_dim，210，只做特征空间的线性变换
        # 这里是加权重和偏置，Y = XWt + b，权重W为210x210 = 44100 + 偏置b为210
        encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead,
                                                   dim_feedforward=dim_feedforward, dropout=dropout)
        # input_dim：模型的隐藏维度 210     ；  nhead：多头注意力的头数 3      ；  dim_feedforward：前馈网络的隐藏层维度默认为2048    ；dropout 0.1
        #Q、K、V 的线性层被封装在nn.TransformerEncoderLayer
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # 将多个encoder_layer堆叠起来，只堆叠1层（默认）
        self.output_linear = nn.Linear(input_dim, num_classes)
        # 将 Transformer 的输出映射到分类空间，输入维度是210，输出维度是4/6 左右手手势类别

    def forward(self, src):
        # 前向传播，src为输入张量，形状为 (batch_size, time_frames（30帧）, features（210）)
        # src shape: (batch_size, time_frames, channels * feature_dims)
        batch_size, time_frames, CxF = src.shape
        src = src.view(batch_size * time_frames, CxF)
        # 将 (batch, time, features) 重塑为 (batch×time, features)，因为nn.Linear只能处理2D输入
        src = self.input_linear(src)
        # 输入线性变换，学习输入特征之间的线性组合关系
        src = src.view(batch_size, time_frames, CxF)
        # 将展平的2D张量回复为3D形状，因为Transformer 需要知道时间序列的结构，也就是将(batch×time, features)恢复为(batch, time, features)
        src = src.permute(1, 0, 2)
        # 交换第0维和第1维的位置，输入(batch, time, features)，输出(time, batch, features)
        # 因为PyTorch Transformer 期望输入格式为 (time, batch, features)
        output = self.transformer_encoder(src)
        # 输入(time, batch, features)，输出(time, batch, features)
        # 这一步通过堆叠的线性层经Q\K\V注意力机制计算，Softmax 归一化、加权求和、多头合并、输出投影、残差连接 + 层归一化、等最终输出
        output = output.mean(dim=0)
        # 在时间维度进行平均池化，输入为(time, batch, features)，输出为(batch, features)
        output = self.output_linear(output)
        # 输出线性层，输入为(batch, features)，输出为(batch, num_classes)
        return output



#////////////////////////////////////////////TRANSFOMER////////////////////////////////
#////////////////////////////////////////////TRANSFOMER////////////////////////////////
#////////////////////////////////////////////TRANSFOMER////////////////////////////////
#////////////////////////////////////////////TRANSFOMER////////////////////////////////


#////////////////////////////////////////////LSTM////////////////////////////////
#////////////////////////////////////////////LSTM////////////////////////////////
#////////////////////////////////////////////LSTM////////////////////////////////
#////////////////////////////////////////////LSTM////////////////////////////////


# import torch
# from torch import nn
#
# class TimeSeriesLSTM(nn.Module):
#     def __init__(self, input_dim, hidden_dim, num_layers, num_classes):
#         super(TimeSeriesLSTM, self).__init__()
#         self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
#         self.fc = nn.Linear(hidden_dim, num_classes)
#
#     def forward(self, x):
#         # Assuming x has shape (batch_size, input_dim), we need to reshape it to (batch_size, seq_len, input_size)
#         # Here seq_len is 1 because we are not dealing with a sequence
#         x = x.unsqueeze(1)  # Reshape to (batch_size, 1, input_dim)
#
#         h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
#         c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
#
#         out, _ = self.lstm(x, (h0, c0))
#         out = self.fc(out[:, -1, :])
#         return out


#////////////////////////////////////////////LSTM////////////////////////////////
#////////////////////////////////////////////LSTM////////////////////////////////
#////////////////////////////////////////////LSTM////////////////////////////////
#////////////////////////////////////////////LSTM////////////////////////////////



