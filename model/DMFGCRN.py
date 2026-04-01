import torch
import torch.nn as nn
from model.DEGCRN import DEGCRN


class PM(nn.Module):
    def __init__(self,
                 node_num,   
                 dim_in,   
                 dim_out,   
                 cheb_k,   
                 embed_dim): 
        super(PM, self).__init__()

        self.node_num = node_num
        self.input_dim = dim_in

        self.stfgrn_cells = DEGCRN(node_num, dim_in, dim_out, cheb_k, embed_dim)

    def forward(self,
                x,   
                node_embeddings):  
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
        seq_length = x.shape[1] 
        current_inputs = x  
        state = self.init_hidden(x.shape[0])  
        inner_states = []
        for t in range(seq_length): 
            state = self.stfgrn_cells(current_inputs[:, t, :, :], state, node_embeddings)
            inner_states.append(state)
        current_inputs = torch.stack(inner_states, dim=1)   
        return current_inputs

    def init_hidden(self, batch_size):  
        return self.stfgrn_cells.init_hidden_state(batch_size) 


class MFGCRM(nn.Module):
    def __init__(self,
                 node_num,   
                 dim_in,   
                 dim_out,   
                 cheb_k,  
                 embed_dim): 
        super(MFGCRM, self).__init__()

        self.node_num = node_num
        self.input_dim = dim_in
        self.dim_out = dim_out
        
        # Forward PM (Prediction Module)
        self.pm_forward = PM(node_num, dim_in, dim_out, cheb_k, embed_dim)
        # Backward PM (Recall Module)
        self.pm_backward = PM(node_num, dim_in, dim_out, cheb_k, embed_dim)

    def forward(self, x, node_embeddings):
        # Forward path
        out_forward = self.pm_forward(x, node_embeddings)  # [B, T, N, dim_out]
        
        # Backward path (reverse along time)
        x_reversed = torch.flip(x, [1])
        out_backward = self.pm_backward(x_reversed, node_embeddings)  # [B, T, N, dim_out]
        out_backward = torch.flip(out_backward, [1])  # flip back
        
        # Concatenate forward and backward outputs
        h_out = torch.cat([out_forward, out_backward], dim=-1)  # [B, T, N, 2*dim_out]
        return h_out


class DMFGCRN(nn.Module):
    def __init__(self, args):
        super(DMFGCRN, self).__init__()
        self.num_node = args.num_nodes
        self.input_dim = args.input_dim
        self.hidden_dim = args.rnn_units
        self.output_dim = args.output_dim
        self.horizon = args.horizon
        self.num_layers = args.num_layers
        self.use_D = args.use_day
        self.use_W = args.use_week
        
        # Dropouts
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)
        self.dropout3 = nn.Dropout(p=0.1)
        
        # Node embeddings: tách biệt dynamic và static
        self.node_embeddings_static = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True)  # spatial embedding
        self.node_embeddings_dynamic = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True)  # sẽ kết hợp với temporal
        
        # Temporal embeddings
        self.T_i_D_emb = nn.Parameter(torch.empty(288, args.embed_dim))
        self.D_i_W_emb = nn.Parameter(torch.empty(7, args.embed_dim))
        
        # Three encoders
        self.encoder1 = MFGCRM(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k, args.embed_dim)
        self.encoder2 = MFGCRM(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k, args.embed_dim)
        self.encoder3 = MFGCRM(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k, args.embed_dim)
        
        # Smoothing layers (low-pass filters) cho steady-state extraction
        self.smooth1 = nn.Conv1d(in_channels=2*self.hidden_dim, out_channels=2*self.hidden_dim, 
                                 kernel_size=3, padding=1, groups=2*self.hidden_dim)
        self.smooth2 = nn.Conv1d(in_channels=2*self.hidden_dim, out_channels=2*self.hidden_dim, 
                                 kernel_size=3, padding=1, groups=2*self.hidden_dim)
        self.smooth3 = nn.Conv1d(in_channels=2*self.hidden_dim, out_channels=2*self.hidden_dim, 
                                 kernel_size=3, padding=1, groups=2*self.hidden_dim)
        
        # Output projection layers
        self.end_conv1 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, 2 * self.hidden_dim), bias=True)
        self.end_conv2 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, 2 * self.hidden_dim), bias=True)
        self.end_conv3 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, 2 * self.hidden_dim), bias=True)
        self.end_conv4 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, 2 * self.hidden_dim), bias=True)
        self.end_conv5 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, 2 * self.hidden_dim), bias=True)

    def forward(self, source, i=2):
        # ---- Xử lý node embeddings với temporal features ----
        node_embedding_dynamic = self.node_embeddings_dynamic
        
        if self.use_D:
            t_i_d_data = source[..., 1]  # [B, T, N]
            # Nhân với 287 để index vào [0, 287]
            T_i_D_emb = self.T_i_D_emb[(t_i_d_data * 287).long()]
            node_embedding_dynamic = torch.mul(node_embedding_dynamic, T_i_D_emb)
        
        if self.use_W:
            d_i_w_data = source[..., 2]  # [B, T, N]
            # Nhân với 6 để index vào [0, 6]
            D_i_W_emb = self.D_i_W_emb[(d_i_w_data * 6).long()]
            node_embedding_dynamic = torch.mul(node_embedding_dynamic, D_i_W_emb)
        
        # node_embeddings[0]: dynamic (kết hợp temporal), node_embeddings[1]: static spatial
        node_embeddings = [node_embedding_dynamic, self.node_embeddings_static]
        
        # ---- Chuẩn bị input: chỉ lấy traffic flow ----
        traffic_data = source[..., 0:1]  # [B, T, N, 1]
        
        # ---- Pretrain: chỉ layer 1 ----
        if i == 1:
            hidden = self.encoder1(traffic_data, node_embeddings)  # [B, T, N, 2*hidden_dim]
            hidden_last = self.dropout1(hidden[:, -1:, :, :])  # [B, 1, N, 2*hidden_dim]
            output = self.end_conv1(hidden_last)  # [B, 1, N, horizon*output_dim]
            return output
        
        # ---- Full model: 3 layers progressive decoupling ----
        
        # Layer 1
        hidden1 = self.encoder1(traffic_data, node_embeddings)  # [B, T, N, 2*hidden_dim]
        hidden1_last = self.dropout1(hidden1[:, -1:, :, :])  # [B, 1, N, 2*hidden_dim]
        pred1 = self.end_conv1(hidden1_last)  # [B, 1, N, horizon*output_dim]
        
        # Extract steady-state từ hidden1 (smooth theo chiều thời gian)
        # hidden1: [B, T, N, C] -> chuyển thành [B, C, T] cho conv1d
        hidden1_permuted = hidden1.permute(0, 3, 2, 1)  # [B, C, N, T]
        # Apply smoothing cho từng node (dùng group conv)
        # Cần reshape: [B*N, C, T] để smooth từng node riêng
        B, T, N, C = hidden1.shape
        hidden1_reshaped = hidden1.permute(0, 2, 3, 1).reshape(B*N, C, T)  # [B*N, C, T]
        smoothed = self.smooth1(hidden1_reshaped)  # [B*N, C, T]
        smoothed = smoothed.reshape(B, N, C, T).permute(0, 3, 1, 2)  # [B, T, N, C]
        
        # Non-steady-state: hidden - smoothed
        non_steady1 = hidden1 - smoothed  # [B, T, N, C]
        
        # Project non-steady để làm input cho layer 2
        non_steady1_last = self.dropout2(non_steady1[:, -1:, :, :])  # [B, 1, N, C]
        residual_input1 = self.end_conv2(non_steady1_last)  # [B, 1, N, horizon*output_dim]
        # Cần chuyển residual_input1 về cùng shape với traffic_data để input cho layer 2
        residual_input1 = residual_input1.view(B, 1, N, self.output_dim)  # [B, 1, N, output_dim]
        
        # Layer 2: input = residual từ layer 1 (non-steady component)
        hidden2 = self.encoder2(residual_input1, node_embeddings)  # [B, T, N, C]
        hidden2_last = self.dropout2(hidden2[:, -1:, :, :])  # [B, 1, N, C]
        pred2 = self.end_conv3(hidden2_last)  # [B, 1, N, horizon*output_dim]
        
        # Extract steady-state từ hidden2
        hidden2_reshaped = hidden2.permute(0, 2, 3, 1).reshape(B*N, C, T)
        smoothed2 = self.smooth2(hidden2_reshaped)
        smoothed2 = smoothed2.reshape(B, N, C, T).permute(0, 3, 1, 2)
        non_steady2 = hidden2 - smoothed2
        
        # Project non-steady để làm input cho layer 3
        non_steady2_last = self.dropout3(non_steady2[:, -1:, :, :])
        residual_input2 = self.end_conv4(non_steady2_last)
        residual_input2 = residual_input2.view(B, 1, N, self.output_dim)
        
        # Layer 3
        hidden3 = self.encoder3(residual_input2, node_embeddings)
        hidden3_last = self.dropout3(hidden3[:, -1:, :, :])
        pred3 = self.end_conv5(hidden3_last)
        
        # Tổng hợp dự đoán từ cả 3 layers
        return pred1 + pred2 + pred3