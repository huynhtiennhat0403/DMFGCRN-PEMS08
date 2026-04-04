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

    def forward(self, x, node_embeddings, node_features=None):  
        assert x.shape[2] == self.node_num and x.shape[3] == self.input_dim
        seq_length = x.shape[1] 
        current_inputs = x  
        state = self.init_hidden(x.shape[0])  
        inner_states = []
        
        for t in range(seq_length): 
            current_node_embeddings = [node_embeddings[0][:, t, :, :], node_embeddings[1]]
            state = self.stfgrn_cells(current_inputs[:, t, :, :], state, current_node_embeddings, node_features)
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

    def forward(self, x, node_embeddings, node_features=None):
        # Forward path
        out_forward = self.pm_forward(x, node_embeddings, node_features)  # [B, T, N, dim_out]
        
        # Backward path (reverse along time)
        x_reversed = torch.flip(x, [1])
        
        node_embeddings_reversed = [torch.flip(node_embeddings[0], [1]), node_embeddings[1]]
        
        # Truyền embedding đã đảo ngược vào pm_backward
        out_backward = self.pm_backward(x_reversed, node_embeddings_reversed, node_features)  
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
        self.node_embeddings_static = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True)
        self.node_embeddings_dynamic = nn.Parameter(torch.randn(self.num_node, args.embed_dim), requires_grad=True) 

        # Temporal embeddings
        self.T_i_D_emb = nn.Parameter(torch.empty(288, args.embed_dim)) 
        self.D_i_W_emb = nn.Parameter(torch.empty(7, args.embed_dim))

        nn.init.xavier_uniform_(self.node_embeddings_static)
        nn.init.xavier_uniform_(self.node_embeddings_dynamic)
        nn.init.xavier_uniform_(self.T_i_D_emb)
        nn.init.xavier_uniform_(self.D_i_W_emb)

        # Three encoders (Lớp tiến hóa đa tầng)
        self.encoder1 = MFGCRM(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k, args.embed_dim)
        self.encoder2 = MFGCRM(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k, args.embed_dim)
        self.encoder3 = MFGCRM(args.num_nodes, args.input_dim, args.rnn_units, args.cheb_k, args.embed_dim)
        
        # Smoothing layers (Low-pass filters) cho steady-state extraction
        # Áp dụng Conv1d lên chiều thời gian T
        # Thay kernel_size=3, groups=depthwise → kernel_size=5, groups=1
        self.smooth1 = nn.Conv1d(in_channels=2*self.hidden_dim, out_channels=2*self.hidden_dim, 
                                kernel_size=5, padding=2, groups=1)

        self.smooth2 = nn.Conv1d(in_channels=2*self.hidden_dim, out_channels=2*self.hidden_dim, 
                                kernel_size=5, padding=2, groups=1) 

        self.smooth3 = nn.Conv1d(in_channels=2*self.hidden_dim, out_channels=2*self.hidden_dim, 
                         kernel_size=5, padding=2, groups=1) 
        
        # Các lớp Projector: Ép chiều non-steady-state từ 2*hidden_dim về lại input_dim (1)
        # Để đảm bảo đầu vào cho encoder tiếp theo có cùng cấu trúc với traffic_data ban đầu
        self.project1 = nn.Linear(2 * self.hidden_dim, self.input_dim)
        self.project2 = nn.Linear(2 * self.hidden_dim, self.input_dim)
        
        # Output prediction layers (chỉ dùng để xuất kết quả dự đoán từ bước cuối cùng)
        self.end_conv1 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, 2 * self.hidden_dim), bias=True)
        self.end_conv3 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, 2 * self.hidden_dim), bias=True)
        self.end_conv5 = nn.Conv2d(1, args.horizon * self.output_dim, kernel_size=(1, 2 * self.hidden_dim), bias=True)

    def forward(self, source, i=2):

        traffic_data = source[..., 0:1] 
        B, T, N, _ = traffic_data.shape

        # ---- Xử lý node embeddings với temporal features ----
        node_embedding_dynamic = self.node_embeddings_dynamic.unsqueeze(0).unsqueeze(0).expand(B, T, N, -1)

        if self.use_D:
            t_i_d_data = source[..., 1] 
            t_indices = torch.clamp((t_i_d_data * 288).long(), min=0, max=287)
            T_i_D_emb = self.T_i_D_emb[t_indices] 
            node_embedding_dynamic = torch.mul(node_embedding_dynamic, T_i_D_emb)
        
        if self.use_W:
            d_i_w_data = source[..., 2] 
            w_indices = torch.clamp(d_i_w_data.long(), min=0, max=6)
            D_i_W_emb = self.D_i_W_emb[w_indices] 
            node_embedding_dynamic = torch.mul(node_embedding_dynamic, D_i_W_emb)

        node_embeddings = [node_embedding_dynamic, self.node_embeddings_static]

        # Extract node features for NAPL
        node_features = source[..., 0:1].mean(dim=1)  # [B, N, 1]

        # ---- Pretrain: chỉ layer 1 ----
        if i == 1:
            hidden = self.encoder1(traffic_data, node_embeddings, node_features)
            hidden_last = self.dropout1(hidden[:, -1:, :, :]) 
            output = self.end_conv1(hidden_last) # Shape: [B, horizon * output_dim, N, 1]
            
            output = output.squeeze(-1) # [B, horizon * output_dim, N]
            output = output.reshape(B, self.horizon, self.output_dim, N) # [B, horizon, output_dim, N]
            output = output.permute(0, 1, 3, 2) # [B, horizon, N, output_dim]
            return output
        
        # ---- Full model: 3 layers progressive decoupling ----
        
        # ================= LAYER 1 =================
        hidden1 = self.encoder1(traffic_data, node_embeddings, node_features)  # Shape: [B, T, N, 2*hidden_dim]
        
        # Nhánh Decoupling (Xử lý trên TOÀN BỘ chuỗi T)
        C = hidden1.shape[-1]
        hidden1_reshaped = hidden1.permute(0, 2, 3, 1).reshape(B*N, C, T) 
        smoothed1 = self.smooth1(hidden1_reshaped) 
        smoothed1 = smoothed1.reshape(B, N, C, T).permute(0, 3, 1, 2)  # Steady-state signal [B, T, N, 2*hidden_dim]
        
        # Nhánh 1: Tính dự đoán từ Steady-state (như bài báo yêu cầu)
        smoothed1_last = self.dropout1(smoothed1[:, -1:, :, :]) 
        pred1 = self.end_conv1(smoothed1_last)
        
        # Trích xuất Non-steady-state
        non_steady1 = hidden1 - smoothed1  

        non_steady1_flat = non_steady1.view(-1, 2 * self.hidden_dim)  # [B*T*N, 2*hidden_dim]
        non_steady1_proj = self.project1(non_steady1_flat)  # [B*T*N, input_dim]
        non_steady1_proj = non_steady1_proj.view(B, T, N, self.input_dim)  # [B, T, N, input_dim]

        # Tính toán Residual để truyền sang Layer 2 (Theo công thức x^(l+1) = x^(l) - x_D^(l))
        # traffic_data có shape [B, T, N, 1], project1 ép chiều non_steady1 về [B, T, N, 1]
        residual_input1 = traffic_data - non_steady1_proj
        
        # ================= LAYER 2 =================
        # Đưa residual_input1 vào encoder2
        hidden2 = self.encoder2(residual_input1, node_embeddings, node_features) 
        
        # Nhánh Decoupling
        hidden2_reshaped = hidden2.permute(0, 2, 3, 1).reshape(B*N, C, T)
        smoothed2 = self.smooth2(hidden2_reshaped)
        smoothed2 = smoothed2.reshape(B, N, C, T).permute(0, 3, 1, 2)
        
        # Nhánh 1: Tính dự đoán từ Steady-state
        smoothed2_last = self.dropout2(smoothed2[:, -1:, :, :]) 
        pred2 = self.end_conv3(smoothed2_last) 
        
        non_steady2 = hidden2 - smoothed2
        
        # Tính toán Residual để truyền sang Layer 3
        non_steady2_flat = non_steady2.view(-1, 2 * self.hidden_dim)
        non_steady2_proj = self.project2(non_steady2_flat)
        non_steady2_proj = non_steady2_proj.view(B, T, N, self.input_dim)

        residual_input2 = residual_input1 - non_steady2_proj
        
        # ================= LAYER 3 =================
        hidden3 = self.encoder3(residual_input2, node_embeddings, node_features)
        
        # Nhánh Decoupling (Extract steady-state từ layer 3)
        hidden3_reshaped = hidden3.permute(0, 2, 3, 1).reshape(B*N, C, T)
        smoothed3 = self.smooth3(hidden3_reshaped)
        smoothed3 = smoothed3.reshape(B, N, C, T).permute(0, 3, 1, 2)
        
        # Tính dự đoán từ Steady-state
        smoothed3_last = self.dropout3(smoothed3[:, -1:, :, :])
        pred3 = self.end_conv5(smoothed3_last)
        
        # Tổng hợp dự đoán từ các Steady-state (Phương trình 21)
        final_pred = pred1 + pred2 + pred3 # Shape: [B, horizon * output_dim, N, 1]
        
        final_pred = final_pred.squeeze(-1) 
        final_pred = final_pred.reshape(B, self.horizon, self.output_dim, N) 
        final_pred = final_pred.permute(0, 1, 3, 2)
        
        return final_pred
    