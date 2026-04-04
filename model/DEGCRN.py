import torch
import torch.nn as nn
from model.DEGL import DEGL

class DEGCRN(nn.Module):  
    def __init__(self, node_num, dim_in, dim_out, cheb_k, embed_dim):
        super(DEGCRN, self).__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = DEGL(dim_in + self.hidden_dim, 2 * dim_out, cheb_k, embed_dim)
        self.update = DEGL(dim_in + self.hidden_dim, dim_out, cheb_k, embed_dim)

    def forward(self, x, state, node_embeddings, node_features=None):
        # x: B, num_nodes, input_dim
        # state: B, num_nodes, hidden_dim
        state = state.to(x.device)
        input_and_state = torch.cat((x, state), dim=-1)
        
        # Tính gate: output có 2*hidden_dim (cho z và r)
        z_r = torch.sigmoid(self.gate(input_and_state, node_embeddings, node_features))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)   # z: update gate, r: reset gate
        
        # Candidate hidden state: dùng reset gate r
        candidate = torch.cat((x, r * state), dim=-1)
        hc = torch.tanh(self.update(candidate, node_embeddings, node_features))
        
        # New hidden state: dùng update gate z
        h = z * state + (1 - z) * hc
        return h

    def init_hidden_state(self, batch_size):
        return torch.zeros(batch_size, self.node_num, self.hidden_dim)
