import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from collections import OrderedDict

class DEGL(nn.Module):
    def __init__(self, dim_in, dim_out, cheb_k, embed_dim):
        super(DEGL, self).__init__()
        self.cheb_k = cheb_k
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed_dim, cheb_k, dim_in, dim_out))
        self.weights = nn.Parameter(torch.FloatTensor(cheb_k,dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))
        self.bias = nn.Parameter(torch.FloatTensor(dim_out))
        self.hyperGNN_dim = 16
        self.middle_dim = 16
        self.embed_dim = embed_dim

        # NAPL 
        # node_feature_encoder: input dim should be from node features, not from gate dim
        # Node features typically have dim_in=1 (traffic flow)
        self.node_feature_encoder = nn.Sequential(
            nn.Linear(1, embed_dim),  # Fixed: input is always 1 (traffic data dim)
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.fc=nn.Sequential(
                OrderedDict([('fc1', nn.Linear(dim_in, self.hyperGNN_dim)),
                             ('sigmoid1', nn.Sigmoid()),
                             ('fc2', nn.Linear(self.hyperGNN_dim, self.middle_dim)),
                             ('sigmoid2', nn.Sigmoid()),
                             ('fc3', nn.Linear(self.middle_dim, self.embed_dim))]))
 
        import os
        graph_type = os.environ.get('GRAPH_TYPE', 'dynamic')  
        
        self.graph_type = graph_type
        self.predefined_adj = None

        if graph_type != 'dynamic' and graph_type != 'static_adaptive':
            if graph_type == 'distance':
                adj_path = 'data/adj_distance_08.npy'  
                print(f"Using distance-based adjacency matrix from: {adj_path}")
            elif graph_type == 'connectivity':
                adj_path = 'data/adj_selfloop_PEMS08.npy' 
                print(f"Using connectivity-based adjacency matrix from: {adj_path}")
            elif graph_type == 'dtw':
                adj_path = 'data/dtw_adj01_PEMS08.npy'  
                print(f"Using DTW-based adjacency matrix from: {adj_path}")
            else:
                raise ValueError(f"Unknown graph type: {graph_type}")
            
            adj_matrix = np.load(adj_path)
            self.predefined_adj = torch.FloatTensor(adj_matrix)
            
            num_nodes = adj_matrix.shape[0]
            self.node_embeddings_fixed = nn.Parameter(torch.randn(num_nodes, embed_dim))
            
        elif graph_type == 'static_adaptive':
            self.node_embeddings_static = nn.Parameter(torch.randn(embed_dim, embed_dim))
        
    def forward(self, x, node_embeddings, node_features=None):
        node_num = node_embeddings[0].shape[1] if isinstance(node_embeddings, list) else x.shape[1]
        supports1 = torch.eye(node_num).to(x.device)
        
        if self.graph_type in ['distance', 'connectivity', 'dtw']:
            self.predefined_adj = self.predefined_adj.to(x.device)
            supports2 = self.get_laplacian(self.predefined_adj, supports1)
            weights = torch.einsum('nd,dkio->nkio', self.node_embeddings_fixed, self.weights_pool)
            bias = torch.matmul(self.node_embeddings_fixed, self.bias_pool)
            
        elif self.graph_type == 'static_adaptive':
            static_adj = F.softmax(
                F.relu(torch.mm(self.node_embeddings_static, self.node_embeddings_static.transpose(0, 1))), 
                dim=1
            )
            supports2 = self.get_laplacian(static_adj, supports1)
            weights = torch.einsum('nd,dkio->nkio', self.node_embeddings_static, self.weights_pool)
            bias = torch.matmul(self.node_embeddings_static, self.bias_pool)
            
        else:  # dynamic case
            filter = self.fc(x)
            nodevec = torch.tanh(torch.mul(node_embeddings[0], filter))
            supports2 = self.get_laplacian(F.relu(torch.matmul(nodevec, nodevec.transpose(2, 1))), supports1)
            
            # NAPL: Use adaptive embeddings if node_features provided
            if node_features is not None:
                # node_features shape: [B, N, 1]
                # Extract node features: aggregate over batch dimension
                node_features_agg = node_features.mean(dim=0)  # [N, 1]
                node_features_agg = node_features_agg.squeeze(-1)  # [N]
                
                # Reshape to [N, 1] for linear layer input
                node_features_agg = node_features_agg.unsqueeze(-1)  # [N, 1]
                
                adaptive_embeddings = self.node_feature_encoder(node_features_agg)  # [N, embed_dim]
                weights = torch.einsum('nd,dkio->nkio', adaptive_embeddings, self.weights_pool)
                bias = torch.matmul(adaptive_embeddings, self.bias_pool)
            else:
                # Fallback to static embeddings
                weights = torch.einsum('nd,dkio->nkio', node_embeddings[1], self.weights_pool)
                bias = torch.matmul(node_embeddings[1], self.bias_pool)
        
        x_g1 = torch.einsum("nm,bmc->bnc", supports1, x)
        if len(supports2.shape) == 3:
            x_g2 = torch.einsum("bnm,bmc->bnc", supports2, x)
        else:
            x_g2 = torch.einsum("nm,bmc->bnc", supports2, x)
        x_g = torch.stack([x_g1, x_g2], dim=1)
        
        x_g = x_g.permute(0, 2, 1, 3)
        x_gconv = torch.einsum('bnki,nkio->bno', x_g, weights) + bias
        
        return x_gconv

    @staticmethod
    def get_laplacian(graph, I):
        graph = graph + I   # luôn thêm self-loop, bất kể normalize hay không
        D = torch.diag_embed(torch.sum(graph, dim=-1) ** (-1 / 2))
        L = torch.matmul(torch.matmul(D, graph), D)
        return L