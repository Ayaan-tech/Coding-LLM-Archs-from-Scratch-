import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None #No of heads of the KV cache
    vocab_size:int = 256 
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    # Needed for KV Cache
    max_batch_size: int = 32
    max_seq_len: int = 2048
    
    device: str = None
def precompute_theta_pos_frequencies(head_dim:int, seq_len:int, device:str, float=10000.0):
    #Dimension of the embedding must be even
    assert head_dim %2==0 , "Dimension must be divisible by 2"
    #Theta Parameters . According to formula theta_i = 10000^(-2(i-1)/dim) for i = [1,2,....dim/2]
    #shape: (Head_dim/2)
    theta_numerator = torch.arange(0,head_dim,2).float()
    theta = 1.0/(theta**(theta_numerator/head_dim)).to(device)
    # Construct the positions (m parameter)
    #Shape: (Seq_len)
    freqs = torch.outer
    m =torch.arange(seq_len, device=device)
    #Multiply each theta with its  position using outer product
    #Shape: (Seq_Len) outer_product* (Head_Dim/2) -> (Seq_Len, Head_Dim/2)
    freqs = torch.outer(m,theta).float()
    #We can compute the complex numbers in this form c = R*exp(i*m*theta),where R=1 as follows
    freqs_complex = torch.polar(torch.ones_like(freqs),freqs)
    return freqs_complex
def apply_rotary_embedding(x: torch.Tensor, freqs_complex: torch.Tensor, device:str):
    #(B,Seq_len, H,Head_Dim) -> (B,Seq_len, H,Head_Dim/2)
    X_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1],-1,2))
    #(Seq_len, Head_Dim/2) -> (1,Seq_Len, 1, Head_Dim/2)
    freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2) 
    #(B,Seq_len, H,Head_Dim/2) *(1,Seq_Len,1,Head_Dim/2) = (B,Seq_Len,H,Head_Dim/2) 
    x_rotated = X_complex*freqs_complex
    #(B,Seq_Len,H,Head_Dim/2,2) -> (B,Seq_Len, H,Head_Dim)
    x_out = x_out.reshape(*x.shape)
    return x_out.type_as(x).to(device)

class RMSNorm(nn.Module):
    def __init__(self, dim:int, eps:float=1e-4):
        super().__init__()
        self.eps = eps
        self.weight= nn.Parameter(torch.ones(dim))
        
    def _norm(self, x:torch.Tensor):
        return x*torch.rsqrt(x.pow(2).mean(-1, keepdim=True)+self.eps)
    
    def forward(self,x:torch.Tensor):
        return self.weight*self._norm(x.float()).type_as(x)
def repeat(x:torch.Tensor, n_rep:int)->torch.tensor:
    batch_size,seq_len, n_kv_heads, head_dim=x.shape
    if n_rep ==  1:
        return x
    else:
        return (
            # (B,seq_len, n_kv_heads,1,head_dim)
            x[:,:,:,None,:]
            .expand(batch_size,seq_len,n_kv_heads,n_rep,head_dim)
            .reshape(batch_size,seq_len,n_kv_heads*n_rep,head_dim)
        )
class SelfAttention:
    def __init__(self,args:ModelArgs):
        super().__init__()
        # Indicates no of heads of keys and values
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        # Indicates no of heads of Queries
        self.n_heads_q = args.n_heads
        #indicates how many times the heads of key and value would be repeated to match the Queries head
        self.n_rep = self.n_heads_q // self.n_kv_heads
        #Indicates dimension of each head
        self.head_dim  = args.dim // args.n_heads
        #Key , Query and Value vectors
        self.wq = nn.Linear(args.dim, args.n_heads*self.head_dim,bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads*self.head_dim,bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads*self.head_dim,bias=False)
        self.wo = nn.Linear(args.n_heads*self.head_dim, args.dim, bias=False)
        
        self.cache_k = torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads,self.head_dim))
        self.cache_v = torch.zeros((args.max_batch_size, args.max_seq_len, self.n_kv_heads,self.head_dim))
        
    def forward(self,x:torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        batch_size, seq_len,_ =x.shape
        #Applying the Wk, Wv,WQ to keys ,queries and values
        #(B,1,Dim) -> (B,1,H_Q*Head_Dim)
        xq = self.wq(x)
        #(B,1,Dim) -> (B,1,H_KV*Head_Dim)
        xk = self.wk(x)
        xv = self.wv(x)
        # (B,1,H_Q*Head_Dim) --> (B,1,H_Q,Head_Dim)
        xq = xq.view(batch_size, seq_len,self.n_heads_q, self.head_dim)
        xk = xk.view(batch_size, seq_len,self.n_kv_heads, self.head_dim)
        # (B,1,H_KV * Head_Dim) --> (B,1,H_KV,Head_Dim)
        xv = xv.view(batch_size,seq_len,self.n_kv_heads, self.head_dim)
        
        #Does not change the shape of the tensors
        xq = apply_rotary_embedding(xq,freqs_complex,device=x.device)
        xk = apply_rotary_embedding(xk,freqs_complex,device=x.device)
        
        #replate the entry in the cache for this token
        self.cache_k[:batch_size, start_pos:start_pos+seq_len] = xk
        self.cache_v[:batch_size,start_pos:start_pos+seq_len] = xv
        #Retrieve all the cached keys so far
        keys = self.cache_k[:batch_size, 0:start_pos+seq_len]
        values = self.cache_v[:batch_size,0:start_pos+seq_len]
        
        #Repeat the heads of K and V to match the heads of Query
        keys = repeat(keys, self.n_rep)
        values = repeat(values, self.n_rep)
        
        #(B,1,H_Q,Head_dim) --> #(B,H_Q,1,Head_dim)
        xq = xq.transpose(1,2)
        keys = keys.transpose(1,2)
        values = values.transpose(1,2)
        
        #(B,H_Q,1,Head_dim) @ (B,H_Q,Head_dim,Seq_len_KV) --> #(B,H_Q,1,Seq_len_KV)
        scores = torch.matmul(xq,keys.transpose(2,3)) / math.sqrt(self.head_dim)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        output = torch.matmul(scores,values)
        
        #(B,H_Q,1,Head_Dim) --> (B,1,H_Q,Head_Dim)
        output = (output.transpose(1,2).contiguous().view(batch_size,seq_len+1))
        return self.wo(output) #(B,1,Dim) --> (B,1,Dim)
        
class EncoderBlock:
    def __init__(self,args:ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.attention = SelfAttention(args)
        self.feed_forward = FeedForward(args)
        #Normalization before S.A
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        #Normalization before FFN
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)
    def forward(self, x:torch.Tensor, start_pos:int, freqs_complex: torch.Tensor):
        # (B,Seq_Len, Dim) + (B,Seq_Len,Dim) --> (B,Seq_Len,Dim)
        h = x + self.attention.forward(self.attention_norm(x),start_pos, freqs_complex)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out

class Transformer:
    def __init__(self,args: ModelArgs) ->None:
        super().__init__()
        assert args.vocab_size != -1 , "Vocab size must be 1"
        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers
        self.tok_embeddings = nn.Embedding(self.vocab_size, args.dim)
        self.layers = nn.ModuleList()
        for _ in range(args.n_layers):
            self.layers.append(EncoderBlock(args))
        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, self.vocab_size, bias=False)
        
        self.freqs_complex = precompute_theta_pos_frequencies(self.args.dim // self.args.n_heads, self.args.max_batch_size*2, device=self.args.device)
    def forward(self, tokens: torch.Tensor, start_pos:int):
        batch_size, seq_len= tokens.shape
        #(B,Seq_len)
        assert seq_len==1, "Only one token at a time can be processed"
        #(B,Seq_len) -> (B,Seq_len,dim)
        h=self.tok_embeddings(tokens)
        #Retrieve the pairs (m,theta) corresponding to the positions [start_pos, start_pos + seq_len]
        freqs_complex = self.freqs_complex[start_pos:start_pos+seq_len]
        # Consecutively apply for the encoder layers
        for layer in self.layers:
            h = layer(h,start_pos,freqs_complex)
        h=self.norm(h)
        output = self.output(h).float()
        return output
        

