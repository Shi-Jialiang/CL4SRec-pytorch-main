from numpy import zeros
import torch
from torch import nn
from layers import TransformerEncoder
from utils import *

class CL4SRec(nn.Module):
    def __init__(self, config):
        super(CL4SRec, self).__init__()

        self.n_layers = config.num_hidden_layers
        self.n_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size  # same as embedding_size
        self.inner_size = config.inner_size  # the dimensionality in feed-forward layer
        self.hidden_dropout_prob = config.hidden_dropout_prob
        self.attn_dropout_prob = config.attention_probs_dropout_prob
        self.hidden_act = config.hidden_act
        self.layer_norm_eps = 1e-12
        self.batch_size = config.batch_size

        self.initializer_range = 0.02

        self.loss_type = config.loss_type
        self.n_item = config.n_item
        self.max_seq_length = config.maxlen
        self.temp = config.temp
        self.contrast = config.contrast
        self.bundle_cl_target = config.bundle_cl_target
        self.bundle_cl_mode = config.bundle_cl_mode
        self.use_component_fusion = config.use_component_fusion
        self.cross_view_alpha = config.cross_view_alpha
		
        # define layers and loss
        self.item_embeddings = nn.Embedding(self.n_item, self.hidden_size, padding_idx=0)
        self.component_embeddings = None
        self.bundle_embedding = None
        self.component_mean_embedding = None
        self.bundle_cl_projection = None
        self.component_cl_projection = None
        if config.bundle_component_table is not None:
            self.register_buffer('bundle_component_table', config.bundle_component_table)
            self.component_embeddings = nn.Embedding(config.n_component, self.hidden_size, padding_idx=0)
            if self.contrast in ('bundle', 'aug_bundle') and self.bundle_cl_mode == 'post':
                self.component_cl_projection = nn.Linear(self.hidden_size, self.hidden_size)
	        
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps
        )

        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        self.cl_loss = ContrastiveLoss(config)
	
        # parameters initialization
	
        self.apply(self._init_weights)
        if config.component_mean_init_table is not None:
            with torch.no_grad():
                if config.init_item_from_components:
                    self.item_embeddings.weight.copy_(config.component_mean_init_table)
                    self.item_embeddings.weight[0].zero_()
            if self.contrast in ('bundle', 'aug_bundle') and self.bundle_cl_target in ('component', 'bundle_component'):
                self.component_mean_embedding = nn.Embedding.from_pretrained(
                    config.component_mean_init_table,
                    freeze=True,
                    padding_idx=0,
                )
        if config.bundle_embedding_table is not None:
            bundle_table = config.bundle_embedding_table
            if bundle_table.shape[1] != self.hidden_size:
                raise ValueError(
                    f'Bundle embedding dim {bundle_table.shape[1]} != hidden_size {self.hidden_size}'
                )
            if config.init_item_with_bundle and config.component_mean_init_table is None:
                with torch.no_grad():
                    self.item_embeddings.weight.copy_(bundle_table)
                    self.item_embeddings.weight[0].zero_()
            if self.contrast in ('bundle', 'aug_bundle') and self.bundle_cl_mode == 'sequence' and self.bundle_cl_target in ('bundle', 'bundle_component'):
                self.bundle_embedding = nn.Embedding.from_pretrained(
                    bundle_table,
                    freeze=True,
                    padding_idx=0,
                )
        if self.contrast in ('bundle', 'aug_bundle') and self.bundle_cl_mode == 'sequence' and config.cl_embs == 'concat':
            self.bundle_cl_projection = nn.Linear(
                self.hidden_size,
                self.max_seq_length * self.hidden_size,
            )
            self._init_weights(self.bundle_cl_projection)
        if self.component_cl_projection is not None:
            self._init_weights(self.component_cl_projection)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=config.lr, weight_decay=config.weight_decay)  # 参数的正则项系数
        if self.loss_type == 'BCE':
            self.criterion = nn.BCELoss(reduction='mean')
        elif self.loss_type == 'MCE' or self.loss_type == 'CE':
            self.criterion = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['CE' ...]!")

    def _init_weights(self, module):
        """ Initialize the weights """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_attention_mask(self, item_seq):
        """Generate left-to-right uni-directional attention mask for multi-head attention."""
        # [B, seq_len]
        attention_mask = (item_seq > 0).long()
        
        # [B, 1, 1, seq_len]
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # torch.int64
        # mask for left-to-right unidirectional
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)  # torch.uint8
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long().to(item_seq.device)

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        return extended_attention_mask

    def encode_with_embedding(self, item_seq, item_seq_len, item_emb, phase='predict'):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)        
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)
        input_emb = item_emb + position_embedding

        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        extended_attention_mask = self.get_attention_mask(item_seq)

        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        output = trm_output[-1]

        if phase == 'predict':    
            output = self.gather_indexes(output, item_seq_len - 1)

        return output  # [B H]

    def forward(self, item_seq, item_seq_len, phase='predict'):
        item_emb = self.item_embeddings(item_seq)
        if self.use_component_fusion:
            item_emb = item_emb + self.get_component_mean_vectors(item_seq)
        return self.encode_with_embedding(item_seq, item_seq_len, item_emb, phase=phase)

    def component_forward(self, item_seq, item_seq_len, phase='predict'):
        component_emb = self.get_component_mean_vectors(item_seq)
        return self.encode_with_embedding(item_seq, item_seq_len, component_emb, phase=phase)

    def get_bundle_cl_vectors(self, item_ids):
        vectors = []
        if self.bundle_cl_target in ('bundle', 'bundle_component'):
            if self.bundle_embedding is None:
                raise ValueError('Bundle contrast requires bundle embeddings.')
            vectors.append(self.bundle_embedding(item_ids))
        if self.bundle_cl_target in ('component', 'bundle_component'):
            if self.component_mean_embedding is None:
                raise ValueError('Component contrast requires component mean embeddings.')
            vectors.append(self.component_mean_embedding(item_ids))
        if not vectors:
            raise ValueError(f'Unknown bundle_cl_target={self.bundle_cl_target}')
        bundle_vec = sum(vectors)
        if self.bundle_cl_projection is not None:
            bundle_vec = self.bundle_cl_projection(bundle_vec)
        return bundle_vec

    def get_bundle_item_cl_vectors(self, item_ids):
        bundle_vec = self.item_embeddings(item_ids)
        item_vec = self.get_component_mean_vectors(item_ids)
        return bundle_vec, item_vec

    def get_post_component_cl_vectors(self, item_seq, item_seq_len, item_ids):
        seq_vec = self.forward(item_seq, item_seq_len, phase='predict')
        component_vec = self.get_component_mean_vectors(item_ids)
        if self.component_cl_projection is not None:
            component_vec = self.component_cl_projection(component_vec)
        return seq_vec, component_vec

    def get_cross_view_cl_vectors(self, item_seq, item_seq_len):
        bundle_seq_vec = self.forward(item_seq, item_seq_len, phase='predict')
        component_seq_vec = self.component_forward(item_seq, item_seq_len, phase='predict')
        return bundle_seq_vec, component_seq_vec

    def get_component_mean_vectors(self, item_ids):
        if self.component_embeddings is None:
            raise ValueError('Component fusion requires bundle component ids.')
        component_ids = self.bundle_component_table[item_ids]
        component_vecs = self.component_embeddings(component_ids)
        mask = (component_ids > 0).unsqueeze(-1).float()
        denom = mask.sum(dim=-2).clamp_min(1.0)
        return (component_vecs * mask).sum(dim=-2) / denom

    def cross_entropy(self, seq_out, poss, negs, component_seq_out=None):
        # [batch seq_len hidden_size]
        seq_len = poss.shape[1]
        pos_emb = self.item_embeddings(poss)
        neg_emb = self.item_embeddings(negs)
        # [batch*seq_len hidden_size]
        pos = pos_emb.view(-1, pos_emb.size(2))
        neg = neg_emb.view(-1, neg_emb.size(2))
        seq_emb = seq_out.view(-1, self.hidden_size)  # [batch*seq_len hidden_size]
        pos_logits = torch.sum(pos * seq_emb, -1)  # [batch*seq_len]
        neg_logits = torch.sum(neg * seq_emb, -1) # [batch*seq_len]
        if component_seq_out is not None:
            component_pos = self.get_component_mean_vectors(poss).view(-1, self.hidden_size)
            component_neg = self.get_component_mean_vectors(negs).view(-1, self.hidden_size)
            component_seq_emb = component_seq_out.view(-1, self.hidden_size)
            pos_logits = pos_logits + self.cross_view_alpha * torch.sum(component_pos * component_seq_emb, -1)
            neg_logits = neg_logits + self.cross_view_alpha * torch.sum(component_neg * component_seq_emb, -1)
        istarget = (poss > 0).view(poss.size(0) * seq_len).float()  # [batch*seq_len]
        loss = torch.sum(
            -torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
            - torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget)

        return loss

    def cal_loss(self, input_ids, poss, negs, lens):
        seq_embs = self.forward(input_ids, lens, phase='concat')
        component_seq_embs = None
        if self.bundle_cl_mode == 'cross_view':
            component_seq_embs = self.component_forward(input_ids, lens, phase='concat')
        if self.loss_type == 'BCE':
            return self.cross_entropy(seq_embs, poss, negs, component_seq_embs)
        if self.loss_type in ('CE', 'MCE'):
            # 二分类 CE：正样本为类 0，负样本为类 1（仅非 padding 位置）
            seq_len = poss.shape[1]
            pos_emb = self.item_embeddings(poss)
            neg_emb = self.item_embeddings(negs)
            pos = pos_emb.reshape(-1, pos_emb.size(-1))
            neg = neg_emb.reshape(-1, neg_emb.size(-1))
            seq_emb = seq_embs.reshape(-1, self.hidden_size)
            pos_logits = (pos * seq_emb).sum(-1)
            neg_logits = (neg * seq_emb).sum(-1)
            if component_seq_embs is not None:
                component_pos = self.get_component_mean_vectors(poss).reshape(-1, self.hidden_size)
                component_neg = self.get_component_mean_vectors(negs).reshape(-1, self.hidden_size)
                component_seq_emb = component_seq_embs.reshape(-1, self.hidden_size)
                pos_logits = pos_logits + self.cross_view_alpha * (component_pos * component_seq_emb).sum(-1)
                neg_logits = neg_logits + self.cross_view_alpha * (component_neg * component_seq_emb).sum(-1)
            istarget = (poss > 0).reshape(-1)
            logits = torch.stack([pos_logits, neg_logits], dim=-1)
            targets = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
            logits = logits[istarget]
            targets = targets[istarget]
            if logits.numel() == 0:
                return seq_embs.sum() * 0.0
            return self.criterion(logits, targets)
            
        raise NotImplementedError(f"loss_type={self.loss_type}, use BCE or CE")


    def full_sort_predict(self, item_seq, item_seq_len):
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.item_embeddings.weight
        scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))  # [B n_items]
        if self.bundle_cl_mode == 'cross_view':
            component_seq_output = self.component_forward(item_seq, item_seq_len)
            item_ids = torch.arange(self.n_item, dtype=torch.long, device=item_seq.device)
            component_items_emb = self.get_component_mean_vectors(item_ids)
            scores = scores + self.cross_view_alpha * torch.matmul(
                component_seq_output,
                component_items_emb.transpose(0, 1),
            )
        return scores

    def gather_indexes(self, output, gather_index):
        """Gathers the vectors at the specific positions over a minibatch"""
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
        output_tensor = output.gather(dim=1, index=gather_index)
        return output_tensor.squeeze(1)
