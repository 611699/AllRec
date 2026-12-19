from logging import getLogger
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config,GPT2Model

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


class ResBlock(nn.Module):
    def __init__(self,hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size,hidden_size)
        torch.nn.init.zeros_(self.linear.weight)
        self.act = nn.SiLU()
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self,x):
        return x+self.act(self.linear(self.norm(x)))


class RPG_lowGPU(AbstractModel):
    """
    基于 GPT2 历史编码器和多预测头的生成式顺序推荐模型.

    模型先把每个 item 映射成 `n_digit` 个离散语义 token, 再对每个 codebook 位置分别预测目标 token.
    """
    def __init__(self,config:dict,dataset:AbstractDataset,tokenizer:AbstractTokenizer):
        super(RPG_lowGPU,self).__init__(config,dataset,tokenizer)

        self.item_id2tokens = self._map_item_tokens().to(self.config['device']) # [n_items, n_codebook]
        self.logger = getLogger()
        self.log(f"model RPG_lowGPU init")
        self.log(f'Item_id2tokens to tokens mapping matrix shape: {self.item_id2tokens.shape}')
        self.config = config
        
        gpt2config = GPT2Config(
            vocab_size = tokenizer.vocab_size,
            n_positions = tokenizer.max_history_sequence_len,
            n_embd = config["n_embd"],
            n_layer = config["n_layer"],
            n_head =config["n_head"],
            n_inner = config["n_inner"],
            activation_function = config["activation_function"],
            resid_pdrop=config["resid_pdrop"],
            embd_pdrop=config["embd_pdrop"],
            attn_pdrop=config["attn_pdrop"],
            layer_norm_epsilon=config["layer_norm_epsilon"],
            initializer_range=config["initializer_range"],
            eos_token_id=tokenizer.eos_token,
        )

        self.gpt2 = GPT2Model(gpt2config)
        self.n_pred_head = self.tokenizer.n_digit # 预测头的数量
        pred_head_list= []
        for i in range(self.n_pred_head):
            pred_head_list.append(ResBlock(self.config["n_embd"]))

        self.pred_heads = nn.Sequential(*pred_head_list)

        self.temperature = config["temperature"]

        self.loss_fct = torch.nn.CrossEntropyLoss(
            ignore_index = tokenizer.ignored_label
        )



    def _map_item_tokens(self)->torch.Tensor:
        item_id2tokens = torch.zeros((self.dataset.n_items,self.tokenizer.n_digit),dtype=torch.long)
        for item in self.tokenizer.item2tokens:
            item_id = self.dataset.item2id[item]
            item_id2tokens[item_id] = torch.LongTensor(self.tokenizer.item2tokens[item])
        return item_id2tokens


    @property
    def n_parameters(self)->str:
        total_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

        emb_params = sum(
            p.numel() for p in self.gpt2.get_input_embeddings().parameters()
            if p.requires_grad
        )

        max_width = len(str(total_params))

        summary = (
            f'#Embedding parameters:    {emb_params:>{max_width}}\n'
            f'#Non-embedding parameters:{total_params - emb_params:>{max_width}}\n'
            f'#Total trainable parameters:{total_params:>{max_width}}\n'
        )
        return summary
    
    def log(self,message,level='info'):
        from allrec.utils import log
        return log(message,self.config['accelerator'],self.logger,level=level)


    def forward(self,batch:dict,return_loss=True)->torch.Tensor:
        input_tokens =self.item_id2tokens[batch['input_ids']] # [B, L, n_codebook]
        input_embs = self.gpt2.wte(input_tokens).mean(dim=-2) # [B, L, d_model]

        outputs = self.gpt2(
            inputs_embeds = input_embs,
            attention_mask = batch['attention_mask']
        ) # [B, L, d_model]

        if return_loss:
            label_mask = batch['labels'].view(-1) != -100 # N
            outputs.last_hidden_state = outputs.last_hidden_state.view(-1, self.config['n_embd'])[label_mask] # [N, d_model]
        else:
            outputs.last_hidden_state = outputs.last_hidden_state.gather(
                dim = 1,
                index = (batch['seq_lens']-1).unsqueeze(-1).unsqueeze(-1).expand(-1,1,self.config['n_embd'])
            ).squeeze(dim=1) # [B, d_model]

        final_states = [
            self.pred_heads[i](outputs.last_hidden_state).unsqueeze(-2)
            # [B, d_model] or [N, d_model] -> [B, 1, d_model] or [N, 1, d_model]
            for i in range(self.n_pred_head)
        ]
        final_states = torch.cat(final_states,dim=-2) # [B, n_codebook, d_model] or [N, n_codebook, d_model]
        outputs.final_states= final_states # [B, n_codebook, d_model] or [N, n_codebook, d_model]

        if return_loss:
            assert 'labels' in batch, "The batch must contain the labels."
            selected_states = outputs.final_states # [N, n_codebook, d_model]
            selected_states = F.normalize(selected_states,dim=-1)
            selected_states = torch.chunk(selected_states,self.n_pred_head,dim=1) # 元组,每个元素是 [N, 1, d_model]

            token_emb =self.gpt2.wte.weight[1:-1] # [n_tokens-2, d_model]
            token_emb = F.normalize(token_emb,dim=-1)
            token_embs = torch.chunk(token_emb,self.n_pred_head,dim=0) # 元组,每个元素是 [codebook_size, d_model]

            token_logits = [
                torch.matmul(
                    selected_states[i].squeeze(dim=1), # [N, d_model]
                    token_embs[i].T # [d_model, codebook_size]
                )/self.temperature
                for i in range(self.n_pred_head)
            ] # 列表,每个元素是 [N, codebook_size]

            token_labels = self.item_id2tokens[batch['labels'].view(-1)[label_mask]] # [N, n_codebook]
            losses = [
                self.loss_fct(
                    token_logits[i], # [N, codebook_size]
                    token_labels[:,i]-i*self.config["codebook_size"]-1 # [N]
                )
                for i in range(self.n_pred_head)
            ] # 列表,长度为n_pred_head

            outputs.loss = torch.mean(torch.stack(losses)) # 标量

            outputs.loss_ce=None
            outputs.loss_uniformity=None

        return outputs


    def generate(self,batch,n_return_sequences=1,generate_heatmap=False):
        """
        根据历史序列生成 top-k 推荐 item id.

        返回:
            torch.LongTensor, [B, K]. 其中 K = n_return_sequences.
        """
        outputs=self.forward(batch,return_loss=False) # outputs.final_states: [B, n_codebook, d_model]

        states = outputs.final_states #[B, n_codebook, d_model] 
        states = F.normalize(states,dim=-1)

        token_emb = self.gpt2.wte.weight[1:-1] # [n_tokens-2, d_model]
        token_emb = F.normalize(token_emb,dim=-1)
        token_embs = torch.chunk(token_emb,self.n_pred_head,dim=0) # 元组,每个元素是 [codebook_size, d_model]

        logits = [
            torch.matmul(states[:,i,:],token_embs[i].T)/self.temperature # [B, codebook_size]
            for i in range(self.n_pred_head)
        ] # 列表,每个元素是 [B, codebook_size]
        logits = [F.log_softmax(logit,dim=-1) for logit in logits]
        token_logits = torch.cat(logits,dim=-1) # [B, n_codebook*codebook_size]

        # 直接匹配所有物品
        item_logits = torch.gather(
            input=token_logits.unsqueeze(-2).expand(-1,self.dataset.n_items-1,-1), # [B, n_items-1, n_digit*codebook_size]
            dim=-1,
            index=(self.item_id2tokens[1:,:]-1).unsqueeze(0).expand(token_logits.shape[0],-1,-1) # [B, n_items-1, n_digit]
        ).mean(dim=-1) # [B, n_items-1]

        preds = item_logits.topk(n_return_sequences,dim=-1).indices+1
        return preds # [B, n_return_sequences]

